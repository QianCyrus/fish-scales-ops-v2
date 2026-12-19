"""Hopper (sm_90a) MoE Family 5: 2-CTA Cluster-Split fused Swap-AB SwiGLU.

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.utils import LayoutEnum, SmemAllocator, hopper_helpers as hh
from .common import (
    div_rn_f32,
    f32x2_to_bf16x2,
    fabs_f32,
    fence_mbar_init_cluster,
    fence_proxy_async_cta,
    fma_rn_f32,
    fmax_f32,
    fp8x2_from_floats,
    lds_u32,
    lds_v2_f32,
    mapa_cluster_u32,
    mbar_arrive_cluster,
    mbar_init,
    mbar_wait_cluster,
    mul_rn_f32,
    named_barrier_arrive,
    named_barrier_sync,
    pdl_wait_fence,
    shfl_bfly_f32,
    shfl_bfly_u32,
    silu2_mul_bf16x2,
    smem_ptr_to_u32,
    st_cluster_v2_f32,
    stg_v2_f32,
    sts_u16,
    sts_u32,
    sts_v2_f32,
    sync_warp,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from .moe_grouped_normal import _FLOOR_F32_BITS, _INV_448_BITS, _swizzled_block_n16

# Family 5: 2-CTA Cluster-Split Fused Swap-AB SwiGLU (M=1..2 decode specialist)
# =============================================================================

def make_moe_contig_swapab_swiglu_split_sm90(BLOCK_N: int = 16, NUM_STAGES: int = 8):
    """Factory for sm_90a 2-CTA cluster-split fused Swap-AB SwiGLU+1x128 FP8."""
    assert BLOCK_N in (16, 32, 64)
    ROWS_PER_CTA = 64
    BK = 128
    NUM_MATH_THREADS = 256
    NUM_THREADS = 384
    QUADS = BLOCK_N // 8
    SFA_STAGE_STRIDE = 32 if BLOCK_N <= 32 else 64
    UP_WORDS = (2 * QUADS) * 128

    class MoeContigSwapAbSwigluSplitSm90:
        @cute.jit
        def __call__(
            self,
            W: cute.Tensor,            # [G * 2 * I, K] fp8
            X: cute.Tensor,            # [P_max, K] fp8
            SW: cute.Tensor,           # [G * (2*I//128) * kb] f32
            SX: cute.Tensor,           # [sfa_ld, kb] f32 col-major
            SE: cute.Tensor,           # sorted_expert_ids [P_max] i32
            DQ: cute.Tensor,           # [P_max, I] fp8
            SD: cute.Tensor,           # [I//128 * sd_ld] f32
            P_max: cutlass.Int32,
            I_dim: cutlass.Int32,
            K: cutlass.Int32,
            sd_ld: cutlass.Int32,
            grid_x: cutlass.Int32,     # even (2 * num_clusters)
            grp_blocks: cutlass.Int32,
            grp_mul: cutlass.Int32,
            grp_sh1: cutlass.Int32,
            grp_sh2: cutlass.Int32,
            last_m: cutlass.Int32,
            last_mul: cutlass.Int32,
            last_sh1: cutlass.Int32,
            last_sh2: cutlass.Int32,
            w_cache_policy: cutlass.Int64,
            pdl: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            tiled_mma = hh.make_trivial_tiled_mma(
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (1, 1, 1),
                (ROWS_PER_CTA, BLOCK_N),
            )
            sW_layout = hh.make_smem_layout_a(
                LayoutEnum.ROW_MAJOR, (ROWS_PER_CTA, BLOCK_N, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sX_layout = hh.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (ROWS_PER_CTA, BLOCK_N, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sSX_layout = cute.make_layout((BLOCK_N, 1, NUM_STAGES), stride=(1, BLOCK_N, SFA_STAGE_STRIDE))
            sDQ_layout = cute.make_layout((BLOCK_N, ROWS_PER_CTA, 1), stride=(ROWS_PER_CTA, 1, BLOCK_N * ROWS_PER_CTA))

            tma_w, gW_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), W, cute.select(sW_layout, mode=[0, 1]), (ROWS_PER_CTA, BK), num_multicast=1,
            )
            tma_x, gX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), X, cute.select(sX_layout, mode=[0, 1]), (BLOCK_N, BK), num_multicast=1,
            )
            tma_sx, gSX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), SX, cute.select(sSX_layout, mode=[0, 1]), (BLOCK_N, 1), num_multicast=1,
            )
            tma_dq, gDQ_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), DQ, cute.select(sDQ_layout, mode=[0, 1]), (BLOCK_N, ROWS_PER_CTA), num_multicast=1,
            )

            @cute.struct
            class SharedStorage:
                sDQ: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sDQ_layout)], 1024]
                sAmax: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 4 * BLOCK_N], 128]
                sPeer: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 2 * BLOCK_N], 128]
                sUp: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, UP_WORDS], 128]
                sWg: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sWu: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NUM_STAGES * SFA_STAGE_STRIDE], 128]
                mbar_pipe: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]
                mbar_xchg: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]

            smem_bytes = SharedStorage.size_in_bytes()
            assert smem_bytes <= 232448, f"Split SMEM {smem_bytes} > 232448"

            G_max = cutlass.Int32(W.shape[0]) // (I_dim << cutlass.Int32(1))
            if pdl != cutlass.Int32(0):
                self._kernel(
                    tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_dq, gDQ_tma,
                    SW, SE, SD, P_max, I_dim, K, sd_ld, G_max,
                    grp_blocks, grp_mul, grp_sh1, grp_sh2, last_m, last_mul, last_sh1, last_sh2,
                    w_cache_policy, pdl, tiled_mma, sW_layout, sX_layout, sSX_layout, sDQ_layout,
                ).launch(
                    grid=[grid_x, 1, 1],
                    block=[NUM_THREADS, 1, 1],
                    cluster=[2, 1, 1],
                    smem=smem_bytes,
                    stream=stream,
                    use_pdl=True,
                    min_blocks_per_mp=1,
                )
            else:
                self._kernel(
                    tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_dq, gDQ_tma,
                    SW, SE, SD, P_max, I_dim, K, sd_ld, G_max,
                    grp_blocks, grp_mul, grp_sh1, grp_sh2, last_m, last_mul, last_sh1, last_sh2,
                    w_cache_policy, pdl, tiled_mma, sW_layout, sX_layout, sSX_layout, sDQ_layout,
                ).launch(
                    grid=[grid_x, 1, 1],
                    block=[NUM_THREADS, 1, 1],
                    cluster=[2, 1, 1],
                    smem=smem_bytes,
                    stream=stream,
                    use_pdl=False,
                    min_blocks_per_mp=1,
                )

        @cute.kernel
        def _kernel(
            self,
            tma_w: cute.CopyAtom, gW_tma: cute.Tensor,
            tma_x: cute.CopyAtom, gX_tma: cute.Tensor,
            tma_sx: cute.CopyAtom, gSX_tma: cute.Tensor,
            tma_dq: cute.CopyAtom, gDQ_tma: cute.Tensor,
            SW: cute.Tensor,
            SE: cute.Tensor,
            SD: cute.Tensor,
            P_max: cutlass.Int32,
            I_dim: cutlass.Int32,
            K: cutlass.Int32,
            sd_ld: cutlass.Int32,
            G_max: cutlass.Int32,
            grp_blocks: cutlass.Int32,
            grp_mul: cutlass.Int32,
            grp_sh1: cutlass.Int32,
            grp_sh2: cutlass.Int32,
            last_m: cutlass.Int32,
            last_mul: cutlass.Int32,
            last_sh1: cutlass.Int32,
            last_sh2: cutlass.Int32,
            w_cache_policy: cutlass.Int64,
            pdl: cutlass.Int32,
            tiled_mma: cute.TiledMma,
            sW_layout: cute.ComposedLayout,
            sX_layout: cute.ComposedLayout,
            sSX_layout: cute.Layout,
            sDQ_layout: cute.Layout,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdimx, _, _ = cute.arch.grid_dim()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & cutlass.Int32(31)
            cta_rank = cute.arch.block_idx_in_cluster()
            cluster_idx = bidx >> cutlass.Int32(1)
            num_clusters = gdimx >> cutlass.Int32(1)

            @cute.struct
            class SharedStorage:
                sDQ: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sDQ_layout)], 1024]
                sAmax: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 4 * BLOCK_N], 128]
                sPeer: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 2 * BLOCK_N], 128]
                sUp: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, UP_WORDS], 128]
                sWg: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sWu: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NUM_STAGES * SFA_STAGE_STRIDE], 128]
                mbar_pipe: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]
                mbar_xchg: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]

            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sWg = storage.sWg.get_tensor(sW_layout.outer, swizzle=sW_layout.inner)
            sWu = storage.sWu.get_tensor(sW_layout.outer, swizzle=sW_layout.inner)
            sX = storage.sX.get_tensor(sX_layout.outer, swizzle=sX_layout.inner)
            sSX = storage.sSX.get_tensor(sSX_layout)
            sDQ = storage.sDQ.get_tensor(sDQ_layout)

            if warp_idx == cutlass.Int32(8):
                cpasync.prefetch_descriptor(tma_w)
                cpasync.prefetch_descriptor(tma_x)
                cpasync.prefetch_descriptor(tma_sx)
                cpasync.prefetch_descriptor(tma_dq)

            tma_tx_bytes = 2 * ROWS_PER_CTA * BK + BLOCK_N * BK + BLOCK_N * 4
            pipe = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_pipe.data_ptr(),
                num_stages=NUM_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                tx_count=tma_tx_bytes,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                mcast_mode_mn=(1, 1),
                enable_multicast_signaling=False,
                defer_sync=True,
            )
            xchg_local = smem_ptr_to_u32(storage.mbar_xchg.data_ptr())
            if tidx == cutlass.Int32(NUM_MATH_THREADS):
                mbar_init(xchg_local, cutlass.Int32(4))
                mbar_init(xchg_local + cutlass.Uint32(8), cutlass.Int32(4))
                cute.arch.fence_view_async_shared()
                fence_mbar_init_cluster()
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
            if pdl != cutlass.Int32(0):
                pdl_wait_fence()

            kb_total = K >> cutlass.Int32(7)
            n_blocks = I_dim >> cutlass.Int32(7)
            tiles_n = (P_max + cutlass.Int32(BLOCK_N - 1)) // cutlass.Int32(BLOCK_N)
            total_blocks = n_blocks * tiles_n

            if warp_idx >= cutlass.Int32(8):
                if warp_idx == cutlass.Int32(8):
                    gW_tiled = cute.local_tile(gW_tma, (ROWS_PER_CTA, BK), (None, None))
                    gX_tiled = cute.local_tile(gX_tma, (BLOCK_N, BK), (None, None))
                    gSX_tiled = cute.local_tile(gSX_tma, (BLOCK_N, 1), (None, None))
                    tWgs, tWgg = cpasync.tma_partition(
                        tma_w, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sWg, 0, 2), cute.group_modes(gW_tiled, 0, 2),
                    )
                    tWus, tWug = cpasync.tma_partition(
                        tma_w, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sWu, 0, 2), cute.group_modes(gW_tiled, 0, 2),
                    )
                    tXsX, tXgX = cpasync.tma_partition(
                        tma_x, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sX, 0, 2), cute.group_modes(gX_tiled, 0, 2),
                    )
                    tSXs, tSXg = cpasync.tma_partition(
                        tma_sx, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sSX, 0, 2), cute.group_modes(gSX_tiled, 0, 2),
                    )
                    prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NUM_STAGES)
                    blk_idx = cluster_idx
                    while blk_idx < total_blocks:
                        n_blk, b_blk = _swizzled_block_n16(
                            blk_idx, tiles_n, n_blocks,
                            grp_blocks, grp_mul, grp_sh1, grp_sh2,
                            last_m, last_mul, last_sh1, last_sh2,
                        )
                        e_id = SE[n_blk * cutlass.Int32(BLOCK_N)]
                        if (e_id >= cutlass.Int32(0)) and (e_id < G_max):
                            # 64-row tile index: expert * (4 * n_blocks) + 2 * b_blk + cta_rank
                            tile_g64 = ((e_id * (n_blocks << cutlass.Int32(1)) + b_blk) << cutlass.Int32(1)) + cta_rank
                            tile_u64 = tile_g64 + (n_blocks << cutlass.Int32(1))
                            tWg_t = tWgg[(None, tile_g64, None)]
                            tWu_t = tWug[(None, tile_u64, None)]
                            tXg_t = tXgX[(None, n_blk, None)]
                            tSXg_t = tSXg[(None, n_blk, None)]
                            for kb in cutlass.range(kb_total, unroll=4):
                                pipe.producer_acquire(prod_state)
                                mbar_ptr = pipe.producer_get_barrier(prod_state)
                                st = prod_state.index
                                cute.copy(tma_w, tWg_t[(None, kb)], tWgs[(None, st)], tma_bar_ptr=mbar_ptr, cache_policy=w_cache_policy)
                                cute.copy(tma_w, tWu_t[(None, kb)], tWus[(None, st)], tma_bar_ptr=mbar_ptr, cache_policy=w_cache_policy)
                                cute.copy(tma_x, tXg_t[(None, kb)], tXsX[(None, st)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_sx, tSXg_t[(None, kb)], tSXs[(None, st)], tma_bar_ptr=mbar_ptr)
                                pipe.producer_commit(prod_state)
                                prod_state.advance()
                        blk_idx = blk_idx + num_clusters
                    pipe.producer_tail(prod_state)
            else:
                wg_u = cute.arch.make_warp_uniform(warp_idx >> cutlass.Int32(2))  # 0=gate, 1=up
                tid_wg = tidx & cutlass.Int32(127)
                thr_mma = tiled_mma.get_slice(cutlass.Int32(0))
                tCsWg = thr_mma.partition_A(sWg)
                tCsWu = thr_mma.partition_A(sWu)
                tCsX = thr_mma.partition_B(sX)
                tCrWg = tiled_mma.make_fragment_A(tCsWg)
                tCrWu = tiled_mma.make_fragment_A(tCsWu)
                tCrX = tiled_mma.make_fragment_B(tCsX)

                acc_shape = tiled_mma.partition_shape_C((ROWS_PER_CTA, BLOCK_N))
                acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                final_acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                r_sc0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                r_sc1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                num_k_sub = BK // 32

                scale_off_b = cutlass.Uint32((lane_idx & cutlass.Int32(3)) << cutlass.Int32(3))
                sSX_lane_base = smem_ptr_to_u32(storage.sSX.data_ptr()) + scale_off_b
                dq_base = smem_ptr_to_u32(storage.sDQ.data_ptr())
                amax_base = smem_ptr_to_u32(storage.sAmax.data_ptr())
                up_thr_base = smem_ptr_to_u32(storage.sUp.data_ptr()) + cutlass.Uint32(tid_wg << cutlass.Int32(2))
                peer_local = smem_ptr_to_u32(storage.sPeer.data_ptr())
                peer_rank = cutlass.Uint32(cta_rank ^ cutlass.Int32(1))
                peer_remote = mapa_cluster_u32(peer_local, peer_rank)
                xchg_remote = mapa_cluster_u32(xchg_local, peer_rank)

                j_0 = (warp_idx & cutlass.Int32(3)) * cutlass.Int32(16) + (lane_idx >> cutlass.Int32(2))
                tok_lo = (lane_idx & cutlass.Int32(3)) << cutlass.Int32(1)
                odd_row = ((lane_idx >> cutlass.Int32(2)) & cutlass.Int32(1)) != cutlass.Int32(0)
                floor_v = u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
                inv448 = u32_as_float(cutlass.Uint32(_INV_448_BITS))

                gDQ_tiled = cute.local_tile(gDQ_tma, (BLOCK_N, ROWS_PER_CTA), (None, None))
                tDsD, tDgD = cpasync.tma_partition(
                    tma_dq, cutlass.Int32(0), cute.make_layout(1),
                    cute.group_modes(sDQ, 0, 2), cute.group_modes(gDQ_tiled, 0, 2),
                )
                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)

                tile_cnt = cutlass.Int32(0)
                blk_idx = cluster_idx
                while blk_idx < total_blocks:
                    n_blk, b_blk = _swizzled_block_n16(
                        blk_idx, tiles_n, n_blocks,
                        grp_blocks, grp_mul, grp_sh1, grp_sh2,
                        last_m, last_mul, last_sh1, last_sh2,
                    )
                    n_global = n_blk * cutlass.Int32(BLOCK_N)
                    e_id = SE[n_global]
                    if (e_id >= cutlass.Int32(0)) and (e_id < G_max):
                        final_acc.fill(0.0)
                        sw_row_base = (e_id * (n_blocks << cutlass.Int32(1)) + b_blk + wg_u * n_blocks) * kb_total
                        peek = pipe.consumer_try_wait(cons_state)
                        for kb in cutlass.range(kb_total, unroll=4):
                            sw_v = SW[sw_row_base + kb]
                            pipe.consumer_wait(cons_state, peek)
                            st = cute.arch.make_warp_uniform(cons_state.index)
                            warpgroup.fence()
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                            if wg_u == cutlass.Int32(0):
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc, tCrWg[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                            else:
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc, tCrWu[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                            warpgroup.commit_group()
                            sx_st = sSX_lane_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                            for q in cutlass.range_constexpr(QUADS):
                                sx0, sx1 = lds_v2_f32(sx_st + cutlass.Uint32(q * 32))
                                r_sc0[q] = mul_rn_f32(sw_v, sx0)
                                r_sc1[q] = mul_rn_f32(sw_v, sx1)
                            fence_proxy_async_cta()
                            sync_warp()
                            warpgroup.wait_group(0)
                            pipe.consumer_release(cons_state)
                            cons_state.advance()
                            if kb + cutlass.Int32(1) < kb_total:
                                peek = pipe.consumer_try_wait(cons_state)
                            for q in cutlass.range_constexpr(QUADS):
                                s0 = r_sc0[q]
                                s1 = r_sc1[q]
                                final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])

                        if wg_u == cutlass.Int32(1):
                            if tile_cnt > cutlass.Int32(0):
                                named_barrier_sync(cutlass.Int32(3), cutlass.Int32(NUM_MATH_THREADS))
                            for q in cutlass.range_constexpr(QUADS):
                                sts_u32(
                                    up_thr_base + cutlass.Uint32((2 * q + 0) * 128 * 4),
                                    f32x2_to_bf16x2(final_acc[((0, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)]),
                                )
                                sts_u32(
                                    up_thr_base + cutlass.Uint32((2 * q + 1) * 128 * 4),
                                    f32x2_to_bf16x2(final_acc[((0, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)]),
                                )
                            named_barrier_arrive(cutlass.Int32(2), cutlass.Int32(NUM_MATH_THREADS))
                        else:
                            named_barrier_sync(cutlass.Int32(2), cutlass.Int32(NUM_MATH_THREADS))
                            r_h0 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                            r_h1 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                            r_ax0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            r_ax1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            for q in cutlass.range_constexpr(QUADS):
                                hh0 = silu2_mul_bf16x2(
                                    f32x2_to_bf16x2(final_acc[((0, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)]),
                                    lds_u32(up_thr_base + cutlass.Uint32((2 * q + 0) * 128 * 4)),
                                )
                                hh1 = silu2_mul_bf16x2(
                                    f32x2_to_bf16x2(final_acc[((0, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)]),
                                    lds_u32(up_thr_base + cutlass.Uint32((2 * q + 1) * 128 * 4)),
                                )
                                r_h0[q] = hh0
                                r_h1[q] = hh1
                                f00, f01 = unpack_bf16x2_to_f32_pair(hh0)
                                f10, f11 = unpack_bf16x2_to_f32_pair(hh1)
                                a0 = fmax_f32(fabs_f32(f00), fabs_f32(f10))
                                a1 = fmax_f32(fabs_f32(f01), fabs_f32(f11))
                                a0 = fmax_f32(a0, shfl_bfly_f32(a0, cutlass.Int32(4)))
                                a0 = fmax_f32(a0, shfl_bfly_f32(a0, cutlass.Int32(8)))
                                a0 = fmax_f32(a0, shfl_bfly_f32(a0, cutlass.Int32(16)))
                                a1 = fmax_f32(a1, shfl_bfly_f32(a1, cutlass.Int32(4)))
                                a1 = fmax_f32(a1, shfl_bfly_f32(a1, cutlass.Int32(8)))
                                a1 = fmax_f32(a1, shfl_bfly_f32(a1, cutlass.Int32(16)))
                                r_ax0[q] = a0
                                r_ax1[q] = a1
                            named_barrier_arrive(cutlass.Int32(3), cutlass.Int32(NUM_MATH_THREADS))

                            if lane_idx < cutlass.Int32(4):
                                w_base_b = amax_base + cutlass.Uint32((warp_idx * cutlass.Int32(BLOCK_N) + tok_lo) << cutlass.Int32(2))
                                for q in cutlass.range_constexpr(QUADS):
                                    sts_v2_f32(w_base_b + cutlass.Uint32(q * 32), r_ax0[q], r_ax1[q])
                            if tidx == cutlass.Int32(0):
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                            named_barrier_sync(cutlass.Int32(1), cutlass.Int32(128))

                            r_loc0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            r_loc1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            tok_amax_b = amax_base + cutlass.Uint32(tok_lo << cutlass.Int32(2))
                            for q in cutlass.range_constexpr(QUADS):
                                m0, m1 = lds_v2_f32(tok_amax_b + cutlass.Uint32(q * 32))
                                for w_i in cutlass.range_constexpr(1, 4):
                                    v0, v1 = lds_v2_f32(tok_amax_b + cutlass.Uint32((w_i * BLOCK_N + q * 8) * 4))
                                    m0 = fmax_f32(m0, v0)
                                    m1 = fmax_f32(m1, v1)
                                r_loc0[q] = m0
                                r_loc1[q] = m1

                            p_buf = tile_cnt & cutlass.Int32(1)
                            p_par = (tile_cnt >> cutlass.Int32(1)) & cutlass.Int32(1)
                            if warp_idx == cutlass.Int32(0) and lane_idx < cutlass.Int32(4):
                                rem_b = peer_remote + cutlass.Uint32((p_buf * cutlass.Int32(BLOCK_N) + tok_lo) << cutlass.Int32(2))
                                for q in cutlass.range_constexpr(QUADS):
                                    st_cluster_v2_f32(rem_b + cutlass.Uint32(q * 32), r_loc0[q], r_loc1[q])
                                mbar_arrive_cluster(xchg_remote + cutlass.Uint32(p_buf << cutlass.Int32(3)))
                            mbar_wait_cluster(xchg_local + cutlass.Uint32(p_buf << cutlass.Int32(3)), p_par)

                            r_qs0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            r_qs1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            r_dq0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            r_dq1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            loc_peer_b = peer_local + cutlass.Uint32((p_buf * cutlass.Int32(BLOCK_N) + tok_lo) << cutlass.Int32(2))
                            for q in cutlass.range_constexpr(QUADS):
                                pv0, pv1 = lds_v2_f32(loc_peer_b + cutlass.Uint32(q * 32))
                                am0 = fmax_f32(fmax_f32(r_loc0[q], pv0), floor_v)
                                am1 = fmax_f32(fmax_f32(r_loc1[q], pv1), floor_v)
                                r_qs0[q] = div_rn_f32(cutlass.Float32(448.0), am0)
                                r_qs1[q] = div_rn_f32(cutlass.Float32(448.0), am1)
                                r_dq0[q] = mul_rn_f32(am0, inv448)
                                r_dq1[q] = mul_rn_f32(am1, inv448)

                            col0_even = j_0 - (cutlass.Int32(1) if odd_row else cutlass.Int32(0))
                            tok_off_row = tok_lo + (cutlass.Int32(1) if odd_row else cutlass.Int32(0))
                            for q in cutlass.range_constexpr(QUADS):
                                qs0 = r_qs0[q]
                                qs1 = r_qs1[q]
                                tok_q = cutlass.Int32(q * 8) + tok_off_row
                                for s_c in cutlass.range_constexpr(2):
                                    f0, f1 = unpack_bf16x2_to_f32_pair(r_h0[q] if cutlass.const_expr(s_c == 0) else r_h1[q])
                                    qv = fp8x2_from_floats(mul_rn_f32(f0, qs0), mul_rn_f32(f1, qs1))
                                    send_b = (qv & cutlass.Uint32(0xFF)) if odd_row else (qv >> cutlass.Uint32(8))
                                    recv_b = shfl_bfly_u32(send_b, cutlass.Int32(4))
                                    pair16 = (
                                        (recv_b | (qv & cutlass.Uint32(0xFF00)))
                                        if odd_row
                                        else ((qv & cutlass.Uint32(0xFF)) | (recv_b << cutlass.Uint32(8)))
                                    )
                                    sts_u16(
                                        dq_base + cutlass.Uint32((tok_q << cutlass.Int32(6)) + col0_even + cutlass.Int32(s_c * 8)),
                                        cutlass.Uint16(pair16),
                                    )

                            if cta_rank == cutlass.Int32(0) and warp_idx == cutlass.Int32(0) and lane_idx < cutlass.Int32(4):
                                sd_base64 = cutlass.Int64(b_blk) * cutlass.Int64(sd_ld) + cutlass.Int64(n_global + tok_lo)
                                for q in cutlass.range_constexpr(QUADS):
                                    stg_v2_f32(SD.iterator + sd_base64 + cutlass.Int64(q * 8), r_dq0[q], r_dq1[q])

                            cute.arch.fence_view_async_shared()
                            named_barrier_sync(cutlass.Int32(1), cutlass.Int32(128))
                            if tidx == cutlass.Int32(0):
                                cute.copy(
                                    tma_dq, tDsD[(None, 0)],
                                    tDgD[(None, n_blk, (b_blk << cutlass.Int32(1)) + cta_rank)],
                                )
                                cute.arch.cp_async_bulk_commit_group()
                        tile_cnt = tile_cnt + cutlass.Int32(1)
                    blk_idx = blk_idx + num_clusters

                if wg_u == cutlass.Int32(1) and tile_cnt > cutlass.Int32(0):
                    named_barrier_sync(cutlass.Int32(3), cutlass.Int32(NUM_MATH_THREADS))
                if tidx == cutlass.Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

    tag = f"moe_contig_swapab_swiglu_split_{ROWS_PER_CTA}x{BLOCK_N}_s{NUM_STAGES}_sm90"
    MoeContigSwapAbSwigluSplitSm90.__name__ = tag
    MoeContigSwapAbSwigluSplitSm90.__qualname__ = tag
    return MoeContigSwapAbSwigluSplitSm90()
