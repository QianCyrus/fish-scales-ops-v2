"""Hopper (sm_90a) MoE Family 3: Swap-AB GroupedContiguous WGMMA GEMM.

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
    f32x2_to_bf16x2,
    fence_proxy_async_cta,
    fma_rn_f32,
    lds_v2_f32,
    mul_rn_f32,
    pdl_wait_fence,
    smem_ptr_to_u32,
    stmatrix_x4_trans_b16,
    sync_warp,
)
from .moe_grouped_normal import _swizzled_block_n16

# Family 3: Swap-AB GroupedContiguous (W=A 128, X=B BLOCK_N in {16, 32, 64})
# =============================================================================

def make_moe_contig_swapab_sm90(
    BLOCK_N: int = 16,
    NUM_STAGES: int = 8,
    CTAS_PER_SM: int = 1,
    TWO_SETS: bool = True,
):
    """Factory for sm_90a Swap-AB GroupedContiguous GEMM (1-CTA & 2-CTA/SM)."""
    assert BLOCK_N in (16, 32, 64)
    assert CTAS_PER_SM in (1, 2)
    BM = 128
    BK = 128
    NUM_MATH_THREADS = 256
    NUM_THREADS = 384
    QUADS = BLOCK_N // 8
    USE_SETREG = (CTAS_PER_SM == 1)
    PRODUCER_REGS = 40
    MATH_REGS = 232
    SFA_STAGE_STRIDE = 32 if BLOCK_N <= 32 else 64  # 128B-aligned TMA destination per stage

    class MoeContigSwapAbSm90:
        @cute.jit
        def __call__(
            self,
            W: cute.Tensor,            # [G * N, K] fp8 (WGMMA A)
            X: cute.Tensor,            # [P_max, K] fp8 (WGMMA B)
            SW: cute.Tensor,           # [G * (N//128) * kb] f32
            SX: cute.Tensor,           # [sfa_ld, kb] f32 col-major
            SE: cute.Tensor,           # sorted_expert_ids [P_max] i32
            D: cute.Tensor,            # [P_max, N] bf16
            P_max: cutlass.Int32,
            N: cutlass.Int32,
            K: cutlass.Int32,
            grid_x: cutlass.Int32,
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
                (2, 1, 1),
                (64, BLOCK_N),
            )
            sW_layout = hh.make_smem_layout_a(
                LayoutEnum.ROW_MAJOR, (BM, BLOCK_N, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sX_layout = hh.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (BM, BLOCK_N, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sSX_layout = cute.make_layout((BLOCK_N, 1, NUM_STAGES), stride=(1, BLOCK_N, SFA_STAGE_STRIDE))
            sD_layout = cute.make_layout((BLOCK_N, BM, 1), stride=(BM, 1, BLOCK_N * BM))

            tma_w, gW_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), W, cute.select(sW_layout, mode=[0, 1]), (BM, BK), num_multicast=1,
            )
            tma_x, gX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), X, cute.select(sX_layout, mode=[0, 1]), (BLOCK_N, BK), num_multicast=1,
            )
            tma_sx, gSX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), SX, cute.select(sSX_layout, mode=[0, 1]), (BLOCK_N, 1), num_multicast=1,
            )
            tma_d, gD_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), D, cute.select(sD_layout, mode=[0, 1]), (BLOCK_N, BM), num_multicast=1,
            )

            @cute.struct
            class SharedStorage:
                sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                sW: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NUM_STAGES * SFA_STAGE_STRIDE], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            # Round dynamic SMEM up to 1024B multiple so CTA 1's 128B swizzle phase stays aligned at 2 CTAs/SM
            smem_bytes = ((SharedStorage.size_in_bytes() + 1023) // 1024) * 1024
            assert CTAS_PER_SM * (smem_bytes + 1024) <= 232448, f"SwapAB SMEM {smem_bytes}x{CTAS_PER_SM} exceeds 232448"

            G_max = cutlass.Int32(W.shape[0]) // N
            if pdl != cutlass.Int32(0):
                self._kernel(
                    tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_d, gD_tma,
                    SW, SE, P_max, N, K, G_max,
                    grp_blocks, grp_mul, grp_sh1, grp_sh2, last_m, last_mul, last_sh1, last_sh2,
                    w_cache_policy, pdl, tiled_mma, sW_layout, sX_layout, sSX_layout, sD_layout,
                ).launch(
                    grid=[grid_x, 1, 1],
                    block=[NUM_THREADS, 1, 1],
                    smem=smem_bytes,
                    stream=stream,
                    use_pdl=True,
                    min_blocks_per_mp=CTAS_PER_SM,
                    preferred_smem_carveout=100 if CTAS_PER_SM > 1 else None,
                )
            else:
                self._kernel(
                    tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_d, gD_tma,
                    SW, SE, P_max, N, K, G_max,
                    grp_blocks, grp_mul, grp_sh1, grp_sh2, last_m, last_mul, last_sh1, last_sh2,
                    w_cache_policy, pdl, tiled_mma, sW_layout, sX_layout, sSX_layout, sD_layout,
                ).launch(
                    grid=[grid_x, 1, 1],
                    block=[NUM_THREADS, 1, 1],
                    smem=smem_bytes,
                    stream=stream,
                    use_pdl=False,
                    min_blocks_per_mp=CTAS_PER_SM,
                    preferred_smem_carveout=100 if CTAS_PER_SM > 1 else None,
                )

        @cute.kernel
        def _kernel(
            self,
            tma_w: cute.CopyAtom, gW_tma: cute.Tensor,
            tma_x: cute.CopyAtom, gX_tma: cute.Tensor,
            tma_sx: cute.CopyAtom, gSX_tma: cute.Tensor,
            tma_d: cute.CopyAtom, gD_tma: cute.Tensor,
            SW: cute.Tensor,
            SE: cute.Tensor,
            P_max: cutlass.Int32,
            N: cutlass.Int32,
            K: cutlass.Int32,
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
            sD_layout: cute.Layout,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdimx, _, _ = cute.arch.grid_dim()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & cutlass.Int32(31)

            @cute.struct
            class SharedStorage:
                sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                sW: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NUM_STAGES * SFA_STAGE_STRIDE], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sW = storage.sW.get_tensor(sW_layout.outer, swizzle=sW_layout.inner)
            sX = storage.sX.get_tensor(sX_layout.outer, swizzle=sX_layout.inner)
            sSX = storage.sSX.get_tensor(sSX_layout)
            sD = storage.sD.get_tensor(sD_layout)

            if warp_idx == cutlass.Int32(8):
                cpasync.prefetch_descriptor(tma_w)
                cpasync.prefetch_descriptor(tma_x)
                cpasync.prefetch_descriptor(tma_sx)
                cpasync.prefetch_descriptor(tma_d)

            tma_tx_bytes = BM * BK + BLOCK_N * BK + BLOCK_N * 4
            pipe = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_arr.data_ptr(),
                num_stages=NUM_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                tx_count=tma_tx_bytes,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                mcast_mode_mn=(1, 1),
                enable_multicast_signaling=False,
                defer_sync=True,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            if pdl != cutlass.Int32(0):
                pdl_wait_fence()

            kb_total = K >> cutlass.Int32(7)
            tiles_m = N >> cutlass.Int32(7)          # weight N / 128
            tiles_n = (P_max + cutlass.Int32(BLOCK_N - 1)) // cutlass.Int32(BLOCK_N)
            total_blocks = tiles_m * tiles_n

            if warp_idx >= cutlass.Int32(8):
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_decrease(PRODUCER_REGS)
                if warp_idx == cutlass.Int32(8):
                    gW_tiled = cute.local_tile(gW_tma, (BM, BK), (None, None))
                    gX_tiled = cute.local_tile(gX_tma, (BLOCK_N, BK), (None, None))
                    gSX_tiled = cute.local_tile(gSX_tma, (BLOCK_N, 1), (None, None))
                    tWsW, tWgW = cpasync.tma_partition(
                        tma_w, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sW, 0, 2), cute.group_modes(gW_tiled, 0, 2),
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
                    blk_idx = bidx
                    while blk_idx < total_blocks:
                        n_blk, m_blk = _swizzled_block_n16(
                            blk_idx, tiles_n, tiles_m,
                            grp_blocks, grp_mul, grp_sh1, grp_sh2,
                            last_m, last_mul, last_sh1, last_sh2,
                        )
                        e_id = SE[n_blk * cutlass.Int32(BLOCK_N)]
                        if (e_id >= cutlass.Int32(0)) and (e_id < G_max):
                            tWgW_t = tWgW[(None, e_id * tiles_m + m_blk, None)]
                            tXgX_t = tXgX[(None, n_blk, None)]
                            tSXg_t = tSXg[(None, n_blk, None)]
                            for kb in cutlass.range(kb_total, unroll=4):
                                pipe.producer_acquire(prod_state)
                                mbar_ptr = pipe.producer_get_barrier(prod_state)
                                st = prod_state.index
                                cute.copy(tma_w, tWgW_t[(None, kb)], tWsW[(None, st)], tma_bar_ptr=mbar_ptr, cache_policy=w_cache_policy)
                                cute.copy(tma_x, tXgX_t[(None, kb)], tXsX[(None, st)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_sx, tSXg_t[(None, kb)], tSXs[(None, st)], tma_bar_ptr=mbar_ptr)
                                pipe.producer_commit(prod_state)
                                prod_state.advance()
                        blk_idx = blk_idx + gdimx
                    pipe.producer_tail(prod_state)
            else:
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_increase(MATH_REGS)
                wg_u = cute.arch.make_warp_uniform(warp_idx >> cutlass.Int32(2))
                thr_mma = tiled_mma.get_slice(wg_u * cutlass.Int32(128))
                tCsW = thr_mma.partition_A(sW)
                tCsX = thr_mma.partition_B(sX)
                tCrW = tiled_mma.make_fragment_A(tCsW)
                tCrX = tiled_mma.make_fragment_B(tCsX)

                acc_shape = tiled_mma.partition_shape_C((BM, BLOCK_N))
                acc0 = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                acc1 = cute.make_rmem_tensor(acc_shape, cutlass.Float32) if cutlass.const_expr(TWO_SETS) else acc0
                final_acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                r_sc0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                r_sc1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                num_k_sub = BK // 32

                scale_off_b = cutlass.Uint32(((lane_idx & cutlass.Int32(3)) << cutlass.Int32(3)))  # (lane%4)*2*4 bytes
                sSX_lane_base = smem_ptr_to_u32(storage.sSX.data_ptr()) + scale_off_b
                sD_base = smem_ptr_to_u32(storage.sD.data_ptr())
                math_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NUM_MATH_THREADS)
                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)
                release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)

                gD_tiled = cute.local_tile(gD_tma, (BLOCK_N, BM), (None, None))
                tDsD, tDgD = cpasync.tma_partition(
                    tma_d, cutlass.Int32(0), cute.make_layout(1),
                    cute.group_modes(sD, 0, 2), cute.group_modes(gD_tiled, 0, 2),
                )
                tid_off = cutlass.Int32(0)
                if lane_idx < cutlass.Int32(8):
                    tid_off = lane_idx * cutlass.Int32(BM)
                elif lane_idx < cutlass.Int32(16):
                    tid_off = (lane_idx - cutlass.Int32(8)) * cutlass.Int32(BM) + cutlass.Int32(8)
                elif lane_idx < cutlass.Int32(24):
                    tid_off = (lane_idx - cutlass.Int32(8)) * cutlass.Int32(BM)
                else:
                    tid_off = (lane_idx - cutlass.Int32(16)) * cutlass.Int32(BM) + cutlass.Int32(8)
                stsm_lane_bytes = cutlass.Uint32((warp_idx * cutlass.Int32(16) + tid_off) << cutlass.Int32(1))

                blk_idx = bidx
                while blk_idx < total_blocks:
                    n_blk, m_blk = _swizzled_block_n16(
                        blk_idx, tiles_n, tiles_m,
                        grp_blocks, grp_mul, grp_sh1, grp_sh2,
                        last_m, last_mul, last_sh1, last_sh2,
                    )
                    e_id = SE[n_blk * cutlass.Int32(BLOCK_N)]
                    if (e_id >= cutlass.Int32(0)) and (e_id < G_max):
                        final_acc.fill(0.0)
                        sw_row_base = (e_id * tiles_m + m_blk) * kb_total

                        if cutlass.const_expr(TWO_SETS):
                            K_CHUNK = 4
                            n_full = (kb_total // cutlass.Int32(K_CHUNK)) * cutlass.Int32(K_CHUNK)
                            kb_base = cutlass.Int32(0)
                            while kb_base < n_full:
                                peek = pipe.consumer_try_wait(cons_state)
                                for c in cutlass.range_constexpr(K_CHUNK):
                                    cur_kb = kb_base + cutlass.Int32(c)
                                    acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                    acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                    sw_v = SW[sw_row_base + cur_kb]
                                    pipe.consumer_wait(cons_state, peek)
                                    st = cute.arch.make_warp_uniform(cons_state.index)
                                    sx_st = sSX_lane_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc_cur, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_cur)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    if cutlass.const_expr(c > 0):
                                        warpgroup.wait_group(1)
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                        release_state.advance()
                                        if cutlass.const_expr(c + 1 < K_CHUNK):
                                            peek = pipe.consumer_try_wait(cons_state)
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = r_sc0[q]
                                            s1 = r_sc1[q]
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    else:
                                        peek = pipe.consumer_try_wait(cons_state)
                                    for q in cutlass.range_constexpr(QUADS):
                                        sx0, sx1 = lds_v2_f32(sx_st + cutlass.Uint32(q * 32))
                                        r_sc0[q] = mul_rn_f32(sw_v, sx0)
                                        r_sc1[q] = mul_rn_f32(sw_v, sx1)
                                warpgroup.wait_group(0)
                                fence_proxy_async_cta()
                                sync_warp()
                                pipe.consumer_release(release_state)
                                release_state.advance()
                                for q in cutlass.range_constexpr(QUADS):
                                    s0 = r_sc0[q]
                                    s1 = r_sc1[q]
                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                kb_base = kb_base + cutlass.Int32(K_CHUNK)
                            if kb_base + cutlass.Int32(2) <= kb_total:
                                peek = pipe.consumer_try_wait(cons_state)
                                for c in cutlass.range_constexpr(2):
                                    cur_kb = kb_base + cutlass.Int32(c)
                                    acc_cur = acc0 if cutlass.const_expr(c == 0) else acc1
                                    sw_v = SW[sw_row_base + cur_kb]
                                    pipe.consumer_wait(cons_state, peek)
                                    st = cute.arch.make_warp_uniform(cons_state.index)
                                    sx_st = sSX_lane_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc_cur, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_cur)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    if cutlass.const_expr(c == 1):
                                        warpgroup.wait_group(1)
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                        release_state.advance()
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = r_sc0[q]
                                            s1 = r_sc1[q]
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    else:
                                        peek = pipe.consumer_try_wait(cons_state)
                                    for q in cutlass.range_constexpr(QUADS):
                                        sx0, sx1 = lds_v2_f32(sx_st + cutlass.Uint32(q * 32))
                                        r_sc0[q] = mul_rn_f32(sw_v, sx0)
                                        r_sc1[q] = mul_rn_f32(sw_v, sx1)
                                warpgroup.wait_group(0)
                                fence_proxy_async_cta()
                                sync_warp()
                                pipe.consumer_release(release_state)
                                release_state.advance()
                                for q in cutlass.range_constexpr(QUADS):
                                    s0 = r_sc0[q]
                                    s1 = r_sc1[q]
                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                kb_base = kb_base + cutlass.Int32(2)
                            while kb_base < kb_total:
                                sw_v = SW[sw_row_base + kb_base]
                                pipe.consumer_wait(cons_state)
                                st = cute.arch.make_warp_uniform(cons_state.index)
                                warpgroup.fence()
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc0, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc0)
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
                                pipe.consumer_release(release_state)
                                release_state.advance()
                                cons_state.advance()
                                for q in cutlass.range_constexpr(QUADS):
                                    s0 = r_sc0[q]
                                    s1 = r_sc1[q]
                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                kb_base = kb_base + cutlass.Int32(1)
                        else:
                            UNROLL_K = 2 if CTAS_PER_SM == 2 else 4
                            peek = pipe.consumer_try_wait(cons_state)
                            for kb in cutlass.range(kb_total, unroll=UNROLL_K):
                                sw_v = SW[sw_row_base + kb]
                                pipe.consumer_wait(cons_state, peek)
                                st = cute.arch.make_warp_uniform(cons_state.index)
                                warpgroup.fence()
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc0, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc0)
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
                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])

                        if tidx == cutlass.Int32(0):
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        math_bar.arrive_and_wait()
                        for i in cutlass.range_constexpr(QUADS // 2):
                            q0 = i * 2
                            q1 = q0 + 1
                            r0 = f32x2_to_bf16x2(final_acc[((0, 0, q0), 0, 0)], final_acc[((1, 0, q0), 0, 0)])
                            r1 = f32x2_to_bf16x2(final_acc[((0, 1, q0), 0, 0)], final_acc[((1, 1, q0), 0, 0)])
                            r2 = f32x2_to_bf16x2(final_acc[((0, 0, q1), 0, 0)], final_acc[((1, 0, q1), 0, 0)])
                            r3 = f32x2_to_bf16x2(final_acc[((0, 1, q1), 0, 0)], final_acc[((1, 1, q1), 0, 0)])
                            stmatrix_x4_trans_b16(
                                sD_base + stsm_lane_bytes + cutlass.Uint32(i * 16 * BM * 2),
                                r0, r1, r2, r3,
                            )
                        cute.arch.fence_view_async_shared()
                        math_bar.arrive_and_wait()
                        if tidx == cutlass.Int32(0):
                            cute.copy(tma_d, tDsD[(None, 0)], tDgD[(None, n_blk, m_blk)])
                            cute.arch.cp_async_bulk_commit_group()
                    blk_idx = blk_idx + gdimx

                if tidx == cutlass.Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                math_bar.arrive_and_wait()

    tag = f"moe_contig_swapab_{BM}x{BLOCK_N}_s{NUM_STAGES}_c{CTAS_PER_SM}_sm90"
    MoeContigSwapAbSm90.__name__ = tag
    MoeContigSwapAbSm90.__qualname__ = tag
    return MoeContigSwapAbSm90()
