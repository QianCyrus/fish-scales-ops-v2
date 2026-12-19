"""Hopper (sm_90a) MoE Family 2: 2-WG Contiguous FC1 (BF16 & fused SwiGLU + 1x128 FP8).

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
    fence_proxy_async_cta,
    fma_rn_f32,
    fmax_f32,
    fp8x2_from_floats,
    lds_f32,
    lds_v4_u32,
    mul_rn_f32,
    pdl_wait_fence,
    shfl_bfly_f32,
    silu2_mul_bf16x2,
    smem_ptr_to_u32,
    sts_f32,
    sts_u16,
    sts_v4_u32,
    sync_warp,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from .moe_grouped_normal import (
    _FLOOR_F32_BITS,
    _INV_448_BITS,
    _dq_swizzle_128b_offset,
    _swizzled_block_n16,
)

# Family 2: 2-WG Contiguous FC1 (BF16 & Bit-Exact Fused SwiGLU + 1x128 FP8)
# =============================================================================

def make_moe_contig_2wg_sm90(FUSED_SWIGLU: bool = False, NUM_STAGES: int = 4):
    """Factory for sm_90a 2-WG contiguous FC1 (gate=WG0, up=WG1, shared sA/sSFA)."""
    BM = 64
    BN = 128
    BK = 128
    NUM_MATH_THREADS = 256
    NUM_THREADS = 384
    PRODUCER_REGS = 40
    MATH_REGS = 232

    class MoeContig2wgSm90:
        @cute.jit
        def __call__(
            self,
            A: cute.Tensor,          # [P_max, K] fp8
            B: cute.Tensor,          # [G * 2 * I, K] fp8
            SA: cute.Tensor,         # [sfa_ld, kb] f32 col-major
            SB: cute.Tensor,         # [G * (2*I//128) * kb] f32
            SE: cute.Tensor,         # sorted_expert_ids [P_max] i32
            OUT: cute.Tensor,        # fused: DQ [P_max, I] fp8 | unfused: D [P_max, 2*I] bf16
            SD: cute.Tensor,         # fused: [I//128 * sd_ld] f32 | unfused: dummy [1] f32
            P_max: cutlass.Int32,
            I_dim: cutlass.Int32,    # half of N (I % 128 == 0)
            K: cutlass.Int32,
            sd_ld: cutlass.Int32,
            grid_x: cutlass.Int32,
            grp_blocks: cutlass.Int32,
            grp_mul: cutlass.Int32,
            grp_sh1: cutlass.Int32,
            grp_sh2: cutlass.Int32,
            last_n: cutlass.Int32,
            last_mul: cutlass.Int32,
            last_sh1: cutlass.Int32,
            last_sh2: cutlass.Int32,
            pdl: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            # 1-WG MMA atom (each of the 2 math WGs runs an independent 64x128 WGMMA on gate/up)
            tiled_mma = hh.make_trivial_tiled_mma(
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (1, 1, 1),
                (64, BN),
            )
            sA_layout = hh.make_smem_layout_a(
                LayoutEnum.ROW_MAJOR, (BM, BN, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sB_layout = hh.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (BM, BN, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sSFA_layout = cute.make_layout((BM, 1, NUM_STAGES), stride=(1, BM, BM))

            if cutlass.const_expr(FUSED_SWIGLU):
                sOut_layout = cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BM, BN, 1), stride=(BN, 1, BM * BN))
                )
                tma_out, gOut_tma = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(), OUT, cute.select(sOut_layout, mode=[0, 1]), (BM, BN), num_multicast=1,
                )
            else:
                sOut_layout = hh.make_smem_layout_epi(
                    cutlass.BFloat16, LayoutEnum.ROW_MAJOR, (BM, 64), 4
                )
                tma_out, gOut_tma = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    OUT, cute.select(sOut_layout, mode=[0, 1]), (BM, 64), num_multicast=1,
                )

            tma_a, gA_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), A, cute.select(sA_layout, mode=[0, 1]), (BM, BK), num_multicast=1,
            )
            tma_b, gB_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), B, cute.select(sB_layout, mode=[0, 1]), (BN, BK), num_multicast=1,
            )
            tma_sfa, gSFA_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), SA, cute.select(sSFA_layout, mode=[0, 1]), (BM, 1), num_multicast=1,
            )

            XCHG_U32 = (2 * 128 * 16) if FUSED_SWIGLU else 4
            AMAX_F32 = (2 * BM) if FUSED_SWIGLU else 4

            @cute.struct
            class SharedStorage:
                sOut: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float8E4M3FN if FUSED_SWIGLU else cutlass.BFloat16,
                        cute.cosize(sOut_layout),
                    ],
                    1024,
                ]
                sXchg: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, XCHG_U32], 128]
                sA: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sA_layout)], 1024]
                sBg: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sB_layout)], 1024]
                sBu: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sB_layout)], 1024]
                sSFA: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NUM_STAGES * BM], 128]
                sAmax: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, AMAX_F32], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            smem_bytes = SharedStorage.size_in_bytes()
            assert smem_bytes <= 232448, f"2wg SMEM {smem_bytes} > 232448 (fused={FUSED_SWIGLU}, s={NUM_STAGES})"

            G_max = cutlass.Int32(B.shape[0]) // (I_dim << cutlass.Int32(1))
            if pdl != cutlass.Int32(0):
                self._kernel(
                    tma_a, gA_tma, tma_b, gB_tma, tma_sfa, gSFA_tma, tma_out, gOut_tma,
                    SB, SE, SD, P_max, I_dim, K, sd_ld, G_max,
                    grp_blocks, grp_mul, grp_sh1, grp_sh2, last_n, last_mul, last_sh1, last_sh2, pdl,
                    tiled_mma, sA_layout, sB_layout, sSFA_layout, sOut_layout,
                ).launch(
                    grid=[grid_x, 1, 1],
                    block=[NUM_THREADS, 1, 1],
                    smem=smem_bytes,
                    stream=stream,
                    use_pdl=True,
                    min_blocks_per_mp=1,
                )
            else:
                self._kernel(
                    tma_a, gA_tma, tma_b, gB_tma, tma_sfa, gSFA_tma, tma_out, gOut_tma,
                    SB, SE, SD, P_max, I_dim, K, sd_ld, G_max,
                    grp_blocks, grp_mul, grp_sh1, grp_sh2, last_n, last_mul, last_sh1, last_sh2, pdl,
                    tiled_mma, sA_layout, sB_layout, sSFA_layout, sOut_layout,
                ).launch(
                    grid=[grid_x, 1, 1],
                    block=[NUM_THREADS, 1, 1],
                    smem=smem_bytes,
                    stream=stream,
                    use_pdl=False,
                    min_blocks_per_mp=1,
                )

        @cute.kernel
        def _kernel(
            self,
            tma_a: cute.CopyAtom, gA_tma: cute.Tensor,
            tma_b: cute.CopyAtom, gB_tma: cute.Tensor,
            tma_sfa: cute.CopyAtom, gSFA_tma: cute.Tensor,
            tma_out: cute.CopyAtom, gOut_tma: cute.Tensor,
            SB: cute.Tensor,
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
            last_n: cutlass.Int32,
            last_mul: cutlass.Int32,
            last_sh1: cutlass.Int32,
            last_sh2: cutlass.Int32,
            pdl: cutlass.Int32,
            tiled_mma: cute.TiledMma,
            sA_layout: cute.ComposedLayout,
            sB_layout: cute.ComposedLayout,
            sSFA_layout: cute.Layout,
            sOut_layout: cute.ComposedLayout,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdimx, _, _ = cute.arch.grid_dim()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & cutlass.Int32(31)

            XCHG_U32 = (2 * 128 * 16) if FUSED_SWIGLU else 4
            AMAX_F32 = (2 * BM) if FUSED_SWIGLU else 4

            @cute.struct
            class SharedStorage:
                sOut: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float8E4M3FN if FUSED_SWIGLU else cutlass.BFloat16,
                        cute.cosize(sOut_layout),
                    ],
                    1024,
                ]
                sXchg: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, XCHG_U32], 128]
                sA: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sA_layout)], 1024]
                sBg: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sB_layout)], 1024]
                sBu: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sB_layout)], 1024]
                sSFA: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NUM_STAGES * BM], 128]
                sAmax: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, AMAX_F32], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
            sBg = storage.sBg.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
            sBu = storage.sBu.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
            sSFA = storage.sSFA.get_tensor(sSFA_layout)
            sOut = storage.sOut.get_tensor(sOut_layout.outer, swizzle=sOut_layout.inner)

            if warp_idx == cutlass.Int32(8):
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_b)
                cpasync.prefetch_descriptor(tma_sfa)
                cpasync.prefetch_descriptor(tma_out)

            tma_tx_bytes = BM * BK + 2 * BN * BK + BM * 4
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
            n_blocks = I_dim >> cutlass.Int32(7)  # I / 128 SwiGLU blocks
            tiles_m = (P_max + cutlass.Int32(63)) >> cutlass.Int32(6)
            total_blocks = tiles_m * n_blocks

            if warp_idx >= cutlass.Int32(8):
                cute.arch.setmaxregister_decrease(PRODUCER_REGS)
                if warp_idx == cutlass.Int32(8):
                    gA_tiled = cute.local_tile(gA_tma, (BM, BK), (None, None))
                    gB_tiled = cute.local_tile(gB_tma, (BN, BK), (None, None))
                    gSFA_tiled = cute.local_tile(gSFA_tma, (BM, 1), (None, None))
                    tAsA, tAgA = cpasync.tma_partition(
                        tma_a, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sA, 0, 2), cute.group_modes(gA_tiled, 0, 2),
                    )
                    tBgsB, tBggB = cpasync.tma_partition(
                        tma_b, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sBg, 0, 2), cute.group_modes(gB_tiled, 0, 2),
                    )
                    tBusB, tBugB = cpasync.tma_partition(
                        tma_b, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sBu, 0, 2), cute.group_modes(gB_tiled, 0, 2),
                    )
                    tSFAsSFA, tSFAgSFA = cpasync.tma_partition(
                        tma_sfa, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sSFA, 0, 2), cute.group_modes(gSFA_tiled, 0, 2),
                    )
                    prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NUM_STAGES)
                    blk_idx = bidx
                    while blk_idx < total_blocks:
                        m_blk, b_blk = _swizzled_block_n16(
                            blk_idx, tiles_m, n_blocks,
                            grp_blocks, grp_mul, grp_sh1, grp_sh2,
                            last_n, last_mul, last_sh1, last_sh2,
                        )
                        e_id = SE[m_blk << cutlass.Int32(6)]
                        if (e_id >= cutlass.Int32(0)) and (e_id < G_max):
                            tile_g = (e_id * (n_blocks << cutlass.Int32(1))) + b_blk
                            tile_u = tile_g + n_blocks
                            tAgA_t = tAgA[(None, m_blk, None)]
                            tBg_t = tBggB[(None, tile_g, None)]
                            tBu_t = tBugB[(None, tile_u, None)]
                            tSFA_t = tSFAgSFA[(None, m_blk, None)]
                            for kb in cutlass.range(kb_total, unroll=4):
                                pipe.producer_acquire(prod_state)
                                mbar_ptr = pipe.producer_get_barrier(prod_state)
                                st = prod_state.index
                                cute.copy(tma_a, tAgA_t[(None, kb)], tAsA[(None, st)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_b, tBg_t[(None, kb)], tBgsB[(None, st)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_b, tBu_t[(None, kb)], tBusB[(None, st)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_sfa, tSFA_t[(None, kb)], tSFAsSFA[(None, st)], tma_bar_ptr=mbar_ptr)
                                pipe.producer_commit(prod_state)
                                prod_state.advance()
                        blk_idx = blk_idx + gdimx
                    pipe.producer_tail(prod_state)
            else:
                cute.arch.setmaxregister_increase(MATH_REGS)
                wg_u = cute.arch.make_warp_uniform(warp_idx >> cutlass.Int32(2))
                w_in_wg = warp_idx & cutlass.Int32(3)
                wg_tid = tidx & cutlass.Int32(127)
                r0 = w_in_wg * cutlass.Int32(16) + (lane_idx >> cutlass.Int32(2))
                r1 = r0 + cutlass.Int32(8)

                thr_mma = tiled_mma.get_slice(cutlass.Int32(0))
                tCsA = thr_mma.partition_A(sA)
                tCsBg = thr_mma.partition_B(sBg)
                tCsBu = thr_mma.partition_B(sBu)
                tCrA = tiled_mma.make_fragment_A(tCsA)
                tCrBg = tiled_mma.make_fragment_B(tCsBg)
                tCrBu = tiled_mma.make_fragment_B(tCsBu)

                acc_shape = tiled_mma.partition_shape_C((BM, BN))
                acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                final_acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                num_groups = 16
                num_k_sub = BK // 32

                sSFA_r0_base = smem_ptr_to_u32(storage.sSFA.data_ptr()) + cutlass.Uint32(r0 << cutlass.Int32(2))
                math_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NUM_MATH_THREADS)
                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)

                if cutlass.const_expr(FUSED_SWIGLU):
                    gOut_tiled = cute.local_tile(gOut_tma, (BM, BN), (None, None))
                    tDsD, tDgD = cpasync.tma_partition(
                        tma_out, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sOut, 0, 2), cute.group_modes(gOut_tiled, 0, 2),
                    )
                    dq_base = smem_ptr_to_u32(storage.sOut.data_ptr())
                    xchg_base = smem_ptr_to_u32(storage.sXchg.data_ptr())
                    amax_base = smem_ptr_to_u32(storage.sAmax.data_ptr())
                    floor_v = u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
                    inv448 = u32_as_float(cutlass.Uint32(_INV_448_BITS))
                else:
                    gOut_tiled = cute.local_tile(gOut_tma, (BM, 64), (None, None))
                    tDsD, tDgD = cpasync.tma_partition(
                        tma_out, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sOut, 0, 2), cute.group_modes(gOut_tiled, 0, 2),
                    )
                    tiled_mma_epi = hh.make_trivial_tiled_mma(
                        cutlass.Float8E4M3FN,
                        cutlass.Float8E4M3FN,
                        OperandMajorMode.K,
                        OperandMajorMode.K,
                        cutlass.Float32,
                        (1, 1, 1),
                        (64, 64),
                    )
                    copy_atom_r2s = hh.get_smem_store_op(
                        LayoutEnum.ROW_MAJOR, cutlass.BFloat16, cutlass.Float32
                    )
                    tiled_copy_r2s = cute.make_tiled_copy_C(copy_atom_r2s, tiled_mma_epi)
                    thr_copy_r2s = tiled_copy_r2s.get_slice(wg_tid)
                    tRS_sD_all = thr_copy_r2s.partition_D(sOut)
                    rD_bf16 = cute.make_rmem_tensor(tiled_mma_epi.partition_shape_C((BM, 64)), cutlass.BFloat16)
                    tRS_rD = thr_copy_r2s.retile(rD_bf16)

                blk_idx = bidx
                while blk_idx < total_blocks:
                    m_blk, b_blk = _swizzled_block_n16(
                        blk_idx, tiles_m, n_blocks,
                        grp_blocks, grp_mul, grp_sh1, grp_sh2,
                        last_n, last_mul, last_sh1, last_sh2,
                    )
                    m_global = m_blk << cutlass.Int32(6)
                    e_id = SE[m_global]
                    if (e_id >= cutlass.Int32(0)) and (e_id < G_max):
                        final_acc.fill(0.0)
                        sb_row = (e_id * (n_blocks << cutlass.Int32(1)) + b_blk + wg_u * n_blocks) * kb_total
                        peek = pipe.consumer_try_wait(cons_state)
                        for kb in cutlass.range(kb_total, unroll=4):
                            sb0 = SB[sb_row + kb]
                            pipe.consumer_wait(cons_state, peek)
                            st = cute.arch.make_warp_uniform(cons_state.index)
                            warpgroup.fence()
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                            if wg_u == cutlass.Int32(0):
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc, tCrA[(None, None, k_sub, st)], tCrBg[(None, None, k_sub, st)], acc)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                            else:
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc, tCrA[(None, None, k_sub, st)], tCrBu[(None, None, k_sub, st)], acc)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                            warpgroup.commit_group()
                            sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(BM * 4))
                            sa0 = lds_f32(sfa_a)
                            sa1 = lds_f32(sfa_a + cutlass.Uint32(32))
                            sc0 = mul_rn_f32(sa0, sb0)
                            sc1 = mul_rn_f32(sa1, sb0)
                            fence_proxy_async_cta()
                            sync_warp()
                            warpgroup.wait_group(0)
                            pipe.consumer_release(cons_state)
                            cons_state.advance()
                            if kb + cutlass.Int32(1) < kb_total:
                                peek = pipe.consumer_try_wait(cons_state)
                            for g in cutlass.range_constexpr(num_groups):
                                final_acc[((0, 0, g), 0, 0)] = fma_rn_f32(sc0, acc[((0, 0, g), 0, 0)], final_acc[((0, 0, g), 0, 0)])
                                final_acc[((1, 0, g), 0, 0)] = fma_rn_f32(sc0, acc[((1, 0, g), 0, 0)], final_acc[((1, 0, g), 0, 0)])
                                final_acc[((0, 1, g), 0, 0)] = fma_rn_f32(sc1, acc[((0, 1, g), 0, 0)], final_acc[((0, 1, g), 0, 0)])
                                final_acc[((1, 1, g), 0, 0)] = fma_rn_f32(sc1, acc[((1, 1, g), 0, 0)], final_acc[((1, 1, g), 0, 0)])

                        if cutlass.const_expr(not FUSED_SWIGLU):
                            if tidx == cutlass.Int32(0):
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                            math_bar.arrive_and_wait()
                            for sub in cutlass.range_constexpr(2):
                                for g_loc in cutlass.range_constexpr(8):
                                    g_abs = sub * 8 + g_loc
                                    rD_bf16[((0, 0, g_loc), 0, 0)] = cutlass.BFloat16(final_acc[((0, 0, g_abs), 0, 0)])
                                    rD_bf16[((1, 0, g_loc), 0, 0)] = cutlass.BFloat16(final_acc[((1, 0, g_abs), 0, 0)])
                                    rD_bf16[((0, 1, g_loc), 0, 0)] = cutlass.BFloat16(final_acc[((0, 1, g_abs), 0, 0)])
                                    rD_bf16[((1, 1, g_loc), 0, 0)] = cutlass.BFloat16(final_acc[((1, 1, g_abs), 0, 0)])
                                if wg_u == cutlass.Int32(0):
                                    cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD_all[(None, None, None, sub)])
                                else:
                                    cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD_all[(None, None, None, 2 + sub)])
                            cute.arch.fence_view_async_shared()
                            math_bar.arrive_and_wait()
                            if tidx == cutlass.Int32(0):
                                g_col_sub = b_blk << cutlass.Int32(1)
                                u_col_sub = (n_blocks << cutlass.Int32(1)) + g_col_sub
                                cute.copy(tma_out, tDsD[(None, 0)], tDgD[(None, m_blk, g_col_sub)])
                                cute.copy(tma_out, tDsD[(None, 1)], tDgD[(None, m_blk, g_col_sub + cutlass.Int32(1))])
                                cute.copy(tma_out, tDsD[(None, 2)], tDgD[(None, m_blk, u_col_sub)])
                                cute.copy(tma_out, tDsD[(None, 3)], tDgD[(None, m_blk, u_col_sub + cutlass.Int32(1))])
                                cute.arch.cp_async_bulk_commit_group()
                        else:
                            # Bit-exact 0.3.0 fp8_gemm_kernel_2wg_swiglu epilogue
                            # Uniform PCs for all 3 math_bar.arrive_and_wait() (synccheck-clean & half code size)
                            r_own = cute.make_rmem_tensor((16,), cutlass.Uint32)
                            r_send = cute.make_rmem_tensor((16,), cutlass.Uint32)
                            if wg_u == cutlass.Int32(0):
                                for jl in cutlass.range_constexpr(8):
                                    r_own[jl * 2 + 0] = f32x2_to_bf16x2(final_acc[((0, 0, jl), 0, 0)], final_acc[((1, 0, jl), 0, 0)])
                                    r_own[jl * 2 + 1] = f32x2_to_bf16x2(final_acc[((0, 1, jl), 0, 0)], final_acc[((1, 1, jl), 0, 0)])
                                    r_send[jl * 2 + 0] = f32x2_to_bf16x2(final_acc[((0, 0, 8 + jl), 0, 0)], final_acc[((1, 0, 8 + jl), 0, 0)])
                                    r_send[jl * 2 + 1] = f32x2_to_bf16x2(final_acc[((0, 1, 8 + jl), 0, 0)], final_acc[((1, 1, 8 + jl), 0, 0)])
                            else:
                                for jl in cutlass.range_constexpr(8):
                                    r_own[jl * 2 + 0] = f32x2_to_bf16x2(final_acc[((0, 0, 8 + jl), 0, 0)], final_acc[((1, 0, 8 + jl), 0, 0)])
                                    r_own[jl * 2 + 1] = f32x2_to_bf16x2(final_acc[((0, 1, 8 + jl), 0, 0)], final_acc[((1, 1, 8 + jl), 0, 0)])
                                    r_send[jl * 2 + 0] = f32x2_to_bf16x2(final_acc[((0, 0, jl), 0, 0)], final_acc[((1, 0, jl), 0, 0)])
                                    r_send[jl * 2 + 1] = f32x2_to_bf16x2(final_acc[((0, 1, jl), 0, 0)], final_acc[((1, 1, jl), 0, 0)])
                            xchg_mine = xchg_base + cutlass.Uint32(wg_u * cutlass.Int32(128 * 16 * 4))
                            xchg_part = xchg_base + cutlass.Uint32((cutlass.Int32(1) - wg_u) * cutlass.Int32(128 * 16 * 4))
                            for g4 in cutlass.range_constexpr(4):
                                sts_v4_u32(
                                    xchg_mine + cutlass.Uint32((g4 * 128 + wg_tid) * cutlass.Int32(16)),
                                    r_send[g4 * 4 + 0], r_send[g4 * 4 + 1], r_send[g4 * 4 + 2], r_send[g4 * 4 + 3],
                                )
                            math_bar.arrive_and_wait()
                            r_part = cute.make_rmem_tensor((16,), cutlass.Uint32)
                            for g4 in cutlass.range_constexpr(4):
                                p0, p1, p2, p3 = lds_v4_u32(
                                    xchg_part + cutlass.Uint32((g4 * 128 + wg_tid) * cutlass.Int32(16))
                                )
                                r_part[g4 * 4 + 0] = p0
                                r_part[g4 * 4 + 1] = p1
                                r_part[g4 * 4 + 2] = p2
                                r_part[g4 * 4 + 3] = p3

                            r_h = cute.make_rmem_tensor((16,), cutlass.Uint32)
                            ax0 = cutlass.Float32(0.0)
                            ax1 = cutlass.Float32(0.0)
                            for jl in cutlass.range_constexpr(8):
                                for s_r in cutlass.range_constexpr(2):
                                    w_i = jl * 2 + s_r
                                    g_bf = r_own[w_i] if wg_u == cutlass.Int32(0) else r_part[w_i]
                                    u_bf = r_part[w_i] if wg_u == cutlass.Int32(0) else r_own[w_i]
                                    hh_u = silu2_mul_bf16x2(g_bf, u_bf)
                                    r_h[w_i] = hh_u
                                    f0, f1 = unpack_bf16x2_to_f32_pair(hh_u)
                                    m_v = fmax_f32(fabs_f32(f0), fabs_f32(f1))
                                    if cutlass.const_expr(s_r == 0):
                                        ax0 = m_v if cutlass.const_expr(jl == 0) else fmax_f32(ax0, m_v)
                                    else:
                                        ax1 = m_v if cutlass.const_expr(jl == 0) else fmax_f32(ax1, m_v)
                            ax0 = fmax_f32(ax0, shfl_bfly_f32(ax0, cutlass.Int32(1)))
                            ax0 = fmax_f32(ax0, shfl_bfly_f32(ax0, cutlass.Int32(2)))
                            ax1 = fmax_f32(ax1, shfl_bfly_f32(ax1, cutlass.Int32(1)))
                            ax1 = fmax_f32(ax1, shfl_bfly_f32(ax1, cutlass.Int32(2)))

                            if (lane_idx & cutlass.Int32(3)) == cutlass.Int32(0):
                                sts_f32(amax_base + cutlass.Uint32((wg_u * cutlass.Int32(BM) + r0) << cutlass.Int32(2)), ax0)
                                sts_f32(amax_base + cutlass.Uint32((wg_u * cutlass.Int32(BM) + r1) << cutlass.Int32(2)), ax1)
                            if tidx == cutlass.Int32(0):
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                            math_bar.arrive_and_wait()

                            part_wg = cutlass.Int32(1) - wg_u
                            amax0 = fmax_f32(fmax_f32(ax0, lds_f32(amax_base + cutlass.Uint32((part_wg * cutlass.Int32(BM) + r0) << cutlass.Int32(2)))), floor_v)
                            amax1 = fmax_f32(fmax_f32(ax1, lds_f32(amax_base + cutlass.Uint32((part_wg * cutlass.Int32(BM) + r1) << cutlass.Int32(2)))), floor_v)
                            qs0 = div_rn_f32(cutlass.Float32(448.0), amax0)
                            qs1 = div_rn_f32(cutlass.Float32(448.0), amax1)
                            dq0 = mul_rn_f32(amax0, inv448)
                            dq1 = mul_rn_f32(amax1, inv448)

                            col_lane = (lane_idx & cutlass.Int32(3)) << cutlass.Int32(1)
                            col_wg_base = wg_u << cutlass.Int32(6)
                            for jl in cutlass.range_constexpr(8):
                                col_c = col_wg_base + cutlass.Int32(8 * jl) + col_lane
                                f00, f01 = unpack_bf16x2_to_f32_pair(r_h[jl * 2 + 0])
                                q0_u = fp8x2_from_floats(mul_rn_f32(f00, qs0), mul_rn_f32(f01, qs0))
                                sts_u16(dq_base + _dq_swizzle_128b_offset(r0, col_c), cutlass.Uint16(q0_u))
                                f10, f11 = unpack_bf16x2_to_f32_pair(r_h[jl * 2 + 1])
                                q1_u = fp8x2_from_floats(mul_rn_f32(f10, qs1), mul_rn_f32(f11, qs1))
                                sts_u16(dq_base + _dq_swizzle_128b_offset(r1, col_c), cutlass.Uint16(q1_u))

                            if (lane_idx & cutlass.Int32(3)) == cutlass.Int32(0):
                                row_sd = r0 if wg_u == cutlass.Int32(0) else r1
                                dq_sd = dq0 if wg_u == cutlass.Int32(0) else dq1
                                if m_global + row_sd < P_max:
                                    SD[cutlass.Int64(b_blk) * cutlass.Int64(sd_ld) + cutlass.Int64(m_global + row_sd)] = dq_sd

                            cute.arch.fence_view_async_shared()
                            math_bar.arrive_and_wait()
                            if tidx == cutlass.Int32(0):
                                cute.copy(tma_out, tDsD[(None, 0)], tDgD[(None, m_blk, b_blk)])
                                cute.arch.cp_async_bulk_commit_group()
                    blk_idx = blk_idx + gdimx

                if tidx == cutlass.Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                math_bar.arrive_and_wait()

    tag = f"moe_contig_2wg{'_swiglu' if FUSED_SWIGLU else ''}_{BM}x{BN}_s{NUM_STAGES}_sm90"
    MoeContig2wgSm90.__name__ = tag
    MoeContig2wgSm90.__qualname__ = tag
    return MoeContig2wgSm90()
