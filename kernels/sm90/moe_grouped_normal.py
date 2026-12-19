"""Hopper (sm_90a) MoE Family 1: GroupedMasked & GroupedContiguous normal WGMMA GEMM.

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
    fast_divmod_u32,
    fence_proxy_async_cta,
    fma_rn_f32,
    lds_f32,
    mul_rn_f32,
    pdl_wait_fence,
    smem_ptr_to_u32,
    sync_warp,
)

_FLOOR_F32_BITS = 0x2EDBE6FF  # 1e-10f
_INV_448_BITS = 0x3B124925    # 1.0f / 448.0f


@cute.jit
def _dq_swizzle_128b_offset(row: cutlass.Int32, col: cutlass.Int32) -> cutlass.Uint32:
    """Exact 0.3.0 sm90_swiglu::dq_staging_offset (128B swizzle over [ROW, 128] fp8)."""
    swz = ((col >> cutlass.Int32(4)) ^ (row & cutlass.Int32(7))) << cutlass.Int32(4)
    return cutlass.Uint32((row << cutlass.Int32(7)) | swz | (col & cutlass.Int32(15)))


@cute.jit
def _swizzled_block_n16(
    block_idx: cutlass.Int32,
    num_m_blocks: cutlass.Int32,
    num_n_blocks: cutlass.Int32,
    grp_blocks: cutlass.Int32,
    grp_mul: cutlass.Int32,
    grp_sh1: cutlass.Int32,
    grp_sh2: cutlass.Int32,
    last_n: cutlass.Int32,
    last_mul: cutlass.Int32,
    last_sh1: cutlass.Int32,
    last_sh2: cutlass.Int32,
):
    """Exact DeepGEMM get_swizzled_block_idx with kNumNBlocksPerGroup = 16 (host fast_divmod)."""
    grp_idx, in_grp = fast_divmod_u32(block_idx, grp_blocks, grp_mul, grp_sh1, grp_sh2)
    first_n = grp_idx << cutlass.Int32(4)
    m_blk = cutlass.Int32(0)
    n_blk = cutlass.Int32(0)
    if first_n + cutlass.Int32(16) <= num_n_blocks:
        m_blk = in_grp >> cutlass.Int32(4)
        n_blk = first_n + (in_grp & cutlass.Int32(15))
    else:
        m_blk, n_rem = fast_divmod_u32(in_grp, last_n, last_mul, last_sh1, last_sh2)
        n_blk = first_n + n_rem
    return m_blk, n_blk


# =============================================================================
# Family 1: GroupedMasked & GroupedContiguous Normal WGMMA
# =============================================================================

def make_moe_grouped_normal_sm90(
    BM: int = 64,
    BN: int = 128,
    NUM_STAGES: int = 8,
    MODE: str = "contiguous",
    TWO_SETS: bool = True,
):
    """Factory for sm_90a MoE GroupedMasked and GroupedContiguous Normal WGMMA."""
    assert BM in (64, 128)
    assert BN in (64, 128)
    assert MODE in ("masked", "contiguous")
    BK = 128
    IS_MASKED = (MODE == "masked")
    NUM_MATH_WGS = 1 if BM == 64 else 2
    NUM_MATH_THREADS = NUM_MATH_WGS * 128
    NUM_THREADS = NUM_MATH_THREADS + 128
    USE_SETREG = (NUM_MATH_WGS == 2)
    PRODUCER_REGS = 40
    MATH_REGS = 232

    EPI_BN = 64
    EPI_SUBTILES = BN // EPI_BN
    EPI_GROUPS_PER_SUB = EPI_BN // 8
    EPI_TILE = (BM, EPI_BN)
    SFA_STAGE_STRIDE = BM
    SFA_TOTAL_FLOATS = 4 if IS_MASKED else (NUM_STAGES * SFA_STAGE_STRIDE)

    class MoeGroupedNormalSm90:
        @cute.jit
        def __call__(
            self,
            A: cute.Tensor,            # masked: [m_cap, K, G] fp8 | contig: [P_max, K] fp8
            B: cute.Tensor,            # [G*N, K] fp8
            SA: cute.Tensor,           # masked: [G*kb*m_cap] f32 | contig: [sfa_ld, kb] f32 col-major
            SB: cute.Tensor,           # [G*(N//128)*kb] f32
            LAYOUT: cute.Tensor,       # masked: masked_m [G] i32 | contig: sorted_expert_ids [P_max] i32
            D: cute.Tensor,            # masked: [m_cap, N, G] bf16 | contig: [P_max, N] bf16
            G: cutlass.Int32,
            M_DIM: cutlass.Int32,      # masked: m_cap | contig: P_max
            N: cutlass.Int32,
            K: cutlass.Int32,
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
            tiled_mma = hh.make_trivial_tiled_mma(
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (NUM_MATH_WGS, 1, 1),
                (64, BN),
            )
            sA_layout = hh.make_smem_layout_a(
                LayoutEnum.ROW_MAJOR, (BM, BN, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sB_layout = hh.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (BM, BN, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sSFA_layout = cute.make_layout((BM, 1, NUM_STAGES), stride=(1, BM, SFA_STAGE_STRIDE))
            sD_layout = hh.make_smem_layout_epi(
                cutlass.BFloat16, LayoutEnum.ROW_MAJOR, EPI_TILE, EPI_SUBTILES
            )

            tma_a, gA_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                A, cute.select(sA_layout, mode=[0, 1]), (BM, BK), num_multicast=1,
            )
            tma_b, gB_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                B, cute.select(sB_layout, mode=[0, 1]), (BN, BK), num_multicast=1,
            )
            tma_d, gD_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                D, cute.select(sD_layout, mode=[0, 1]), EPI_TILE, num_multicast=1,
            )
            if cutlass.const_expr(not IS_MASKED):
                tma_sfa, gSFA_tma = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileG2SOp(),
                    SA, cute.select(sSFA_layout, mode=[0, 1]), (BM, 1), num_multicast=1,
                )
            else:
                tma_sfa, gSFA_tma = tma_a, gA_tma

            @cute.struct
            class SharedStorage:
                sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                sA: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sA_layout)], 1024]
                sB: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sB_layout)], 1024]
                sSFA: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SFA_TOTAL_FLOATS], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            smem_bytes = SharedStorage.size_in_bytes()
            assert smem_bytes <= 232448, f"SMEM {smem_bytes} > 232448"

            if cutlass.const_expr(USE_SETREG):
                if pdl != cutlass.Int32(0):
                    self._kernel(
                        tma_a, gA_tma, tma_b, gB_tma, tma_sfa, gSFA_tma, tma_d, gD_tma,
                        SA, SB, LAYOUT, G, M_DIM, N, K,
                        grp_blocks, grp_mul, grp_sh1, grp_sh2, last_n, last_mul, last_sh1, last_sh2, pdl,
                        tiled_mma, sA_layout, sB_layout, sSFA_layout, sD_layout,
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
                        tma_a, gA_tma, tma_b, gB_tma, tma_sfa, gSFA_tma, tma_d, gD_tma,
                        SA, SB, LAYOUT, G, M_DIM, N, K,
                        grp_blocks, grp_mul, grp_sh1, grp_sh2, last_n, last_mul, last_sh1, last_sh2, pdl,
                        tiled_mma, sA_layout, sB_layout, sSFA_layout, sD_layout,
                    ).launch(
                        grid=[grid_x, 1, 1],
                        block=[NUM_THREADS, 1, 1],
                        smem=smem_bytes,
                        stream=stream,
                        use_pdl=False,
                        min_blocks_per_mp=1,
                    )
            else:
                if pdl != cutlass.Int32(0):
                    self._kernel(
                        tma_a, gA_tma, tma_b, gB_tma, tma_sfa, gSFA_tma, tma_d, gD_tma,
                        SA, SB, LAYOUT, G, M_DIM, N, K,
                        grp_blocks, grp_mul, grp_sh1, grp_sh2, last_n, last_mul, last_sh1, last_sh2, pdl,
                        tiled_mma, sA_layout, sB_layout, sSFA_layout, sD_layout,
                    ).launch(
                        grid=[grid_x, 1, 1],
                        block=[NUM_THREADS, 1, 1],
                        smem=smem_bytes,
                        stream=stream,
                        use_pdl=True,
                    )
                else:
                    self._kernel(
                        tma_a, gA_tma, tma_b, gB_tma, tma_sfa, gSFA_tma, tma_d, gD_tma,
                        SA, SB, LAYOUT, G, M_DIM, N, K,
                        grp_blocks, grp_mul, grp_sh1, grp_sh2, last_n, last_mul, last_sh1, last_sh2, pdl,
                        tiled_mma, sA_layout, sB_layout, sSFA_layout, sD_layout,
                    ).launch(
                        grid=[grid_x, 1, 1],
                        block=[NUM_THREADS, 1, 1],
                        smem=smem_bytes,
                        stream=stream,
                        use_pdl=False,
                    )

        @cute.kernel
        def _kernel(
            self,
            tma_a: cute.CopyAtom, gA_tma: cute.Tensor,
            tma_b: cute.CopyAtom, gB_tma: cute.Tensor,
            tma_sfa: cute.CopyAtom, gSFA_tma: cute.Tensor,
            tma_d: cute.CopyAtom, gD_tma: cute.Tensor,
            SA: cute.Tensor,
            SB: cute.Tensor,
            LAYOUT: cute.Tensor,
            G: cutlass.Int32,
            M_DIM: cutlass.Int32,
            N: cutlass.Int32,
            K: cutlass.Int32,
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
            sD_layout: cute.ComposedLayout,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdimx, _, _ = cute.arch.grid_dim()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & cutlass.Int32(31)

            @cute.struct
            class SharedStorage:
                sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                sA: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sA_layout)], 1024]
                sB: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sB_layout)], 1024]
                sSFA: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SFA_TOTAL_FLOATS], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
            sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
            sD = storage.sD.get_tensor(sD_layout.outer, swizzle=sD_layout.inner)
            if cutlass.const_expr(not IS_MASKED):
                sSFA = storage.sSFA.get_tensor(sSFA_layout)

            if warp_idx == cutlass.Int32(NUM_MATH_WGS * 4):
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_b)
                cpasync.prefetch_descriptor(tma_d)
                if cutlass.const_expr(not IS_MASKED):
                    cpasync.prefetch_descriptor(tma_sfa)

            tma_tx_bytes = BM * BK + BN * BK + (0 if IS_MASKED else (BM * 4))
            pipe = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_arr.data_ptr(),
                num_stages=NUM_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, NUM_MATH_WGS * 4),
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
            tiles_n = N // cutlass.Int32(BN)
            n_scale_blocks = N >> cutlass.Int32(7)
            tiles_m_total = (M_DIM + cutlass.Int32(BM - 1)) // cutlass.Int32(BM)
            total_contig_blocks = tiles_m_total * tiles_n

            if warp_idx >= cutlass.Int32(NUM_MATH_WGS * 4):
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_decrease(PRODUCER_REGS)
                if warp_idx == cutlass.Int32(NUM_MATH_WGS * 4):
                    if cutlass.const_expr(IS_MASKED):
                        gA_tiled = cute.slice_(
                            cute.local_tile(gA_tma, (BM, BK, 1), (None, None, None)),
                            (None, None, 0, None, None, None),
                        )
                    else:
                        gA_tiled = cute.local_tile(gA_tma, (BM, BK), (None, None))
                        gSFA_tiled = cute.local_tile(gSFA_tma, (BM, 1), (None, None))
                        tSFAsSFA, tSFAgSFA = cpasync.tma_partition(
                            tma_sfa, cutlass.Int32(0), cute.make_layout(1),
                            cute.group_modes(sSFA, 0, 2), cute.group_modes(gSFA_tiled, 0, 2),
                        )
                    gB_tiled = cute.local_tile(gB_tma, (BN, BK), (None, None))
                    tAsA, tAgA = cpasync.tma_partition(
                        tma_a, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sA, 0, 2), cute.group_modes(gA_tiled, 0, 2),
                    )
                    tBsB, tBgB = cpasync.tma_partition(
                        tma_b, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sB, 0, 2), cute.group_modes(gB_tiled, 0, 2),
                    )
                    prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NUM_STAGES)

                    if cutlass.const_expr(IS_MASKED):
                        cur_iter = cutlass.Int32(0)
                        cur_g = cutlass.Int32(0)
                        cur_cumsum = cutlass.Int32(0)
                        done = cutlass.Boolean(False)
                        while not done:
                            next_blk = cur_iter * gdimx + bidx
                            cur_iter = cur_iter + cutlass.Int32(1)
                            num_m_g = cutlass.Int32(0)
                            found = cutlass.Boolean(False)
                            while (cur_g < G) and (not found):
                                vm = LAYOUT[cur_g]
                                if vm < cutlass.Int32(0):
                                    vm = cutlass.Int32(0)
                                if vm > M_DIM:
                                    vm = M_DIM
                                num_m_g = (vm + cutlass.Int32(BM - 1)) // cutlass.Int32(BM)
                                next_cs = cur_cumsum + num_m_g
                                if next_blk < next_cs * tiles_n:
                                    found = True
                                else:
                                    cur_g = cur_g + cutlass.Int32(1)
                                    cur_cumsum = next_cs
                            if not found:
                                done = True
                            else:
                                loc_blk = next_blk - cur_cumsum * tiles_n
                                # Group-swizzle with N-group width 16 (fallback plain when num_m_g varies)
                                m_blk = loc_blk // tiles_n
                                n_blk = loc_blk - m_blk * tiles_n
                                tAgA_t = tAgA[(None, m_blk, None, cur_g)]
                                tBgB_t = tBgB[(None, cur_g * tiles_n + n_blk, None)]
                                for kb in cutlass.range(kb_total, unroll=4):
                                    pipe.producer_acquire(prod_state)
                                    mbar_ptr = pipe.producer_get_barrier(prod_state)
                                    cute.copy(tma_a, tAgA_t[(None, kb)], tAsA[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                    cute.copy(tma_b, tBgB_t[(None, kb)], tBsB[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                    pipe.producer_commit(prod_state)
                                    prod_state.advance()
                    else:
                        blk_idx = bidx
                        while blk_idx < total_contig_blocks:
                            m_blk, n_blk = _swizzled_block_n16(
                                blk_idx, tiles_m_total, tiles_n,
                                grp_blocks, grp_mul, grp_sh1, grp_sh2,
                                last_n, last_mul, last_sh1, last_sh2,
                            )
                            e_id = LAYOUT[m_blk * cutlass.Int32(BM)]
                            if (e_id >= cutlass.Int32(0)) and (e_id < G):
                                tAgA_t = tAgA[(None, m_blk, None)]
                                tBgB_t = tBgB[(None, e_id * tiles_n + n_blk, None)]
                                tSFAg_t = tSFAgSFA[(None, m_blk, None)]
                                for kb in cutlass.range(kb_total, unroll=4):
                                    pipe.producer_acquire(prod_state)
                                    mbar_ptr = pipe.producer_get_barrier(prod_state)
                                    cute.copy(tma_a, tAgA_t[(None, kb)], tAsA[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                    cute.copy(tma_b, tBgB_t[(None, kb)], tBsB[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                    cute.copy(tma_sfa, tSFAg_t[(None, kb)], tSFAsSFA[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                    pipe.producer_commit(prod_state)
                                    prod_state.advance()
                            blk_idx = blk_idx + gdimx
                    pipe.producer_tail(prod_state)
            else:
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_increase(MATH_REGS)
                wg_u = cute.arch.make_warp_uniform(warp_idx >> cutlass.Int32(2))
                thr_mma = tiled_mma.get_slice(wg_u * cutlass.Int32(128))
                tCsA = thr_mma.partition_A(sA)
                tCsB = thr_mma.partition_B(sB)
                tCrA = tiled_mma.make_fragment_A(tCsA)
                tCrB = tiled_mma.make_fragment_B(tCsB)

                acc_shape = tiled_mma.partition_shape_C((BM, BN))
                acc0 = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                acc1 = cute.make_rmem_tensor(acc_shape, cutlass.Float32) if cutlass.const_expr(TWO_SETS) else acc0
                final_acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                num_groups = BN // 8
                num_k_sub = BK // 32

                r0_local = warp_idx * cutlass.Int32(16) + (lane_idx >> cutlass.Int32(2))
                sSFA_r0_base = (
                    cutlass.Uint32(0)
                    if cutlass.const_expr(IS_MASKED)
                    else (smem_ptr_to_u32(storage.sSFA.data_ptr()) + cutlass.Uint32(r0_local << cutlass.Int32(2)))
                )

                epi_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NUM_MATH_THREADS)
                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)
                release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)

                if cutlass.const_expr(IS_MASKED):
                    gD_tiled = cute.slice_(
                        cute.local_tile(gD_tma, (BM, EPI_BN, 1), (None, None, None)),
                        (None, None, 0, None, None, None),
                    )
                else:
                    gD_tiled = cute.local_tile(gD_tma, (BM, EPI_BN), (None, None))
                tDsD, tDgD = cpasync.tma_partition(
                    tma_d, cutlass.Int32(0), cute.make_layout(1),
                    cute.group_modes(sD, 0, 2), cute.group_modes(gD_tiled, 0, 2),
                )
                tiled_mma_epi = hh.make_trivial_tiled_mma(
                    cutlass.Float8E4M3FN,
                    cutlass.Float8E4M3FN,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                    cutlass.Float32,
                    (NUM_MATH_WGS, 1, 1),
                    (64, EPI_BN),
                )
                copy_atom_r2s = hh.get_smem_store_op(
                    LayoutEnum.ROW_MAJOR, cutlass.BFloat16, cutlass.Float32
                )
                tiled_copy_r2s = cute.make_tiled_copy_C(copy_atom_r2s, tiled_mma_epi)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sD_all = thr_copy_r2s.partition_D(sD)
                rD_bf16 = cute.make_rmem_tensor(tiled_mma_epi.partition_shape_C(EPI_TILE), cutlass.BFloat16)
                tRS_rD = thr_copy_r2s.retile(rD_bf16)

                cur_iter = cutlass.Int32(0)
                cur_g = cutlass.Int32(0)
                cur_cumsum = cutlass.Int32(0)
                blk_idx = bidx
                done = cutlass.Boolean(False)
                while not done:
                    m_blk = cutlass.Int32(0)
                    n_blk = cutlass.Int32(0)
                    e_id = cutlass.Int32(-1)
                    if cutlass.const_expr(IS_MASKED):
                        next_blk = cur_iter * gdimx + bidx
                        cur_iter = cur_iter + cutlass.Int32(1)
                        found = cutlass.Boolean(False)
                        while (cur_g < G) and (not found):
                            vm = LAYOUT[cur_g]
                            if vm < cutlass.Int32(0):
                                vm = cutlass.Int32(0)
                            if vm > M_DIM:
                                vm = M_DIM
                            num_m_g = (vm + cutlass.Int32(BM - 1)) // cutlass.Int32(BM)
                            next_cs = cur_cumsum + num_m_g
                            if next_blk < next_cs * tiles_n:
                                found = True
                            else:
                                cur_g = cur_g + cutlass.Int32(1)
                                cur_cumsum = next_cs
                        if not found:
                            done = True
                        else:
                            loc_blk = next_blk - cur_cumsum * tiles_n
                            m_blk = loc_blk // tiles_n
                            n_blk = loc_blk - m_blk * tiles_n
                            e_id = cur_g
                    else:
                        if blk_idx >= total_contig_blocks:
                            done = True
                        else:
                            m_blk, n_blk = _swizzled_block_n16(
                                blk_idx, tiles_m_total, tiles_n,
                                grp_blocks, grp_mul, grp_sh1, grp_sh2,
                                last_n, last_mul, last_sh1, last_sh2,
                            )
                            e_id = LAYOUT[m_blk * cutlass.Int32(BM)]
                            blk_idx = blk_idx + gdimx

                    if (not done) and (e_id >= cutlass.Int32(0)) and (e_id < G):
                        final_acc.fill(0.0)
                        sb_row_base = (e_id * n_scale_blocks + ((n_blk * cutlass.Int32(BN)) >> cutlass.Int32(7))) * kb_total
                        row0_m = m_blk * cutlass.Int32(BM) + r0_local
                        row1_m = row0_m + cutlass.Int32(8)
                        sa_g_base = cutlass.Int64(e_id) * cutlass.Int64(kb_total) * cutlass.Int64(M_DIM)

                        if cutlass.const_expr(TWO_SETS):
                            K_CHUNK = 4
                            n_full = (kb_total // cutlass.Int32(K_CHUNK)) * cutlass.Int32(K_CHUNK)
                            kb_base = cutlass.Int32(0)
                            while kb_base < n_full:
                                p_s0 = cutlass.Float32(0.0)
                                p_s1 = cutlass.Float32(0.0)
                                peek = pipe.consumer_try_wait(cons_state)
                                for c in cutlass.range_constexpr(K_CHUNK):
                                    cur_kb = kb_base + cutlass.Int32(c)
                                    acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                    acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                    sb0 = SB[sb_row_base + cur_kb]
                                    pipe.consumer_wait(cons_state, peek)
                                    st = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc_cur, tCrA[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc_cur)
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
                                        for g in cutlass.range_constexpr(num_groups):
                                            final_acc[((0, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc_prev[((0, 0, g), 0, 0)], final_acc[((0, 0, g), 0, 0)])
                                            final_acc[((1, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc_prev[((1, 0, g), 0, 0)], final_acc[((1, 0, g), 0, 0)])
                                            final_acc[((0, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc_prev[((0, 1, g), 0, 0)], final_acc[((0, 1, g), 0, 0)])
                                            final_acc[((1, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc_prev[((1, 1, g), 0, 0)], final_acc[((1, 1, g), 0, 0)])
                                    else:
                                        peek = pipe.consumer_try_wait(cons_state)
                                    if cutlass.const_expr(IS_MASKED):
                                        sa_off = sa_g_base + cutlass.Int64(cur_kb) * cutlass.Int64(M_DIM)
                                        sa0 = SA[sa_off + cutlass.Int64(row0_m)] if row0_m < M_DIM else cutlass.Float32(0.0)
                                        sa1 = SA[sa_off + cutlass.Int64(row1_m)] if row1_m < M_DIM else cutlass.Float32(0.0)
                                    else:
                                        sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                                        sa0 = lds_f32(sfa_a)
                                        sa1 = lds_f32(sfa_a + cutlass.Uint32(32))
                                    p_s0 = mul_rn_f32(sa0, sb0)
                                    p_s1 = mul_rn_f32(sa1, sb0)
                                warpgroup.wait_group(0)
                                fence_proxy_async_cta()
                                sync_warp()
                                pipe.consumer_release(release_state)
                                release_state.advance()
                                for g in cutlass.range_constexpr(num_groups):
                                    final_acc[((0, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc1[((0, 0, g), 0, 0)], final_acc[((0, 0, g), 0, 0)])
                                    final_acc[((1, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc1[((1, 0, g), 0, 0)], final_acc[((1, 0, g), 0, 0)])
                                    final_acc[((0, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc1[((0, 1, g), 0, 0)], final_acc[((0, 1, g), 0, 0)])
                                    final_acc[((1, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc1[((1, 1, g), 0, 0)], final_acc[((1, 1, g), 0, 0)])
                                kb_base = kb_base + cutlass.Int32(K_CHUNK)
                            if kb_base + cutlass.Int32(2) <= kb_total:
                                p_s0 = cutlass.Float32(0.0)
                                p_s1 = cutlass.Float32(0.0)
                                peek = pipe.consumer_try_wait(cons_state)
                                for c in cutlass.range_constexpr(2):
                                    cur_kb = kb_base + cutlass.Int32(c)
                                    acc_cur = acc0 if cutlass.const_expr(c == 0) else acc1
                                    sb0 = SB[sb_row_base + cur_kb]
                                    pipe.consumer_wait(cons_state, peek)
                                    st = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc_cur, tCrA[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc_cur)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    if cutlass.const_expr(c == 1):
                                        warpgroup.wait_group(1)
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                        release_state.advance()
                                        for g in cutlass.range_constexpr(num_groups):
                                            final_acc[((0, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc0[((0, 0, g), 0, 0)], final_acc[((0, 0, g), 0, 0)])
                                            final_acc[((1, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc0[((1, 0, g), 0, 0)], final_acc[((1, 0, g), 0, 0)])
                                            final_acc[((0, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc0[((0, 1, g), 0, 0)], final_acc[((0, 1, g), 0, 0)])
                                            final_acc[((1, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc0[((1, 1, g), 0, 0)], final_acc[((1, 1, g), 0, 0)])
                                    else:
                                        peek = pipe.consumer_try_wait(cons_state)
                                    if cutlass.const_expr(IS_MASKED):
                                        sa_off = sa_g_base + cutlass.Int64(cur_kb) * cutlass.Int64(M_DIM)
                                        sa0 = SA[sa_off + cutlass.Int64(row0_m)] if row0_m < M_DIM else cutlass.Float32(0.0)
                                        sa1 = SA[sa_off + cutlass.Int64(row1_m)] if row1_m < M_DIM else cutlass.Float32(0.0)
                                    else:
                                        sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                                        sa0 = lds_f32(sfa_a)
                                        sa1 = lds_f32(sfa_a + cutlass.Uint32(32))
                                    p_s0 = mul_rn_f32(sa0, sb0)
                                    p_s1 = mul_rn_f32(sa1, sb0)
                                warpgroup.wait_group(0)
                                fence_proxy_async_cta()
                                sync_warp()
                                pipe.consumer_release(release_state)
                                release_state.advance()
                                for g in cutlass.range_constexpr(num_groups):
                                    final_acc[((0, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc1[((0, 0, g), 0, 0)], final_acc[((0, 0, g), 0, 0)])
                                    final_acc[((1, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc1[((1, 0, g), 0, 0)], final_acc[((1, 0, g), 0, 0)])
                                    final_acc[((0, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc1[((0, 1, g), 0, 0)], final_acc[((0, 1, g), 0, 0)])
                                    final_acc[((1, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc1[((1, 1, g), 0, 0)], final_acc[((1, 1, g), 0, 0)])
                                kb_base = kb_base + cutlass.Int32(2)
                            while kb_base < kb_total:
                                sb0 = SB[sb_row_base + kb_base]
                                pipe.consumer_wait(cons_state)
                                st = cute.arch.make_warp_uniform(cons_state.index)
                                warpgroup.fence()
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc0, tCrA[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc0)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                warpgroup.commit_group()
                                if cutlass.const_expr(IS_MASKED):
                                    sa_off = sa_g_base + cutlass.Int64(kb_base) * cutlass.Int64(M_DIM)
                                    sa0 = SA[sa_off + cutlass.Int64(row0_m)] if row0_m < M_DIM else cutlass.Float32(0.0)
                                    sa1 = SA[sa_off + cutlass.Int64(row1_m)] if row1_m < M_DIM else cutlass.Float32(0.0)
                                else:
                                    sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                                    sa0 = lds_f32(sfa_a)
                                    sa1 = lds_f32(sfa_a + cutlass.Uint32(32))
                                sc0 = mul_rn_f32(sa0, sb0)
                                sc1 = mul_rn_f32(sa1, sb0)
                                fence_proxy_async_cta()
                                sync_warp()
                                warpgroup.wait_group(0)
                                pipe.consumer_release(release_state)
                                release_state.advance()
                                cons_state.advance()
                                for g in cutlass.range_constexpr(num_groups):
                                    final_acc[((0, 0, g), 0, 0)] = fma_rn_f32(sc0, acc0[((0, 0, g), 0, 0)], final_acc[((0, 0, g), 0, 0)])
                                    final_acc[((1, 0, g), 0, 0)] = fma_rn_f32(sc0, acc0[((1, 0, g), 0, 0)], final_acc[((1, 0, g), 0, 0)])
                                    final_acc[((0, 1, g), 0, 0)] = fma_rn_f32(sc1, acc0[((0, 1, g), 0, 0)], final_acc[((0, 1, g), 0, 0)])
                                    final_acc[((1, 1, g), 0, 0)] = fma_rn_f32(sc1, acc0[((1, 1, g), 0, 0)], final_acc[((1, 1, g), 0, 0)])
                                kb_base = kb_base + cutlass.Int32(1)
                        else:
                            peek = pipe.consumer_try_wait(cons_state)
                            for kb in cutlass.range(kb_total, unroll=4):
                                sb0 = SB[sb_row_base + kb]
                                pipe.consumer_wait(cons_state, peek)
                                st = cute.arch.make_warp_uniform(cons_state.index)
                                warpgroup.fence()
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc0, tCrA[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc0)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                warpgroup.commit_group()
                                if cutlass.const_expr(IS_MASKED):
                                    sa_off = sa_g_base + cutlass.Int64(kb) * cutlass.Int64(M_DIM)
                                    sa0 = SA[sa_off + cutlass.Int64(row0_m)] if row0_m < M_DIM else cutlass.Float32(0.0)
                                    sa1 = SA[sa_off + cutlass.Int64(row1_m)] if row1_m < M_DIM else cutlass.Float32(0.0)
                                else:
                                    sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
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
                                    final_acc[((0, 0, g), 0, 0)] = fma_rn_f32(sc0, acc0[((0, 0, g), 0, 0)], final_acc[((0, 0, g), 0, 0)])
                                    final_acc[((1, 0, g), 0, 0)] = fma_rn_f32(sc0, acc0[((1, 0, g), 0, 0)], final_acc[((1, 0, g), 0, 0)])
                                    final_acc[((0, 1, g), 0, 0)] = fma_rn_f32(sc1, acc0[((0, 1, g), 0, 0)], final_acc[((0, 1, g), 0, 0)])
                                    final_acc[((1, 1, g), 0, 0)] = fma_rn_f32(sc1, acc0[((1, 1, g), 0, 0)], final_acc[((1, 1, g), 0, 0)])

                        if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        epi_bar.arrive_and_wait()
                        for sub in cutlass.range_constexpr(EPI_SUBTILES):
                            for g_loc in cutlass.range_constexpr(EPI_GROUPS_PER_SUB):
                                g_abs = sub * EPI_GROUPS_PER_SUB + g_loc
                                rD_bf16[((0, 0, g_loc), 0, 0)] = cutlass.BFloat16(final_acc[((0, 0, g_abs), 0, 0)])
                                rD_bf16[((1, 0, g_loc), 0, 0)] = cutlass.BFloat16(final_acc[((1, 0, g_abs), 0, 0)])
                                rD_bf16[((0, 1, g_loc), 0, 0)] = cutlass.BFloat16(final_acc[((0, 1, g_abs), 0, 0)])
                                rD_bf16[((1, 1, g_loc), 0, 0)] = cutlass.BFloat16(final_acc[((1, 1, g_abs), 0, 0)])
                            cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD_all[(None, None, None, sub)])
                        cute.arch.fence_view_async_shared()
                        epi_bar.arrive_and_wait()
                        if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                            for sub in cutlass.range_constexpr(EPI_SUBTILES):
                                if cutlass.const_expr(IS_MASKED):
                                    cute.copy(
                                        tma_d, tDsD[(None, sub)],
                                        tDgD[(None, m_blk, n_blk * cutlass.Int32(EPI_SUBTILES) + cutlass.Int32(sub), e_id)],
                                    )
                                else:
                                    cute.copy(
                                        tma_d, tDsD[(None, sub)],
                                        tDgD[(None, m_blk, n_blk * cutlass.Int32(EPI_SUBTILES) + cutlass.Int32(sub))],
                                    )
                            cute.arch.cp_async_bulk_commit_group()

                if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                epi_bar.arrive_and_wait()

    tag = f"moe_grouped_{'masked' if IS_MASKED else 'contig'}_{BM}x{BN}_s{NUM_STAGES}_sm90"
    MoeGroupedNormalSm90.__name__ = tag
    MoeGroupedNormalSm90.__qualname__ = tag
    return MoeGroupedNormalSm90()
