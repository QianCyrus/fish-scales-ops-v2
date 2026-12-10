"""Isolated Hopper (sm_90a) MoE Grouped Block-Scale FP8 GEMM AOT kernels (CuTe-DSL).

Strictly isolated under `kernels/sm90/` (zero imports from `kernels/sm120/` or
`kernels/common/`). Implements all 5 Hopper MoE grouped WGMMA families covering
all 7 sm_90 MoE ops in `fish_scales_ops`:

1. `make_moe_grouped_normal_sm90`:
   - `MODE="masked"`: `GroupedMasked` scheduler (`masked_m[g]`), 3D TMA on A/D
     `(m_cap, K/N, G)` (exact per-group row clipping for any `m_cap >= 1`), direct
     SA load, persistent warp-specialized WGMMA.
   - `MODE="contiguous"`: `GroupedContiguous` scheduler (`sorted_expert_ids`,
     `-1` slack skip, `SWZ=16` along N), 2D TMA on A/B/SFA/D, `TWO_SETS` ping-pong
     WGMMA overlap (`BM=64, BN in {64,128}`).
2. `make_moe_contig_2wg_sm90`:
   - 2 math WGs split across `[gate; up]` (`BM=64, BN_WG=128, BK=128`, 384 threads,
     `setmaxnreg 40/232`, `min_blocks_per_mp=1`), sharing `sA` and `sSFA`.
   - `FUSED_SWIGLU=False`: BF16 `[P_max, 2I]` (`linear_fp8_grouped_contiguous_2wg`).
   - `FUSED_SWIGLU=True`: bit-exact fused SwiGLU + 1x128 FP8 requantize via `sXchg`,
     `sAmax`, 128B-swizzled `sDQ` TMA store, and `sd [I/128, align4(P_max)]`
     (`linear_fp8_grouped_contiguous_swiglu`).
3. `make_moe_contig_swapab_sm90`:
   - Swap-AB `GroupedContiguous` (`W` as A `BM=128`, `X` as B `BLOCK_N in {16,32,64}`),
     runtime `w_cache_policy` (`EVICT_FIRST` / `EVICT_NORMAL`), 1-CTA/SM (`TWO_SETS`
     for `bn <= 32`) & 2-CTA/SM (`min_blocks_per_mp=2`, 1024B-aligned SMEM).
4. `make_moe_contig_swapab_gateup_sm90`:
   - Swap-AB gate/up pair (`BM=128` per half = 256 weight rows/stage, `BLOCK_N in {16,32,64}`),
     runtime `w_cache_policy`, `FUSED_SWIGLU=False` (`swapab_pair`) and
     `FUSED_SWIGLU=True` (`swapab_swiglu`, bit-exact SwiGLU + 1x128 FP8 requantize).
5. `make_moe_contig_swapab_swiglu_split_sm90`:
   - 2-CTA cluster-split fused Swap-AB SwiGLU (`cluster=[2,1,1]`, 384 threads,
     WG 0 = gate 64 rows, WG 1 = up 64 rows, DSMEM double-buffered peer amax exchange,
     non-swizzled `[BLOCK_N, 64]` `sDQ` TMA store, bit-identical to 1-CTA `swapab_swiglu`).

Never add `from __future__ import annotations` in any file under kernels/.
"""
import re as _re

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
    fast_divmod_u32,
    fence_mbar_init_cluster,
    fence_proxy_async_cta,
    fma_rn_f32,
    fmax_f32,
    fp8x2_from_floats,
    lds_f32,
    lds_u32,
    lds_v2_f32,
    lds_v4_u32,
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
    stmatrix_x4_trans_b16,
    sts_f32,
    sts_u16,
    sts_u32,
    sts_v2_f32,
    sts_v4_u32,
    sync_warp,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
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


# =============================================================================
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


# =============================================================================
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


# =============================================================================
# Family 4: Swap-AB Gate/Up Pair & Bit-Exact Fused SwiGLU + 1x128 FP8
# =============================================================================

def make_moe_contig_swapab_gateup_sm90(
    BLOCK_N: int = 16,
    FUSED_SWIGLU: bool = True,
    NUM_STAGES: int = 4,
    CTAS_PER_SM: int = 1,
):
    """Factory for sm_90a Swap-AB gate/up pair (BF16) and fused SwiGLU+1x128 FP8."""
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
    SFA_STAGE_STRIDE = 32 if BLOCK_N <= 32 else 64
    _sOut_annot = cute.ComposedLayout if FUSED_SWIGLU else cute.Layout

    class MoeContigSwapAbGateUpSm90:
        @cute.jit
        def __call__(
            self,
            W: cute.Tensor,            # [G * 2 * I, K] fp8
            X: cute.Tensor,            # [P_max, K] fp8
            SW: cute.Tensor,           # [G * (2*I//128) * kb] f32
            SX: cute.Tensor,           # [sfa_ld, kb] f32 col-major
            SE: cute.Tensor,           # sorted_expert_ids [P_max] i32
            OUT: cute.Tensor,          # fused: DQ [P_max, I] fp8 | pair: D [P_max, 2*I] bf16
            SD: cute.Tensor,           # fused: [I//128 * sd_ld] f32 | pair: dummy [1] f32
            P_max: cutlass.Int32,
            I_dim: cutlass.Int32,
            K: cutlass.Int32,
            sd_ld: cutlass.Int32,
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

            if cutlass.const_expr(FUSED_SWIGLU):
                sOut_layout = cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BLOCK_N, BM, 1), stride=(BM, 1, BLOCK_N * BM))
                )
                tma_out, gOut_tma = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(), OUT, cute.select(sOut_layout, mode=[0, 1]), (BLOCK_N, BM), num_multicast=1,
                )
            else:
                sOut_layout = cute.make_layout((BLOCK_N, BM, 2), stride=(BM, 1, BLOCK_N * BM))
                tma_out, gOut_tma = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    OUT, cute.select(sOut_layout, mode=[0, 1]), (BLOCK_N, BM), num_multicast=1,
                )

            tma_w, gW_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), W, cute.select(sW_layout, mode=[0, 1]), (BM, BK), num_multicast=1,
            )
            tma_x, gX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), X, cute.select(sX_layout, mode=[0, 1]), (BLOCK_N, BK), num_multicast=1,
            )
            tma_sx, gSX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), SX, cute.select(sSX_layout, mode=[0, 1]), (BLOCK_N, 1), num_multicast=1,
            )

            AMAX_F32 = (8 * BLOCK_N) if FUSED_SWIGLU else 4

            @cute.struct
            class SharedStorage:
                sOut: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float8E4M3FN if FUSED_SWIGLU else cutlass.BFloat16,
                        cute.cosize(sOut_layout),
                    ],
                    1024,
                ]
                sAmax: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, AMAX_F32], 128]
                sWg: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sWu: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NUM_STAGES * SFA_STAGE_STRIDE], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            smem_bytes = ((SharedStorage.size_in_bytes() + 1023) // 1024) * 1024
            assert CTAS_PER_SM * (smem_bytes + 1024) <= 232448, f"SwapAB-GU SMEM {smem_bytes}x{CTAS_PER_SM} > 232448"

            G_max = cutlass.Int32(W.shape[0]) // (I_dim << cutlass.Int32(1))
            if pdl != cutlass.Int32(0):
                self._kernel(
                    tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_out, gOut_tma,
                    SW, SE, SD, P_max, I_dim, K, sd_ld, G_max,
                    grp_blocks, grp_mul, grp_sh1, grp_sh2, last_m, last_mul, last_sh1, last_sh2,
                    w_cache_policy, pdl, tiled_mma, sW_layout, sX_layout, sSX_layout, sOut_layout,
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
                    tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_out, gOut_tma,
                    SW, SE, SD, P_max, I_dim, K, sd_ld, G_max,
                    grp_blocks, grp_mul, grp_sh1, grp_sh2, last_m, last_mul, last_sh1, last_sh2,
                    w_cache_policy, pdl, tiled_mma, sW_layout, sX_layout, sSX_layout, sOut_layout,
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
            tma_out: cute.CopyAtom, gOut_tma: cute.Tensor,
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
            sOut_layout: _sOut_annot,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdimx, _, _ = cute.arch.grid_dim()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & cutlass.Int32(31)

            AMAX_F32 = (8 * BLOCK_N) if FUSED_SWIGLU else 4

            @cute.struct
            class SharedStorage:
                sOut: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float8E4M3FN if FUSED_SWIGLU else cutlass.BFloat16,
                        cute.cosize(sOut_layout),
                    ],
                    1024,
                ]
                sAmax: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, AMAX_F32], 128]
                sWg: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sWu: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NUM_STAGES * SFA_STAGE_STRIDE], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sWg = storage.sWg.get_tensor(sW_layout.outer, swizzle=sW_layout.inner)
            sWu = storage.sWu.get_tensor(sW_layout.outer, swizzle=sW_layout.inner)
            sX = storage.sX.get_tensor(sX_layout.outer, swizzle=sX_layout.inner)
            sSX = storage.sSX.get_tensor(sSX_layout)
            if cutlass.const_expr(FUSED_SWIGLU):
                sOut = storage.sOut.get_tensor(sOut_layout.outer, swizzle=sOut_layout.inner)
            else:
                sOut = storage.sOut.get_tensor(sOut_layout)

            if warp_idx == cutlass.Int32(8):
                cpasync.prefetch_descriptor(tma_w)
                cpasync.prefetch_descriptor(tma_x)
                cpasync.prefetch_descriptor(tma_sx)
                cpasync.prefetch_descriptor(tma_out)

            tma_tx_bytes = 2 * BM * BK + BLOCK_N * BK + BLOCK_N * 4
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
            n_blocks = I_dim >> cutlass.Int32(7)
            tiles_n = (P_max + cutlass.Int32(BLOCK_N - 1)) // cutlass.Int32(BLOCK_N)
            total_blocks = n_blocks * tiles_n

            if warp_idx >= cutlass.Int32(8):
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_decrease(PRODUCER_REGS)
                if warp_idx == cutlass.Int32(8):
                    gW_tiled = cute.local_tile(gW_tma, (BM, BK), (None, None))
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
                    blk_idx = bidx
                    while blk_idx < total_blocks:
                        n_blk, b_blk = _swizzled_block_n16(
                            blk_idx, tiles_n, n_blocks,
                            grp_blocks, grp_mul, grp_sh1, grp_sh2,
                            last_m, last_mul, last_sh1, last_sh2,
                        )
                        e_id = SE[n_blk * cutlass.Int32(BLOCK_N)]
                        if (e_id >= cutlass.Int32(0)) and (e_id < G_max):
                            tile_g = e_id * (n_blocks << cutlass.Int32(1)) + b_blk
                            tile_u = tile_g + n_blocks
                            tWg_t = tWgg[(None, tile_g, None)]
                            tWu_t = tWug[(None, tile_u, None)]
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
                        blk_idx = blk_idx + gdimx
                    pipe.producer_tail(prod_state)
            else:
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_increase(MATH_REGS)
                wg_u = cute.arch.make_warp_uniform(warp_idx >> cutlass.Int32(2))
                thr_mma = tiled_mma.get_slice(wg_u * cutlass.Int32(128))
                tCsWg = thr_mma.partition_A(sWg)
                tCsWu = thr_mma.partition_A(sWu)
                tCsX = thr_mma.partition_B(sX)
                tCrWg = tiled_mma.make_fragment_A(tCsWg)
                tCrWu = tiled_mma.make_fragment_A(tCsWu)
                tCrX = tiled_mma.make_fragment_B(tCsX)

                acc_shape = tiled_mma.partition_shape_C((BM, BLOCK_N))
                acc_g = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                acc_u = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                final_g = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                final_u = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                r_sg0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                r_sg1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                r_su0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                r_su1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                num_k_sub = BK // 32

                scale_off_b = cutlass.Uint32((lane_idx & cutlass.Int32(3)) << cutlass.Int32(3))
                sSX_lane_base = smem_ptr_to_u32(storage.sSX.data_ptr()) + scale_off_b
                sOut_base = smem_ptr_to_u32(storage.sOut.data_ptr())
                amax_base = smem_ptr_to_u32(storage.sAmax.data_ptr())
                math_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NUM_MATH_THREADS)
                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)

                gOut_tiled = cute.local_tile(gOut_tma, (BLOCK_N, BM), (None, None))
                tDsD, tDgD = cpasync.tma_partition(
                    tma_out, cutlass.Int32(0), cute.make_layout(1),
                    cute.group_modes(sOut, 0, 2), cute.group_modes(gOut_tiled, 0, 2),
                )

                if cutlass.const_expr(not FUSED_SWIGLU):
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
                else:
                    j_0 = warp_idx * cutlass.Int32(16) + (lane_idx >> cutlass.Int32(2))
                    tok_lo = (lane_idx & cutlass.Int32(3)) << cutlass.Int32(1)
                    odd_row = ((lane_idx >> cutlass.Int32(2)) & cutlass.Int32(1)) != cutlass.Int32(0)
                    floor_v = u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
                    inv448 = u32_as_float(cutlass.Uint32(_INV_448_BITS))

                UNROLL_K = 1 if (CTAS_PER_SM == 2 or BLOCK_N == 64) else 4
                blk_idx = bidx
                while blk_idx < total_blocks:
                    n_blk, b_blk = _swizzled_block_n16(
                        blk_idx, tiles_n, n_blocks,
                        grp_blocks, grp_mul, grp_sh1, grp_sh2,
                        last_m, last_mul, last_sh1, last_sh2,
                    )
                    n_global = n_blk * cutlass.Int32(BLOCK_N)
                    e_id = SE[n_global]
                    if (e_id >= cutlass.Int32(0)) and (e_id < G_max):
                        final_g.fill(0.0)
                        final_u.fill(0.0)
                        sw_g_base = (e_id * (n_blocks << cutlass.Int32(1)) + b_blk) * kb_total
                        sw_u_base = sw_g_base + n_blocks * kb_total

                        peek = pipe.consumer_try_wait(cons_state)
                        for kb in cutlass.range(kb_total, unroll=UNROLL_K):
                            sw_g = SW[sw_g_base + kb]
                            sw_u = SW[sw_u_base + kb]
                            pipe.consumer_wait(cons_state, peek)
                            st = cute.arch.make_warp_uniform(cons_state.index)
                            warpgroup.fence()
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                cute.gemm(tiled_mma, acc_g, tCrWg[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_g)
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                cute.gemm(tiled_mma, acc_u, tCrWu[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_u)
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                            warpgroup.commit_group()
                            sx_st = sSX_lane_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                            for q in cutlass.range_constexpr(QUADS):
                                sx0, sx1 = lds_v2_f32(sx_st + cutlass.Uint32(q * 32))
                                r_sg0[q] = mul_rn_f32(sw_g, sx0)
                                r_sg1[q] = mul_rn_f32(sw_g, sx1)
                                r_su0[q] = mul_rn_f32(sw_u, sx0)
                                r_su1[q] = mul_rn_f32(sw_u, sx1)
                            fence_proxy_async_cta()
                            sync_warp()
                            warpgroup.wait_group(0)
                            pipe.consumer_release(cons_state)
                            cons_state.advance()
                            if kb + cutlass.Int32(1) < kb_total:
                                peek = pipe.consumer_try_wait(cons_state)
                            for q in cutlass.range_constexpr(QUADS):
                                sg0 = r_sg0[q]
                                sg1 = r_sg1[q]
                                su0 = r_su0[q]
                                su1 = r_su1[q]
                                final_g[((0, 0, q), 0, 0)] = fma_rn_f32(sg0, acc_g[((0, 0, q), 0, 0)], final_g[((0, 0, q), 0, 0)])
                                final_g[((1, 0, q), 0, 0)] = fma_rn_f32(sg1, acc_g[((1, 0, q), 0, 0)], final_g[((1, 0, q), 0, 0)])
                                final_g[((0, 1, q), 0, 0)] = fma_rn_f32(sg0, acc_g[((0, 1, q), 0, 0)], final_g[((0, 1, q), 0, 0)])
                                final_g[((1, 1, q), 0, 0)] = fma_rn_f32(sg1, acc_g[((1, 1, q), 0, 0)], final_g[((1, 1, q), 0, 0)])
                                final_u[((0, 0, q), 0, 0)] = fma_rn_f32(su0, acc_u[((0, 0, q), 0, 0)], final_u[((0, 0, q), 0, 0)])
                                final_u[((1, 0, q), 0, 0)] = fma_rn_f32(su1, acc_u[((1, 0, q), 0, 0)], final_u[((1, 0, q), 0, 0)])
                                final_u[((0, 1, q), 0, 0)] = fma_rn_f32(su0, acc_u[((0, 1, q), 0, 0)], final_u[((0, 1, q), 0, 0)])
                                final_u[((1, 1, q), 0, 0)] = fma_rn_f32(su1, acc_u[((1, 1, q), 0, 0)], final_u[((1, 1, q), 0, 0)])

                        if cutlass.const_expr(not FUSED_SWIGLU):
                            if tidx == cutlass.Int32(0):
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                            math_bar.arrive_and_wait()
                            up_off_b = cutlass.Uint32(BLOCK_N * BM * 2)
                            for i in cutlass.range_constexpr(QUADS // 2):
                                q0 = i * 2
                                q1 = q0 + 1
                                row_b = stsm_lane_bytes + cutlass.Uint32(i * 16 * BM * 2)
                                stmatrix_x4_trans_b16(
                                    sOut_base + row_b,
                                    f32x2_to_bf16x2(final_g[((0, 0, q0), 0, 0)], final_g[((1, 0, q0), 0, 0)]),
                                    f32x2_to_bf16x2(final_g[((0, 1, q0), 0, 0)], final_g[((1, 1, q0), 0, 0)]),
                                    f32x2_to_bf16x2(final_g[((0, 0, q1), 0, 0)], final_g[((1, 0, q1), 0, 0)]),
                                    f32x2_to_bf16x2(final_g[((0, 1, q1), 0, 0)], final_g[((1, 1, q1), 0, 0)]),
                                )
                                stmatrix_x4_trans_b16(
                                    sOut_base + up_off_b + row_b,
                                    f32x2_to_bf16x2(final_u[((0, 0, q0), 0, 0)], final_u[((1, 0, q0), 0, 0)]),
                                    f32x2_to_bf16x2(final_u[((0, 1, q0), 0, 0)], final_u[((1, 1, q0), 0, 0)]),
                                    f32x2_to_bf16x2(final_u[((0, 0, q1), 0, 0)], final_u[((1, 0, q1), 0, 0)]),
                                    f32x2_to_bf16x2(final_u[((0, 1, q1), 0, 0)], final_u[((1, 1, q1), 0, 0)]),
                                )
                            cute.arch.fence_view_async_shared()
                            math_bar.arrive_and_wait()
                            if tidx == cutlass.Int32(0):
                                cute.copy(tma_out, tDsD[(None, 0)], tDgD[(None, n_blk, b_blk)])
                                cute.copy(tma_out, tDsD[(None, 1)], tDgD[(None, n_blk, n_blocks + b_blk)])
                                cute.arch.cp_async_bulk_commit_group()
                        else:
                            # Exact 0.3.0 fp8_gemm_kernel_swapAB_swiglu epilogue
                            r_h0 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                            r_h1 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                            r_ax0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            r_ax1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            for q in cutlass.range_constexpr(QUADS):
                                hh0 = silu2_mul_bf16x2(
                                    f32x2_to_bf16x2(final_g[((0, 0, q), 0, 0)], final_g[((1, 0, q), 0, 0)]),
                                    f32x2_to_bf16x2(final_u[((0, 0, q), 0, 0)], final_u[((1, 0, q), 0, 0)]),
                                )
                                hh1 = silu2_mul_bf16x2(
                                    f32x2_to_bf16x2(final_g[((0, 1, q), 0, 0)], final_g[((1, 1, q), 0, 0)]),
                                    f32x2_to_bf16x2(final_u[((0, 1, q), 0, 0)], final_u[((1, 1, q), 0, 0)]),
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

                            if lane_idx < cutlass.Int32(4):
                                w_base_b = amax_base + cutlass.Uint32((warp_idx * cutlass.Int32(BLOCK_N) + tok_lo) << cutlass.Int32(2))
                                for q in cutlass.range_constexpr(QUADS):
                                    sts_v2_f32(w_base_b + cutlass.Uint32(q * 32), r_ax0[q], r_ax1[q])
                            if tidx == cutlass.Int32(0):
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                            math_bar.arrive_and_wait()

                            r_qs0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            r_qs1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            r_dq0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            r_dq1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                            tok_amax_b = amax_base + cutlass.Uint32(tok_lo << cutlass.Int32(2))
                            for q in cutlass.range_constexpr(QUADS):
                                m0, m1 = lds_v2_f32(tok_amax_b + cutlass.Uint32(q * 32))
                                for w_i in cutlass.range_constexpr(1, 8):
                                    v0, v1 = lds_v2_f32(tok_amax_b + cutlass.Uint32((w_i * BLOCK_N + q * 8) * 4))
                                    m0 = fmax_f32(m0, v0)
                                    m1 = fmax_f32(m1, v1)
                                am0 = fmax_f32(m0, floor_v)
                                am1 = fmax_f32(m1, floor_v)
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
                                        sOut_base + _dq_swizzle_128b_offset(tok_q, col0_even + cutlass.Int32(s_c * 8)),
                                        cutlass.Uint16(pair16),
                                    )

                            if warp_idx == cutlass.Int32(0) and lane_idx < cutlass.Int32(4):
                                sd_base64 = cutlass.Int64(b_blk) * cutlass.Int64(sd_ld) + cutlass.Int64(n_global + tok_lo)
                                for q in cutlass.range_constexpr(QUADS):
                                    stg_v2_f32(SD.iterator + sd_base64 + cutlass.Int64(q * 8), r_dq0[q], r_dq1[q])

                            cute.arch.fence_view_async_shared()
                            math_bar.arrive_and_wait()
                            if tidx == cutlass.Int32(0):
                                cute.copy(tma_out, tDsD[(None, 0)], tDgD[(None, n_blk, b_blk)])
                                cute.arch.cp_async_bulk_commit_group()
                    blk_idx = blk_idx + gdimx

                if tidx == cutlass.Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                math_bar.arrive_and_wait()

    tag = f"moe_contig_swapab_{'swiglu' if FUSED_SWIGLU else 'pair'}_{BM}x{BLOCK_N}_s{NUM_STAGES}_c{CTAS_PER_SM}_sm90"
    MoeContigSwapAbGateUpSm90.__name__ = tag
    MoeContigSwapAbGateUpSm90.__qualname__ = tag
    return MoeContigSwapAbGateUpSm90()


# =============================================================================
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


# =============================================================================
# Lazy Canonical Name Dispatch for build/aot_build.py Workers
# =============================================================================

_RE_NORMAL = _re.compile(r"^moe_grouped_(masked|contig)_(\d+)x(\d+)_s(\d+)_sm90$")
_RE_2WG = _re.compile(r"^moe_contig_2wg(_swiglu)?_64x128_s(\d+)_sm90$")
_RE_SWAPAB = _re.compile(r"^moe_contig_swapab_128x(\d+)_s(\d+)_c(\d+)_sm90$")
_RE_SWAPAB_GU = _re.compile(r"^moe_contig_swapab_(pair|swiglu)_128x(\d+)_s(\d+)_c(\d+)_sm90$")
_RE_SWAPAB_SPLIT = _re.compile(r"^moe_contig_swapab_swiglu_split_64x(\d+)_s(\d+)_sm90$")


def __getattr__(name: str):
    m = _RE_NORMAL.match(name)
    if m:
        bm, bn, ns = int(m.group(2)), int(m.group(3)), int(m.group(4))
        return make_moe_grouped_normal_sm90(
            BM=bm, BN=bn, NUM_STAGES=ns,
            MODE="masked" if m.group(1) == "masked" else "contiguous",
            TWO_SETS=(bm == 64),
        )
    m = _RE_2WG.match(name)
    if m:
        return make_moe_contig_2wg_sm90(
            FUSED_SWIGLU=(m.group(1) is not None),
            NUM_STAGES=int(m.group(2)),
        )
    m = _RE_SWAPAB.match(name)
    if m:
        bn, ns, ctas = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return make_moe_contig_swapab_sm90(
            BLOCK_N=bn, NUM_STAGES=ns, CTAS_PER_SM=ctas,
            TWO_SETS=(ctas == 1),
        )
    m = _RE_SWAPAB_GU.match(name)
    if m:
        return make_moe_contig_swapab_gateup_sm90(
            BLOCK_N=int(m.group(2)),
            FUSED_SWIGLU=(m.group(1) == "swiglu"),
            NUM_STAGES=int(m.group(3)),
            CTAS_PER_SM=int(m.group(4)),
        )
    m = _RE_SWAPAB_SPLIT.match(name)
    if m:
        return make_moe_contig_swapab_swiglu_split_sm90(
            BLOCK_N=int(m.group(1)),
            NUM_STAGES=int(m.group(2)),
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
