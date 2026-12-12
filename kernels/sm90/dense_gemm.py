"""Isolated Hopper (sm_90a) Dense Block-Scale FP8 GEMM AOT kernels (CuTe-DSL).

Strictly isolated under `kernels/sm90/` (zero imports from `kernels/sm120/` or
`kernels/common/`). Implements two complementary Hopper WGMMA families:

1. `make_dense_bsfp8_gemm_sm90`:
   Persistent warp-specialized Normal-orientation FP8 WGMMA (`BM in {64,128,256}`,
   `BN in {32,48,64,80,96,128,160,192}`, `BK=128`, `CLUSTER_M/N in {1,2}` with TMA
   multicast on A or B, `setmaxnreg` 40/232 + `min_blocks_per_mp=1`, SMEM `sSFB`,
   full `sD` deferred TMA store, host-precomputed `fast_divmod_u32` tile scheduling,
   unconditional PDL wait, and exact 0.3.0 fused bias/erf-GELU/residual epilogue).
   Supports arbitrary `M >= 1`, `N % 8 == 0` (including `N % 128 != 0`), `K % 128 == 0`.

2. `make_dense_bsfp8_swapab_sm90`:
   Swap-AB FP8 WGMMA (`W` as WGMMA A, `X` as WGMMA B) covering:
   - `CLUSTER_C == 1`: persistent multi-tile `(tile_w, tile_t)` non-split-K small-M
     kernel (zero cluster/DSMEM overhead, bitwise identical to Normal WGMMA).
   - `CLUSTER_C > 1` (1-WG `C=2..4` & 2-WG token-halves / weight-halves `C=3..6`):
     in-cluster DSMEM `st.async` mailbox split-K with compile-time unrolled
     rank-ordered reduction and post-reduction fused bias/erf-GELU/residual epilogue.

Never add `from __future__ import annotations` in any file under kernels/.
"""
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import LayoutEnum, SmemAllocator, hopper_helpers as hh

from .common import (
    add_rn_f32,
    bf16_u16_to_f32,
    dense_bias_term_u16,
    dense_epilogue_value_rt,
    dense_gelu_erf_f32,
    dense_gelu_erf_f32_x4,
    f32_neg_zero,
    f32x2_to_bf16x2,
    fast_divmod_u32,
    fence_mbar_init_cluster,
    fence_proxy_async_cta,
    fma_rn_f32,
    keep_live_u32,
    ld_global_u16_coherent,
    ld_global_u32_coherent,
    lds_f32,
    lds_v2_f32,
    lds_v4_f32,
    lds_v4_u32,
    stg128_v4_u32,
    load_bf16_pair_coherent,
    mapa_cluster_u32,
    mbar_arrive_expect_tx,
    mbar_init,
    mbar_wait_cluster,
    mul_rn_f32,
    pdl_wait_fence,
    pin_f32_2,
    prefetch_l1,
    prefetch_l2,
    smem_ptr_to_u32,
    st_async_dsmem_v4_f32,
    stmatrix_x2_trans_b16,
    stmatrix_x4_trans_b16,
    sts_f32,
    sts_v4_f32,
    sync_warp,
)


# =============================================================================
# Family 1: Normal Persistent Warp-Specialized WGMMA (bs_gemm_sm90)
# =============================================================================

def make_dense_bsfp8_gemm_sm90(
    BM: int = 128,
    BN: int = 128,
    NUM_STAGES: int = 5,
    CLUSTER_M: int = 1,
    CLUSTER_N: int = 1,
    TWO_SETS: bool = False,
    ENABLE_EPILOGUE: bool = True,
    BIAS_GELU_ONLY: bool = False,
    USE_PDL: bool = True,
    USE_SMEM_SFB: bool = True,
):
    """Factory for Normal persistent warp-specialized Hopper block-FP8 GEMM."""
    BK = 128
    assert BM in (16, 32, 64, 128, 256)
    assert BN in (32, 48, 64, 80, 96, 128, 160, 192)
    assert CLUSTER_M in (1, 2) and CLUSTER_N in (1, 2)
    assert not (CLUSTER_M > 1 and CLUSTER_N > 1)
    assert not (BIAS_GELU_ONLY and not ENABLE_EPILOGUE)

    NUM_MATH_WGS = 1 if BM <= 64 else 2
    BM_WAVE = 64 if BM <= 64 else 128
    M_WAVES = 1 if BM <= 128 else 2
    assert not (TWO_SETS and M_WAVES > 1)

    NUM_MATH_THREADS = NUM_MATH_WGS * 128
    NUM_THREADS = NUM_MATH_THREADS + 128
    USE_MCAST_B = CLUSTER_M > 1
    USE_MCAST_A = CLUSTER_N > 1
    CLUSTER_SIZE = CLUSTER_M * CLUSTER_N
    UNIFORM_SB = (128 % BN == 0)

    # sSFB supports up to MAX_KB k-blocks in SMEM (16384 K for MAX_KB=128); falls back
    # seamlessly to direct SB global loads when kb_total > MAX_KB.
    MAX_KB = 128
    SFB_FLOATS = (MAX_KB if UNIFORM_SB else (MAX_KB * 2)) if USE_SMEM_SFB else 4

    EPI_BN = 64 if (BN % 64 == 0) else (32 if (BN % 32 == 0) else 16)
    EPI_SUBTILES = BN // EPI_BN
    EPI_GROUPS_PER_SUB = EPI_BN // 8
    FULL_SD = not ((BM == 256 and NUM_STAGES >= 4) or (BM == 16 and BN >= 160 and NUM_STAGES >= 10))
    SD_SLOTS = (EPI_SUBTILES * M_WAVES) if FULL_SD else 1
    EPI_TILE = (BM_WAVE, EPI_BN)
    SD_BYTES = BM_WAVE * EPI_BN * SD_SLOTS * 2
    GELU_CHUNK_G = min(BN // 8, SD_BYTES // (NUM_MATH_THREADS * 16))
    GELU_CHUNKS_PER_WAVE = (BN // 8 + GELU_CHUNK_G - 1) // GELU_CHUNK_G
    TOTAL_GELU_CHUNKS = M_WAVES * GELU_CHUNKS_PER_WAVE
    SFA_STAGE_STRIDE = max(32, BM)
    SFA_TOTAL_FLOATS = (NUM_STAGES - 1) * SFA_STAGE_STRIDE + max(64, BM)

    USE_SETREG = (NUM_MATH_WGS == 2)
    HIGH_REGS = (NUM_MATH_WGS == 2 and TWO_SETS and BN >= 96)
    PRODUCER_REGS = 24 if HIGH_REGS else 40
    MATH_REGS = 240 if HIGH_REGS else (248 if NUM_MATH_WGS == 1 else 232)
    MIN_CTA = 1 if USE_SETREG else 0
    ENABLE_RES = ENABLE_EPILOGUE and (not BIAS_GELU_ONLY)
    STAGE_BIAS_REGS = ENABLE_EPILOGUE and (M_WAVES == 1) and (BN <= 128) and ((not TWO_SETS) or (BN <= 64))
    DIRECT_REG_GELU = ENABLE_EPILOGUE and (M_WAVES == 1) and (BN <= 128)

    class DenseBsFp8GemmSm90:
        @cute.jit
        def __call__(
            self,
            A: cute.Tensor,           # [M, K] fp8
            B: cute.Tensor,           # [N, K] fp8
            SA: cute.Tensor,          # [m_pad, K//128] fp32 col-major (M fastest)
            SB: cute.Tensor,          # [ceil(N/128) * K//128] fp32
            Bias: cute.Tensor,        # [N] or [1] uint16 (bf16 bits)
            Res: cute.Tensor,         # [M*N] or [1] uint16 (bf16 bits)
            D: cute.Tensor,           # [M, N] bf16
            M: cutlass.Int32,
            N: cutlass.Int32,
            K: cutlass.Int32,
            grid_x: cutlass.Int32,
            swizzle_log2: cutlass.Int32,
            grp_tiles: cutlass.Int32,
            grp_mul: cutlass.Int32,
            grp_sh1: cutlass.Int32,
            grp_sh2: cutlass.Int32,
            last_w: cutlass.Int32,
            last_mul: cutlass.Int32,
            last_sh1: cutlass.Int32,
            last_sh2: cutlass.Int32,
            has_bias: cutlass.Int32,
            has_res: cutlass.Int32,
            act_code: cutlass.Int32,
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
            if cutlass.const_expr(BM < 64):
                sA_wgmma_one = hh.make_smem_layout_a(
                    LayoutEnum.ROW_MAJOR, (64, BN, BK), cutlass.Float8E4M3FN, 1
                )
                sA_wgmma_layout = cute.make_composed_layout(
                    sA_wgmma_one.inner,
                    0,
                    cute.append(
                        cute.select(sA_wgmma_one.outer, mode=[0, 1]),
                        cute.make_layout(NUM_STAGES, stride=BM * BK),
                    ),
                )
            else:
                sA_wgmma_layout = sA_layout
            sB_layout = hh.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (BM_WAVE, BN, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sSFA_layout = cute.make_layout((BM, 1, NUM_STAGES), stride=(1, BM, SFA_STAGE_STRIDE))
            sD_layout = hh.make_smem_layout_epi(
                cutlass.BFloat16, LayoutEnum.ROW_MAJOR, EPI_TILE, SD_SLOTS
            )

            tma_op_a = (
                cpasync.CopyBulkTensorTileG2SMulticastOp()
                if USE_MCAST_A
                else cpasync.CopyBulkTensorTileG2SOp()
            )
            tma_op_b = (
                cpasync.CopyBulkTensorTileG2SMulticastOp()
                if USE_MCAST_B
                else cpasync.CopyBulkTensorTileG2SOp()
            )
            tma_a, gA_tma = cpasync.make_tiled_tma_atom(
                tma_op_a, A, cute.select(sA_layout, mode=[0, 1]), (BM, BK), num_multicast=CLUSTER_N
            )
            tma_b, gB_tma = cpasync.make_tiled_tma_atom(
                tma_op_b, B, cute.select(sB_layout, mode=[0, 1]), (BN, BK), num_multicast=CLUSTER_M
            )
            tma_sfa, gSFA_tma = cpasync.make_tiled_tma_atom(
                tma_op_a, SA, cute.select(sSFA_layout, mode=[0, 1]), (BM, 1), num_multicast=CLUSTER_N
            )
            tma_d, gD_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                D,
                cute.select(sD_layout, mode=[0, 1]),
                EPI_TILE,
                num_multicast=1,
            )

            @cute.struct
            class SharedStorage:
                sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                sA: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sA_layout)], 1024]
                sB: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sB_layout)], 1024]
                sSFA: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SFA_TOTAL_FLOATS], 128]
                sSFB: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SFB_FLOATS], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            smem_bytes = SharedStorage.size_in_bytes()
            if cutlass.const_expr(CLUSTER_SIZE > 1):
                if pdl != cutlass.Int32(0):
                    self._kernel(
                        tma_a, gA_tma,
                        tma_b, gB_tma,
                        tma_sfa, gSFA_tma,
                        tma_d, gD_tma,
                        SB, Bias, Res,
                        M, N, K,
                        swizzle_log2,
                        grp_tiles, grp_mul, grp_sh1, grp_sh2,
                        last_w, last_mul, last_sh1, last_sh2,
                        has_bias, has_res, act_code, pdl,
                        tiled_mma, sA_layout, sA_wgmma_layout, sB_layout, sSFA_layout, sD_layout,
                    ).launch(
                        grid=[grid_x, 1, 1],
                        block=[NUM_THREADS, 1, 1],
                        cluster=[CLUSTER_SIZE, 1, 1],
                        smem=smem_bytes,
                        stream=stream,
                        use_pdl=True,
                        min_blocks_per_mp=MIN_CTA,
                    )
                else:
                    self._kernel(
                        tma_a, gA_tma,
                        tma_b, gB_tma,
                        tma_sfa, gSFA_tma,
                        tma_d, gD_tma,
                        SB, Bias, Res,
                        M, N, K,
                        swizzle_log2,
                        grp_tiles, grp_mul, grp_sh1, grp_sh2,
                        last_w, last_mul, last_sh1, last_sh2,
                        has_bias, has_res, act_code, pdl,
                        tiled_mma, sA_layout, sA_wgmma_layout, sB_layout, sSFA_layout, sD_layout,
                    ).launch(
                        grid=[grid_x, 1, 1],
                        block=[NUM_THREADS, 1, 1],
                        cluster=[CLUSTER_SIZE, 1, 1],
                        smem=smem_bytes,
                        stream=stream,
                        use_pdl=False,
                        min_blocks_per_mp=MIN_CTA,
                    )
            else:
                if pdl != cutlass.Int32(0):
                    self._kernel(
                        tma_a, gA_tma,
                        tma_b, gB_tma,
                        tma_sfa, gSFA_tma,
                        tma_d, gD_tma,
                        SB, Bias, Res,
                        M, N, K,
                        swizzle_log2,
                        grp_tiles, grp_mul, grp_sh1, grp_sh2,
                        last_w, last_mul, last_sh1, last_sh2,
                        has_bias, has_res, act_code, pdl,
                        tiled_mma, sA_layout, sA_wgmma_layout, sB_layout, sSFA_layout, sD_layout,
                    ).launch(
                        grid=[grid_x, 1, 1],
                        block=[NUM_THREADS, 1, 1],
                        smem=smem_bytes,
                        stream=stream,
                        use_pdl=True,
                        min_blocks_per_mp=MIN_CTA,
                    )
                else:
                    self._kernel(
                        tma_a, gA_tma,
                        tma_b, gB_tma,
                        tma_sfa, gSFA_tma,
                        tma_d, gD_tma,
                        SB, Bias, Res,
                        M, N, K,
                        swizzle_log2,
                        grp_tiles, grp_mul, grp_sh1, grp_sh2,
                        last_w, last_mul, last_sh1, last_sh2,
                        has_bias, has_res, act_code, pdl,
                        tiled_mma, sA_layout, sA_wgmma_layout, sB_layout, sSFA_layout, sD_layout,
                    ).launch(
                        grid=[grid_x, 1, 1],
                        block=[NUM_THREADS, 1, 1],
                        smem=smem_bytes,
                        stream=stream,
                        use_pdl=False,
                        min_blocks_per_mp=MIN_CTA,
                    )

        @cute.kernel
        def _kernel(
            self,
            tma_a: cute.CopyAtom, gA_tma: cute.Tensor,
            tma_b: cute.CopyAtom, gB_tma: cute.Tensor,
            tma_sfa: cute.CopyAtom, gSFA_tma: cute.Tensor,
            tma_d: cute.CopyAtom, gD_tma: cute.Tensor,
            SB: cute.Tensor,
            Bias: cute.Tensor,
            Res: cute.Tensor,
            M: cutlass.Int32,
            N: cutlass.Int32,
            K: cutlass.Int32,
            swizzle_log2: cutlass.Int32,
            grp_tiles: cutlass.Int32,
            grp_mul: cutlass.Int32,
            grp_sh1: cutlass.Int32,
            grp_sh2: cutlass.Int32,
            last_w: cutlass.Int32,
            last_mul: cutlass.Int32,
            last_sh1: cutlass.Int32,
            last_sh2: cutlass.Int32,
            has_bias: cutlass.Int32,
            has_res: cutlass.Int32,
            act_code: cutlass.Int32,
            pdl: cutlass.Int32,
            tiled_mma: cute.TiledMma,
            sA_layout: cute.ComposedLayout,
            sA_wgmma_layout: cute.ComposedLayout,
            sB_layout: cute.ComposedLayout,
            sSFA_layout: cute.Layout,
            sD_layout: cute.ComposedLayout,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdimx, _, _ = cute.arch.grid_dim()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(cute.arch.warp_idx(), "min"))
            lane_idx = tidx & cutlass.Int32(31)

            @cute.struct
            class SharedStorage:
                sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                sA: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sA_layout)], 1024]
                sB: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sB_layout)], 1024]
                sSFA: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SFA_TOTAL_FLOATS], 128]
                sSFB: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SFB_FLOATS], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sD = storage.sD.get_tensor(sD_layout.outer, swizzle=sD_layout.inner)
            sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
            sA_wgmma = (
                storage.sA.get_tensor(sA_wgmma_layout.outer, swizzle=sA_wgmma_layout.inner)
                if cutlass.const_expr(BM < 64)
                else sA
            )
            sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
            sSFA = storage.sSFA.get_tensor(sSFA_layout)
            sSFB = storage.sSFB.get_tensor(cute.make_layout(SFB_FLOATS))

            if warp_idx == cutlass.Int32(NUM_MATH_WGS * 4):
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_b)
                cpasync.prefetch_descriptor(tma_sfa)
                cpasync.prefetch_descriptor(tma_d)

            tma_tx_bytes = BM * BK + BN * BK + BM * 4
            cta_layout_vmnk = cute.make_layout((1, CLUSTER_M, CLUSTER_N, 1))
            producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, NUM_MATH_THREADS)
            mcast_mn = (1, 1) if (CLUSTER_SIZE == 1) else (1 if USE_MCAST_A else 0, 1 if USE_MCAST_B else 0)
            pipe = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_arr.data_ptr(),
                num_stages=NUM_STAGES,
                producer_group=producer_group,
                consumer_group=consumer_group,
                tx_count=tma_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                mcast_mode_mn=mcast_mn,
                enable_multicast_signaling=True,
                defer_sync=True,
            )

            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(CLUSTER_SIZE > 1):
                pipeline.pipeline_init_arrive(cluster_shape_mn=(CLUSTER_M, CLUSTER_N), is_relaxed=True)
                pipeline.pipeline_init_wait(cluster_shape_mn=(CLUSTER_M, CLUSTER_N))
            else:
                cute.arch.sync_threads()

            # Runtime-gated PDL wait BEFORE any TMA / global operand load (A, SA, Bias, Res).
            if cutlass.const_expr(USE_PDL):
                pdl_u = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(pdl, "min"))
                if pdl_u != cutlass.Int32(0):
                    pdl_wait_fence()

            kb_total = K >> cutlass.Int32(7)
            tiles_m_raw = (M + cutlass.Int32(BM - 1)) // cutlass.Int32(BM)
            tiles_n_raw = (N + cutlass.Int32(BN - 1)) // cutlass.Int32(BN)
            tiles_m = ((tiles_m_raw + cutlass.Int32(CLUSTER_M - 1)) // cutlass.Int32(CLUSTER_M)) * cutlass.Int32(CLUSTER_M)
            tiles_n = ((tiles_n_raw + cutlass.Int32(CLUSTER_N - 1)) // cutlass.Int32(CLUSTER_N)) * cutlass.Int32(CLUSTER_N)
            c_tiles_m = tiles_m // cutlass.Int32(CLUSTER_M)
            c_tiles_n = tiles_n // cutlass.Int32(CLUSTER_N)
            total_clusters = c_tiles_m * c_tiles_n
            num_launch_clusters = gdimx // cutlass.Int32(CLUSTER_SIZE)
            cluster_id = bidx // cutlass.Int32(CLUSTER_SIZE)
            rank_in_cluster = (
                cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(cute.arch.block_idx_in_cluster(), "min"))
                if cutlass.const_expr(CLUSTER_SIZE > 1)
                else cutlass.Int32(0)
            )
            rank_m = rank_in_cluster if cutlass.const_expr(CLUSTER_M > 1) else cutlass.Int32(0)
            rank_n = rank_in_cluster if cutlass.const_expr(CLUSTER_N > 1) else cutlass.Int32(0)
            swz_w = cutlass.Int32(1) << swizzle_log2
            swz_mask = swz_w - cutlass.Int32(1)

            if warp_idx >= cutlass.Int32(NUM_MATH_WGS * 4):
                # ---------------- PRODUCER WARPGROUP ----------------
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_decrease(PRODUCER_REGS)
                if warp_idx == cutlass.Int32(NUM_MATH_WGS * 4):
                    gA_tiled = cute.local_tile(gA_tma, (BM, BK), (None, None))
                    gB_tiled = cute.local_tile(gB_tma, (BN, BK), (None, None))
                    gSFA_tiled = cute.local_tile(gSFA_tma, (BM, 1), (None, None))
                    tAsA, tAgA = cpasync.tma_partition(
                        tma_a, rank_n, cute.make_layout(CLUSTER_N),
                        cute.group_modes(sA, 0, 2), cute.group_modes(gA_tiled, 0, 2),
                    )
                    tBsB, tBgB = cpasync.tma_partition(
                        tma_b, rank_m, cute.make_layout(CLUSTER_M),
                        cute.group_modes(sB, 0, 2), cute.group_modes(gB_tiled, 0, 2),
                    )
                    tSAsSA, tSAgSA = cpasync.tma_partition(
                        tma_sfa, rank_n, cute.make_layout(CLUSTER_N),
                        cute.group_modes(sSFA, 0, 2), cute.group_modes(gSFA_tiled, 0, 2),
                    )
                    mcast_mask_a = (
                        cpasync.create_tma_multicast_mask(cta_layout_vmnk, (0, rank_m, rank_n, 0), mcast_mode=2)
                        if cutlass.const_expr(USE_MCAST_A)
                        else None
                    )
                    mcast_mask_b = (
                        cpasync.create_tma_multicast_mask(cta_layout_vmnk, (0, rank_m, rank_n, 0), mcast_mode=1)
                        if cutlass.const_expr(USE_MCAST_B)
                        else None
                    )
                    prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, NUM_STAGES
                    )
                    cid = cluster_id
                    while cid < total_clusters:
                        grp_id, in_grp = fast_divmod_u32(cid, grp_tiles, grp_mul, grp_sh1, grp_sh2)
                        cm = cutlass.Int32(0)
                        cn = cutlass.Int32(0)
                        if cutlass.const_expr(USE_MCAST_A):
                            first_cn = grp_id << swizzle_log2
                            if first_cn + swz_w <= c_tiles_n:
                                cm = in_grp >> swizzle_log2
                                cn = first_cn + (in_grp & swz_mask)
                            else:
                                cm, cn_off = fast_divmod_u32(in_grp, last_w, last_mul, last_sh1, last_sh2)
                                cn = first_cn + cn_off
                        else:
                            first_cm = grp_id << swizzle_log2
                            if first_cm + swz_w <= c_tiles_m:
                                cn = in_grp >> swizzle_log2
                                cm = first_cm + (in_grp & swz_mask)
                            else:
                                cn, cm_off = fast_divmod_u32(in_grp, last_w, last_mul, last_sh1, last_sh2)
                                cm = first_cm + cm_off
                        tm = cm * cutlass.Int32(CLUSTER_M) + rank_m
                        tn = cn * cutlass.Int32(CLUSTER_N) + rank_n
                        if cutlass.const_expr(not TWO_SETS):
                            tm = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(tm, "min"))
                            tn = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(tn, "min"))

                        tAgA_tile = tAgA[(None, tm, None)]
                        tBgB_tile = tBgB[(None, tn, None)]
                        tSAgSA_tile = tSAgSA[(None, tm, None)]
                        for kb in cutlass.range(kb_total, unroll=4):
                            pipe.producer_acquire(prod_state)
                            mbar_ptr = pipe.producer_get_barrier(prod_state)
                            cute.copy(
                                tma_a, tAgA_tile[(None, kb)], tAsA[(None, prod_state.index)],
                                tma_bar_ptr=mbar_ptr, mcast_mask=mcast_mask_a,
                            )
                            cute.copy(
                                tma_b, tBgB_tile[(None, kb)], tBsB[(None, prod_state.index)],
                                tma_bar_ptr=mbar_ptr, mcast_mask=mcast_mask_b,
                            )
                            cute.copy(
                                tma_sfa, tSAgSA_tile[(None, kb)], tSAsSA[(None, prod_state.index)],
                                tma_bar_ptr=mbar_ptr, mcast_mask=mcast_mask_a,
                            )
                            pipe.producer_commit(prod_state)
                            prod_state.advance()
                        cid = cid + num_launch_clusters
                    if cluster_id < total_clusters:
                        pipe.producer_tail(prod_state)
            else:
                # ---------------- CONSUMER WARPGROUPS ----------------
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_increase(MATH_REGS)

                gD_tiled = cute.local_tile(gD_tma, EPI_TILE, (None, None))
                tDsD, tDgD = cpasync.tma_partition(
                    tma_d, cutlass.Int32(0), cute.make_layout(1),
                    cute.group_modes(sD, 0, 2), cute.group_modes(gD_tiled, 0, 2),
                )

                wg_u = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(warp_idx >> cutlass.Int32(2), "min"))
                thr_mma_u = tiled_mma.get_slice(wg_u * cutlass.Int32(128))
                if cutlass.const_expr(M_WAVES == 2):
                    sA_w0 = cute.local_tile(sA, (BM_WAVE, BK, NUM_STAGES), (0, 0, 0))
                    sA_w1 = cute.local_tile(sA, (BM_WAVE, BK, NUM_STAGES), (1, 0, 0))
                    pA0_raw = thr_mma_u.partition_A(sA_w0)
                    pA1_raw = thr_mma_u.partition_A(sA_w1)
                    pA0_u32 = cute.arch.warp_redux_sync(keep_live_u32(smem_ptr_to_u32(pA0_raw.iterator)), "min")
                    pA1_u32 = cute.arch.warp_redux_sync(keep_live_u32(smem_ptr_to_u32(pA1_raw.iterator)), "min")
                    tCrA0 = tiled_mma.make_fragment_A(
                        cute.make_tensor(
                            cute.make_ptr(
                                cutlass.Float8E4M3FN, pA0_u32, cute.AddressSpace.smem,
                                assumed_align=1024, swizzle_=sA_layout.inner,
                            ),
                            pA0_raw.layout,
                        )
                    )
                    tCrA1 = tiled_mma.make_fragment_A(
                        cute.make_tensor(
                            cute.make_ptr(
                                cutlass.Float8E4M3FN, pA1_u32, cute.AddressSpace.smem,
                                assumed_align=1024, swizzle_=sA_layout.inner,
                            ),
                            pA1_raw.layout,
                        )
                    )
                else:
                    pA0_raw = thr_mma_u.partition_A(sA_wgmma)
                    pA0_u32 = cute.arch.warp_redux_sync(keep_live_u32(smem_ptr_to_u32(pA0_raw.iterator)), "min")
                    tCrA0 = tiled_mma.make_fragment_A(
                        cute.make_tensor(
                            cute.make_ptr(
                                cutlass.Float8E4M3FN, pA0_u32, cute.AddressSpace.smem,
                                assumed_align=1024, swizzle_=sA_wgmma_layout.inner,
                            ),
                            pA0_raw.layout,
                        )
                    )
                    tCrA1 = tCrA0
                pB_raw = thr_mma_u.partition_B(sB)
                pB_u32 = cute.arch.warp_redux_sync(keep_live_u32(smem_ptr_to_u32(pB_raw.iterator)), "min")
                tCrB = tiled_mma.make_fragment_B(
                    cute.make_tensor(
                        cute.make_ptr(
                            cutlass.Float8E4M3FN, pB_u32, cute.AddressSpace.smem,
                            assumed_align=1024, swizzle_=sB_layout.inner,
                        ),
                        pB_raw.layout,
                    )
                )

                acc_wave_shape = tiled_mma.partition_shape_C((BM_WAVE, BN))
                acc0 = cute.make_rmem_tensor(acc_wave_shape, cutlass.Float32)
                acc1 = cute.make_rmem_tensor(acc_wave_shape, cutlass.Float32) if cutlass.const_expr(TWO_SETS) else acc0
                final_acc0 = cute.make_rmem_tensor(acc_wave_shape, cutlass.Float32)
                final_acc1 = cute.make_rmem_tensor(acc_wave_shape, cutlass.Float32) if cutlass.const_expr(M_WAVES == 2) else final_acc0

                tiled_mma_epi = hh.make_trivial_tiled_mma(
                    cutlass.Float8E4M3FN,
                    cutlass.Float8E4M3FN,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                    cutlass.Float32,
                    (NUM_MATH_WGS, 1, 1),
                    (64, EPI_BN),
                )
                smem_store_atom = hh.get_smem_store_op(
                    LayoutEnum.ROW_MAJOR, cutlass.BFloat16, cutlass.Float32
                )
                tiled_copy_r2s = cute.make_tiled_copy_C(smem_store_atom, tiled_mma_epi)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sD_all = thr_copy_r2s.partition_D(sD)
                rD_bf16 = cute.make_rmem_tensor(tiled_mma_epi.partition_shape_C((BM_WAVE, EPI_BN)), cutlass.BFloat16)
                tRS_rD = thr_copy_r2s.retile(rD_bf16)

                wg_idx = tidx >> cutlass.Int32(7)
                w_in_wg = (tidx >> cutlass.Int32(5)) & cutlass.Int32(3)
                r0_local = wg_idx * cutlass.Int32(64) + w_in_wg * cutlass.Int32(16) + (lane_idx >> cutlass.Int32(2))
                r1_local = r0_local + cutlass.Int32(8)
                col_lane_off = (lane_idx & cutlass.Int32(3)) << cutlass.Int32(1)

                num_k_sub = BK // 32
                num_groups = BN // 8
                sb_rows_total = (N + cutlass.Int32(127)) >> cutlass.Int32(7)
                use_sfb_smem_rt = kb_total <= cutlass.Int32(MAX_KB)

                has_epi = (has_bias | act_code) if cutlass.const_expr(BIAS_GELU_ONLY) else (has_bias | has_res | act_code)
                bias_base = cutlass.Int64(Bias.iterator.toint()) if cutlass.const_expr(ENABLE_EPILOGUE) else cutlass.Int64(0)
                res_base = cutlass.Int64(Res.iterator.toint()) if cutlass.const_expr(ENABLE_RES) else cutlass.Int64(0)
                bias_al4 = (
                    (cutlass.Int32(1) if ((bias_base & cutlass.Int64(3)) == cutlass.Int64(0)) else cutlass.Int32(0))
                    if cutlass.const_expr(ENABLE_EPILOGUE)
                    else cutlass.Int32(0)
                )
                res_al4 = (
                    (
                        cutlass.Int32(1)
                        if (((res_base & cutlass.Int64(3)) == cutlass.Int64(0)) and ((N & cutlass.Int32(1)) == cutlass.Int32(0)))
                        else cutlass.Int32(0)
                    )
                    if cutlass.const_expr(ENABLE_RES)
                    else cutlass.Int32(0)
                )

                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)
                release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)
                epi_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NUM_MATH_THREADS)
                sSFA_r0_base = keep_live_u32(
                    smem_ptr_to_u32(storage.sSFA.data_ptr()) + cutlass.Uint32(r0_local * cutlass.Int32(4))
                )
                sSFB_base = keep_live_u32(smem_ptr_to_u32(storage.sSFB.data_ptr()))
                SFB_LOAD_STRIDE = NUM_MATH_THREADS - 32
                r_bias_staged = (
                    cute.make_rmem_tensor((num_groups,), cutlass.Uint32)
                    if cutlass.const_expr(STAGE_BIAS_REGS)
                    else None
                )

                cid = cluster_id
                while cid < total_clusters:
                    grp_id, in_grp = fast_divmod_u32(cid, grp_tiles, grp_mul, grp_sh1, grp_sh2)
                    cm = cutlass.Int32(0)
                    cn = cutlass.Int32(0)
                    if cutlass.const_expr(USE_MCAST_A):
                        first_cn = grp_id << swizzle_log2
                        if first_cn + swz_w <= c_tiles_n:
                            cm = in_grp >> swizzle_log2
                            cn = first_cn + (in_grp & swz_mask)
                        else:
                            cm, cn_off = fast_divmod_u32(in_grp, last_w, last_mul, last_sh1, last_sh2)
                            cn = first_cn + cn_off
                    else:
                        first_cm = grp_id << swizzle_log2
                        if first_cm + swz_w <= c_tiles_m:
                            cn = in_grp >> swizzle_log2
                            cm = first_cm + (in_grp & swz_mask)
                        else:
                            cn, cm_off = fast_divmod_u32(in_grp, last_w, last_mul, last_sh1, last_sh2)
                            cm = first_cm + cm_off
                    tm = cm * cutlass.Int32(CLUSTER_M) + rank_m
                    tn = cn * cutlass.Int32(CLUSTER_N) + rank_n
                    if cutlass.const_expr(not TWO_SETS):
                        tm = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(tm, "min"))
                        tn = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(tn, "min"))

                    m0_tile = tm * cutlass.Int32(BM)
                    n0 = tn * cutlass.Int32(BN)
                    sb_idx0 = n0 >> cutlass.Int32(7)
                    sb_idx1 = sb_idx0 + cutlass.Int32(1)
                    num_former = (cutlass.Int32(128) - (n0 & cutlass.Int32(127))) >> cutlass.Int32(3)
                    sb_row0 = sb_idx0 * kb_total
                    sb_row1 = sb_idx1 * kb_total

                    # Pre-stage bias into registers ahead of sSFB + K-loop (matching 0.3.0 DenseOperandPolicy)
                    if cutlass.const_expr(STAGE_BIAS_REGS):
                        if has_bias != cutlass.Int32(0) and tm < tiles_m_raw and tn < tiles_n_raw:
                            if bias_al4 != cutlass.Int32(0):
                                for ga in cutlass.range_constexpr(num_groups):
                                    col_k = n0 + cutlass.Int32(ga * 8) + col_lane_off
                                    r_bias_staged[ga] = (
                                        ld_global_u32_coherent(bias_base + (cutlass.Int64(col_k) << cutlass.Int64(1)))
                                        if col_k < N
                                        else cutlass.Uint32(0)
                                    )
                            else:
                                for ga in cutlass.range_constexpr(num_groups):
                                    col_k = n0 + cutlass.Int32(ga * 8) + col_lane_off
                                    b0_u16, b1_u16 = load_bf16_pair_coherent(
                                        bias_base, cutlass.Int64(col_k), cutlass.Int32(0),
                                        col_k < N, (col_k + cutlass.Int32(1)) < N,
                                    )
                                    r_bias_staged[ga] = cutlass.Uint32(b0_u16) | (
                                        cutlass.Uint32(b1_u16) << cutlass.Uint32(16)
                                    )

                    if cutlass.const_expr(USE_SMEM_SFB):
                        if use_sfb_smem_rt:
                            # Skip warp 0 so sSFB loads overlap with previous tile's TMA_D store
                            if tidx >= cutlass.Int32(32):
                                load_tid = tidx - cutlass.Int32(32)
                                for off in cutlass.range_constexpr(0, MAX_KB, SFB_LOAD_STRIDE):
                                    idx_sfb = load_tid + cutlass.Int32(off)
                                    if idx_sfb < kb_total:
                                        sSFB[idx_sfb] = (
                                            SB[sb_row0 + idx_sfb]
                                            if sb_idx0 < sb_rows_total
                                            else cutlass.Float32(0.0)
                                        )
                                        if cutlass.const_expr(not UNIFORM_SB):
                                            sSFB[cutlass.Int32(MAX_KB) + idx_sfb] = (
                                                SB[sb_row1 + idx_sfb]
                                                if sb_idx1 < sb_rows_total
                                                else cutlass.Float32(0.0)
                                            )
                            epi_bar.arrive_and_wait()

                    final_acc0.fill(0.0)
                    if cutlass.const_expr(M_WAVES == 2):
                        final_acc1.fill(0.0)

                    # Prefetch bias (L1, when not register-staged) & residual (L2) ahead of the K-loop
                    if cutlass.const_expr(ENABLE_EPILOGUE):
                        if has_epi != cutlass.Int32(0) and tm < tiles_m_raw and tn < tiles_n_raw:
                            if cutlass.const_expr(not STAGE_BIAS_REGS):
                                if has_bias != cutlass.Int32(0):
                                    BIAS_LINES = (BN * 2 + 125) // 128 + 1
                                    if tidx < cutlass.Int32(BIAS_LINES):
                                        b_first = bias_base + (cutlass.Int64(n0) << cutlass.Int64(1))
                                        n_end = n0 + cutlass.Int32(BN)
                                        if n_end > N:
                                            n_end = N
                                        b_last = bias_base + (cutlass.Int64(n_end) << cutlass.Int64(1)) - cutlass.Int64(1)
                                        b_addr = b_first if tidx == cutlass.Int32(0) else (
                                            (b_first & cutlass.Int64(-128)) + cutlass.Int64(tidx << cutlass.Int32(7))
                                        )
                                        if b_addr <= b_last:
                                            prefetch_l1(b_addr)
                            if cutlass.const_expr(ENABLE_RES):
                                if has_res != cutlass.Int32(0):
                                    RES_LINES_PER_ROW = (BN * 2 + 125) // 128 + 1
                                    RES_TOTAL_LINES = BM * RES_LINES_PER_ROW
                                    n_end = n0 + cutlass.Int32(BN)
                                    if n_end > N:
                                        n_end = N
                                    for lp in cutlass.range_constexpr((RES_TOTAL_LINES + NUM_MATH_THREADS - 1) // NUM_MATH_THREADS):
                                        lidx = tidx + cutlass.Int32(lp * NUM_MATH_THREADS)
                                        if lidx < cutlass.Int32(RES_TOTAL_LINES):
                                            rr = lidx // cutlass.Int32(RES_LINES_PER_ROW)
                                            ll = lidx - rr * cutlass.Int32(RES_LINES_PER_ROW)
                                            gr = m0_tile + rr
                                            if gr < M:
                                                r_first = res_base + ((cutlass.Int64(gr) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(1))
                                                r_last = res_base + ((cutlass.Int64(gr) * cutlass.Int64(N) + cutlass.Int64(n_end)) << cutlass.Int64(1)) - cutlass.Int64(1)
                                                r_addr = r_first if ll == cutlass.Int32(0) else (
                                                    (r_first & cutlass.Int64(-128)) + cutlass.Int64(ll << cutlass.Int32(7))
                                                )
                                                if r_addr <= r_last:
                                                    prefetch_l2(r_addr)

                    if cutlass.const_expr(USE_SMEM_SFB) and use_sfb_smem_rt:
                        if cutlass.const_expr(TWO_SETS):
                            K_CHUNK_2S = 4
                            FORMER_2S = (
                                (6, 4, 2)
                                if (BN == 48)
                                else ((10, 8, 6, 4, 2) if (BN == 80) else ((12, 8, 4) if (BN == 96) else (0,)))
                            )
                            n_full_2s = (kb_total // cutlass.Int32(K_CHUNK_2S)) * cutlass.Int32(K_CHUNK_2S)
                            nf_clamped_2s = num_former if num_former < cutlass.Int32(num_groups) else cutlass.Int32(num_groups)
                            if cutlass.const_expr(UNIFORM_SB):
                                kb_base = cutlass.Int32(0)
                                while kb_base < n_full_2s:
                                    p_s0 = cutlass.Float32(0.0)
                                    p_s1 = cutlass.Float32(0.0)
                                    peek = pipe.consumer_try_wait(cons_state)
                                    for c in cutlass.range_constexpr(K_CHUNK_2S):
                                        cur_kb = kb_base + cutlass.Int32(c)
                                        acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                        acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                        sb0 = lds_f32(sSFB_base + cutlass.Uint32(cur_kb << cutlass.Int32(2)))
                                        pipe.consumer_wait(cons_state, peek)
                                        st = cons_state.index
                                        sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                                        sa0 = lds_f32(sfa_a)
                                        sa1 = lds_f32(sfa_a + cutlass.Uint32(32))
                                        warpgroup.fence()
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                        for k_sub in cutlass.range_constexpr(num_k_sub):
                                            cute.gemm(tiled_mma, acc_cur, tCrA0[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc_cur)
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                        warpgroup.commit_group()
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        cons_state.advance()
                                        if cutlass.const_expr(c > 0):
                                            warpgroup.wait_group(1)
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                            if cutlass.const_expr(c + 1 < K_CHUNK_2S):
                                                peek = pipe.consumer_try_wait(cons_state)
                                            for g in cutlass.range_constexpr(num_groups):
                                                final_acc0[((0, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc_prev[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                final_acc0[((1, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc_prev[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                final_acc0[((0, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc_prev[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                final_acc0[((1, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc_prev[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                        else:
                                            peek = pipe.consumer_try_wait(cons_state)
                                        p_s0 = mul_rn_f32(sa0, sb0)
                                        p_s1 = mul_rn_f32(sa1, sb0)
                                    warpgroup.wait_group(0)
                                    pipe.consumer_release(release_state)
                                    release_state.advance()
                                    for g in cutlass.range_constexpr(num_groups):
                                        final_acc0[((0, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc1[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                        final_acc0[((1, 0, g), 0, 0)] = fma_rn_f32(p_s0, acc1[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                        final_acc0[((0, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc1[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                        final_acc0[((1, 1, g), 0, 0)] = fma_rn_f32(p_s1, acc1[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                    kb_base = kb_base + cutlass.Int32(K_CHUNK_2S)
                                while kb_base < kb_total:
                                    sb0 = lds_f32(sSFB_base + cutlass.Uint32(kb_base << cutlass.Int32(2)))
                                    pipe.consumer_wait(cons_state)
                                    st = cons_state.index
                                    sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                                    sa0 = lds_f32(sfa_a)
                                    sa1 = lds_f32(sfa_a + cutlass.Uint32(32))
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc0, tCrA0[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc0)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    fence_proxy_async_cta()
                                    sync_warp()
                                    warpgroup.wait_group(0)
                                    pipe.consumer_release(release_state)
                                    release_state.advance()
                                    sc0 = mul_rn_f32(sa0, sb0)
                                    sc1 = mul_rn_f32(sa1, sb0)
                                    for g in cutlass.range_constexpr(num_groups):
                                        final_acc0[((0, 0, g), 0, 0)] = fma_rn_f32(sc0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                        final_acc0[((1, 0, g), 0, 0)] = fma_rn_f32(sc0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                        final_acc0[((0, 1, g), 0, 0)] = fma_rn_f32(sc1, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                        final_acc0[((1, 1, g), 0, 0)] = fma_rn_f32(sc1, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                    cons_state.advance()
                                    kb_base = kb_base + cutlass.Int32(1)
                            else:
                                for fc in cutlass.range_constexpr(len(FORMER_2S)):
                                    if nf_clamped_2s == cutlass.Int32(FORMER_2S[fc]):
                                        kb_base = cutlass.Int32(0)
                                        while kb_base < n_full_2s:
                                            p_s00 = cutlass.Float32(0.0)
                                            p_s10 = cutlass.Float32(0.0)
                                            p_s01 = cutlass.Float32(0.0)
                                            p_s11 = cutlass.Float32(0.0)
                                            peek = pipe.consumer_try_wait(cons_state)
                                            for c in cutlass.range_constexpr(K_CHUNK_2S):
                                                cur_kb = kb_base + cutlass.Int32(c)
                                                acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                                acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                                sb0 = lds_f32(sSFB_base + cutlass.Uint32(cur_kb << cutlass.Int32(2)))
                                                sb1 = (
                                                    lds_f32(sSFB_base + cutlass.Uint32((cur_kb + cutlass.Int32(MAX_KB)) << cutlass.Int32(2)))
                                                    if cutlass.const_expr(FORMER_2S[fc] < num_groups)
                                                    else sb0
                                                )
                                                pipe.consumer_wait(cons_state, peek)
                                                st = cons_state.index
                                                sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                                                sa0 = lds_f32(sfa_a)
                                                sa1 = lds_f32(sfa_a + cutlass.Uint32(32))
                                                warpgroup.fence()
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                                    cute.gemm(tiled_mma, acc_cur, tCrA0[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc_cur)
                                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                                warpgroup.commit_group()
                                                fence_proxy_async_cta()
                                                sync_warp()
                                                cons_state.advance()
                                                if cutlass.const_expr(c > 0):
                                                    warpgroup.wait_group(1)
                                                    pipe.consumer_release(release_state)
                                                    release_state.advance()
                                                    if cutlass.const_expr(c + 1 < K_CHUNK_2S):
                                                        peek = pipe.consumer_try_wait(cons_state)
                                                    for g in cutlass.range_constexpr(num_groups):
                                                        s0 = p_s00 if cutlass.const_expr(g < FORMER_2S[fc]) else p_s01
                                                        s1 = p_s10 if cutlass.const_expr(g < FORMER_2S[fc]) else p_s11
                                                        final_acc0[((0, 0, g), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                        final_acc0[((1, 0, g), 0, 0)] = fma_rn_f32(s0, acc_prev[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                        final_acc0[((0, 1, g), 0, 0)] = fma_rn_f32(s1, acc_prev[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                        final_acc0[((1, 1, g), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                                else:
                                                    peek = pipe.consumer_try_wait(cons_state)
                                                p_s00 = mul_rn_f32(sa0, sb0)
                                                p_s10 = mul_rn_f32(sa1, sb0)
                                                p_s01 = mul_rn_f32(sa0, sb1) if cutlass.const_expr(FORMER_2S[fc] < num_groups) else p_s00
                                                p_s11 = mul_rn_f32(sa1, sb1) if cutlass.const_expr(FORMER_2S[fc] < num_groups) else p_s10
                                            warpgroup.wait_group(0)
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                            for g in cutlass.range_constexpr(num_groups):
                                                s0 = p_s00 if cutlass.const_expr(g < FORMER_2S[fc]) else p_s01
                                                s1 = p_s10 if cutlass.const_expr(g < FORMER_2S[fc]) else p_s11
                                                final_acc0[((0, 0, g), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                final_acc0[((1, 0, g), 0, 0)] = fma_rn_f32(s0, acc1[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                final_acc0[((0, 1, g), 0, 0)] = fma_rn_f32(s1, acc1[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                final_acc0[((1, 1, g), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                            kb_base = kb_base + cutlass.Int32(K_CHUNK_2S)
                                        while kb_base < kb_total:
                                            sb0 = lds_f32(sSFB_base + cutlass.Uint32(kb_base << cutlass.Int32(2)))
                                            sb1 = (
                                                lds_f32(sSFB_base + cutlass.Uint32((kb_base + cutlass.Int32(MAX_KB)) << cutlass.Int32(2)))
                                                if cutlass.const_expr(FORMER_2S[fc] < num_groups)
                                                else sb0
                                            )
                                            pipe.consumer_wait(cons_state)
                                            st = cons_state.index
                                            sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                                            sa0 = lds_f32(sfa_a)
                                            sa1 = lds_f32(sfa_a + cutlass.Uint32(32))
                                            warpgroup.fence()
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                                cute.gemm(tiled_mma, acc0, tCrA0[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc0)
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                            warpgroup.commit_group()
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            warpgroup.wait_group(0)
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                            sc00 = mul_rn_f32(sa0, sb0)
                                            sc10 = mul_rn_f32(sa1, sb0)
                                            sc01 = mul_rn_f32(sa0, sb1) if cutlass.const_expr(FORMER_2S[fc] < num_groups) else sc00
                                            sc11 = mul_rn_f32(sa1, sb1) if cutlass.const_expr(FORMER_2S[fc] < num_groups) else sc10
                                            for g in cutlass.range_constexpr(num_groups):
                                                s0 = sc00 if cutlass.const_expr(g < FORMER_2S[fc]) else sc01
                                                s1 = sc10 if cutlass.const_expr(g < FORMER_2S[fc]) else sc11
                                                final_acc0[((0, 0, g), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                final_acc0[((1, 0, g), 0, 0)] = fma_rn_f32(s0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                final_acc0[((0, 1, g), 0, 0)] = fma_rn_f32(s1, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                final_acc0[((1, 1, g), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                            cons_state.advance()
                                            kb_base = kb_base + cutlass.Int32(1)
                        else:
                            UNROLL_K = 2 if (M_WAVES == 2) else (4 if (BN in (80, 160)) else (5 if (NUM_STAGES == 5 and UNIFORM_SB) else 8))
                            FORMER_CASES = (
                                (16, 12, 8, 4)
                                if (BN == 160)
                                else ((16, 8) if (BN == 192) else ((10, 8, 6, 4, 2) if (BN == 80) else ((12, 8, 4) if (BN == 96) else ((6, 4, 2) if (BN == 48) else (0,)))))
                            )
                            if cutlass.const_expr(UNIFORM_SB):
                                peek = pipe.consumer_try_wait(cons_state)
                                for kb in cutlass.range(kb_total, unroll=UNROLL_K):
                                    sb0 = lds_f32(sSFB_base + cutlass.Uint32(kb << cutlass.Int32(2)))
                                    pipe.consumer_wait(cons_state, peek)
                                    st = cons_state.index
                                    sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                                    sa0_0 = lds_f32(sfa_a)
                                    sa1_0 = lds_f32(sfa_a + cutlass.Uint32(32))
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc0, tCrA0[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc0)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    if cutlass.const_expr(M_WAVES == 1):
                                        fence_proxy_async_cta()
                                        sync_warp()
                                    warpgroup.wait_group(0)
                                    if cutlass.const_expr(M_WAVES == 1):
                                        pipe.consumer_release(cons_state)
                                        cons_state.advance()
                                        if kb + cutlass.Int32(1) < kb_total:
                                            peek = pipe.consumer_try_wait(cons_state)
                                    sc00 = mul_rn_f32(sa0_0, sb0)
                                    sc10 = mul_rn_f32(sa1_0, sb0)
                                    for g in cutlass.range_constexpr(num_groups):
                                        final_acc0[((0, 0, g), 0, 0)] = fma_rn_f32(sc00, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                        final_acc0[((1, 0, g), 0, 0)] = fma_rn_f32(sc00, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                        final_acc0[((0, 1, g), 0, 0)] = fma_rn_f32(sc10, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                        final_acc0[((1, 1, g), 0, 0)] = fma_rn_f32(sc10, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                    if cutlass.const_expr(M_WAVES == 2):
                                        sa0_1 = lds_f32(sfa_a + cutlass.Uint32(512))
                                        sa1_1 = lds_f32(sfa_a + cutlass.Uint32(544))
                                        warpgroup.fence()
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                        for k_sub in cutlass.range_constexpr(num_k_sub):
                                            cute.gemm(tiled_mma, acc0, tCrA1[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc0)
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                        warpgroup.commit_group()
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        warpgroup.wait_group(0)
                                        pipe.consumer_release(cons_state)
                                        cons_state.advance()
                                        if kb + cutlass.Int32(1) < kb_total:
                                            peek = pipe.consumer_try_wait(cons_state)
                                        sc00_1 = mul_rn_f32(sa0_1, sb0)
                                        sc10_1 = mul_rn_f32(sa1_1, sb0)
                                        for g in cutlass.range_constexpr(num_groups):
                                            final_acc1[((0, 0, g), 0, 0)] = fma_rn_f32(sc00_1, acc0[((0, 0, g), 0, 0)], final_acc1[((0, 0, g), 0, 0)])
                                            final_acc1[((1, 0, g), 0, 0)] = fma_rn_f32(sc00_1, acc0[((1, 0, g), 0, 0)], final_acc1[((1, 0, g), 0, 0)])
                                            final_acc1[((0, 1, g), 0, 0)] = fma_rn_f32(sc10_1, acc0[((0, 1, g), 0, 0)], final_acc1[((0, 1, g), 0, 0)])
                                            final_acc1[((1, 1, g), 0, 0)] = fma_rn_f32(sc10_1, acc0[((1, 1, g), 0, 0)], final_acc1[((1, 1, g), 0, 0)])
                            else:
                                nf_clamped = num_former if num_former < cutlass.Int32(num_groups) else cutlass.Int32(num_groups)
                                for fc in cutlass.range_constexpr(len(FORMER_CASES)):
                                    if nf_clamped == cutlass.Int32(FORMER_CASES[fc]):
                                        peek = pipe.consumer_try_wait(cons_state)
                                        for kb in cutlass.range(kb_total, unroll=UNROLL_K):
                                            sb0 = lds_f32(sSFB_base + cutlass.Uint32(kb << cutlass.Int32(2)))
                                            sb1 = (
                                                lds_f32(sSFB_base + cutlass.Uint32((kb + cutlass.Int32(MAX_KB)) << cutlass.Int32(2)))
                                                if cutlass.const_expr(FORMER_CASES[fc] < num_groups)
                                                else sb0
                                            )
                                            pipe.consumer_wait(cons_state, peek)
                                            st = cons_state.index
                                            sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                                            sa0_0 = lds_f32(sfa_a)
                                            sa1_0 = lds_f32(sfa_a + cutlass.Uint32(32))
                                            warpgroup.fence()
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                                cute.gemm(tiled_mma, acc0, tCrA0[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc0)
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                            warpgroup.commit_group()
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            warpgroup.wait_group(0)
                                            pipe.consumer_release(cons_state)
                                            cons_state.advance()
                                            if kb + cutlass.Int32(1) < kb_total:
                                                peek = pipe.consumer_try_wait(cons_state)
                                            sc00 = mul_rn_f32(sa0_0, sb0)
                                            sc10 = mul_rn_f32(sa1_0, sb0)
                                            sc01 = mul_rn_f32(sa0_0, sb1) if cutlass.const_expr(FORMER_CASES[fc] < num_groups) else sc00
                                            sc11 = mul_rn_f32(sa1_0, sb1) if cutlass.const_expr(FORMER_CASES[fc] < num_groups) else sc10
                                            for g in cutlass.range_constexpr(num_groups):
                                                s0 = sc00 if cutlass.const_expr(g < FORMER_CASES[fc]) else sc01
                                                s1 = sc10 if cutlass.const_expr(g < FORMER_CASES[fc]) else sc11
                                                final_acc0[((0, 0, g), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                final_acc0[((1, 0, g), 0, 0)] = fma_rn_f32(s0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                final_acc0[((0, 1, g), 0, 0)] = fma_rn_f32(s1, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                final_acc0[((1, 1, g), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                    else:
                        # Cold fallback for K > MAX_KB * 128 (> 16384): zero impact on hot K-loop I-cache/branches
                        for kb in cutlass.range(kb_total, unroll=1):
                            sb0 = SB[sb_row0 + kb] if sb_idx0 < sb_rows_total else cutlass.Float32(0.0)
                            sb1 = (
                                (SB[sb_row1 + kb] if sb_idx1 < sb_rows_total else cutlass.Float32(0.0))
                                if cutlass.const_expr(not UNIFORM_SB)
                                else sb0
                            )
                            pipe.consumer_wait(cons_state)
                            st = cons_state.index
                            sfa_a = sSFA_r0_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                            sa0_0 = lds_f32(sfa_a)
                            sa1_0 = lds_f32(sfa_a + cutlass.Uint32(32))
                            warpgroup.fence()
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                cute.gemm(tiled_mma, acc0, tCrA0[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc0)
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                            warpgroup.commit_group()
                            sc00 = mul_rn_f32(sa0_0, sb0)
                            sc10 = mul_rn_f32(sa1_0, sb0)
                            sc01 = mul_rn_f32(sa0_0, sb1) if cutlass.const_expr(not UNIFORM_SB) else sc00
                            sc11 = mul_rn_f32(sa1_0, sb1) if cutlass.const_expr(not UNIFORM_SB) else sc10
                            if cutlass.const_expr(M_WAVES == 1):
                                fence_proxy_async_cta()
                                sync_warp()
                            warpgroup.wait_group(0)
                            if cutlass.const_expr(M_WAVES == 1):
                                pipe.consumer_release(cons_state)
                                if cutlass.const_expr(TWO_SETS):
                                    release_state.advance()
                            for g in cutlass.range_constexpr(num_groups):
                                use_f = True if cutlass.const_expr(UNIFORM_SB) else (cutlass.Int32(g) < num_former)
                                s0 = sc00 if use_f else sc01
                                s1 = sc10 if use_f else sc11
                                final_acc0[((0, 0, g), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                final_acc0[((1, 0, g), 0, 0)] = fma_rn_f32(s0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                final_acc0[((0, 1, g), 0, 0)] = fma_rn_f32(s1, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                final_acc0[((1, 1, g), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                            if cutlass.const_expr(M_WAVES == 2):
                                sa0_1 = lds_f32(sfa_a + cutlass.Uint32(512))
                                sa1_1 = lds_f32(sfa_a + cutlass.Uint32(544))
                                warpgroup.fence()
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc0, tCrA1[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc0)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                warpgroup.commit_group()
                                sc00_1 = mul_rn_f32(sa0_1, sb0)
                                sc10_1 = mul_rn_f32(sa1_1, sb0)
                                fence_proxy_async_cta()
                                sync_warp()
                                warpgroup.wait_group(0)
                                pipe.consumer_release(cons_state)
                                for g in cutlass.range_constexpr(num_groups):
                                    final_acc1[((0, 0, g), 0, 0)] = fma_rn_f32(sc00_1, acc0[((0, 0, g), 0, 0)], final_acc1[((0, 0, g), 0, 0)])
                                    final_acc1[((1, 0, g), 0, 0)] = fma_rn_f32(sc00_1, acc0[((1, 0, g), 0, 0)], final_acc1[((1, 0, g), 0, 0)])
                                    final_acc1[((0, 1, g), 0, 0)] = fma_rn_f32(sc10_1, acc0[((0, 1, g), 0, 0)], final_acc1[((0, 1, g), 0, 0)])
                                    final_acc1[((1, 1, g), 0, 0)] = fma_rn_f32(sc10_1, acc0[((1, 1, g), 0, 0)], final_acc1[((1, 1, g), 0, 0)])
                            cons_state.advance()

                    # ---------------- EPILOGUE + DEFERRED TMA STORE ----------------
                    if tm < tiles_m_raw and tn < tiles_n_raw:
                        sd_scratch_used = cutlass.Int32(0)
                        if cutlass.const_expr(ENABLE_EPILOGUE):
                            if has_epi != cutlass.Int32(0):
                                # Pass 1: Bias (pre-staged in registers ahead of K-loop when STAGE_BIAS_REGS,
                                # else parallel burst LDG from L1)
                                EPI_STEP = 2 if M_WAVES == 2 else 4
                                if has_bias != cutlass.Int32(0):
                                    if cutlass.const_expr(STAGE_BIAS_REGS):
                                        for ga in cutlass.range_constexpr(num_groups):
                                            w_b = r_bias_staged[ga]
                                            bf0 = dense_bias_term_u16(cutlass.Uint16(w_b & cutlass.Uint32(0xFFFF)))
                                            bf1 = dense_bias_term_u16(cutlass.Uint16((w_b >> cutlass.Uint32(16)) & cutlass.Uint32(0xFFFF)))
                                            final_acc0[((0, 0, ga), 0, 0)] = add_rn_f32(final_acc0[((0, 0, ga), 0, 0)], bf0)
                                            final_acc0[((1, 0, ga), 0, 0)] = add_rn_f32(final_acc0[((1, 0, ga), 0, 0)], bf1)
                                            final_acc0[((0, 1, ga), 0, 0)] = add_rn_f32(final_acc0[((0, 1, ga), 0, 0)], bf0)
                                            final_acc0[((1, 1, ga), 0, 0)] = add_rn_f32(final_acc0[((1, 1, ga), 0, 0)], bf1)
                                    elif bias_al4 != cutlass.Int32(0):
                                        for g0 in cutlass.range_constexpr(0, num_groups, EPI_STEP):
                                            g_cnt = min(EPI_STEP, num_groups - g0)
                                            r_bw = cute.make_rmem_tensor((g_cnt,), cutlass.Uint32)
                                            for k in cutlass.range_constexpr(g_cnt):
                                                col_k = n0 + cutlass.Int32((g0 + k) * 8) + col_lane_off
                                                r_bw[k] = (
                                                    ld_global_u32_coherent(bias_base + (cutlass.Int64(col_k) << cutlass.Int64(1)))
                                                    if col_k < N
                                                    else cutlass.Uint32(0)
                                                )
                                            for k in cutlass.range_constexpr(g_cnt):
                                                w_b = r_bw[k]
                                                bf0 = dense_bias_term_u16(cutlass.Uint16(w_b & cutlass.Uint32(0xFFFF)))
                                                bf1 = dense_bias_term_u16(cutlass.Uint16((w_b >> cutlass.Uint32(16)) & cutlass.Uint32(0xFFFF)))
                                                ga = g0 + k
                                                final_acc0[((0, 0, ga), 0, 0)] = add_rn_f32(final_acc0[((0, 0, ga), 0, 0)], bf0)
                                                final_acc0[((1, 0, ga), 0, 0)] = add_rn_f32(final_acc0[((1, 0, ga), 0, 0)], bf1)
                                                final_acc0[((0, 1, ga), 0, 0)] = add_rn_f32(final_acc0[((0, 1, ga), 0, 0)], bf0)
                                                final_acc0[((1, 1, ga), 0, 0)] = add_rn_f32(final_acc0[((1, 1, ga), 0, 0)], bf1)
                                                if cutlass.const_expr(M_WAVES == 2):
                                                    final_acc1[((0, 0, ga), 0, 0)] = add_rn_f32(final_acc1[((0, 0, ga), 0, 0)], bf0)
                                                    final_acc1[((1, 0, ga), 0, 0)] = add_rn_f32(final_acc1[((1, 0, ga), 0, 0)], bf1)
                                                    final_acc1[((0, 1, ga), 0, 0)] = add_rn_f32(final_acc1[((0, 1, ga), 0, 0)], bf0)
                                                    final_acc1[((1, 1, ga), 0, 0)] = add_rn_f32(final_acc1[((1, 1, ga), 0, 0)], bf1)
                                            if cutlass.const_expr(M_WAVES == 2):
                                                sync_warp()
                                    else:
                                        for ga in cutlass.range_constexpr(num_groups):
                                            col_k = n0 + cutlass.Int32(ga * 8) + col_lane_off
                                            b0_u16, b1_u16 = load_bf16_pair_coherent(
                                                bias_base, cutlass.Int64(col_k), cutlass.Int32(0),
                                                col_k < N, (col_k + cutlass.Int32(1)) < N,
                                            )
                                            bf0 = dense_bias_term_u16(b0_u16)
                                            bf1 = dense_bias_term_u16(b1_u16)
                                            final_acc0[((0, 0, ga), 0, 0)] = add_rn_f32(final_acc0[((0, 0, ga), 0, 0)], bf0)
                                            final_acc0[((1, 0, ga), 0, 0)] = add_rn_f32(final_acc0[((1, 0, ga), 0, 0)], bf1)
                                            final_acc0[((0, 1, ga), 0, 0)] = add_rn_f32(final_acc0[((0, 1, ga), 0, 0)], bf0)
                                            final_acc0[((1, 1, ga), 0, 0)] = add_rn_f32(final_acc0[((1, 1, ga), 0, 0)], bf1)
                                            if cutlass.const_expr(M_WAVES == 2):
                                                final_acc1[((0, 0, ga), 0, 0)] = add_rn_f32(final_acc1[((0, 0, ga), 0, 0)], bf0)
                                                final_acc1[((1, 0, ga), 0, 0)] = add_rn_f32(final_acc1[((1, 0, ga), 0, 0)], bf1)
                                                final_acc1[((0, 1, ga), 0, 0)] = add_rn_f32(final_acc1[((0, 1, ga), 0, 0)], bf0)
                                                final_acc1[((1, 1, ga), 0, 0)] = add_rn_f32(final_acc1[((1, 1, ga), 0, 0)], bf1)
                                                if cutlass.const_expr((ga & 1) == 1):
                                                    sync_warp()

                                # Pass 2: GELU-erf (direct in-register x4 ILP for 1-wave M_WAVES==1 BN<=128,
                                # sD FP32 scratch loop for wide/2-wave tiles)
                                if act_code != cutlass.Int32(0):
                                    if cutlass.const_expr(DIRECT_REG_GELU):
                                        for ga in cutlass.range_constexpr(num_groups):
                                            v0, v1, v2, v3 = dense_gelu_erf_f32_x4(
                                                final_acc0[((0, 0, ga), 0, 0)],
                                                final_acc0[((1, 0, ga), 0, 0)],
                                                final_acc0[((0, 1, ga), 0, 0)],
                                                final_acc0[((1, 1, ga), 0, 0)],
                                            )
                                            final_acc0[((0, 0, ga), 0, 0)] = v0
                                            final_acc0[((1, 0, ga), 0, 0)] = v1
                                            final_acc0[((0, 1, ga), 0, 0)] = v2
                                            final_acc0[((1, 1, ga), 0, 0)] = v3
                                    else:
                                        sd_scratch_used = cutlass.Int32(1)
                                        if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                                        epi_bar.arrive_and_wait()
                                        sD_f32_base = smem_ptr_to_u32(storage.sD.data_ptr())
                                        thr_off_b = cutlass.Uint32(tidx * cutlass.Int32(16))
                                        stride_b = cutlass.Uint32(NUM_MATH_THREADS * 16)
                                        for cid_g in cutlass.range(cutlass.Int32(TOTAL_GELU_CHUNKS), unroll=1):
                                            n_valid_g = cutlass.Int32(GELU_CHUNK_G)
                                            for c_idx in cutlass.range_constexpr(TOTAL_GELU_CHUNKS):
                                                mw_c = c_idx // GELU_CHUNKS_PER_WAVE
                                                ch_c = c_idx % GELU_CHUNKS_PER_WAVE
                                                g_st = ch_c * GELU_CHUNK_G
                                                g_ed = min(num_groups, g_st + GELU_CHUNK_G)
                                                if cid_g == cutlass.Int32(c_idx):
                                                    n_valid_g = cutlass.Int32(g_ed - g_st)
                                                    cur_facc = final_acc0 if cutlass.const_expr(mw_c == 0) else final_acc1
                                                    for ii in cutlass.range_constexpr(g_ed - g_st):
                                                        ga = g_st + ii
                                                        sts_v4_f32(
                                                            sD_f32_base + thr_off_b + cutlass.Uint32(ii * NUM_MATH_THREADS * 16),
                                                            cur_facc[((0, 0, ga), 0, 0)],
                                                            cur_facc[((1, 0, ga), 0, 0)],
                                                            cur_facc[((0, 1, ga), 0, 0)],
                                                            cur_facc[((1, 1, ga), 0, 0)],
                                                        )
                                            if cutlass.const_expr(M_WAVES == 2):
                                                for ii_rt in cutlass.range(n_valid_g * cutlass.Int32(4), unroll=1):
                                                    addr_g = (
                                                        sD_f32_base
                                                        + thr_off_b
                                                        + cutlass.Uint32(ii_rt >> cutlass.Int32(2)) * stride_b
                                                        + cutlass.Uint32((ii_rt & cutlass.Int32(3)) << cutlass.Int32(2))
                                                    )
                                                    vv = lds_f32(addr_g)
                                                    vv = dense_gelu_erf_f32(vv)
                                                    sts_f32(addr_g, vv)
                                            else:
                                                for ii_rt in cutlass.range(n_valid_g, unroll=1):
                                                    addr_g = sD_f32_base + thr_off_b + cutlass.Uint32(ii_rt) * stride_b
                                                    v0, v1, v2, v3 = lds_v4_f32(addr_g)
                                                    v0, v1, v2, v3 = dense_gelu_erf_f32_x4(v0, v1, v2, v3)
                                                    sts_v4_f32(addr_g, v0, v1, v2, v3)
                                            for c_idx in cutlass.range_constexpr(TOTAL_GELU_CHUNKS):
                                                mw_c = c_idx // GELU_CHUNKS_PER_WAVE
                                                ch_c = c_idx % GELU_CHUNKS_PER_WAVE
                                                g_st = ch_c * GELU_CHUNK_G
                                                g_ed = min(num_groups, g_st + GELU_CHUNK_G)
                                                if cid_g == cutlass.Int32(c_idx):
                                                    cur_facc = final_acc0 if cutlass.const_expr(mw_c == 0) else final_acc1
                                                    for ii in cutlass.range_constexpr(g_ed - g_st):
                                                        ga = g_st + ii
                                                        v0, v1, v2, v3 = lds_v4_f32(
                                                            sD_f32_base + thr_off_b + cutlass.Uint32(ii * NUM_MATH_THREADS * 16)
                                                        )
                                                        cur_facc[((0, 0, ga), 0, 0)] = v0
                                                        cur_facc[((1, 0, ga), 0, 0)] = v1
                                                        cur_facc[((0, 1, ga), 0, 0)] = v2
                                                        cur_facc[((1, 1, ga), 0, 0)] = v3

                                # Pass 3: Residual (separate compact pass, parallel burst LDG from L2)
                                if cutlass.const_expr(ENABLE_RES):
                                    if has_res != cutlass.Int32(0):
                                        if res_al4 != cutlass.Int32(0):
                                            row_stride8_b = cutlass.Int64(N) << cutlass.Int64(4)
                                            for mw in cutlass.range_constexpr(M_WAVES):
                                                cur_facc = final_acc0 if cutlass.const_expr(mw == 0) else final_acc1
                                                row0 = m0_tile + cutlass.Int32(mw * BM_WAVE) + r0_local
                                                row1 = row0 + cutlass.Int32(8)
                                                r0_ok = row0 < M
                                                r1_ok = row1 < M
                                                base_r0 = res_base + (cutlass.Int64(row0) * cutlass.Int64(N) << cutlass.Int64(1))
                                                base_r1 = base_r0 + row_stride8_b
                                                for g0 in cutlass.range_constexpr(0, num_groups, EPI_STEP):
                                                    g_cnt = min(EPI_STEP, num_groups - g0)
                                                    r_w0 = cute.make_rmem_tensor((g_cnt,), cutlass.Uint32)
                                                    r_w1 = cute.make_rmem_tensor((g_cnt,), cutlass.Uint32)
                                                    for k in cutlass.range_constexpr(g_cnt):
                                                        col_k = n0 + cutlass.Int32((g0 + k) * 8) + col_lane_off
                                                        c_off = cutlass.Int64(col_k) << cutlass.Int64(1)
                                                        c_ok = col_k < N
                                                        r_w0[k] = ld_global_u32_coherent(base_r0 + c_off) if (r0_ok and c_ok) else cutlass.Uint32(0)
                                                        r_w1[k] = ld_global_u32_coherent(base_r1 + c_off) if (r1_ok and c_ok) else cutlass.Uint32(0)
                                                    for k in cutlass.range_constexpr(g_cnt):
                                                        w0 = r_w0[k]
                                                        w1 = r_w1[k]
                                                        ga = g0 + k
                                                        cur_facc[((0, 0, ga), 0, 0)] = add_rn_f32(cur_facc[((0, 0, ga), 0, 0)], bf16_u16_to_f32(cutlass.Uint16(w0 & cutlass.Uint32(0xFFFF))))
                                                        cur_facc[((1, 0, ga), 0, 0)] = add_rn_f32(cur_facc[((1, 0, ga), 0, 0)], bf16_u16_to_f32(cutlass.Uint16((w0 >> cutlass.Uint32(16)) & cutlass.Uint32(0xFFFF))))
                                                        cur_facc[((0, 1, ga), 0, 0)] = add_rn_f32(cur_facc[((0, 1, ga), 0, 0)], bf16_u16_to_f32(cutlass.Uint16(w1 & cutlass.Uint32(0xFFFF))))
                                                        cur_facc[((1, 1, ga), 0, 0)] = add_rn_f32(cur_facc[((1, 1, ga), 0, 0)], bf16_u16_to_f32(cutlass.Uint16((w1 >> cutlass.Uint32(16)) & cutlass.Uint32(0xFFFF))))
                                                    if cutlass.const_expr(M_WAVES == 2):
                                                        sync_warp()
                                        else:
                                            if cutlass.const_expr(M_WAVES == 2):
                                                sd_scratch_used = cutlass.Int32(1)
                                                if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                                                epi_bar.arrive_and_wait()
                                                sD_f32_base = smem_ptr_to_u32(storage.sD.data_ptr())
                                                thr_off_b = cutlass.Uint32(tidx * cutlass.Int32(16))
                                                stride_b = cutlass.Uint32(NUM_MATH_THREADS * 16)
                                                for cid_r in cutlass.range(cutlass.Int32(TOTAL_GELU_CHUNKS), unroll=1):
                                                    n_valid_r = cutlass.Int32(GELU_CHUNK_G)
                                                    mw_rt = cutlass.Int32(0)
                                                    g_base_rt = cutlass.Int32(0)
                                                    for c_idx in cutlass.range_constexpr(TOTAL_GELU_CHUNKS):
                                                        mw_c = c_idx // GELU_CHUNKS_PER_WAVE
                                                        ch_c = c_idx % GELU_CHUNKS_PER_WAVE
                                                        g_st = ch_c * GELU_CHUNK_G
                                                        g_ed = min(num_groups, g_st + GELU_CHUNK_G)
                                                        if cid_r == cutlass.Int32(c_idx):
                                                            n_valid_r = cutlass.Int32(g_ed - g_st)
                                                            mw_rt = cutlass.Int32(mw_c)
                                                            g_base_rt = cutlass.Int32(g_st)
                                                            cur_facc = final_acc0 if cutlass.const_expr(mw_c == 0) else final_acc1
                                                            for ii in cutlass.range_constexpr(g_ed - g_st):
                                                                ga = g_st + ii
                                                                sts_v4_f32(
                                                                    sD_f32_base + thr_off_b + cutlass.Uint32(ii * NUM_MATH_THREADS * 16),
                                                                    cur_facc[((0, 0, ga), 0, 0)],
                                                                    cur_facc[((1, 0, ga), 0, 0)],
                                                                    cur_facc[((0, 1, ga), 0, 0)],
                                                                    cur_facc[((1, 1, ga), 0, 0)],
                                                                )
                                                    row0 = m0_tile + mw_rt * cutlass.Int32(BM_WAVE) + r0_local
                                                    row1 = row0 + cutlass.Int32(8)
                                                    r0_ok = row0 < M
                                                    r1_ok = row1 < M
                                                    for ii_rt in cutlass.range(n_valid_r, unroll=1):
                                                        addr_g = sD_f32_base + thr_off_b + cutlass.Uint32(ii_rt) * stride_b
                                                        v0, v1, v2, v3 = lds_v4_f32(addr_g)
                                                        ga_rt = g_base_rt + ii_rt
                                                        col_k = n0 + (ga_rt << cutlass.Int32(3)) + col_lane_off
                                                        c0_ok = col_k < N
                                                        c1_ok = (col_k + cutlass.Int32(1)) < N
                                                        off0 = cutlass.Int64(row0) * cutlass.Int64(N) + cutlass.Int64(col_k)
                                                        off1 = cutlass.Int64(row1) * cutlass.Int64(N) + cutlass.Int64(col_k)
                                                        r00_u16, r10_u16 = load_bf16_pair_coherent(
                                                            res_base, off0, cutlass.Int32(0), r0_ok and c0_ok, r0_ok and c1_ok,
                                                        )
                                                        r01_u16, r11_u16 = load_bf16_pair_coherent(
                                                            res_base, off1, cutlass.Int32(0), r1_ok and c0_ok, r1_ok and c1_ok,
                                                        )
                                                        sts_v4_f32(
                                                            addr_g,
                                                            add_rn_f32(v0, bf16_u16_to_f32(r00_u16)),
                                                            add_rn_f32(v1, bf16_u16_to_f32(r10_u16)),
                                                            add_rn_f32(v2, bf16_u16_to_f32(r01_u16)),
                                                            add_rn_f32(v3, bf16_u16_to_f32(r11_u16)),
                                                        )
                                                    for c_idx in cutlass.range_constexpr(TOTAL_GELU_CHUNKS):
                                                        mw_c = c_idx // GELU_CHUNKS_PER_WAVE
                                                        ch_c = c_idx % GELU_CHUNKS_PER_WAVE
                                                        g_st = ch_c * GELU_CHUNK_G
                                                        g_ed = min(num_groups, g_st + GELU_CHUNK_G)
                                                        if cid_r == cutlass.Int32(c_idx):
                                                            cur_facc = final_acc0 if cutlass.const_expr(mw_c == 0) else final_acc1
                                                            for ii in cutlass.range_constexpr(g_ed - g_st):
                                                                ga = g_st + ii
                                                                v0, v1, v2, v3 = lds_v4_f32(
                                                                    sD_f32_base + thr_off_b + cutlass.Uint32(ii * NUM_MATH_THREADS * 16)
                                                                )
                                                                cur_facc[((0, 0, ga), 0, 0)] = v0
                                                                cur_facc[((1, 0, ga), 0, 0)] = v1
                                                                cur_facc[((0, 1, ga), 0, 0)] = v2
                                                                cur_facc[((1, 1, ga), 0, 0)] = v3
                                            else:
                                                row0 = m0_tile + r0_local
                                                row1 = row0 + cutlass.Int32(8)
                                                for ga in cutlass.range_constexpr(num_groups):
                                                    col_k = n0 + cutlass.Int32(ga * 8) + col_lane_off
                                                    off0 = cutlass.Int64(row0) * cutlass.Int64(N) + cutlass.Int64(col_k)
                                                    off1 = cutlass.Int64(row1) * cutlass.Int64(N) + cutlass.Int64(col_k)
                                                    r00_u16, r10_u16 = load_bf16_pair_coherent(
                                                        res_base, off0, cutlass.Int32(0),
                                                        (row0 < M) and (col_k < N),
                                                        (row0 < M) and ((col_k + cutlass.Int32(1)) < N),
                                                    )
                                                    r01_u16, r11_u16 = load_bf16_pair_coherent(
                                                        res_base, off1, cutlass.Int32(0),
                                                        (row1 < M) and (col_k < N),
                                                        (row1 < M) and ((col_k + cutlass.Int32(1)) < N),
                                                    )
                                                    final_acc0[((0, 0, ga), 0, 0)] = add_rn_f32(final_acc0[((0, 0, ga), 0, 0)], bf16_u16_to_f32(r00_u16))
                                                    final_acc0[((1, 0, ga), 0, 0)] = add_rn_f32(final_acc0[((1, 0, ga), 0, 0)], bf16_u16_to_f32(r10_u16))
                                                    final_acc0[((0, 1, ga), 0, 0)] = add_rn_f32(final_acc0[((0, 1, ga), 0, 0)], bf16_u16_to_f32(r01_u16))
                                                    final_acc0[((1, 1, ga), 0, 0)] = add_rn_f32(final_acc0[((1, 1, ga), 0, 0)], bf16_u16_to_f32(r11_u16))

                        if cutlass.const_expr(FULL_SD):
                            if cutlass.const_expr(M_WAVES == 2):
                                if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                                epi_bar.arrive_and_wait()
                            elif cutlass.const_expr(ENABLE_EPILOGUE and not DIRECT_REG_GELU):
                                if cid != cluster_id or sd_scratch_used != cutlass.Int32(0):
                                    if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                                    epi_bar.arrive_and_wait()
                            else:
                                if cid != cluster_id:
                                    if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                                    epi_bar.arrive_and_wait()
                            for mw in cutlass.range_constexpr(M_WAVES):
                                cur_facc = final_acc0 if cutlass.const_expr(mw == 0) else final_acc1
                                for sub in cutlass.range_constexpr(EPI_SUBTILES):
                                    for g_loc in cutlass.range_constexpr(EPI_GROUPS_PER_SUB):
                                        g_abs = sub * EPI_GROUPS_PER_SUB + g_loc
                                        rD_bf16[((0, 0, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((0, 0, g_abs), 0, 0)])
                                        rD_bf16[((1, 0, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((1, 0, g_abs), 0, 0)])
                                        rD_bf16[((0, 1, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((0, 1, g_abs), 0, 0)])
                                        rD_bf16[((1, 1, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((1, 1, g_abs), 0, 0)])
                                    cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD_all[(None, None, None, mw * EPI_SUBTILES + sub)])
                            cute.arch.fence_view_async_shared()
                            epi_bar.arrive_and_wait()
                            if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                for mw in cutlass.range_constexpr(M_WAVES):
                                    for sub in cutlass.range_constexpr(EPI_SUBTILES):
                                        cute.copy(
                                            tma_d,
                                            tDsD[(None, mw * EPI_SUBTILES + sub)],
                                            tDgD[(None, tm * cutlass.Int32(M_WAVES) + cutlass.Int32(mw), tn * cutlass.Int32(EPI_SUBTILES) + cutlass.Int32(sub))],
                                        )
                                cute.arch.cp_async_bulk_commit_group()
                        else:
                            for mw in cutlass.range_constexpr(M_WAVES):
                                cur_facc = final_acc0 if cutlass.const_expr(mw == 0) else final_acc1
                                for sub in cutlass.range_constexpr(EPI_SUBTILES):
                                    if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                                    epi_bar.arrive_and_wait()
                                    for g_loc in cutlass.range_constexpr(EPI_GROUPS_PER_SUB):
                                        g_abs = sub * EPI_GROUPS_PER_SUB + g_loc
                                        rD_bf16[((0, 0, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((0, 0, g_abs), 0, 0)])
                                        rD_bf16[((1, 0, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((1, 0, g_abs), 0, 0)])
                                        rD_bf16[((0, 1, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((0, 1, g_abs), 0, 0)])
                                        rD_bf16[((1, 1, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((1, 1, g_abs), 0, 0)])
                                    cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD_all[(None, None, None, 0)])
                                    cute.arch.fence_view_async_shared()
                                    epi_bar.arrive_and_wait()
                                    if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                        cute.copy(
                                            tma_d,
                                            tDsD[(None, 0)],
                                            tDgD[(None, tm * cutlass.Int32(M_WAVES) + cutlass.Int32(mw), tn * cutlass.Int32(EPI_SUBTILES) + cutlass.Int32(sub))],
                                        )
                                        cute.arch.cp_async_bulk_commit_group()
                    else:
                        if cutlass.const_expr(USE_SMEM_SFB):
                            epi_bar.arrive_and_wait()

                    cid = cid + num_launch_clusters

                if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

    epi_suf = "_bgelu" if BIAS_GELU_ONLY else ("" if ENABLE_EPILOGUE else "_noepi")
    cls_tag = f"dense_bsfp8_gemm_{BM}x{BN}_c{CLUSTER_M}x{CLUSTER_N}_s{NUM_STAGES}{'_2s' if TWO_SETS else ''}{epi_suf}"
    DenseBsFp8GemmSm90.__name__ = cls_tag
    DenseBsFp8GemmSm90.__qualname__ = cls_tag
    return DenseBsFp8GemmSm90()


# =============================================================================
# Family 2: Swap-AB Non-Split-K (C=1, Persistent Multi-Tile) &
#           In-Cluster DSMEM Split-K (1-WG C=2..4 & 2-WG C=3..6)
# =============================================================================

@dsl_user_op
def _mbar_wait_cta(mbar_u32: cutlass.Uint32, phase: cutlass.Int32, *, loc=None, ip=None):
    """bb8a72c kernels/sm90/common.py::mbar_wait: CTA-scope parity spin on a local mbarrier (mbarrier.try_wait default
    .acquire.cta). Used by the restored swap-AB split-K mailbox wait (user decision 2026-12-11; cb8feed used the
    cluster-scope mbar_wait_cluster, which adds a CCTL.IVALL after every successful wait)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(mbar_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred P1; LAB_WAIT: mbarrier.try_wait.parity.shared::cta.b64 P1, [$0], $1; @!P1 bra LAB_WAIT; }",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _store_splitk_strip(
    D: cute.Tensor,
    strip_base: cutlass.Uint32,
    tok_base: cutlass.Int32,
    col_base: cutlass.Int32,
    lane_idx: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    wg_t: cutlass.Constexpr,
):
    """Drain one warp's transposed BF16 strip, eight columns per lane."""
    # STSM and LDS use the same proxy. A warp owns this strip and only writes
    # one tile, so it can retire immediately after these aligned stores.
    sync_warp()
    col = col_base + (lane_idx & cutlass.Int32(1)) * cutlass.Int32(8)
    for j in cutlass.range_constexpr((wg_t + 15) // 16):
        offset = (lane_idx >> cutlass.Int32(1)) + cutlass.Int32(j * 16)
        row = tok_base + offset
        if offset < cutlass.Int32(wg_t) and row < M and col < N:
            addr = strip_base + cutlass.Uint32((j * 32 + lane_idx) * 16)
            a, b, c, d = lds_v4_u32(addr)
            dst = D.iterator + cutlass.Int64(row) * cutlass.Int64(N) + cutlass.Int64(col)
            stg128_v4_u32(dst, a, b, c, d)


def make_dense_bsfp8_swapab_sm90(
    BLOCK_T: int = 16,
    NUM_MATH_WGS: int = 1,
    CLUSTER_C: int = 1,
    NUM_STAGES: int = 8,
    WEIGHT_HALVES: bool = False,
    ONE_CTA_PER_SM: bool = True,
    ENABLE_EPILOGUE: bool = True,
    USE_PDL: bool = True,
    MAX_SLICE: Optional[int] = None,
):
    """Factory for Swap-AB non-split-K (C=1) and in-cluster DSMEM split-K (C>1).

    Activation scales (SX, [K/128 * m_pad] fp32) are loaded once per tile by the math warps (LDG -> registers -> STS
    into a MAX_SLICE * BLOCK_T smem slab, overlapped with the first TMA stage); the host guards kb_slice <= MAX_SLICE
    per kernel. This is the bb8a72c design: cb8feed's per-stage SX TMA (make_dense_bsfp8_swapab_sxtma_sm90, kept for
    the kernels that need it) added a TMA, a proxy fence and a warp sync to every k-block and measured 5-16 % slower
    on the H200 small-M table rows (runs/perf/revert_sm90/REVERT_NOTES.md). The cb8feed correctness items are kept:
    runtime-gated PDL, unconditional mbarrier_init_fence, sD reuse wait on every C, exit
    TMA-store wait for C > 1. Dropped by user decision (2026-12-11, 1-2 % on the split-K cells): the exit cluster
    barrier for C > 1 (audit item 5, second half) and the cluster-scope acquire on the mailbox wait (audit slide 06);
    both are bb8a72c behaviour again.
    """
    assert not (WEIGHT_HALVES and NUM_MATH_WGS != 2)
    BLOCK_W = 128 if WEIGHT_HALVES else 64
    BK = 128
    WG_T = BLOCK_T if WEIGHT_HALVES else (BLOCK_T // NUM_MATH_WGS)
    assert WG_T >= 16 and WG_T % 8 == 0 and WG_T <= 128
    assert CLUSTER_C >= 1 and CLUSTER_C <= NUM_MATH_WGS * 4

    TWO_SETS = WG_T <= 96
    USE_SETREG = NUM_MATH_WGS == 2 and TWO_SETS and WG_T >= 96
    PRODUCER_REGS = 40
    MATH_REGS = 224
    NUM_MATH_WARPS = NUM_MATH_WGS * 4
    NUM_MATH_THREADS = NUM_MATH_WARPS * 32
    NUM_THREADS = NUM_MATH_THREADS + (128 if USE_SETREG else 32)
    QUADS = WG_T // 8
    FRAG_BYTES = QUADS * 32 * 16

    if CLUSTER_C > 1:
        MAX_OWNED = (NUM_MATH_WARPS + CLUSTER_C - 1) // CLUSTER_C
        SD_STRIPS = MAX_OWNED
        MAILBOX_SLOTS = MAX_OWNED * (CLUSTER_C - 1)
    else:
        MAX_OWNED = 1
        SD_STRIPS = NUM_MATH_WARPS
        MAILBOX_SLOTS = 1

    MAILBOX_FLOATS = max(4, (MAILBOX_SLOTS * FRAG_BYTES) // 4)

    if MAX_SLICE is None:
        if CLUSTER_C == 1:
            MAX_SLICE = 128 if BLOCK_T <= 24 else 96
        elif NUM_MATH_WGS == 1:
            MAX_SLICE = 64
        else:
            MAX_SLICE = 28 if (BLOCK_T >= 112 or WEIGHT_HALVES) else 32

    SW_PER_THR = (MAX_SLICE + NUM_MATH_THREADS - 1) // NUM_MATH_THREADS
    SX_PER_THR = (MAX_SLICE * BLOCK_T + NUM_MATH_THREADS - 1) // NUM_MATH_THREADS
    SMEM_SW_FLOATS = MAX_SLICE
    SMEM_SX_FLOATS = MAX_SLICE * BLOCK_T
    USE_CLUSTER_LAUNCH = CLUSTER_C > 1
    DIRECT_STORE = CLUSTER_C == 2 and NUM_MATH_WGS == 1
    # The two- and three-way split kernels below run one tile per CTA.
    # Prime the two in-flight WGMMA stages without an empty-barrier wait.
    PRIME_RING = TWO_SETS and ((CLUSTER_C == 2 and NUM_MATH_WGS == 1) or
                               (CLUSTER_C == 3 and NUM_MATH_WGS == 2))
    PRIME_STAGES = min(NUM_STAGES, 2) if PRIME_RING else 0
    K_CHUNK_BIG = 4 if (NUM_STAGES <= 4 or (CLUSTER_C == 1 and BLOCK_T == 48)) else 8

    class DenseBsFp8SwapAbSm90:
        @cute.jit
        def __call__(
            self,
            W: cute.Tensor,          # [N, K] fp8 (WGMMA A)
            X: cute.Tensor,          # [M, K] fp8 (WGMMA B)
            SW: cute.Tensor,         # [ceil(N/128) * K//128] fp32
            SX: cute.Tensor,         # [K//128 * m_pad] fp32
            Bias: cute.Tensor,       # [N] or [1] uint16
            Res: cute.Tensor,        # [M*N] or [1] uint16
            D: cute.Tensor,          # [M, N] bf16
            M: cutlass.Int32,
            N: cutlass.Int32,
            K: cutlass.Int32,
            m_pad: cutlass.Int32,
            grid_x: cutlass.Int32,
            tiles_t: cutlass.Int32,
            tt_mul: cutlass.Int32,
            tt_sh1: cutlass.Int32,
            tt_sh2: cutlass.Int32,
            has_bias: cutlass.Int32,
            has_res: cutlass.Int32,
            act_code: cutlass.Int32,
            pdl: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            mma_grid = (2, 1, 1) if WEIGHT_HALVES else (1, NUM_MATH_WGS, 1)
            tiled_mma = hh.make_trivial_tiled_mma(
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                mma_grid,
                (64, WG_T),
            )
            sW_layout = hh.make_smem_layout_a(
                LayoutEnum.ROW_MAJOR, (BLOCK_W, BLOCK_T, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sX_layout = hh.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (BLOCK_W, BLOCK_T, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sD_layout = cute.make_layout((WG_T, 16, SD_STRIPS), stride=(16, 1, WG_T * 16))

            tma_w, gW_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                W, cute.select(sW_layout, mode=[0, 1]), (BLOCK_W, BK), num_multicast=1,
            )
            tma_x, gX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                X, cute.select(sX_layout, mode=[0, 1]), (BLOCK_T, BK), num_multicast=1,
            )
            if cutlass.const_expr(DIRECT_STORE):
                tma_d, gD_tma = None, D
            else:
                tma_d, gD_tma = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    D, cute.select(sD_layout, mode=[0, 1]), (WG_T, 16), num_multicast=1,
                )

            @cute.struct
            class SharedStorage:
                sW: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                mailbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, MAILBOX_FLOATS], 128]
                sSW: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SW_FLOATS], 128]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SX_FLOATS], 128]
                mbar_pipe: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]
                mbar_mail: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, MAX_OWNED], 8]

            smem_bytes = SharedStorage.size_in_bytes()
            if cutlass.const_expr(ONE_CTA_PER_SM and CLUSTER_C > 1):
                smem_bytes = max(smem_bytes, 114 * 1024)
            assert smem_bytes <= 232448, f"SMEM {smem_bytes} exceeds 232448 for T={BLOCK_T}, C={CLUSTER_C}, st={NUM_STAGES}"

            USE_MIN_CTA_1 = (NUM_MATH_WGS == 2) or (ONE_CTA_PER_SM and CLUSTER_C > 1)
            if cutlass.const_expr(USE_CLUSTER_LAUNCH):
                if cutlass.const_expr(USE_MIN_CTA_1):
                    if pdl != cutlass.Int32(0):
                        self._kernel(
                                tma_w, gW_tma, tma_x, gX_tma, tma_d, gD_tma,
                                SW, SX, Bias, Res,
                                M, N, K, m_pad,
                                tiles_t, tt_mul, tt_sh1, tt_sh2,
                                has_bias, has_res, act_code, pdl,
                                tiled_mma, sW_layout, sX_layout, sD_layout,
                        ).launch(
                                grid=[grid_x, 1, 1],
                                block=[NUM_THREADS, 1, 1],
                                cluster=[CLUSTER_C, 1, 1],
                                smem=smem_bytes,
                                stream=stream,
                                use_pdl=True,
                                min_blocks_per_mp=1,
                        )
                    else:
                        self._kernel(
                                tma_w, gW_tma, tma_x, gX_tma, tma_d, gD_tma,
                                SW, SX, Bias, Res,
                                M, N, K, m_pad,
                                tiles_t, tt_mul, tt_sh1, tt_sh2,
                                has_bias, has_res, act_code, pdl,
                                tiled_mma, sW_layout, sX_layout, sD_layout,
                        ).launch(
                                grid=[grid_x, 1, 1],
                                block=[NUM_THREADS, 1, 1],
                                cluster=[CLUSTER_C, 1, 1],
                                smem=smem_bytes,
                                stream=stream,
                                use_pdl=False,
                                min_blocks_per_mp=1,
                        )
                else:
                    if pdl != cutlass.Int32(0):
                        self._kernel(
                                tma_w, gW_tma, tma_x, gX_tma, tma_d, gD_tma,
                                SW, SX, Bias, Res,
                                M, N, K, m_pad,
                                tiles_t, tt_mul, tt_sh1, tt_sh2,
                                has_bias, has_res, act_code, pdl,
                                tiled_mma, sW_layout, sX_layout, sD_layout,
                        ).launch(
                                grid=[grid_x, 1, 1],
                                block=[NUM_THREADS, 1, 1],
                                cluster=[CLUSTER_C, 1, 1],
                                smem=smem_bytes,
                                stream=stream,
                                use_pdl=True,
                        )
                    else:
                        self._kernel(
                                tma_w, gW_tma, tma_x, gX_tma, tma_d, gD_tma,
                                SW, SX, Bias, Res,
                                M, N, K, m_pad,
                                tiles_t, tt_mul, tt_sh1, tt_sh2,
                                has_bias, has_res, act_code, pdl,
                                tiled_mma, sW_layout, sX_layout, sD_layout,
                        ).launch(
                                grid=[grid_x, 1, 1],
                                block=[NUM_THREADS, 1, 1],
                                cluster=[CLUSTER_C, 1, 1],
                                smem=smem_bytes,
                                stream=stream,
                                use_pdl=False,
                        )
            else:
                if cutlass.const_expr(USE_MIN_CTA_1):
                    if pdl != cutlass.Int32(0):
                        self._kernel(
                                tma_w, gW_tma, tma_x, gX_tma, tma_d, gD_tma,
                                SW, SX, Bias, Res,
                                M, N, K, m_pad,
                                tiles_t, tt_mul, tt_sh1, tt_sh2,
                                has_bias, has_res, act_code, pdl,
                                tiled_mma, sW_layout, sX_layout, sD_layout,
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
                                tma_w, gW_tma, tma_x, gX_tma, tma_d, gD_tma,
                                SW, SX, Bias, Res,
                                M, N, K, m_pad,
                                tiles_t, tt_mul, tt_sh1, tt_sh2,
                                has_bias, has_res, act_code, pdl,
                                tiled_mma, sW_layout, sX_layout, sD_layout,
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
                                tma_w, gW_tma, tma_x, gX_tma, tma_d, gD_tma,
                                SW, SX, Bias, Res,
                                M, N, K, m_pad,
                                tiles_t, tt_mul, tt_sh1, tt_sh2,
                                has_bias, has_res, act_code, pdl,
                                tiled_mma, sW_layout, sX_layout, sD_layout,
                        ).launch(
                                grid=[grid_x, 1, 1],
                                block=[NUM_THREADS, 1, 1],
                                smem=smem_bytes,
                                stream=stream,
                                use_pdl=True,
                        )
                    else:
                        self._kernel(
                                tma_w, gW_tma, tma_x, gX_tma, tma_d, gD_tma,
                                SW, SX, Bias, Res,
                                M, N, K, m_pad,
                                tiles_t, tt_mul, tt_sh1, tt_sh2,
                                has_bias, has_res, act_code, pdl,
                                tiled_mma, sW_layout, sX_layout, sD_layout,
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
            tma_w: cute.CopyAtom, gW_tma: cute.Tensor,
            tma_x: cute.CopyAtom, gX_tma: cute.Tensor,
            tma_d: Optional[cute.CopyAtom], gD_tma: cute.Tensor,
            SW: cute.Tensor,
            SX: cute.Tensor,
            Bias: cute.Tensor,
            Res: cute.Tensor,
            M: cutlass.Int32,
            N: cutlass.Int32,
            K: cutlass.Int32,
            m_pad: cutlass.Int32,
            tiles_t: cutlass.Int32,
            tt_mul: cutlass.Int32,
            tt_sh1: cutlass.Int32,
            tt_sh2: cutlass.Int32,
            has_bias: cutlass.Int32,
            has_res: cutlass.Int32,
            act_code: cutlass.Int32,
            pdl: cutlass.Int32,
            tiled_mma: cute.TiledMma,
            sW_layout: cute.ComposedLayout,
            sX_layout: cute.ComposedLayout,
            sD_layout: cute.Layout,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdimx, _, _ = cute.arch.grid_dim()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(cute.arch.warp_idx(), "min"))
            lane_idx = tidx & cutlass.Int32(31)

            @cute.struct
            class SharedStorage:
                sW: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                mailbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, MAILBOX_FLOATS], 128]
                sSW: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SW_FLOATS], 128]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SX_FLOATS], 128]
                mbar_pipe: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]
                mbar_mail: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, MAX_OWNED], 8]

            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sW = storage.sW.get_tensor(sW_layout.outer, swizzle=sW_layout.inner)
            sX = storage.sX.get_tensor(sX_layout.outer, swizzle=sX_layout.inner)
            sD = storage.sD.get_tensor(sD_layout)
            sSW = storage.sSW.get_tensor(cute.make_layout(SMEM_SW_FLOATS))
            sSX = storage.sSX.get_tensor(cute.make_layout(SMEM_SX_FLOATS))
            sSX_base = smem_ptr_to_u32(storage.sSX.data_ptr())

            kb_total = K >> cutlass.Int32(7)
            rank = cute.arch.block_idx_in_cluster() if cutlass.const_expr(CLUSTER_C > 1) else cutlass.Int32(0)

            if warp_idx == cutlass.Int32(NUM_MATH_WARPS):
                cpasync.prefetch_descriptor(tma_w)
                cpasync.prefetch_descriptor(tma_x)
                if cutlass.const_expr(not DIRECT_STORE):
                    cpasync.prefetch_descriptor(tma_d)

            tma_tx_bytes = BLOCK_W * BK + BLOCK_T * BK
            pipe = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_pipe.data_ptr(),
                num_stages=NUM_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, NUM_MATH_WARPS),
                tx_count=tma_tx_bytes,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                mcast_mode_mn=(1, 1),
                enable_multicast_signaling=False,
                defer_sync=True,
            )

            mail_bar_base = smem_ptr_to_u32(storage.mbar_mail.data_ptr())
            mail_data_base = smem_ptr_to_u32(storage.mailbox.data_ptr())
            if cutlass.const_expr(CLUSTER_C > 1):
                if tidx == cutlass.Int32(NUM_MATH_THREADS):
                    expect_bytes = cutlass.Int32((CLUSTER_C - 1) * FRAG_BYTES)
                    for j in cutlass.range_constexpr(MAX_OWNED):
                        mbar_u = mail_bar_base + cutlass.Uint32(j * 8)
                        mbar_init(mbar_u, cutlass.Int32(1))
                        if cutlass.Int32(j * CLUSTER_C) + rank < cutlass.Int32(NUM_MATH_WARPS):
                            mbar_arrive_expect_tx(mbar_u, expect_bytes)
                    cute.arch.fence_view_async_shared()
                    fence_mbar_init_cluster()

            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            if cutlass.const_expr(CLUSTER_C > 1):
                cute.arch.cluster_arrive_relaxed()

            if cutlass.const_expr(USE_PDL):
                if pdl != cutlass.Int32(0):
                    pdl_wait_fence()

            tiles_w = (N + cutlass.Int32(BLOCK_W - 1)) // cutlass.Int32(BLOCK_W)
            total_tiles = tiles_w * tiles_t

            if cutlass.const_expr(CLUSTER_C > 1):
                # Compile-time constant K-slice partition for S == CLUSTER_C
                base_k = kb_total // cutlass.Int32(CLUSTER_C)
                rem_k = kb_total - base_k * cutlass.Int32(CLUSTER_C)
                extra = cutlass.Int32(1) if rank < rem_k else cutlass.Int32(0)
                kb_begin = rank * base_k + (rank if rank < rem_k else rem_k)
                kb_count = base_k + extra
            else:
                kb_begin = cutlass.Int32(0)
                kb_count = kb_total

            if warp_idx >= cutlass.Int32(NUM_MATH_WARPS):
                # ---------------- PRODUCER WARP(GROUP) ----------------
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_decrease(PRODUCER_REGS)
                if warp_idx == cutlass.Int32(NUM_MATH_WARPS):
                    gW_tiled = cute.local_tile(gW_tma, (BLOCK_W, BK), (None, None))
                    gX_tiled = cute.local_tile(gX_tma, (BLOCK_T, BK), (None, None))
                    tWsW, tWgW = cpasync.tma_partition(
                        tma_w, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sW, 0, 2), cute.group_modes(gW_tiled, 0, 2),
                    )
                    tXsX, tXgX = cpasync.tma_partition(
                        tma_x, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sX, 0, 2), cute.group_modes(gX_tiled, 0, 2),
                    )
                    prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, NUM_STAGES
                    )
                    if cutlass.const_expr(CLUSTER_C > 1):
                        tile_w = bidx // cutlass.Int32(CLUSTER_C)
                        tWgW_tile = tWgW[(None, tile_w, None)]
                        tXgX_tile = tXgX[(None, 0, None)]
                        # The first two stages start empty. Issue their TMA copies
                        # directly, including the one-block case under split overrides.
                        for j in cutlass.range_constexpr(PRIME_STAGES):
                            if cutlass.Int32(j) < kb_count:
                                pipe.producer_acquire(prod_state, cutlass.Boolean(True))
                                mbar_ptr = pipe.producer_get_barrier(prod_state)
                                gk = kb_begin + cutlass.Int32(j)
                                cute.copy(tma_w, tWgW_tile[(None, gk)], tWsW[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_x, tXgX_tile[(None, gk)], tXsX[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                pipe.producer_commit(prod_state)
                            prod_state.advance()
                        for kb in cutlass.range(cutlass.Int32(PRIME_STAGES), kb_count, unroll=4):
                            pipe.producer_acquire(prod_state)
                            mbar_ptr = pipe.producer_get_barrier(prod_state)
                            gk = kb_begin + kb
                            cute.copy(tma_w, tWgW_tile[(None, gk)], tWsW[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                            cute.copy(tma_x, tXgX_tile[(None, gk)], tXsX[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                            pipe.producer_commit(prod_state)
                            prod_state.advance()
                    else:
                        tile_idx = bidx
                        while tile_idx < total_tiles:
                            tile_w, tile_t = fast_divmod_u32(tile_idx, tiles_t, tt_mul, tt_sh1, tt_sh2)
                            tWgW_tile = tWgW[(None, tile_w, None)]
                            tXgX_tile = tXgX[(None, tile_t, None)]
                            for kb in cutlass.range(kb_count, unroll=4):
                                pipe.producer_acquire(prod_state)
                                mbar_ptr = pipe.producer_get_barrier(prod_state)
                                cute.copy(tma_w, tWgW_tile[(None, kb)], tWsW[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_x, tXgX_tile[(None, kb)], tXsX[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                pipe.producer_commit(prod_state)
                                prod_state.advance()
                            tile_idx = tile_idx + gdimx
                        if bidx < total_tiles and total_tiles > gdimx:
                            pipe.producer_tail(prod_state)
                if cutlass.const_expr(CLUSTER_C > 1):
                    cute.arch.cluster_wait()
            else:
                # ---------------- MATH WARPGROUP(S) ----------------
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_increase(MATH_REGS)
                wg_u = cute.arch.make_warp_uniform(warp_idx >> cutlass.Int32(2))
                thr_mma_u = tiled_mma.get_slice(wg_u * cutlass.Int32(128))
                tCsW = thr_mma_u.partition_A(sW)
                tCsX = thr_mma_u.partition_B(sX)
                tCrW = tiled_mma.make_fragment_A(tCsW)
                tCrX = tiled_mma.make_fragment_B(tCsX)

                acc_shape = tiled_mma.partition_shape_C((BLOCK_W, BLOCK_T))
                acc0 = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                acc1 = cute.make_rmem_tensor(acc_shape, cutlass.Float32) if cutlass.const_expr(TWO_SETS) else acc0
                final_acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                r_sc = cute.make_rmem_tensor((QUADS * 2,), cutlass.Float32)

                wg_idx = tidx >> cutlass.Int32(7)
                w_in_wg = (tidx >> cutlass.Int32(5)) & cutlass.Int32(3)
                tok_base = cutlass.Int32(0) if cutlass.const_expr(WEIGHT_HALVES) else (wg_idx * cutlass.Int32(WG_T))
                tok_off = (lane_idx & cutlass.Int32(3)) * cutlass.Int32(2)
                num_k_sub = BK // 32

                math_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NUM_MATH_THREADS)
                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)
                release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)

                has_epi = has_bias | has_res | act_code
                bias_base = cutlass.Int64(Bias.iterator.toint()) if cutlass.const_expr(ENABLE_EPILOGUE) else cutlass.Int64(0)
                res_base = cutlass.Int64(Res.iterator.toint()) if cutlass.const_expr(ENABLE_EPILOGUE) else cutlass.Int64(0)

                if cutlass.const_expr(not DIRECT_STORE):
                    gD_tiled = cute.local_tile(gD_tma, (WG_T, 16), (None, None))
                    tDsD, tDgD = cpasync.tma_partition(
                        tma_d, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sD, 0, 2), cute.group_modes(gD_tiled, 0, 2),
                    )
                sD_base = smem_ptr_to_u32(storage.sD.data_ptr())
                tid_off = cutlass.Int32(0)
                if lane_idx < cutlass.Int32(8):
                    tid_off = lane_idx * cutlass.Int32(16)
                elif lane_idx < cutlass.Int32(16):
                    tid_off = (lane_idx - cutlass.Int32(8)) * cutlass.Int32(16) + cutlass.Int32(8)
                elif lane_idx < cutlass.Int32(24):
                    tid_off = (lane_idx - cutlass.Int32(8)) * cutlass.Int32(16)
                else:
                    tid_off = (lane_idx - cutlass.Int32(16)) * cutlass.Int32(16) + cutlass.Int32(8)
                lane_bytes = cutlass.Uint32(tid_off * cutlass.Int32(2))
                lane_bytes_x2 = cutlass.Uint32(
                    (((lane_idx & cutlass.Int32(7)) * cutlass.Int32(16)) + (((lane_idx >> cutlass.Int32(3)) & cutlass.Int32(1)) * cutlass.Int32(8)))
                    * cutlass.Int32(2)
                )

                n_iters_max = cutlass.Int32(1) if cutlass.const_expr(CLUSTER_C > 1) else total_tiles
                tile_iter = cutlass.Int32(0) if cutlass.const_expr(CLUSTER_C > 1) else bidx
                tile_step = cutlass.Int32(1) if cutlass.const_expr(CLUSTER_C > 1) else gdimx
                multi_wave_c1 = (CLUSTER_C == 1) and (total_tiles > gdimx)
                ring_wraps = (kb_count > cutlass.Int32(NUM_STAGES)) or multi_wave_c1
                # A split CTA processes a single tile. Only release stages the producer
                # will reuse. The last two ping-pong slots can never be reused.
                release_tail = cutlass.Boolean(False) if cutlass.const_expr(PRIME_RING) else ring_wraps

                while tile_iter < n_iters_max:
                    tile_w = cutlass.Int32(0)
                    tile_t = cutlass.Int32(0)
                    if cutlass.const_expr(CLUSTER_C > 1):
                        tile_w = bidx // cutlass.Int32(CLUSTER_C)
                        tile_t = cutlass.Int32(0)
                    else:
                        tile_w, tile_t = fast_divmod_u32(tile_iter, tiles_t, tt_mul, tt_sh1, tt_sh2)
                    row0 = tile_w * cutlass.Int32(BLOCK_W)
                    tok_tile0 = tile_t * cutlass.Int32(BLOCK_T)
                    sw_row_base = (row0 >> cutlass.Int32(7)) * kb_total

                    final_acc.fill(0.0)

                    # Prefetch bias (L1) & residual (L2) ahead of the K-loop on owner warp(s)
                    if cutlass.const_expr(ENABLE_EPILOGUE):
                        owner_pf = warp_idx % cutlass.Int32(CLUSTER_C) if cutlass.const_expr(CLUSTER_C > 1) else cutlass.Int32(0)
                        is_owner_pf = True if cutlass.const_expr(CLUSTER_C == 1) else (rank == owner_pf)
                        if has_epi != cutlass.Int32(0) and is_owner_pf:
                            w_strip0 = (
                                row0
                                + (wg_idx * cutlass.Int32(64) if cutlass.const_expr(WEIGHT_HALVES) else cutlass.Int32(0))
                                + w_in_wg * cutlass.Int32(16)
                            )
                            if has_bias != cutlass.Int32(0) and lane_idx == cutlass.Int32(0) and w_strip0 < N:
                                prefetch_l1(bias_base + (cutlass.Int64(w_strip0) << cutlass.Int64(1)))
                            if has_res != cutlass.Int32(0) and w_strip0 < N:
                                for lp in cutlass.range_constexpr((WG_T + 31) // 32):
                                    t_loc_pf = lane_idx + cutlass.Int32(lp * 32)
                                    if t_loc_pf < cutlass.Int32(WG_T):
                                        gt_pf = tok_tile0 + tok_base + t_loc_pf
                                        if gt_pf < M:
                                            prefetch_l2(res_base + ((cutlass.Int64(gt_pf) * cutlass.Int64(N) + cutlass.Int64(w_strip0)) << cutlass.Int64(1)))

                    # One independent accumulator per K block fits in the two
                    # WGMMA sets. For this single-pass pair, read the four-lane
                    # replicated scales directly and avoid the scale slab/barrier.
                    register_pair = cutlass.Boolean(False)
                    if cutlass.const_expr(CLUSTER_C == 2 and PRIME_STAGES == 2):
                        register_pair = kb_count == cutlass.Int32(2)
                        if register_pair:
                            pair_sw = cute.make_rmem_tensor((2,), cutlass.Float32)
                            pair_sx = cute.make_rmem_tensor((4 * QUADS,), cutlass.Float32)
                            for j in cutlass.range_constexpr(2):
                                gk = kb_begin + cutlass.Int32(j)
                                pair_sw[j] = SW[sw_row_base + gk]
                                for q in cutlass.range_constexpr(QUADS):
                                    base = 2 * (j * QUADS + q)
                                    t0 = tok_off + cutlass.Int32(q * 8)
                                    t1 = t0 + cutlass.Int32(1)
                                    pair_sx[base] = SX[gk * m_pad + t0] if t0 < M else cutlass.Float32(0.0)
                                    pair_sx[base + 1] = SX[gk * m_pad + t1] if t1 < M else cutlass.Float32(0.0)
                            pair_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)
                            for j in cutlass.range_constexpr(2):
                                frag = acc0 if cutlass.const_expr(j == 0) else acc1
                                pipe.consumer_wait(pair_state)
                                warpgroup.fence()
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, frag, tCrW[(None, None, k_sub, j)], tCrX[(None, None, k_sub, j)], frag)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                warpgroup.commit_group()
                                pair_state.advance()
                            for j in cutlass.range_constexpr(2):
                                frag = acc0 if cutlass.const_expr(j == 0) else acc1
                                warpgroup.wait_group(1 - j)
                                for q in cutlass.range_constexpr(QUADS):
                                    for u in cutlass.range_constexpr(2):
                                        scale = mul_rn_f32(pair_sw[j], pair_sx[2 * (j * QUADS + q) + u])
                                        for v in cutlass.range_constexpr(2):
                                            idx = ((u, v, q), 0, 0)
                                            final_acc[idx] = fma_rn_f32(scale, frag[idx], final_acc[idx])
                    if kb_count > cutlass.Int32(0) and not register_pair:
                        # Load global SW/SX into registers (non-blocking LDG overlapped with TMA stage 0).
                        r_sw = cute.make_rmem_tensor((SW_PER_THR,), cutlass.Float32)
                        r_sx = cute.make_rmem_tensor((SX_PER_THR,), cutlass.Float32)
                        for j in cutlass.range_constexpr(SW_PER_THR):
                            if cutlass.Int32(j * NUM_MATH_THREADS) < kb_count:
                                idx_sw = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                r_sw[j] = SW[sw_row_base + kb_begin + idx_sw] if idx_sw < kb_count else cutlass.Float32(0.0)
                        total_sx = kb_count * cutlass.Int32(BLOCK_T)
                        BT_POW2 = (BLOCK_T & (BLOCK_T - 1)) == 0
                        BT_SHIFT = (BLOCK_T.bit_length() - 1) if BT_POW2 else 0
                        BT_MASK = (BLOCK_T - 1) if BT_POW2 else 0
                        for j in cutlass.range_constexpr(SX_PER_THR):
                            if cutlass.Int32(j * NUM_MATH_THREADS) < total_sx:
                                idx_sx = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                if cutlass.const_expr(BT_POW2):
                                    k_loc = idx_sx >> cutlass.Int32(BT_SHIFT)
                                    t_loc = idx_sx & cutlass.Int32(BT_MASK)
                                else:
                                    k_loc = idx_sx // cutlass.Int32(BLOCK_T)
                                    t_loc = idx_sx - k_loc * cutlass.Int32(BLOCK_T)
                                gt = tok_tile0 + t_loc
                                r_sx[j] = SX[(kb_begin + k_loc) * m_pad + gt] if (idx_sx < total_sx and gt < M) else cutlass.Float32(0.0)

                        sSW_base = smem_ptr_to_u32(storage.sSW.data_ptr())
                        sSX_tok_base = sSX_base + cutlass.Uint32((tok_base + tok_off) * cutlass.Int32(4))
                        BATCH_SC = (QUADS <= 4)
                        PRELOAD_SC = (CLUSTER_C > 1) and (NUM_MATH_WGS == 2)

                        if cutlass.const_expr(CLUSTER_C > 1):
                            # Split-K (C > 1): issue K-block 0 WGMMA BEFORE writing sSW/sSX + bar.sync 1
                            # so global scale LDG latency + STS + math_bar overlap K-block 0 WGMMA.
                            pipe.consumer_wait(cons_state)
                            st0 = cute.arch.make_warp_uniform(cons_state.index)
                            warpgroup.fence()
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                cute.gemm(tiled_mma, acc0, tCrW[(None, None, k_sub, st0)], tCrX[(None, None, k_sub, st0)], acc0)
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                            warpgroup.commit_group()
                            cons_state.advance()

                            for j in cutlass.range_constexpr(SW_PER_THR):
                                if cutlass.Int32(j * NUM_MATH_THREADS) < kb_count:
                                    idx_sw = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                    if idx_sw < kb_count:
                                        sSW[idx_sw] = r_sw[j]
                            for j in cutlass.range_constexpr(SX_PER_THR):
                                if cutlass.Int32(j * NUM_MATH_THREADS) < total_sx:
                                    idx_sx = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                    if idx_sx < total_sx:
                                        sSX[idx_sx] = r_sx[j]
                            math_bar.arrive_and_wait()

                            if cutlass.const_expr(TWO_SETS):
                                # Continuous acc0 <-> acc1 ping-pong with ZERO mid-loop wait_group(0) drains.
                                # IMPORTANT: NEVER call consumer_try_wait on an unproduced stage (Hopper
                                # mbarrier.try_wait suspends the warp for ~3.5 us on a never-arriving phase!).
                                kb = cutlass.Int32(0)
                                peek = cutlass.Boolean(False)
                                if cutlass.Int32(1) < kb_count:
                                    peek = pipe.consumer_try_wait(cons_state)
                                while kb + cutlass.Int32(2) < kb_count:
                                    # acc0 holds kb in flight -> issue kb+1 into acc1
                                    pipe.consumer_wait(cons_state, peek)
                                    st1 = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc1, tCrW[(None, None, k_sub, st1)], tCrX[(None, None, k_sub, st1)], acc1)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    if cutlass.const_expr(PRELOAD_SC):
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(kb << cutlass.Int32(2)))
                                        sx_b = sSX_tok_base + cutlass.Uint32((kb * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                        for q in cutlass.range_constexpr(QUADS):
                                            r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        warpgroup.wait_group(1)
                                        if (kb + cutlass.Int32(NUM_STAGES) < kb_count if cutlass.const_expr(PRIME_RING) else ring_wraps):
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                        peek = pipe.consumer_try_wait(cons_state)
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                            s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    else:
                                        warpgroup.wait_group(1)
                                        if (kb + cutlass.Int32(NUM_STAGES) < kb_count if cutlass.const_expr(PRIME_RING) else ring_wraps):
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                        peek = pipe.consumer_try_wait(cons_state)
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(kb << cutlass.Int32(2)))
                                        sx_b = sSX_tok_base + cutlass.Uint32((kb * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                        for q in cutlass.range_constexpr(QUADS):
                                            sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            s0 = mul_rn_f32(p_sw, sx0)
                                            s1 = mul_rn_f32(p_sw, sx1)
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])

                                    # acc1 holds kb+1 in flight -> issue kb+2 into acc0
                                    pipe.consumer_wait(cons_state, peek)
                                    st2 = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc0, tCrW[(None, None, k_sub, st2)], tCrX[(None, None, k_sub, st2)], acc0)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    kb1 = kb + cutlass.Int32(1)
                                    if cutlass.const_expr(PRELOAD_SC):
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(kb1 << cutlass.Int32(2)))
                                        sx_b = sSX_tok_base + cutlass.Uint32((kb1 * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                        for q in cutlass.range_constexpr(QUADS):
                                            r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        warpgroup.wait_group(1)
                                        if (kb1 + cutlass.Int32(NUM_STAGES) < kb_count if cutlass.const_expr(PRIME_RING) else ring_wraps):
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                        if kb + cutlass.Int32(3) < kb_count:
                                            peek = pipe.consumer_try_wait(cons_state)
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                            s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    else:
                                        warpgroup.wait_group(1)
                                        if (kb1 + cutlass.Int32(NUM_STAGES) < kb_count if cutlass.const_expr(PRIME_RING) else ring_wraps):
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                        if kb + cutlass.Int32(3) < kb_count:
                                            peek = pipe.consumer_try_wait(cons_state)
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(kb1 << cutlass.Int32(2)))
                                        sx_b = sSX_tok_base + cutlass.Uint32((kb1 * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                        for q in cutlass.range_constexpr(QUADS):
                                            sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            s0 = mul_rn_f32(p_sw, sx0)
                                            s1 = mul_rn_f32(p_sw, sx1)
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    kb = kb + cutlass.Int32(2)

                                # Epilogue of ping-pong: acc0 holds kb in flight (1 or 2 blocks left)
                                if kb + cutlass.Int32(1) < kb_count:
                                    pipe.consumer_wait(cons_state, peek)
                                    st_l = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc1, tCrW[(None, None, k_sub, st_l)], tCrX[(None, None, k_sub, st_l)], acc1)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    if cutlass.const_expr(PRELOAD_SC):
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(kb << cutlass.Int32(2)))
                                        sx_b = sSX_tok_base + cutlass.Uint32((kb * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                        for q in cutlass.range_constexpr(QUADS):
                                            r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        warpgroup.wait_group(1)
                                        if release_tail:
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                            s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                        kb_last = kb + cutlass.Int32(1)
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(kb_last << cutlass.Int32(2)))
                                        sx_b = sSX_tok_base + cutlass.Uint32((kb_last * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                        for q in cutlass.range_constexpr(QUADS):
                                            r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        warpgroup.wait_group(0)
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                            s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    else:
                                        warpgroup.wait_group(1)
                                        if release_tail:
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(kb << cutlass.Int32(2)))
                                        sx_b = sSX_tok_base + cutlass.Uint32((kb * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                        for q in cutlass.range_constexpr(QUADS):
                                            sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            s0 = mul_rn_f32(p_sw, sx0)
                                            s1 = mul_rn_f32(p_sw, sx1)
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                        warpgroup.wait_group(0)
                                        kb_last = kb + cutlass.Int32(1)
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(kb_last << cutlass.Int32(2)))
                                        sx_b = sSX_tok_base + cutlass.Uint32((kb_last * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                        for q in cutlass.range_constexpr(QUADS):
                                            sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            s0 = mul_rn_f32(p_sw, sx0)
                                            s1 = mul_rn_f32(p_sw, sx1)
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                else:
                                    if cutlass.const_expr(PRELOAD_SC):
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(kb << cutlass.Int32(2)))
                                        sx_b = sSX_tok_base + cutlass.Uint32((kb * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                        for q in cutlass.range_constexpr(QUADS):
                                            r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        warpgroup.wait_group(0)
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                            s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    else:
                                        warpgroup.wait_group(0)
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(kb << cutlass.Int32(2)))
                                        sx_b = sSX_tok_base + cutlass.Uint32((kb * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                        for q in cutlass.range_constexpr(QUADS):
                                            sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            s0 = mul_rn_f32(p_sw, sx0)
                                            s1 = mul_rn_f32(p_sw, sx1)
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                            else:
                                # 1-set mainloop (WG_T > 64 weight-halves): kb=0 already in flight & scales staged.
                                # Preload ONLY raw LDS before wait_group(0); FMUL runs AFTER consumer_release!
                                p_sw = lds_f32(sSW_base)
                                for q in cutlass.range_constexpr(QUADS):
                                    r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sSX_tok_base + cutlass.Uint32(q * 32))
                                warpgroup.wait_group(0)
                                if ring_wraps:
                                    fence_proxy_async_cta()
                                    sync_warp()
                                    pipe.consumer_release(release_state)
                                    release_state.advance()
                                peek = cutlass.Boolean(False)
                                if cutlass.Int32(1) < kb_count:
                                    peek = pipe.consumer_try_wait(cons_state)
                                for q in cutlass.range_constexpr(QUADS):
                                    s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                    s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])

                                for kb in cutlass.range(cutlass.Int32(1), kb_count, unroll=1):
                                    pipe.consumer_wait(cons_state, peek)
                                    st = cons_state.index
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc0, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc0)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    p_sw = lds_f32(sSW_base + cutlass.Uint32(kb << cutlass.Int32(2)))
                                    sx_b = sSX_tok_base + cutlass.Uint32((kb * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                    for q in cutlass.range_constexpr(QUADS):
                                        r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                    warpgroup.wait_group(0)
                                    if ring_wraps:
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                        release_state.advance()
                                    if kb + cutlass.Int32(1) < kb_count:
                                        peek = pipe.consumer_try_wait(cons_state)
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                        s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                        final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                        else:
                            # Persistent non-split-K (C == 1): stage SW/SX before WGMMA loop (zero C7514 across multi-tile).
                            if tile_iter >= gdimx:
                                math_bar.arrive_and_wait()
                            for j in cutlass.range_constexpr(SW_PER_THR):
                                if cutlass.Int32(j * NUM_MATH_THREADS) < kb_count:
                                    idx_sw = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                    if idx_sw < kb_count:
                                        sSW[idx_sw] = r_sw[j]
                            for j in cutlass.range_constexpr(SX_PER_THR):
                                if cutlass.Int32(j * NUM_MATH_THREADS) < total_sx:
                                    idx_sx = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                    if idx_sx < total_sx:
                                        sSX[idx_sx] = r_sx[j]
                            math_bar.arrive_and_wait()

                            kb_base = cutlass.Int32(0)
                            if cutlass.const_expr(K_CHUNK_BIG == 8):
                                while kb_base + cutlass.Int32(8) <= kb_count:
                                    peek = pipe.consumer_try_wait(cons_state)
                                    for c in cutlass.range_constexpr(8):
                                        acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                        acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                        pipe.consumer_wait(cons_state, peek)
                                        st = cons_state.index
                                        warpgroup.fence()
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                        for k_sub in cutlass.range_constexpr(num_k_sub):
                                            cute.gemm(tiled_mma, acc_cur, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_cur)
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                        warpgroup.commit_group()
                                        cons_state.advance()
                                        if cutlass.const_expr(c > 0):
                                            p_k = kb_base + cutlass.Int32(c - 1)
                                            warpgroup.wait_group(1)
                                            if ring_wraps:
                                                pipe.consumer_release(release_state)
                                                release_state.advance()
                                            if cutlass.const_expr(c < 7):
                                                peek = pipe.consumer_try_wait(cons_state)
                                            p_sw = lds_f32(sSW_base + cutlass.Uint32(p_k << cutlass.Int32(2)))
                                            sx_b = sSX_tok_base + cutlass.Uint32((p_k * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                            if cutlass.const_expr(BATCH_SC):
                                                for q in cutlass.range_constexpr(QUADS):
                                                    sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                                    r_sc[q * 2] = mul_rn_f32(p_sw, sx0)
                                                    r_sc[q * 2 + 1] = mul_rn_f32(p_sw, sx1)
                                                for q in cutlass.range_constexpr(QUADS):
                                                    s0 = r_sc[q * 2]
                                                    s1 = r_sc[q * 2 + 1]
                                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                            else:
                                                for q in cutlass.range_constexpr(QUADS):
                                                    sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                                    s0 = mul_rn_f32(p_sw, sx0)
                                                    s1 = mul_rn_f32(p_sw, sx1)
                                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                        else:
                                            peek = pipe.consumer_try_wait(cons_state)
                                    p_k = kb_base + cutlass.Int32(7)
                                    warpgroup.wait_group(0)
                                    if ring_wraps:
                                        pipe.consumer_release(release_state)
                                        release_state.advance()
                                    p_sw = lds_f32(sSW_base + cutlass.Uint32(p_k << cutlass.Int32(2)))
                                    sx_b = sSX_tok_base + cutlass.Uint32((p_k * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                    if cutlass.const_expr(BATCH_SC):
                                        for q in cutlass.range_constexpr(QUADS):
                                            sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            r_sc[q * 2] = mul_rn_f32(p_sw, sx0)
                                            r_sc[q * 2 + 1] = mul_rn_f32(p_sw, sx1)
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = r_sc[q * 2]
                                            s1 = r_sc[q * 2 + 1]
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    else:
                                        for q in cutlass.range_constexpr(QUADS):
                                            sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            s0 = mul_rn_f32(p_sw, sx0)
                                            s1 = mul_rn_f32(p_sw, sx1)
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    kb_base = kb_base + cutlass.Int32(8)

                            while kb_base + cutlass.Int32(4) <= kb_count:
                                peek = pipe.consumer_try_wait(cons_state)
                                for c in cutlass.range_constexpr(4):
                                    acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                    acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                    pipe.consumer_wait(cons_state, peek)
                                    st = cons_state.index
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc_cur, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_cur)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    if cutlass.const_expr(c > 0):
                                        p_k = kb_base + cutlass.Int32(c - 1)
                                        warpgroup.wait_group(1)
                                        if ring_wraps:
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                        if cutlass.const_expr(c < 3):
                                            peek = pipe.consumer_try_wait(cons_state)
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(p_k << cutlass.Int32(2)))
                                        sx_b = sSX_tok_base + cutlass.Uint32((p_k * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                        if cutlass.const_expr(BATCH_SC):
                                            for q in cutlass.range_constexpr(QUADS):
                                                sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                                r_sc[q * 2] = mul_rn_f32(p_sw, sx0)
                                                r_sc[q * 2 + 1] = mul_rn_f32(p_sw, sx1)
                                            for q in cutlass.range_constexpr(QUADS):
                                                s0 = r_sc[q * 2]
                                                s1 = r_sc[q * 2 + 1]
                                                final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                                final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                                final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                                final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                        else:
                                            for q in cutlass.range_constexpr(QUADS):
                                                sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                                s0 = mul_rn_f32(p_sw, sx0)
                                                s1 = mul_rn_f32(p_sw, sx1)
                                                final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                                final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                                final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                                final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    else:
                                        peek = pipe.consumer_try_wait(cons_state)
                                p_k = kb_base + cutlass.Int32(3)
                                warpgroup.wait_group(0)
                                if ring_wraps:
                                    pipe.consumer_release(release_state)
                                    release_state.advance()
                                p_sw = lds_f32(sSW_base + cutlass.Uint32(p_k << cutlass.Int32(2)))
                                sx_b = sSX_tok_base + cutlass.Uint32((p_k * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                if cutlass.const_expr(BATCH_SC):
                                    for q in cutlass.range_constexpr(QUADS):
                                        sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        r_sc[q * 2] = mul_rn_f32(p_sw, sx0)
                                        r_sc[q * 2 + 1] = mul_rn_f32(p_sw, sx1)
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = r_sc[q * 2]
                                        s1 = r_sc[q * 2 + 1]
                                        final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                else:
                                    for q in cutlass.range_constexpr(QUADS):
                                        sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        s0 = mul_rn_f32(p_sw, sx0)
                                        s1 = mul_rn_f32(p_sw, sx1)
                                        final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                kb_base = kb_base + cutlass.Int32(4)

                            while kb_base < kb_count:
                                pipe.consumer_wait(cons_state)
                                st = cute.arch.make_warp_uniform(cons_state.index)
                                warpgroup.fence()
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc0, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc0)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                warpgroup.commit_group()
                                cons_state.advance()
                                warpgroup.wait_group(0)
                                if ring_wraps:
                                    pipe.consumer_release(release_state)
                                    release_state.advance()
                                p_sw = lds_f32(sSW_base + cutlass.Uint32(kb_base << cutlass.Int32(2)))
                                sx_b = sSX_tok_base + cutlass.Uint32((kb_base * cutlass.Int32(BLOCK_T)) << cutlass.Int32(2))
                                for q in cutlass.range_constexpr(QUADS):
                                    sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                    s0 = mul_rn_f32(p_sw, sx0)
                                    s1 = mul_rn_f32(p_sw, sx1)
                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                kb_base = kb_base + cutlass.Int32(1)

                    # ---------------- IN-CLUSTER DSMEM SPLIT-K REDUCTION (C > 1) ----------------
                    owner = warp_idx % cutlass.Int32(CLUSTER_C) if cutlass.const_expr(CLUSTER_C > 1) else cutlass.Int32(0)
                    local_slab = warp_idx // cutlass.Int32(CLUSTER_C) if cutlass.const_expr(CLUSTER_C > 1) else warp_idx
                    is_owner = True if cutlass.const_expr(CLUSTER_C == 1) else (rank == owner)

                    if cutlass.const_expr(CLUSTER_C > 1):
                        cute.arch.cluster_wait()
                        if rank != owner:
                            peer_slot = rank if rank < owner else (rank - cutlass.Int32(1))
                            slot_idx = local_slab * cutlass.Int32(CLUSTER_C - 1) + peer_slot
                            slot_off = cutlass.Uint32(slot_idx * cutlass.Int32(FRAG_BYTES))
                            rem_mbar = mapa_cluster_u32(
                                mail_bar_base + cutlass.Uint32(local_slab * cutlass.Int32(8)),
                                cutlass.Uint32(owner),
                            )
                            rem_slot = mapa_cluster_u32(mail_data_base + slot_off, cutlass.Uint32(owner))
                            for q in cutlass.range_constexpr(QUADS):
                                vec_off = cutlass.Uint32((q * 32) * 16) + cutlass.Uint32(lane_idx * cutlass.Int32(16))
                                st_async_dsmem_v4_f32(
                                    rem_slot + vec_off,
                                    final_acc[((0, 0, q), 0, 0)],
                                    final_acc[((1, 0, q), 0, 0)],
                                    final_acc[((0, 1, q), 0, 0)],
                                    final_acc[((1, 1, q), 0, 0)],
                                    rem_mbar,
                                )
                        else:
                            mbar_u = mail_bar_base + cutlass.Uint32(local_slab * cutlass.Int32(8))
                            # CTA-scope parity wait (bb8a72c); see REVERT_NOTES.md section 3 (user decision)
                            _mbar_wait_cta(mbar_u, cutlass.Int32(0))
                            slab_mail_base = mail_data_base + cutlass.Uint32(
                                local_slab * cutlass.Int32((CLUSTER_C - 1) * FRAG_BYTES)
                            )
                            # Deterministic rank-order reduction (p_0 + p_1 + ... + p_{C-1})
                            # Unroll for TWO_SETS (low reg pressure); keep runtime loop for WG_T > 64.
                            for q in cutlass.range_constexpr(QUADS):
                                vec_off = cutlass.Uint32((q * 32) * 16) + cutlass.Uint32(lane_idx * cutlass.Int32(16))
                                s00 = f32_neg_zero()
                                s10 = f32_neg_zero()
                                s01 = f32_neg_zero()
                                s11 = f32_neg_zero()
                                if cutlass.const_expr(CLUSTER_C == 2):
                                    # Both ranks have exactly one peer, always in slot 0.
                                    # A single rounded add combines the two partials.
                                    v00, v10, v01, v11 = lds_v4_f32(slab_mail_base + vec_off)
                                    s00 = add_rn_f32(v00, final_acc[((0, 0, q), 0, 0)])
                                    s10 = add_rn_f32(v10, final_acc[((1, 0, q), 0, 0)])
                                    s01 = add_rn_f32(v01, final_acc[((0, 1, q), 0, 0)])
                                    s11 = add_rn_f32(v11, final_acc[((1, 1, q), 0, 0)])
                                elif cutlass.const_expr(TWO_SETS):
                                    for r_i in cutlass.range_constexpr(CLUSTER_C):
                                        v00 = cutlass.Float32(0.0)
                                        v10 = cutlass.Float32(0.0)
                                        v01 = cutlass.Float32(0.0)
                                        v11 = cutlass.Float32(0.0)
                                        if rank == cutlass.Int32(r_i):
                                            v00 = final_acc[((0, 0, q), 0, 0)]
                                            v10 = final_acc[((1, 0, q), 0, 0)]
                                            v01 = final_acc[((0, 1, q), 0, 0)]
                                            v11 = final_acc[((1, 1, q), 0, 0)]
                                        else:
                                            p_slot = cutlass.Int32(r_i) if cutlass.Int32(r_i) < rank else cutlass.Int32(r_i - 1)
                                            addr = slab_mail_base + cutlass.Uint32(p_slot * cutlass.Int32(FRAG_BYTES)) + vec_off
                                            v00, v10, v01, v11 = lds_v4_f32(addr)
                                        s00 = add_rn_f32(s00, v00)
                                        s10 = add_rn_f32(s10, v10)
                                        s01 = add_rn_f32(s01, v01)
                                        s11 = add_rn_f32(s11, v11)
                                else:
                                    for r_i in cutlass.range(CLUSTER_C, unroll=1):
                                        v00 = cutlass.Float32(0.0)
                                        v10 = cutlass.Float32(0.0)
                                        v01 = cutlass.Float32(0.0)
                                        v11 = cutlass.Float32(0.0)
                                        if rank == r_i:
                                            v00 = final_acc[((0, 0, q), 0, 0)]
                                            v10 = final_acc[((1, 0, q), 0, 0)]
                                            v01 = final_acc[((0, 1, q), 0, 0)]
                                            v11 = final_acc[((1, 1, q), 0, 0)]
                                        else:
                                            p_slot = r_i if r_i < rank else (r_i - cutlass.Int32(1))
                                            addr = slab_mail_base + cutlass.Uint32(p_slot * cutlass.Int32(FRAG_BYTES)) + vec_off
                                            v00, v10, v01, v11 = lds_v4_f32(addr)
                                        s00 = add_rn_f32(s00, v00)
                                        s10 = add_rn_f32(s10, v10)
                                        s01 = add_rn_f32(s01, v01)
                                        s11 = add_rn_f32(s11, v11)
                                final_acc[((0, 0, q), 0, 0)] = s00
                                final_acc[((1, 0, q), 0, 0)] = s10
                                final_acc[((0, 1, q), 0, 0)] = s01
                                final_acc[((1, 1, q), 0, 0)] = s11

                    # ---------------- POST-REDUCTION EPILOGUE + STSM_T + TMA STORE ----------------
                    if is_owner:
                        if cutlass.const_expr(not DIRECT_STORE):
                            if tile_iter >= gdimx:
                                if lane_idx == cutlass.Int32(0):
                                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                                sync_warp()

                        strip_base = sD_base + cutlass.Uint32(local_slab * cutlass.Int32(WG_T * 16 * 2))

                        if cutlass.const_expr(ENABLE_EPILOGUE):
                            if has_epi != cutlass.Int32(0):
                                wrow0 = (
                                    row0
                                    + (wg_idx * cutlass.Int32(64) if cutlass.const_expr(WEIGHT_HALVES) else cutlass.Int32(0))
                                    + w_in_wg * cutlass.Int32(16)
                                    + (lane_idx >> cutlass.Int32(2))
                                )
                                wrow1 = wrow0 + cutlass.Int32(8)
                                # Pass 1: Bias (only 2 scalars per thread!)
                                if has_bias != cutlass.Int32(0):
                                    b0_u16 = (
                                        ld_global_u16_coherent(bias_base + (cutlass.Int64(wrow0) << cutlass.Int64(1)))
                                        if wrow0 < N
                                        else cutlass.Uint16(0)
                                    )
                                    b1_u16 = (
                                        ld_global_u16_coherent(bias_base + (cutlass.Int64(wrow1) << cutlass.Int64(1)))
                                        if wrow1 < N
                                        else cutlass.Uint16(0)
                                    )
                                    bf0 = dense_bias_term_u16(b0_u16)
                                    bf1 = dense_bias_term_u16(b1_u16)
                                    for q in cutlass.range_constexpr(QUADS):
                                        final_acc[((0, 0, q), 0, 0)] = add_rn_f32(final_acc[((0, 0, q), 0, 0)], bf0)
                                        final_acc[((1, 0, q), 0, 0)] = add_rn_f32(final_acc[((1, 0, q), 0, 0)], bf0)
                                        final_acc[((0, 1, q), 0, 0)] = add_rn_f32(final_acc[((0, 1, q), 0, 0)], bf1)
                                        final_acc[((1, 1, q), 0, 0)] = add_rn_f32(final_acc[((1, 1, q), 0, 0)], bf1)

                                # Pass 2: GELU-erf (compact 4-wide via strip_base when QUADS > 2)
                                if act_code != cutlass.Int32(0):
                                    if cutlass.const_expr(QUADS <= 2):
                                        for q in cutlass.range_constexpr(QUADS):
                                            v0, v1, v2, v3 = dense_gelu_erf_f32_x4(
                                                final_acc[((0, 0, q), 0, 0)],
                                                final_acc[((1, 0, q), 0, 0)],
                                                final_acc[((0, 1, q), 0, 0)],
                                                final_acc[((1, 1, q), 0, 0)],
                                            )
                                            final_acc[((0, 0, q), 0, 0)] = v0
                                            final_acc[((1, 0, q), 0, 0)] = v1
                                            final_acc[((0, 1, q), 0, 0)] = v2
                                            final_acc[((1, 1, q), 0, 0)] = v3
                                    else:
                                        SW_CHUNK_Q = max(1, (WG_T * 32) // 512)
                                        SW_CHUNKS = (QUADS + SW_CHUNK_Q - 1) // SW_CHUNK_Q
                                        lane_off_b = cutlass.Uint32(lane_idx * cutlass.Int32(16))
                                        for c_rt in cutlass.range(cutlass.Int32(SW_CHUNKS), unroll=1):
                                            n_q_rt = cutlass.Int32(SW_CHUNK_Q)
                                            for c_k in cutlass.range_constexpr(SW_CHUNKS):
                                                q_st = c_k * SW_CHUNK_Q
                                                q_ed = min(QUADS, q_st + SW_CHUNK_Q)
                                                if c_rt == cutlass.Int32(c_k):
                                                    n_q_rt = cutlass.Int32(q_ed - q_st)
                                                    for ii in cutlass.range_constexpr(q_ed - q_st):
                                                        qa = q_st + ii
                                                        sts_v4_f32(
                                                            strip_base + lane_off_b + cutlass.Uint32(ii * 512),
                                                            final_acc[((0, 0, qa), 0, 0)],
                                                            final_acc[((1, 0, qa), 0, 0)],
                                                            final_acc[((0, 1, qa), 0, 0)],
                                                            final_acc[((1, 1, qa), 0, 0)],
                                                        )
                                            if cutlass.const_expr(CLUSTER_C == 1 and BLOCK_T == 48):
                                                for ii_rt in cutlass.range(n_q_rt * cutlass.Int32(4), unroll=1):
                                                    addr_q = (
                                                        strip_base
                                                        + lane_off_b
                                                        + cutlass.Uint32(ii_rt >> cutlass.Int32(2)) * cutlass.Uint32(512)
                                                        + cutlass.Uint32((ii_rt & cutlass.Int32(3)) << cutlass.Int32(2))
                                                    )
                                                    vv = lds_f32(addr_q)
                                                    vv = dense_gelu_erf_f32(vv)
                                                    sts_f32(addr_q, vv)
                                            else:
                                                for ii_rt in cutlass.range(n_q_rt, unroll=1):
                                                    addr_q = strip_base + lane_off_b + cutlass.Uint32(ii_rt) * cutlass.Uint32(512)
                                                    v0, v1, v2, v3 = lds_v4_f32(addr_q)
                                                    v0, v1, v2, v3 = dense_gelu_erf_f32_x4(v0, v1, v2, v3)
                                                    sts_v4_f32(addr_q, v0, v1, v2, v3)
                                            for c_k in cutlass.range_constexpr(SW_CHUNKS):
                                                q_st = c_k * SW_CHUNK_Q
                                                q_ed = min(QUADS, q_st + SW_CHUNK_Q)
                                                if c_rt == cutlass.Int32(c_k):
                                                    for ii in cutlass.range_constexpr(q_ed - q_st):
                                                        qa = q_st + ii
                                                        v0, v1, v2, v3 = lds_v4_f32(strip_base + lane_off_b + cutlass.Uint32(ii * 512))
                                                        final_acc[((0, 0, qa), 0, 0)] = v0
                                                        final_acc[((1, 0, qa), 0, 0)] = v1
                                                        final_acc[((0, 1, qa), 0, 0)] = v2
                                                        final_acc[((1, 1, qa), 0, 0)] = v3

                                # Pass 3: Residual (batched parallel LDG.U16 in flight)
                                if has_res != cutlass.Int32(0):
                                    tok_tile_base = tok_tile0 + tok_base + tok_off
                                    w0_ok = wrow0 < N
                                    w1_ok = wrow1 < N
                                    w0_off = cutlass.Int64(wrow0) << cutlass.Int64(1)
                                    w1_off = cutlass.Int64(wrow1) << cutlass.Int64(1)
                                    R_Q_STEP = 1 if (CLUSTER_C == 1 and BLOCK_T == 48) else 2
                                    for q0 in cutlass.range_constexpr(0, QUADS, R_Q_STEP):
                                        q_cnt = min(R_Q_STEP, QUADS - q0)
                                        r_u = cute.make_rmem_tensor((q_cnt * 4,), cutlass.Uint16)
                                        for k in cutlass.range_constexpr(q_cnt):
                                            t0 = tok_tile_base + cutlass.Int32((q0 + k) * 8)
                                            t1 = t0 + cutlass.Int32(1)
                                            t0_ok = t0 < M
                                            t1_ok = t1 < M
                                            row_t0 = res_base + (cutlass.Int64(t0) * cutlass.Int64(N) << cutlass.Int64(1))
                                            row_t1 = res_base + (cutlass.Int64(t1) * cutlass.Int64(N) << cutlass.Int64(1))
                                            r_u[k * 4 + 0] = ld_global_u16_coherent(row_t0 + w0_off) if (t0_ok and w0_ok) else cutlass.Uint16(0)
                                            r_u[k * 4 + 1] = ld_global_u16_coherent(row_t1 + w0_off) if (t1_ok and w0_ok) else cutlass.Uint16(0)
                                            r_u[k * 4 + 2] = ld_global_u16_coherent(row_t0 + w1_off) if (t0_ok and w1_ok) else cutlass.Uint16(0)
                                            r_u[k * 4 + 3] = ld_global_u16_coherent(row_t1 + w1_off) if (t1_ok and w1_ok) else cutlass.Uint16(0)
                                        for k in cutlass.range_constexpr(q_cnt):
                                            qa = q0 + k
                                            final_acc[((0, 0, qa), 0, 0)] = add_rn_f32(final_acc[((0, 0, qa), 0, 0)], bf16_u16_to_f32(r_u[k * 4 + 0]))
                                            final_acc[((1, 0, qa), 0, 0)] = add_rn_f32(final_acc[((1, 0, qa), 0, 0)], bf16_u16_to_f32(r_u[k * 4 + 1]))
                                            final_acc[((0, 1, qa), 0, 0)] = add_rn_f32(final_acc[((0, 1, qa), 0, 0)], bf16_u16_to_f32(r_u[k * 4 + 2]))
                                            final_acc[((1, 1, qa), 0, 0)] = add_rn_f32(final_acc[((1, 1, qa), 0, 0)], bf16_u16_to_f32(r_u[k * 4 + 3]))
                        for i in cutlass.range_constexpr(QUADS // 2):
                            q0 = i * 2
                            q1 = q0 + 1
                            r0 = f32x2_to_bf16x2(final_acc[((0, 0, q0), 0, 0)], final_acc[((1, 0, q0), 0, 0)])
                            r1 = f32x2_to_bf16x2(final_acc[((0, 1, q0), 0, 0)], final_acc[((1, 1, q0), 0, 0)])
                            r2 = f32x2_to_bf16x2(final_acc[((0, 0, q1), 0, 0)], final_acc[((1, 0, q1), 0, 0)])
                            r3 = f32x2_to_bf16x2(final_acc[((0, 1, q1), 0, 0)], final_acc[((1, 1, q1), 0, 0)])
                            stmatrix_x4_trans_b16(
                                strip_base + cutlass.Uint32(i * 16 * 16 * 2) + lane_bytes,
                                r0, r1, r2, r3,
                            )
                        if cutlass.const_expr(QUADS % 2 == 1):
                            ql = QUADS - 1
                            r0 = f32x2_to_bf16x2(final_acc[((0, 0, ql), 0, 0)], final_acc[((1, 0, ql), 0, 0)])
                            r1 = f32x2_to_bf16x2(final_acc[((0, 1, ql), 0, 0)], final_acc[((1, 1, ql), 0, 0)])
                            stmatrix_x2_trans_b16(
                                strip_base + cutlass.Uint32((QUADS // 2) * 16 * 16 * 2) + lane_bytes_x2,
                                r0, r1,
                            )
                        if cutlass.const_expr(DIRECT_STORE):
                            col_base = row0 + w_in_wg * cutlass.Int32(16)
                            _store_splitk_strip(gD_tma, strip_base, tok_base, col_base, lane_idx, M, N, WG_T)
                        else:
                            cute.arch.fence_view_async_shared()
                            sync_warp()
                            if lane_idx == cutlass.Int32(0):
                                d_row_tile = tile_t if cutlass.const_expr(WEIGHT_HALVES or NUM_MATH_WGS == 1) else (tile_t * cutlass.Int32(2) + wg_idx)
                                d_col_tile = (
                                    tile_w * cutlass.Int32(8) + warp_idx
                                    if cutlass.const_expr(WEIGHT_HALVES)
                                    else (tile_w * cutlass.Int32(4) + w_in_wg)
                                )
                                cute.copy(tma_d, tDsD[(None, local_slab)], tDgD[(None, d_row_tile, d_col_tile)])
                                cute.arch.cp_async_bulk_commit_group()

                    tile_iter = tile_iter + tile_step

                if cutlass.const_expr(not DIRECT_STORE):
                    is_exit_owner = True if cutlass.const_expr(CLUSTER_C == 1) else (rank == (warp_idx % cutlass.Int32(CLUSTER_C)))
                    if is_exit_owner:
                        if lane_idx == cutlass.Int32(0):
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        sync_warp()


    if CLUSTER_C == 1:
        cls_tag = f"dense_bsfp8_gemm_swapab_{BLOCK_W}x{BLOCK_T}_s{NUM_STAGES}{'' if ENABLE_EPILOGUE else '_noepi'}"
    elif NUM_MATH_WGS == 1:
        cls_tag = f"dense_bsfp8_gemm_swapab_splitk_t{BLOCK_T}_c{CLUSTER_C}_s{NUM_STAGES}{'' if ONE_CTA_PER_SM else '_2cta'}{'' if ENABLE_EPILOGUE else '_noepi'}"
    else:
        cls_tag = f"dense_bsfp8_gemm_swapab_splitk2_{'wh' if WEIGHT_HALVES else 'th'}_t{BLOCK_T}_c{CLUSTER_C}_s{NUM_STAGES}{'' if ENABLE_EPILOGUE else '_noepi'}"
    DenseBsFp8SwapAbSm90.__name__ = cls_tag
    DenseBsFp8SwapAbSm90.__qualname__ = cls_tag
    return DenseBsFp8SwapAbSm90()


def make_dense_bsfp8_swapab_sxtma_sm90(
    BLOCK_T: int = 16,
    NUM_MATH_WGS: int = 1,
    CLUSTER_C: int = 1,
    NUM_STAGES: int = 8,
    WEIGHT_HALVES: bool = False,
    ONE_CTA_PER_SM: bool = True,
    ENABLE_EPILOGUE: bool = True,
    USE_PDL: bool = True,
    MAX_SLICE: Optional[int] = None,
    NAME_SUFFIX: str = "",
):
    """Factory for Swap-AB non-split-K (C=1) and in-cluster DSMEM split-K (C>1), per-stage SX TMA variant (cb8feed).

    Used for swapab_64x40_s8, splitk2_th_t128_c{5,6}_s7, splitk2_th_t96_c3_s8 (_SXTMA_SWAPAB_NAMES) and for the
    large-K twins "*_sxtma_sm90" (NAME_SUFFIX = "_sxtma"); every other swap-AB kernel uses
    make_dense_bsfp8_swapab_sm90.
    """
    assert not (WEIGHT_HALVES and NUM_MATH_WGS != 2)
    BLOCK_W = 128 if WEIGHT_HALVES else 64
    BK = 128
    WG_T = BLOCK_T if WEIGHT_HALVES else (BLOCK_T // NUM_MATH_WGS)
    assert WG_T >= 16 and WG_T % 8 == 0 and WG_T <= 128
    assert CLUSTER_C >= 1 and CLUSTER_C <= NUM_MATH_WGS * 4

    TWO_SETS = WG_T <= 96
    USE_SETREG = NUM_MATH_WGS == 2 and TWO_SETS and WG_T >= 96
    PRODUCER_REGS = 40
    MATH_REGS = 224
    NUM_MATH_WARPS = NUM_MATH_WGS * 4
    NUM_MATH_THREADS = NUM_MATH_WARPS * 32
    NUM_THREADS = NUM_MATH_THREADS + (128 if USE_SETREG else 32)
    QUADS = WG_T // 8
    FRAG_BYTES = QUADS * 32 * 16

    if CLUSTER_C > 1:
        MAX_OWNED = (NUM_MATH_WARPS + CLUSTER_C - 1) // CLUSTER_C
        SD_STRIPS = MAX_OWNED
        MAILBOX_SLOTS = MAX_OWNED * (CLUSTER_C - 1)
    else:
        MAX_OWNED = 1
        SD_STRIPS = NUM_MATH_WARPS
        MAILBOX_SLOTS = 1

    MAILBOX_FLOATS = max(4, (MAILBOX_SLOTS * FRAG_BYTES) // 4)

    if MAX_SLICE is None:
        MAX_SLICE = 128

    SW_PER_THR = (MAX_SLICE + NUM_MATH_THREADS - 1) // NUM_MATH_THREADS
    SX_STAGE_STRIDE = ((BLOCK_T + 31) // 32) * 32  # 128-byte aligned TMA destination per stage
    SMEM_SW_FLOATS = MAX_SLICE
    SMEM_SX_FLOATS = NUM_STAGES * SX_STAGE_STRIDE
    USE_CLUSTER_LAUNCH = CLUSTER_C > 1
    # The two- and three-way split kernels below run one tile per CTA.
    # Prime the two in-flight WGMMA stages without an empty-barrier wait.
    PRIME_RING = TWO_SETS and ((CLUSTER_C == 2 and NUM_MATH_WGS == 1) or
                               (CLUSTER_C == 3 and NUM_MATH_WGS == 2))
    PRIME_STAGES = min(NUM_STAGES, 2) if PRIME_RING else 0
    K_CHUNK_BIG = 4 if (NUM_STAGES <= 4 or (CLUSTER_C == 1 and BLOCK_T == 48)) else 8

    class DenseBsFp8SwapAbSm90:
        @cute.jit
        def __call__(
            self,
            W: cute.Tensor,          # [N, K] fp8 (WGMMA A)
            X: cute.Tensor,          # [M, K] fp8 (WGMMA B)
            SW: cute.Tensor,         # [ceil(N/128) * K//128] fp32
            SA: cute.Tensor,         # [m_pad, K//128] fp32 col-major (M fastest)
            Bias: cute.Tensor,       # [N] or [1] uint16
            Res: cute.Tensor,        # [M*N] or [1] uint16
            D: cute.Tensor,          # [M, N] bf16
            M: cutlass.Int32,
            N: cutlass.Int32,
            K: cutlass.Int32,
            m_pad: cutlass.Int32,
            grid_x: cutlass.Int32,
            tiles_t: cutlass.Int32,
            tt_mul: cutlass.Int32,
            tt_sh1: cutlass.Int32,
            tt_sh2: cutlass.Int32,
            has_bias: cutlass.Int32,
            has_res: cutlass.Int32,
            act_code: cutlass.Int32,
            pdl: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            mma_grid = (2, 1, 1) if WEIGHT_HALVES else (1, NUM_MATH_WGS, 1)
            tiled_mma = hh.make_trivial_tiled_mma(
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                mma_grid,
                (64, WG_T),
            )
            sW_layout = hh.make_smem_layout_a(
                LayoutEnum.ROW_MAJOR, (BLOCK_W, BLOCK_T, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sX_layout = hh.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (BLOCK_W, BLOCK_T, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sSX_layout = cute.make_layout((BLOCK_T, 1, NUM_STAGES), stride=(1, BLOCK_T, SX_STAGE_STRIDE))
            sD_layout = cute.make_layout((WG_T, 16, SD_STRIPS), stride=(16, 1, WG_T * 16))

            tma_w, gW_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                W, cute.select(sW_layout, mode=[0, 1]), (BLOCK_W, BK), num_multicast=1,
            )
            tma_x, gX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                X, cute.select(sX_layout, mode=[0, 1]), (BLOCK_T, BK), num_multicast=1,
            )
            tma_sx, gSX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                SA, cute.select(sSX_layout, mode=[0, 1]), (BLOCK_T, 1), num_multicast=1,
            )
            tma_d, gD_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                D, cute.select(sD_layout, mode=[0, 1]), (WG_T, 16), num_multicast=1,
            )

            @cute.struct
            class SharedStorage:
                sW: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                mailbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, MAILBOX_FLOATS], 128]
                sSW: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SW_FLOATS], 128]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SX_FLOATS], 128]
                mbar_pipe: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]
                mbar_mail: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, MAX_OWNED], 8]

            smem_bytes = SharedStorage.size_in_bytes()
            if cutlass.const_expr(ONE_CTA_PER_SM and CLUSTER_C > 1):
                smem_bytes = max(smem_bytes, 114 * 1024)
            assert smem_bytes <= 232448, f"SMEM {smem_bytes} exceeds 232448 for T={BLOCK_T}, C={CLUSTER_C}, st={NUM_STAGES}"

            USE_MIN_CTA_1 = (NUM_MATH_WGS == 2) or (ONE_CTA_PER_SM and CLUSTER_C > 1)
            if cutlass.const_expr(USE_CLUSTER_LAUNCH):
                if cutlass.const_expr(USE_MIN_CTA_1):
                    if pdl != cutlass.Int32(0):
                        self._kernel(
                            tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_d, gD_tma,
                            SW, Bias, Res,
                            M, N, K, m_pad,
                            tiles_t, tt_mul, tt_sh1, tt_sh2,
                            has_bias, has_res, act_code, pdl,
                            tiled_mma, sW_layout, sX_layout, sSX_layout, sD_layout,
                        ).launch(
                            grid=[grid_x, 1, 1],
                            block=[NUM_THREADS, 1, 1],
                            cluster=[CLUSTER_C, 1, 1],
                            smem=smem_bytes,
                            stream=stream,
                            use_pdl=True,
                            min_blocks_per_mp=1,
                        )
                    else:
                        self._kernel(
                            tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_d, gD_tma,
                            SW, Bias, Res,
                            M, N, K, m_pad,
                            tiles_t, tt_mul, tt_sh1, tt_sh2,
                            has_bias, has_res, act_code, pdl,
                            tiled_mma, sW_layout, sX_layout, sSX_layout, sD_layout,
                        ).launch(
                            grid=[grid_x, 1, 1],
                            block=[NUM_THREADS, 1, 1],
                            cluster=[CLUSTER_C, 1, 1],
                            smem=smem_bytes,
                            stream=stream,
                            use_pdl=False,
                            min_blocks_per_mp=1,
                        )
                else:
                    if pdl != cutlass.Int32(0):
                        self._kernel(
                            tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_d, gD_tma,
                            SW, Bias, Res,
                            M, N, K, m_pad,
                            tiles_t, tt_mul, tt_sh1, tt_sh2,
                            has_bias, has_res, act_code, pdl,
                            tiled_mma, sW_layout, sX_layout, sSX_layout, sD_layout,
                        ).launch(
                            grid=[grid_x, 1, 1],
                            block=[NUM_THREADS, 1, 1],
                            cluster=[CLUSTER_C, 1, 1],
                            smem=smem_bytes,
                            stream=stream,
                            use_pdl=True,
                        )
                    else:
                        self._kernel(
                            tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_d, gD_tma,
                            SW, Bias, Res,
                            M, N, K, m_pad,
                            tiles_t, tt_mul, tt_sh1, tt_sh2,
                            has_bias, has_res, act_code, pdl,
                            tiled_mma, sW_layout, sX_layout, sSX_layout, sD_layout,
                        ).launch(
                            grid=[grid_x, 1, 1],
                            block=[NUM_THREADS, 1, 1],
                            cluster=[CLUSTER_C, 1, 1],
                            smem=smem_bytes,
                            stream=stream,
                            use_pdl=False,
                        )
            else:
                if cutlass.const_expr(USE_MIN_CTA_1):
                    if pdl != cutlass.Int32(0):
                        self._kernel(
                            tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_d, gD_tma,
                            SW, Bias, Res,
                            M, N, K, m_pad,
                            tiles_t, tt_mul, tt_sh1, tt_sh2,
                            has_bias, has_res, act_code, pdl,
                            tiled_mma, sW_layout, sX_layout, sSX_layout, sD_layout,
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
                            tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_d, gD_tma,
                            SW, Bias, Res,
                            M, N, K, m_pad,
                            tiles_t, tt_mul, tt_sh1, tt_sh2,
                            has_bias, has_res, act_code, pdl,
                            tiled_mma, sW_layout, sX_layout, sSX_layout, sD_layout,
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
                            tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_d, gD_tma,
                            SW, Bias, Res,
                            M, N, K, m_pad,
                            tiles_t, tt_mul, tt_sh1, tt_sh2,
                            has_bias, has_res, act_code, pdl,
                            tiled_mma, sW_layout, sX_layout, sSX_layout, sD_layout,
                        ).launch(
                            grid=[grid_x, 1, 1],
                            block=[NUM_THREADS, 1, 1],
                            smem=smem_bytes,
                            stream=stream,
                            use_pdl=True,
                        )
                    else:
                        self._kernel(
                            tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_d, gD_tma,
                            SW, Bias, Res,
                            M, N, K, m_pad,
                            tiles_t, tt_mul, tt_sh1, tt_sh2,
                            has_bias, has_res, act_code, pdl,
                            tiled_mma, sW_layout, sX_layout, sSX_layout, sD_layout,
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
            tma_w: cute.CopyAtom, gW_tma: cute.Tensor,
            tma_x: cute.CopyAtom, gX_tma: cute.Tensor,
            tma_sx: cute.CopyAtom, gSX_tma: cute.Tensor,
            tma_d: cute.CopyAtom, gD_tma: cute.Tensor,
            SW: cute.Tensor,
            Bias: cute.Tensor,
            Res: cute.Tensor,
            M: cutlass.Int32,
            N: cutlass.Int32,
            K: cutlass.Int32,
            m_pad: cutlass.Int32,
            tiles_t: cutlass.Int32,
            tt_mul: cutlass.Int32,
            tt_sh1: cutlass.Int32,
            tt_sh2: cutlass.Int32,
            has_bias: cutlass.Int32,
            has_res: cutlass.Int32,
            act_code: cutlass.Int32,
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
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(cute.arch.warp_idx(), "min"))
            lane_idx = tidx & cutlass.Int32(31)

            @cute.struct
            class SharedStorage:
                sW: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                mailbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, MAILBOX_FLOATS], 128]
                sSW: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SW_FLOATS], 128]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SX_FLOATS], 128]
                mbar_pipe: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]
                mbar_mail: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, MAX_OWNED], 8]

            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sW = storage.sW.get_tensor(sW_layout.outer, swizzle=sW_layout.inner)
            sX = storage.sX.get_tensor(sX_layout.outer, swizzle=sX_layout.inner)
            sD = storage.sD.get_tensor(sD_layout)
            sSW = storage.sSW.get_tensor(cute.make_layout(SMEM_SW_FLOATS))
            sSX = storage.sSX.get_tensor(sSX_layout)
            sSX_base = smem_ptr_to_u32(storage.sSX.data_ptr())

            kb_total = K >> cutlass.Int32(7)
            rank = cute.arch.block_idx_in_cluster() if cutlass.const_expr(CLUSTER_C > 1) else cutlass.Int32(0)

            if warp_idx == cutlass.Int32(NUM_MATH_WARPS):
                cpasync.prefetch_descriptor(tma_w)
                cpasync.prefetch_descriptor(tma_x)
                cpasync.prefetch_descriptor(tma_sx)
                cpasync.prefetch_descriptor(tma_d)

            tma_tx_bytes = BLOCK_W * BK + BLOCK_T * BK + BLOCK_T * 4
            pipe = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_pipe.data_ptr(),
                num_stages=NUM_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, NUM_MATH_WARPS),
                tx_count=tma_tx_bytes,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                mcast_mode_mn=(1, 1),
                enable_multicast_signaling=False,
                defer_sync=True,
            )

            mail_bar_base = smem_ptr_to_u32(storage.mbar_mail.data_ptr())
            mail_data_base = smem_ptr_to_u32(storage.mailbox.data_ptr())
            if cutlass.const_expr(CLUSTER_C > 1):
                if tidx == cutlass.Int32(NUM_MATH_THREADS):
                    expect_bytes = cutlass.Int32((CLUSTER_C - 1) * FRAG_BYTES)
                    for j in cutlass.range_constexpr(MAX_OWNED):
                        mbar_u = mail_bar_base + cutlass.Uint32(j * 8)
                        mbar_init(mbar_u, cutlass.Int32(1))
                        if cutlass.Int32(j * CLUSTER_C) + rank < cutlass.Int32(NUM_MATH_WARPS):
                            mbar_arrive_expect_tx(mbar_u, expect_bytes)
                    cute.arch.fence_view_async_shared()
                    fence_mbar_init_cluster()

            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            if cutlass.const_expr(CLUSTER_C > 1):
                cute.arch.cluster_arrive_relaxed()

            if cutlass.const_expr(USE_PDL):
                if pdl != cutlass.Int32(0):
                    pdl_wait_fence()

            tiles_w = (N + cutlass.Int32(BLOCK_W - 1)) // cutlass.Int32(BLOCK_W)
            total_tiles = tiles_w * tiles_t

            if cutlass.const_expr(CLUSTER_C > 1):
                # Compile-time constant K-slice partition for S == CLUSTER_C
                base_k = kb_total // cutlass.Int32(CLUSTER_C)
                rem_k = kb_total - base_k * cutlass.Int32(CLUSTER_C)
                extra = cutlass.Int32(1) if rank < rem_k else cutlass.Int32(0)
                kb_begin = rank * base_k + (rank if rank < rem_k else rem_k)
                kb_count = base_k + extra
            else:
                kb_begin = cutlass.Int32(0)
                kb_count = kb_total

            if warp_idx >= cutlass.Int32(NUM_MATH_WARPS):
                # ---------------- PRODUCER WARP(GROUP) ----------------
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_decrease(PRODUCER_REGS)
                if warp_idx == cutlass.Int32(NUM_MATH_WARPS):
                    gW_tiled = cute.local_tile(gW_tma, (BLOCK_W, BK), (None, None))
                    gX_tiled = cute.local_tile(gX_tma, (BLOCK_T, BK), (None, None))
                    gSX_tiled = cute.local_tile(gSX_tma, (BLOCK_T, 1), (None, None))
                    tWsW, tWgW = cpasync.tma_partition(
                        tma_w, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sW, 0, 2), cute.group_modes(gW_tiled, 0, 2),
                    )
                    tXsX, tXgX = cpasync.tma_partition(
                        tma_x, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sX, 0, 2), cute.group_modes(gX_tiled, 0, 2),
                    )
                    tSXsSX, tSXgSX = cpasync.tma_partition(
                        tma_sx, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sSX, 0, 2), cute.group_modes(gSX_tiled, 0, 2),
                    )
                    prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, NUM_STAGES
                    )
                    if cutlass.const_expr(CLUSTER_C > 1):
                        tile_w = bidx // cutlass.Int32(CLUSTER_C)
                        tWgW_tile = tWgW[(None, tile_w, None)]
                        tXgX_tile = tXgX[(None, 0, None)]
                        tSXgSX_tile = tSXgSX[(None, 0, None)]
                        # The first two stages start empty. Issue their TMA copies
                        # directly, including the one-block case under split overrides.
                        for j in cutlass.range_constexpr(PRIME_STAGES):
                            if cutlass.Int32(j) < kb_count:
                                pipe.producer_acquire(prod_state, cutlass.Boolean(True))
                                mbar_ptr = pipe.producer_get_barrier(prod_state)
                                gk = kb_begin + cutlass.Int32(j)
                                cute.copy(tma_w, tWgW_tile[(None, gk)], tWsW[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_x, tXgX_tile[(None, gk)], tXsX[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_sx, tSXgSX_tile[(None, gk)], tSXsSX[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                pipe.producer_commit(prod_state)
                            prod_state.advance()
                        for kb in cutlass.range(cutlass.Int32(PRIME_STAGES), kb_count, unroll=4):
                            pipe.producer_acquire(prod_state)
                            mbar_ptr = pipe.producer_get_barrier(prod_state)
                            gk = kb_begin + kb
                            cute.copy(tma_w, tWgW_tile[(None, gk)], tWsW[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                            cute.copy(tma_x, tXgX_tile[(None, gk)], tXsX[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                            cute.copy(tma_sx, tSXgSX_tile[(None, gk)], tSXsSX[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                            pipe.producer_commit(prod_state)
                            prod_state.advance()
                    else:
                        tile_idx = bidx
                        while tile_idx < total_tiles:
                            tile_w, tile_t = fast_divmod_u32(tile_idx, tiles_t, tt_mul, tt_sh1, tt_sh2)
                            tWgW_tile = tWgW[(None, tile_w, None)]
                            tXgX_tile = tXgX[(None, tile_t, None)]
                            tSXgSX_tile = tSXgSX[(None, tile_t, None)]
                            for kb in cutlass.range(kb_count, unroll=4):
                                pipe.producer_acquire(prod_state)
                                mbar_ptr = pipe.producer_get_barrier(prod_state)
                                cute.copy(tma_w, tWgW_tile[(None, kb)], tWsW[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_x, tXgX_tile[(None, kb)], tXsX[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_sx, tSXgSX_tile[(None, kb)], tSXsSX[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                pipe.producer_commit(prod_state)
                                prod_state.advance()
                            tile_idx = tile_idx + gdimx
                        if bidx < total_tiles and total_tiles > gdimx:
                            pipe.producer_tail(prod_state)
                if cutlass.const_expr(CLUSTER_C > 1):
                    cute.arch.cluster_wait()
            else:
                # ---------------- MATH WARPGROUP(S) ----------------
                if cutlass.const_expr(USE_SETREG):
                    cute.arch.setmaxregister_increase(MATH_REGS)
                wg_u = cute.arch.make_warp_uniform(warp_idx >> cutlass.Int32(2))
                thr_mma_u = tiled_mma.get_slice(wg_u * cutlass.Int32(128))
                tCsW = thr_mma_u.partition_A(sW)
                tCsX = thr_mma_u.partition_B(sX)
                tCrW = tiled_mma.make_fragment_A(tCsW)
                tCrX = tiled_mma.make_fragment_B(tCsX)

                acc_shape = tiled_mma.partition_shape_C((BLOCK_W, BLOCK_T))
                acc0 = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                acc1 = cute.make_rmem_tensor(acc_shape, cutlass.Float32) if cutlass.const_expr(TWO_SETS) else acc0
                final_acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                r_sc = cute.make_rmem_tensor((QUADS * 2,), cutlass.Float32)

                wg_idx = tidx >> cutlass.Int32(7)
                w_in_wg = (tidx >> cutlass.Int32(5)) & cutlass.Int32(3)
                tok_base = cutlass.Int32(0) if cutlass.const_expr(WEIGHT_HALVES) else (wg_idx * cutlass.Int32(WG_T))
                tok_off = (lane_idx & cutlass.Int32(3)) * cutlass.Int32(2)
                num_k_sub = BK // 32

                math_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NUM_MATH_THREADS)
                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)
                release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)

                has_epi = has_bias | has_res | act_code
                bias_base = cutlass.Int64(Bias.iterator.toint()) if cutlass.const_expr(ENABLE_EPILOGUE) else cutlass.Int64(0)
                res_base = cutlass.Int64(Res.iterator.toint()) if cutlass.const_expr(ENABLE_EPILOGUE) else cutlass.Int64(0)

                gD_tiled = cute.local_tile(gD_tma, (WG_T, 16), (None, None))
                tDsD, tDgD = cpasync.tma_partition(
                    tma_d, cutlass.Int32(0), cute.make_layout(1),
                    cute.group_modes(sD, 0, 2), cute.group_modes(gD_tiled, 0, 2),
                )
                sD_base = smem_ptr_to_u32(storage.sD.data_ptr())
                tid_off = cutlass.Int32(0)
                if lane_idx < cutlass.Int32(8):
                    tid_off = lane_idx * cutlass.Int32(16)
                elif lane_idx < cutlass.Int32(16):
                    tid_off = (lane_idx - cutlass.Int32(8)) * cutlass.Int32(16) + cutlass.Int32(8)
                elif lane_idx < cutlass.Int32(24):
                    tid_off = (lane_idx - cutlass.Int32(8)) * cutlass.Int32(16)
                else:
                    tid_off = (lane_idx - cutlass.Int32(16)) * cutlass.Int32(16) + cutlass.Int32(8)
                lane_bytes = cutlass.Uint32(tid_off * cutlass.Int32(2))
                lane_bytes_x2 = cutlass.Uint32(
                    (((lane_idx & cutlass.Int32(7)) * cutlass.Int32(16)) + (((lane_idx >> cutlass.Int32(3)) & cutlass.Int32(1)) * cutlass.Int32(8)))
                    * cutlass.Int32(2)
                )

                n_iters_max = cutlass.Int32(1) if cutlass.const_expr(CLUSTER_C > 1) else total_tiles
                tile_iter = cutlass.Int32(0) if cutlass.const_expr(CLUSTER_C > 1) else bidx
                tile_step = cutlass.Int32(1) if cutlass.const_expr(CLUSTER_C > 1) else gdimx
                multi_wave_c1 = (CLUSTER_C == 1) and (total_tiles > gdimx)
                ring_wraps = (kb_count > cutlass.Int32(NUM_STAGES)) or multi_wave_c1
                # A split CTA processes a single tile. Only release stages the producer
                # will reuse. The last two ping-pong slots can never be reused.
                release_tail = cutlass.Boolean(False) if cutlass.const_expr(PRIME_RING) else ring_wraps

                while tile_iter < n_iters_max:
                    tile_w = cutlass.Int32(0)
                    tile_t = cutlass.Int32(0)
                    if cutlass.const_expr(CLUSTER_C > 1):
                        tile_w = bidx // cutlass.Int32(CLUSTER_C)
                        tile_t = cutlass.Int32(0)
                    else:
                        tile_w, tile_t = fast_divmod_u32(tile_iter, tiles_t, tt_mul, tt_sh1, tt_sh2)
                    row0 = tile_w * cutlass.Int32(BLOCK_W)
                    tok_tile0 = tile_t * cutlass.Int32(BLOCK_T)
                    sw_row_base = (row0 >> cutlass.Int32(7)) * kb_total

                    final_acc.fill(0.0)

                    # Prefetch bias (L1) & residual (L2) ahead of the K-loop on owner warp(s)
                    if cutlass.const_expr(ENABLE_EPILOGUE):
                        owner_pf = warp_idx % cutlass.Int32(CLUSTER_C) if cutlass.const_expr(CLUSTER_C > 1) else cutlass.Int32(0)
                        is_owner_pf = True if cutlass.const_expr(CLUSTER_C == 1) else (rank == owner_pf)
                        if has_epi != cutlass.Int32(0) and is_owner_pf:
                            w_strip0 = (
                                row0
                                + (wg_idx * cutlass.Int32(64) if cutlass.const_expr(WEIGHT_HALVES) else cutlass.Int32(0))
                                + w_in_wg * cutlass.Int32(16)
                            )
                            if has_bias != cutlass.Int32(0) and lane_idx == cutlass.Int32(0) and w_strip0 < N:
                                prefetch_l1(bias_base + (cutlass.Int64(w_strip0) << cutlass.Int64(1)))
                            if has_res != cutlass.Int32(0) and w_strip0 < N:
                                for lp in cutlass.range_constexpr((WG_T + 31) // 32):
                                    t_loc_pf = lane_idx + cutlass.Int32(lp * 32)
                                    if t_loc_pf < cutlass.Int32(WG_T):
                                        gt_pf = tok_tile0 + tok_base + t_loc_pf
                                        if gt_pf < M:
                                            prefetch_l2(res_base + ((cutlass.Int64(gt_pf) * cutlass.Int64(N) + cutlass.Int64(w_strip0)) << cutlass.Int64(1)))

                    if kb_count > cutlass.Int32(0):
                        sSW_base = smem_ptr_to_u32(storage.sSW.data_ptr())
                        sSX_tok_base = sSX_base + cutlass.Uint32((tok_base + tok_off) * cutlass.Int32(4))
                        use_smem_sw = kb_count <= cutlass.Int32(MAX_SLICE)
                        r_sw = cute.make_rmem_tensor((SW_PER_THR,), cutlass.Float32)
                        if use_smem_sw:
                            for j in cutlass.range_constexpr(SW_PER_THR):
                                idx_sw = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                r_sw[j] = SW[sw_row_base + kb_begin + idx_sw] if idx_sw < kb_count else cutlass.Float32(0.0)

                        if cutlass.const_expr(CLUSTER_C > 1):
                            # Split-K (C > 1): issue K-block 0 WGMMA BEFORE writing sSW + bar.sync 1
                            # while sSX arrives per-stage via TMA tma_sx.
                            pipe.consumer_wait(cons_state)
                            st0 = cute.arch.make_warp_uniform(cons_state.index)
                            warpgroup.fence()
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                cute.gemm(tiled_mma, acc0, tCrW[(None, None, k_sub, st0)], tCrX[(None, None, k_sub, st0)], acc0)
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                            warpgroup.commit_group()
                            cons_state.advance()

                            if use_smem_sw:
                                for j in cutlass.range_constexpr(SW_PER_THR):
                                    idx_sw = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                    if idx_sw < kb_count:
                                        sSW[idx_sw] = r_sw[j]
                                math_bar.arrive_and_wait()

                            if cutlass.const_expr(TWO_SETS):
                                kb = cutlass.Int32(0)
                                peek = cutlass.Boolean(False)
                                if cutlass.Int32(1) < kb_count:
                                    peek = pipe.consumer_try_wait(cons_state)
                                while kb + cutlass.Int32(2) < kb_count:
                                    # acc0 holds kb in flight -> issue kb+1 into acc1
                                    pipe.consumer_wait(cons_state, peek)
                                    st1 = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc1, tCrW[(None, None, k_sub, st1)], tCrX[(None, None, k_sub, st1)], acc1)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()

                                    rel_st0 = cute.arch.make_warp_uniform(release_state.index)
                                    p_sw = lds_f32(sSW_base + cutlass.Uint32(kb << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + kb_begin + kb]
                                    sx_b = sSX_tok_base + cutlass.Uint32(rel_st0 * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                    warpgroup.wait_group(1)
                                    if (kb + cutlass.Int32(NUM_STAGES) < kb_count if cutlass.const_expr(PRIME_RING) else ring_wraps):
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                    release_state.advance()
                                    peek = pipe.consumer_try_wait(cons_state)
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                        s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                        final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])

                                    # acc1 holds kb+1 in flight -> issue kb+2 into acc0
                                    pipe.consumer_wait(cons_state, peek)
                                    st2 = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc0, tCrW[(None, None, k_sub, st2)], tCrX[(None, None, k_sub, st2)], acc0)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    kb1 = kb + cutlass.Int32(1)
                                    rel_st1 = cute.arch.make_warp_uniform(release_state.index)
                                    p_sw = lds_f32(sSW_base + cutlass.Uint32(kb1 << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + kb_begin + kb1]
                                    sx_b = sSX_tok_base + cutlass.Uint32(rel_st1 * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                    warpgroup.wait_group(1)
                                    if (kb1 + cutlass.Int32(NUM_STAGES) < kb_count if cutlass.const_expr(PRIME_RING) else ring_wraps):
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                    release_state.advance()
                                    if kb + cutlass.Int32(3) < kb_count:
                                        peek = pipe.consumer_try_wait(cons_state)
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                        s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                        final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    kb = kb + cutlass.Int32(2)

                                # Epilogue of ping-pong: acc0 holds kb in flight (1 or 2 blocks left)
                                if kb + cutlass.Int32(1) < kb_count:
                                    pipe.consumer_wait(cons_state, peek)
                                    st_l = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc1, tCrW[(None, None, k_sub, st_l)], tCrX[(None, None, k_sub, st_l)], acc1)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()

                                    rel_st_a = cute.arch.make_warp_uniform(release_state.index)
                                    p_sw = lds_f32(sSW_base + cutlass.Uint32(kb << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + kb_begin + kb]
                                    sx_b = sSX_tok_base + cutlass.Uint32(rel_st_a * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                    warpgroup.wait_group(1)
                                    if release_tail:
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                    release_state.advance()
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                        s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                        final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])

                                    kb_last = kb + cutlass.Int32(1)
                                    rel_st_b = cute.arch.make_warp_uniform(release_state.index)
                                    p_sw = lds_f32(sSW_base + cutlass.Uint32(kb_last << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + kb_begin + kb_last]
                                    sx_b = sSX_tok_base + cutlass.Uint32(rel_st_b * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                    warpgroup.wait_group(0)
                                    if release_tail:
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                    release_state.advance()
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                        s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                        final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                else:
                                    rel_st_f = cute.arch.make_warp_uniform(release_state.index)
                                    p_sw = lds_f32(sSW_base + cutlass.Uint32(kb << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + kb_begin + kb]
                                    sx_b = sSX_tok_base + cutlass.Uint32(rel_st_f * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                    warpgroup.wait_group(0)
                                    if release_tail:
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                    release_state.advance()
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                        s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                        final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                            else:
                                # 1-set mainloop (WG_T > 96 weight-halves): kb=0 already in flight & sSW staged.
                                rel_st0 = cute.arch.make_warp_uniform(release_state.index)
                                p_sw = lds_f32(sSW_base) if use_smem_sw else SW[sw_row_base + kb_begin]
                                sx_b0 = sSX_tok_base + cutlass.Uint32(rel_st0 * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                for q in cutlass.range_constexpr(QUADS):
                                    r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b0 + cutlass.Uint32(q * 32))
                                warpgroup.wait_group(0)
                                if ring_wraps:
                                    fence_proxy_async_cta()
                                    sync_warp()
                                    pipe.consumer_release(release_state)
                                release_state.advance()
                                peek = cutlass.Boolean(False)
                                if cutlass.Int32(1) < kb_count:
                                    peek = pipe.consumer_try_wait(cons_state)
                                for q in cutlass.range_constexpr(QUADS):
                                    s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                    s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])

                                for kb in cutlass.range(cutlass.Int32(1), kb_count, unroll=1):
                                    pipe.consumer_wait(cons_state, peek)
                                    st = cons_state.index
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc0, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc0)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    rel_st = cute.arch.make_warp_uniform(release_state.index)
                                    p_sw = lds_f32(sSW_base + cutlass.Uint32(kb << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + kb_begin + kb]
                                    sx_b = sSX_tok_base + cutlass.Uint32(rel_st * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                    warpgroup.wait_group(0)
                                    if ring_wraps:
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                    release_state.advance()
                                    if kb + cutlass.Int32(1) < kb_count:
                                        peek = pipe.consumer_try_wait(cons_state)
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                        s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                        final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                        else:
                            # Persistent non-split-K (C == 1): sSX streamed per-stage via tma_sx;
                            # stage tiny 1-float/thread sSW and run 8->4->2->1 ping-pong (zero C7514 across multi-tile).
                            if use_smem_sw:
                                if tile_iter >= gdimx:
                                    math_bar.arrive_and_wait()
                                for j in cutlass.range_constexpr(SW_PER_THR):
                                    idx_sw = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                    if idx_sw < kb_count:
                                        sSW[idx_sw] = r_sw[j]
                                math_bar.arrive_and_wait()

                            kb_base = cutlass.Int32(0)
                            if cutlass.const_expr(K_CHUNK_BIG == 8):
                                while kb_base + cutlass.Int32(8) <= kb_count:
                                    peek = pipe.consumer_try_wait(cons_state)
                                    for c in cutlass.range_constexpr(8):
                                        acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                        acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                        pipe.consumer_wait(cons_state, peek)
                                        st = cons_state.index
                                        warpgroup.fence()
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                        for k_sub in cutlass.range_constexpr(num_k_sub):
                                            cute.gemm(tiled_mma, acc_cur, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_cur)
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                        warpgroup.commit_group()
                                        cons_state.advance()
                                        if cutlass.const_expr(c > 0):
                                            p_k = kb_base + cutlass.Int32(c - 1)
                                            rel_st = cute.arch.make_warp_uniform(release_state.index)
                                            p_sw = lds_f32(sSW_base + cutlass.Uint32(p_k << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + p_k]
                                            sx_b = sSX_tok_base + cutlass.Uint32(rel_st * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                            for q in cutlass.range_constexpr(QUADS):
                                                r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            warpgroup.wait_group(1)
                                            if ring_wraps:
                                                fence_proxy_async_cta()
                                                sync_warp()
                                                pipe.consumer_release(release_state)
                                            release_state.advance()
                                            if cutlass.const_expr(c < 7):
                                                peek = pipe.consumer_try_wait(cons_state)
                                            for q in cutlass.range_constexpr(QUADS):
                                                s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                                s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                                final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                                final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                                final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                                final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                        else:
                                            peek = pipe.consumer_try_wait(cons_state)
                                    p_k = kb_base + cutlass.Int32(7)
                                    rel_st = cute.arch.make_warp_uniform(release_state.index)
                                    p_sw = lds_f32(sSW_base + cutlass.Uint32(p_k << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + p_k]
                                    sx_b = sSX_tok_base + cutlass.Uint32(rel_st * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                    warpgroup.wait_group(0)
                                    if ring_wraps:
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                    release_state.advance()
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                        s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                        final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    kb_base = kb_base + cutlass.Int32(8)

                            while kb_base + cutlass.Int32(4) <= kb_count:
                                peek = pipe.consumer_try_wait(cons_state)
                                for c in cutlass.range_constexpr(4):
                                    acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                    acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                    pipe.consumer_wait(cons_state, peek)
                                    st = cons_state.index
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc_cur, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_cur)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    if cutlass.const_expr(c > 0):
                                        p_k = kb_base + cutlass.Int32(c - 1)
                                        rel_st = cute.arch.make_warp_uniform(release_state.index)
                                        p_sw = lds_f32(sSW_base + cutlass.Uint32(p_k << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + p_k]
                                        sx_b = sSX_tok_base + cutlass.Uint32(rel_st * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                        for q in cutlass.range_constexpr(QUADS):
                                            r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        warpgroup.wait_group(1)
                                        if ring_wraps:
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            pipe.consumer_release(release_state)
                                        release_state.advance()
                                        if cutlass.const_expr(c < 3):
                                            peek = pipe.consumer_try_wait(cons_state)
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                            s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                            final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc_prev[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc_prev[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    else:
                                        peek = pipe.consumer_try_wait(cons_state)
                                p_k = kb_base + cutlass.Int32(3)
                                rel_st = cute.arch.make_warp_uniform(release_state.index)
                                p_sw = lds_f32(sSW_base + cutlass.Uint32(p_k << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + p_k]
                                sx_b = sSX_tok_base + cutlass.Uint32(rel_st * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                for q in cutlass.range_constexpr(QUADS):
                                    r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                warpgroup.wait_group(0)
                                if ring_wraps:
                                    fence_proxy_async_cta()
                                    sync_warp()
                                    pipe.consumer_release(release_state)
                                release_state.advance()
                                for q in cutlass.range_constexpr(QUADS):
                                    s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                    s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                kb_base = kb_base + cutlass.Int32(4)

                            if kb_base + cutlass.Int32(2) <= kb_count:
                                peek = pipe.consumer_try_wait(cons_state)
                                pipe.consumer_wait(cons_state, peek)
                                st_c0 = cons_state.index
                                warpgroup.fence()
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc0, tCrW[(None, None, k_sub, st_c0)], tCrX[(None, None, k_sub, st_c0)], acc0)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                warpgroup.commit_group()
                                cons_state.advance()
                                peek = pipe.consumer_try_wait(cons_state)

                                pipe.consumer_wait(cons_state, peek)
                                st_c1 = cons_state.index
                                warpgroup.fence()
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc1, tCrW[(None, None, k_sub, st_c1)], tCrX[(None, None, k_sub, st_c1)], acc1)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                warpgroup.commit_group()
                                cons_state.advance()

                                rel_st_c0 = cute.arch.make_warp_uniform(release_state.index)
                                p_sw = lds_f32(sSW_base + cutlass.Uint32(kb_base << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + kb_base]
                                sx_b = sSX_tok_base + cutlass.Uint32(rel_st_c0 * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                for q in cutlass.range_constexpr(QUADS):
                                    r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                warpgroup.wait_group(1)
                                if ring_wraps:
                                    fence_proxy_async_cta()
                                    sync_warp()
                                    pipe.consumer_release(release_state)
                                release_state.advance()
                                for q in cutlass.range_constexpr(QUADS):
                                    s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                    s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])

                                p_k1 = kb_base + cutlass.Int32(1)
                                rel_st_c1 = cute.arch.make_warp_uniform(release_state.index)
                                p_sw = lds_f32(sSW_base + cutlass.Uint32(p_k1 << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + p_k1]
                                sx_b = sSX_tok_base + cutlass.Uint32(rel_st_c1 * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                for q in cutlass.range_constexpr(QUADS):
                                    r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                warpgroup.wait_group(0)
                                if ring_wraps:
                                    fence_proxy_async_cta()
                                    sync_warp()
                                    pipe.consumer_release(release_state)
                                release_state.advance()
                                for q in cutlass.range_constexpr(QUADS):
                                    s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                    s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                kb_base = kb_base + cutlass.Int32(2)

                            while kb_base < kb_count:
                                pipe.consumer_wait(cons_state)
                                st = cute.arch.make_warp_uniform(cons_state.index)
                                warpgroup.fence()
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                    cute.gemm(tiled_mma, acc0, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc0)
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                warpgroup.commit_group()
                                cons_state.advance()
                                rel_st = cute.arch.make_warp_uniform(release_state.index)
                                p_sw = lds_f32(sSW_base + cutlass.Uint32(kb_base << cutlass.Int32(2))) if use_smem_sw else SW[sw_row_base + kb_base]
                                sx_b = sSX_tok_base + cutlass.Uint32(rel_st * cutlass.Int32(SX_STAGE_STRIDE * 4))
                                for q in cutlass.range_constexpr(QUADS):
                                    r_sc[q * 2], r_sc[q * 2 + 1] = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                warpgroup.wait_group(0)
                                if ring_wraps:
                                    fence_proxy_async_cta()
                                    sync_warp()
                                    pipe.consumer_release(release_state)
                                release_state.advance()
                                for q in cutlass.range_constexpr(QUADS):
                                    s0 = mul_rn_f32(p_sw, r_sc[q * 2])
                                    s1 = mul_rn_f32(p_sw, r_sc[q * 2 + 1])
                                    final_acc[((0, 0, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = fma_rn_f32(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = fma_rn_f32(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                kb_base = kb_base + cutlass.Int32(1)

                    # ---------------- IN-CLUSTER DSMEM SPLIT-K REDUCTION (C > 1) ----------------
                    owner = warp_idx % cutlass.Int32(CLUSTER_C) if cutlass.const_expr(CLUSTER_C > 1) else cutlass.Int32(0)
                    local_slab = warp_idx // cutlass.Int32(CLUSTER_C) if cutlass.const_expr(CLUSTER_C > 1) else warp_idx
                    is_owner = True if cutlass.const_expr(CLUSTER_C == 1) else (rank == owner)

                    if cutlass.const_expr(CLUSTER_C > 1):
                        cute.arch.cluster_wait()
                        if rank != owner:
                            peer_slot = rank if rank < owner else (rank - cutlass.Int32(1))
                            slot_idx = local_slab * cutlass.Int32(CLUSTER_C - 1) + peer_slot
                            slot_off = cutlass.Uint32(slot_idx * cutlass.Int32(FRAG_BYTES))
                            rem_mbar = mapa_cluster_u32(
                                mail_bar_base + cutlass.Uint32(local_slab * cutlass.Int32(8)),
                                cutlass.Uint32(owner),
                            )
                            rem_slot = mapa_cluster_u32(mail_data_base + slot_off, cutlass.Uint32(owner))
                            for q in cutlass.range_constexpr(QUADS):
                                vec_off = cutlass.Uint32((q * 32) * 16) + cutlass.Uint32(lane_idx * cutlass.Int32(16))
                                st_async_dsmem_v4_f32(
                                    rem_slot + vec_off,
                                    final_acc[((0, 0, q), 0, 0)],
                                    final_acc[((1, 0, q), 0, 0)],
                                    final_acc[((0, 1, q), 0, 0)],
                                    final_acc[((1, 1, q), 0, 0)],
                                    rem_mbar,
                                )
                        else:
                            mbar_u = mail_bar_base + cutlass.Uint32(local_slab * cutlass.Int32(8))
                            mbar_wait_cluster(mbar_u, cutlass.Int32(0))
                            slab_mail_base = mail_data_base + cutlass.Uint32(
                                local_slab * cutlass.Int32((CLUSTER_C - 1) * FRAG_BYTES)
                            )
                            # Deterministic rank-order reduction (p_0 + p_1 + ... + p_{C-1})
                            # Unroll for TWO_SETS (low reg pressure); keep runtime loop for WG_T > 64.
                            for q in cutlass.range_constexpr(QUADS):
                                vec_off = cutlass.Uint32((q * 32) * 16) + cutlass.Uint32(lane_idx * cutlass.Int32(16))
                                s00 = f32_neg_zero()
                                s10 = f32_neg_zero()
                                s01 = f32_neg_zero()
                                s11 = f32_neg_zero()
                                if cutlass.const_expr(TWO_SETS):
                                    for r_i in cutlass.range_constexpr(CLUSTER_C):
                                        v00 = cutlass.Float32(0.0)
                                        v10 = cutlass.Float32(0.0)
                                        v01 = cutlass.Float32(0.0)
                                        v11 = cutlass.Float32(0.0)
                                        if rank == cutlass.Int32(r_i):
                                            v00 = final_acc[((0, 0, q), 0, 0)]
                                            v10 = final_acc[((1, 0, q), 0, 0)]
                                            v01 = final_acc[((0, 1, q), 0, 0)]
                                            v11 = final_acc[((1, 1, q), 0, 0)]
                                        else:
                                            p_slot = cutlass.Int32(r_i) if cutlass.Int32(r_i) < rank else cutlass.Int32(r_i - 1)
                                            addr = slab_mail_base + cutlass.Uint32(p_slot * cutlass.Int32(FRAG_BYTES)) + vec_off
                                            v00, v10, v01, v11 = lds_v4_f32(addr)
                                        s00 = add_rn_f32(s00, v00)
                                        s10 = add_rn_f32(s10, v10)
                                        s01 = add_rn_f32(s01, v01)
                                        s11 = add_rn_f32(s11, v11)
                                else:
                                    for r_i in cutlass.range(CLUSTER_C, unroll=1):
                                        v00 = cutlass.Float32(0.0)
                                        v10 = cutlass.Float32(0.0)
                                        v01 = cutlass.Float32(0.0)
                                        v11 = cutlass.Float32(0.0)
                                        if rank == r_i:
                                            v00 = final_acc[((0, 0, q), 0, 0)]
                                            v10 = final_acc[((1, 0, q), 0, 0)]
                                            v01 = final_acc[((0, 1, q), 0, 0)]
                                            v11 = final_acc[((1, 1, q), 0, 0)]
                                        else:
                                            p_slot = r_i if r_i < rank else (r_i - cutlass.Int32(1))
                                            addr = slab_mail_base + cutlass.Uint32(p_slot * cutlass.Int32(FRAG_BYTES)) + vec_off
                                            v00, v10, v01, v11 = lds_v4_f32(addr)
                                        s00 = add_rn_f32(s00, v00)
                                        s10 = add_rn_f32(s10, v10)
                                        s01 = add_rn_f32(s01, v01)
                                        s11 = add_rn_f32(s11, v11)
                                final_acc[((0, 0, q), 0, 0)] = s00
                                final_acc[((1, 0, q), 0, 0)] = s10
                                final_acc[((0, 1, q), 0, 0)] = s01
                                final_acc[((1, 1, q), 0, 0)] = s11

                    # ---------------- POST-REDUCTION EPILOGUE + STSM_T + TMA STORE ----------------
                    if is_owner:
                        if tile_iter >= gdimx:
                            if lane_idx == cutlass.Int32(0):
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                            sync_warp()

                        strip_base = sD_base + cutlass.Uint32(local_slab * cutlass.Int32(WG_T * 16 * 2))

                        if cutlass.const_expr(ENABLE_EPILOGUE):
                            if has_epi != cutlass.Int32(0):
                                wrow0 = (
                                    row0
                                    + (wg_idx * cutlass.Int32(64) if cutlass.const_expr(WEIGHT_HALVES) else cutlass.Int32(0))
                                    + w_in_wg * cutlass.Int32(16)
                                    + (lane_idx >> cutlass.Int32(2))
                                )
                                wrow1 = wrow0 + cutlass.Int32(8)
                                # Pass 1: Bias (only 2 scalars per thread!)
                                if has_bias != cutlass.Int32(0):
                                    b0_u16 = (
                                        ld_global_u16_coherent(bias_base + (cutlass.Int64(wrow0) << cutlass.Int64(1)))
                                        if wrow0 < N
                                        else cutlass.Uint16(0)
                                    )
                                    b1_u16 = (
                                        ld_global_u16_coherent(bias_base + (cutlass.Int64(wrow1) << cutlass.Int64(1)))
                                        if wrow1 < N
                                        else cutlass.Uint16(0)
                                    )
                                    bf0 = dense_bias_term_u16(b0_u16)
                                    bf1 = dense_bias_term_u16(b1_u16)
                                    for q in cutlass.range_constexpr(QUADS):
                                        final_acc[((0, 0, q), 0, 0)] = add_rn_f32(final_acc[((0, 0, q), 0, 0)], bf0)
                                        final_acc[((1, 0, q), 0, 0)] = add_rn_f32(final_acc[((1, 0, q), 0, 0)], bf0)
                                        final_acc[((0, 1, q), 0, 0)] = add_rn_f32(final_acc[((0, 1, q), 0, 0)], bf1)
                                        final_acc[((1, 1, q), 0, 0)] = add_rn_f32(final_acc[((1, 1, q), 0, 0)], bf1)

                                # Pass 2: GELU-erf (compact 4-wide via strip_base when QUADS > 2)
                                if act_code != cutlass.Int32(0):
                                    if cutlass.const_expr(QUADS <= 2):
                                        for q in cutlass.range_constexpr(QUADS):
                                            v0, v1, v2, v3 = dense_gelu_erf_f32_x4(
                                                final_acc[((0, 0, q), 0, 0)],
                                                final_acc[((1, 0, q), 0, 0)],
                                                final_acc[((0, 1, q), 0, 0)],
                                                final_acc[((1, 1, q), 0, 0)],
                                            )
                                            final_acc[((0, 0, q), 0, 0)] = v0
                                            final_acc[((1, 0, q), 0, 0)] = v1
                                            final_acc[((0, 1, q), 0, 0)] = v2
                                            final_acc[((1, 1, q), 0, 0)] = v3
                                    else:
                                        SW_CHUNK_Q = max(1, (WG_T * 32) // 512)
                                        SW_CHUNKS = (QUADS + SW_CHUNK_Q - 1) // SW_CHUNK_Q
                                        lane_off_b = cutlass.Uint32(lane_idx * cutlass.Int32(16))
                                        for c_rt in cutlass.range(cutlass.Int32(SW_CHUNKS), unroll=1):
                                            n_q_rt = cutlass.Int32(SW_CHUNK_Q)
                                            for c_k in cutlass.range_constexpr(SW_CHUNKS):
                                                q_st = c_k * SW_CHUNK_Q
                                                q_ed = min(QUADS, q_st + SW_CHUNK_Q)
                                                if c_rt == cutlass.Int32(c_k):
                                                    n_q_rt = cutlass.Int32(q_ed - q_st)
                                                    for ii in cutlass.range_constexpr(q_ed - q_st):
                                                        qa = q_st + ii
                                                        sts_v4_f32(
                                                            strip_base + lane_off_b + cutlass.Uint32(ii * 512),
                                                            final_acc[((0, 0, qa), 0, 0)],
                                                            final_acc[((1, 0, qa), 0, 0)],
                                                            final_acc[((0, 1, qa), 0, 0)],
                                                            final_acc[((1, 1, qa), 0, 0)],
                                                        )
                                            if cutlass.const_expr(CLUSTER_C == 1 and BLOCK_T == 48):
                                                for ii_rt in cutlass.range(n_q_rt * cutlass.Int32(4), unroll=1):
                                                    addr_q = (
                                                        strip_base
                                                        + lane_off_b
                                                        + cutlass.Uint32(ii_rt >> cutlass.Int32(2)) * cutlass.Uint32(512)
                                                        + cutlass.Uint32((ii_rt & cutlass.Int32(3)) << cutlass.Int32(2))
                                                    )
                                                    vv = lds_f32(addr_q)
                                                    vv = dense_gelu_erf_f32(vv)
                                                    sts_f32(addr_q, vv)
                                            else:
                                                for ii_rt in cutlass.range(n_q_rt, unroll=1):
                                                    addr_q = strip_base + lane_off_b + cutlass.Uint32(ii_rt) * cutlass.Uint32(512)
                                                    v0, v1, v2, v3 = lds_v4_f32(addr_q)
                                                    v0, v1, v2, v3 = dense_gelu_erf_f32_x4(v0, v1, v2, v3)
                                                    sts_v4_f32(addr_q, v0, v1, v2, v3)
                                            for c_k in cutlass.range_constexpr(SW_CHUNKS):
                                                q_st = c_k * SW_CHUNK_Q
                                                q_ed = min(QUADS, q_st + SW_CHUNK_Q)
                                                if c_rt == cutlass.Int32(c_k):
                                                    for ii in cutlass.range_constexpr(q_ed - q_st):
                                                        qa = q_st + ii
                                                        v0, v1, v2, v3 = lds_v4_f32(strip_base + lane_off_b + cutlass.Uint32(ii * 512))
                                                        final_acc[((0, 0, qa), 0, 0)] = v0
                                                        final_acc[((1, 0, qa), 0, 0)] = v1
                                                        final_acc[((0, 1, qa), 0, 0)] = v2
                                                        final_acc[((1, 1, qa), 0, 0)] = v3

                                # Pass 3: Residual (batched parallel LDG.U16 in flight)
                                if has_res != cutlass.Int32(0):
                                    tok_tile_base = tok_tile0 + tok_base + tok_off
                                    w0_ok = wrow0 < N
                                    w1_ok = wrow1 < N
                                    w0_off = cutlass.Int64(wrow0) << cutlass.Int64(1)
                                    w1_off = cutlass.Int64(wrow1) << cutlass.Int64(1)
                                    R_Q_STEP = 1 if (CLUSTER_C == 1 and BLOCK_T == 48) else 2
                                    for q0 in cutlass.range_constexpr(0, QUADS, R_Q_STEP):
                                        q_cnt = min(R_Q_STEP, QUADS - q0)
                                        r_u = cute.make_rmem_tensor((q_cnt * 4,), cutlass.Uint16)
                                        for k in cutlass.range_constexpr(q_cnt):
                                            t0 = tok_tile_base + cutlass.Int32((q0 + k) * 8)
                                            t1 = t0 + cutlass.Int32(1)
                                            t0_ok = t0 < M
                                            t1_ok = t1 < M
                                            row_t0 = res_base + (cutlass.Int64(t0) * cutlass.Int64(N) << cutlass.Int64(1))
                                            row_t1 = res_base + (cutlass.Int64(t1) * cutlass.Int64(N) << cutlass.Int64(1))
                                            r_u[k * 4 + 0] = ld_global_u16_coherent(row_t0 + w0_off) if (t0_ok and w0_ok) else cutlass.Uint16(0)
                                            r_u[k * 4 + 1] = ld_global_u16_coherent(row_t1 + w0_off) if (t1_ok and w0_ok) else cutlass.Uint16(0)
                                            r_u[k * 4 + 2] = ld_global_u16_coherent(row_t0 + w1_off) if (t0_ok and w1_ok) else cutlass.Uint16(0)
                                            r_u[k * 4 + 3] = ld_global_u16_coherent(row_t1 + w1_off) if (t1_ok and w1_ok) else cutlass.Uint16(0)
                                        for k in cutlass.range_constexpr(q_cnt):
                                            qa = q0 + k
                                            final_acc[((0, 0, qa), 0, 0)] = add_rn_f32(final_acc[((0, 0, qa), 0, 0)], bf16_u16_to_f32(r_u[k * 4 + 0]))
                                            final_acc[((1, 0, qa), 0, 0)] = add_rn_f32(final_acc[((1, 0, qa), 0, 0)], bf16_u16_to_f32(r_u[k * 4 + 1]))
                                            final_acc[((0, 1, qa), 0, 0)] = add_rn_f32(final_acc[((0, 1, qa), 0, 0)], bf16_u16_to_f32(r_u[k * 4 + 2]))
                                            final_acc[((1, 1, qa), 0, 0)] = add_rn_f32(final_acc[((1, 1, qa), 0, 0)], bf16_u16_to_f32(r_u[k * 4 + 3]))
                        for i in cutlass.range_constexpr(QUADS // 2):
                            q0 = i * 2
                            q1 = q0 + 1
                            r0 = f32x2_to_bf16x2(final_acc[((0, 0, q0), 0, 0)], final_acc[((1, 0, q0), 0, 0)])
                            r1 = f32x2_to_bf16x2(final_acc[((0, 1, q0), 0, 0)], final_acc[((1, 1, q0), 0, 0)])
                            r2 = f32x2_to_bf16x2(final_acc[((0, 0, q1), 0, 0)], final_acc[((1, 0, q1), 0, 0)])
                            r3 = f32x2_to_bf16x2(final_acc[((0, 1, q1), 0, 0)], final_acc[((1, 1, q1), 0, 0)])
                            stmatrix_x4_trans_b16(
                                strip_base + cutlass.Uint32(i * 16 * 16 * 2) + lane_bytes,
                                r0, r1, r2, r3,
                            )
                        if cutlass.const_expr(QUADS % 2 == 1):
                            ql = QUADS - 1
                            r0 = f32x2_to_bf16x2(final_acc[((0, 0, ql), 0, 0)], final_acc[((1, 0, ql), 0, 0)])
                            r1 = f32x2_to_bf16x2(final_acc[((0, 1, ql), 0, 0)], final_acc[((1, 1, ql), 0, 0)])
                            stmatrix_x2_trans_b16(
                                strip_base + cutlass.Uint32((QUADS // 2) * 16 * 16 * 2) + lane_bytes_x2,
                                r0, r1,
                            )
                        cute.arch.fence_view_async_shared()
                        sync_warp()
                        if lane_idx == cutlass.Int32(0):
                            d_row_tile = tile_t if cutlass.const_expr(WEIGHT_HALVES or NUM_MATH_WGS == 1) else (tile_t * cutlass.Int32(2) + wg_idx)
                            d_col_tile = (
                                tile_w * cutlass.Int32(8) + warp_idx
                                if cutlass.const_expr(WEIGHT_HALVES)
                                else (tile_w * cutlass.Int32(4) + w_in_wg)
                            )
                            cute.copy(tma_d, tDsD[(None, local_slab)], tDgD[(None, d_row_tile, d_col_tile)])
                            cute.arch.cp_async_bulk_commit_group()

                    tile_iter = tile_iter + tile_step

                is_exit_owner = True if cutlass.const_expr(CLUSTER_C == 1) else (rank == (warp_idx % cutlass.Int32(CLUSTER_C)))
                if is_exit_owner:
                    if lane_idx == cutlass.Int32(0):
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    sync_warp()

            if cutlass.const_expr(CLUSTER_C > 1):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()

    if CLUSTER_C == 1:
        cls_tag = f"dense_bsfp8_gemm_swapab_{BLOCK_W}x{BLOCK_T}_s{NUM_STAGES}{'' if ENABLE_EPILOGUE else '_noepi'}"
    elif NUM_MATH_WGS == 1:
        cls_tag = f"dense_bsfp8_gemm_swapab_splitk_t{BLOCK_T}_c{CLUSTER_C}_s{NUM_STAGES}{'' if ONE_CTA_PER_SM else '_2cta'}{'' if ENABLE_EPILOGUE else '_noepi'}"
    else:
        cls_tag = f"dense_bsfp8_gemm_swapab_splitk2_{'wh' if WEIGHT_HALVES else 'th'}_t{BLOCK_T}_c{CLUSTER_C}_s{NUM_STAGES}{'' if ENABLE_EPILOGUE else '_noepi'}"
    cls_tag = cls_tag + NAME_SUFFIX
    DenseBsFp8SwapAbSm90.__name__ = cls_tag
    DenseBsFp8SwapAbSm90.__qualname__ = cls_tag
    return DenseBsFp8SwapAbSm90()



# =============================================================================
# Family 3 (S2, H200 dense SwiGLU): Swap-AB dual-box gate/up GEMM, epilogue SiLU(gate) * up + 1x128 FP8 quantize
# with keel's V2-path numerics (spec ~/fso-work/opt/specs/S2-h200-fused-swiglu.md r3, section 2.5).
#
# Port of make_moe_contig_swapab_gateup_sm90 (kernels/sm90/moe_gemm.py; not imported, the MoE cubins stay the same)
# to dense addressing: W [2I, K] = gate rows [0, I) | up rows [I, 2I) (the chunked layout keel and fso use on
# sm_90), X [M, K] (TMA zero-fills rows >= M), SX the activation scales [K/128][m_pad] (M fastest; keel's activation
# format and quantize_1x128_contract's), no expert ids. Tile (n_blk, b_blk): 128 gate rows b_blk*128.. and the
# matching 128 up rows I + b_blk*128.. (two TMA boxes per stage) x BLOCK_N tokens n_blk*BLOCK_N..; 1 producer WG +
# 2 math WGs (64 weight rows each), two accumulator sets, promote mul_rn(SW, SX) + fma_rn as V2 dense (bitwise the
# same bf16 gate / up as dense_bsfp8_gemm_*: the FUSED=False "pair" variant writes them for the bit test).
# Fused epilogue (per element; bit-identical to "V2 dense GEMM -> bf16 gu -> keel's sm_90 SiLU kernel"):
#   g = RN_bf16(final_g), u = RN_bf16(final_u); h = RN_bf16(silu_form ? tanh form : exp form) (common.py silu_mul_keel_*;
#   the exp form's division and the quant divisions take the exhaustively verified fast path, div.rn.f32 outside it)
#   amax over the 128 columns of the I block (warp shuffle + 8 x BLOCK_N smem, max.f32), floor bf16(1e-10),
#   qs = div.rn(448, amax), dequant = div.rn(1, qs), e4m3 = cvt.rn.satfinite(mul.rn(h, qs)) -> 128B-swizzled smem ->
#   TMA store (rows >= M clipped); HS[b_blk][tok] = tok < M ? dequant : 0 for tok < m_pad, nothing beyond.
# PDL: every global read / write after griddepcontrol.wait; runtime `trigger` (pdl != 0 only): 0 = never trigger
# dependents, 1 = thread 0 right after the wait, 2 = the producer after issuing its last TMA load.
# =============================================================================

from .common import (  # noqa: E402
    fabs_f32,
    fmax_f32,
    fp8x2_from_floats,
    pdl_launch_dependents_fence,
    quant_scales_keel,
    shfl_bfly_f32,
    shfl_bfly_u32,
    silu_exp_fast_ok,
    silu_mul_keel_exp_f32,
    silu_mul_keel_exp_fast_f32,
    silu_mul_keel_tanh_f32,
    sts_u16,
    sts_v2_f32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)

_SWIGLU_FLOOR_BF16_BITS = 0x2EDC0000  # float32(bf16(1e-10)), keel bsfp8_amax_floor


@cute.jit
def _swiglu_dq_swizzle_128b_offset(row: cutlass.Int32, col: cutlass.Int32) -> cutlass.Uint32:
    """128B swizzle over [ROW, 128] fp8 (the layout of the sOut TMA store box)."""
    swz = ((col >> cutlass.Int32(4)) ^ (row & cutlass.Int32(7))) << cutlass.Int32(4)
    return cutlass.Uint32((row << cutlass.Int32(7)) | swz | (col & cutlass.Int32(15)))


def make_dense_bsfp8_swapab_swiglu_sm90(
    BLOCK_N: int = 16,
    NUM_STAGES: int = 5,
    FUSED: bool = True,
):
    """Factory for the sm_90a dense dual-box Swap-AB gate/up GEMM: fused SwiGLU + 1x128 FP8 (FUSED) or bf16 pair."""
    assert BLOCK_N in (16, 32)
    BM = 128
    BK = 128
    NUM_MATH_THREADS = 256
    NUM_THREADS = 384
    QUADS = BLOCK_N // 8
    PRODUCER_REGS = 40
    MATH_REGS = 232
    SFA_STAGE_STRIDE = 32
    _sOut_annot = cute.ComposedLayout if FUSED else cute.Layout

    class DenseBsFp8SwapAbSwiGluSm90:
        @cute.jit
        def __call__(
            self,
            W: cute.Tensor,            # [2I, K] fp8 (gate rows | up rows)
            X: cute.Tensor,            # [M, K] fp8
            SW: cute.Tensor,           # [(2I/128) * (K/128)] f32
            SX: cute.Tensor,           # [m_pad, K/128] f32 col-major (M fastest)
            OUT: cute.Tensor,          # fused: HQ [M, I] fp8 | pair: GU [M, 2I] bf16
            SD: cute.Tensor,           # fused: HS [(I/128) * m_pad] f32 | pair: dummy [1] f32
            M: cutlass.Int32,
            I_dim: cutlass.Int32,
            K: cutlass.Int32,
            m_pad: cutlass.Int32,
            grid_x: cutlass.Int32,
            silu_form: cutlass.Int32,
            trigger: cutlass.Int32,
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

            if cutlass.const_expr(FUSED):
                sOut_layout = cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BLOCK_N, BM, 1), stride=(BM, 1, BLOCK_N * BM))
                )
            else:
                sOut_layout = cute.make_layout((BLOCK_N, BM, 2), stride=(BM, 1, BLOCK_N * BM))
            tma_out, gOut_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), OUT, cute.select(sOut_layout, mode=[0, 1]), (BLOCK_N, BM),
                num_multicast=1,
            )
            tma_w, gW_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), W, cute.select(sW_layout, mode=[0, 1]), (BM, BK), num_multicast=1,
            )
            tma_x, gX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), X, cute.select(sX_layout, mode=[0, 1]), (BLOCK_N, BK),
                num_multicast=1,
            )
            tma_sx, gSX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), SX, cute.select(sSX_layout, mode=[0, 1]), (BLOCK_N, 1),
                num_multicast=1,
            )

            AMAX_F32 = (9 * BLOCK_N) if FUSED else 4  # fused: sAmax[8][BLOCK_N] + per-token qs[BLOCK_N]

            @cute.struct
            class SharedStorage:
                sOut: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float8E4M3FN if FUSED else cutlass.BFloat16,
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
            assert smem_bytes + 1024 <= 232448, f"dense SwapAB-SwiGLU SMEM {smem_bytes} > 232448"

            if pdl != cutlass.Int32(0):
                self._kernel(
                    tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_out, gOut_tma,
                    SW, SD, M, I_dim, K, m_pad, silu_form, trigger, w_cache_policy, pdl,
                    tiled_mma, sW_layout, sX_layout, sSX_layout, sOut_layout,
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
                    tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_out, gOut_tma,
                    SW, SD, M, I_dim, K, m_pad, silu_form, trigger, w_cache_policy, pdl,
                    tiled_mma, sW_layout, sX_layout, sSX_layout, sOut_layout,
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
            tma_w: cute.CopyAtom, gW_tma: cute.Tensor,
            tma_x: cute.CopyAtom, gX_tma: cute.Tensor,
            tma_sx: cute.CopyAtom, gSX_tma: cute.Tensor,
            tma_out: cute.CopyAtom, gOut_tma: cute.Tensor,
            SW: cute.Tensor,
            SD: cute.Tensor,
            M: cutlass.Int32,
            I_dim: cutlass.Int32,
            K: cutlass.Int32,
            m_pad: cutlass.Int32,
            silu_form: cutlass.Int32,
            trigger: cutlass.Int32,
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

            AMAX_F32 = (9 * BLOCK_N) if FUSED else 4  # fused: sAmax[8][BLOCK_N] + per-token qs[BLOCK_N]

            @cute.struct
            class SharedStorage:
                sOut: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float8E4M3FN if FUSED else cutlass.BFloat16,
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
            if cutlass.const_expr(FUSED):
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
            # trigger: bits 0-1 = PDL trigger position (0 none, 1 after the wait, 2 after the last TMA load); bit 2 =
            # W prefetch (the producer issues the static weight tiles of its first NUM_STAGES k-blocks before its
            # griddepcontrol.wait; X / SX, every output and every other warp stay after the wait).
            trig_pos = trigger & cutlass.Int32(3)
            w_pref = (trigger >> cutlass.Int32(2)) & cutlass.Int32(1)
            if pdl != cutlass.Int32(0):
                defer_wait = cutlass.Int32(0)
                if w_pref != cutlass.Int32(0):
                    if warp_idx == cutlass.Int32(8):
                        defer_wait = cutlass.Int32(1)
                if defer_wait == cutlass.Int32(0):
                    pdl_wait_fence()
                if trig_pos == cutlass.Int32(1):
                    if tidx == cutlass.Int32(0):
                        pdl_launch_dependents_fence()

            kb_total = K >> cutlass.Int32(7)
            n_blocks = I_dim >> cutlass.Int32(7)
            tiles_n = (M + cutlass.Int32(BLOCK_N - 1)) // cutlass.Int32(BLOCK_N)
            total_blocks = n_blocks * tiles_n

            if warp_idx >= cutlass.Int32(8):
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
                    # W prefetch (pdl != 0 and trigger bit 2): the first block's first n_pre stages get their
                    # barrier armed with the full tx count and the two weight tiles issued before the wait; their
                    # X / SX tiles follow after the wait (pre_state walks the same stages again).
                    n_pre = cutlass.Int32(0)
                    if pdl != cutlass.Int32(0):
                        if w_pref != cutlass.Int32(0):
                            if blk_idx < total_blocks:
                                n_pre = cutlass.min(kb_total, cutlass.Int32(NUM_STAGES))
                                p_n_blk = blk_idx // n_blocks
                                p_b_blk = blk_idx - p_n_blk * n_blocks
                                pWg_t = tWgg[(None, p_b_blk, None)]
                                pWu_t = tWug[(None, p_b_blk + n_blocks, None)]
                                for kb in cutlass.range(n_pre, unroll=1):
                                    pipe.producer_acquire(prod_state)
                                    mbar_ptr = pipe.producer_get_barrier(prod_state)
                                    st = prod_state.index
                                    cute.copy(tma_w, pWg_t[(None, kb)], tWgs[(None, st)], tma_bar_ptr=mbar_ptr, cache_policy=w_cache_policy)
                                    cute.copy(tma_w, pWu_t[(None, kb)], tWus[(None, st)], tma_bar_ptr=mbar_ptr, cache_policy=w_cache_policy)
                                    prod_state.advance()
                            pdl_wait_fence()
                    pre_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NUM_STAGES)
                    while blk_idx < total_blocks:
                        n_blk = blk_idx // n_blocks
                        b_blk = blk_idx - n_blk * n_blocks
                        tWg_t = tWgg[(None, b_blk, None)]
                        tWu_t = tWug[(None, b_blk + n_blocks, None)]
                        tXg_t = tXgX[(None, n_blk, None)]
                        tSXg_t = tSXg[(None, n_blk, None)]
                        for kb in cutlass.range(kb_total, unroll=4):
                            if kb < n_pre:
                                mbar_ptr = pipe.producer_get_barrier(pre_state)
                                st = pre_state.index
                                cute.copy(tma_x, tXg_t[(None, kb)], tXsX[(None, st)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_sx, tSXg_t[(None, kb)], tSXs[(None, st)], tma_bar_ptr=mbar_ptr)
                                pre_state.advance()
                            else:
                                pipe.producer_acquire(prod_state)
                                mbar_ptr = pipe.producer_get_barrier(prod_state)
                                st = prod_state.index
                                cute.copy(tma_w, tWg_t[(None, kb)], tWgs[(None, st)], tma_bar_ptr=mbar_ptr, cache_policy=w_cache_policy)
                                cute.copy(tma_w, tWu_t[(None, kb)], tWus[(None, st)], tma_bar_ptr=mbar_ptr, cache_policy=w_cache_policy)
                                cute.copy(tma_x, tXg_t[(None, kb)], tXsX[(None, st)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_sx, tSXg_t[(None, kb)], tSXs[(None, st)], tma_bar_ptr=mbar_ptr)
                                pipe.producer_commit(prod_state)
                                prod_state.advance()
                        n_pre = cutlass.Int32(0)
                        blk_idx = blk_idx + gdimx
                    if pdl != cutlass.Int32(0):
                        if trig_pos == cutlass.Int32(2):
                            pdl_launch_dependents_fence()
                    pipe.producer_tail(prod_state)
            else:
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

                if cutlass.const_expr(not FUSED):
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
                    floor_v = u32_as_float(cutlass.Uint32(_SWIGLU_FLOOR_BF16_BITS))

                UNROLL_K = 4
                blk_idx = bidx
                while blk_idx < total_blocks:
                    n_blk = blk_idx // n_blocks
                    b_blk = blk_idx - n_blk * n_blocks
                    n_global = n_blk * cutlass.Int32(BLOCK_N)
                    final_g.fill(0.0)
                    final_u.fill(0.0)
                    sw_g_base = b_blk * kb_total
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

                    if cutlass.const_expr(not FUSED):
                        # Debug "pair" variant: bf16 gate tile -> GU[:, b_blk*128..], up tile -> GU[:, I + b_blk*128..].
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
                        # h = RN_bf16(SiLU(g) * u) with keel's V2 numerics, g / u the RN_bf16 of the fp32 finals.
                        # Padded tokens (tok >= M: X rows zero-filled by TMA) get g = 1, u = 0 so they stay on the
                        # division fast path; their h is never stored (HQ clips rows >= M, HS writes 0 for them).
                        # Exp form: every element on the verified fast path first, then one exact (div.rn.f32) redo
                        # of the thread's elements when any g is outside the verified range (rare).
                        r_h0 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        r_h1 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        r_g0 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        r_g1 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        r_u0 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        r_u1 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        for q in cutlass.range_constexpr(QUADS):
                            t0 = n_global + cutlass.Int32(q * 8) + tok_lo
                            keep = cutlass.Uint32(0)
                            if t0 < M:
                                keep = keep | cutlass.Uint32(0x0000FFFF)
                            if (t0 + cutlass.Int32(1)) < M:
                                keep = keep | cutlass.Uint32(0xFFFF0000)
                            pad_g = cutlass.Uint32(0x3F803F80) & (keep ^ cutlass.Uint32(0xFFFFFFFF))
                            r_g0[q] = (f32x2_to_bf16x2(final_g[((0, 0, q), 0, 0)], final_g[((1, 0, q), 0, 0)]) & keep) | pad_g
                            r_g1[q] = (f32x2_to_bf16x2(final_g[((0, 1, q), 0, 0)], final_g[((1, 1, q), 0, 0)]) & keep) | pad_g
                            r_u0[q] = f32x2_to_bf16x2(final_u[((0, 0, q), 0, 0)], final_u[((1, 0, q), 0, 0)]) & keep
                            r_u1[q] = f32x2_to_bf16x2(final_u[((0, 1, q), 0, 0)], final_u[((1, 1, q), 0, 0)]) & keep
                        if silu_form == cutlass.Int32(0):
                            all_ok = cutlass.Int32(1)
                            for q in cutlass.range_constexpr(QUADS):
                                g00, g01 = unpack_bf16x2_to_f32_pair(r_g0[q])
                                g10, g11 = unpack_bf16x2_to_f32_pair(r_g1[q])
                                u00, u01 = unpack_bf16x2_to_f32_pair(r_u0[q])
                                u10, u11 = unpack_bf16x2_to_f32_pair(r_u1[q])
                                r_h0[q] = f32x2_to_bf16x2(silu_mul_keel_exp_fast_f32(g00, u00), silu_mul_keel_exp_fast_f32(g01, u01))
                                r_h1[q] = f32x2_to_bf16x2(silu_mul_keel_exp_fast_f32(g10, u10), silu_mul_keel_exp_fast_f32(g11, u11))
                                all_ok = all_ok & silu_exp_fast_ok(g00) & silu_exp_fast_ok(g01) & silu_exp_fast_ok(g10) & silu_exp_fast_ok(g11)
                            if all_ok == cutlass.Int32(0):
                                for q in cutlass.range_constexpr(QUADS):
                                    g00, g01 = unpack_bf16x2_to_f32_pair(r_g0[q])
                                    g10, g11 = unpack_bf16x2_to_f32_pair(r_g1[q])
                                    u00, u01 = unpack_bf16x2_to_f32_pair(r_u0[q])
                                    u10, u11 = unpack_bf16x2_to_f32_pair(r_u1[q])
                                    r_h0[q] = f32x2_to_bf16x2(silu_mul_keel_exp_f32(g00, u00), silu_mul_keel_exp_f32(g01, u01))
                                    r_h1[q] = f32x2_to_bf16x2(silu_mul_keel_exp_f32(g10, u10), silu_mul_keel_exp_f32(g11, u11))
                        else:
                            for q in cutlass.range_constexpr(QUADS):
                                g00, g01 = unpack_bf16x2_to_f32_pair(r_g0[q])
                                g10, g11 = unpack_bf16x2_to_f32_pair(r_g1[q])
                                u00, u01 = unpack_bf16x2_to_f32_pair(r_u0[q])
                                u10, u11 = unpack_bf16x2_to_f32_pair(r_u1[q])
                                r_h0[q] = f32x2_to_bf16x2(silu_mul_keel_tanh_f32(g00, u00), silu_mul_keel_tanh_f32(g01, u01))
                                r_h1[q] = f32x2_to_bf16x2(silu_mul_keel_tanh_f32(g10, u10), silu_mul_keel_tanh_f32(g11, u11))

                        r_ax0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                        r_ax1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                        for q in cutlass.range_constexpr(QUADS):
                            f00, f01 = unpack_bf16x2_to_f32_pair(r_h0[q])
                            f10, f11 = unpack_bf16x2_to_f32_pair(r_h1[q])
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

                        # One thread per token (tidx < BLOCK_N, warp 0): amax over the 8 math warps (max.f32, floor
                        # bf16(1e-10)), qs = div.rn(448, amax), dq = div.rn(1, qs) (quant_scales_keel: verified, no call),
                        # qs -> smem, HS[b_blk][tok] = tok < M ? dq : 0 for tok < m_pad (the buffer has
                        # m_pad rows). Each token's scales are computed once, not by every thread that holds the token.
                        qs_base = amax_base + cutlass.Uint32(8 * BLOCK_N * 4)
                        if tidx < cutlass.Int32(BLOCK_N):
                            col_b = cutlass.Uint32(tidx << cutlass.Int32(2))
                            m = lds_f32(amax_base + col_b)
                            for w_i in cutlass.range_constexpr(1, 8):
                                m = fmax_f32(m, lds_f32(amax_base + cutlass.Uint32(w_i * BLOCK_N * 4) + col_b))
                            am = fmax_f32(m, floor_v)
                            qs, dq = quant_scales_keel(am)
                            sts_f32(qs_base + col_b, qs)
                            tok = n_global + tidx
                            if tok < m_pad:
                                SD[cutlass.Int64(b_blk) * cutlass.Int64(m_pad) + cutlass.Int64(tok)] = (
                                    dq if tok < M else cutlass.Float32(0.0)
                                )
                        math_bar.arrive_and_wait()
                        r_qs0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                        r_qs1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                        tok_qs_b = qs_base + cutlass.Uint32(tok_lo << cutlass.Int32(2))
                        for q in cutlass.range_constexpr(QUADS):
                            qs0, qs1 = lds_v2_f32(tok_qs_b + cutlass.Uint32(q * 32))
                            r_qs0[q] = qs0
                            r_qs1[q] = qs1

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
                                    sOut_base + _swiglu_dq_swizzle_128b_offset(tok_q, col0_even + cutlass.Int32(s_c * 8)),
                                    cutlass.Uint16(pair16),
                                )

                        cute.arch.fence_view_async_shared()
                        math_bar.arrive_and_wait()
                        if tidx == cutlass.Int32(0):
                            cute.copy(tma_out, tDsD[(None, 0)], tDgD[(None, n_blk, b_blk)])
                            cute.arch.cp_async_bulk_commit_group()
                    blk_idx = blk_idx + gdimx

                if tidx == cutlass.Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                math_bar.arrive_and_wait()

    tag = f"dense_bsfp8_gemm_swapab_{'swiglu' if FUSED else 'pair'}_{BM}x{BLOCK_N}_s{NUM_STAGES}"
    DenseBsFp8SwapAbSwiGluSm90.__name__ = tag
    DenseBsFp8SwapAbSwiGluSm90.__qualname__ = tag
    return DenseBsFp8SwapAbSwiGluSm90()


# =============================================================================
# Lazy Canonical Name Dispatch for build/aot_build.py Workers
# =============================================================================

import re as _re

_RE_NORMAL = _re.compile(
    r"^dense_bsfp8_gemm_(\d+)x(\d+)_c(\d+)x(\d+)_s(\d+)(_2s)?(_noepi|_bgelu)?_sm90$"
)
_RE_SWAPAB_C1 = _re.compile(
    r"^dense_bsfp8_gemm_swapab_(\d+)x(\d+)_s(\d+)(_noepi)?(_sxtma)?_sm90$"
)
_RE_SPLITK1 = _re.compile(
    r"^dense_bsfp8_gemm_swapab_splitk_t(\d+)_c(\d+)_s(\d+)(_2cta)?(_noepi)?_sm90$"
)
_RE_SPLITK2 = _re.compile(
    r"^dense_bsfp8_gemm_swapab_splitk2_(th|wh)_t(\d+)_c(\d+)_s(\d+)(_noepi)?(_sxtma)?_sm90$"
)
_RE_SWAPAB_SWIGLU = _re.compile(
    r"^dense_bsfp8_gemm_swapab_(swiglu|pair)_128x(\d+)_s(\d+)_sm90$"
)


# Swap-AB kernels built from the per-stage SX TMA factory (cb8feed): kernels that are new in cb8feed (64x40), whose
# cb8feed stage count (th_t128_c{5,6}_s7) only fits with the small per-stage SX buffer, or that measured faster in
# the cb8feed design on H200 (th_t96_c3: wo / gdn_out_proj M=96, runs/perf/revert_sm90/OFFICIAL_SUMMARY.md). Host: _ops/dense/sm90.py passes
# these the 2D col-major SA view; build/manifest_sm90.py gives them the 2D fake argument.
_SXTMA_SWAPAB_NAMES = frozenset((
    "dense_bsfp8_gemm_swapab_64x40_s8_sm90",
    "dense_bsfp8_gemm_swapab_splitk2_th_t128_c5_s7_sm90",
    "dense_bsfp8_gemm_swapab_splitk2_th_t128_c6_s7_sm90",
    "dense_bsfp8_gemm_swapab_splitk2_th_t96_c3_s8_sm90",
))


def __getattr__(name: str):
    m = _RE_SWAPAB_SWIGLU.match(name)
    if m:
        return make_dense_bsfp8_swapab_swiglu_sm90(
            BLOCK_N=int(m.group(2)),
            NUM_STAGES=int(m.group(3)),
            FUSED=(m.group(1) == "swiglu"),
        )
    m = _RE_NORMAL.match(name)
    if m:
        return make_dense_bsfp8_gemm_sm90(
            BM=int(m.group(1)),
            BN=int(m.group(2)),
            CLUSTER_M=int(m.group(3)),
            CLUSTER_N=int(m.group(4)),
            NUM_STAGES=int(m.group(5)),
            TWO_SETS=(m.group(6) is not None),
            ENABLE_EPILOGUE=(m.group(7) != "_noepi"),
            BIAS_GELU_ONLY=(m.group(7) == "_bgelu"),
        )
    swapab_factory = make_dense_bsfp8_swapab_sxtma_sm90 if name in _SXTMA_SWAPAB_NAMES else make_dense_bsfp8_swapab_sm90
    if name.endswith("_sxtma_sm90"):
        # large-K twin of a restored kernel: same tile, cb8feed per-stage SX TMA design, distinct symbol name
        def swapab_factory(**kw):
            return make_dense_bsfp8_swapab_sxtma_sm90(NAME_SUFFIX="_sxtma", **kw)
    m = _RE_SWAPAB_C1.match(name)
    if m:
        bw = int(m.group(1))
        return swapab_factory(
            BLOCK_T=int(m.group(2)),
            NUM_MATH_WGS=2 if bw == 128 else 1,
            CLUSTER_C=1,
            NUM_STAGES=int(m.group(3)),
            WEIGHT_HALVES=(bw == 128),
            ONE_CTA_PER_SM=False,
            ENABLE_EPILOGUE=(m.group(4) is None),
        )
    m = _RE_SPLITK1.match(name)
    if m:
        return swapab_factory(
            BLOCK_T=int(m.group(1)),
            NUM_MATH_WGS=1,
            CLUSTER_C=int(m.group(2)),
            NUM_STAGES=int(m.group(3)),
            WEIGHT_HALVES=False,
            ONE_CTA_PER_SM=(m.group(4) is None),
            ENABLE_EPILOGUE=(m.group(5) is None),
        )
    m = _RE_SPLITK2.match(name)
    if m:
        return swapab_factory(
            BLOCK_T=int(m.group(2)),
            NUM_MATH_WGS=2,
            CLUSTER_C=int(m.group(3)),
            NUM_STAGES=int(m.group(4)),
            WEIGHT_HALVES=(m.group(1) == "wh"),
            ONE_CTA_PER_SM=True,
            ENABLE_EPILOGUE=(m.group(5) is None),
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
