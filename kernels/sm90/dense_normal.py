"""Hopper (sm_90a) Dense Family 1: Normal persistent warp-specialized WGMMA GEMM.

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
    add_rn_f32,
    bf16_u16_to_f32,
    dense_bias_term_u16,
    dense_gelu_erf_f32,
    dense_gelu_erf_f32_x4,
    fast_divmod_u32,
    fence_proxy_async_cta,
    fma_rn_f32,
    keep_live_u32,
    ld_global_u32_coherent,
    lds_f32,
    lds_v4_f32,
    load_bf16_pair_coherent,
    mul_rn_f32,
    pdl_wait_fence,
    prefetch_l1,
    prefetch_l2,
    smem_ptr_to_u32,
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
