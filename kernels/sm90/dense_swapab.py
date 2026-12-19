"""Hopper (sm_90a) Dense Family 2a: Swap-AB persistent & in-cluster DSMEM Split-K WGMMA GEMM.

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
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.utils import LayoutEnum, SmemAllocator, hopper_helpers as hh
from .common import (
    add_rn_f32,
    bf16_u16_to_f32,
    dense_bias_term_u16,
    dense_gelu_erf_f32,
    dense_gelu_erf_f32_x4,
    f32_neg_zero,
    f32x2_to_bf16x2,
    fast_divmod_u32,
    fence_mbar_init_cluster,
    fence_proxy_async_cta,
    fma_rn_f32,
    ld_global_u16_coherent,
    lds_f32,
    lds_v2_f32,
    lds_v4_f32,
    lds_v4_u32,
    mapa_cluster_u32,
    mbar_arrive_expect_tx,
    mbar_init,
    mul_rn_f32,
    pdl_wait_fence,
    prefetch_l1,
    prefetch_l2,
    smem_ptr_to_u32,
    st_async_dsmem_v4_f32,
    stg128_v4_u32,
    stmatrix_x2_trans_b16,
    stmatrix_x4_trans_b16,
    sts_f32,
    sts_v4_f32,
    sync_warp,
)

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
