"""SM120 wave-matched small/mid-M WS-TMA Block-FP8 GEMM tiles."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from kernels.common.epilogue import (
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    ldmatrix_x4,
    lds32,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_arrive_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    stg128_u32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2, mma_m16n8k32_mxf8_f32
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue_gated
from .dense_bsfp8_base import (
    _THREADS_WS3,
    _THREADS_WS5,
    _THREADS_WS9,
)
from .dense_bsfp8_streamk_128 import (
    _bsfp8_mma_row4_128,
    _bsfp8_store_splitk_partials_bf16_32cols_mi,
    _bsfp8_transpose_4x4_bf16x2_u32,
)
from .dense_bsfp8_round6 import _bsfp8_compute_stage_128x64_bk128

# 6. Wave-Matched Small/Mid-M & 256x128 WS-TMA BSFP8 Kernels (Pure CuTe-DSL AOT)
# =============================================================================

@cute.jit
def _bsfp8_mma_row4_1d(
    acc: cute.Tensor,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    b1_1: cutlass.Uint32,
    b2_0: cutlass.Uint32,
    b2_1: cutlass.Uint32,
    b3_0: cutlass.Uint32,
    b3_1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, 0, 0,
    )
    acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, 0, 0,
    )
    acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[2, 0], acc[2, 1], acc[2, 2], acc[2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, 0, 0,
    )
    acc[2, 0], acc[2, 1], acc[2, 2], acc[2, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[3, 0], acc[3, 1], acc[3, 2], acc[3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, 0, 0,
    )
    acc[3, 0], acc[3, 1], acc[3, 2], acc[3, 3] = r0, r1, r2, r3


@cute.jit
def _bsfp8_mma_row4_nbase(
    acc: cute.Tensor,
    mi: cutlass.Constexpr[int],
    n_base: cutlass.Constexpr[int],
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    b1_1: cutlass.Uint32,
    b2_0: cutlass.Uint32,
    b2_1: cutlass.Uint32,
    b3_0: cutlass.Uint32,
    b3_1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base, 0], acc[mi, n_base, 1], acc[mi, n_base, 2], acc[mi, n_base, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, 0, 0,
    )
    acc[mi, n_base, 0], acc[mi, n_base, 1], acc[mi, n_base, 2], acc[mi, n_base, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1], acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, 0, 0,
    )
    acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1], acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1], acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, 0, 0,
    )
    acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1], acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1], acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, 0, 0,
    )
    acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1], acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3] = r0, r1, r2, r3


@cute.jit
def _bsfp8_compute_stage_16x64_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """16 QMMA.SF.16832/warp over Swizzle<3,4,3> BK=128 stage (MI=1); early mbar_empty!"""
    a0, a1, a2, a3 = ldmatrix_x4(stage_base + ldA_off0)
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        _bsfp8_mma_row4_1d(
            acc, a0, a1, a2, a3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa0, sfb0, sfb1, sfb2, sfb3,
        )
        a0, a1, a2, a3 = ldmatrix_x4(stage_base + ldA_nxt)
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _bsfp8_mma_row4_1d(
        acc, a0, a1, a2, a3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa0, sfb0, sfb1, sfb2, sfb3,
    )


@cute.jit
def _bsfp8_compute_stage_96x128_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfa2: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """48 QMMA.SF.16832/warp over Swizzle<3,4,3> 96x128x128 stage (MI=3); early mbar_empty!"""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        if cutlass.const_expr(k32 == 0):
            ldA_k = ldA_off0
        else:
            ldA_k = ldA_off0 ^ cutlass.Uint32(k32 * 32)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa0, sfb0, sfb1, sfb2, sfb3)
        a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(4096))

        _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa1, sfb0, sfb1, sfb2, sfb3)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 0, 0], acc[2, 0, 1], acc[2, 0, 2], acc[2, 0, 3],
            a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, sfa2, sfb0, 0, 0,
        )
        acc[2, 0, 0], acc[2, 0, 1], acc[2, 0, 2], acc[2, 0, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 1, 0], acc[2, 1, 1], acc[2, 1, 2], acc[2, 1, 3],
            a2_0, a2_1, a2_2, a2_3, b1_0, b1_1, sfa2, sfb1, 0, 0,
        )
        acc[2, 1, 0], acc[2, 1, 1], acc[2, 1, 2], acc[2, 1, 3] = r0, r1, r2, r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 2, 0], acc[2, 2, 1], acc[2, 2, 2], acc[2, 2, 3],
            a2_0, a2_1, a2_2, a2_3, b2_0, b2_1, sfa2, sfb2, 0, 0,
        )
        acc[2, 2, 0], acc[2, 2, 1], acc[2, 2, 2], acc[2, 2, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 3, 0], acc[2, 3, 1], acc[2, 3, 2], acc[2, 3, 3],
            a2_0, a2_1, a2_2, a2_3, b3_0, b3_1, sfa2, sfb3, 0, 0,
        )
        acc[2, 3, 0], acc[2, 3, 1], acc[2, 3, 2], acc[2, 3, 3] = r0, r1, r2, r3
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa0, sfb0, sfb1, sfb2, sfb3)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa1, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_128(acc, 2, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa2, sfb0, sfb1, sfb2, sfb3)


@cute.jit
def _bsfp8_epilogue_reg_bf16_mi(
    acc: cute.Tensor,
    MI: cutlass.Constexpr[int],
    n_base: cutlass.Constexpr[int],
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    if m_base < M:
        lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
        n64 = cutlass.Int64(N)
        for mi in cutlass.range_constexpr(MI):
            if m_base + cutlass.Int32(mi * 16) < M:
                rA = m_base + cutlass.Int32(mi * 16) + group
                rB = rA + cutlass.Int32(8)
                o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
                    f32x2_to_bf16x2(acc[mi, n_base, 0], acc[mi, n_base, 1]),
                    f32x2_to_bf16x2(acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1]),
                    f32x2_to_bf16x2(acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1]),
                    f32x2_to_bf16x2(acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1]),
                    tid,
                )
                if rA < M:
                    offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                    stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
                o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
                    f32x2_to_bf16x2(acc[mi, n_base, 2], acc[mi, n_base, 3]),
                    f32x2_to_bf16x2(acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3]),
                    f32x2_to_bf16x2(acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3]),
                    f32x2_to_bf16x2(acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3]),
                    tid,
                )
                if rB < M:
                    offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                    stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _bsfp8_epilogue_reg_bf16_1d(
    acc: cute.Tensor,
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    if m_base < M:
        lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
        n64 = cutlass.Int64(N)
        rA = m_base + group
        rB = rA + cutlass.Int32(8)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[0, 0], acc[0, 1]),
            f32x2_to_bf16x2(acc[1, 0], acc[1, 1]),
            f32x2_to_bf16x2(acc[2, 0], acc[2, 1]),
            f32x2_to_bf16x2(acc[3, 0], acc[3, 1]),
            tid,
        )
        if rA < M:
            offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[0, 2], acc[0, 3]),
            f32x2_to_bf16x2(acc[1, 2], acc[1, 3]),
            f32x2_to_bf16x2(acc[2, 2], acc[2, 3]),
            f32x2_to_bf16x2(acc[3, 2], acc[3, 3]),
            tid,
        )
        if rB < M:
            offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _bsfp8_store_splitk_partials_bf16_1d(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    slice_base: cutlass.Int64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    if m_base < M:
        lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
        n64 = cutlass.Int64(N)
        rA = m_base + group
        rB = rA + cutlass.Int32(8)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[0, 0], acc[0, 1]),
            f32x2_to_bf16x2(acc[1, 0], acc[1, 1]),
            f32x2_to_bf16x2(acc[2, 0], acc[2, 1]),
            f32x2_to_bf16x2(acc[3, 0], acc[3, 1]),
            tid,
        )
        if rA < M:
            offA = (slice_base + cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gP_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[0, 2], acc[0, 3]),
            f32x2_to_bf16x2(acc[1, 2], acc[1, 3]),
            f32x2_to_bf16x2(acc[2, 2], acc[2, 3]),
            f32x2_to_bf16x2(acc[3, 2], acc[3, 3]),
            tid,
        )
        if rB < M:
            offB = (slice_base + cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gP_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _bsfp8_prod_step(
    tma_a, tAgA, tAsA,
    tma_b, tBgB, tBsB,
    sf_a: cutlass.Uint32, sf_b: cutlass.Uint32,
    gSA_base: cutlass.Uint64, gSB_base: cutlass.Uint64,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    sa_bytes: cutlass.Uint32, sb_bytes: cutlass.Constexpr[int],
    tx_bytes: cutlass.Uint32,
    mbar_full_ptr, mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32, empty_parity: cutlass.Int32,
    kb: cutlass.Int32,
):
    kp_sc = cutlass.Int64(kb >> cutlass.Int32(2))
    gSA_p = gSA_base + cutlass.Uint64((kp_sc * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
    gSB_p = gSB_base + cutlass.Uint64((kp_sc * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
    mbarrier_wait_u32(mbar_empty, empty_parity)
    mbarrier_arrive_expect_tx_u32(mbar_full, tx_bytes)
    cute.copy(tma_a, tAgA[(None, kb)], tAsA, tma_bar_ptr=mbar_full_ptr)
    cute.copy(tma_b, tBgB[(None, kb)], tBsB, tma_bar_ptr=mbar_full_ptr)
    cp_async_bulk_1d(sf_a, gSA_p, sa_bytes, mbar_full)
    cp_async_bulk_1d(sf_b, gSB_p, cutlass.Uint32(sb_bytes), mbar_full)


@cute.jit
def _bsfp8_cons_mi1_step(
    st_base: cutlass.Uint32,
    sf_a: cutlass.Uint32,
    sf_b: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    full_parity: cutlass.Int32,
    kb: cutlass.Int32,
    acc: cute.Tensor,
):
    mbarrier_wait_u32(mbar_full, full_parity)
    sh = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
    sfa0 = lds32(sf_a) >> sh
    sfb0 = lds32(sf_b) >> sh
    sfb1 = lds32(sf_b + cutlass.Uint32(32)) >> sh
    sfb2 = lds32(sf_b + cutlass.Uint32(64)) >> sh
    sfb3 = lds32(sf_b + cutlass.Uint32(96)) >> sh
    _bsfp8_compute_stage_16x64_bk128(st_base, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty, acc)


@cute.jit
def _bsfp8_cons_mi2_step(
    st_base: cutlass.Uint32,
    sf_a: cutlass.Uint32,
    sf_b: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    full_parity: cutlass.Int32,
    kb: cutlass.Int32,
    acc: cute.Tensor,
):
    mbarrier_wait_u32(mbar_full, full_parity)
    sh = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
    sfa0 = lds32(sf_a) >> sh
    sfa1 = lds32(sf_a + cutlass.Uint32(64)) >> sh
    sfb0 = lds32(sf_b) >> sh
    sfb1 = lds32(sf_b + cutlass.Uint32(32)) >> sh
    sfb2 = lds32(sf_b + cutlass.Uint32(64)) >> sh
    sfb3 = lds32(sf_b + cutlass.Uint32(96)) >> sh
    _bsfp8_compute_stage_128x64_bk128(st_base, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty, acc)


@cute.jit
def _bsfp8_cons_mi3_step(
    st_base: cutlass.Uint32,
    sf_a: cutlass.Uint32,
    sf_b: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    full_parity: cutlass.Int32,
    kb: cutlass.Int32,
    acc: cute.Tensor,
):
    mbarrier_wait_u32(mbar_full, full_parity)
    sh = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
    sfa0 = lds32(sf_a) >> sh
    sfa1 = lds32(sf_a + cutlass.Uint32(64)) >> sh
    sfa2 = lds32(sf_a + cutlass.Uint32(128)) >> sh
    sfb0 = lds32(sf_b) >> sh
    sfb1 = lds32(sf_b + cutlass.Uint32(32)) >> sh
    sfb2 = lds32(sf_b + cutlass.Uint32(64)) >> sh
    sfb3 = lds32(sf_b + cutlass.Uint32(96)) >> sh
    _bsfp8_compute_stage_96x128_bk128(st_base, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty, acc)


@cute.jit
def _bsfp8_run_2stage_body(
    tma_a, mA_tma, tma_b, mB_tma,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    WM_SHIFT: cutlass.Constexpr[int], WN_SHIFT: cutlass.Constexpr[int],
    MI: cutlass.Constexpr[int],
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    kb_start: cutlass.Int32, kb_end: cutlass.Int32,
    tidx: cutlass.Int32, pdl: cutlass.Int32,
):
    """Shared 2-stage Swizzle<3,4,3> BK=128 WS-TMA producer/consumer body for (96x128, 128x64, 64x64)."""
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BM, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BN, 128), stride=(128, 1)))
    ab_stage_bytes = (BM + BN) * 128
    sa_cap = ((BM * 4 + 127) // 128) * 128
    sb_bytes = BN * 4
    sf_step = ((sa_cap + sb_bytes + 127) // 128) * 128
    wn_mask = (1 << WN_SHIFT) - 1
    n_math_warps = (1 << WM_SHIFT) * (1 << WN_SHIFT)

    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2 * sf_step,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(2 * ab_stage_bytes)
    mb_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f0, mbar_f1 = mb_base, mb_base + cutlass.Uint32(8)
    mbar_e0, mbar_e1 = mb_base + cutlass.Uint32(16), mb_base + cutlass.Uint32(24)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(n_math_warps * 32))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(n_math_warps * 32))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    acc = cute.make_rmem_tensor(cute.make_layout((MI, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    if warp_id == cutlass.Int32(n_math_warps):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (BM, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (BN, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(BM), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(ab_stage_bytes + sb_bytes) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            it = s_mbar.iterator

            empty_parity = cutlass.Int32(1)
            kb = kb_start
            while kb + cutlass.Int32(1) < kb_end:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
                _bsfp8_prod_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(sf_step), sf_base + cutlass.Uint32(sf_step + sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it + 1, mbar_f1, mbar_e1, empty_parity, kb + cutlass.Int32(1))
                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(2)
            if kb < kb_end:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
    else:
        warp_m = warp_id >> cutlass.Int32(WN_SHIFT)
        warp_n = warp_id & cutlass.Int32(wn_mask)
        m_w_base = warp_m * cutlass.Int32(16 * MI)
        n_w_base = warp_n << cutlass.Int32(5)
        group = lane >> cutlass.Int32(2)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a = sf_base + cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b = sf_base + cutlass.Uint32(sa_cap + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32((BM * 128) + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        full_parity = cutlass.Int32(0)
        kb = kb_start
        while kb + cutlass.Int32(1) < kb_end:
            if cutlass.const_expr(MI == 3):
                _bsfp8_cons_mi3_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
                _bsfp8_cons_mi3_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb + cutlass.Int32(1), acc)
            else:
                _bsfp8_cons_mi2_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
                _bsfp8_cons_mi2_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb + cutlass.Int32(1), acc)
            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(2)
        if kb < kb_end:
            if cutlass.const_expr(MI == 3):
                _bsfp8_cons_mi3_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
            else:
                _bsfp8_cons_mi2_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
    return acc


@cute.jit
def _bsfp8_run_3stage_body(
    tma_a, mA_tma, tma_b, mB_tma,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    WARPS_M: cutlass.Constexpr[int], WN_SHIFT: cutlass.Constexpr[int],
    MI: cutlass.Constexpr[int],
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    kb_start: cutlass.Int32, kb_end: cutlass.Int32,
    tidx: cutlass.Int32, pdl: cutlass.Int32,
    acc: cute.Tensor,
):
    """Shared 3-stage Swizzle<3,4,3> BK=128 WS-TMA producer/consumer body for (64x128, 32x128, 16x128, 32x64)."""
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BM, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BN, 128), stride=(128, 1)))
    ab_stage_bytes = (BM + BN) * 128
    sa_cap = ((BM * 4 + 127) // 128) * 128
    sb_bytes = BN * 4
    sf_step = ((sa_cap + sb_bytes + 127) // 128) * 128
    wn_mask = (1 << WN_SHIFT) - 1
    n_math_warps = WARPS_M * (1 << WN_SHIFT)

    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((3 * sf_step,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((6,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(3 * ab_stage_bytes)
    mb_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f0, mbar_f1, mbar_f2 = mb_base, mb_base + cutlass.Uint32(8), mb_base + cutlass.Uint32(16)
    mbar_e0, mbar_e1, mbar_e2 = mb_base + cutlass.Uint32(24), mb_base + cutlass.Uint32(32), mb_base + cutlass.Uint32(40)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(n_math_warps * 32))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(n_math_warps * 32))
        mbarrier_init_u32(mbar_e2, cutlass.Int32(n_math_warps * 32))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(n_math_warps):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (BM, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (BN, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(BM), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(ab_stage_bytes + sb_bytes) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            it = s_mbar.iterator

            empty_parity = cutlass.Int32(1)
            kb = kb_start
            while kb + cutlass.Int32(2) < kb_end:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
                _bsfp8_prod_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(sf_step), sf_base + cutlass.Uint32(sf_step + sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it + 1, mbar_f1, mbar_e1, empty_parity, kb + cutlass.Int32(1))
                _bsfp8_prod_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(2 * sf_step), sf_base + cutlass.Uint32(2 * sf_step + sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it + 2, mbar_f2, mbar_e2, empty_parity, kb + cutlass.Int32(2))
                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(3)
            if kb < kb_end:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
                kb = kb + cutlass.Int32(1)
            if kb < kb_end:
                _bsfp8_prod_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(sf_step), sf_base + cutlass.Uint32(sf_step + sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it + 1, mbar_f1, mbar_e1, empty_parity, kb)
    else:
        warp_m = cutlass.Int32(0)
        if cutlass.const_expr(WARPS_M > 1):
            warp_m = warp_id >> cutlass.Int32(WN_SHIFT)
        warp_n = warp_id & cutlass.Int32(wn_mask)
        m_w_base = warp_m * cutlass.Int32(16 * MI)
        n_w_base = warp_n << cutlass.Int32(5)
        group = lane >> cutlass.Int32(2)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a = sf_base + cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b = sf_base + cutlass.Uint32(sa_cap + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32((BM * 128) + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        full_parity = cutlass.Int32(0)
        kb = kb_start
        while kb + cutlass.Int32(2) < kb_end:
            if cutlass.const_expr(MI == 2):
                _bsfp8_cons_mi2_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
                _bsfp8_cons_mi2_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb + cutlass.Int32(1), acc)
                _bsfp8_cons_mi2_step(smem_base + cutlass.Uint32(2 * ab_stage_bytes), sf_a + cutlass.Uint32(2 * sf_step), sf_b + cutlass.Uint32(2 * sf_step), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, kb + cutlass.Int32(2), acc)
            else:
                _bsfp8_cons_mi1_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
                _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb + cutlass.Int32(1), acc)
                _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(2 * ab_stage_bytes), sf_a + cutlass.Uint32(2 * sf_step), sf_b + cutlass.Uint32(2 * sf_step), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, kb + cutlass.Int32(2), acc)
            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(3)
        if kb < kb_end:
            if cutlass.const_expr(MI == 2):
                _bsfp8_cons_mi2_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
            else:
                _bsfp8_cons_mi1_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
            kb = kb + cutlass.Int32(1)
        if kb < kb_end:
            if cutlass.const_expr(MI == 2):
                _bsfp8_cons_mi2_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb, acc)
            else:
                _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb, acc)


# --- 6a. 96x128 (2-stage WS-TMA DP & BF16p Split-K) ---

@cute.kernel
def _dense_bsfp8_96x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(95)) // cutlass.Int32(96)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(96)
    n0 = tn << cutlass.Int32(7)
    acc = _bsfp8_run_2stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        96, 128, 1, 2, 3, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(8):
        _bsfp8_epilogue_reg_bf16_mi(
            acc, 3, 0, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(48),
            n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_96x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (96, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_96x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_96x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_splitk_96x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(95)) // cutlass.Int32(96)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(96)
    n0 = tn << cutlass.Int32(7)
    total_kb = K >> cutlass.Int32(7)
    kb_start = (bidy * total_kb) // split_k
    kb_end = ((bidy + cutlass.Int32(1)) * total_kb) // split_k
    acc = _bsfp8_run_2stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        96, 128, 1, 2, 3, tm, tn, m0, n0, sx_stride, sw_stride,
        kb_start, kb_end, tidx, pdl,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(8):
        _bsfp8_store_splitk_partials_bf16_32cols_mi(
            acc, 3, cutlass.Uint64(partials_u16.iterator.toint()),
            cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(48),
            n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_splitk_96x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (96, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_splitk_96x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_splitk_96x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


# --- 6b. 128x64 (2-stage WS-TMA DP) & 64x64 (2-stage WS-TMA DP & BF16p Split-K, 2 CTAs/SM) ---

@cute.kernel
def _dense_bsfp8_128x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(6)
    acc = _bsfp8_run_2stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        128, 64, 2, 1, 2, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(8):
        _bsfp8_epilogue_reg_bf16_mi(
            acc, 2, 0, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_128x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_128x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_128x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_64x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(6)
    acc = _bsfp8_run_2stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        64, 64, 1, 1, 2, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(4):
        _bsfp8_epilogue_reg_bf16_mi(
            acc, 2, 0, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_64x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_64x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_64x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_splitk_64x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(6)
    total_kb = K >> cutlass.Int32(7)
    kb_start = (bidy * total_kb) // split_k
    kb_end = ((bidy + cutlass.Int32(1)) * total_kb) // split_k
    acc = _bsfp8_run_2stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        64, 64, 1, 1, 2, tm, tn, m0, n0, sx_stride, sw_stride,
        kb_start, kb_end, tidx, pdl,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(4):
        _bsfp8_store_splitk_partials_bf16_32cols_mi(
            acc, 2, cutlass.Uint64(partials_u16.iterator.toint()),
            cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_splitk_64x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_splitk_64x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_splitk_64x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )


# --- 6c. 64x128, 32x128, 16x128, 32x64 (3-stage WS-TMA DP & 32x64 BF16p Split-K) ---

@cute.kernel
def _dense_bsfp8_64x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)
    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)
    _bsfp8_run_3stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        64, 128, 2, 2, 2, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl, acc,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(8):
        _bsfp8_epilogue_reg_bf16_mi(
            acc, 2, 0, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(5)),
            n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_64x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_64x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_64x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_32x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(7)
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)
    _bsfp8_run_3stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        32, 128, 2, 2, 1, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl, acc,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(8):
        _bsfp8_epilogue_reg_bf16_1d(
            acc, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(4)),
            n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_32x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_32x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_32x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_16x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(7)
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)
    _bsfp8_run_3stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        16, 128, 1, 2, 1, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl, acc,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(4):
        _bsfp8_epilogue_reg_bf16_1d(
            acc, cutlass.Uint64(D_u16.iterator.toint()),
            m0, n0 + (warp_id << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_16x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_16x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_16x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_32x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)
    _bsfp8_run_3stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        32, 64, 2, 1, 1, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl, acc,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(4):
        _bsfp8_epilogue_reg_bf16_1d(
            acc, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_32x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_32x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_32x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_splitk_32x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    total_kb = K >> cutlass.Int32(7)
    kb_start = (bidy * total_kb) // split_k
    kb_end = ((bidy + cutlass.Int32(1)) * total_kb) // split_k
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)
    _bsfp8_run_3stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        32, 64, 2, 1, 1, tm, tn, m0, n0, sx_stride, sw_stride,
        kb_start, kb_end, tidx, pdl, acc,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(4):
        _bsfp8_store_splitk_partials_bf16_1d(
            acc, cutlass.Uint64(partials_u16.iterator.toint()),
            cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_splitk_32x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_splitk_32x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_splitk_32x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )


# --- 6d. 16x64 (4-stage WS-TMA DP, 42.5 KiB, 96 thr 1x2+1, 2 CTAs/SM) ---

@cute.kernel
def _dense_bsfp8_16x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1536,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((8,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(40960)
    mb_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f0, mbar_f1 = mb_base, mb_base + cutlass.Uint32(8)
    mbar_f2, mbar_f3 = mb_base + cutlass.Uint32(16), mb_base + cutlass.Uint32(24)
    mbar_e0, mbar_e1 = mb_base + cutlass.Uint32(32), mb_base + cutlass.Uint32(40)
    mbar_e2, mbar_e3 = mb_base + cutlass.Uint32(48), mb_base + cutlass.Uint32(56)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e2, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e3, cutlass.Int32(64))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(6)
    total_kb = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(2):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (16, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA3, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA3, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB3, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB3, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(16), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(10496) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            it = s_mbar.iterator

            empty_parity = cutlass.Int32(1)
            kb = cutlass.Int32(0)
            while kb + cutlass.Int32(3) < total_kb:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
                _bsfp8_prod_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it + 1, mbar_f1, mbar_e1, empty_parity, kb + cutlass.Int32(1))
                _bsfp8_prod_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it + 2, mbar_f2, mbar_e2, empty_parity, kb + cutlass.Int32(2))
                _bsfp8_prod_step(tma_a, tAgA, tAsA3, tma_b, tBgB, tBsB3, sf_base + cutlass.Uint32(1152), sf_base + cutlass.Uint32(1280), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it + 3, mbar_f3, mbar_e3, empty_parity, kb + cutlass.Int32(3))
                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(4)
            if kb < total_kb:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
                kb = kb + cutlass.Int32(1)
            if kb < total_kb:
                _bsfp8_prod_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it + 1, mbar_f1, mbar_e1, empty_parity, kb)
                kb = kb + cutlass.Int32(1)
            if kb < total_kb:
                _bsfp8_prod_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it + 2, mbar_f2, mbar_e2, empty_parity, kb)
    else:
        acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
        acc.fill(0.0)
        group = lane >> cutlass.Int32(2)
        la_row = group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = (warp_id << cutlass.Int32(5)) + group
        sf_a = sf_base + cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b = sf_base + cutlass.Uint32(128 + (lb_row << cutlass.Int32(2)))

        a_row0 = lane & cutlass.Int32(15)
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = (warp_id << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(2048 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        full_parity = cutlass.Int32(0)
        kb = cutlass.Int32(0)
        while kb + cutlass.Int32(3) < total_kb:
            _bsfp8_cons_mi1_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
            _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(10240), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb + cutlass.Int32(1), acc)
            _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(20480), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, kb + cutlass.Int32(2), acc)
            _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(30720), sf_a + cutlass.Uint32(1152), sf_b + cutlass.Uint32(1152), ldA_off0, ldB_off0, mbar_f3, mbar_e3, full_parity, kb + cutlass.Int32(3), acc)
            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(4)
        if kb < total_kb:
            _bsfp8_cons_mi1_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
            kb = kb + cutlass.Int32(1)
        if kb < total_kb:
            _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(10240), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb, acc)
            kb = kb + cutlass.Int32(1)
        if kb < total_kb:
            _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(20480), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, kb, acc)

        _bsfp8_epilogue_reg_bf16_1d(
            acc, cutlass.Uint64(D_u16.iterator.toint()),
            m0, n0 + (warp_id << cutlass.Int32(5)),
            M, N, group, lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_16x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_16x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS3, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_16x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS3, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )
