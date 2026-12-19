"""SM120 Dense MXFP4 128x128 and 256x128 contiguous Stream-K kernels."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from kernels.common.epilogue import (
    apply_dense_epilogue_pair,
    bf16_u16_to_f32,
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
    sts32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2, fp4_ldsm_constants as _fp4_ldsm_constants, mma_m16n8k32_mxf8_mxf4_f32, unpack_ldsm_fp4_n8k32
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue_gated
from kernels.sm120.dense_mxfp8 import (
    _sk_reduce_peers,
    _sk_store_partials,
    _transpose_4x4_bf16x2_u32,
)
from .dense_mxfp4_stages import (
    _THREADS_WS9,
    _load_b4_n32k32,
    _make_dense_staged_layout,
    _mma_row4_128,
    _zero_sf_smem,
)

@cute.jit
def _mma_row4_160(
    acc: cute.Tensor,
    mi: int,
    n_base: int,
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
    byte_sel: int,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[mi, n_base, 0], acc[mi, n_base, 1], acc[mi, n_base, 2], acc[mi, n_base, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, byte_sel, byte_sel,
    )
    acc[mi, n_base, 0] = r0; acc[mi, n_base, 1] = r1; acc[mi, n_base, 2] = r2; acc[mi, n_base, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1], acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, byte_sel, byte_sel,
    )
    acc[mi, n_base + 1, 0] = r0; acc[mi, n_base + 1, 1] = r1; acc[mi, n_base + 1, 2] = r2; acc[mi, n_base + 1, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1], acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, byte_sel, byte_sel,
    )
    acc[mi, n_base + 2, 0] = r0; acc[mi, n_base + 2, 1] = r1; acc[mi, n_base + 2, 2] = r2; acc[mi, n_base + 2, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1], acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, byte_sel, byte_sel,
    )
    acc[mi, n_base + 3, 0] = r0; acc[mi, n_base + 3, 1] = r1; acc[mi, n_base + 3, 2] = r2; acc[mi, n_base + 3, 3] = r3


@cute.jit
def _epilogue_reg_bf16_32cols(
    acc: cute.Tensor,
    n_base: cutlass.Constexpr[int],
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier BF16 epilogue for 4 mi x 4 ni (64 rows x 32 cols/warp; supports N % 128 != 0)."""
    has_epi = has_bias | has_res | act_code
    lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
    col_lane = col_w + (tid << cutlass.Int32(3))
    n64 = cutlass.Int64(N)
    if has_epi == cutlass.Int32(0):
        for mi in cutlass.range_constexpr(4):
            rA = m_base + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(
                f32x2_to_bf16x2(acc[mi, n_base, 0], acc[mi, n_base, 1]),
                f32x2_to_bf16x2(acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1]),
                f32x2_to_bf16x2(acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1]),
                f32x2_to_bf16x2(acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1]),
                tid,
            )
            if (rA < M) and (col_lane < N):
                offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(
                f32x2_to_bf16x2(acc[mi, n_base, 2], acc[mi, n_base, 3]),
                f32x2_to_bf16x2(acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3]),
                f32x2_to_bf16x2(acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3]),
                f32x2_to_bf16x2(acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3]),
                tid,
            )
            if (rB < M) and (col_lane < N):
                offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)
    else:
        c_tid = col_w + (tid << cutlass.Int32(1))
        for mi in cutlass.range_constexpr(4):
            rA = m_base + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rA < M:
                rowA = cutlass.Int64(rA) * n64 + cutlass.Int64(c_tid)
                for j in cutlass.range_constexpr(4):
                    c_j = c_tid + cutlass.Int32(j * 8)
                    b0 = cutlass.Float32(0.0)
                    b1 = cutlass.Float32(0.0)
                    r0 = cutlass.Float32(0.0)
                    r1 = cutlass.Float32(0.0)
                    if c_j < N:
                        if has_bias != cutlass.Int32(0):
                            b0 = bf16_u16_to_f32(bias_u16[c_j])
                            b1 = bf16_u16_to_f32(bias_u16[c_j + cutlass.Int32(1)])
                        if has_res != cutlass.Int32(0):
                            r0 = bf16_u16_to_f32(res_u16[rowA + cutlass.Int64(j * 8)])
                            r1 = bf16_u16_to_f32(res_u16[rowA + cutlass.Int64(j * 8 + 1)])
                    v0, v1 = apply_dense_epilogue_pair(acc[mi, n_base + j, 0], acc[mi, n_base + j, 1], has_bias, b0, b1, has_res, r0, r1, act_code)
                    pk = f32x2_to_bf16x2(v0, v1)
                    if cutlass.const_expr(j == 0):
                        p0 = pk
                    elif cutlass.const_expr(j == 1):
                        p1 = pk
                    elif cutlass.const_expr(j == 2):
                        p2 = pk
                    else:
                        p3 = pk
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
            if (rA < M) and (col_lane < N):
                offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)

            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rB < M:
                rowB = cutlass.Int64(rB) * n64 + cutlass.Int64(c_tid)
                for j in cutlass.range_constexpr(4):
                    c_j = c_tid + cutlass.Int32(j * 8)
                    b0 = cutlass.Float32(0.0)
                    b1 = cutlass.Float32(0.0)
                    r0 = cutlass.Float32(0.0)
                    r1 = cutlass.Float32(0.0)
                    if c_j < N:
                        if has_bias != cutlass.Int32(0):
                            b0 = bf16_u16_to_f32(bias_u16[c_j])
                            b1 = bf16_u16_to_f32(bias_u16[c_j + cutlass.Int32(1)])
                        if has_res != cutlass.Int32(0):
                            r0 = bf16_u16_to_f32(res_u16[rowB + cutlass.Int64(j * 8)])
                            r1 = bf16_u16_to_f32(res_u16[rowB + cutlass.Int64(j * 8 + 1)])
                    v0, v1 = apply_dense_epilogue_pair(acc[mi, n_base + j, 2], acc[mi, n_base + j, 3], has_bias, b0, b1, has_res, r0, r1, act_code)
                    pk = f32x2_to_bf16x2(v0, v1)
                    if cutlass.const_expr(j == 0):
                        p0 = pk
                    elif cutlass.const_expr(j == 1):
                        p1 = pk
                    elif cutlass.const_expr(j == 2):
                        p2 = pk
                    else:
                        p3 = pk
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
            if (rB < M) and (col_lane < N):
                offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _compute_stage_128x128_bk128_contig(
    sA_stage: cutlass.Uint32,
    sB_stage: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfa2: cutlass.Uint32,
    sfa3: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
    src_lo: cutlass.Int32,
    src_hi: cutlass.Int32,
    sel_pmt: cutlass.Uint32,
):
    """64 QMMA.SF.16832/warp over contiguous-M (64 rows/warp) 128x128 stage; early mbar_empty!"""
    b_step = 16
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1 = _load_b4_n32k32(
        sB_stage, ldB_off0, 2048, src_lo, src_hi, sel_pmt,
    )

    for k32 in cutlass.range_constexpr(3):
        if cutlass.const_expr(k32 == 0):
            ldA_k = ldA_off0
        else:
            ldA_k = ldA_off0 ^ cutlass.Uint32(k32 * 32)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * b_step)

        _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa0, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_k + cutlass.Uint32(4096))

        _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa1, sfb0, sfb1, sfb2, sfb3, k32)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_k + cutlass.Uint32(6144))
        nw0, nw1, nw2, nw3 = ldmatrix_x4(sB_stage + ldB_nxt)

        _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa2, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[3, 0, 0], acc[3, 0, 1], acc[3, 0, 2], acc[3, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa3, sfb0, k32, k32,
        )
        acc[3, 0, 0] = r0; acc[3, 0, 1] = r1; acc[3, 0, 2] = r2; acc[3, 0, 3] = r3
        b0_0, b0_1 = unpack_ldsm_fp4_n8k32(nw0, src_lo, src_hi, sel_pmt)
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[3, 1, 0], acc[3, 1, 1], acc[3, 1, 2], acc[3, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa3, sfb1, k32, k32,
        )
        acc[3, 1, 0] = r0; acc[3, 1, 1] = r1; acc[3, 1, 2] = r2; acc[3, 1, 3] = r3
        b1_0, b1_1 = unpack_ldsm_fp4_n8k32(nw1, src_lo, src_hi, sel_pmt)
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[3, 2, 0], acc[3, 2, 1], acc[3, 2, 2], acc[3, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa3, sfb2, k32, k32,
        )
        acc[3, 2, 0] = r0; acc[3, 2, 1] = r1; acc[3, 2, 2] = r2; acc[3, 2, 3] = r3
        b2_0, b2_1 = unpack_ldsm_fp4_n8k32(nw2, src_lo, src_hi, sel_pmt)
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[3, 3, 0], acc[3, 3, 1], acc[3, 3, 2], acc[3, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa3, sfb3, k32, k32,
        )
        acc[3, 3, 0] = r0; acc[3, 3, 1] = r1; acc[3, 3, 2] = r2; acc[3, 3, 3] = r3
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_nxt + cutlass.Uint32(2048))
        b3_0, b3_1 = unpack_ldsm_fp4_n8k32(nw3, src_lo, src_hi, sel_pmt)

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, 3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_3 + cutlass.Uint32(4096))

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, 3)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_3 + cutlass.Uint32(6144))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4 (8 QMMAs early!)
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, 3)
    _mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, 3)


@cute.jit
def _p1_prod_slice(
    tma_a, mA_tma, tma_b, mB_tma,
    sA, sB,
    gSA_base: cutlass.Uint64, gSB_base: cutlass.Uint64,
    gSA_step: cutlass.Uint64, gSB_step: cutlass.Uint64,
    sf_base: cutlass.Uint32,
    s_mbar,
    mbar_f0: cutlass.Uint32, mbar_e0: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m_pad: cutlass.Int32, N: cutlass.Int32,
    kp_lo: cutlass.Int32, kp_hi: cutlass.Int32,
    stage: cutlass.Int32, empty_parity: cutlass.Int32,
    STAGES: cutlass.Constexpr[int],
):
    b_cols = 64
    sb_tile_bytes = 8192
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(7)
    gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
    gB_tile = cute.local_tile(mB_tma, (128, b_cols), (tn, None))

    sa_rows = min_i32(cutlass.Int32(128), m_pad - m0)
    sb_rows = min_i32(cutlass.Int32(128), N - n0)
    sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
    sb_bytes = cutlass.Uint32(sb_rows << cutlass.Int32(2))
    tx_bytes = cutlass.Uint32(16384 + sb_tile_bytes) + sa_bytes + sb_bytes
    gSA_p = gSA_base + cutlass.Uint64((cutlass.Int64(kp_lo) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2))
    gSB_p = gSB_base + cutlass.Uint64((cutlass.Int64(kp_lo) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2))

    kp = kp_lo
    while kp < kp_hi:
        for st in cutlass.range_constexpr(STAGES):
            if stage == cutlass.Int32(st):
                mf = mbar_f0 + cutlass.Uint32(st * 8)
                me = mbar_e0 + cutlass.Uint32(st * 8)
                mbarrier_wait_u32(me, empty_parity)
                mbarrier_arrive_expect_tx_u32(mf, tx_bytes)
                sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
                sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), sA_st, cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), sB_st, cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, kp)], tAsA, tma_bar_ptr=s_mbar.iterator + st)
                cute.copy(tma_b, tBgB[(None, kp)], tBsB, tma_bar_ptr=s_mbar.iterator + st)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 1024), gSA_p, sa_bytes, mf)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 1024 + 512), gSB_p, sb_bytes, mf)
        gSA_p = gSA_p + gSA_step
        gSB_p = gSB_p + gSB_step
        stage = stage + cutlass.Int32(1)
        if stage == cutlass.Int32(STAGES):
            stage = cutlass.Int32(0)
            empty_parity = empty_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(1)
    return stage, empty_parity


@cute.kernel
def _dense_mxfp8_bf16_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    pdl: cutlass.Int32,
):
    STAGES = 3
    SF_TOTAL = STAGES * 1024
    SB_STAGE = 8192
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((SF_TOTAL,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2 * STAGES,)), byte_alignment=128)

    sA_base = cutlass.Uint32(sA.iterator.toint())
    sB_base = cutlass.Uint32(sB.iterator.toint())
    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    mbar_f0 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_e0 = mbar_f0 + cutlass.Uint32(STAGES * 8)

    _zero_sf_smem(sf_base, SF_TOTAL, tidx, _THREADS_WS9)
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_init_u32(mbar_f0 + cutlass.Uint32(st * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_e0 + cutlass.Uint32(st * 8), cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    rel_pdl = cutlass.Int32(1)
    if sk_tiles > cutlass.Int32(0):
        rel_pdl = cutlass.Int32(0)
    pdl_prologue_gated(pdl, tidx, rel_pdl)

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = (N + cutlass.Int32(127)) >> cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    rank = (gdim - cutlass.Int32(1)) - bidx
    sk_iters = sk_tiles * total_kp
    base_iters = sk_iters // gdim
    extra = sk_iters - base_iters * gdim
    iter_start = cutlass.Int32(0)
    iter_end = cutlass.Int32(0)
    if sk_tiles > cutlass.Int32(0):
        if rank < extra:
            iter_start = rank * (base_iters + cutlass.Int32(1))
            iter_end = iter_start + base_iters + cutlass.Int32(1)
        else:
            iter_start = extra * (base_iters + cutlass.Int32(1)) + (rank - extra) * base_iters
            iter_end = iter_start + base_iters

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))
            stage = cutlass.Int32(0)
            empty_parity = cutlass.Int32(1)
            tile_id = bidx
            cur = iter_start
            while (tile_id < dp_tiles) or (cur < iter_end):
                work_tile = tile_id
                kp_lo = cutlass.Int32(0)
                kp_hi = total_kp
                if tile_id < dp_tiles:
                    tile_id = tile_id + gdim
                else:
                    sk_idx = cur // total_kp
                    kp_lo = cur - sk_idx * total_kp
                    kp_hi = kp_lo + (iter_end - cur)
                    if kp_hi > total_kp:
                        kp_hi = total_kp
                    work_tile = dp_tiles + sk_idx
                    cur = cur + (kp_hi - kp_lo)
                tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
                stage, empty_parity = _p1_prod_slice(
                    tma_a, mA_tma, tma_b, mB_tma, sA, sB,
                    gSA_base, gSB_base, gSA_step, gSB_step, sf_base,
                    s_mbar, mbar_f0, mbar_e0,
                    tm, tn, m_pad, N, kp_lo, kp_hi, stage, empty_parity, STAGES,
                )
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)
        m_w_base = warp_m << cutlass.Int32(6)
        n_w_base = warp_n << cutlass.Int32(5)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + lane
        b_c0 = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
        ldB_off0 = cutlass.Uint32((b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

        src_lo, src_hi, sel_pmt = _fp4_ldsm_constants(lane)
        gD_base = cutlass.Uint64(D_u16.iterator.toint())
        gP_base = cutlass.Uint64(partials_f32.iterator.toint())
        gF_base = cutlass.Uint64(flags_i32.iterator.toint())
        acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)

        stage = cutlass.Int32(0)
        full_parity = cutlass.Int32(0)
        tile_id = bidx
        cur = iter_start
        while (tile_id < dp_tiles) or (cur < iter_end):
            is_dp = cutlass.Int32(1)
            sk_idx = cutlass.Int32(0)
            work_tile = tile_id
            kp_lo = cutlass.Int32(0)
            kp_hi = total_kp
            if tile_id < dp_tiles:
                tile_id = tile_id + gdim
            else:
                is_dp = cutlass.Int32(0)
                sk_idx = cur // total_kp
                kp_lo = cur - sk_idx * total_kp
                kp_hi = kp_lo + (iter_end - cur)
                if kp_hi > total_kp:
                    kp_hi = total_kp
                work_tile = dp_tiles + sk_idx
                cur = cur + (kp_hi - kp_lo)

            tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
            acc.fill(0.0)
            kp = kp_lo
            while kp < kp_hi:
                st_a = sA_base + cutlass.Uint32(stage << cutlass.Int32(14))
                st_b = sB_base + cutlass.Uint32(stage * cutlass.Int32(SB_STAGE))
                sf_s = sf_base + cutlass.Uint32(stage << cutlass.Int32(10))
                mf = mbar_f0 + cutlass.Uint32(stage << cutlass.Int32(3))
                me = mbar_e0 + cutlass.Uint32(stage << cutlass.Int32(3))
                mbarrier_wait_u32(mf, full_parity)
                sfa_p = sf_s + sf_a_off
                sfb_p = sf_s + sf_b_off
                sfa0 = lds32(sfa_p)
                sfa1 = lds32(sfa_p + cutlass.Uint32(64))
                sfa2 = lds32(sfa_p + cutlass.Uint32(128))
                sfa3 = lds32(sfa_p + cutlass.Uint32(192))
                sfb0 = lds32(sfb_p)
                sfb1 = lds32(sfb_p + cutlass.Uint32(32))
                sfb2 = lds32(sfb_p + cutlass.Uint32(64))
                sfb3 = lds32(sfb_p + cutlass.Uint32(96))
                _compute_stage_128x128_bk128_contig(
                    st_a, st_b, ldA_off0, ldB_off0,
                    sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
                    me, acc, src_lo, src_hi, sel_pmt,
                )
                stage = stage + cutlass.Int32(1)
                if stage == cutlass.Int32(STAGES):
                    stage = cutlass.Int32(0)
                    full_parity = full_parity ^ cutlass.Int32(1)
                kp = kp + cutlass.Int32(1)

            if (is_dp == cutlass.Int32(0)) and (kp_lo > cutlass.Int32(0)):
                _sk_store_partials(acc, gP_base, gF_base, bidx, tidx, 4)
            else:
                if (is_dp == cutlass.Int32(0)) and (kp_hi < total_kp):
                    _sk_reduce_peers(
                        acc, gP_base, gF_base, gdim, rank, iter_end,
                        (sk_idx + cutlass.Int32(1)) * total_kp, base_iters, extra, tidx, 4,
                    )
                _epilogue_reg_bf16_32cols(
                    acc, 0, bias_u16, res_u16, gD_base,
                    (tm << cutlass.Int32(7)) + m_w_base, (tn << cutlass.Int32(7)) + n_w_base,
                    M, N, has_bias, has_res, act_code, group, tid,
                )


@cute.jit
def _launch_dense_mxfp8_bf16(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    STAGES = 3
    b_cols = 64
    sA_atom, sA_staged = _make_dense_staged_layout(128, 128, STAGES)
    sB_atom, sB_staged = _make_dense_staged_layout(128, b_cols, STAGES)
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_atom, (128, b_cols))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.jit
def dense_mxfp8_bf16_sm120_fp4(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _launch_dense_mxfp8_bf16(
        A_u8, B_u8, SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
        M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles, grid_x, pdl, stream,
    )


@cute.jit
def _compute_stage_256x128_bk64(
    stage_base: cutlass.Uint32,
    ldAB_off0: cutlass.Uint32,
    sf_s: cutlass.Uint32,
    sf_ab_off: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
    b_lo: int,
    b_hi: int,
):
    """64 QMMA.SF.16832/warp over 256x128x64 (4.0 QMMA/LDSM FP8; 5.33 QMMA/LDSM pipelined FP4, zero spills!)."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx & cutlass.Int32(31)
    src_lo, src_hi, sel_pmt = _fp4_ldsm_constants(lane)
    b_xor = 16
    b_hi_off = 1024

    ldA_off0 = ldAB_off0 & cutlass.Uint32(0xFFFF)
    ldB_off0 = ldAB_off0 >> cutlass.Uint32(16)
    sfa_p = sf_s + (sf_ab_off & cutlass.Uint32(0xFFFF))
    sfb_p = sf_s + (sf_ab_off >> cutlass.Uint32(16))
    sfa0 = lds32(sfa_p)
    sfa1 = lds32(sfa_p + cutlass.Uint32(64))
    sfa2 = lds32(sfa_p + cutlass.Uint32(128))
    sfa3 = lds32(sfa_p + cutlass.Uint32(192))
    sfb0 = lds32(sfb_p)
    sfb1 = lds32(sfb_p + cutlass.Uint32(32))
    sfb2 = lds32(sfb_p + cutlass.Uint32(64))
    sfb3 = lds32(sfb_p + cutlass.Uint32(96))

    ldA1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB1 = ldB_off0 ^ cutlass.Uint32(b_xor)

    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    a3_0, a3_1, a3_2, a3_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(3072))
    b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1 = _load_b4_n32k32(
        stage_base, ldB_off0, 1024, src_lo, src_hi, sel_pmt,
    )

    _mma_row4_160(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_lo)
    nw0, nw1, nw2, nw3 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(1024))
    _mma_row4_160(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_lo)
    nb0_0, nb0_1 = unpack_ldsm_fp4_n8k32(nw0, src_lo, src_hi, sel_pmt)
    nb1_0, nb1_1 = unpack_ldsm_fp4_n8k32(nw1, src_lo, src_hi, sel_pmt)
    _mma_row4_160(acc, 2, 0, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_lo)
    nb2_0, nb2_1 = unpack_ldsm_fp4_n8k32(nw2, src_lo, src_hi, sel_pmt)
    nb3_0, nb3_1 = unpack_ldsm_fp4_n8k32(nw3, src_lo, src_hi, sel_pmt)
    nsfb0 = lds32(sfb_p + cutlass.Uint32(128))
    nsfb1 = lds32(sfb_p + cutlass.Uint32(160))
    nsfb2 = lds32(sfb_p + cutlass.Uint32(192))
    nsfb3 = lds32(sfb_p + cutlass.Uint32(224))
    _mma_row4_160(acc, 3, 0, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_lo)
    b0_0 = nb0_0; b0_1 = nb0_1; b1_0 = nb1_0; b1_1 = nb1_1
    b2_0 = nb2_0; b2_1 = nb2_1; b3_0 = nb3_0; b3_1 = nb3_1
    sfb0 = nsfb0; sfb1 = nsfb1; sfb2 = nsfb2; sfb3 = nsfb3
    # Phase 1 (b_lo, cols 4..7): overlap next A (ldA1) + Phase 2 B (ldB1) + unpack + scale loads
    _mma_row4_160(acc, 0, 4, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_lo)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA1)
    nw0, nw1, nw2, nw3 = ldmatrix_x4(stage_base + ldB1)
    _mma_row4_160(acc, 1, 4, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_lo)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(1024))
    nb0_0, nb0_1 = unpack_ldsm_fp4_n8k32(nw0, src_lo, src_hi, sel_pmt)
    nb1_0, nb1_1 = unpack_ldsm_fp4_n8k32(nw1, src_lo, src_hi, sel_pmt)
    _mma_row4_160(acc, 2, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_lo)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(2048))
    nb2_0, nb2_1 = unpack_ldsm_fp4_n8k32(nw2, src_lo, src_hi, sel_pmt)
    nb3_0, nb3_1 = unpack_ldsm_fp4_n8k32(nw3, src_lo, src_hi, sel_pmt)
    nsfb0 = lds32(sfb_p)
    nsfb1 = lds32(sfb_p + cutlass.Uint32(32))
    nsfb2 = lds32(sfb_p + cutlass.Uint32(64))
    nsfb3 = lds32(sfb_p + cutlass.Uint32(96))
    _mma_row4_160(acc, 3, 4, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_lo)
    a3_0, a3_1, a3_2, a3_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(3072))
    b0_0 = nb0_0; b0_1 = nb0_1; b1_0 = nb1_0; b1_1 = nb1_1
    b2_0 = nb2_0; b2_1 = nb2_1; b3_0 = nb3_0; b3_1 = nb3_1
    sfb0 = nsfb0; sfb1 = nsfb1; sfb2 = nsfb2; sfb3 = nsfb3
    # Phase 2 (b_hi, cols 0..3): overlap Phase 3 B + unpack + scale loads, then release stage 20 QMMAs early!
    _mma_row4_160(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_hi)
    nw0, nw1, nw2, nw3 = ldmatrix_x4(stage_base + ldB1 + cutlass.Uint32(1024))
    _mma_row4_160(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_hi)
    nb0_0, nb0_1 = unpack_ldsm_fp4_n8k32(nw0, src_lo, src_hi, sel_pmt)
    nb1_0, nb1_1 = unpack_ldsm_fp4_n8k32(nw1, src_lo, src_hi, sel_pmt)
    _mma_row4_160(acc, 2, 0, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_hi)
    nb2_0, nb2_1 = unpack_ldsm_fp4_n8k32(nw2, src_lo, src_hi, sel_pmt)
    nb3_0, nb3_1 = unpack_ldsm_fp4_n8k32(nw3, src_lo, src_hi, sel_pmt)
    nsfb0 = lds32(sfb_p + cutlass.Uint32(128))
    nsfb1 = lds32(sfb_p + cutlass.Uint32(160))
    nsfb2 = lds32(sfb_p + cutlass.Uint32(192))
    nsfb3 = lds32(sfb_p + cutlass.Uint32(224))
    # Issue #11 MANDATORY: ALL ldmatrix_x4 & lds32 done -> release stage 20 QMMAs early!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)
    _mma_row4_160(acc, 3, 0, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_hi)
    b0_0 = nb0_0; b0_1 = nb0_1; b1_0 = nb1_0; b1_1 = nb1_1
    b2_0 = nb2_0; b2_1 = nb2_1; b3_0 = nb3_0; b3_1 = nb3_1
    sfb0 = nsfb0; sfb1 = nsfb1; sfb2 = nsfb2; sfb3 = nsfb3
    # Phase 3 (b_hi, cols 4..7): 16 pure back-to-back QMMAs (zero SMEM loads / zero unpacks)
    _mma_row4_160(acc, 0, 4, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 1, 4, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 2, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 3, 4, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_hi)


@cute.jit
def _p3_8w_prod_step(
    tma_a, mA_tma, tma_b, mB_tma,
    sA0, sB0, sA1, sB1, sA2, sB2,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr,
    smem_base: cutlass.Uint32,
    m_pad: cutlass.Int32, N: cutlass.Int32,
    tiles_m: cutlass.Int32, tiles_n: cutlass.Int32,
    total_kp: cutlass.Int32, swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32, gdim: cutlass.Int32,
    stage: cutlass.Int32, empty_par: cutlass.Int32, need_wait: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Single-step cross-tile TMA producer (convergent Warp 0, zero division in hot path!)."""
    N_STAGES = 3
    STAGE_BYTES = 20480
    SF_OFF = N_STAGES * STAGE_BYTES
    MBAR_F_OFF = SF_OFF + N_STAGES * 1536
    MBAR_E_OFF = MBAR_F_OFF + N_STAGES * 8
    PSTATE_OFF = MBAR_F_OFF + 128
    b_cols = 32

    sf_base = smem_base + cutlass.Uint32(SF_OFF)
    mbar_f0 = smem_base + cutlass.Uint32(MBAR_F_OFF)
    mbar_e0 = smem_base + cutlass.Uint32(MBAR_E_OFF)
    pstate_base = smem_base + cutlass.Uint32(PSTATE_OFF)
    p_done = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(32)))
    if p_done == cutlass.Int32(0):
        p_tile_id = cutlass.Int32(lds32(pstate_base))
        p_sk_idx = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(4)))
        p_kp = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(8)))
        p_kp_hi = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(12)))
        p_sub = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(16)))
        p_tm = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(20)))
        p_tn = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(24)))
        p_sf = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(28)))
        p_sk_kp = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(48)))
        p_sk_rem = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(52)))

        if p_kp >= p_kp_hi:
            p_work = p_tile_id
            if p_tile_id < dp_tiles:
                p_kp = cutlass.Int32(0)
                p_kp_hi = total_kp
                p_tile_id = p_tile_id + gdim
            elif p_sk_rem > cutlass.Int32(0):
                p_kp = p_sk_kp
                p_kp_hi = p_kp + p_sk_rem
                if p_kp_hi > total_kp:
                    p_kp_hi = total_kp
                p_work = dp_tiles + p_sk_idx
                p_sk_rem = p_sk_rem - (p_kp_hi - p_kp)
                p_sk_idx = p_sk_idx + cutlass.Int32(1)
                p_sk_kp = cutlass.Int32(0)
            else:
                p_done = cutlass.Int32(1)
            if p_done == cutlass.Int32(0):
                p_tm, p_tn = swizzle_tile_mn(p_work, tiles_m, tiles_n, swizzle_log2)
                p_sub = cutlass.Int32(0)

        if p_done == cutlass.Int32(0):
            mf = mbar_f0 + cutlass.Uint32(stage << cutlass.Int32(3))
            if need_wait != cutlass.Int32(0):
                me = mbar_e0 + cutlass.Uint32(stage << cutlass.Int32(3))
                mbarrier_wait_u32(me, empty_par)
            k_blk = (p_kp << cutlass.Int32(1)) + p_sub
            gA_tile = cute.local_tile(mA_tma, (256, 64), (p_tm, None))
            gB_tile = cute.local_tile(mB_tma, (128, b_cols), (p_tn, None))

            tx_bytes = cutlass.Uint32(STAGE_BYTES)
            sa_bytes = cutlass.Uint32(0)
            sb_bytes = cutlass.Uint32(0)
            p_m0 = p_tm << cutlass.Int32(8)
            p_n0 = p_tn << cutlass.Int32(7)
            if p_sub == cutlass.Int32(0):
                sa_rows = min_i32(cutlass.Int32(256), m_pad - p_m0)
                sb_rows = min_i32(cutlass.Int32(128), N - p_n0)
                sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
                sb_bytes = cutlass.Uint32(sb_rows << cutlass.Int32(2))
                tx_bytes = cutlass.Uint32(STAGE_BYTES) + sa_bytes + sb_bytes
            if lane == cutlass.Int32(0):
                mbarrier_arrive_expect_tx_u32(mf, tx_bytes)
            cute.arch.sync_warp()
            if stage == cutlass.Int32(0):
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f0_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f0_ptr)
            elif stage == cutlass.Int32(1):
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f1_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f1_ptr)
            else:
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f2_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f2_ptr)
            if p_sub == cutlass.Int32(0):
                if lane == cutlass.Int32(0):
                    sf_s = sf_base + cutlass.Uint32(p_sf * cutlass.Int32(1536))
                    gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(p_kp) * cutlass.Int64(m_pad) + cutlass.Int64(p_m0)) << cutlass.Int64(2))
                    gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(p_kp) * cutlass.Int64(N) + cutlass.Int64(p_n0)) << cutlass.Int64(2))
                    cp_async_bulk_1d(sf_s, gSA_p, sa_bytes, mf)
                    cp_async_bulk_1d(sf_s + cutlass.Uint32(1024), gSB_p, sb_bytes, mf)
                p_sub = cutlass.Int32(1)
            else:
                p_sub = cutlass.Int32(0)
                p_kp = p_kp + cutlass.Int32(1)
                p_sf = p_sf + cutlass.Int32(1)
                if p_sf == cutlass.Int32(N_STAGES):
                    p_sf = cutlass.Int32(0)

        cute.arch.sync_warp()
        if lane == cutlass.Int32(0):
            sts32(pstate_base, cutlass.Uint32(p_tile_id))
            sts32(pstate_base + cutlass.Uint32(4), cutlass.Uint32(p_sk_idx))
            sts32(pstate_base + cutlass.Uint32(8), cutlass.Uint32(p_kp))
            sts32(pstate_base + cutlass.Uint32(12), cutlass.Uint32(p_kp_hi))
            sts32(pstate_base + cutlass.Uint32(16), cutlass.Uint32(p_sub))
            sts32(pstate_base + cutlass.Uint32(20), cutlass.Uint32(p_tm))
            sts32(pstate_base + cutlass.Uint32(24), cutlass.Uint32(p_tn))
            sts32(pstate_base + cutlass.Uint32(28), cutlass.Uint32(p_sf))
            sts32(pstate_base + cutlass.Uint32(32), cutlass.Uint32(p_done))
            sts32(pstate_base + cutlass.Uint32(48), cutlass.Uint32(p_sk_kp))
            sts32(pstate_base + cutlass.Uint32(52), cutlass.Uint32(p_sk_rem))
        cute.arch.sync_warp()


@cute.kernel
def _dense_mxfp8_bf16_256x128_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    pdl: cutlass.Int32,
):
    N_STAGES = 3
    STAGE_BYTES = 20480
    SF_OFF = N_STAGES * STAGE_BYTES
    SF_TOTAL = N_STAGES * 1536
    MBAR_F_OFF = SF_OFF + SF_TOTAL
    MBAR_E_OFF = MBAR_F_OFF + N_STAGES * 8
    PSTATE_OFF = MBAR_F_OFF + 128

    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((256, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(1, 4, 3), 0, cute.make_layout((128, 32), stride=(32, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((SF_TOTAL,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2 * N_STAGES,)), byte_alignment=128)
    s_pstate = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((32,)), byte_alignment=128)

    smem_base = cutlass.Uint32(s_sf.iterator.toint()) - cutlass.Uint32(SF_OFF)
    mbar_f0_ptr = s_mbar.iterator
    mbar_f1_ptr = s_mbar.iterator + 1
    mbar_f2_ptr = s_mbar.iterator + 2

    tiles_m = (M + cutlass.Int32(255)) >> cutlass.Int32(8)
    tiles_n = (N + cutlass.Int32(127)) >> cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    _zero_sf_smem(smem_base + cutlass.Uint32(SF_OFF), SF_TOTAL, tidx, 256)
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbar_f0_i = smem_base + cutlass.Uint32(MBAR_F_OFF)
        mbar_e0_i = smem_base + cutlass.Uint32(MBAR_E_OFF)
        pstate_i = smem_base + cutlass.Uint32(PSTATE_OFF)
        for i in cutlass.range_constexpr(N_STAGES):
            mbarrier_init_u32(mbar_f0_i + cutlass.Uint32(i * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_e0_i + cutlass.Uint32(i * 8), cutlass.Int32(256))
        fence_mbarrier_init_release()
        rank = (gdim - cutlass.Int32(1)) - bidx
        sk_iters = sk_tiles * total_kp
        base_iters = sk_iters // gdim
        extra = sk_iters - base_iters * gdim
        iter_start = cutlass.Int32(0)
        iter_end = cutlass.Int32(0)
        if sk_tiles > cutlass.Int32(0):
            if rank < extra:
                iter_start = rank * (base_iters + cutlass.Int32(1))
                iter_end = iter_start + base_iters + cutlass.Int32(1)
            else:
                iter_start = extra * (base_iters + cutlass.Int32(1)) + (rank - extra) * base_iters
                iter_end = iter_start + base_iters
        sk_idx0 = iter_start // total_kp
        sk_kp0 = iter_start - sk_idx0 * total_kp
        sk_rem0 = iter_end - iter_start
        sts32(pstate_i, cutlass.Uint32(bidx))
        sts32(pstate_i + cutlass.Uint32(4), cutlass.Uint32(sk_idx0))
        sts32(pstate_i + cutlass.Uint32(8), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(12), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(16), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(20), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(24), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(28), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(32), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(48), cutlass.Uint32(sk_kp0))
        sts32(pstate_i + cutlass.Uint32(52), cutlass.Uint32(sk_rem0))
        sts32(pstate_i + cutlass.Uint32(64), cutlass.Uint32(bidx))
        sts32(pstate_i + cutlass.Uint32(68), cutlass.Uint32(sk_idx0))
        sts32(pstate_i + cutlass.Uint32(72), cutlass.Uint32(sk_kp0))
        sts32(pstate_i + cutlass.Uint32(76), cutlass.Uint32(sk_rem0))
        sts32(pstate_i + cutlass.Uint32(96), cutlass.Uint32(rank))
        sts32(pstate_i + cutlass.Uint32(100), cutlass.Uint32(base_iters))
        sts32(pstate_i + cutlass.Uint32(104), cutlass.Uint32(extra))
        sts32(pstate_i + cutlass.Uint32(108), cutlass.Uint32(iter_end))
    cute.arch.barrier()
    rel_pdl = cutlass.Int32(1)
    if sk_tiles > cutlass.Int32(0):
        rel_pdl = cutlass.Int32(0)
    pdl_prologue_gated(pdl, tidx, rel_pdl)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(0):
        s_init = cutlass.Int32(0)
        while s_init < cutlass.Int32(N_STAGES):
            _p3_8w_prod_step(
                tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                SA_i32, SB_i32,
                mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                m_pad, N, tiles_m, tiles_n,
                total_kp, swizzle_log2, dp_tiles, gdim,
                s_init, cutlass.Int32(0), cutlass.Int32(0), lane,
            )
            s_init = s_init + cutlass.Int32(1)

    m_w_0 = (warp_id >> cutlass.Int32(1)) << cutlass.Int32(6)
    n_w_0 = (warp_id & cutlass.Int32(1)) << cutlass.Int32(6)
    grp_0 = lane >> cutlass.Int32(2)

    la_row = m_w_0 + grp_0 + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = n_w_0 + grp_0
    sf_ab_off = cutlass.Uint32((la_row << cutlass.Int32(2)) | ((1024 + (lb_row << cutlass.Int32(2))) << cutlass.Int32(16)))

    a_row0 = m_w_0 + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ ((a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldA_0 = (a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4))

    b_row0 = n_w_0 + lane
    b_c0 = (b_row0 >> cutlass.Int32(2)) & cutlass.Int32(1)
    ldB_0 = 16384 + (b_row0 << cutlass.Int32(5)) + (b_c0 << cutlass.Int32(4))
    ldAB_off0 = cutlass.Uint32(ldA_0 | (ldB_0 << cutlass.Int32(16)))

    acc = cute.make_rmem_tensor(cute.make_layout((4, 8, 4), stride=(32, 4, 1)), cutlass.Float32)

    # Pack consumer ring state: bits 0..1 = c_stage (0..2), bits 2..3 = c_sf (0..2), bit 4 = c_par (0..1)
    c_state = cutlass.Int32(0)
    keep_going = cutlass.Int32(1)

    while keep_going != cutlass.Int32(0):
        cstate_p = smem_base + cutlass.Uint32(PSTATE_OFF + 64)
        if tidx == cutlass.Int32(0):
            tid_c = cutlass.Int32(lds32(cstate_p))
            sk_i_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(4)))
            sk_k_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(8)))
            sk_r_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(12)))
            w_tile = tid_c
            w_mode = cutlass.Int32(0)
            k_rem = cutlass.Int32(0)
            if tid_c < dp_tiles:
                k_rem = total_kp
                tid_c = tid_c + gdim
            elif sk_r_c > cutlass.Int32(0):
                k_lo = sk_k_c
                k_hi = k_lo + sk_r_c
                if k_hi > total_kp:
                    k_hi = total_kp
                k_rem = k_hi - k_lo
                w_tile = dp_tiles + sk_i_c
                sk_r_c = sk_r_c - k_rem
                sk_i_c = sk_i_c + cutlass.Int32(1)
                sk_k_c = cutlass.Int32(0)
                if k_lo > cutlass.Int32(0):
                    w_mode = cutlass.Int32(1)
                elif k_hi < total_kp:
                    w_mode = cutlass.Int32(2)
            sts32(cstate_p, cutlass.Uint32(tid_c))
            sts32(cstate_p + cutlass.Uint32(4), cutlass.Uint32(sk_i_c))
            sts32(cstate_p + cutlass.Uint32(8), cutlass.Uint32(sk_k_c))
            sts32(cstate_p + cutlass.Uint32(12), cutlass.Uint32(sk_r_c))
            sts32(cstate_p + cutlass.Uint32(16), cutlass.Uint32(w_tile))
            sts32(cstate_p + cutlass.Uint32(20), cutlass.Uint32(w_mode))
            sts32(cstate_p + cutlass.Uint32(24), cutlass.Uint32(k_rem))
        cute.arch.barrier()
        kp_rem = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(24)))
        if kp_rem == cutlass.Int32(0):
            keep_going = cutlass.Int32(0)
        else:
            acc.fill(0.0)

            while kp_rem > cutlass.Int32(0):
                c_stage = c_state & cutlass.Int32(3)
                c_sf = (c_state >> cutlass.Int32(2)) & cutlass.Int32(3)
                c_par = c_state >> cutlass.Int32(4)
                sf_s = smem_base + cutlass.Uint32(SF_OFF) + cutlass.Uint32(c_sf * cutlass.Int32(1536))

                # Sub-step 0 (b_lo=0, b_hi=1)
                st_b = smem_base + cutlass.Uint32(c_stage * cutlass.Int32(STAGE_BYTES))
                mf = smem_base + cutlass.Uint32(MBAR_F_OFF) + cutlass.Uint32(c_stage << cutlass.Int32(3))
                me = mf + cutlass.Uint32(N_STAGES * 8)
                mbarrier_wait_u32(mf, c_par)
                _compute_stage_256x128_bk64(
                    st_b, ldAB_off0, sf_s, sf_ab_off, me, acc, 0, 1,
                )
                if warp_id == cutlass.Int32(0):
                    _p3_8w_prod_step(
                        tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                        SA_i32, SB_i32,
                        mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                        m_pad, N, tiles_m, tiles_n,
                        total_kp, swizzle_log2, dp_tiles, gdim,
                        c_stage, c_par, cutlass.Int32(1), lane,
                    )
                c_stage = c_stage + cutlass.Int32(1)
                if c_stage == cutlass.Int32(N_STAGES):
                    c_stage = cutlass.Int32(0)
                    c_par = c_par ^ cutlass.Int32(1)

                # Sub-step 1 (b_lo=2, b_hi=3)
                st_b = smem_base + cutlass.Uint32(c_stage * cutlass.Int32(STAGE_BYTES))
                mf = smem_base + cutlass.Uint32(MBAR_F_OFF) + cutlass.Uint32(c_stage << cutlass.Int32(3))
                me = mf + cutlass.Uint32(N_STAGES * 8)
                mbarrier_wait_u32(mf, c_par)
                _compute_stage_256x128_bk64(
                    st_b, ldAB_off0, sf_s, sf_ab_off, me, acc, 2, 3,
                )
                if warp_id == cutlass.Int32(0):
                    _p3_8w_prod_step(
                        tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                        SA_i32, SB_i32,
                        mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                        m_pad, N, tiles_m, tiles_n,
                        total_kp, swizzle_log2, dp_tiles, gdim,
                        c_stage, c_par, cutlass.Int32(1), lane,
                    )
                c_stage = c_stage + cutlass.Int32(1)
                if c_stage == cutlass.Int32(N_STAGES):
                    c_stage = cutlass.Int32(0)
                    c_par = c_par ^ cutlass.Int32(1)
                c_sf = c_sf + cutlass.Int32(1)
                if c_sf == cutlass.Int32(N_STAGES):
                    c_sf = cutlass.Int32(0)
                c_state = (c_par << cutlass.Int32(4)) | (c_sf << cutlass.Int32(2)) | c_stage
                kp_rem = kp_rem - cutlass.Int32(1)

            work_tile = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(16)))
            work_mode = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(20)))
            if work_mode == cutlass.Int32(1):
                _sk_store_partials(acc, cutlass.Uint64(partials_f32.iterator.toint()), cutlass.Uint64(flags_i32.iterator.toint()), bidx, tidx, 8)
            else:
                if work_mode == cutlass.Int32(2):
                    sk_ro = smem_base + cutlass.Uint32(PSTATE_OFF + 96)
                    _sk_reduce_peers(
                        acc, cutlass.Uint64(partials_f32.iterator.toint()), cutlass.Uint64(flags_i32.iterator.toint()), gdim,
                        cutlass.Int32(lds32(sk_ro)),
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(12))),
                        (work_tile - dp_tiles + cutlass.Int32(1)) * total_kp,
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(4))),
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(8))),
                        tidx, 8,
                    )
                tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
                m0 = (tm << cutlass.Int32(8)) + ((tidx >> cutlass.Int32(6)) << cutlass.Int32(6))
                n0 = (tn << cutlass.Int32(7)) + (((tidx >> cutlass.Int32(5)) & cutlass.Int32(1)) << cutlass.Int32(6))
                gD_base = cutlass.Uint64(D_u16.iterator.toint())
                grp_e = (tidx & cutlass.Int32(31)) >> cutlass.Int32(2)
                tid_e = tidx & cutlass.Int32(3)
                _epilogue_reg_bf16_32cols(
                    acc, 0, bias_u16, res_u16, gD_base,
                    m0, n0, M, N, has_bias, has_res, act_code, grp_e, tid_e,
                )
                _epilogue_reg_bf16_32cols(
                    acc, 4, bias_u16, res_u16, gD_base,
                    m0, n0 + cutlass.Int32(32), M, N, has_bias, has_res, act_code, grp_e, tid_e,
                )
            cute.arch.barrier()


@cute.jit
def _launch_dense_mxfp8_bf16_256x128(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((256, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(1, 4, 3), 0, cute.make_layout((128, 32), stride=(32, 1)),
    )
    b_cols = 32
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (256, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, b_cols))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_256x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[256, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_256x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[256, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.jit
def dense_mxfp8_bf16_256x128_sm120_fp4(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _launch_dense_mxfp8_bf16_256x128(
        A_u8, B_u8, SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
        M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles, grid_x, pdl, stream,
    )
