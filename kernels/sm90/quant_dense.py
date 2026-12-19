"""Hopper (sm_90a) dense 1x128 (lanes/late/fallback) and weight 128x128 block-FP8 quantizers.

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.sm90.common import (
    bf16_u16_to_f32,
    div_rn_f32,
    e8m0_from_amax,
    fabs_f32,
    fast_divmod_u32,
    fmax_f32,
    fp8_from_float,
    fp8x2_from_floats,
    fp8x4_from_floats,
    keep_live_i64,
    ldg128_nc_v4_u32,
    ldg32_nc_u32,
    ldg64_nc_v2_u32,
    mul_rn_f32,
    pdl_epilogue,
    pdl_prologue,
    ptr_to_i64,
    reduce_max_32lanes,
    reduce_max_8lanes_masked,
    stg128_v4_u32,
    stg16_u16,
    stg64_v2_u32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)

_THREADS = 256
_WARPS = _THREADS // 32

# Exact IEEE-754 bit patterns from fish-scales-ops 0.3.0
_FLOOR_F32_BITS = 0x2EDBE6FF      # float32(1e-10f)
_FLOOR_BF16_BITS = 0x2EDC0000     # float32(bf16(1e-10f)) = 1.000444171950221e-10f
_INV_448_BITS = 0x3B124925        # float32(1.0f / 448.0f)


@cute.jit
def _absmax_bf16x8_u32(
    w0: cutlass.Uint32, w1: cutlass.Uint32, w2: cutlass.Uint32, w3: cutlass.Uint32
):
    """Unpack 4 bf16x2 uint32 words into 8 fp32 values and balanced-tree absmax."""
    f0, f1 = unpack_bf16x2_to_f32_pair(w0)
    f2, f3 = unpack_bf16x2_to_f32_pair(w1)
    f4, f5 = unpack_bf16x2_to_f32_pair(w2)
    f6, f7 = unpack_bf16x2_to_f32_pair(w3)
    m01 = fmax_f32(fabs_f32(f0), fabs_f32(f1))
    m23 = fmax_f32(fabs_f32(f2), fabs_f32(f3))
    m45 = fmax_f32(fabs_f32(f4), fabs_f32(f5))
    m67 = fmax_f32(fabs_f32(f6), fabs_f32(f7))
    mx = fmax_f32(fmax_f32(m01, m23), fmax_f32(m45, m67))
    return f0, f1, f2, f3, f4, f5, f6, f7, mx


@cute.jit
def _absmax_only_bf16x8_u32(
    w0: cutlass.Uint32, w1: cutlass.Uint32, w2: cutlass.Uint32, w3: cutlass.Uint32
) -> cutlass.Float32:
    """Compute fp32 absmax of 4 bf16x2 words without keeping 8 fp32 values live."""
    f0, f1 = unpack_bf16x2_to_f32_pair(w0)
    mx = fmax_f32(fabs_f32(f0), fabs_f32(f1))
    f2, f3 = unpack_bf16x2_to_f32_pair(w1)
    mx = fmax_f32(mx, fmax_f32(fabs_f32(f2), fabs_f32(f3)))
    f4, f5 = unpack_bf16x2_to_f32_pair(w2)
    mx = fmax_f32(mx, fmax_f32(fabs_f32(f4), fabs_f32(f5)))
    f6, f7 = unpack_bf16x2_to_f32_pair(w3)
    mx = fmax_f32(mx, fmax_f32(fabs_f32(f6), fabs_f32(f7)))
    return mx


@cute.jit
def _quant_pack_bf16x4(w0: cutlass.Uint32, w1: cutlass.Uint32, qs: cutlass.Float32) -> cutlass.Uint32:
    """Unpack 2 bf16x2 words to fp32, scale by qs, and pack into fp8x4 uint32."""
    a0, a1 = unpack_bf16x2_to_f32_pair(w0)
    a2, a3 = unpack_bf16x2_to_f32_pair(w1)
    return fp8x4_from_floats(
        mul_rn_f32(a0, qs), mul_rn_f32(a1, qs), mul_rn_f32(a2, qs), mul_rn_f32(a3, qs)
    )


# =============================================================================
# 1. Dense 1x128 Lanes Kernel (16B LDG.128 / STG.128, 8 lanes/group, 1-wave PDL)
#    Serves both quantize_1x128 (use_ue8m0=False, 16B aligned) and
#    quantize_1x128_contract (16B aligned).
# =============================================================================

_LANES_THREADS = 256


@cute.jit
def _quantize_1x128_lanes_body(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    scales_f32: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    kg_mul: cutlass.Int32,
    kg_slo: cutlass.Int32,
    kg_shi: cutlass.Int32,
    pdl: cutlass.Int32,
    late_pdl: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(0 if late_pdl else 1))

    k_groups = K >> cutlass.Int32(7)
    m_pad64 = cutlass.Int64(m_pad)
    real_groups = M * k_groups
    num_groups = (m_pad * k_groups) if zero_pad_rows != cutlass.Int32(0) else real_groups

    sub = tidx & cutlass.Int32(7)
    sub_mask = cutlass.Uint32(0xFF) << cutlass.Uint32((tidx & cutlass.Int32(31)) & cutlass.Int32(24))
    floor_bits = cutlass.Uint32(_FLOOR_BF16_BITS) if bf16_floor != cutlass.Int32(0) else cutlass.Uint32(_FLOOR_F32_BITS)
    amax_floor = u32_as_float(floor_bits)

    stride = gdimx * cutlass.Int32(_LANES_THREADS >> 3)
    g = (bidx * cutlass.Int32(_LANES_THREADS) + tidx) >> cutlass.Int32(3)

    while g < num_groups:
        g64 = cutlass.Int64(g)
        u0 = cutlass.Uint32(0)
        u1 = cutlass.Uint32(0)
        u2 = cutlass.Uint32(0)
        u3 = cutlass.Uint32(0)
        v0 = cutlass.Uint32(0)
        v1 = cutlass.Uint32(0)
        v2 = cutlass.Uint32(0)
        v3 = cutlass.Uint32(0)
        if g < real_groups:
            in_u32_off = (g64 << cutlass.Int64(6)) + (cutlass.Int64(sub) << cutlass.Int64(3))
            u0, u1, u2, u3 = ldg128_nc_v4_u32(x_u32.iterator + in_u32_off)
            v0, v1, v2, v3 = ldg128_nc_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))

        # Overlap fast-divmod with the two LDG.128 loads in flight (zero 64-bit div!)
        m, kb = fast_divmod_u32(g, k_groups, kg_mul, kg_slo, kg_shi)
        scale_index = keep_live_i64(cutlass.Int64(kb) * m_pad64 + cutlass.Int64(m))

        if g >= real_groups:
            if sub == cutlass.Int32(0):
                scales_f32[scale_index] = cutlass.Float32(0.0)
        else:
            x0, x1, x2, x3, x4, x5, x6, x7, mx_a = _absmax_bf16x8_u32(u0, u1, u2, u3)
            if cutlass.const_expr(late_pdl):
                # Keep v0..v3 packed across reduce+div so ptxas stays at 39 regs (6 CTAs/SM) with pdl_epilogue.
                mx_b = _absmax_only_bf16x8_u32(v0, v1, v2, v3)
                amax = reduce_max_8lanes_masked(fmax_f32(mx_a, mx_b), sub_mask)
                amax = fmax_f32(amax, amax_floor)
                qs = div_rn_f32(cutlass.Float32(448.0), amax)
                o0 = fp8x4_from_floats(
                    mul_rn_f32(x0, qs), mul_rn_f32(x1, qs), mul_rn_f32(x2, qs), mul_rn_f32(x3, qs)
                )
                o1 = fp8x4_from_floats(
                    mul_rn_f32(x4, qs), mul_rn_f32(x5, qs), mul_rn_f32(x6, qs), mul_rn_f32(x7, qs)
                )
                o2 = _quant_pack_bf16x4(v0, v1, qs)
                o3 = _quant_pack_bf16x4(v2, v3, qs)
            else:
                x8, x9, x10, x11, x12, x13, x14, x15, mx_b = _absmax_bf16x8_u32(v0, v1, v2, v3)
                amax = reduce_max_8lanes_masked(fmax_f32(mx_a, mx_b), sub_mask)
                amax = fmax_f32(amax, amax_floor)
                qs = div_rn_f32(cutlass.Float32(448.0), amax)
                o0 = fp8x4_from_floats(
                    mul_rn_f32(x0, qs), mul_rn_f32(x1, qs), mul_rn_f32(x2, qs), mul_rn_f32(x3, qs)
                )
                o1 = fp8x4_from_floats(
                    mul_rn_f32(x4, qs), mul_rn_f32(x5, qs), mul_rn_f32(x6, qs), mul_rn_f32(x7, qs)
                )
                o2 = fp8x4_from_floats(
                    mul_rn_f32(x8, qs), mul_rn_f32(x9, qs), mul_rn_f32(x10, qs), mul_rn_f32(x11, qs)
                )
                o3 = fp8x4_from_floats(
                    mul_rn_f32(x12, qs), mul_rn_f32(x13, qs), mul_rn_f32(x14, qs), mul_rn_f32(x15, qs)
                )
            out_u32_off = (g64 << cutlass.Int64(5)) + (cutlass.Int64(sub) << cutlass.Int64(2))
            stg128_v4_u32(out_u32.iterator + out_u32_off, o0, o1, o2, o3)
            if sub == cutlass.Int32(0):
                scales_f32[scale_index] = div_rn_f32(cutlass.Float32(1.0), qs)
        g = g + stride
    if cutlass.const_expr(late_pdl):
        pdl_epilogue(pdl, tidx)


@cute.kernel
def _quantize_1x128_lanes_sm90_kernel(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    scales_f32: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    kg_mul: cutlass.Int32,
    kg_slo: cutlass.Int32,
    kg_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _quantize_1x128_lanes_body(
        x_u32, out_u32, scales_f32, M, K, m_pad, bf16_floor, zero_pad_rows, kg_mul, kg_slo, kg_shi, pdl, False
    )


@cute.kernel
def _quantize_1x128_lanes_late_sm90_kernel(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    scales_f32: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    kg_mul: cutlass.Int32,
    kg_slo: cutlass.Int32,
    kg_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _quantize_1x128_lanes_body(
        x_u32, out_u32, scales_f32, M, K, m_pad, bf16_floor, zero_pad_rows, kg_mul, kg_slo, kg_shi, pdl, True
    )


@cute.jit
def quantize_1x128_lanes_sm90(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    scales_f32: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    kg_mul: cutlass.Int32,
    kg_slo: cutlass.Int32,
    kg_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_lanes_sm90_kernel(
            x_u32, out_u32, scales_f32, M, K, m_pad, bf16_floor, zero_pad_rows, kg_mul, kg_slo, kg_shi, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_LANES_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _quantize_1x128_lanes_sm90_kernel(
            x_u32, out_u32, scales_f32, M, K, m_pad, bf16_floor, zero_pad_rows, kg_mul, kg_slo, kg_shi, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_LANES_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def quantize_1x128_lanes_late_sm90(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    scales_f32: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    kg_mul: cutlass.Int32,
    kg_slo: cutlass.Int32,
    kg_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_lanes_late_sm90_kernel(
            x_u32, out_u32, scales_f32, M, K, m_pad, bf16_floor, zero_pad_rows, kg_mul, kg_slo, kg_shi, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_LANES_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _quantize_1x128_lanes_late_sm90_kernel(
            x_u32, out_u32, scales_f32, M, K, m_pad, bf16_floor, zero_pad_rows, kg_mul, kg_slo, kg_shi, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_LANES_THREADS, 1, 1], stream=stream, use_pdl=False)

# =============================================================================
# 2. Dense 1x128 Fallback Kernel (4B bf16x2 loads, arbitrary even K, UE8M0 opt)
#    Serves misaligned 4B/8B views, non-128-multiple K (e.g. K=1002), and
#    use_ue8m0=True. Bitwise identical to lanes kernel on aligned K%128==0.
# =============================================================================

@cute.kernel
def _quantize_1x128_fallback_sm90_kernel(
    x_u16: cute.Tensor,       # [M * K] uint16 (bf16 bits, 2B aligned, arbitrary K)
    out_u8: cute.Tensor,      # [M * K] uint8
    scales_f32: cute.Tensor,  # [k_blocks * m_pad] float32 (K-major)
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    k_blocks = (K + cutlass.Int32(127)) >> cutlass.Int32(7)
    rows_total = m_pad if zero_pad_rows != cutlass.Int32(0) else M
    k_blocks64 = cutlass.Int64(k_blocks)
    n_warps = cutlass.Int64(gdimx) * cutlass.Int64(_WARPS)
    w = (cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)) >> cutlass.Int64(5)
    m = cutlass.Int32(w // k_blocks64)
    kb = cutlass.Int32(w - cutlass.Int64(m) * k_blocks64)
    dm = cutlass.Int32(n_warps // k_blocks64)
    dkb = cutlass.Int32(n_warps - cutlass.Int64(dm) * k_blocks64)

    floor_bits = cutlass.Uint32(_FLOOR_BF16_BITS) if bf16_floor != cutlass.Int32(0) else cutlass.Uint32(_FLOOR_F32_BITS)
    amax_floor = u32_as_float(floor_bits)
    m_pad64 = cutlass.Int64(m_pad)
    k64 = cutlass.Int64(K)
    x_addr = ptr_to_i64(x_u16.iterator)
    out_addr = ptr_to_i64(out_u8.iterator)
    is_vec4 = (
        ((K & cutlass.Int32(1)) == cutlass.Int32(0))
        and ((x_addr & cutlass.Int64(3)) == cutlass.Int64(0))
        and ((out_addr & cutlass.Int64(1)) == cutlass.Int64(0))
    )

    while m < rows_total:
        if m >= M:
            if lane == cutlass.Int32(0):
                scales_f32[cutlass.Int64(kb) * m_pad64 + cutlass.Int64(m)] = cutlass.Float32(0.0)
        else:
            col0 = (kb << cutlass.Int32(7)) + (lane << cutlass.Int32(1))
            col1 = col0 + cutlass.Int32(64)
            row_base = cutlass.Int64(m) * k64
            w0 = cutlass.Uint32(0)
            w1 = cutlass.Uint32(0)
            my_ax = cutlass.Float32(0.0)
            if is_vec4:
                if col0 < K:
                    w0 = ldg32_nc_u32(x_u16.iterator + row_base + cutlass.Int64(col0))
                    a0, a1 = unpack_bf16x2_to_f32_pair(w0)
                    my_ax = fmax_f32(fabs_f32(a0), fabs_f32(a1))
                if col1 < K:
                    w1 = ldg32_nc_u32(x_u16.iterator + row_base + cutlass.Int64(col1))
                    a2, a3 = unpack_bf16x2_to_f32_pair(w1)
                    my_ax = fmax_f32(my_ax, fmax_f32(fabs_f32(a2), fabs_f32(a3)))
            else:
                if col0 < K:
                    u0 = cutlass.Uint32(x_u16[row_base + cutlass.Int64(col0)])
                    u1 = cutlass.Uint32(0)
                    if col0 + cutlass.Int32(1) < K:
                        u1 = cutlass.Uint32(x_u16[row_base + cutlass.Int64(col0 + cutlass.Int32(1))])
                    w0 = u0 | (u1 << cutlass.Uint32(16))
                    a0, a1 = unpack_bf16x2_to_f32_pair(w0)
                    my_ax = fmax_f32(fabs_f32(a0), fabs_f32(a1))
                if col1 < K:
                    u2 = cutlass.Uint32(x_u16[row_base + cutlass.Int64(col1)])
                    u3 = cutlass.Uint32(0)
                    if col1 + cutlass.Int32(1) < K:
                        u3 = cutlass.Uint32(x_u16[row_base + cutlass.Int64(col1 + cutlass.Int32(1))])
                    w1 = u2 | (u3 << cutlass.Uint32(16))
                    a2, a3 = unpack_bf16x2_to_f32_pair(w1)
                    my_ax = fmax_f32(my_ax, fmax_f32(fabs_f32(a2), fabs_f32(a3)))

            amax = fmax_f32(reduce_max_32lanes(my_ax), amax_floor)
            qs = cutlass.Float32(0.0)
            if use_ue8m0 != cutlass.Int32(0):
                qs, ds, _ = e8m0_from_amax(amax, cutlass.Int32(1))
                if lane == cutlass.Int32(0):
                    scales_f32[cutlass.Int64(kb) * m_pad64 + cutlass.Int64(m)] = ds
            else:
                qs = div_rn_f32(cutlass.Float32(448.0), amax)
                if lane == cutlass.Int32(0):
                    scales_f32[cutlass.Int64(kb) * m_pad64 + cutlass.Int64(m)] = div_rn_f32(cutlass.Float32(1.0), qs)

            if is_vec4:
                if col0 < K:
                    b0, b1 = unpack_bf16x2_to_f32_pair(w0)
                    q01 = fp8x2_from_floats(mul_rn_f32(b0, qs), mul_rn_f32(b1, qs))
                    stg16_u16(out_u8.iterator + row_base + cutlass.Int64(col0), cutlass.Uint16(q01))
                if col1 < K:
                    b2, b3 = unpack_bf16x2_to_f32_pair(w1)
                    q23 = fp8x2_from_floats(mul_rn_f32(b2, qs), mul_rn_f32(b3, qs))
                    stg16_u16(out_u8.iterator + row_base + cutlass.Int64(col1), cutlass.Uint16(q23))
            else:
                if col0 < K:
                    b0, b1 = unpack_bf16x2_to_f32_pair(w0)
                    q01 = fp8x2_from_floats(mul_rn_f32(b0, qs), mul_rn_f32(b1, qs))
                    out_u8[row_base + cutlass.Int64(col0)] = cutlass.Uint8(q01 & cutlass.Uint32(0xFF))
                    if col0 + cutlass.Int32(1) < K:
                        out_u8[row_base + cutlass.Int64(col0 + cutlass.Int32(1))] = cutlass.Uint8(
                            (q01 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)
                        )
                if col1 < K:
                    b2, b3 = unpack_bf16x2_to_f32_pair(w1)
                    q23 = fp8x2_from_floats(mul_rn_f32(b2, qs), mul_rn_f32(b3, qs))
                    out_u8[row_base + cutlass.Int64(col1)] = cutlass.Uint8(q23 & cutlass.Uint32(0xFF))
                    if col1 + cutlass.Int32(1) < K:
                        out_u8[row_base + cutlass.Int64(col1 + cutlass.Int32(1))] = cutlass.Uint8(
                            (q23 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)
                        )
        kb = kb + dkb
        m = m + dm
        if kb >= k_blocks:
            kb = kb - k_blocks
            m = m + cutlass.Int32(1)


@cute.jit
def quantize_1x128_fallback_sm90(
    x_u16: cute.Tensor,
    out_u8: cute.Tensor,
    scales_f32: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_fallback_sm90_kernel(
            x_u16, out_u8, scales_f32, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _quantize_1x128_fallback_sm90_kernel(
            x_u16, out_u8, scales_f32, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=False)


# 2b. Dense 1x128 8-lanes/group fallback for K%128==0 with use_ue8m0=True or 8B-aligned views
@cute.kernel
def _quantize_1x128_fallback_lanes_sm90_kernel(
    x_u16: cute.Tensor,       # [M * K] uint16 (8B or 16B aligned, K % 128 == 0)
    out_u8: cute.Tensor,      # [M * K] uint8 (8B or 16B aligned)
    scales_f32: cute.Tensor,  # [k_blocks * m_pad] float32 (K-major)
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    k_blocks = K >> cutlass.Int32(7)
    rows_total = m_pad if zero_pad_rows != cutlass.Int32(0) else M
    k_blocks64 = cutlass.Int64(k_blocks)
    m_pad64 = cutlass.Int64(m_pad)
    k64 = cutlass.Int64(K)
    floor_bits = cutlass.Uint32(_FLOOR_BF16_BITS) if bf16_floor != cutlass.Int32(0) else cutlass.Uint32(_FLOOR_F32_BITS)
    amax_floor = u32_as_float(floor_bits)

    is_vec16 = (
        ((ptr_to_i64(x_u16.iterator) & cutlass.Int64(15)) == cutlass.Int64(0))
        and ((ptr_to_i64(out_u8.iterator) & cutlass.Int64(15)) == cutlass.Int64(0))
    )
    sub_lane = tidx & cutlass.Int32(7)
    sub_mask = cutlass.Uint32(0xFF) << cutlass.Uint32(tidx & cutlass.Int32(24))
    g_stride = cutlass.Int64(gdimx) * cutlass.Int64(_THREADS >> 3)
    g = (cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)) >> cutlass.Int64(3)
    m = cutlass.Int32(g // k_blocks64)
    kb = cutlass.Int32(g - cutlass.Int64(m) * k_blocks64)
    dm = cutlass.Int32(g_stride // k_blocks64)
    dkb = cutlass.Int32(g_stride - cutlass.Int64(dm) * k_blocks64)

    while m < rows_total:
        if m >= M:
            if sub_lane == cutlass.Int32(0):
                scales_f32[cutlass.Int64(kb) * m_pad64 + cutlass.Int64(m)] = cutlass.Float32(0.0)
        else:
            off_x = cutlass.Int64(m) * k64 + cutlass.Int64((kb << cutlass.Int32(7)) + (sub_lane << cutlass.Int32(4)))
            u0 = cutlass.Uint32(0)
            u1 = cutlass.Uint32(0)
            u2 = cutlass.Uint32(0)
            u3 = cutlass.Uint32(0)
            v0 = cutlass.Uint32(0)
            v1 = cutlass.Uint32(0)
            v2 = cutlass.Uint32(0)
            v3 = cutlass.Uint32(0)
            if is_vec16:
                u0, u1, u2, u3 = ldg128_nc_v4_u32(x_u16.iterator + off_x)
                v0, v1, v2, v3 = ldg128_nc_v4_u32(x_u16.iterator + off_x + cutlass.Int64(8))
            else:
                u0, u1 = ldg64_nc_v2_u32(x_u16.iterator + off_x)
                u2, u3 = ldg64_nc_v2_u32(x_u16.iterator + off_x + cutlass.Int64(4))
                v0, v1 = ldg64_nc_v2_u32(x_u16.iterator + off_x + cutlass.Int64(8))
                v2, v3 = ldg64_nc_v2_u32(x_u16.iterator + off_x + cutlass.Int64(12))

            x0, x1 = unpack_bf16x2_to_f32_pair(u0)
            mx = fmax_f32(fabs_f32(x0), fabs_f32(x1))
            x0, x1 = unpack_bf16x2_to_f32_pair(u1)
            mx = fmax_f32(mx, fmax_f32(fabs_f32(x0), fabs_f32(x1)))
            x0, x1 = unpack_bf16x2_to_f32_pair(u2)
            mx = fmax_f32(mx, fmax_f32(fabs_f32(x0), fabs_f32(x1)))
            x0, x1 = unpack_bf16x2_to_f32_pair(u3)
            mx = fmax_f32(mx, fmax_f32(fabs_f32(x0), fabs_f32(x1)))
            x0, x1 = unpack_bf16x2_to_f32_pair(v0)
            mx = fmax_f32(mx, fmax_f32(fabs_f32(x0), fabs_f32(x1)))
            x0, x1 = unpack_bf16x2_to_f32_pair(v1)
            mx = fmax_f32(mx, fmax_f32(fabs_f32(x0), fabs_f32(x1)))
            x0, x1 = unpack_bf16x2_to_f32_pair(v2)
            mx = fmax_f32(mx, fmax_f32(fabs_f32(x0), fabs_f32(x1)))
            x0, x1 = unpack_bf16x2_to_f32_pair(v3)
            mx = fmax_f32(mx, fmax_f32(fabs_f32(x0), fabs_f32(x1)))

            amax = fmax_f32(reduce_max_8lanes_masked(mx, sub_mask), amax_floor)
            qs = cutlass.Float32(0.0)
            if use_ue8m0 != cutlass.Int32(0):
                qs, ds, _ = e8m0_from_amax(amax, cutlass.Int32(1))
                if sub_lane == cutlass.Int32(0):
                    scales_f32[cutlass.Int64(kb) * m_pad64 + cutlass.Int64(m)] = ds
            else:
                qs = div_rn_f32(cutlass.Float32(448.0), amax)
                if sub_lane == cutlass.Int32(0):
                    scales_f32[cutlass.Int64(kb) * m_pad64 + cutlass.Int64(m)] = div_rn_f32(cutlass.Float32(1.0), qs)

            y0, y1 = unpack_bf16x2_to_f32_pair(u0)
            y2, y3 = unpack_bf16x2_to_f32_pair(u1)
            o0 = fp8x4_from_floats(mul_rn_f32(y0, qs), mul_rn_f32(y1, qs), mul_rn_f32(y2, qs), mul_rn_f32(y3, qs))
            y0, y1 = unpack_bf16x2_to_f32_pair(u2)
            y2, y3 = unpack_bf16x2_to_f32_pair(u3)
            o1 = fp8x4_from_floats(mul_rn_f32(y0, qs), mul_rn_f32(y1, qs), mul_rn_f32(y2, qs), mul_rn_f32(y3, qs))
            y0, y1 = unpack_bf16x2_to_f32_pair(v0)
            y2, y3 = unpack_bf16x2_to_f32_pair(v1)
            o2 = fp8x4_from_floats(mul_rn_f32(y0, qs), mul_rn_f32(y1, qs), mul_rn_f32(y2, qs), mul_rn_f32(y3, qs))
            y0, y1 = unpack_bf16x2_to_f32_pair(v2)
            y2, y3 = unpack_bf16x2_to_f32_pair(v3)
            o3 = fp8x4_from_floats(mul_rn_f32(y0, qs), mul_rn_f32(y1, qs), mul_rn_f32(y2, qs), mul_rn_f32(y3, qs))

            if is_vec16:
                stg128_v4_u32(out_u8.iterator + off_x, o0, o1, o2, o3)
            else:
                stg64_v2_u32(out_u8.iterator + off_x, o0, o1)
                stg64_v2_u32(out_u8.iterator + off_x + cutlass.Int64(8), o2, o3)
        kb = kb + dkb
        m = m + dm
        if kb >= k_blocks:
            kb = kb - k_blocks
            m = m + cutlass.Int32(1)


@cute.jit
def quantize_1x128_fallback_lanes_sm90(
    x_u16: cute.Tensor,
    out_u8: cute.Tensor,
    scales_f32: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_fallback_lanes_sm90_kernel(
            x_u16, out_u8, scales_f32, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _quantize_1x128_fallback_lanes_sm90_kernel(
            x_u16, out_u8, scales_f32, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=False)

# =============================================================================
# 3. Weight 128x128 Block Quantizer (256 threads/tile, arbitrary N and K)
#    Inclusive of all 128 rows (including row 127), exact bf16(1e-10f) floor,
#    supports both FP32 (sm_90 default) and UE8M0 scales.
# =============================================================================

@cute.kernel
def _quantize_128x128_sm90_kernel(
    w_u16: cute.Tensor,       # [N * K] uint16 (bf16 bits)
    out_u8: cute.Tensor,      # [N * K] uint8 (fp8 e4m3fn)
    scales_f32: cute.Tensor,  # [n_blocks * k_blocks] float32 (row-major)
    N: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    smem = cutlass.utils.SmemAllocator()
    s_max = smem.allocate_tensor(cutlass.Float32, cute.make_layout((_WARPS,)), byte_alignment=16)
    s_qs = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)), byte_alignment=16)

    n_blocks = (N + cutlass.Int32(127)) >> cutlass.Int32(7)
    k_blocks = (K + cutlass.Int32(127)) >> cutlass.Int32(7)
    total_tiles = n_blocks * k_blocks
    k64 = cutlass.Int64(K)
    amax_floor = u32_as_float(cutlass.Uint32(_FLOOR_BF16_BITS))

    tile = bidx
    while tile < total_tiles:
        nb = tile // k_blocks
        kb = tile - nb * k_blocks
        n0 = nb << cutlass.Int32(7)
        k0 = kb << cutlass.Int32(7)

        # Pass 1: cooperative amax across all 128 rows (8 warps x 16 rows/warp)
        my_ax = cutlass.Float32(0.0)
        ri = cutlass.Int32(0)
        while ri < cutlass.Int32(16):
            r = n0 + warp + (ri << cutlass.Int32(3))
            if r < N:
                row_off = cutlass.Int64(r) * k64 + cutlass.Int64(k0)
                for j in cutlass.range_constexpr(4):
                    c = cutlass.Int32(j * 32) + lane
                    if k0 + c < K:
                        val = bf16_u16_to_f32(w_u16[row_off + cutlass.Int64(c)])
                        my_ax = fmax_f32(my_ax, fabs_f32(val))
            ri = ri + cutlass.Int32(1)

        w_ax = reduce_max_32lanes(my_ax)
        if lane == cutlass.Int32(0):
            s_max[warp] = w_ax
        cute.arch.barrier()

        if tidx == cutlass.Int32(0):
            b_ax = s_max[0]
            for wi in cutlass.range_constexpr(1, _WARPS):
                b_ax = fmax_f32(b_ax, s_max[wi])
            b_ax = fmax_f32(b_ax, amax_floor)
            qs, ds, _ = e8m0_from_amax(b_ax, use_ue8m0)
            scales_f32[nb * k_blocks + kb] = ds
            s_qs[0] = qs
        cute.arch.barrier()

        qs_val = s_qs[0]
        # Pass 2: quantize and store all 128 rows
        ri2 = cutlass.Int32(0)
        while ri2 < cutlass.Int32(16):
            r = n0 + warp + (ri2 << cutlass.Int32(3))
            if r < N:
                row_off = cutlass.Int64(r) * k64 + cutlass.Int64(k0)
                for j in cutlass.range_constexpr(4):
                    c = cutlass.Int32(j * 32) + lane
                    if k0 + c < K:
                        val = bf16_u16_to_f32(w_u16[row_off + cutlass.Int64(c)])
                        out_u8[row_off + cutlass.Int64(c)] = fp8_from_float(mul_rn_f32(val, qs_val))
            ri2 = ri2 + cutlass.Int32(1)
        cute.arch.barrier()
        tile = tile + gdimx


@cute.jit
def quantize_128x128_sm90(
    w_u16: cute.Tensor,
    out_u8: cute.Tensor,
    scales_f32: cute.Tensor,
    N: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    grid_x: cutlass.Int32,
    stream: cuda.CUstream,
):
    _quantize_128x128_sm90_kernel(w_u16, out_u8, scales_f32, N, K, use_ue8m0).launch(
        grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream
    )


# =============================================================================
