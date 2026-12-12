"""NVIDIA H200 (sm_90a) CuTe-DSL block-FP8 quantization kernels (Stage H1).

Completely isolated under `kernels/sm90/` with zero imports from `kernels/sm120/`
or `kernels/common/`. Compiled offline via `build/aot_build.py --arch sm_90a`
with `--enable-tvm-ffi` and `use_tvm_ffi_env_stream=True`.

Bit-exact with fish-scales-ops 0.3.0:
  - Dense 1x128 FP32 (`quantize_1x128_lanes_sm90`, `quantize_1x128_fallback_sm90`):
      * `quantize_1x128`: floor=1e-10f (0x2EDBE6FF) & zero_pad_rows=1 if K%512==0,
        else floor=bf16(1e-10) (0x2EDC0000) & zero_pad_rows=0; qs=448/amax, dequant=1/qs.
      * `quantize_1x128_contract`: floor=bf16(1e-10) & zero_pad_rows=1 for every K%128==0;
        qs=448/amax, dequant=1/qs.
      * Scales are K-major: scales[kb * align(M, 4) + m].
  - Weight 128x128 (`quantize_128x128_sm90`):
      * Covers every row of every 128x128 block (including row 127 and partial edge tiles),
        floor=bf16(1e-10), supports both FP32 (sm_90 default) and UE8M0 scales.
  - MoE 1x128 FP32 quantizers (`grouped_gather`, `silu_grouped`, `sorted_gather_pair`,
    `sorted_gather_token`, `silu_sorted`):
      * Exact 0.3.0 MoE arithmetic: floor=1e-10f, qs=448/amax, dequant=amax*(1/448)
        (exact fp32 bits 0x3B124925), bf16x2 tanh.approx SiLU, skips slot/row < 0.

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
    fast_div_u32,
    fast_divmod_u32,
    fmax_f32,
    fp8_from_float,
    fp8x2_from_floats,
    fp8x4_from_floats,
    keep_live_i64,
    ldg32_nc_u32,
    ldg64_nc_v2_u32,
    ldg128_nc_v4_u32,
    mul_rn_f32,
    pdl_epilogue,
    pdl_epilogue_rethread,
    pdl_prologue,
    ptr_to_i64,
    reduce_max_8lanes_masked,
    reduce_max_16lanes,
    reduce_max_32lanes,
    shfl_idx_i32,
    silu2_mul_bf16x2,
    stg16_u16,
    stg32_u32,
    stg64_v2_u32,
    stg128_v4_u32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
    unpack_u64_to_u32_pair,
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
# 4. MoE Masked-Layout 1x128 Gather-Quantize (sm_90)
#    Exact 0.3.0: floor=1e-10f, qs=448/amax, dequant=amax*(1/448), skips slot<0.
# =============================================================================

@cute.kernel
def _quantize_1x128_grouped_gather_sm90_kernel(
    x_u32: cute.Tensor,         # [M * K // 2] uint32 (8B aligned)
    slot_of_flat: cute.Tensor,  # [n_pairs] int32
    out_u32: cute.Tensor,       # [G * m_cap * K // 4] uint32
    sfa_f32: cute.Tensor,       # [G * Kb * m_cap] float32
    n_pairs: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    kb_mul: cutlass.Int32,
    kb_slo: cutlass.Int32,
    kb_shi: cutlass.Int32,
    tk_mul: cutlass.Int32,
    tk_slo: cutlass.Int32,
    tk_shi: cutlass.Int32,
    mc_mul: cutlass.Int32,
    mc_slo: cutlass.Int32,
    mc_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    kb_cnt = K >> cutlass.Int32(7)
    kb_cnt64 = cutlass.Int64(kb_cnt)
    total_warps = n_pairs * kb_cnt
    n_warps = gdimx * cutlass.Int32(_WARPS)
    w = (bidx * cutlass.Int32(_THREADS) + tidx) >> cutlass.Int32(5)

    k_u32_64 = cutlass.Int64(K >> cutlass.Int32(1))
    k_q64 = cutlass.Int64(K >> cutlass.Int32(2))
    m_cap64 = cutlass.Int64(m_cap)
    floor_v = u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
    inv448 = u32_as_float(cutlass.Uint32(_INV_448_BITS))

    while w < total_warps:
        i, kb = fast_divmod_u32(w, kb_cnt, kb_mul, kb_slo, kb_shi)
        slot = slot_of_flat[i]
        src = fast_div_u32(i, tk_mul, tk_slo, tk_shi)
        col_q = (cutlass.Int64(kb) << cutlass.Int64(5)) + cutlass.Int64(lane)
        lo_u32, hi_u32 = ldg64_nc_v2_u32(x_u32.iterator + cutlass.Int64(src) * k_u32_64 + (col_q << cutlass.Int64(1)))
        x0, x1 = unpack_bf16x2_to_f32_pair(lo_u32)
        x2, x3 = unpack_bf16x2_to_f32_pair(hi_u32)
        my_ax = fmax_f32(fmax_f32(fabs_f32(x0), fabs_f32(x1)), fmax_f32(fabs_f32(x2), fabs_f32(x3)))
        amax = fmax_f32(reduce_max_32lanes(my_ax), floor_v)
        qs = div_rn_f32(cutlass.Float32(448.0), amax)
        dequant = mul_rn_f32(amax, inv448)
        fp_word = fp8x4_from_floats(
            mul_rn_f32(x0, qs), mul_rn_f32(x1, qs), mul_rn_f32(x2, qs), mul_rn_f32(x3, qs)
        )
        if slot >= cutlass.Int32(0):
            out_u32[cutlass.Int64(slot) * k_q64 + col_q] = fp_word
            if lane == cutlass.Int32(0):
                g, m_in = fast_divmod_u32(slot, m_cap, mc_mul, mc_slo, mc_shi)
                sfa_f32[(cutlass.Int64(g) * kb_cnt64 + cutlass.Int64(kb)) * m_cap64 + cutlass.Int64(m_in)] = dequant
        w = w + n_warps


@cute.jit
def quantize_1x128_grouped_gather_sm90(
    x_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_u32: cute.Tensor,
    sfa_f32: cute.Tensor,
    n_pairs: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    kb_mul: cutlass.Int32,
    kb_slo: cutlass.Int32,
    kb_shi: cutlass.Int32,
    tk_mul: cutlass.Int32,
    tk_slo: cutlass.Int32,
    tk_shi: cutlass.Int32,
    mc_mul: cutlass.Int32,
    mc_slo: cutlass.Int32,
    mc_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_grouped_gather_sm90_kernel(
            x_u32, slot_of_flat, out_u32, sfa_f32, n_pairs, m_cap, K,
            kb_mul, kb_slo, kb_shi, tk_mul, tk_slo, tk_shi, mc_mul, mc_slo, mc_shi, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _quantize_1x128_grouped_gather_sm90_kernel(
            x_u32, slot_of_flat, out_u32, sfa_f32, n_pairs, m_cap, K,
            kb_mul, kb_slo, kb_shi, tk_mul, tk_slo, tk_shi, mc_mul, mc_slo, mc_shi, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=False)


# =============================================================================
# 5. MoE Masked-Layout 1x128 SwiGLU-Requantize (sm_90)
# =============================================================================

@cute.kernel
def _silu_chunk_mul_quantize_1x128_grouped_sm90_kernel(
    gu_u32: cute.Tensor,        # [G * m_cap * 2 * INTER // 2] uint32 (8B aligned)
    slot_of_flat: cute.Tensor,  # [n_pairs] int32
    out_u32: cute.Tensor,       # [G * m_cap * INTER // 4] uint32
    sfa_f32: cute.Tensor,       # [G * Kb * m_cap] float32
    n_pairs: cutlass.Int32,
    m_cap: cutlass.Int32,
    inter: cutlass.Int32,
    kb_mul: cutlass.Int32,
    kb_slo: cutlass.Int32,
    kb_shi: cutlass.Int32,
    mc_mul: cutlass.Int32,
    mc_slo: cutlass.Int32,
    mc_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    kb_cnt = inter >> cutlass.Int32(7)
    kb_cnt64 = cutlass.Int64(kb_cnt)
    total_warps = n_pairs * kb_cnt
    n_warps = gdimx * cutlass.Int32(_WARPS)
    w = (bidx * cutlass.Int32(_THREADS) + tidx) >> cutlass.Int32(5)

    k_u32_64 = cutlass.Int64(inter >> cutlass.Int32(1))
    gu_row_u32_64 = k_u32_64 << cutlass.Int64(1)
    k_q64 = cutlass.Int64(inter >> cutlass.Int32(2))
    m_cap64 = cutlass.Int64(m_cap)
    floor_v = u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
    inv448 = u32_as_float(cutlass.Uint32(_INV_448_BITS))

    while w < total_warps:
        i, kb = fast_divmod_u32(w, kb_cnt, kb_mul, kb_slo, kb_shi)
        slot = slot_of_flat[i]
        if slot >= cutlass.Int32(0):
            col_q = (cutlass.Int64(kb) << cutlass.Int64(5)) + cutlass.Int64(lane)
            g_off = cutlass.Int64(slot) * gu_row_u32_64 + (col_q << cutlass.Int64(1))
            g0, g1 = ldg64_nc_v2_u32(gu_u32.iterator + g_off)
            u0, u1 = ldg64_nc_v2_u32(gu_u32.iterator + g_off + k_u32_64)
            h0, h1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g0, u0))
            h2, h3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g1, u1))
            my_ax = fmax_f32(fmax_f32(fabs_f32(h0), fabs_f32(h1)), fmax_f32(fabs_f32(h2), fabs_f32(h3)))
            amax = fmax_f32(reduce_max_32lanes(my_ax), floor_v)
            qs = div_rn_f32(cutlass.Float32(448.0), amax)
            dequant = mul_rn_f32(amax, inv448)
            fp_word = fp8x4_from_floats(
                mul_rn_f32(h0, qs), mul_rn_f32(h1, qs), mul_rn_f32(h2, qs), mul_rn_f32(h3, qs)
            )
            out_u32[cutlass.Int64(slot) * k_q64 + col_q] = fp_word
            if lane == cutlass.Int32(0):
                g, m_in = fast_divmod_u32(slot, m_cap, mc_mul, mc_slo, mc_shi)
                sfa_f32[(cutlass.Int64(g) * kb_cnt64 + cutlass.Int64(kb)) * m_cap64 + cutlass.Int64(m_in)] = dequant
        w = w + n_warps


@cute.jit
def silu_chunk_mul_quantize_1x128_grouped_sm90(
    gu_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_u32: cute.Tensor,
    sfa_f32: cute.Tensor,
    n_pairs: cutlass.Int32,
    m_cap: cutlass.Int32,
    inter: cutlass.Int32,
    kb_mul: cutlass.Int32,
    kb_slo: cutlass.Int32,
    kb_shi: cutlass.Int32,
    mc_mul: cutlass.Int32,
    mc_slo: cutlass.Int32,
    mc_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _silu_chunk_mul_quantize_1x128_grouped_sm90_kernel(
            gu_u32, slot_of_flat, out_u32, sfa_f32, n_pairs, m_cap, inter,
            kb_mul, kb_slo, kb_shi, mc_mul, mc_slo, mc_shi, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _silu_chunk_mul_quantize_1x128_grouped_sm90_kernel(
            gu_u32, slot_of_flat, out_u32, sfa_f32, n_pairs, m_cap, inter,
            kb_mul, kb_slo, kb_shi, mc_mul, mc_slo, mc_shi, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=False)


# =============================================================================
# 6. MoE Sorted-Layout 1x128 Gather-Quantize — Pair Form (M < 32 tokens)
#    One warp per (routed pair, 128-K block), 8B LDG.64, 4B STG.32, PDL.
#    Overlaps x load with flat_to_sorted[i] (r < 0 checked right before stores).
# =============================================================================

@cute.kernel
def _quantize_1x128_sorted_gather_pair_sm90_kernel(
    x_u32: cute.Tensor,           # [M * K // 2] uint32 (8B aligned)
    flat_to_sorted: cute.Tensor,  # [n_pairs] int32
    out_u32: cute.Tensor,         # [P_max * K // 4] uint32 (4B aligned)
    sfa_f32: cute.Tensor,         # [Kb * sfa_ld] float32
    n_pairs: cutlass.Int32,
    sfa_ld: cutlass.Int32,
    K: cutlass.Int32,
    kb_mul: cutlass.Int32,
    kb_slo: cutlass.Int32,
    kb_shi: cutlass.Int32,
    tk_mul: cutlass.Int32,
    tk_slo: cutlass.Int32,
    tk_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    kb_cnt = K >> cutlass.Int32(7)
    total_warps = n_pairs * kb_cnt
    n_warps = gdimx * cutlass.Int32(_WARPS)
    w = (bidx * cutlass.Int32(_THREADS) + tidx) >> cutlass.Int32(5)

    k_u32_64 = cutlass.Int64(K >> cutlass.Int32(1))
    k_q64 = cutlass.Int64(K >> cutlass.Int32(2))
    sfa_ld64 = cutlass.Int64(sfa_ld)
    floor_v = u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
    inv448 = u32_as_float(cutlass.Uint32(_INV_448_BITS))

    while w < total_warps:
        i, kb = fast_divmod_u32(w, kb_cnt, kb_mul, kb_slo, kb_shi)
        r = flat_to_sorted[i]
        # Issue x load immediately so it overlaps flat_to_sorted[i] latency (r<0 checked at stores)
        token = fast_div_u32(i, tk_mul, tk_slo, tk_shi)
        col_q = (cutlass.Int64(kb) << cutlass.Int64(5)) + cutlass.Int64(lane)
        lo_u32, hi_u32 = ldg64_nc_v2_u32(x_u32.iterator + cutlass.Int64(token) * k_u32_64 + (col_q << cutlass.Int64(1)))
        x0, x1 = unpack_bf16x2_to_f32_pair(lo_u32)
        x2, x3 = unpack_bf16x2_to_f32_pair(hi_u32)
        my_ax = fmax_f32(fmax_f32(fabs_f32(x0), fabs_f32(x1)), fmax_f32(fabs_f32(x2), fabs_f32(x3)))
        amax = fmax_f32(reduce_max_32lanes(my_ax), floor_v)
        qs = div_rn_f32(cutlass.Float32(448.0), amax)
        dequant = mul_rn_f32(amax, inv448)
        fp_word = fp8x4_from_floats(
            mul_rn_f32(x0, qs), mul_rn_f32(x1, qs), mul_rn_f32(x2, qs), mul_rn_f32(x3, qs)
        )
        if r >= cutlass.Int32(0):
            out_u32[cutlass.Int64(r) * k_q64 + col_q] = fp_word
            if lane == cutlass.Int32(0):
                sfa_f32[cutlass.Int64(kb) * sfa_ld64 + cutlass.Int64(r)] = dequant
        w = w + n_warps


@cute.jit
def quantize_1x128_sorted_gather_pair_sm90(
    x_u32: cute.Tensor,
    flat_to_sorted: cute.Tensor,
    out_u32: cute.Tensor,
    sfa_f32: cute.Tensor,
    n_pairs: cutlass.Int32,
    sfa_ld: cutlass.Int32,
    K: cutlass.Int32,
    kb_mul: cutlass.Int32,
    kb_slo: cutlass.Int32,
    kb_shi: cutlass.Int32,
    tk_mul: cutlass.Int32,
    tk_slo: cutlass.Int32,
    tk_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_sorted_gather_pair_sm90_kernel(
            x_u32, flat_to_sorted, out_u32, sfa_f32, n_pairs, sfa_ld, K,
            kb_mul, kb_slo, kb_shi, tk_mul, tk_slo, tk_shi, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _quantize_1x128_sorted_gather_pair_sm90_kernel(
            x_u32, flat_to_sorted, out_u32, sfa_f32, n_pairs, sfa_ld, K,
            kb_mul, kb_slo, kb_shi, tk_mul, tk_slo, tk_shi, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=False)


# =============================================================================
# 7. MoE Sorted-Layout 1x128 Gather-Quantize — Token-Scatter Form (M >= 32)
#    Reads each token row ONCE (16B LDG.128 when vec16=1 else two 8B LDG.64),
#    quantizes 256 elems/step across 2x16 lanes, scatters 8B STG.64 + scale to
#    all topk sorted rows. Bit-identical to pair form on every routed row.
# =============================================================================

_TOKEN_GATHER_THREADS = 128
_TOKEN_GATHER_WARPS = _TOKEN_GATHER_THREADS // 32


@cute.jit
def _quantize_1x128_sorted_gather_token_body(
    x_u32: cute.Tensor,           # [M * K // 2] uint32 (8B or 16B aligned)
    flat_to_sorted: cute.Tensor,  # [n_pairs] int32
    out_u32: cute.Tensor,         # [P_max * K // 4] uint32 (8B aligned)
    sfa_f32: cute.Tensor,         # [Kb * sfa_ld] float32
    n_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    sfa_ld: cutlass.Int32,
    K: cutlass.Int32,
    steps_per_chunk: cutlass.Int32,
    log2_chunks: cutlass.Int32,
    pairs_per_group: cutlass.Int32,
    log2_groups: cutlass.Int32,
    n_items: cutlass.Int32,
    vec16: cutlass.Int32,
    pdl: cutlass.Int32,
    late_pdl: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(0 if late_pdl else 1))

    lane = tidx & cutlass.Int32(31)
    half = lane >> cutlass.Int32(4)
    n_steps = (K + cutlass.Int32(255)) >> cutlass.Int32(8)
    group_mask = (cutlass.Int32(1) << log2_groups) - cutlass.Int32(1)
    chunk_mask = (cutlass.Int32(1) << log2_chunks) - cutlass.Int32(1)
    tok_shift = log2_groups + log2_chunks

    k_u32_stride = cutlass.Int64(K >> cutlass.Int32(1))
    k_out_stride = cutlass.Int64(K >> cutlass.Int32(2))
    sfa_ld64 = cutlass.Int64(sfa_ld)
    floor_v = u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
    inv448 = u32_as_float(cutlass.Uint32(_INV_448_BITS))

    n_warps = gdimx * cutlass.Int32(_TOKEN_GATHER_WARPS)
    item = (bidx * cutlass.Int32(_TOKEN_GATHER_THREADS) + tidx) >> cutlass.Int32(5)

    while item < n_items:
        group = item & group_mask
        chunk = (item >> log2_groups) & chunk_mask
        token = item >> tok_shift

        step_begin = chunk * steps_per_chunk
        step_end = step_begin + steps_per_chunk
        if step_end > n_steps:
            step_end = n_steps
        p_begin = group * pairs_per_group
        p_end = p_begin + pairs_per_group
        if p_end > topk:
            p_end = topk

        if step_begin < step_end and p_begin < p_end:
            p_cnt = p_end - p_begin
            pair0 = token * topk
            my_row = cutlass.Int32(-1)
            if lane < p_cnt and (pair0 + p_begin + lane) < n_pairs:
                my_row = flat_to_sorted[pair0 + p_begin + lane]

            xrow_u32 = cutlass.Int64(token) * k_u32_stride
            is_half0 = (lane & cutlass.Int32(15)) == cutlass.Int32(0)
            s = step_begin
            # Paired 2-step fast loop: overlap 2x LDG.128 loads & amortize shfl_idx_i32 across 2 steps
            while s + cutlass.Int32(1) < step_end:
                k0 = (s << cutlass.Int32(8)) + (lane << cutlass.Int32(3))
                k1 = k0 + cutlass.Int32(256)
                v0_ok = k0 < K
                v1_ok = k1 < K
                a0 = cutlass.Uint32(0)
                a1 = cutlass.Uint32(0)
                a2 = cutlass.Uint32(0)
                a3 = cutlass.Uint32(0)
                b0 = cutlass.Uint32(0)
                b1 = cutlass.Uint32(0)
                b2 = cutlass.Uint32(0)
                b3 = cutlass.Uint32(0)
                if vec16 != cutlass.Int32(0):
                    if v0_ok:
                        a0, a1, a2, a3 = ldg128_nc_v4_u32(x_u32.iterator + xrow_u32 + cutlass.Int64(k0 >> cutlass.Int32(1)))
                    if v1_ok:
                        b0, b1, b2, b3 = ldg128_nc_v4_u32(x_u32.iterator + xrow_u32 + cutlass.Int64(k1 >> cutlass.Int32(1)))
                else:
                    if v0_ok:
                        xoff0 = xrow_u32 + cutlass.Int64(k0 >> cutlass.Int32(1))
                        a0, a1 = ldg64_nc_v2_u32(x_u32.iterator + xoff0)
                        a2, a3 = ldg64_nc_v2_u32(x_u32.iterator + xoff0 + cutlass.Int64(2))
                    if v1_ok:
                        xoff1 = xrow_u32 + cutlass.Int64(k1 >> cutlass.Int32(1))
                        b0, b1 = ldg64_nc_v2_u32(x_u32.iterator + xoff1)
                        b2, b3 = ldg64_nc_v2_u32(x_u32.iterator + xoff1 + cutlass.Int64(2))

                f0, f1, f2, f3, f4, f5, f6, f7, ax0 = _absmax_bf16x8_u32(a0, a1, a2, a3)
                am0 = fmax_f32(reduce_max_16lanes(ax0), floor_v)
                qs0 = div_rn_f32(cutlass.Float32(448.0), am0)
                dq0 = mul_rn_f32(am0, inv448)
                q00 = fp8x4_from_floats(mul_rn_f32(f0, qs0), mul_rn_f32(f1, qs0), mul_rn_f32(f2, qs0), mul_rn_f32(f3, qs0))
                q01 = fp8x4_from_floats(mul_rn_f32(f4, qs0), mul_rn_f32(f5, qs0), mul_rn_f32(f6, qs0), mul_rn_f32(f7, qs0))

                g0, g1, g2, g3, g4, g5, g6, g7, ax1 = _absmax_bf16x8_u32(b0, b1, b2, b3)
                am1 = fmax_f32(reduce_max_16lanes(ax1), floor_v)
                qs1 = div_rn_f32(cutlass.Float32(448.0), am1)
                dq1 = mul_rn_f32(am1, inv448)
                q10 = fp8x4_from_floats(mul_rn_f32(g0, qs1), mul_rn_f32(g1, qs1), mul_rn_f32(g2, qs1), mul_rn_f32(g3, qs1))
                q11 = fp8x4_from_floats(mul_rn_f32(g4, qs1), mul_rn_f32(g5, qs1), mul_rn_f32(g6, qs1), mul_rn_f32(g7, qs1))

                kb0 = (s << cutlass.Int32(1)) + half
                kb1 = kb0 + cutlass.Int32(2)
                kc0 = cutlass.Int64(k0 >> cutlass.Int32(2))
                kc1 = kc0 + cutlass.Int64(64)
                sb0 = cutlass.Int64(kb0) * sfa_ld64
                sb1 = cutlass.Int64(kb1) * sfa_ld64

                p = cutlass.Int32(0)
                while p < p_cnt:
                    r = shfl_idx_i32(my_row, p)
                    if p >= cutlass.Int32(32):
                        idx_p = pair0 + p_begin + p
                        r = flat_to_sorted[idx_p] if idx_p < n_pairs else cutlass.Int32(-1)
                    if r >= cutlass.Int32(0):
                        r64 = cutlass.Int64(r)
                        row_base = r64 * k_out_stride
                        if v0_ok:
                            stg64_v2_u32(out_u32.iterator + row_base + kc0, q00, q01)
                            if is_half0:
                                sfa_f32[sb0 + r64] = dq0
                        if v1_ok:
                            stg64_v2_u32(out_u32.iterator + row_base + kc1, q10, q11)
                            if is_half0:
                                sfa_f32[sb1 + r64] = dq1
                    p = p + cutlass.Int32(1)
                s = s + cutlass.Int32(2)

            while s < step_end:
                k = (s << cutlass.Int32(8)) + (lane << cutlass.Int32(3))
                valid = k < K
                w0 = cutlass.Uint32(0)
                w1 = cutlass.Uint32(0)
                w2 = cutlass.Uint32(0)
                w3 = cutlass.Uint32(0)
                if valid:
                    x_off = xrow_u32 + cutlass.Int64(k >> cutlass.Int32(1))
                    if vec16 != cutlass.Int32(0):
                        w0, w1, w2, w3 = ldg128_nc_v4_u32(x_u32.iterator + x_off)
                    else:
                        w0, w1 = ldg64_nc_v2_u32(x_u32.iterator + x_off)
                        w2, w3 = ldg64_nc_v2_u32(x_u32.iterator + x_off + cutlass.Int64(2))

                f0, f1, f2, f3, f4, f5, f6, f7, my_ax = _absmax_bf16x8_u32(w0, w1, w2, w3)
                amax = fmax_f32(reduce_max_16lanes(my_ax), floor_v)
                qs = div_rn_f32(cutlass.Float32(448.0), amax)
                dequant = mul_rn_f32(amax, inv448)
                q0 = fp8x4_from_floats(
                    mul_rn_f32(f0, qs), mul_rn_f32(f1, qs), mul_rn_f32(f2, qs), mul_rn_f32(f3, qs)
                )
                q1 = fp8x4_from_floats(
                    mul_rn_f32(f4, qs), mul_rn_f32(f5, qs), mul_rn_f32(f6, qs), mul_rn_f32(f7, qs)
                )
                kb = (s << cutlass.Int32(1)) + half
                k_out_col = cutlass.Int64(k >> cutlass.Int32(2))
                sb = cutlass.Int64(kb) * sfa_ld64

                p = cutlass.Int32(0)
                while p < p_cnt:
                    r = shfl_idx_i32(my_row, p)
                    if p >= cutlass.Int32(32):
                        idx_p = pair0 + p_begin + p
                        r = flat_to_sorted[idx_p] if idx_p < n_pairs else cutlass.Int32(-1)
                    if r >= cutlass.Int32(0):
                        if valid:
                            stg64_v2_u32(out_u32.iterator + cutlass.Int64(r) * k_out_stride + k_out_col, q0, q1)
                            if is_half0:
                                sfa_f32[sb + cutlass.Int64(r)] = dequant
                    p = p + cutlass.Int32(1)
                s = s + cutlass.Int32(1)
        item = item + n_warps
    if cutlass.const_expr(late_pdl):
        pdl_epilogue_rethread(pdl)


@cute.kernel
def _quantize_1x128_sorted_gather_token_sm90_kernel(
    x_u32: cute.Tensor,
    flat_to_sorted: cute.Tensor,
    out_u32: cute.Tensor,
    sfa_f32: cute.Tensor,
    n_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    sfa_ld: cutlass.Int32,
    K: cutlass.Int32,
    steps_per_chunk: cutlass.Int32,
    log2_chunks: cutlass.Int32,
    pairs_per_group: cutlass.Int32,
    log2_groups: cutlass.Int32,
    n_items: cutlass.Int32,
    vec16: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _quantize_1x128_sorted_gather_token_body(
        x_u32, flat_to_sorted, out_u32, sfa_f32, n_pairs, topk, sfa_ld, K,
        steps_per_chunk, log2_chunks, pairs_per_group, log2_groups, n_items, vec16, pdl, False,
    )


@cute.kernel
def _quantize_1x128_sorted_gather_token_late_sm90_kernel(
    x_u32: cute.Tensor,
    flat_to_sorted: cute.Tensor,
    out_u32: cute.Tensor,
    sfa_f32: cute.Tensor,
    n_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    sfa_ld: cutlass.Int32,
    K: cutlass.Int32,
    steps_per_chunk: cutlass.Int32,
    log2_chunks: cutlass.Int32,
    pairs_per_group: cutlass.Int32,
    log2_groups: cutlass.Int32,
    n_items: cutlass.Int32,
    vec16: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _quantize_1x128_sorted_gather_token_body(
        x_u32, flat_to_sorted, out_u32, sfa_f32, n_pairs, topk, sfa_ld, K,
        steps_per_chunk, log2_chunks, pairs_per_group, log2_groups, n_items, vec16, pdl, True,
    )


@cute.jit
def quantize_1x128_sorted_gather_token_sm90(
    x_u32: cute.Tensor,
    flat_to_sorted: cute.Tensor,
    out_u32: cute.Tensor,
    sfa_f32: cute.Tensor,
    n_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    sfa_ld: cutlass.Int32,
    K: cutlass.Int32,
    steps_per_chunk: cutlass.Int32,
    log2_chunks: cutlass.Int32,
    pairs_per_group: cutlass.Int32,
    log2_groups: cutlass.Int32,
    n_items: cutlass.Int32,
    vec16: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_sorted_gather_token_sm90_kernel(
            x_u32, flat_to_sorted, out_u32, sfa_f32, n_pairs, topk, sfa_ld, K,
            steps_per_chunk, log2_chunks, pairs_per_group, log2_groups, n_items, vec16, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_TOKEN_GATHER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _quantize_1x128_sorted_gather_token_sm90_kernel(
            x_u32, flat_to_sorted, out_u32, sfa_f32, n_pairs, topk, sfa_ld, K,
            steps_per_chunk, log2_chunks, pairs_per_group, log2_groups, n_items, vec16, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_TOKEN_GATHER_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def quantize_1x128_sorted_gather_token_late_sm90(
    x_u32: cute.Tensor,
    flat_to_sorted: cute.Tensor,
    out_u32: cute.Tensor,
    sfa_f32: cute.Tensor,
    n_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    sfa_ld: cutlass.Int32,
    K: cutlass.Int32,
    steps_per_chunk: cutlass.Int32,
    log2_chunks: cutlass.Int32,
    pairs_per_group: cutlass.Int32,
    log2_groups: cutlass.Int32,
    n_items: cutlass.Int32,
    vec16: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_sorted_gather_token_late_sm90_kernel(
            x_u32, flat_to_sorted, out_u32, sfa_f32, n_pairs, topk, sfa_ld, K,
            steps_per_chunk, log2_chunks, pairs_per_group, log2_groups, n_items, vec16, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_TOKEN_GATHER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _quantize_1x128_sorted_gather_token_late_sm90_kernel(
            x_u32, flat_to_sorted, out_u32, sfa_f32, n_pairs, topk, sfa_ld, K,
            steps_per_chunk, log2_chunks, pairs_per_group, log2_groups, n_items, vec16, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_TOKEN_GATHER_THREADS, 1, 1], stream=stream, use_pdl=False)


# =============================================================================
# 8. MoE Sorted-Layout 1x128 SwiGLU-Requantize (sm_90)
# =============================================================================

@cute.kernel
def _silu_chunk_mul_quantize_1x128_sorted_sm90_kernel(
    gu_u32: cute.Tensor,          # [P_max * 2 * INTER // 2] uint32 (8B aligned)
    flat_to_sorted: cute.Tensor,  # [n_pairs] int32
    out_u32: cute.Tensor,         # [P_max * INTER // 4] uint32
    sfa_f32: cute.Tensor,         # [Kb * sfa_ld] float32
    n_pairs: cutlass.Int32,
    sfa_ld: cutlass.Int32,
    inter: cutlass.Int32,
    kb_mul: cutlass.Int32,
    kb_slo: cutlass.Int32,
    kb_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    kb_cnt = inter >> cutlass.Int32(7)
    total_warps = n_pairs * kb_cnt
    n_warps = gdimx * cutlass.Int32(_WARPS)
    w = (bidx * cutlass.Int32(_THREADS) + tidx) >> cutlass.Int32(5)

    k_u32_64 = cutlass.Int64(inter >> cutlass.Int32(1))
    gu_row_u32_64 = k_u32_64 << cutlass.Int64(1)
    k_q64 = cutlass.Int64(inter >> cutlass.Int32(2))
    sfa_ld64 = cutlass.Int64(sfa_ld)
    floor_v = u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
    inv448 = u32_as_float(cutlass.Uint32(_INV_448_BITS))

    while w < total_warps:
        i, kb = fast_divmod_u32(w, kb_cnt, kb_mul, kb_slo, kb_shi)
        r = flat_to_sorted[i]
        if r >= cutlass.Int32(0):
            col_q = (cutlass.Int64(kb) << cutlass.Int64(5)) + cutlass.Int64(lane)
            g_off = cutlass.Int64(r) * gu_row_u32_64 + (col_q << cutlass.Int64(1))
            g0, g1 = ldg64_nc_v2_u32(gu_u32.iterator + g_off)
            u0, u1 = ldg64_nc_v2_u32(gu_u32.iterator + g_off + k_u32_64)
            h0, h1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g0, u0))
            h2, h3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g1, u1))
            my_ax = fmax_f32(fmax_f32(fabs_f32(h0), fabs_f32(h1)), fmax_f32(fabs_f32(h2), fabs_f32(h3)))
            amax = fmax_f32(reduce_max_32lanes(my_ax), floor_v)
            qs = div_rn_f32(cutlass.Float32(448.0), amax)
            dequant = mul_rn_f32(amax, inv448)
            fp_word = fp8x4_from_floats(
                mul_rn_f32(h0, qs), mul_rn_f32(h1, qs), mul_rn_f32(h2, qs), mul_rn_f32(h3, qs)
            )
            out_u32[cutlass.Int64(r) * k_q64 + col_q] = fp_word
            if lane == cutlass.Int32(0):
                sfa_f32[cutlass.Int64(kb) * sfa_ld64 + cutlass.Int64(r)] = dequant
        w = w + n_warps


@cute.jit
def silu_chunk_mul_quantize_1x128_sorted_sm90(
    gu_u32: cute.Tensor,
    flat_to_sorted: cute.Tensor,
    out_u32: cute.Tensor,
    sfa_f32: cute.Tensor,
    n_pairs: cutlass.Int32,
    sfa_ld: cutlass.Int32,
    inter: cutlass.Int32,
    kb_mul: cutlass.Int32,
    kb_slo: cutlass.Int32,
    kb_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _silu_chunk_mul_quantize_1x128_sorted_sm90_kernel(
            gu_u32, flat_to_sorted, out_u32, sfa_f32, n_pairs, sfa_ld, inter, kb_mul, kb_slo, kb_shi, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _silu_chunk_mul_quantize_1x128_sorted_sm90_kernel(
            gu_u32, flat_to_sorted, out_u32, sfa_f32, n_pairs, sfa_ld, inter, kb_mul, kb_slo, kb_shi, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=False)


# =============================================================================
# S2 (dense SwiGLU, H200): SiLU(gate) * up + 1x128 FP8 quantize with keel's V2 numerics
# (appended at the end of the file so the line numbers of every existing kernel stay the same)
#
# gu [M, 2I] bf16 = gate | up (keel's chunked layout) -> xq [M, I] e4m3, sx [I/128][align4(M)] fp32 (M fastest,
# rows [M, align4(M)) zero). Bit-identical to keel's two sm_90 kernels (kernels/fso/fso_api.cu
# sm90_silu_mul_quantize_1x128_kernel, silu_mul_quantize_hw_kernel<0>): silu_form 0 = the exp form keel uses at
# M < 32, 1 = the tanh form it uses at M >= 32; bf16 h; amax = max |h| (max.f32, NaN dropped), floor bf16(1e-10),
# qs = div.rn(448, amax), dequant = div.rn(1, qs), e4m3 = cvt.rn.satfinite(mul.rn(h, qs)).
# Thread mapping (speed only; the result does not depend on it) as keel's: half_warp = 0 is one warp per 128-element
# group (4 elements per lane, 8 B loads, grid = ceil(groups / 8)), half_warp = 1 is one half-warp per group
# (8 elements per thread, 16 B loads, grid-stride, grid = min(2048, ceil(groups / 16))); stream_ld = 1 reads gu with
# ld.global.cs (keel's __ldcs at M >= 512). PDL: wait, then thread 0 triggers at once (keel's kernels do the same).
# min_blocks_per_mp = 8 keeps it at <= 32 registers like keel's kernels (8 resident 256-thread CTAs per SM); no shared
# memory, so the carveout prefers L1 (0; the DSL needs an explicit carveout with min_blocks_per_mp > 1 on CPU builds).
# =============================================================================

from kernels.sm90.common import (  # noqa: E402
    f32x2_to_bf16x2,
    keep_live_u32,
    ldg128_cs_v4_u32,
    ldg128_v4_u32,
    quant_scales_keel,
    silu_exp_fast_ok,
    silu_mul_keel_exp_f32,
    silu_mul_keel_exp_fast_f32,
    silu_mul_keel_tanh_f32,
)

_SILU_THREADS = 256


@cute.jit
def _silu_keel_h4(gw0: cutlass.Uint32, gw1: cutlass.Uint32, uw0: cutlass.Uint32, uw1: cutlass.Uint32,
                  SILU_FORM: cutlass.Constexpr):
    """bf16x2 (h0, h1), (h2, h3) of 4 consecutive (g, u) bf16 pairs with keel's V2 SiLU numerics. Exp form: verified
    division fast path for all 4, one exact (div.rn.f32) redo when any g is outside the verified range."""
    g0, g1 = unpack_bf16x2_to_f32_pair(gw0)
    g2, g3 = unpack_bf16x2_to_f32_pair(gw1)
    u0, u1 = unpack_bf16x2_to_f32_pair(uw0)
    u2, u3 = unpack_bf16x2_to_f32_pair(uw1)
    h01 = cutlass.Uint32(0)
    h23 = cutlass.Uint32(0)
    if cutlass.const_expr(SILU_FORM == 0):
        h01 = f32x2_to_bf16x2(silu_mul_keel_exp_fast_f32(g0, u0), silu_mul_keel_exp_fast_f32(g1, u1))
        h23 = f32x2_to_bf16x2(silu_mul_keel_exp_fast_f32(g2, u2), silu_mul_keel_exp_fast_f32(g3, u3))
        ok = silu_exp_fast_ok(g0) & silu_exp_fast_ok(g1) & silu_exp_fast_ok(g2) & silu_exp_fast_ok(g3)
        if ok == cutlass.Int32(0):
            # Re-unpack from opaque copies of the packed words so the 8 unpacked floats are not kept live across the
            # div.rn.f32 slow-path calls (keeps the kernel at <= 32 registers without a stack frame).
            e0, e1 = unpack_bf16x2_to_f32_pair(keep_live_u32(gw0))
            e2, e3 = unpack_bf16x2_to_f32_pair(keep_live_u32(gw1))
            v0, v1 = unpack_bf16x2_to_f32_pair(keep_live_u32(uw0))
            v2, v3 = unpack_bf16x2_to_f32_pair(keep_live_u32(uw1))
            h01 = f32x2_to_bf16x2(silu_mul_keel_exp_f32(e0, v0), silu_mul_keel_exp_f32(e1, v1))
            h23 = f32x2_to_bf16x2(silu_mul_keel_exp_f32(e2, v2), silu_mul_keel_exp_f32(e3, v3))
    else:
        h01 = f32x2_to_bf16x2(silu_mul_keel_tanh_f32(g0, u0), silu_mul_keel_tanh_f32(g1, u1))
        h23 = f32x2_to_bf16x2(silu_mul_keel_tanh_f32(g2, u2), silu_mul_keel_tanh_f32(g3, u3))
    return h01, h23


@cute.jit
def _silu_warp_groups(
    gu_u32: cute.Tensor, out_u32: cute.Tensor, scales_f32: cute.Tensor,
    M: cutlass.Int32, inter: cutlass.Int32, m_pad: cutlass.Int32,
    kg_mul: cutlass.Int32, kg_slo: cutlass.Int32, kg_shi: cutlass.Int32,
    tidx: cutlass.Int32, bidx: cutlass.Int32,
    SILU_FORM: cutlass.Constexpr,
):
    """One warp per (row, kb) group, 4 elements per lane (keel sm90_silu_mul_quantize_1x128_kernel's mapping); the
    row / bounds are warp-uniform, so every shuffle has all 32 lanes."""
    k_groups = inter >> cutlass.Int32(7)
    total = m_pad * k_groups
    lane = tidx & cutlass.Int32(31)
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    g = bidx * cutlass.Int32(_SILU_THREADS >> 5) + warp   # warp-uniform: lives in a uniform register
    if g < total:
        row, kb = fast_divmod_u32(g, k_groups, kg_mul, kg_slo, kg_shi)
        scale_index = cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(row)
        if row >= M:
            if lane == cutlass.Int32(0):
                scales_f32[scale_index] = cutlass.Float32(0.0)
        else:
            g_off = cutlass.Int64(row) * cutlass.Int64(inter) + cutlass.Int64((kb << cutlass.Int32(6)) + (lane << cutlass.Int32(1)))
            gw0, gw1 = ldg64_nc_v2_u32(gu_u32.iterator + g_off)
            uw0, uw1 = ldg64_nc_v2_u32(gu_u32.iterator + g_off + cutlass.Int64(inter >> cutlass.Int32(1)))
            h01, h23 = _silu_keel_h4(gw0, gw1, uw0, uw1, SILU_FORM)
            x0, x1 = unpack_bf16x2_to_f32_pair(h01)
            x2, x3 = unpack_bf16x2_to_f32_pair(h23)
            amax = fmax_f32(fmax_f32(fabs_f32(x0), fabs_f32(x1)), fmax_f32(fabs_f32(x2), fabs_f32(x3)))
            amax = reduce_max_32lanes(amax)
            amax = fmax_f32(amax, u32_as_float(cutlass.Uint32(_FLOOR_BF16_BITS)))
            qs, dq = quant_scales_keel(amax)
            o = fp8x4_from_floats(mul_rn_f32(x0, qs), mul_rn_f32(x1, qs), mul_rn_f32(x2, qs), mul_rn_f32(x3, qs))
            out_off = cutlass.Int64(row) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64((kb << cutlass.Int32(5)) + lane)
            out_u32[out_off] = o
            if lane == cutlass.Int32(0):
                scales_f32[scale_index] = dq


@cute.jit
def _silu_half_warp_groups(
    gu_u32: cute.Tensor, out_u32: cute.Tensor, scales_f32: cute.Tensor,
    M: cutlass.Int32, inter: cutlass.Int32, m_pad: cutlass.Int32,
    kg_mul: cutlass.Int32, kg_slo: cutlass.Int32, kg_shi: cutlass.Int32,
    tidx: cutlass.Int32, bidx: cutlass.Int32, gdimx: cutlass.Int32,
    SILU_FORM: cutlass.Constexpr, STREAM: cutlass.Constexpr,
):
    """One half-warp per group, 8 elements per thread, grid-stride over warp pairs of groups (hw = 2 * warp + half,
    keel silu_mul_quantize_hw_kernel<0>'s order and loads: 16 B ld.global, ld.global.cs when STREAM). The loop bound is
    warp-uniform so every shuffle has all 32 lanes; inactive / padded halves compute on (g, u) = (1, 0)."""
    k_groups = inter >> cutlass.Int32(7)
    total = m_pad * k_groups
    row_u32 = cutlass.Int64(inter)
    up_u32 = cutlass.Int64(inter >> cutlass.Int32(1))
    out_row_u32 = cutlass.Int64(inter >> cutlass.Int32(2))
    amax_floor = u32_as_float(cutlass.Uint32(_FLOOR_BF16_BITS))
    h_lane = tidx & cutlass.Int32(15)
    half = (tidx >> cutlass.Int32(4)) & cutlass.Int32(1)
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    w = bidx * cutlass.Int32(_SILU_THREADS >> 5) + warp   # warp-uniform loop counter (uniform registers)
    w_stride = gdimx * cutlass.Int32(_SILU_THREADS >> 5)
    while (w << cutlass.Int32(1)) < total:
        hw = (w << cutlass.Int32(1)) + half
        active = hw < total
        hw_c = hw if active else (total - cutlass.Int32(1))
        row, kb = fast_divmod_u32(hw_c, k_groups, kg_mul, kg_slo, kg_shi)
        real = active and (row < M)
        gw0 = cutlass.Uint32(0x3F803F80)
        gw1 = cutlass.Uint32(0x3F803F80)
        gw2 = cutlass.Uint32(0x3F803F80)
        gw3 = cutlass.Uint32(0x3F803F80)
        uw0 = cutlass.Uint32(0)
        uw1 = cutlass.Uint32(0)
        uw2 = cutlass.Uint32(0)
        uw3 = cutlass.Uint32(0)
        g_off = cutlass.Int64(row) * row_u32 + cutlass.Int64((kb << cutlass.Int32(6)) + (h_lane << cutlass.Int32(2)))
        if real:
            if cutlass.const_expr(STREAM):
                gw0, gw1, gw2, gw3 = ldg128_cs_v4_u32(gu_u32.iterator + g_off)
                uw0, uw1, uw2, uw3 = ldg128_cs_v4_u32(gu_u32.iterator + g_off + up_u32)
            else:
                gw0, gw1, gw2, gw3 = ldg128_v4_u32(gu_u32.iterator + g_off)
                uw0, uw1, uw2, uw3 = ldg128_v4_u32(gu_u32.iterator + g_off + up_u32)
        h01, h23 = _silu_keel_h4(gw0, gw1, uw0, uw1, SILU_FORM)
        h45, h67 = _silu_keel_h4(gw2, gw3, uw2, uw3, SILU_FORM)
        x0, x1, x2, x3, x4, x5, x6, x7, mx = _absmax_bf16x8_u32(h01, h23, h45, h67)
        amax = reduce_max_16lanes(mx)
        amax = fmax_f32(amax, amax_floor)
        qs, dq = quant_scales_keel(amax)
        scale_index = cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(row)
        if real:
            o0 = fp8x4_from_floats(mul_rn_f32(x0, qs), mul_rn_f32(x1, qs), mul_rn_f32(x2, qs), mul_rn_f32(x3, qs))
            o1 = fp8x4_from_floats(mul_rn_f32(x4, qs), mul_rn_f32(x5, qs), mul_rn_f32(x6, qs), mul_rn_f32(x7, qs))
            out_off = cutlass.Int64(row) * out_row_u32 + cutlass.Int64((kb << cutlass.Int32(5)) + (h_lane << cutlass.Int32(1)))
            stg64_v2_u32(out_u32.iterator + out_off, o0, o1)
            if h_lane == cutlass.Int32(0):
                scales_f32[scale_index] = dq
        elif active:
            if h_lane == cutlass.Int32(0):
                scales_f32[scale_index] = cutlass.Float32(0.0)
        w = w + w_stride


@cute.kernel
def _silu_mul_quantize_1x128_sm90_kernel(
    gu_u32: cute.Tensor,      # [M * I] uint32 (bf16 pairs; row r = gate [0, I) | up [I, 2I))
    out_u32: cute.Tensor,     # [M * I / 4] uint32 (e4m3 x 4)
    scales_f32: cute.Tensor,  # [(I / 128) * m_pad] float32 (I/128-major, M fastest)
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    silu_form: cutlass.Int32,
    half_warp: cutlass.Int32,
    stream_ld: cutlass.Int32,
    kg_mul: cutlass.Int32,
    kg_slo: cutlass.Int32,
    kg_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))
    # One uniform branch to a straight-line body per (mapping, SiLU form, streaming) (no per-element form branch).
    if half_warp == cutlass.Int32(0):
        if silu_form == cutlass.Int32(0):
            _silu_warp_groups(gu_u32, out_u32, scales_f32, M, inter, m_pad, kg_mul, kg_slo, kg_shi, tidx, bidx, 0)
        else:
            _silu_warp_groups(gu_u32, out_u32, scales_f32, M, inter, m_pad, kg_mul, kg_slo, kg_shi, tidx, bidx, 1)
    else:
        if silu_form == cutlass.Int32(0):
            if stream_ld != cutlass.Int32(0):
                _silu_half_warp_groups(gu_u32, out_u32, scales_f32, M, inter, m_pad, kg_mul, kg_slo, kg_shi,
                                       tidx, bidx, gdimx, 0, True)
            else:
                _silu_half_warp_groups(gu_u32, out_u32, scales_f32, M, inter, m_pad, kg_mul, kg_slo, kg_shi,
                                       tidx, bidx, gdimx, 0, False)
        else:
            if stream_ld != cutlass.Int32(0):
                _silu_half_warp_groups(gu_u32, out_u32, scales_f32, M, inter, m_pad, kg_mul, kg_slo, kg_shi,
                                       tidx, bidx, gdimx, 1, True)
            else:
                _silu_half_warp_groups(gu_u32, out_u32, scales_f32, M, inter, m_pad, kg_mul, kg_slo, kg_shi,
                                       tidx, bidx, gdimx, 1, False)


@cute.jit
def silu_mul_quantize_1x128_sm90(
    gu_u32: cute.Tensor,
    out_u32: cute.Tensor,
    scales_f32: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    silu_form: cutlass.Int32,
    half_warp: cutlass.Int32,
    stream_ld: cutlass.Int32,
    kg_mul: cutlass.Int32,
    kg_slo: cutlass.Int32,
    kg_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _silu_mul_quantize_1x128_sm90_kernel(
            gu_u32, out_u32, scales_f32, M, inter, m_pad, silu_form, half_warp, stream_ld, kg_mul, kg_slo, kg_shi, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_SILU_THREADS, 1, 1], stream=stream, use_pdl=True,
                 min_blocks_per_mp=8, preferred_smem_carveout=0)
    else:
        _silu_mul_quantize_1x128_sm90_kernel(
            gu_u32, out_u32, scales_f32, M, inter, m_pad, silu_form, half_warp, stream_ld, kg_mul, kg_slo, kg_shi, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_SILU_THREADS, 1, 1], stream=stream, use_pdl=False,
                 min_blocks_per_mp=8, preferred_smem_carveout=0)
