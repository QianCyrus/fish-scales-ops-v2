"""Hopper (sm_90a) S2 fused SiLU(gate) * up + 1x128 FP8 quantizer.

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.sm90.common import (
    fabs_f32,
    fast_divmod_u32,
    fmax_f32,
    fp8x4_from_floats,
    ldg64_nc_v2_u32,
    mul_rn_f32,
    pdl_prologue,
    reduce_max_16lanes,
    reduce_max_32lanes,
    stg64_v2_u32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from .quant_dense import _FLOOR_BF16_BITS, _absmax_bf16x8_u32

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
