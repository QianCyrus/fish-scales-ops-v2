"""AOT kernel manifest for fish-scales-ops V2 on NVIDIA H200 (Hopper / sm_90a).

Every kernel listed here lives strictly under `kernels/sm90/` with zero
cross-architecture imports from `kernels/sm120/` or `kernels/common/`.

Stage H1:
  - SM90_QUANT_SPECS (8 kernels): dense 1x128 lanes/fallback, weight 128x128,
    masked & sorted MoE gather-quantize and SwiGLU-requantize.
  - SM90_MOE_GLUE_SPECS (11 kernels): router top-k (reg128/reg256/smem, u16/f32),
    masked routing (single/multi-CTA), sorted routing (shared/private), combine.

Stage H2:
  - SM90_DENSE_SPECS (87 kernels): Normal persistent warp-specialized WGMMA
    (including 128x32 narrow-N and _noepi hot-prefill I-cache variants),
    Swap-AB persistent non-split-K, 1-WG & 2-WG in-cluster DSMEM split-K.

Stage H3:
  - SM90_MOE_GEMM_SPECS (21 kernels): GroupedMasked, GroupedContiguous,
    2-WG FC1 (BF16 + fused SwiGLU), Swap-AB (1-CTA & 2-CTA), Swap-AB Gate/Up
    Pair & Fused SwiGLU, and 2-CTA Cluster-Split Swap-AB Fused SwiGLU.
"""
from __future__ import annotations

from build.manifest import KernelSpec, _env_stream, _fake_1d


def _fake_2d_compact(cute, dtype, rows_sym, cols_sym, stride_order=(1, 0), align_bytes: int = 16):
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        (rows_sym, cols_sym),
        stride_order=stride_order,
        assumed_align=align_bytes,
    )


def _fake_3d_compact_mkg(cute, dtype, d0_sym, d1_sym, d2_sym, align_bytes: int = 16):
    """3D view of PyTorch contiguous [G, M_cap, K/N] permuted to (M_cap, K/N, G), stride (K/N, 1, M_cap*K/N)."""
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        (d0_sym, d1_sym, d2_sym),
        stride_order=(1, 0, 2),
        assumed_align=align_bytes,
    )


def _moe_normal_masked_args(cute, cutlass):
    sm = cute.sym_int(divisibility=1)
    sn = cute.sym_int(divisibility=128)
    sk = cute.sym_int(divisibility=128)
    sg = cute.sym_int(divisibility=1)
    sgn = cute.sym_int(divisibility=128)
    i32 = cutlass.Int32(0)
    return (
        _fake_3d_compact_mkg(cute, cutlass.Float8E4M3FN, sm, sk, sg, 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sgn, sk, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_3d_compact_mkg(cute, cutlass.BFloat16, sm, sn, sg, 16),
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _moe_normal_contig_args(cute, cutlass):
    sp = cute.sym_int(divisibility=1)
    sfa_ld = cute.sym_int(divisibility=4)
    sn = cute.sym_int(divisibility=128)
    sk = cute.sym_int(divisibility=128)
    skb = cute.sym_int(divisibility=1)
    sgn = cute.sym_int(divisibility=128)
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sp, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sgn, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float32, sfa_ld, skb, (0, 1), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_2d_compact(cute, cutlass.BFloat16, sp, sn, (1, 0), 16),
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _moe_2wg_args(cute, cutlass):
    sp = cute.sym_int(divisibility=1)
    sfa_ld = cute.sym_int(divisibility=4)
    sn = cute.sym_int(divisibility=256)
    sk = cute.sym_int(divisibility=128)
    skb = cute.sym_int(divisibility=1)
    sgn = cute.sym_int(divisibility=256)
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sp, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sgn, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float32, sfa_ld, skb, (0, 1), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_2d_compact(cute, cutlass.BFloat16, sp, sn, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _moe_2wg_swiglu_args(cute, cutlass):
    sp = cute.sym_int(divisibility=1)
    sfa_ld = cute.sym_int(divisibility=4)
    si = cute.sym_int(divisibility=128)
    sk = cute.sym_int(divisibility=128)
    skb = cute.sym_int(divisibility=1)
    sgn = cute.sym_int(divisibility=256)
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sp, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sgn, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float32, sfa_ld, skb, (0, 1), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sp, si, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _moe_swapab_args(cute, cutlass):
    sp = cute.sym_int(divisibility=1)
    sfa_ld = cute.sym_int(divisibility=4)
    sn = cute.sym_int(divisibility=128)
    sk = cute.sym_int(divisibility=128)
    skb = cute.sym_int(divisibility=1)
    sgn = cute.sym_int(divisibility=128)
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sgn, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sp, sk, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_2d_compact(cute, cutlass.Float32, sfa_ld, skb, (0, 1), 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_2d_compact(cute, cutlass.BFloat16, sp, sn, (1, 0), 16),
        i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32,
        i64, i32,
        _env_stream(cute),
    )


def _moe_swapab_pair_args(cute, cutlass):
    sp = cute.sym_int(divisibility=1)
    sfa_ld = cute.sym_int(divisibility=4)
    sn = cute.sym_int(divisibility=256)
    sk = cute.sym_int(divisibility=128)
    skb = cute.sym_int(divisibility=1)
    sgn = cute.sym_int(divisibility=256)
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sgn, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sp, sk, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_2d_compact(cute, cutlass.Float32, sfa_ld, skb, (0, 1), 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_2d_compact(cute, cutlass.BFloat16, sp, sn, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32,
        i64, i32,
        _env_stream(cute),
    )


def _moe_swapab_swiglu_args(cute, cutlass):
    sp = cute.sym_int(divisibility=1)
    sfa_ld = cute.sym_int(divisibility=4)
    si = cute.sym_int(divisibility=128)
    sk = cute.sym_int(divisibility=128)
    skb = cute.sym_int(divisibility=1)
    sgn = cute.sym_int(divisibility=256)
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sgn, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sp, sk, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_2d_compact(cute, cutlass.Float32, sfa_ld, skb, (0, 1), 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sp, si, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32,
        i64, i32,
        _env_stream(cute),
    )


def _dense_normal_args(cute, cutlass):
    sm = cute.sym_int(divisibility=1)
    smp = cute.sym_int(divisibility=4)
    sn = cute.sym_int(divisibility=8)
    sk = cute.sym_int(divisibility=128)
    skb = cute.sym_int(divisibility=1)
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sm, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sn, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float32, smp, skb, (0, 1), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_2d_compact(cute, cutlass.BFloat16, sm, sn, (1, 0), 16),
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_swapab_args(cute, cutlass):
    """Swap-AB (bb8a72c design): SX is the flat [K/128 * m_pad] fp32 activation-scale buffer."""
    sm = cute.sym_int(divisibility=1)
    sn = cute.sym_int(divisibility=8)
    sk = cute.sym_int(divisibility=128)
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sn, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sm, sk, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Float32, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_2d_compact(cute, cutlass.BFloat16, sm, sn, (1, 0), 16),
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_swapab_sxtma_args(cute, cutlass):
    """Swap-AB per-stage SX TMA variant (cb8feed): SA is the 2D col-major [m_pad, K/128] fp32 view."""
    sm = cute.sym_int(divisibility=1)
    smp = cute.sym_int(divisibility=4)
    sn = cute.sym_int(divisibility=8)
    sk = cute.sym_int(divisibility=128)
    skb = cute.sym_int(divisibility=1)
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sn, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sm, sk, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_2d_compact(cute, cutlass.Float32, smp, skb, (0, 1), 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_2d_compact(cute, cutlass.BFloat16, sm, sn, (1, 0), 16),
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32,
        _env_stream(cute),
    )


def _fake_2d_strided(cute, dtype, align_bytes: int):
    sym_m = cute.sym_int64()
    sym_e = cute.sym_int64()
    sym_s0 = cute.sym_int64()
    return cute.runtime.make_fake_tensor(
        dtype,
        (sym_m, sym_e),
        stride=(sym_s0, 1),
        assumed_align=align_bytes,
    )


# -----------------------------------------------------------------------------
# Quant arg specs
# -----------------------------------------------------------------------------

def _q1x128_lanes_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _rmsnorm_q1x128_args(cute, cutlass):
    sm = cute.sym_int(divisibility=1)
    sk = cute.sym_int(divisibility=128)
    i32 = cutlass.Int32(0)
    f32 = cutlass.Float32(0.0)
    return (
        _fake_2d_compact(cute, cutlass.BFloat16, sm, sk, (1, 0), 16),
        _fake_1d(cute, cutlass.BFloat16, 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sm, sk, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 16),
        i32, i32, i32,
        f32, f32,
        i32, i32,
        _env_stream(cute),
    )


def _q1x128_fallback_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint8, 1),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _q128x128_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint8, 1),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32,
        _env_stream(cute),
    )


def _q1x128_grouped_gather_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32,
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        i32, i32,
        _env_stream(cute),
    )


def _silu_1x128_grouped_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32,
        i32, i32, i32, i32, i32, i32,
        i32, i32,
        _env_stream(cute),
    )


def _q1x128_sorted_pair_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32,
        i32, i32, i32, i32, i32, i32,
        i32, i32,
        _env_stream(cute),
    )


def _q1x128_sorted_token_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 8),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _silu_1x128_sorted_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32,
        i32, i32, i32,
        i32, i32,
        _env_stream(cute),
    )


# -----------------------------------------------------------------------------
# MoE glue arg specs
# -----------------------------------------------------------------------------

def _topk_u16_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_strided(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _topk_f32_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_strided(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _build_routing_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32, i32, i32, i32,
        i32,
        _env_stream(cute),
    )


def _build_routing_multi_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32, i32, i32, i32,
        i32, i32,
        _env_stream(cute),
    )


def _build_sorted_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _build_sorted_private_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _combine_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


# -----------------------------------------------------------------------------
# KernelSpec Tables
# -----------------------------------------------------------------------------

SM90_QUANT_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="rmsnorm_quantize_1x128_sm90",
        module="kernels.sm90.rmsnorm_quant",
        fn="rmsnorm_quantize_1x128_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=96,
        make_fake_args=_rmsnorm_q1x128_args,
    ),
    KernelSpec(
        name="quantize_1x128_lanes_sm90",
        module="kernels.sm90.quant",
        fn="quantize_1x128_lanes_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_q1x128_lanes_args,
    ),
    KernelSpec(
        name="quantize_1x128_lanes_late_sm90",
        module="kernels.sm90.quant",
        fn="quantize_1x128_lanes_late_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_q1x128_lanes_args,
    ),
    KernelSpec(
        name="quantize_1x128_fallback_sm90",
        module="kernels.sm90.quant",
        fn="quantize_1x128_fallback_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_q1x128_fallback_args,
    ),
    KernelSpec(
        name="quantize_1x128_fallback_lanes_sm90",
        module="kernels.sm90.quant",
        fn="quantize_1x128_fallback_lanes_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_q1x128_fallback_args,
    ),
    KernelSpec(
        name="quantize_128x128_sm90",
        module="kernels.sm90.quant",
        fn="quantize_128x128_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=(),
        reg_cap=64,
        make_fake_args=_q128x128_args,
    ),
    KernelSpec(
        name="quantize_1x128_grouped_gather_sm90",
        module="kernels.sm90.quant",
        fn="quantize_1x128_grouped_gather_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_q1x128_grouped_gather_args,
    ),
    KernelSpec(
        name="silu_chunk_mul_quantize_1x128_grouped_sm90",
        module="kernels.sm90.quant",
        fn="silu_chunk_mul_quantize_1x128_grouped_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_silu_1x128_grouped_args,
    ),
    KernelSpec(
        name="quantize_1x128_sorted_gather_pair_sm90",
        module="kernels.sm90.quant",
        fn="quantize_1x128_sorted_gather_pair_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_q1x128_sorted_pair_args,
    ),
    KernelSpec(
        name="quantize_1x128_sorted_gather_token_sm90",
        module="kernels.sm90.quant",
        fn="quantize_1x128_sorted_gather_token_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=80,
        make_fake_args=_q1x128_sorted_token_args,
    ),
    KernelSpec(
        name="quantize_1x128_sorted_gather_token_late_sm90",
        module="kernels.sm90.quant",
        fn="quantize_1x128_sorted_gather_token_late_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=80,
        make_fake_args=_q1x128_sorted_token_args,
    ),
    KernelSpec(
        name="silu_chunk_mul_quantize_1x128_sorted_sm90",
        module="kernels.sm90.quant",
        fn="silu_chunk_mul_quantize_1x128_sorted_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_silu_1x128_sorted_args,
    ),
)

SM90_MOE_GLUE_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="moe_topk_from_logits_u16_sm90",
        module="kernels.sm90.moe_glue",
        fn="moe_topk_from_logits_u16_sm90",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=80,
        make_fake_args=_topk_u16_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_f32_sm90",
        module="kernels.sm90.moe_glue",
        fn="moe_topk_from_logits_f32_sm90",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=80,
        make_fake_args=_topk_f32_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_u16_reg128_sm90",
        module="kernels.sm90.moe_glue",
        fn="moe_topk_from_logits_u16_reg128_sm90",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_u16_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_f32_reg128_sm90",
        module="kernels.sm90.moe_glue",
        fn="moe_topk_from_logits_f32_reg128_sm90",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_f32_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_u16_reg256_sm90",
        module="kernels.sm90.moe_glue",
        fn="moe_topk_from_logits_u16_reg256_sm90",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_u16_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_f32_reg256_sm90",
        module="kernels.sm90.moe_glue",
        fn="moe_topk_from_logits_f32_reg256_sm90",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_f32_args,
    ),
    KernelSpec(
        name="moe_build_routing_sm90",
        module="kernels.sm90.moe_glue",
        fn="moe_build_routing_sm90",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_args,
    ),
    KernelSpec(
        name="moe_build_routing_multi_sm90",
        module="kernels.sm90.moe_glue",
        fn="moe_build_routing_multi_sm90",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_multi_args,
    ),
    KernelSpec(
        name="moe_build_sorted_sm90",
        module="kernels.sm90.moe_glue",
        fn="moe_build_sorted_sm90",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_sorted_args,
    ),
    KernelSpec(
        name="moe_build_sorted_private_sm90",
        module="kernels.sm90.moe_glue",
        fn="moe_build_sorted_private_sm90",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_sorted_private_args,
    ),
    KernelSpec(
        name="moe_combine_sm90",
        module="kernels.sm90.moe_glue",
        fn="moe_combine_sm90",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=96,
        make_fake_args=_combine_args,
    ),
)

# -----------------------------------------------------------------------------
# Dense Block-Scale FP8 GEMM Specs (Stage H2: Normal + Swap-AB + Split-K)
# -----------------------------------------------------------------------------

_SM90_DENSE_NORMAL_LIST: tuple[tuple[str, int], ...] = (
    ("dense_bsfp8_gemm_16x160_c1x1_s10_sm90", 255),
    ("dense_bsfp8_gemm_32x160_c1x1_s8_sm90", 255),
    ("dense_bsfp8_gemm_64x32_c1x1_s16_2s_sm90", 255),
    ("dense_bsfp8_gemm_64x48_c1x1_s15_2s_sm90", 255),
    ("dense_bsfp8_gemm_64x64_c1x1_s13_2s_sm90", 255),
    ("dense_bsfp8_gemm_64x64_c1x1_s13_2s_noepi_sm90", 255),
    ("dense_bsfp8_gemm_64x80_c1x1_s11_2s_sm90", 255),
    ("dense_bsfp8_gemm_64x80_c1x1_s11_2s_noepi_sm90", 255),
    ("dense_bsfp8_gemm_64x96_c1x1_s10_2s_sm90", 255),
    ("dense_bsfp8_gemm_64x96_c1x1_s10_2s_noepi_sm90", 255),
    ("dense_bsfp8_gemm_64x128_c1x1_s8_2s_sm90", 255),
    ("dense_bsfp8_gemm_64x128_c1x1_s8_2s_noepi_sm90", 255),
    ("dense_bsfp8_gemm_64x128_c2x1_s8_2s_sm90", 255),
    ("dense_bsfp8_gemm_64x128_c2x1_s8_2s_noepi_sm90", 255),
    ("dense_bsfp8_gemm_64x128_c1x2_s8_2s_sm90", 255),
    ("dense_bsfp8_gemm_64x160_c1x1_s7_sm90", 255),
    ("dense_bsfp8_gemm_64x192_c1x1_s6_sm90", 255),
    ("dense_bsfp8_gemm_128x32_c1x1_s8_sm90", 168),
    ("dense_bsfp8_gemm_128x32_c1x1_s8_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x64_c1x1_s8_sm90", 168),
    ("dense_bsfp8_gemm_128x64_c1x1_s8_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x64_c2x1_s8_sm90", 168),
    ("dense_bsfp8_gemm_128x64_c2x1_s8_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x64_c1x2_s8_sm90", 168),
    ("dense_bsfp8_gemm_128x64_c1x2_s8_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x80_c1x1_s7_sm90", 168),
    ("dense_bsfp8_gemm_128x80_c1x1_s7_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x96_c1x1_s7_sm90", 168),
    ("dense_bsfp8_gemm_128x96_c1x1_s7_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x128_c1x1_s5_sm90", 168),
    ("dense_bsfp8_gemm_128x128_c1x1_s5_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x128_c1x1_s5_bgelu_sm90", 168),
    ("dense_bsfp8_gemm_128x128_c2x1_s5_sm90", 168),
    ("dense_bsfp8_gemm_128x128_c2x1_s5_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x128_c1x2_s5_sm90", 168),
    ("dense_bsfp8_gemm_128x128_c1x2_s5_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x160_c1x1_s5_sm90", 168),
    ("dense_bsfp8_gemm_128x160_c1x1_s5_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x160_c2x1_s5_sm90", 168),
    ("dense_bsfp8_gemm_128x160_c2x1_s5_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x160_c1x2_s5_sm90", 168),
    ("dense_bsfp8_gemm_128x192_c1x1_s4_sm90", 168),
    ("dense_bsfp8_gemm_128x192_c1x1_s4_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x192_c2x1_s4_sm90", 168),
    ("dense_bsfp8_gemm_128x192_c2x1_s4_noepi_sm90", 168),
    ("dense_bsfp8_gemm_128x192_c1x2_s4_sm90", 168),
    ("dense_bsfp8_gemm_256x128_c1x2_s3_sm90", 168),
    ("dense_bsfp8_gemm_256x128_c1x2_s3_noepi_sm90", 168),
)

_SM90_DENSE_SWAPAB_LIST: tuple[tuple[str, int], ...] = (
    # Persistent multi-tile non-split-K (C=1; bitwise identical to Normal WGMMA)
    ("dense_bsfp8_gemm_swapab_64x16_s9_sm90", 168),
    # large-K twins of restored kernels (per-stage SX TMA factory, used only when kb exceeds the bb8a72c limit)
    ("dense_bsfp8_gemm_swapab_64x16_s9_sxtma_sm90", 168),
    ("dense_bsfp8_gemm_swapab_64x24_s8_sxtma_sm90", 168),
    ("dense_bsfp8_gemm_swapab_64x32_s8_sxtma_sm90", 168),
    ("dense_bsfp8_gemm_swapab_64x48_s6_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_64x64_s6_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_128x32_s6_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c5_s7_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t64_c6_s8_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t80_c6_s8_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t96_c6_s8_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c6_s7_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t64_c4_s7_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t96_c4_s5_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t112_c4_s4_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t64_c5_s7_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t80_c5_s6_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t96_c5_s5_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t112_c5_s4_sxtma_sm90", 224),
    ("dense_bsfp8_gemm_swapab_64x24_s8_sm90", 168),
    ("dense_bsfp8_gemm_swapab_64x32_s8_sm90", 168),
    ("dense_bsfp8_gemm_swapab_64x40_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_64x48_s6_sm90", 224),
    ("dense_bsfp8_gemm_swapab_64x64_s6_sm90", 224),
    ("dense_bsfp8_gemm_swapab_128x32_s6_sm90", 224),
    # 1-WG in-cluster DSMEM split-K (M <= 64, S in {2, 3, 4})
    ("dense_bsfp8_gemm_swapab_splitk_t16_c2_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t16_c3_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t16_c3_s8_2cta_sm90", 200),
    ("dense_bsfp8_gemm_swapab_splitk_t16_c4_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t24_c2_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t24_c3_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t24_c3_s8_2cta_sm90", 200),
    ("dense_bsfp8_gemm_swapab_splitk_t24_c4_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t32_c2_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t32_c3_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t32_c4_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t40_c2_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t40_c3_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t40_c4_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t48_c2_s6_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t48_c3_s6_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t48_c4_s6_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t56_c2_s6_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t56_c3_s6_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t56_c4_s6_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t64_c2_s6_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t64_c3_s6_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk_t64_c4_s6_sm90", 224),
    # 2-WG in-cluster DSMEM split-K (56 < M <= 128, K >= 4096)
    # Token halves (BLOCK_W=64)
    ("dense_bsfp8_gemm_swapab_splitk2_th_t64_c3_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t80_c3_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t96_c3_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c3_s7_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t64_c4_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t96_c4_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c4_s7_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t64_c5_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t80_c5_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t96_c5_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c5_s7_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t128_c5_s7_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t64_c6_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t80_c6_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t96_c6_s8_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c6_s7_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_th_t128_c6_s7_sm90", 224),
    # Weight halves (BLOCK_W=128)
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t64_c4_s7_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t96_c4_s5_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t112_c4_s4_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t64_c5_s7_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t80_c5_s6_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t96_c5_s5_sm90", 224),
    ("dense_bsfp8_gemm_swapab_splitk2_wh_t112_c5_s4_sm90", 224),
)

SM90_DENSE_SPECS: tuple[KernelSpec, ...] = tuple(
    KernelSpec(
        name=kname,
        module="kernels.sm90.dense_gemm",
        fn=kname,
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "batch_invariant", "pdl_enabled"),
        reg_cap=cap,
        make_fake_args=_dense_normal_args,
    )
    for kname, cap in _SM90_DENSE_NORMAL_LIST
) + tuple(
    KernelSpec(
        name=kname,
        module="kernels.sm90.dense_gemm",
        fn=kname,
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("splitk_max_s", "batch_invariant", "pdl_enabled"),
        reg_cap=cap,
        make_fake_args=(
            _dense_swapab_sxtma_args
            if kname.endswith("_sxtma_sm90") or kname in (
                "dense_bsfp8_gemm_swapab_64x40_s8_sm90",
                "dense_bsfp8_gemm_swapab_splitk2_th_t128_c5_s7_sm90",
                "dense_bsfp8_gemm_swapab_splitk2_th_t128_c6_s7_sm90",
                "dense_bsfp8_gemm_swapab_splitk2_th_t96_c3_s8_sm90",
            )
            else _dense_swapab_args
        ),
    )
    for kname, cap in _SM90_DENSE_SWAPAB_LIST
)

# -----------------------------------------------------------------------------
# MoE Grouped Block-Scale FP8 GEMM Specs (Stage H3: 21 AOT kernels)
# -----------------------------------------------------------------------------

_SM90_MOE_GEMM_LIST: tuple[tuple[str, int, object], ...] = (
    # Family 1: GroupedMasked & GroupedContiguous Normal WGMMA
    ("moe_grouped_masked_64x128_s8_sm90", 255, _moe_normal_masked_args),
    ("moe_grouped_masked_128x128_s5_sm90", 168, _moe_normal_masked_args),
    ("moe_grouped_contig_64x128_s8_sm90", 255, _moe_normal_contig_args),
    # Family 2: 2-WG Contiguous FC1 (BF16 & Bit-Exact Fused SwiGLU + 1x128 FP8)
    ("moe_contig_2wg_64x128_s4_sm90", 168, _moe_2wg_args),
    ("moe_contig_2wg_swiglu_64x128_s5_sm90", 168, _moe_2wg_swiglu_args),
    # Family 3: Swap-AB GroupedContiguous (1-CTA & 2-CTA/SM)
    ("moe_contig_swapab_128x16_s8_c1_sm90", 168, _moe_swapab_args),
    ("moe_contig_swapab_128x16_s4_c2_sm90", 80, _moe_swapab_args),
    ("moe_contig_swapab_128x32_s7_c1_sm90", 168, _moe_swapab_args),
    ("moe_contig_swapab_128x32_s4_c2_sm90", 80, _moe_swapab_args),
    ("moe_contig_swapab_128x64_s8_c1_sm90", 168, _moe_swapab_args),
    # Family 4: Swap-AB Gate/Up Pair & Bit-Exact Fused SwiGLU + 1x128 FP8
    ("moe_contig_swapab_pair_128x16_s4_c1_sm90", 168, _moe_swapab_pair_args),
    ("moe_contig_swapab_pair_128x32_s4_c1_sm90", 168, _moe_swapab_pair_args),
    ("moe_contig_swapab_pair_128x64_s4_c1_sm90", 168, _moe_swapab_pair_args),
    ("moe_contig_swapab_swiglu_128x16_s5_c1_sm90", 168, _moe_swapab_swiglu_args),
    ("moe_contig_swapab_swiglu_128x16_s2_c2_sm90", 80, _moe_swapab_swiglu_args),
    ("moe_contig_swapab_swiglu_128x32_s4_c1_sm90", 168, _moe_swapab_swiglu_args),
    ("moe_contig_swapab_swiglu_128x64_s4_c1_sm90", 168, _moe_swapab_swiglu_args),
    # Family 5: 2-CTA Cluster-Split Swap-AB Fused SwiGLU (M=1..2 decode specialist)
    ("moe_contig_swapab_swiglu_split_64x16_s8_sm90", 168, _moe_swapab_swiglu_args),
    ("moe_contig_swapab_swiglu_split_64x32_s8_sm90", 168, _moe_swapab_swiglu_args),
    ("moe_contig_swapab_swiglu_split_64x64_s6_sm90", 168, _moe_swapab_swiglu_args),
)

SM90_MOE_GEMM_SPECS: tuple[KernelSpec, ...] = tuple(
    KernelSpec(
        name=kname,
        module="kernels.sm90.moe_gemm",
        fn=kname,
        family="moe_gemm",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=cap,
        make_fake_args=fake_fn,
    )
    for kname, cap, fake_fn in _SM90_MOE_GEMM_LIST
)

# -----------------------------------------------------------------------------
# S2 (H200 dense SwiGLU; spec ~/fso-work/opt/specs/S2-h200-fused-swiglu.md r3): the dual-box swap-AB gate/up GEMM
# with the fused SiLU * up + 1x128 FP8 epilogue (keel's V2 numerics), its bf16 "pair" debug variant (the bit test of
# the GEMM part), and the standalone SiLU * up + 1x128 quantize with the same numerics.
# -----------------------------------------------------------------------------

def _dense_swapab_swiglu_args(cute, cutlass):
    sm = cute.sym_int(divisibility=1)
    smp = cute.sym_int(divisibility=4)
    sn2 = cute.sym_int(divisibility=256)
    si = cute.sym_int(divisibility=128)
    sk = cute.sym_int(divisibility=128)
    skb = cute.sym_int(divisibility=1)
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sn2, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sm, sk, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_2d_compact(cute, cutlass.Float32, smp, skb, (0, 1), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sm, si, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        i64, i32,
        _env_stream(cute),
    )


def _dense_swapab_pair_args(cute, cutlass):
    sm = cute.sym_int(divisibility=1)
    smp = cute.sym_int(divisibility=4)
    sn2 = cute.sym_int(divisibility=256)
    sk = cute.sym_int(divisibility=128)
    skb = cute.sym_int(divisibility=1)
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sn2, sk, (1, 0), 16),
        _fake_2d_compact(cute, cutlass.Float8E4M3FN, sm, sk, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_2d_compact(cute, cutlass.Float32, smp, skb, (0, 1), 16),
        _fake_2d_compact(cute, cutlass.BFloat16, sm, sn2, (1, 0), 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        i64, i32,
        _env_stream(cute),
    )


def _silu_1x128_dense_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


# 4 stages: the fastest of 2..6 for both BLOCK_N on H200 (S2-A runs/perf/s2a/dev/stage_dev4.jsonl, stage_dev5.jsonl).
_SM90_DENSE_SWIGLU_LIST: tuple[tuple[str, int, object], ...] = (
    ("dense_bsfp8_gemm_swapab_swiglu_128x16_s4_sm90", 168, _dense_swapab_swiglu_args),
    ("dense_bsfp8_gemm_swapab_swiglu_128x32_s4_sm90", 168, _dense_swapab_swiglu_args),
    ("dense_bsfp8_gemm_swapab_pair_128x16_s4_sm90", 168, _dense_swapab_pair_args),
    ("dense_bsfp8_gemm_swapab_pair_128x32_s4_sm90", 168, _dense_swapab_pair_args),
)

SM90_DENSE_SWIGLU_SPECS: tuple[KernelSpec, ...] = tuple(
    KernelSpec(
        name=kname,
        module="kernels.sm90.dense_gemm",
        fn=kname,
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("swiglu_min_tiles_pct", "pdl_enabled"),
        reg_cap=cap,
        make_fake_args=fake_fn,
    )
    for kname, cap, fake_fn in _SM90_DENSE_SWIGLU_LIST
) + (
    KernelSpec(
        name="silu_mul_quantize_1x128_sm90",
        module="kernels.sm90.quant",
        fn="silu_mul_quantize_1x128_sm90",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_silu_1x128_dense_args,
    ),
)

SM90_KERNELS: tuple[KernelSpec, ...] = (
    SM90_QUANT_SPECS + SM90_MOE_GLUE_SPECS + SM90_DENSE_SPECS + SM90_MOE_GEMM_SPECS + SM90_DENSE_SWIGLU_SPECS
)
