"""AOT kernel manifest for fso_v2 on NVIDIA H200 (Hopper / sm_90a).

Every kernel listed here lives strictly under `kernels/sm90/` with zero
cross-architecture imports from `kernels/sm120/` or `kernels/common/`.

Stage H1:
  - SM90_QUANT_SPECS (8 kernels): dense 1x128 lanes/fallback, weight 128x128,
    masked & sorted MoE gather-quantize and SwiGLU-requantize.
  - SM90_MOE_GLUE_SPECS (7 kernels): router top-k (u16/f32), masked routing
    (single/multi-CTA), sorted routing (shared/private), vectorized combine.
"""
from __future__ import annotations

from build.manifest import KernelSpec, _env_stream, _fake_1d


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


def _q1x128_fallback_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 4),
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

SM90_KERNELS: tuple[KernelSpec, ...] = SM90_QUANT_SPECS + SM90_MOE_GLUE_SPECS
