"""AOT kernel manifest for fso_v2 on Blackwell datacenter (B200/B300, sm_100f / sm_103a).

Stage B1: Complete SM100 quantization, scale-repack (1-D Sm1xx atom layout), and
MoE glue (router top-k, masked/compact routing with SM100 slot_sched, sorted, combine).
Stages B2 & B3 extend SM100_KERNELS with dense and MoE grouped GEMM kernels.
"""
from __future__ import annotations

from build.manifest import (
    KernelSpec,
    _env_stream,
    _fake_1d,
    _quant_1x32_fp32_args,
    _quant_1x32_grouped_gather_args,
    _quant_1x32_packed_args,
    _quant_1x128_fp32_args,
    _quant_1x128_packed_args,
    _quant_128x128_args,
    _repack_per_row_args,
    _silu_1x32_args,
    _silu_1x32_grouped_args,
)
from build.manifest_moe import (
    _build_routing_args,
    _build_routing_compact_args,
    _build_routing_compact_small_args,
    _build_routing_multi_args,
    _build_sorted_args,
    _combine_args,
    _topk_f32_args,
    _topk_u16_args,
)


def _quant_1x32_wide_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _repack_atom_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


SM100_QUANT_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="quantize_1x32_fp32_sm100",
        module="kernels.sm100.quant",
        fn="quantize_1x32_fp32_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_quant_1x32_fp32_args,
    ),
    KernelSpec(
        name="quantize_1x32_packed_wide_sm100",
        module="kernels.sm100.quant",
        fn="quantize_1x32_packed_wide_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=96,
        make_fake_args=_quant_1x32_wide_args,
    ),
    KernelSpec(
        name="quantize_1x32_packed_narrow_sm100",
        module="kernels.sm100.quant",
        fn="quantize_1x32_packed_narrow_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_quant_1x32_packed_args,
    ),
    KernelSpec(
        name="silu_chunk_mul_quantize_1x32_wide_sm100",
        module="kernels.sm100.quant",
        fn="silu_chunk_mul_quantize_1x32_wide_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=112,
        make_fake_args=_quant_1x32_wide_args,
    ),
    KernelSpec(
        name="silu_chunk_mul_quantize_1x32_narrow_sm100",
        module="kernels.sm100.quant",
        fn="silu_chunk_mul_quantize_1x32_narrow_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_silu_1x32_args,
    ),
    KernelSpec(
        name="quantize_1x128_fp32_sm100",
        module="kernels.sm100.quant",
        fn="quantize_1x128_fp32_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_quant_1x128_fp32_args,
    ),
    KernelSpec(
        name="quantize_1x128_packed_sm100",
        module="kernels.sm100.quant",
        fn="quantize_1x128_packed_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_quant_1x128_packed_args,
    ),
    KernelSpec(
        name="quantize_128x128_sm100",
        module="kernels.sm100.quant",
        fn="quantize_128x128_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=(),
        reg_cap=64,
        make_fake_args=_quant_128x128_args,
    ),
    KernelSpec(
        name="repack_ue8m0_per_row_sm100",
        module="kernels.sm100.quant",
        fn="repack_ue8m0_per_row_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=(),
        reg_cap=48,
        make_fake_args=_repack_per_row_args,
    ),
    KernelSpec(
        name="repack_ue8m0_1x128_atom_sm100",
        module="kernels.sm100.quant",
        fn="repack_ue8m0_1x128_atom_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=(),
        reg_cap=48,
        make_fake_args=_repack_atom_args,
    ),
    KernelSpec(
        name="repack_ue8m0_128x128_atom_sm100",
        module="kernels.sm100.quant",
        fn="repack_ue8m0_128x128_atom_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=(),
        reg_cap=48,
        make_fake_args=_repack_atom_args,
    ),
    KernelSpec(
        name="quantize_1x32_grouped_gather_sm100",
        module="kernels.sm100.quant",
        fn="quantize_1x32_grouped_gather_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("scatter_min_waves", "flat_max_waves", "stride_waves", "pdl_enabled", "force_route"),
        reg_cap=64,
        make_fake_args=_quant_1x32_grouped_gather_args,
    ),
    KernelSpec(
        name="silu_chunk_mul_quantize_1x32_grouped_sm100",
        module="kernels.sm100.quant",
        fn="silu_chunk_mul_quantize_1x32_grouped_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_silu_1x32_grouped_args,
    ),
)

# Shared arch-agnostic MoE glue (compiled for sm_100f/sm_103a) + SM100 compact routing
SM100_MOE_GLUE_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="moe_topk_from_logits_u16_sm100",
        module="kernels.sm120.moe_glue",
        fn="moe_topk_from_logits_u16_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=80,
        make_fake_args=_topk_u16_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_f32_sm100",
        module="kernels.sm120.moe_glue",
        fn="moe_topk_from_logits_f32_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=80,
        make_fake_args=_topk_f32_args,
    ),
    KernelSpec(
        name="moe_build_routing_sm100",
        module="kernels.sm120.moe_glue",
        fn="moe_build_routing_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_args,
    ),
    KernelSpec(
        name="moe_build_routing_multi_sm100",
        module="kernels.sm120.moe_glue",
        fn="moe_build_routing_multi_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_multi_args,
    ),
    KernelSpec(
        name="moe_build_routing_compact_small_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_build_routing_compact_small_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_small_args,
    ),
    KernelSpec(
        name="moe_build_routing_compact_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_build_routing_compact_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_args,
    ),
    KernelSpec(
        name="moe_build_sorted_sm100",
        module="kernels.sm120.moe_glue",
        fn="moe_build_sorted_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_sorted_args,
    ),
    KernelSpec(
        name="moe_combine_sm100",
        module="kernels.sm120.moe_glue",
        fn="moe_combine_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_combine_args,
    ),
)

SM100_KERNELS: tuple[KernelSpec, ...] = SM100_QUANT_SPECS + SM100_MOE_GLUE_SPECS
