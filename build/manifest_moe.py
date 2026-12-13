"""Phase 4 MoE kernel specs (SM120 / RTX 5090 / sm_120a)."""
from __future__ import annotations

from build.manifest import KernelSpec, _env_stream, _fake_1d


def _fake_2d_strided(cute, dtype, align_bytes: int):
    sym_m = cute.sym_int64()
    sym_n = cute.sym_int64()
    sym_ld = cute.sym_int64()
    return cute.runtime.make_fake_tensor(
        dtype,
        (sym_m, sym_n),
        stride=(sym_ld, 1),
        assumed_align=align_bytes,
    )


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


def _build_routing_compact_small_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32, i32, i32, i32,
        i32,
        _env_stream(cute),
    )


def _build_routing_compact_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int64, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32, i32, i32, i32,
        i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64,
        i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64,
        i32,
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


def _combine_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _fake_2d_u8(cute, cutlass):
    sym_m = cute.sym_int64()
    sym_k = cute.sym_int64()
    return cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8,
        (sym_m, sym_k),
        stride_order=(1, 0),
        assumed_align=16,
    )


def _fake_3d_u8(cute, cutlass):
    sym_g = cute.sym_int64()
    sym_m = cute.sym_int64()
    sym_k = cute.sym_int64()
    return cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8,
        (sym_g, sym_m, sym_k),
        stride_order=(2, 1, 0),
        assumed_align=16,
    )


def _grouped_masked_bf16_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_3d_u8(cute, cutlass),
        _fake_3d_u8(cute, cutlass),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 16),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _grouped_masked_swiglu_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_3d_u8(cute, cutlass),
        _fake_3d_u8(cute, cutlass),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint8, 4),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _grouped_masked_combine_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_3d_u8(cute, cutlass),
        _fake_3d_u8(cute, cutlass),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Uint16, 16),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _grouped_compact_bf16_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_u8(cute, cutlass),
        _fake_3d_u8(cute, cutlass),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 16),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _grouped_compact_swiglu_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_u8(cute, cutlass),
        _fake_3d_u8(cute, cutlass),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint8, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _grouped_compact_combine_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_u8(cute, cutlass),
        _fake_3d_u8(cute, cutlass),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Uint16, 16),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _grouped_bf16_decode_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_3d_u8(cute, cutlass),
        _fake_3d_u8(cute, cutlass),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 16),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _grouped_swiglu_decode_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_3d_u8(cute, cutlass),
        _fake_3d_u8(cute, cutlass),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint8, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _grouped_combine_decode_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_3d_u8(cute, cutlass),
        _fake_3d_u8(cute, cutlass),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Uint16, 16),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


_MOE_GROUPED_FIELDS = (
    "decode_m_gate",
    "group_order",
    "group_block",
    "batch_invariant",
    "force_route",
    "pdl_enabled",
)


MOE_SPECS: tuple[KernelSpec, ...] = (
    # --- MoE Glue: Router Top-K, Routing Builders (Masked/Compact/Sorted), Combine ---
    KernelSpec(
        name="moe_topk_from_logits_u16_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_topk_from_logits_u16_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_u16_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_f32_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_topk_from_logits_f32_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_f32_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_u16_reg256_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_topk_from_logits_u16_reg256_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_u16_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_f32_reg256_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_topk_from_logits_f32_reg256_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_f32_args,
    ),
    KernelSpec(
        name="moe_build_routing_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_build_routing_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_args,
    ),
    KernelSpec(
        name="moe_build_routing_multi_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_build_routing_multi_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_multi_args,
    ),
    KernelSpec(
        name="moe_build_routing_compact_small_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_build_routing_compact_small_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_small_args,
    ),
    KernelSpec(
        name="moe_build_routing_compact_cta256_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_build_routing_compact_cta256_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_args,
    ),
    KernelSpec(
        name="moe_build_routing_compact_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_build_routing_compact_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_args,
    ),
    KernelSpec(
        name="moe_build_routing_compact_cluster_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_build_routing_compact_cluster_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_args,
    ),
    KernelSpec(
        name="moe_build_sorted_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_build_sorted_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_sorted_args,
    ),
    KernelSpec(
        name="moe_combine_small_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_combine_small_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=72,
        make_fake_args=_combine_args,
    ),
    KernelSpec(
        name="moe_combine_sm120",
        module="kernels.sm120.moe_glue",
        fn="moe_combine_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_combine_args,
    ),
    # --- MoE Native SM120 Grouped MXFP8 GEMMs (Warp-Specialized 2D/3D TMA Prefill BM=128 BN=128 BK=128) ---
    KernelSpec(
        name="moe_grouped_masked_bf16_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_masked_bf16_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_masked_bf16_args,
    ),
    KernelSpec(
        name="moe_grouped_masked_swiglu_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_masked_swiglu_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_masked_swiglu_args,
    ),
    KernelSpec(
        name="moe_grouped_masked_combine_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_masked_combine_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_masked_combine_args,
    ),
    KernelSpec(
        name="moe_grouped_compact_bf16_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_compact_bf16_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_compact_bf16_args,
    ),
    KernelSpec(
        name="moe_grouped_compact_swiglu_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_compact_swiglu_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_compact_swiglu_args,
    ),
    KernelSpec(
        name="moe_grouped_compact_combine_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_compact_combine_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_compact_combine_args,
    ),
    # --- MoE Native SM120 Grouped MXFP8 GEMMs (Warp-Specialized 3D TMA Decode BM=16, masked+compact) ---
    KernelSpec(
        name="moe_grouped_bf16_decode_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_bf16_decode_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=128,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_swiglu_decode_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_swiglu_decode_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=128,
        make_fake_args=_grouped_swiglu_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_combine_decode_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_combine_decode_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=128,
        make_fake_args=_grouped_combine_decode_args,
    ),
    # --- MoE Native SM120 Grouped MXFP8 GEMMs (Wide-N Solo Decode BM=16 BN=128, masked+compact) ---
    KernelSpec(
        name="moe_grouped_bf16_dec16x128_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_bf16_dec16x128_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=128,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_bf16_dec16x128s4_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_bf16_dec16x128s4_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=128,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_swiglu_dec16x128_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_swiglu_dec16x128_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=128,
        make_fake_args=_grouped_swiglu_decode_args,
    ),
    # --- MoE Native SM120 Grouped MXFP8 GEMMs (Mid-M 3D TMA BM=32 BN=128, masked+compact) ---
    KernelSpec(
        name="moe_grouped_bf16_mid32_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_bf16_mid32_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_bf16_mid32x64s3_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_bf16_mid32x64s3_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_swiglu_mid32_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_swiglu_mid32_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_swiglu_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_combine_mid32_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_combine_mid32_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_combine_decode_args,
    ),
    # --- MoE Native SM120 Grouped MXFP8 GEMMs (Prefill-64 3-Stage TMA BM=64 BN=128, masked+compact) ---
    KernelSpec(
        name="moe_grouped_bf16_pf64_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_bf16_pf64_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_swiglu_pf64_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_swiglu_pf64_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_swiglu_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_combine_pf64_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_combine_pf64_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_combine_decode_args,
    ),
    # --- MoE Native SM120 Grouped MXFP8 GEMMs (Prefill-64x256 2-Stage TMA) ---
    KernelSpec(
        name="moe_grouped_bf16_pf64x256_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_bf16_pf64x256_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_swiglu_pf64x256_sm120",
        module="kernels.sm120.moe_grouped",
        fn="moe_grouped_swiglu_pf64x256_sm120",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_swiglu_decode_args,
    ),
    # Native MXFP8 activations x MXFP4 checkpoint weights.
    KernelSpec(
        name="moe_grouped_masked_bf16_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_masked_bf16_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_masked_bf16_args,
    ),
    KernelSpec(
        name="moe_grouped_masked_swiglu_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_masked_swiglu_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_masked_swiglu_args,
    ),
    KernelSpec(
        name="moe_grouped_compact_bf16_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_compact_bf16_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_compact_bf16_args,
    ),
    KernelSpec(
        name="moe_grouped_compact_swiglu_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_compact_swiglu_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_compact_swiglu_args,
    ),
    KernelSpec(
        name="moe_grouped_bf16_decode_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_bf16_decode_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=128,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_swiglu_decode_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_swiglu_decode_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=128,
        make_fake_args=_grouped_swiglu_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_bf16_dec16x128_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_bf16_dec16x128_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=128,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_bf16_dec16x128s4_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_bf16_dec16x128s4_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=128,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_swiglu_dec16x128_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_swiglu_dec16x128_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=128,
        make_fake_args=_grouped_swiglu_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_bf16_pf64_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_bf16_pf64_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_swiglu_pf64_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_swiglu_pf64_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_swiglu_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_bf16_pf64x256_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_bf16_pf64x256_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_bf16_decode_args,
    ),
    KernelSpec(
        name="moe_grouped_swiglu_pf64x256_sm120_fp4",
        module="kernels.sm120.moe_mxfp4",
        fn="moe_grouped_swiglu_pf64x256_sm120_fp4",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=_MOE_GROUPED_FIELDS,
        reg_cap=168,
        make_fake_args=_grouped_swiglu_decode_args,
    ),
)
