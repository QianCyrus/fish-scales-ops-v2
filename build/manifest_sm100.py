"""AOT kernel manifest for fish-scales-ops V2 on Blackwell datacenter (B200/B300, sm_100f / sm_103a).

Stage B1: Complete SM100 quantization, scale-repack (1-D Sm1xx atom layout), and
MoE glue (router top-k, masked/compact routing with SM100 slot_sched, sorted, combine).
Stage B2: Peak-MBU Swap-AB decode / narrow-N (in-cluster DSMEM Split-K + persistent),
Peak-MFU non-swap-AB dense (TMA-Store + 4-stage CLC + NoSmem STG.E.NA.128 NO_ALLOCATE),
and fused 2-WG quantized-output (`linear_quantized`) MXFP8 GEMMs.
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


_f1d = _fake_1d


def _quant_1x32_wide_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _quant_1x32_grouped_gather_wide_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _combine_sm100_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _sm100_moe_prefill_swiglu_u8_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mAct
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mW
        _f1d(cute, cutlass.Uint8, 16),         # mSAct_u8
        _f1d(cute, cutlass.Uint8, 16),         # mSW_u8
        _f1d(cute, cutlass.Uint32, 4),         # mOut0 (FP8x4 DQ)
        _f1d(cute, cutlass.Uint8, 4),          # mOut1 (SD_u8 for tile_n=192)
        _f1d(cute, cutlass.Int32, 4),          # mMaskedM
        _f1d(cute, cutlass.Int32, 4),          # mBlk0
        i32, i32, i32, i32, i32, i64, i32, i32, i32,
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


def _sm100_swapab_splitk_args(cute, cutlass):
    from cutlass.cute.runtime import make_fake_compact_tensor
    sym_n = cute.sym_int(divisibility=16)
    sym_m = cute.sym_int()
    sym_k = cute.sym_int(divisibility=128)
    sym_sfw = cute.sym_int(divisibility=128)
    sym_sfx = cute.sym_int(divisibility=128)
    sym_bias = cute.sym_int()
    sym_rm = cute.sym_int()
    sym_rn = cute.sym_int()
    i32 = cutlass.Int32(0)
    return (
        make_fake_compact_tensor(cutlass.Float8E4M3FN, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float8E4M3FN, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_m, sym_n), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint8, (sym_sfw,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint8, (sym_sfx,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_bias,), assumed_align=2),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_rm, sym_rn), stride_order=(1, 0), assumed_align=2),
        i32, i32, i32, i32,
        _env_stream(cute),
    )


def _sm100_swapab_pers_args(cute, cutlass):
    from cutlass.cute.runtime import make_fake_compact_tensor
    sym_n = cute.sym_int(divisibility=16)
    sym_m = cute.sym_int()
    sym_k = cute.sym_int(divisibility=128)
    sym_sfw = cute.sym_int(divisibility=128)
    sym_sfx = cute.sym_int(divisibility=128)
    sym_bias = cute.sym_int()
    sym_rm = cute.sym_int()
    sym_rn = cute.sym_int()
    i32 = cutlass.Int32(0)
    return (
        make_fake_compact_tensor(cutlass.Float8E4M3FN, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float8E4M3FN, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_m, sym_n), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint8, (sym_sfw,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint8, (sym_sfx,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_bias,), assumed_align=2),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_rm, sym_rn), stride_order=(1, 0), assumed_align=2),
        i32, i32, i32, i32, cutlass.Int32(74),
        _env_stream(cute),
    )


def _sm100_peak_args(cute, cutlass):
    from cutlass.cute.runtime import make_fake_compact_tensor
    sym_m = cute.sym_int()
    sym_n = cute.sym_int(divisibility=16)
    sym_k = cute.sym_int(divisibility=128)
    sym_sfa = cute.sym_int(divisibility=128)
    sym_sfb = cute.sym_int(divisibility=128)
    sym_bias = cute.sym_int()
    sym_rm = cute.sym_int()
    sym_rn = cute.sym_int()
    i32 = cutlass.Int32(0)
    return (
        make_fake_compact_tensor(cutlass.Float8E4M3FN, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float8E4M3FN, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_m, sym_n), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint8, (sym_sfa,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint8, (sym_sfb,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_bias,), assumed_align=2),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_rm, sym_rn), stride_order=(1, 0), assumed_align=2),
        i32, i32, i32, cutlass.Int32(74),
        _env_stream(cute),
    )


def _sm100_qout_args(cute, cutlass):
    from cutlass.cute.runtime import make_fake_compact_tensor
    sym_m = cute.sym_int()
    sym_n = cute.sym_int(divisibility=128)
    sym_k = cute.sym_int(divisibility=128)
    sym_out = cute.sym_int(divisibility=32)
    sym_sc = cute.sym_int(divisibility=128)
    sym_sfa = cute.sym_int(divisibility=128)
    sym_sfb = cute.sym_int(divisibility=128)
    sym_bias = cute.sym_int()
    i32 = cutlass.Int32(0)
    return (
        make_fake_compact_tensor(cutlass.Float8E4M3FN, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float8E4M3FN, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint32, (sym_out,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Int32, (sym_sc,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint8, (sym_sfa,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint8, (sym_sfb,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_bias,), assumed_align=2),
        i32, i32, cutlass.Int32(74),
        _env_stream(cute),
    )


def _sm100_build_slot_tiles_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _f1d(cute, cutlass.Int32, 4),
        _f1d(cute, cutlass.Int32, 4),
        _f1d(cute, cutlass.Int32, 4),
        i32, i32, i32,
        _env_stream(cute),
    )


def _sm100_moe_slot_plain_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mAct
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mW
        _f1d(cute, cutlass.Uint8, 16),         # mSAct_u8
        _f1d(cute, cutlass.Uint8, 16),         # mSW_u8
        _f1d(cute, cutlass.Uint16, 2),         # mOut0 (BF16 D, 2B aligned on slot route)
        _f1d(cute, cutlass.Uint8, 1),          # mOut1 (dummy)
        _f1d(cute, cutlass.Int32, 4),          # mMaskedM
        _f1d(cute, cutlass.Int32, 4),          # mBlk0
        _f1d(cute, cutlass.Int32, 4),          # mSlots
        _f1d(cute, cutlass.Int32, 4),          # mSched
        _f1d(cute, cutlass.Int32, 4),          # mTiles
        i32, i32, i32, i32, i32, i64, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _sm100_moe_slot_swiglu_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mAct
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mW
        _f1d(cute, cutlass.Uint8, 16),         # mSAct_u8
        _f1d(cute, cutlass.Uint8, 16),         # mSW_u8
        _f1d(cute, cutlass.Uint8, 4),          # mOut0 (FP8 DQ)
        _f1d(cute, cutlass.Uint8, 4),          # mOut1 (SD_u8)
        _f1d(cute, cutlass.Int32, 4),          # mMaskedM
        _f1d(cute, cutlass.Int32, 4),          # mBlk0
        _f1d(cute, cutlass.Int32, 4),          # mSlots
        _f1d(cute, cutlass.Int32, 4),          # mSched
        _f1d(cute, cutlass.Int32, 4),          # mTiles
        i32, i32, i32, i32, i32, i64, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _sm100_moe_fused_fc1_fc2_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mA1
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mW13
        _f1d(cute, cutlass.Uint8, 16),         # mSA1_u8
        _f1d(cute, cutlass.Uint8, 16),         # mSW13_u8
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mW2
        _f1d(cute, cutlass.Uint8, 16),         # mSW2_u8
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mDQ
        _f1d(cute, cutlass.Uint8, 16),         # mSD_u8
        _f1d(cute, cutlass.Uint16, 2),         # mDN_u16
        _f1d(cute, cutlass.Int32, 4),          # mBlk0
        _f1d(cute, cutlass.Int32, 4),          # mSched
        _f1d(cute, cutlass.Int32, 4),          # mTiles
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _sm100_moe_prefill_plain_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mAct
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mW
        _f1d(cute, cutlass.Uint8, 16),         # mSAct_u8
        _f1d(cute, cutlass.Uint8, 16),         # mSW_u8
        _f1d(cute, cutlass.Uint32, 16),        # mOut0 (BF16x2, 16B aligned)
        _f1d(cute, cutlass.Uint16, 2),         # mOut1 (dummy)
        _f1d(cute, cutlass.Int32, 4),          # mMaskedM
        _f1d(cute, cutlass.Int32, 4),          # mBlk0
        i32, i32, i32, i32, i32, i64, i32, i32, i32,
        _env_stream(cute),
    )


def _sm100_moe_prefill_swiglu_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mAct
        _f1d(cute, cutlass.Float8E4M3FN, 16),  # mW
        _f1d(cute, cutlass.Uint8, 16),         # mSAct_u8
        _f1d(cute, cutlass.Uint8, 16),         # mSW_u8
        _f1d(cute, cutlass.Uint32, 4),         # mOut0 (FP8x4 DQ)
        _f1d(cute, cutlass.Uint16, 4),         # mOut1 (SD_u16)
        _f1d(cute, cutlass.Int32, 4),          # mMaskedM
        _f1d(cute, cutlass.Int32, 4),          # mBlk0
        i32, i32, i32, i32, i32, i64, i32, i32, i32,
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
        name="quantize_1x32_grouped_gather_wide_sm100",
        module="kernels.sm100.quant",
        fn="quantize_1x32_grouped_gather_wide_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("scatter_min_waves", "flat_max_waves", "stride_waves", "pdl_enabled", "force_route"),
        reg_cap=96,
        make_fake_args=_quant_1x32_grouped_gather_wide_args,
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

SM100_MOE_GLUE_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="moe_topk_from_logits_u16_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_topk_from_logits_u16_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=80,
        make_fake_args=_topk_u16_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_f32_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_topk_from_logits_f32_sm100",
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
        name="moe_build_routing_compact_cluster8_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_build_routing_compact_cluster8_sm100",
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
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_combine_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_combine_sm100_args,
    ),
    KernelSpec(
        name="moe_build_slot_tiles_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_build_slot_tiles_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=48,
        make_fake_args=_sm100_build_slot_tiles_args,
    ),
)

SM100_MOE_GEMM_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="sm100_moe_slot_plain",
        module="kernels.sm100.moe",
        fn="sm100_moe_slot_plain",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=168,
        make_fake_args=_sm100_moe_slot_plain_args,
    ),
    KernelSpec(
        name="sm100_moe_slot_swiglu",
        module="kernels.sm100.moe",
        fn="sm100_moe_slot_swiglu",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=168,
        make_fake_args=_sm100_moe_slot_swiglu_args,
    ),
    KernelSpec(
        name="sm100_moe_fused_fc1_fc2",
        module="kernels.sm100.moe",
        fn="sm100_moe_fused_fc1_fc2",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=192,
        make_fake_args=_sm100_moe_fused_fc1_fc2_args,
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x128_plain",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x128_plain",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=168,
        make_fake_args=_sm100_moe_prefill_plain_args,
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x128_swiglu",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x128_swiglu",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=192,
        make_fake_args=_sm100_moe_prefill_swiglu_args,
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x192_plain",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x192_plain",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=168,
        make_fake_args=_sm100_moe_prefill_plain_args,
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x192_swiglu",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x192_swiglu",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=192,
        make_fake_args=_sm100_moe_prefill_swiglu_u8_args,
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x256_plain",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x256_plain",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=168,
        make_fake_args=_sm100_moe_prefill_plain_args,
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x256_swiglu",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x256_swiglu",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=192,
        make_fake_args=_sm100_moe_prefill_swiglu_args,
    ),
)


def _dense_spec(name: str, module: str, fn: str, make_args, tuning_family: str, reg_cap: int) -> KernelSpec:
    return KernelSpec(
        name=name,
        module=module,
        fn=fn,
        family="dense",
        tuning_family=tuning_family,
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=reg_cap,
        make_fake_args=make_args,
    )


SM100_DENSE_SPECS: tuple[KernelSpec, ...] = (
    # In-cluster DSMEM Split-K Swap-AB (narrow-N decode & mid-M)
    *tuple(
        _dense_spec(nm, "kernels.sm100.smallm_gemm", nm, _sm100_swapab_splitk_args, "dense_smallm", 168)
        for nm in (
            "sm100_sk_128x8_s2_id", "sm100_sk_128x8_s4_id",
            "sm100_sk_128x16_s2_id", "sm100_sk_128x16_s4_id",
            "sm100_sk_128x32_s2_id", "sm100_sk_128x32_s4_id",
            "sm100_sk_128x64_s2_id", "sm100_sk_128x64_s4_id",
            "sm100_sk_128x8_s2_epi", "sm100_sk_128x8_s4_epi",
            "sm100_sk_128x16_s2_epi", "sm100_sk_128x16_s4_epi",
            "sm100_sk_128x32_s2_epi", "sm100_sk_128x32_s4_epi",
            "sm100_sk_128x64_s2_epi", "sm100_sk_128x64_s4_epi",
        )
    ),
    # Persistent Swap-AB (wide-N decode, exact-divisor grid, 2-SM wide-token)
    *tuple(
        _dense_spec(nm, "kernels.sm100.smallm_gemm", nm, _sm100_swapab_pers_args, "dense_smallm", 168)
        for nm in (
            "sm100_sp_128x8_id", "sm100_sp_128x16_id",
            "sm100_sp_128x32_id", "sm100_sp_128x64_id",
            "sm100_sp_256x64_c2x1_id", "sm100_sp_256x128_c2x1_id",
            "sm100_sp_128x8_epi", "sm100_sp_128x16_epi",
            "sm100_sp_128x32_epi", "sm100_sp_128x64_epi",
            "sm100_sp_256x64_c2x1_epi", "sm100_sp_256x128_c2x1_epi",
            "sm100_sp_128x16_k256_id", "sm100_sp_128x64_k256_id",
        )
    ),
    # Peak-MFU Non-Swap-AB (TMA-Store + 4-Stage CLC + NoSmem STG.E.NA.128 + TileK=256 + Packed f32x2 Epilogue)
    *tuple(
        _dense_spec(
            nm, "kernels.sm100.bs_gemm", nm, _sm100_peak_args, "dense_mxfp8",
            168 if nm.endswith("_epi") else 96,
        )
        for nm in (
            "sm100_peak_128x64_c1x1_id", "sm100_peak_128x64_c1x1_epi",
            "sm100_peak_128x128_c1x1_id", "sm100_peak_128x128_c1x1_epi",
            "sm100_peak_256x64_c2x1_id", "sm100_peak_256x64_c2x1_epi",
            "sm100_peak_128x192_c1x1_id", "sm100_peak_128x192_c1x1_epi",
            "sm100_peak_128x192_c2x1_id", "sm100_peak_128x192_c2x1_epi",
            "sm100_peak_128x256_c1x1_id",
            "sm100_peak_256x128_c2x1_st_id", "sm100_peak_256x128_c2x1_st_epi",
            "sm100_peak_256x128_c2x1_clc_id", "sm100_peak_256x128_c2x1_clc_epi",
            "sm100_peak_256x128_k256_c2x1_clc_sw1_id", "sm100_peak_256x128_k256_c2x1_st_sw1_id",
            "sm100_peak_256x192_c2x1_id", "sm100_peak_256x192_c2x1_epi",
            "sm100_peak_256x192_k256_c2x1_id", "sm100_peak_256x192_k256_c2x1_clc_sw1_id",
            "sm100_peak_256x192_k256_c2x1_epi",
            "sm100_peak_256x256_c2x1_clc_sw4_id", "sm100_peak_256x256_c2x1_clc_sw4_epi",
            "sm100_peak_256x256_k256_c2x1_clc_sw4_id",
            "sm100_peak_256x256_c2x1_st_sw8_id",
            "sm100_peak_256x256_c2x1_ns_clc_sw8_id",
            "sm100_peak_256x256_c2x2_clc_sw4_id",
            "sm100_peak_256x256_c4x1_clc_sw8_id",
        )
    ),
    # Fused 1-WG / 2-WG Quantized-Output MXFP8 GEMMs (linear_quantized, TileK=128 & TileK=256)
    _dense_spec("sm100_qout_128x64_c1x1", "kernels.sm100.bs_gemm", "sm100_qout_128x64_c1x1", _sm100_qout_args, "dense_mxfp8", 192),
    _dense_spec("sm100_qout_128x128_c1x1", "kernels.sm100.bs_gemm", "sm100_qout_128x128_c1x1", _sm100_qout_args, "dense_mxfp8", 192),
    _dense_spec("sm100_qout_256x128_c2x1", "kernels.sm100.bs_gemm", "sm100_qout_256x128_c2x1", _sm100_qout_args, "dense_mxfp8", 192),
    _dense_spec("sm100_qout_128x128_k256_c1x1", "kernels.sm100.bs_gemm", "sm100_qout_128x128_k256_c1x1", _sm100_qout_args, "dense_mxfp8", 192),
    _dense_spec("sm100_qout_256x128_k256_c2x1", "kernels.sm100.bs_gemm", "sm100_qout_256x128_k256_c2x1", _sm100_qout_args, "dense_mxfp8", 192),
)

SM100_KERNELS: tuple[KernelSpec, ...] = (
    SM100_QUANT_SPECS + SM100_MOE_GLUE_SPECS + SM100_MOE_GEMM_SPECS + SM100_DENSE_SPECS
)
