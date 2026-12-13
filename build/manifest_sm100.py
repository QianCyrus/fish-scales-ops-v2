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
    _quant_128x128_args,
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
    _fake_2d_strided,
    _topk_f32_args,
    _topk_u16_args,
)


_f1d = _fake_1d


def _silu_1x32_decode_args(cute, cutlass):
    from cutlass.cute.runtime import make_fake_compact_tensor

    rows = cute.sym_int64()
    i32 = cutlass.Int32(0)
    return (
        make_fake_compact_tensor(cutlass.BFloat16, (rows, cute.sym_int64()), stride_order=(1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float8E4M3FN, (rows, cute.sym_int64()), stride_order=(1, 0), assumed_align=16),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32,
        _env_stream(cute),
    )


def _quant_1x32_wide_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _quant_1x128_lanes_sm100_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _quant_1x128_packed_sm100_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int64, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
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


def _quant_1x32_grouped_gather_wide_se_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _quant_1x32_grouped_gather_se_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int64, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _build_routing_compact_small_se_args(cute, cutlass):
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
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _build_routing_compact_se_args(cute, cutlass):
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
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _combine_se_sm100_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Uint32, 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _topk_routing_compact_u16_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_strided(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _topk_routing_compact_f32_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_2d_strided(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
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


def _repack_atom128x4_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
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
        reg_cap=32,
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
        name="silu_chunk_mul_quantize_1x32_decode_sm100",
        module="kernels.sm100.quant",
        fn="silu_chunk_mul_quantize_1x32_decode_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=32,
        make_fake_args=_silu_1x32_decode_args,
    ),
    KernelSpec(
        name="silu_chunk_mul_quantize_1x32_wide_sm100",
        module="kernels.sm100.quant",
        fn="silu_chunk_mul_quantize_1x32_wide_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=40,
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
        name="quantize_1x128_lanes_sm100",
        module="kernels.sm100.quant",
        fn="quantize_1x128_lanes_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_quant_1x128_lanes_sm100_args,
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
        make_fake_args=_quant_1x128_packed_sm100_args,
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
        name="repack_ue8m0_atom128x4_sm100",
        module="kernels.sm100.quant",
        fn="repack_ue8m0_atom128x4_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=48,
        make_fake_args=_repack_atom128x4_args,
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
        reg_cap=64,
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
        name="quantize_1x32_grouped_gather_wide_se_sm100",
        module="kernels.sm100.quant",
        fn="quantize_1x32_grouped_gather_wide_se_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("scatter_min_waves", "flat_max_waves", "stride_waves", "pdl_enabled", "force_route"),
        reg_cap=64,
        make_fake_args=_quant_1x32_grouped_gather_wide_se_args,
    ),
    KernelSpec(
        name="quantize_1x32_grouped_gather_se_sm100",
        module="kernels.sm100.quant",
        fn="quantize_1x32_grouped_gather_se_sm100",
        family="quant",
        tuning_family="quant",
        route_fields=("scatter_min_waves", "flat_max_waves", "stride_waves", "pdl_enabled", "force_route"),
        reg_cap=64,
        make_fake_args=_quant_1x32_grouped_gather_se_args,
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
        name="moe_topk_from_logits_u16_reg128_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_topk_from_logits_u16_reg128_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_u16_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_f32_reg128_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_topk_from_logits_f32_reg128_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_f32_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_u16_reg256_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_topk_from_logits_u16_reg256_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_u16_args,
    ),
    KernelSpec(
        name="moe_topk_from_logits_f32_reg256_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_topk_from_logits_f32_reg256_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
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
        name="moe_build_routing_compact_small_pdl_sm100",
        module="kernels.sm100.moe",
        fn="moe_build_routing_compact_small_pdl_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_small_args,
    ),
    KernelSpec(
        name="moe_build_routing_compact_t256_sm100",
        module="kernels.sm100.moe",
        fn="moe_build_routing_compact_t256_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_args,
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
        name="moe_build_routing_compact_small_se_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_build_routing_compact_small_se_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_small_se_args,
    ),
    KernelSpec(
        name="moe_build_routing_compact_small_pdl_se_sm100",
        module="kernels.sm100.moe",
        fn="moe_build_routing_compact_small_pdl_se_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_small_se_args,
    ),
    KernelSpec(
        name="moe_build_routing_compact_t256_se_sm100",
        module="kernels.sm100.moe",
        fn="moe_build_routing_compact_t256_se_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_se_args,
    ),
    KernelSpec(
        name="moe_build_routing_compact_se_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_build_routing_compact_se_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_se_args,
    ),
    KernelSpec(
        name="moe_build_routing_compact_cluster8_se_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_build_routing_compact_cluster8_se_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_build_routing_compact_se_args,
    ),
    KernelSpec(
        name="moe_combine_se_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_combine_se_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_combine_se_sm100_args,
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
    KernelSpec(
        name="moe_topk_routing_compact_cta_u16_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_topk_routing_compact_cta_u16_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_routing_compact_u16_args,
    ),
    KernelSpec(
        name="moe_topk_routing_compact_cta_f32_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_topk_routing_compact_cta_f32_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_routing_compact_f32_args,
    ),
    KernelSpec(
        name="moe_topk_routing_compact_cluster8_u16_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_topk_routing_compact_cluster8_u16_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_routing_compact_u16_args,
    ),
    KernelSpec(
        name="moe_topk_routing_compact_cluster8_f32_sm100",
        module="kernels.sm100.moe_glue_sm100",
        fn="moe_topk_routing_compact_cluster8_f32_sm100",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_topk_routing_compact_f32_args,
    ),
)

def _with_pdl_arg(base_fn):
    def _make(cute, cutlass):
        args = base_fn(cute, cutlass)
        return (*args[:-1], cutlass.Int32(1), args[-1])

    return _make


def _fp4_weight_args(base_fn, weight_indices: tuple[int, ...]):
    def _make(cute, cutlass):
        args = list(base_fn(cute, cutlass))
        for idx in weight_indices:
            args[idx] = _f1d(cute, cutlass.Uint8, 16)
        return tuple(args)

    return _make


_SM100_MOE_MXFP8_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="sm100_moe_slot_plain",
        module="kernels.sm100.moe",
        fn="sm100_moe_slot_plain",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=168,
        make_fake_args=_with_pdl_arg(_sm100_moe_slot_plain_args),
    ),
    KernelSpec(
        name="sm100_moe_slot_swiglu",
        module="kernels.sm100.moe",
        fn="sm100_moe_slot_swiglu",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=168,
        make_fake_args=_with_pdl_arg(_sm100_moe_slot_swiglu_args),
    ),
    KernelSpec(
        name="sm100_moe_fused_fc1_fc2",
        module="kernels.sm100.moe",
        fn="sm100_moe_fused_fc1_fc2",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=192,
        make_fake_args=_with_pdl_arg(_sm100_moe_fused_fc1_fc2_args),
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x128_plain",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x128_plain",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=168,
        make_fake_args=_with_pdl_arg(_sm100_moe_prefill_plain_args),
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x128_swiglu",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x128_swiglu",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=192,
        make_fake_args=_with_pdl_arg(_sm100_moe_prefill_swiglu_args),
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x192_plain",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x192_plain",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=168,
        make_fake_args=_with_pdl_arg(_sm100_moe_prefill_plain_args),
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x192_swiglu",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x192_swiglu",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=192,
        make_fake_args=_with_pdl_arg(_sm100_moe_prefill_swiglu_u8_args),
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x256_plain",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x256_plain",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=168,
        make_fake_args=_with_pdl_arg(_sm100_moe_prefill_plain_args),
    ),
    KernelSpec(
        name="sm100_moe_prefill_128x256_swiglu",
        module="kernels.sm100.moe",
        fn="sm100_moe_prefill_128x256_swiglu",
        family="moe",
        tuning_family="moe_grouped",
        route_fields=("pdl_enabled", "batch_invariant", "force_route"),
        reg_cap=192,
        make_fake_args=_with_pdl_arg(_sm100_moe_prefill_swiglu_args),
    ),
)

SM100_MOE_GEMM_SPECS: tuple[KernelSpec, ...] = _SM100_MOE_MXFP8_SPECS + tuple(
    KernelSpec(
        name=f"{s.name}_fp4",
        module=s.module,
        fn=f"{s.fn}_fp4",
        family=s.family,
        tuning_family=s.tuning_family,
        route_fields=s.route_fields,
        reg_cap=s.reg_cap,
        make_fake_args=_fp4_weight_args(
            s.make_fake_args, (1, 4) if s.name == "sm100_moe_fused_fc1_fc2" else (1,)
        ),
    )
    for s in _SM100_MOE_MXFP8_SPECS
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


_sm100_swapab_splitk_pdl_args = _with_pdl_arg(_sm100_swapab_splitk_args)
_sm100_swapab_pers_pdl_args = _with_pdl_arg(_sm100_swapab_pers_args)
_sm100_peak_pdl_args = _with_pdl_arg(_sm100_peak_args)
_sm100_qout_pdl_args = _with_pdl_arg(_sm100_qout_args)


def _dense_fp4_weight_args(base_fn, weight_idx: int, n_div: int = 16):
    def _make(cute, cutlass):
        from cutlass.cute.runtime import make_fake_compact_tensor
        args = list(base_fn(cute, cutlass))
        sym_n = cute.sym_int(divisibility=n_div)
        sym_k_half = cute.sym_int(divisibility=64)
        args[weight_idx] = make_fake_compact_tensor(
            cutlass.Uint8, (sym_n, sym_k_half), stride_order=(1, 0), assumed_align=16
        )
        return tuple(args)

    return _make


_SM100_SWAPAB_SPLITK_FP4_ARGS = _dense_fp4_weight_args(_sm100_swapab_splitk_pdl_args, 0, n_div=16)
_SM100_SWAPAB_PERS_FP4_ARGS = _dense_fp4_weight_args(_sm100_swapab_pers_pdl_args, 0, n_div=16)
_SM100_PEAK_FP4_ARGS = _dense_fp4_weight_args(_sm100_peak_pdl_args, 1, n_div=16)
_SM100_QOUT_FP4_ARGS = _dense_fp4_weight_args(_sm100_qout_pdl_args, 1, n_div=128)


SM100_DENSE_SPECS: tuple[KernelSpec, ...] = (
    # In-cluster DSMEM Split-K Swap-AB (narrow-N decode & mid-M: s2, s4)
    *tuple(
        _dense_spec(nm, "kernels.sm100.smallm_gemm", nm, _sm100_swapab_splitk_pdl_args, "dense_smallm", 168)
        for nm in (
            "sm100_sk_128x8_s2_id", "sm100_sk_128x8_s4_id",
            "sm100_sk_128x16_s2_id", "sm100_sk_128x16_s4_id",
            "sm100_sk_128x32_s2_id", "sm100_sk_128x32_s4_id",
            "sm100_sk_128x64_s2_id", "sm100_sk_128x64_s4_id",
            "sm100_sk_128x8_s2_epi", "sm100_sk_128x8_s4_epi",
            "sm100_sk_128x16_s2_epi", "sm100_sk_128x16_s4_epi",
            "sm100_sk_128x32_s2_epi", "sm100_sk_128x32_s4_epi",
            "sm100_sk_128x64_s2_epi", "sm100_sk_128x64_s4_epi",
            "sm100_sk_128x64_s2_biasres", "sm100_sk_128x64_s4_biasres",
        )
    ),
    # Persistent Swap-AB (1-SM wide-N decode & 2-SM cluster(2,1) 64/128-tok)
    *tuple(
        _dense_spec(nm, "kernels.sm100.smallm_gemm", nm, _sm100_swapab_pers_pdl_args, "dense_smallm", 168)
        for nm in (
            "sm100_sp_128x8_id", "sm100_sp_128x16_id",
            "sm100_sp_128x32_id", "sm100_sp_128x64_id",
            "sm100_sp_128x8_epi", "sm100_sp_128x16_epi",
            "sm100_sp_128x32_epi", "sm100_sp_128x64_epi",
            "sm100_sp_256x64_c2x1_id", "sm100_sp_256x64_c2x1_epi",
            "sm100_sp_256x128_c2x1_id", "sm100_sp_256x128_c2x1_epi",
        )
    ),
    # Peak-MFU Non-Swap-AB (Pareto-optimal B200/B300 production set)
    *tuple(
        _dense_spec(
            nm, "kernels.sm100.bs_gemm", nm, _sm100_peak_pdl_args, "dense_mxfp8",
            168 if (nm.endswith("_epi") or nm.endswith("_bias")) else 96,
        )
        for nm in (
            "sm100_peak_128x64_c1x1_id", "sm100_peak_128x64_c1x1_epi", "sm100_peak_128x64_c1x1_bias",
            "sm100_peak_256x64_c2x1_id", "sm100_peak_256x64_c2x1_epi", "sm100_peak_256x64_c2x1_bias",
            "sm100_peak_128x128_c1x1_id",
            "sm100_peak_128x128_c1x1_epi", "sm100_peak_128x128_c1x1_bias",
            "sm100_peak_128x192_c1x1_id", "sm100_peak_128x192_c1x1_epi", "sm100_peak_128x192_c1x1_bias",
            "sm100_peak_128x256_c1x1_id",
            "sm100_peak_256x128_c2x1_st_id", "sm100_peak_256x128_c2x1_st_sw4_id",
            "sm100_peak_256x128_k256_c2x1_sw4_id",
            "sm100_peak_256x128_c4x1_st_id",
            "sm100_peak_256x128_c2x1_st_epi", "sm100_peak_256x128_c2x1_st_bias",
            "sm100_peak_256x192_c2x1_id", "sm100_peak_256x192_c2x1_epi", "sm100_peak_256x192_c2x1_bias",
            "sm100_peak_256x192_k256_c2x1_id", "sm100_peak_256x192_k256_c2x1_epi",
            "sm100_peak_256x256_c2x1_st_sw1_id", "sm100_peak_256x256_c2x1_st_sw4_id",
            "sm100_peak_256x256_c2x2_st_nm_id",
            "sm100_peak_256x256_c2x1_ns_sw1_id",
            "sm100_peak_256x256_c2x1_ns_nm4_id",
            "sm100_peak_256x256_c2x1_clc_sw4_id", "sm100_peak_256x256_c2x1_clc_sw4_epi",
            "sm100_peak_256x256_c2x1_st_sw8_id",
            "sm100_peak_256x256_c2x1_ns_clc_sw8_id",
            "sm100_peak_256x128_c2x1_np_id", "sm100_peak_256x128_c2x2_np_id",
            "sm100_peak_256x256_c2x1_np_id",
        )
    ),
    # Fused 1-WG / 2-WG Quantized-Output MXFP8 GEMMs (linear_quantized)
    _dense_spec("sm100_qout_128x64_c1x1", "kernels.sm100.bs_gemm", "sm100_qout_128x64_c1x1", _sm100_qout_pdl_args, "dense_mxfp8", 192),
    _dense_spec("sm100_qout_128x128_c1x1", "kernels.sm100.bs_gemm", "sm100_qout_128x128_c1x1", _sm100_qout_pdl_args, "dense_mxfp8", 192),
    _dense_spec("sm100_qout_128x192_c1x1", "kernels.sm100.bs_gemm", "sm100_qout_128x192_c1x1", _sm100_qout_pdl_args, "dense_mxfp8", 192),
    _dense_spec("sm100_qout_256x128_c2x1", "kernels.sm100.bs_gemm", "sm100_qout_256x128_c2x1", _sm100_qout_pdl_args, "dense_mxfp8", 192),
    # Native MXFP4A8 Dense GEMMs (TMA U4_UNPACK_U8 x tcgen05 kind::mxf8f6f4)
    *tuple(
        _dense_spec(f"{nm}_fp4", "kernels.sm100.smallm_gemm", f"{nm}_fp4", _SM100_SWAPAB_SPLITK_FP4_ARGS, "dense_smallm", 168)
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
    *tuple(
        _dense_spec(f"{nm}_fp4", "kernels.sm100.smallm_gemm", f"{nm}_fp4", _SM100_SWAPAB_PERS_FP4_ARGS, "dense_smallm", 168)
        for nm in (
            "sm100_sp_128x8_id", "sm100_sp_128x16_id",
            "sm100_sp_128x32_id", "sm100_sp_128x64_id",
            "sm100_sp_128x8_epi", "sm100_sp_128x16_epi",
            "sm100_sp_128x32_epi", "sm100_sp_128x64_epi",
        )
    ),
    *tuple(
        _dense_spec(
            f"{nm}_fp4", "kernels.sm100.bs_gemm", f"{nm}_fp4", _SM100_PEAK_FP4_ARGS, "dense_mxfp8",
            168 if nm.endswith("_epi") else 96,
        )
        for nm in (
            "sm100_peak_128x64_c1x1_id", "sm100_peak_128x64_c1x1_epi",
            "sm100_peak_128x128_c1x1_id", "sm100_peak_128x128_c1x1_epi",
            "sm100_peak_128x192_c1x1_id", "sm100_peak_128x192_c1x1_epi",
            "sm100_peak_128x256_c1x1_id",
            "sm100_peak_256x128_c2x1_st_id", "sm100_peak_256x128_c2x1_st_epi",
            "sm100_peak_256x192_c2x1_id", "sm100_peak_256x192_c2x1_epi",
            "sm100_peak_256x256_c2x1_clc_sw4_id", "sm100_peak_256x256_c2x1_clc_sw4_epi",
            "sm100_peak_256x256_c2x1_st_sw8_id",
        )
    ),
    _dense_spec("sm100_qout_128x64_c1x1_fp4", "kernels.sm100.bs_gemm", "sm100_qout_128x64_c1x1_fp4", _SM100_QOUT_FP4_ARGS, "dense_mxfp8", 192),
    _dense_spec("sm100_qout_128x128_c1x1_fp4", "kernels.sm100.bs_gemm", "sm100_qout_128x128_c1x1_fp4", _SM100_QOUT_FP4_ARGS, "dense_mxfp8", 192),
    _dense_spec("sm100_qout_256x128_c2x1_fp4", "kernels.sm100.bs_gemm", "sm100_qout_256x128_c2x1_fp4", _SM100_QOUT_FP4_ARGS, "dense_mxfp8", 192),
)

def _sm100_gdn_decode_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    f32 = cutlass.Float32(0.0)
    return (
        _f1d(cute, cutlass.Uint16, 16),  # mixed_qkv (bf16, 16B aligned)
        _f1d(cute, cutlass.Uint16, 2),   # a_buf (bf16)
        _f1d(cute, cutlass.Uint16, 2),   # b_buf (bf16)
        _f1d(cute, cutlass.Uint8, 2),    # A_log (fp32 or bf16)
        _f1d(cute, cutlass.Uint8, 2),    # dt_bias (fp32 or bf16)
        _f1d(cute, cutlass.Uint8, 16),   # ssm_states (fp32 or bf16, 16B aligned)
        _f1d(cute, cutlass.Uint8, 4),    # ssm_state_indices (int32 or int64)
        _f1d(cute, cutlass.Uint16, 2),   # z_buf (bf16)
        _f1d(cute, cutlass.Uint8, 2),    # norm_w (bf16 or fp32)
        _f1d(cute, cutlass.Uint16, 2),   # out (bf16)
        i32, i32, i32, i32,              # B, H, HV, num_slots
        i32, i32, i32, i32, i32,         # stride_qkv_row, stride_a_row, a_col_off, stride_b_row, b_col_off
        i64,                             # stride_state_slot
        i32, i32,                        # stride_z_row, z_col_off
        f32, f32,                        # scale, norm_eps
        i32, i32, i32, i32, i32,         # use_qk_l2norm, idx_is_i64, a_log_is_f32, dt_bias_is_f32, norm_w_is_f32
        i32, i32, i32,                   # split_v, pad_slot_id, pdl
        _env_stream(cute),
    )


def _sm100_gdn_conv1d_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _f1d(cute, cutlass.Uint16, 2),   # mixed_qkvz (bf16)
        _f1d(cute, cutlass.Uint16, 2),   # conv_state (bf16)
        _f1d(cute, cutlass.Uint16, 2),   # conv_weight (bf16)
        _f1d(cute, cutlass.Uint16, 2),   # conv_bias (bf16)
        _f1d(cute, cutlass.Uint8, 4),    # conv_state_indices (int32 or int64)
        _f1d(cute, cutlass.Uint16, 2),   # out_qkv (bf16)
        i32, i32, i32, i32,              # B, qkv_dim, num_slots, stride_qkvz_row
        i64,                             # stride_state_slot
        i32, i32, i32, i32, i32, i32,    # has_bias, silu_act, pad_slot_id, idx_is_i64, can_vec128, pdl
        _env_stream(cute),
    )


SM100_GDN_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="sm100_gdn_decode_fp32_plain",
        module="kernels.sm100.gdn",
        fn="sm100_gdn_decode_fp32_plain",
        family="gdn",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_sm100_gdn_decode_args,
    ),
    KernelSpec(
        name="sm100_gdn_decode_fp32_rmsnorm",
        module="kernels.sm100.gdn",
        fn="sm100_gdn_decode_fp32_rmsnorm",
        family="gdn",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_sm100_gdn_decode_args,
    ),
    KernelSpec(
        name="sm100_gdn_decode_fp32_rmsnorm_c4",
        module="kernels.sm100.gdn",
        fn="sm100_gdn_decode_fp32_rmsnorm_c4",
        family="gdn",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_sm100_gdn_decode_args,
    ),
    KernelSpec(
        name="sm100_gdn_decode_bf16_plain",
        module="kernels.sm100.gdn",
        fn="sm100_gdn_decode_bf16_plain",
        family="gdn",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=80,
        make_fake_args=_sm100_gdn_decode_args,
    ),
    KernelSpec(
        name="sm100_gdn_decode_bf16_rmsnorm",
        module="kernels.sm100.gdn",
        fn="sm100_gdn_decode_bf16_rmsnorm",
        family="gdn",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=80,
        make_fake_args=_sm100_gdn_decode_args,
    ),
    KernelSpec(
        name="sm100_gdn_decode_bf16_rmsnorm_c4",
        module="kernels.sm100.gdn",
        fn="sm100_gdn_decode_bf16_rmsnorm_c4",
        family="gdn",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=80,
        make_fake_args=_sm100_gdn_decode_args,
    ),
    KernelSpec(
        name="sm100_gdn_conv1d_update",
        module="kernels.sm100.gdn",
        fn="sm100_gdn_conv1d_update",
        family="gdn",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_sm100_gdn_conv1d_args,
    ),
)

SM100_KERNELS: tuple[KernelSpec, ...] = (
    SM100_QUANT_SPECS + SM100_MOE_GLUE_SPECS + SM100_MOE_GEMM_SPECS + SM100_DENSE_SPECS + SM100_GDN_SPECS
)
