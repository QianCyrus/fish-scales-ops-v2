"""Phase 5 SM120 MXFP8 Attention kernel specs (RTX 5090 / sm_120a)."""
from __future__ import annotations

from build.manifest import KernelSpec, _env_stream, _fake_1d


def _attn_prefill_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    f32 = cutlass.Float32(0.0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),  # Q_u32
        _fake_1d(cute, cutlass.Uint8, 1),    # Qs_u8
        _fake_1d(cute, cutlass.Uint8, 16),   # K_u8
        _fake_1d(cute, cutlass.Uint8, 1),    # Ks_u8
        _fake_1d(cute, cutlass.Uint8, 16),   # V_u8
        _fake_1d(cute, cutlass.Uint8, 1),    # Vs_u8
        _fake_1d(cute, cutlass.Uint32, 16),  # O_u32
        i32, i32, i32, i32, i32,             # batch, num_q_heads, num_kv_heads, seq_q, seq_k
        f32,                                 # softmax_scale_log2
        i32, i32, i32, i32, i32,             # causal, total_work, grid_x, prefill_tile_order, pdl
        _env_stream(cute),
    )


def _attn_paged_prefill_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    f32 = cutlass.Float32(0.0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),   # Q_u32
        _fake_1d(cute, cutlass.Uint8, 1),     # Qs_u8
        _fake_1d(cute, cutlass.Uint8, 16),    # K_pool_u8
        _fake_1d(cute, cutlass.Uint8, 1),     # K_chan_scale_u8
        _fake_1d(cute, cutlass.Uint8, 16),    # V_pool_u8
        _fake_1d(cute, cutlass.Float32, 4),   # V_chan_scale_f32
        _fake_1d(cute, cutlass.Int32, 4),     # qo_indptr
        _fake_1d(cute, cutlass.Int32, 4),     # paged_kv_indices
        _fake_1d(cute, cutlass.Int32, 4),     # paged_kv_indptr
        _fake_1d(cute, cutlass.Int32, 4),     # paged_kv_last_page_len
        _fake_1d(cute, cutlass.Int32, 4),     # work_units
        _fake_1d(cute, cutlass.Uint32, 16),   # O_u32
        i32, i32, i32, i32, i32,              # total_work, num_q_heads, num_kv_heads, page_size, causal
        f32,                                  # softmax_scale_log2
        i32, i32,                             # grid_x, pdl
        _env_stream(cute),
    )


def _attn_decode_paged_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    f32 = cutlass.Float32(0.0)
    return (
        _fake_1d(cute, cutlass.Uint32, 16),   # Q_u32
        _fake_1d(cute, cutlass.Uint8, 1),     # Qs_u8
        _fake_1d(cute, cutlass.Uint8, 16),    # K_pool_u8
        _fake_1d(cute, cutlass.Uint8, 1),     # K_chan_scale_u8
        _fake_1d(cute, cutlass.Uint8, 16),    # V_pool_u8
        _fake_1d(cute, cutlass.Float32, 4),   # V_chan_scale_f32
        _fake_1d(cute, cutlass.Int32, 4),     # block_table
        _fake_1d(cute, cutlass.Int32, 4),     # seq_lens
        _fake_1d(cute, cutlass.Uint16, 16),   # O_u16
        _fake_1d(cute, cutlass.Float32, 4),   # M_partial
        _fake_1d(cute, cutlass.Float32, 4),   # L_partial
        _fake_1d(cute, cutlass.Float32, 4),   # O_partial
        _fake_1d(cute, cutlass.Int32, 4),     # sync_counter
        i32, i32, i32, i32, i32, i32, i32, i32,  # batch, H_q, H_kv, max_blocks, num_splits, target_counter, has_sync, page_size
        f32,                                  # softmax_scale_log2
        i32, i32,                             # grid_x, pdl
        _env_stream(cute),
    )


ATTN_SPECS: tuple[KernelSpec, ...] = (
    # Contiguous MXFP8 prefill (Br=64, Bc={32:128, 64:64, 128:64, 256:32})
    KernelSpec(
        name="mxfp8_attn_fwd_d32_sm120",
        module="kernels.sm120.attn_prefill",
        fn="mxfp8_attn_fwd_d32_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("prefill_tile_order", "pdl_enabled"),
        reg_cap=192,
        make_fake_args=_attn_prefill_args,
    ),
    KernelSpec(
        name="mxfp8_attn_fwd_d64_sm120",
        module="kernels.sm120.attn_prefill",
        fn="mxfp8_attn_fwd_d64_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("prefill_tile_order", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_attn_prefill_args,
    ),
    KernelSpec(
        name="mxfp8_attn_fwd_d128_sm120",
        module="kernels.sm120.attn_prefill",
        fn="mxfp8_attn_fwd_d128_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("prefill_tile_order", "pdl_enabled"),
        reg_cap=192,
        make_fake_args=_attn_prefill_args,
    ),
    KernelSpec(
        name="mxfp8_attn_fwd_d256_sm120",
        module="kernels.sm120.attn_prefill",
        fn="mxfp8_attn_fwd_d256_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("prefill_tile_order", "pdl_enabled"),
        reg_cap=255,
        make_fake_args=_attn_prefill_args,
    ),
    # Paged-KV ragged MXFP8 prefill / extend (Br=64, Bc=32, arbitrary page_size % 32 == 0)
    KernelSpec(
        name="mxfp8_attn_paged_d32_sm120",
        module="kernels.sm120.attn_paged_prefill",
        fn="mxfp8_attn_paged_d32_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=128,
        make_fake_args=_attn_paged_prefill_args,
    ),
    KernelSpec(
        name="mxfp8_attn_paged_d64_sm120",
        module="kernels.sm120.attn_paged_prefill",
        fn="mxfp8_attn_paged_d64_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=168,
        make_fake_args=_attn_paged_prefill_args,
    ),
    KernelSpec(
        name="mxfp8_attn_paged_d128_sm120",
        module="kernels.sm120.attn_paged_prefill",
        fn="mxfp8_attn_paged_d128_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=192,
        make_fake_args=_attn_paged_prefill_args,
    ),
    KernelSpec(
        name="mxfp8_attn_paged_d256_sm120",
        module="kernels.sm120.attn_paged_prefill",
        fn="mxfp8_attn_paged_d256_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=255,
        make_fake_args=_attn_paged_prefill_args,
    ),
    # Paged-KV single-token MXFP8 decode + fused last-CTA split-KV reduce
    KernelSpec(
        name="mxfp8_decode_paged_d32_sm120",
        module="kernels.sm120.attn_decode_paged",
        fn="mxfp8_decode_paged_d32_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("decode_split_target_waves", "force_route", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_attn_decode_paged_args,
    ),
    KernelSpec(
        name="mxfp8_decode_paged_d64_sm120",
        module="kernels.sm120.attn_decode_paged",
        fn="mxfp8_decode_paged_d64_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("decode_split_target_waves", "force_route", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_attn_decode_paged_args,
    ),
    KernelSpec(
        name="mxfp8_decode_paged_d128_sm120",
        module="kernels.sm120.attn_decode_paged",
        fn="mxfp8_decode_paged_d128_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("decode_split_target_waves", "force_route", "pdl_enabled"),
        reg_cap=192,
        make_fake_args=_attn_decode_paged_args,
    ),
    KernelSpec(
        name="mxfp8_decode_paged_d256_sm120",
        module="kernels.sm120.attn_decode_paged",
        fn="mxfp8_decode_paged_d256_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("decode_split_target_waves", "force_route", "pdl_enabled"),
        reg_cap=255,
        make_fake_args=_attn_decode_paged_args,
    ),
)
