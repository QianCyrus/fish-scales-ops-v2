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


def _raw_stream(cute):
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False)


def _attn_paged_prefill_args(cute, cutlass):
    i64 = cutlass.Int64(0)
    i32 = cutlass.Int32(0)
    f32 = cutlass.Float32(0.0)
    return (
        i64, i64, i64, i64, i64, i64,         # q, qs, k_pool, k_cs, v_pool, v_cs raw ptrs
        i64, i64, i64, i64, i64, i64,         # qo_indptr, kv_indices, kv_indptr, kv_last_len, work_units, o raw ptrs
        i32, i32, i32, i32, i32, i32,         # num_pages, total_work, num_q_heads, num_kv_heads, page_size, causal
        f32,                                  # softmax_scale_log2
        i32, i32,                             # grid_x, pdl
        _raw_stream(cute),
    )


def _attn_decode_paged_args(cute, cutlass):
    i64 = cutlass.Int64(0)
    i32 = cutlass.Int32(0)
    f32 = cutlass.Float32(0.0)
    return (
        i64, i64, i64, i64, i64, i64,         # q, qs, k_pool, k_cs, v_pool, v_cs raw ptrs
        i64, i64, i64,                        # block_table, seq_lens, o raw ptrs
        i64, i64, i64, i64,                   # m_partial, l_partial, o_partial, sync_counter raw ptrs
        i32, i32, i32, i32, i32, i32, i32, i32,  # batch, H_q, H_kv, max_blocks, num_splits, target_counter, has_sync, page_size
        f32,                                  # softmax_scale_log2
        i32, i32,                             # grid_x, pdl
        _raw_stream(cute),
    )


def _attn_decode_plan_splits_args(cute, cutlass):
    i64 = cutlass.Int64(0)
    i32 = cutlass.Int32(0)
    return (
        i64, i64, i64,                        # seq_lens, work_table, plan_header raw ptrs
        i32, i32, i32, i32,                   # batch, H_q, H_kv, head_dim
        i32, i32, i32, i32,                   # num_sms, max_ctas, partial_stride, force_unsplit
        _raw_stream(cute),
    )


def _attn_decode_paged_dyn_args(cute, cutlass):
    i64 = cutlass.Int64(0)
    i32 = cutlass.Int32(0)
    f32 = cutlass.Float32(0.0)
    return (
        i64, i64, i64, i64, i64, i64,         # q, qs, k_pool, k_cs, v_pool, v_cs raw ptrs
        i64, i64, i64,                        # block_table, seq_lens, o raw ptrs
        i64, i64, i64, i64,                   # m_partial, l_partial, o_partial, sync_counter raw ptrs
        i64, i64,                             # work_table, plan_header raw ptrs
        i32, i32, i32, i32, i32, i32,         # batch, H_q, H_kv, max_blocks, partial_stride, page_size
        f32,                                  # softmax_scale_log2
        i32, i32,                             # grid_x, pdl
        _raw_stream(cute),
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
        reg_cap=255,
        make_fake_args=_attn_prefill_args,
    ),
    KernelSpec(
        name="mxfp8_attn_fwd_d64_sm120",
        module="kernels.sm120.attn_prefill",
        fn="mxfp8_attn_fwd_d64_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("prefill_tile_order", "pdl_enabled"),
        reg_cap=255,
        make_fake_args=_attn_prefill_args,
    ),
    KernelSpec(
        name="mxfp8_attn_fwd_d128_sm120",
        module="kernels.sm120.attn_prefill",
        fn="mxfp8_attn_fwd_d128_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("prefill_tile_order", "pdl_enabled"),
        reg_cap=255,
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
        reg_cap=255,
        make_fake_args=_attn_paged_prefill_args,
    ),
    KernelSpec(
        name="mxfp8_attn_paged_d64_sm120",
        module="kernels.sm120.attn_paged_prefill",
        fn="mxfp8_attn_paged_d64_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=255,
        make_fake_args=_attn_paged_prefill_args,
    ),
    KernelSpec(
        name="mxfp8_attn_paged_d128_sm120",
        module="kernels.sm120.attn_paged_prefill",
        fn="mxfp8_attn_paged_d128_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=255,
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
        workspace_formula="(B * H_q * (num_splits * (D + 2) + 1) * 4) if num_splits > 1 else 0",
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
        workspace_formula="(B * H_q * (num_splits * (D + 2) + 1) * 4) if num_splits > 1 else 0",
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
        workspace_formula="(B * H_q * (num_splits * (D + 2) + 1) * 4) if num_splits > 1 else 0",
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
        workspace_formula="(B * H_q * (num_splits * (D + 2) + 1) * 4) if num_splits > 1 else 0",
        reg_cap=255,
        make_fake_args=_attn_decode_paged_args,
    ),
    # Step-level GPU dynamic KV Split-K planner (single-CTA, CUDA Graph native)
    KernelSpec(
        name="mxfp8_decode_plan_splits_sm120",
        module="kernels.sm120.attn_decode_paged",
        fn="mxfp8_decode_plan_splits_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("decode_split_target_waves", "force_route", "pdl_enabled"),
        workspace_formula="(max_ctas * 4 + 4) * 4",
        reg_cap=128,
        make_fake_args=_attn_decode_plan_splits_args,
    ),
    # Dynamic per-request Split-K paged MXFP8 decode (reads compact 16B work-table)
    KernelSpec(
        name="mxfp8_decode_paged_dyn_d32_sm120",
        module="kernels.sm120.attn_decode_paged",
        fn="mxfp8_decode_paged_dyn_d32_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("decode_split_target_waves", "force_route", "pdl_enabled"),
        workspace_formula="(max_ctas * 4 + 4 + H_q * partial_stride * (D + 2) + max(1, B) * H_q) * 4",
        reg_cap=128,
        make_fake_args=_attn_decode_paged_dyn_args,
    ),
    KernelSpec(
        name="mxfp8_decode_paged_dyn_d64_sm120",
        module="kernels.sm120.attn_decode_paged",
        fn="mxfp8_decode_paged_dyn_d64_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("decode_split_target_waves", "force_route", "pdl_enabled"),
        workspace_formula="(max_ctas * 4 + 4 + H_q * partial_stride * (D + 2) + max(1, B) * H_q) * 4",
        reg_cap=128,
        make_fake_args=_attn_decode_paged_dyn_args,
    ),
    KernelSpec(
        name="mxfp8_decode_paged_dyn_d128_sm120",
        module="kernels.sm120.attn_decode_paged",
        fn="mxfp8_decode_paged_dyn_d128_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("decode_split_target_waves", "force_route", "pdl_enabled"),
        workspace_formula="(max_ctas * 4 + 4 + H_q * partial_stride * (D + 2) + max(1, B) * H_q) * 4",
        reg_cap=192,
        make_fake_args=_attn_decode_paged_dyn_args,
    ),
    KernelSpec(
        name="mxfp8_decode_paged_dyn_d256_sm120",
        module="kernels.sm120.attn_decode_paged",
        fn="mxfp8_decode_paged_dyn_d256_sm120",
        family="attention",
        tuning_family="attention",
        route_fields=("decode_split_target_waves", "force_route", "pdl_enabled"),
        workspace_formula="(max_ctas * 4 + 4 + H_q * partial_stride * (D + 2) + max(1, B) * H_q) * 4",
        reg_cap=255,
        make_fake_args=_attn_decode_paged_dyn_args,
    ),
)
