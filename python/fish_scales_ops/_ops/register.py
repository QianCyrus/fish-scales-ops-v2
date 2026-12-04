"""Register all 55 raw fish_scales_ops::* operators in pure Python ("Combination B").

Verbatim 0.3.0 names and schemas:
- 47 CUDA raw ops -> lib.define(schema) + lib.impl(name, fn, "CUDA")
- 8 tensor-free host query ops -> lib.define(schema) + lib.impl(name, fn, "")
- Zero Meta/Fake on any raw op except the 1 INTERNAL_FAKED op
  (`linear_mxfp8_grouped_compact_fc1_fc2`), which is registered in gemm/mxfp8.py
  via @torch.library.register_fake (matching 0.3.0).
- The 4 Python custom ops (`dense_linear`, `dense_linear_quantized`,
  `dense_quantize_activation`, `moe_layer`) are registered by dense/ and moe/.
"""
from __future__ import annotations

import torch

from . import attention as _attn_ops, dense as _dense_ops, moe as _moe_ops, quant as _quant_ops

# Kept alive at module level so torch.library registrations persist for the process lifetime.
_LIB: torch.library.Library | None = None

_HOST_QUERY_SPECS: tuple[tuple[str, str, object], ...] = (
    ("jit_compiler_sm90", "jit_compiler_sm90() -> str", _dense_ops.jit_compiler_sm90),
    ("mxfp8_dense_route_sm120", "mxfp8_dense_route_sm120(int M, int N, int K) -> int[]", _dense_ops.mxfp8_dense_route_sm120),
    (
        "mxfp8_dense_smallm_route_sm120",
        "mxfp8_dense_smallm_route_sm120(int M, int N, int K, bool bf16x) -> int[]",
        _dense_ops.mxfp8_dense_smallm_route_sm120,
    ),
    (
        "mxfp8_grouped_problem_shapes_consumed",
        "mxfp8_grouped_problem_shapes_consumed(int m_cap, int n_w, int k, int num_groups, "
        "int max_active_groups, bool fused_swiglu=False, bool compact=False, int expected_m=0) -> bool",
        _moe_ops.mxfp8_grouped_problem_shapes_consumed,
    ),
    (
        "mxfp8_grouped_slot_possible",
        "mxfp8_grouped_slot_possible(int m_cap, int n_w, int k, int num_groups, "
        "int max_active_groups, bool fused_swiglu=False, bool compact=False, int expected_m=0) -> bool",
        _moe_ops.mxfp8_grouped_slot_possible,
    ),
    (
        "mxfp8_grouped_swiglu_available",
        "mxfp8_grouped_swiglu_available(int n_w, int k) -> bool",
        _moe_ops.mxfp8_grouped_swiglu_available,
    ),
    (
        "mxfp8_grouped_swiglu_fused_route",
        "mxfp8_grouped_swiglu_fused_route(int m_cap, int n_w, int k, int num_groups, "
        "int max_active_groups, bool compact=False, int expected_m=0) -> bool",
        _moe_ops.mxfp8_grouped_swiglu_fused_route,
    ),
    (
        "sm120_smallm_rules",
        "sm120_smallm_rules(int M, int N, int K, int sms) -> int[]",
        _dense_ops.sm120_smallm_rules_impl,
    ),
)

_CUDA_RAW_SPECS: tuple[tuple[str, str, object], ...] = (
    ("linear_bf16", "linear_bf16(Tensor x, Tensor w) -> Tensor", _dense_ops.linear_bf16),
    (
        "linear_fp8",
        "linear_fp8(Tensor x_fp8, Tensor w_fp8, Tensor sx, Tensor sw, "
        "Tensor? bias=None, Tensor? residual=None, int act=0) -> Tensor",
        _dense_ops.linear_fp8,
    ),
    (
        "linear_fp8_grouped_contiguous",
        "linear_fp8_grouped_contiguous(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_m, int expected_m, Tensor(a!)? out=None) -> Tensor",
        _moe_ops.linear_fp8_grouped_contiguous,
    ),
    (
        "linear_fp8_grouped_contiguous_2wg",
        "linear_fp8_grouped_contiguous_2wg(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_m, int expected_m) -> Tensor",
        _moe_ops.linear_fp8_grouped_contiguous_2wg,
    ),
    (
        "linear_fp8_grouped_contiguous_swapab",
        "linear_fp8_grouped_contiguous_swapab(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_n, int expected_m, Tensor(a!)? out=None) -> Tensor",
        _moe_ops.linear_fp8_grouped_contiguous_swapab,
    ),
    (
        "linear_fp8_grouped_contiguous_swapab_pair",
        "linear_fp8_grouped_contiguous_swapab_pair(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_n, int expected_m) -> Tensor",
        _moe_ops.linear_fp8_grouped_contiguous_swapab_pair,
    ),
    (
        "linear_fp8_grouped_contiguous_swapab_swiglu",
        "linear_fp8_grouped_contiguous_swapab_swiglu(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_n, int expected_m) -> (Tensor, Tensor)",
        _moe_ops.linear_fp8_grouped_contiguous_swapab_swiglu,
    ),
    (
        "linear_fp8_grouped_contiguous_swiglu",
        "linear_fp8_grouped_contiguous_swiglu(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_m, int expected_m) -> (Tensor, Tensor)",
        _moe_ops.linear_fp8_grouped_contiguous_swiglu,
    ),
    (
        "linear_fp8_grouped_masked",
        "linear_fp8_grouped_masked(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor masked_m, int expected_m) -> Tensor",
        _moe_ops.linear_fp8_grouped_masked,
    ),
    (
        "linear_mxfp8_bf16x",
        "linear_mxfp8_bf16x(Tensor x, Tensor w_fp8, Tensor sw_int32, "
        "Tensor? bias=None, Tensor? residual=None, int act=0) -> Tensor",
        _dense_ops.linear_mxfp8_bf16x,
    ),
    (
        "linear_mxfp8_grouped_compact",
        "linear_mxfp8_grouped_compact(Tensor a, Tensor b, Tensor sa, Tensor sb, Tensor masked_m, "
        "Tensor blk0, int m_cap, int expected_m, int max_active_groups, Tensor? slot_to_expert, "
        "Tensor? problem_shapes, Tensor? ptr_arrays, Tensor(a!) d, Tensor(c!)? slot_sched=None, "
        "Tensor? slot_tiles=None) -> ()",
        _moe_ops.linear_mxfp8_grouped_compact,
    ),
    (
        "linear_mxfp8_grouped_compact_combine",
        "linear_mxfp8_grouped_compact_combine(Tensor a, Tensor b, Tensor sa, Tensor sb, "
        "Tensor masked_m, Tensor blk0, Tensor row_map, Tensor weight_of_slot, int m_cap, "
        "int expected_m, int max_active_groups, Tensor(a!) out) -> ()",
        _moe_ops.linear_mxfp8_grouped_compact_combine,
    ),
    (
        "linear_mxfp8_grouped_compact_fc1_fc2",
        "linear_mxfp8_grouped_compact_fc1_fc2(Tensor a, Tensor w13, Tensor sa, Tensor sw13, "
        "Tensor w2, Tensor sw2, Tensor masked_m, Tensor blk0, int m_cap, int expected_m, "
        "int max_active_groups, Tensor slot_to_expert, Tensor(a!) slot_sched, Tensor(b!) dq, "
        "Tensor(c!) sd, Tensor(d!) dn, Tensor? slot_tiles=None) -> ()",
        _moe_ops.linear_mxfp8_grouped_compact_fc1_fc2,
    ),
    (
        "linear_mxfp8_grouped_compact_swiglu",
        "linear_mxfp8_grouped_compact_swiglu(Tensor a, Tensor b, Tensor sa, Tensor sb, "
        "Tensor masked_m, Tensor blk0, int m_cap, int expected_m, int max_active_groups, "
        "Tensor? slot_to_expert, Tensor? problem_shapes, Tensor? ptr_arrays, Tensor(a!) dq, "
        "Tensor(b!) sd, Tensor(c!)? slot_sched=None, Tensor? slot_tiles=None) -> ()",
        _moe_ops.linear_mxfp8_grouped_compact_swiglu,
    ),
    (
        "linear_mxfp8_grouped_masked",
        "linear_mxfp8_grouped_masked(Tensor a_fp8, Tensor w_fp8, Tensor sa_int32, Tensor sw_int32, "
        "Tensor masked_m, int expected_m, int max_active_groups=0, Tensor? slot_to_expert=None, "
        "Tensor? problem_shapes=None) -> Tensor",
        _moe_ops.linear_mxfp8_grouped_masked,
    ),
    (
        "linear_mxfp8_grouped_masked_combine",
        "linear_mxfp8_grouped_masked_combine(Tensor a_fp8, Tensor w2_fp8, Tensor sa_int32, "
        "Tensor sw2_int32, Tensor masked_m, Tensor row_map, Tensor weight_of_slot, Tensor(a!) out, "
        "int expected_m, int max_active_groups=0) -> Tensor(a!)",
        _moe_ops.linear_mxfp8_grouped_masked_combine,
    ),
    (
        "linear_mxfp8_grouped_masked_swiglu",
        "linear_mxfp8_grouped_masked_swiglu(Tensor a_fp8, Tensor w13_fp8, Tensor sa_int32, "
        "Tensor sw13_int32, Tensor masked_m, int expected_m, int max_active_groups=0, "
        "Tensor? slot_to_expert=None, Tensor? problem_shapes=None) -> (Tensor, Tensor)",
        _moe_ops.linear_mxfp8_grouped_masked_swiglu,
    ),
    (
        "linear_mxfp8_quantized_raw",
        "linear_mxfp8_quantized_raw(Tensor x_fp8, Tensor w_fp8, Tensor sx_int32, Tensor sw_int32, "
        "Tensor? bias=None, int act=0) -> (Tensor, Tensor)",
        _dense_ops.linear_mxfp8_quantized_raw,
    ),
    (
        "linear_mxfp8_raw",
        "linear_mxfp8_raw(Tensor x_fp8, Tensor w_fp8, Tensor sx_int32, Tensor sw_int32, "
        "Tensor? bias=None, Tensor? residual=None, int act=0) -> Tensor",
        _dense_ops.linear_mxfp8_raw,
    ),
    (
        "linear_qx",
        "linear_qx(Tensor x_bf16, Tensor w_fp8, Tensor sw, "
        "Tensor? bias=None, Tensor? residual=None, int act=0) -> Tensor",
        _dense_ops.linear_qx,
    ),
    (
        "moe_build_routing",
        "moe_build_routing(Tensor topk_ids, int num_groups, int m_cap, bool with_slots=False, "
        "int[] problem_shapes_nk=[], Tensor? topk_w=None) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
        _moe_ops.moe_build_routing,
    ),
    (
        "moe_build_routing_compact",
        "moe_build_routing_compact(Tensor topk_ids, int num_groups, int num_blocks, "
        "bool with_slots=False, bool with_row_map=False, Tensor? topk_w=None, "
        "int[] problem_shapes_nk=[], Tensor[]? ptr_bases=None, int[] ptr_strides=[], "
        "bool with_tiles=False) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
        _moe_ops.moe_build_routing_compact,
    ),
    (
        "moe_build_sorted",
        "moe_build_sorted(Tensor topk_ids, int num_groups, int block_m) -> (Tensor, Tensor, Tensor)",
        _moe_ops.moe_build_sorted,
    ),
    (
        "moe_combine",
        "moe_combine(Tensor dn, Tensor slot_of_flat, Tensor topk_w, Tensor? bias=None, "
        "Tensor? bias_scale=None, Tensor? out=None) -> Tensor",
        _moe_ops.moe_combine,
    ),
    (
        "moe_combine_sorted",
        "moe_combine_sorted(Tensor dn, Tensor flat_to_sorted, Tensor topk_w) -> Tensor",
        _moe_ops.moe_combine_sorted,
    ),
    (
        "moe_topk_from_logits",
        "moe_topk_from_logits(Tensor logits, int topk, bool renormalize=True, "
        "bool with_shared_gate=False, Tensor? num_token_non_padded=None, "
        "Tensor? expert_map=None) -> (Tensor, Tensor, Tensor)",
        _moe_ops.moe_topk_from_logits,
    ),
    (
        "mxfp8_attn_fwd",
        "mxfp8_attn_fwd(Tensor q_fp8, Tensor q_scales, Tensor k_fp8, Tensor k_scales, "
        "Tensor v_fp8, Tensor v_scales, float softmax_scale, bool causal) -> Tensor",
        _attn_ops.mxfp8_attn_fwd,
    ),
    (
        "mxfp8_attn_fwd_paged",
        "mxfp8_attn_fwd_paged(Tensor q_fp8, Tensor q_scales, Tensor k_pool, Tensor k_chan_scale, "
        "Tensor v_pool, Tensor v_chan_scale, Tensor qo_indptr, Tensor paged_kv_indices, "
        "Tensor paged_kv_indptr, Tensor paged_kv_last_page_len, Tensor work_units, "
        "int total_work, bool causal, float softmax_scale) -> Tensor",
        _attn_ops.mxfp8_attn_fwd_paged,
    ),
    (
        "mxfp8_decode_paged",
        "mxfp8_decode_paged(Tensor q_fp8, Tensor q_scales, Tensor k_pool, Tensor k_chan_scale, "
        "Tensor v_pool, Tensor v_chan_scale, Tensor block_table, Tensor seq_lens, "
        "Tensor m_partial, Tensor l_partial, Tensor o_partial, Tensor sync_counter, "
        "int num_splits, int target_counter, float softmax_scale) -> Tensor",
        _attn_ops.mxfp8_decode_paged,
    ),
    ("quantize_128x128", "quantize_128x128(Tensor w, bool use_ue8m0=False) -> (Tensor, Tensor)", _quant_ops.quantize_128x128),
    ("quantize_1x128", "quantize_1x128(Tensor x, bool use_ue8m0=False) -> (Tensor, Tensor)", _quant_ops.quantize_1x128),
    ("quantize_1x128_contract", "quantize_1x128_contract(Tensor x) -> (Tensor, Tensor)", _quant_ops.quantize_1x128_contract),
    (
        "quantize_1x128_grouped_gather_sm90",
        "quantize_1x128_grouped_gather_sm90(Tensor x, Tensor slot_of_flat, int topk, "
        "int num_groups, int m_cap) -> (Tensor, Tensor)",
        _quant_ops.quantize_1x128_grouped_gather_sm90,
    ),
    ("quantize_1x128_packed", "quantize_1x128_packed(Tensor x, bool use_ue8m0=True) -> (Tensor, Tensor)", _quant_ops.quantize_1x128_packed),
    (
        "quantize_1x128_sorted_gather_sm90",
        "quantize_1x128_sorted_gather_sm90(Tensor x, Tensor flat_to_sorted, int p_max, int topk, "
        "Tensor(a!)? x_q=None, Tensor(b!)? sa=None) -> (Tensor, Tensor)",
        _quant_ops.quantize_1x128_sorted_gather_sm90,
    ),
    ("quantize_1x32", "quantize_1x32(Tensor x, bool use_ue8m0=True) -> (Tensor, Tensor)", _quant_ops.quantize_1x32),
    (
        "quantize_1x32_grouped_gather",
        "quantize_1x32_grouped_gather(Tensor x, Tensor slot_of_flat, int topk, int num_groups, "
        "int m_cap, bool use_ue8m0=True) -> (Tensor, Tensor)",
        _quant_ops.quantize_1x32_grouped_gather,
    ),
    (
        "quantize_1x32_grouped_gather_out",
        "quantize_1x32_grouped_gather_out(Tensor x, Tensor slot_of_flat, int topk, int num_groups, "
        "int m_cap, bool use_ue8m0, Tensor(a!) x_q, Tensor(b!) packed) -> ()",
        _quant_ops.quantize_1x32_grouped_gather_out,
    ),
    ("quantize_1x32_packed", "quantize_1x32_packed(Tensor x, bool use_ue8m0=True) -> (Tensor, Tensor)", _quant_ops.quantize_1x32_packed),
    ("repack_fp8_act_scales", "repack_fp8_act_scales(Tensor sx_f32, bool check=True) -> Tensor", _quant_ops.repack_fp8_act_scales),
    ("repack_fp8_wgt_scales", "repack_fp8_wgt_scales(Tensor sw_f32, bool check=True) -> Tensor", _quant_ops.repack_fp8_wgt_scales),
    ("repack_mxfp8_scales", "repack_mxfp8_scales(Tensor scales_f32) -> Tensor", _quant_ops.repack_mxfp8_scales),
    (
        "silu_chunk_mul_quantize_1x128_grouped_sm90",
        "silu_chunk_mul_quantize_1x128_grouped_sm90(Tensor gu, Tensor slot_of_flat) -> (Tensor, Tensor)",
        _quant_ops.silu_chunk_mul_quantize_1x128_grouped_sm90,
    ),
    (
        "silu_chunk_mul_quantize_1x128_sorted_sm90",
        "silu_chunk_mul_quantize_1x128_sorted_sm90(Tensor gu, Tensor flat_to_sorted) -> (Tensor, Tensor)",
        _quant_ops.silu_chunk_mul_quantize_1x128_sorted_sm90,
    ),
    ("silu_chunk_mul_quantize_1x32", "silu_chunk_mul_quantize_1x32(Tensor gu, bool use_ue8m0=True) -> (Tensor, Tensor)", _quant_ops.silu_chunk_mul_quantize_1x32),
    (
        "silu_chunk_mul_quantize_1x32_grouped",
        "silu_chunk_mul_quantize_1x32_grouped(Tensor gu, Tensor slot_of_flat, "
        "bool use_ue8m0=True, bool pairwise=False) -> (Tensor, Tensor)",
        _quant_ops.silu_chunk_mul_quantize_1x32_grouped,
    ),
    (
        "silu_chunk_mul_quantize_1x32_grouped_out",
        "silu_chunk_mul_quantize_1x32_grouped_out(Tensor gu, Tensor slot_of_flat, "
        "bool use_ue8m0, bool pairwise, Tensor(a!) dq, Tensor(b!) sd) -> ()",
        _quant_ops.silu_chunk_mul_quantize_1x32_grouped_out,
    ),
)

assert len(_HOST_QUERY_SPECS) == 8
assert len(_CUDA_RAW_SPECS) == 47


def register_all() -> None:
    global _LIB
    if _LIB is not None:
        return
    lib = torch.library.Library("fish_scales_ops", "FRAGMENT")
    for name, schema, fn in _HOST_QUERY_SPECS:
        lib.define(schema)
        lib.impl(name, fn, "")
    for name, schema, fn in _CUDA_RAW_SPECS:
        lib.define(schema)
        lib.impl(name, fn, "CUDA")
    _LIB = lib
