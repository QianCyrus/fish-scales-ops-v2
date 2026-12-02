"""Single source of truth for all 59 torch.ops.fish_scales_ops.* op schemas.

Matches contracts/0.3.0/op_schemas.txt verbatim:
- 4 Python custom ops (registered via @torch.library.custom_op + .register_fake)
- 47 CUDA raw ops (registered via Library("fish_scales_ops", "FRAGMENT"), impl on "CUDA")
- 8 tensor-free host query ops (registered via Library("fish_scales_ops", "FRAGMENT"), impl on "" catch-all)
- Exactly 5 ops carry Meta/Fake: the 4 PY_CUSTOM_OPS + 1 INTERNAL_FAKED.
- Zero Meta/Fake on CALLER_FAKED or any other raw op.
"""
from __future__ import annotations

PY_CUSTOM_OPS: dict[str, str] = {
    "dense_linear": (
        "(Tensor x, Tensor weight, Tensor scale, str kind, Tensor? bias=None, "
        "Tensor? x_scale=None, Tensor? residual=None, str? activation=None) -> Tensor"
    ),
    "dense_linear_quantized": (
        "(Tensor x, Tensor weight, Tensor scale, str kind, Tensor? bias=None, "
        "Tensor? x_scale=None, str? activation=None) -> (Tensor, Tensor)"
    ),
    "dense_quantize_activation": "(Tensor x) -> (Tensor, Tensor)",
    "moe_layer": (
        "(Tensor hidden, Tensor w13, Tensor sw13, Tensor w2, Tensor sw2, Tensor topk_ids, "
        "Tensor topk_w, Tensor? bias, Tensor? bias_scale, str kind, bool w13_interleaved) -> Tensor"
    ),
}

# 8 tensor-free host query ops registered with dispatch key "" (catch-all) so they run
# without Tensor arguments while keeping has_kernel(Meta) == False.
HOST_QUERY_OPS: dict[str, str] = {
    "jit_compiler_sm90": "jit_compiler_sm90() -> str",
    "mxfp8_dense_route_sm120": "mxfp8_dense_route_sm120(int M, int N, int K) -> int[]",
    "mxfp8_dense_smallm_route_sm120": "mxfp8_dense_smallm_route_sm120(int M, int N, int K, bool bf16x) -> int[]",
    "mxfp8_grouped_problem_shapes_consumed": (
        "mxfp8_grouped_problem_shapes_consumed(int m_cap, int n_w, int k, int num_groups, "
        "int max_active_groups, bool fused_swiglu=False, bool compact=False, int expected_m=0) -> bool"
    ),
    "mxfp8_grouped_slot_possible": (
        "mxfp8_grouped_slot_possible(int m_cap, int n_w, int k, int num_groups, "
        "int max_active_groups, bool fused_swiglu=False, bool compact=False, int expected_m=0) -> bool"
    ),
    "mxfp8_grouped_swiglu_available": "mxfp8_grouped_swiglu_available(int n_w, int k) -> bool",
    "mxfp8_grouped_swiglu_fused_route": (
        "mxfp8_grouped_swiglu_fused_route(int m_cap, int n_w, int k, int num_groups, "
        "int max_active_groups, bool compact=False, int expected_m=0) -> bool"
    ),
    "sm120_smallm_rules": "sm120_smallm_rules(int M, int N, int K, int sms) -> int[]",
}

# 47 CUDA raw ops registered via Library("fish_scales_ops", "FRAGMENT") on dispatch key "CUDA".
CUDA_RAW_OPS: dict[str, str] = {
    "linear_bf16": "linear_bf16(Tensor x, Tensor w) -> Tensor",
    "linear_fp8": (
        "linear_fp8(Tensor x_fp8, Tensor w_fp8, Tensor sx, Tensor sw, "
        "Tensor? bias=None, Tensor? residual=None, int act=0) -> Tensor"
    ),
    "linear_fp8_grouped_contiguous": (
        "linear_fp8_grouped_contiguous(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_m, int expected_m, Tensor(a!)? out=None) -> Tensor"
    ),
    "linear_fp8_grouped_contiguous_2wg": (
        "linear_fp8_grouped_contiguous_2wg(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_m, int expected_m) -> Tensor"
    ),
    "linear_fp8_grouped_contiguous_swapab": (
        "linear_fp8_grouped_contiguous_swapab(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_n, int expected_m, Tensor(a!)? out=None) -> Tensor"
    ),
    "linear_fp8_grouped_contiguous_swapab_pair": (
        "linear_fp8_grouped_contiguous_swapab_pair(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_n, int expected_m) -> Tensor"
    ),
    "linear_fp8_grouped_contiguous_swapab_swiglu": (
        "linear_fp8_grouped_contiguous_swapab_swiglu(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_n, int expected_m) -> (Tensor, Tensor)"
    ),
    "linear_fp8_grouped_contiguous_swiglu": (
        "linear_fp8_grouped_contiguous_swiglu(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor sorted_expert_ids, int block_m, int expected_m) -> (Tensor, Tensor)"
    ),
    "linear_fp8_grouped_masked": (
        "linear_fp8_grouped_masked(Tensor a_fp8, Tensor w_fp8, Tensor sa, Tensor sw, "
        "Tensor masked_m, int expected_m) -> Tensor"
    ),
    "linear_mxfp8_bf16x": (
        "linear_mxfp8_bf16x(Tensor x, Tensor w_fp8, Tensor sw_int32, "
        "Tensor? bias=None, Tensor? residual=None, int act=0) -> Tensor"
    ),
    "linear_mxfp8_grouped_compact": (
        "linear_mxfp8_grouped_compact(Tensor a, Tensor b, Tensor sa, Tensor sb, Tensor masked_m, "
        "Tensor blk0, int m_cap, int expected_m, int max_active_groups, Tensor? slot_to_expert, "
        "Tensor? problem_shapes, Tensor? ptr_arrays, Tensor(a!) d, Tensor(c!)? slot_sched=None, "
        "Tensor? slot_tiles=None) -> ()"
    ),
    "linear_mxfp8_grouped_compact_combine": (
        "linear_mxfp8_grouped_compact_combine(Tensor a, Tensor b, Tensor sa, Tensor sb, "
        "Tensor masked_m, Tensor blk0, Tensor row_map, Tensor weight_of_slot, int m_cap, "
        "int expected_m, int max_active_groups, Tensor(a!) out) -> ()"
    ),
    "linear_mxfp8_grouped_compact_fc1_fc2": (
        "linear_mxfp8_grouped_compact_fc1_fc2(Tensor a, Tensor w13, Tensor sa, Tensor sw13, "
        "Tensor w2, Tensor sw2, Tensor masked_m, Tensor blk0, int m_cap, int expected_m, "
        "int max_active_groups, Tensor slot_to_expert, Tensor(a!) slot_sched, Tensor(b!) dq, "
        "Tensor(c!) sd, Tensor(d!) dn, Tensor? slot_tiles=None) -> ()"
    ),
    "linear_mxfp8_grouped_compact_swiglu": (
        "linear_mxfp8_grouped_compact_swiglu(Tensor a, Tensor b, Tensor sa, Tensor sb, "
        "Tensor masked_m, Tensor blk0, int m_cap, int expected_m, int max_active_groups, "
        "Tensor? slot_to_expert, Tensor? problem_shapes, Tensor? ptr_arrays, Tensor(a!) dq, "
        "Tensor(b!) sd, Tensor(c!)? slot_sched=None, Tensor? slot_tiles=None) -> ()"
    ),
    "linear_mxfp8_grouped_masked": (
        "linear_mxfp8_grouped_masked(Tensor a_fp8, Tensor w_fp8, Tensor sa_int32, Tensor sw_int32, "
        "Tensor masked_m, int expected_m, int max_active_groups=0, Tensor? slot_to_expert=None, "
        "Tensor? problem_shapes=None) -> Tensor"
    ),
    "linear_mxfp8_grouped_masked_combine": (
        "linear_mxfp8_grouped_masked_combine(Tensor a_fp8, Tensor w2_fp8, Tensor sa_int32, "
        "Tensor sw2_int32, Tensor masked_m, Tensor row_map, Tensor weight_of_slot, Tensor(a!) out, "
        "int expected_m, int max_active_groups=0) -> Tensor(a!)"
    ),
    "linear_mxfp8_grouped_masked_swiglu": (
        "linear_mxfp8_grouped_masked_swiglu(Tensor a_fp8, Tensor w13_fp8, Tensor sa_int32, "
        "Tensor sw13_int32, Tensor masked_m, int expected_m, int max_active_groups=0, "
        "Tensor? slot_to_expert=None, Tensor? problem_shapes=None) -> (Tensor, Tensor)"
    ),
    "linear_mxfp8_quantized_raw": (
        "linear_mxfp8_quantized_raw(Tensor x_fp8, Tensor w_fp8, Tensor sx_int32, Tensor sw_int32, "
        "Tensor? bias=None, int act=0) -> (Tensor, Tensor)"
    ),
    "linear_mxfp8_raw": (
        "linear_mxfp8_raw(Tensor x_fp8, Tensor w_fp8, Tensor sx_int32, Tensor sw_int32, "
        "Tensor? bias=None, Tensor? residual=None, int act=0) -> Tensor"
    ),
    "linear_qx": (
        "linear_qx(Tensor x_bf16, Tensor w_fp8, Tensor sw, "
        "Tensor? bias=None, Tensor? residual=None, int act=0) -> Tensor"
    ),
    "moe_build_routing": (
        "moe_build_routing(Tensor topk_ids, int num_groups, int m_cap, bool with_slots=False, "
        "int[] problem_shapes_nk=[], Tensor? topk_w=None) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    "moe_build_routing_compact": (
        "moe_build_routing_compact(Tensor topk_ids, int num_groups, int num_blocks, "
        "bool with_slots=False, bool with_row_map=False, Tensor? topk_w=None, "
        "int[] problem_shapes_nk=[], Tensor[]? ptr_bases=None, int[] ptr_strides=[], "
        "bool with_tiles=False) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    "moe_build_sorted": (
        "moe_build_sorted(Tensor topk_ids, int num_groups, int block_m) -> (Tensor, Tensor, Tensor)"
    ),
    "moe_combine": (
        "moe_combine(Tensor dn, Tensor slot_of_flat, Tensor topk_w, Tensor? bias=None, "
        "Tensor? bias_scale=None, Tensor? out=None) -> Tensor"
    ),
    "moe_combine_sorted": (
        "moe_combine_sorted(Tensor dn, Tensor flat_to_sorted, Tensor topk_w) -> Tensor"
    ),
    "moe_topk_from_logits": (
        "moe_topk_from_logits(Tensor logits, int topk, bool renormalize=True, "
        "bool with_shared_gate=False, Tensor? num_token_non_padded=None, "
        "Tensor? expert_map=None) -> (Tensor, Tensor, Tensor)"
    ),
    "mxfp8_attn_fwd": (
        "mxfp8_attn_fwd(Tensor q_fp8, Tensor q_scales, Tensor k_fp8, Tensor k_scales, "
        "Tensor v_fp8, Tensor v_scales, float softmax_scale, bool causal) -> Tensor"
    ),
    "mxfp8_attn_fwd_paged": (
        "mxfp8_attn_fwd_paged(Tensor q_fp8, Tensor q_scales, Tensor k_pool, Tensor k_chan_scale, "
        "Tensor v_pool, Tensor v_chan_scale, Tensor qo_indptr, Tensor paged_kv_indices, "
        "Tensor paged_kv_indptr, Tensor paged_kv_last_page_len, Tensor work_units, "
        "int total_work, bool causal, float softmax_scale) -> Tensor"
    ),
    "mxfp8_decode_paged": (
        "mxfp8_decode_paged(Tensor q_fp8, Tensor q_scales, Tensor k_pool, Tensor k_chan_scale, "
        "Tensor v_pool, Tensor v_chan_scale, Tensor block_table, Tensor seq_lens, "
        "Tensor m_partial, Tensor l_partial, Tensor o_partial, Tensor sync_counter, "
        "int num_splits, int target_counter, float softmax_scale) -> Tensor"
    ),
    "quantize_128x128": "quantize_128x128(Tensor w, bool use_ue8m0=False) -> (Tensor, Tensor)",
    "quantize_1x128": "quantize_1x128(Tensor x, bool use_ue8m0=False) -> (Tensor, Tensor)",
    "quantize_1x128_contract": "quantize_1x128_contract(Tensor x) -> (Tensor, Tensor)",
    "quantize_1x128_grouped_gather_sm90": (
        "quantize_1x128_grouped_gather_sm90(Tensor x, Tensor slot_of_flat, int topk, "
        "int num_groups, int m_cap) -> (Tensor, Tensor)"
    ),
    "quantize_1x128_packed": "quantize_1x128_packed(Tensor x, bool use_ue8m0=True) -> (Tensor, Tensor)",
    "quantize_1x128_sorted_gather_sm90": (
        "quantize_1x128_sorted_gather_sm90(Tensor x, Tensor flat_to_sorted, int p_max, int topk, "
        "Tensor(a!)? x_q=None, Tensor(b!)? sa=None) -> (Tensor, Tensor)"
    ),
    "quantize_1x32": "quantize_1x32(Tensor x, bool use_ue8m0=True) -> (Tensor, Tensor)",
    "quantize_1x32_grouped_gather": (
        "quantize_1x32_grouped_gather(Tensor x, Tensor slot_of_flat, int topk, int num_groups, "
        "int m_cap, bool use_ue8m0=True) -> (Tensor, Tensor)"
    ),
    "quantize_1x32_grouped_gather_out": (
        "quantize_1x32_grouped_gather_out(Tensor x, Tensor slot_of_flat, int topk, int num_groups, "
        "int m_cap, bool use_ue8m0, Tensor(a!) x_q, Tensor(b!) packed) -> ()"
    ),
    "quantize_1x32_packed": "quantize_1x32_packed(Tensor x, bool use_ue8m0=True) -> (Tensor, Tensor)",
    "repack_fp8_act_scales": "repack_fp8_act_scales(Tensor sx_f32, bool check=True) -> Tensor",
    "repack_fp8_wgt_scales": "repack_fp8_wgt_scales(Tensor sw_f32, bool check=True) -> Tensor",
    "repack_mxfp8_scales": "repack_mxfp8_scales(Tensor scales_f32) -> Tensor",
    "silu_chunk_mul_quantize_1x128_grouped_sm90": (
        "silu_chunk_mul_quantize_1x128_grouped_sm90(Tensor gu, Tensor slot_of_flat) -> (Tensor, Tensor)"
    ),
    "silu_chunk_mul_quantize_1x128_sorted_sm90": (
        "silu_chunk_mul_quantize_1x128_sorted_sm90(Tensor gu, Tensor flat_to_sorted) -> (Tensor, Tensor)"
    ),
    "silu_chunk_mul_quantize_1x32": (
        "silu_chunk_mul_quantize_1x32(Tensor gu, bool use_ue8m0=True) -> (Tensor, Tensor)"
    ),
    "silu_chunk_mul_quantize_1x32_grouped": (
        "silu_chunk_mul_quantize_1x32_grouped(Tensor gu, Tensor slot_of_flat, "
        "bool use_ue8m0=True, bool pairwise=False) -> (Tensor, Tensor)"
    ),
    "silu_chunk_mul_quantize_1x32_grouped_out": (
        "silu_chunk_mul_quantize_1x32_grouped_out(Tensor gu, Tensor slot_of_flat, "
        "bool use_ue8m0, bool pairwise, Tensor(a!) dq, Tensor(b!) sd) -> ()"
    ),
}

CALLER_FAKED: tuple[str, ...] = (
    "linear_qx",
    "linear_fp8",
    "linear_mxfp8_raw",
    "quantize_1x128",
    "quantize_1x32",
    "repack_mxfp8_scales",
    "repack_fp8_act_scales",
    "repack_fp8_wgt_scales",
)

INTERNAL_FAKED: tuple[str, ...] = (
    "linear_mxfp8_grouped_compact_fc1_fc2",
)

assert len(PY_CUSTOM_OPS) == 4
assert len(HOST_QUERY_OPS) == 8
assert len(CUDA_RAW_OPS) == 47
assert set(PY_CUSTOM_OPS).isdisjoint(HOST_QUERY_OPS)
assert set(PY_CUSTOM_OPS).isdisjoint(CUDA_RAW_OPS)
assert set(HOST_QUERY_OPS).isdisjoint(CUDA_RAW_OPS)
