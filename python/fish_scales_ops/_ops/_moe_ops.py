"""MoE raw ops & host query ops (exact sm_120 queries; Phase 4 AOT kernels)."""
from __future__ import annotations

from .._core.config import get_config
from .._core.device_ctx import current_device_ctx


# -----------------------------------------------------------------------------
# Host query ops (exact 0.3.0 sm_120 semantics)
# -----------------------------------------------------------------------------

def mxfp8_grouped_swiglu_available(n_w: int, k: int) -> bool:
    ctx = current_device_ctx()
    if ctx.sm_major != 12:
        return False
    if not get_config().fc1_fused:
        return False
    return (n_w % 2 == 0) and ((n_w // 2) % 128 == 0) and (k % 128 == 0)


def mxfp8_grouped_swiglu_fused_route(
    m_cap: int,
    n_w: int,
    k: int,
    num_groups: int,
    max_active_groups: int,
    compact: bool = False,
    expected_m: int = 0,
) -> bool:
    return mxfp8_grouped_swiglu_available(n_w, k)


def mxfp8_grouped_slot_possible(
    m_cap: int,
    n_w: int,
    k: int,
    num_groups: int,
    max_active_groups: int,
    fused_swiglu: bool = False,
    compact: bool = False,
    expected_m: int = 0,
) -> bool:
    # sm_120 has no sm_100 slot route
    return False


def mxfp8_grouped_problem_shapes_consumed(
    m_cap: int,
    n_w: int,
    k: int,
    num_groups: int,
    max_active_groups: int,
    fused_swiglu: bool = False,
    compact: bool = False,
    expected_m: int = 0,
) -> bool:
    # sm_120 has no sm_100 pointer-array route
    return False


# -----------------------------------------------------------------------------
# sm_120 MoE glue & grouped GEMM raw ops (Phase 4 AOT kernels)
# -----------------------------------------------------------------------------

def _phase4(name: str):
    raise NotImplementedError(f"{name} AOT kernel is scheduled for Phase 4")


def moe_topk_from_logits(logits, topk, renormalize=True, with_shared_gate=False, num_token_non_padded=None, expert_map=None):
    return _phase4("moe_topk_from_logits")


def moe_build_routing(topk_ids, num_groups, m_cap, with_slots=False, problem_shapes_nk=(), topk_w=None):
    return _phase4("moe_build_routing")


def moe_build_routing_compact(
    topk_ids, num_groups, num_blocks, with_slots=False, with_row_map=False,
    topk_w=None, problem_shapes_nk=(), ptr_bases=None, ptr_strides=(), with_tiles=False,
):
    return _phase4("moe_build_routing_compact")


def moe_build_sorted(topk_ids, num_groups, block_m):
    return _phase4("moe_build_sorted")


def moe_combine(dn, slot_of_flat, topk_w, bias=None, bias_scale=None, out=None):
    return _phase4("moe_combine")


def moe_combine_sorted(dn, flat_to_sorted, topk_w):
    return _phase4("moe_combine_sorted")


def linear_mxfp8_grouped_masked(
    a_fp8, w_fp8, sa_int32, sw_int32, masked_m, expected_m,
    max_active_groups=0, slot_to_expert=None, problem_shapes=None,
):
    return _phase4("linear_mxfp8_grouped_masked")


def linear_mxfp8_grouped_masked_swiglu(
    a_fp8, w13_fp8, sa_int32, sw13_int32, masked_m, expected_m,
    max_active_groups=0, slot_to_expert=None, problem_shapes=None,
):
    return _phase4("linear_mxfp8_grouped_masked_swiglu")


def linear_mxfp8_grouped_masked_combine(
    a_fp8, w2_fp8, sa_int32, sw2_int32, masked_m, row_map, weight_of_slot, out,
    expected_m, max_active_groups=0,
):
    return _phase4("linear_mxfp8_grouped_masked_combine")


def linear_mxfp8_grouped_compact(
    a, b, sa, sb, masked_m, blk0, m_cap, expected_m, max_active_groups,
    slot_to_expert, problem_shapes, ptr_arrays, d, slot_sched=None, slot_tiles=None,
):
    return _phase4("linear_mxfp8_grouped_compact")


def linear_mxfp8_grouped_compact_swiglu(
    a, b, sa, sb, masked_m, blk0, m_cap, expected_m, max_active_groups,
    slot_to_expert, problem_shapes, ptr_arrays, dq, sd, slot_sched=None, slot_tiles=None,
):
    return _phase4("linear_mxfp8_grouped_compact_swiglu")


def linear_mxfp8_grouped_compact_combine(
    a, b, sa, sb, masked_m, blk0, row_map, weight_of_slot, m_cap, expected_m, max_active_groups, out,
):
    return _phase4("linear_mxfp8_grouped_compact_combine")


def linear_mxfp8_grouped_compact_fc1_fc2(
    a, w13, sa, sw13, w2, sw2, masked_m, blk0, m_cap, expected_m, max_active_groups,
    slot_to_expert, slot_sched, dq, sd, dn, slot_tiles=None,
):
    raise NotImplementedError("linear_mxfp8_grouped_compact_fc1_fc2 is sm_100/sm_103 only")


# -----------------------------------------------------------------------------
# sm_90-only grouped FP8 raw ops (refused cleanly on sm_120)
# -----------------------------------------------------------------------------

def linear_fp8_grouped_masked(a_fp8, w_fp8, sa, sw, masked_m, expected_m):
    raise NotImplementedError("linear_fp8_grouped_masked is the sm_90 (H200) grouped path")


def linear_fp8_grouped_contiguous(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m, out=None):
    raise NotImplementedError("linear_fp8_grouped_contiguous is the sm_90 (H200) grouped path")


def linear_fp8_grouped_contiguous_2wg(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m):
    raise NotImplementedError("linear_fp8_grouped_contiguous_2wg is the sm_90 (H200) grouped path")


def linear_fp8_grouped_contiguous_swapab(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m, out=None):
    raise NotImplementedError("linear_fp8_grouped_contiguous_swapab is the sm_90 (H200) grouped path")


def linear_fp8_grouped_contiguous_swapab_pair(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m):
    raise NotImplementedError("linear_fp8_grouped_contiguous_swapab_pair is the sm_90 (H200) grouped path")


def linear_fp8_grouped_contiguous_swapab_swiglu(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m):
    raise NotImplementedError("linear_fp8_grouped_contiguous_swapab_swiglu is the sm_90 (H200) grouped path")


def linear_fp8_grouped_contiguous_swiglu(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m):
    raise NotImplementedError("linear_fp8_grouped_contiguous_swiglu is the sm_90 (H200) grouped path")
