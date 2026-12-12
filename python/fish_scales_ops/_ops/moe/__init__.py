"""MoE raw ops & host query ops unified under narrow MoEBase + capability protocols.

Dispatches lazily per device via `_ops/moe/registry.py` (`{9: MoESM90, 10: MoESM100, 12: MoESM120}`)
with zero CUDA calls at import time (Gate 3 clean-import safe).
"""
from __future__ import annotations

import torch

from ..._core.device_ctx import current_device_ctx
from .base import (
    _MAX_GROUPS,
    MoEBase,
    _ceil_div,
    _coprime_stride,
    _moe_multi_routing_enabled,
    _moe_pdl_flag,
    _pack_ps_args,
    _validate_compact_common,
    _validate_masked_common,
)
from .capabilities import (
    CompactRouting,
    CompactRoutingMixin,
    FusedCombine,
    SharedExpert,
    SharedExpertCapable,
    SlotRouting,
    SortedRouting,
)
from .registry import (
    _DISPATCHER,
    MoESM90,
    MoESM100,
    MoESM120,
    build_moe_dispatcher,
    get_moe_backend,
)
from .sm100 import (
    _parse_grouped_slot_knob,
    _sm100_prefill_tile_n,
    _sm100_slot_route_decision,
)
from .sm120 import (
    _grouped_grid_x,
    _pick_decode_wide,
    _resolve_moe_grouped_route,
)


def _require_compact(backend: MoEBase, op: str) -> CompactRouting:
    if not isinstance(backend, CompactRouting):
        raise NotImplementedError(
            f"{op}: requires sm_100/sm_103 or sm_120/sm_121, got {backend.ctx.arch_label}"
        )
    return backend


def _require_fused_combine(backend: MoEBase, op: str) -> FusedCombine:
    if not isinstance(backend, FusedCombine):
        raise NotImplementedError(f"{op}: requires sm_120/sm_121, got {backend.ctx.arch_label}")
    return backend


def _require_slot_routing(backend: MoEBase, op: str) -> SlotRouting:
    if not isinstance(backend, SlotRouting):
        raise NotImplementedError(f"{op} is sm_100/sm_103 only, got {backend.ctx.arch_label}")
    return backend


def _require_sorted_routing(backend: MoEBase, op: str) -> SortedRouting:
    if not isinstance(backend, SortedRouting):
        raise NotImplementedError(f"{op} is the sm_90 (H200) grouped path, got {backend.ctx.arch_label}")
    return backend


# -----------------------------------------------------------------------------
# Host query ops (exact 0.3.0 sm_100/sm_103 & sm_120/sm_121 semantics)
# -----------------------------------------------------------------------------

def mxfp8_grouped_swiglu_available(n_w: int, k: int) -> bool:
    ctx = current_device_ctx()
    if ctx.sm_major not in (10, 12):
        return False
    backend = _DISPATCHER.get(ctx.device_index)
    if not isinstance(backend, CompactRouting):
        return False
    return backend.swiglu_available(int(n_w), int(k))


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
    ctx = current_device_ctx()
    if ctx.sm_major != 10:
        return False
    backend = _DISPATCHER.get(ctx.device_index)
    if not isinstance(backend, SlotRouting):
        return False
    return backend.slot_possible(
        int(m_cap), int(n_w), int(k), int(num_groups), int(max_active_groups),
        bool(fused_swiglu), bool(compact), int(expected_m),
    )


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
    ctx = current_device_ctx()
    if ctx.sm_major != 10:
        return False
    backend = _DISPATCHER.get(ctx.device_index)
    if not isinstance(backend, SlotRouting):
        return False
    return backend.problem_shapes_consumed(
        int(m_cap), int(n_w), int(k), int(num_groups), int(max_active_groups),
        bool(fused_swiglu), bool(compact), int(expected_m),
    )


# -----------------------------------------------------------------------------
# MoE Glue Ops: router top-k, routing builders, sorted, combine
# -----------------------------------------------------------------------------

def moe_topk_from_logits(
    logits: torch.Tensor,
    topk: int,
    renormalize: bool = True,
    with_shared_gate: bool = False,
    num_token_non_padded: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (logits.is_cuda and logits.dim() == 2):
        raise RuntimeError("logits must be a CUDA [M, E] tensor")
    if logits.numel() > 0 and logits.shape[1] > 1 and logits.stride(1) != 1:
        raise RuntimeError("logits must have a contiguous expert dimension")
    if logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise RuntimeError("logits must be bf16, fp16 or fp32")
    backend: MoEBase = _DISPATCHER.get(logits.device, "fish_scales_ops::moe_topk_from_logits")
    return backend.topk_from_logits(
        logits, topk, renormalize, with_shared_gate, num_token_non_padded, expert_map
    )


def moe_build_routing(
    topk_ids: torch.Tensor,
    num_groups: int,
    m_cap: int,
    with_slots: bool = False,
    problem_shapes_nk=(),
    topk_w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (topk_ids.is_cuda and topk_ids.dtype == torch.int32):
        raise RuntimeError("topk_ids must be CUDA int32")
    if topk_ids.dim() != 2:
        raise RuntimeError("topk_ids must be [M, topk]")
    if not topk_ids.is_contiguous():
        raise RuntimeError("topk_ids must be contiguous")
    if num_groups < 1 or num_groups > _MAX_GROUPS:
        raise RuntimeError(f"num_groups must be in [1, {_MAX_GROUPS}]")
    if m_cap < 1 or m_cap % 4 != 0:
        raise RuntimeError("m_cap must be a positive multiple of 4")
    backend: MoEBase = _DISPATCHER.get(topk_ids.device, "fish_scales_ops::moe_build_routing")
    return backend.build_routing(
        topk_ids, num_groups, m_cap, with_slots, problem_shapes_nk, topk_w
    )


def moe_build_routing_compact(
    topk_ids: torch.Tensor,
    num_groups: int,
    num_blocks: int,
    with_slots: bool = False,
    with_row_map: bool = False,
    topk_w: torch.Tensor | None = None,
    problem_shapes_nk=(),
    ptr_bases=None,
    ptr_strides=(),
    with_tiles: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    if not (topk_ids.is_cuda and topk_ids.dtype == torch.int32):
        raise RuntimeError("topk_ids must be CUDA int32")
    if topk_ids.dim() != 2:
        raise RuntimeError("topk_ids must be [M, topk]")
    if not topk_ids.is_contiguous():
        raise RuntimeError("topk_ids must be contiguous")
    if num_groups < 1 or num_groups > _MAX_GROUPS:
        raise RuntimeError(f"num_groups must be in [1, {_MAX_GROUPS}]")
    op = "fish_scales_ops::moe_build_routing_compact"
    backend = _require_compact(_DISPATCHER.get(topk_ids.device, op), op)
    return backend.build_routing_compact(
        topk_ids, num_groups, num_blocks, with_slots, with_row_map,
        topk_w, problem_shapes_nk, ptr_bases, ptr_strides, with_tiles,
    )


def moe_build_sorted(
    topk_ids: torch.Tensor,
    num_groups: int,
    block_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (topk_ids.is_cuda and topk_ids.dtype == torch.int32):
        raise RuntimeError("topk_ids must be CUDA int32")
    if topk_ids.dim() != 2 or not topk_ids.is_contiguous():
        raise RuntimeError("topk_ids must be contiguous [M, topk]")
    if num_groups < 1 or num_groups > _MAX_GROUPS:
        raise RuntimeError(f"num_groups must be in [1, {_MAX_GROUPS}]")
    if block_m < 1 or (block_m & (block_m - 1)) != 0:
        raise RuntimeError("block_m must be a positive power of 2 (bitwise-ceil padding)")
    backend: MoEBase = _DISPATCHER.get(topk_ids.device, "fish_scales_ops::moe_build_sorted")
    return backend.build_sorted(topk_ids, num_groups, block_m)


def _run_combine(
    dn: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk_w: torch.Tensor,
    bias: torch.Tensor | None,
    bias_scale: torch.Tensor | None,
    out_opt: torch.Tensor | None,
    op_name: str,
) -> torch.Tensor:
    backend: MoEBase = _DISPATCHER.get(dn.device, op_name)
    return backend.run_combine(dn, slot_of_flat, topk_w, bias, bias_scale, out_opt, op_name)


def moe_combine(
    dn: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk_w: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not (dn.is_cuda and dn.dtype == torch.bfloat16):
        raise RuntimeError("dn must be CUDA bf16")
    if dn.dim() not in (2, 3) or not dn.is_contiguous():
        raise RuntimeError("dn must be contiguous [G, m_cap, H] or [R, H]")
    if not (slot_of_flat.is_cuda and slot_of_flat.dtype == torch.int32 and slot_of_flat.is_contiguous()):
        raise RuntimeError("slot_of_flat must be contiguous int32")
    if not (topk_w.is_cuda and topk_w.dtype == torch.float32 and topk_w.dim() == 2 and topk_w.is_contiguous()):
        raise RuntimeError("topk_w must be contiguous fp32 [M, topk]")
    return _run_combine(dn, slot_of_flat, topk_w, bias, bias_scale, out, "fish_scales_ops::moe_combine")


def moe_combine_sorted(
    dn: torch.Tensor,
    flat_to_sorted: torch.Tensor,
    topk_w: torch.Tensor,
) -> torch.Tensor:
    if not (dn.is_cuda and dn.dtype == torch.bfloat16):
        raise RuntimeError("dn must be CUDA bf16")
    if dn.dim() != 2 or not dn.is_contiguous():
        raise RuntimeError("dn must be contiguous [P_max, H]")
    if not (flat_to_sorted.is_cuda and flat_to_sorted.dtype == torch.int32 and flat_to_sorted.is_contiguous()):
        raise RuntimeError("flat_to_sorted must be contiguous int32")
    if not (topk_w.is_cuda and topk_w.dtype == torch.float32 and topk_w.dim() == 2 and topk_w.is_contiguous()):
        raise RuntimeError("topk_w must be contiguous fp32 [M, topk]")
    return _run_combine(dn, flat_to_sorted, topk_w, None, None, None, "fish_scales_ops::moe_combine_sorted")


# -----------------------------------------------------------------------------
# Blackwell Grouped MXFP8 GEMMs (sm_100/sm_103 + sm_120/sm_121)
# -----------------------------------------------------------------------------

def linear_mxfp8_grouped_masked(
    a_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sa_int32: torch.Tensor,
    sw_int32: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    max_active_groups: int = 0,
    slot_to_expert: torch.Tensor | None = None,
    problem_shapes: torch.Tensor | None = None,
) -> torch.Tensor:
    op = "fish_scales_ops::linear_mxfp8_grouped_masked"
    backend = _require_compact(_DISPATCHER.get(a_fp8.device, op), op)
    return backend.linear_mxfp8_grouped_masked(
        a_fp8, w_fp8, sa_int32, sw_int32, masked_m, expected_m,
        max_active_groups, slot_to_expert, problem_shapes,
    )


def linear_mxfp8_grouped_masked_swiglu(
    a_fp8: torch.Tensor,
    w13_fp8: torch.Tensor,
    sa_int32: torch.Tensor,
    sw13_int32: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    max_active_groups: int = 0,
    slot_to_expert: torch.Tensor | None = None,
    problem_shapes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    op = "fish_scales_ops::linear_mxfp8_grouped_masked_swiglu"
    backend = _require_compact(_DISPATCHER.get(a_fp8.device, op), op)
    return backend.linear_mxfp8_grouped_masked_swiglu(
        a_fp8, w13_fp8, sa_int32, sw13_int32, masked_m, expected_m,
        max_active_groups, slot_to_expert, problem_shapes,
    )


def linear_mxfp8_grouped_masked_combine(
    a_fp8: torch.Tensor,
    w2_fp8: torch.Tensor,
    sa_int32: torch.Tensor,
    sw2_int32: torch.Tensor,
    masked_m: torch.Tensor,
    row_map: torch.Tensor,
    weight_of_slot: torch.Tensor,
    out: torch.Tensor,
    expected_m: int,
    max_active_groups: int = 0,
) -> torch.Tensor:
    op = "fish_scales_ops::linear_mxfp8_grouped_masked_combine"
    backend = _require_fused_combine(_DISPATCHER.get(a_fp8.device, op), op)
    return backend.linear_mxfp8_grouped_masked_combine(
        a_fp8, w2_fp8, sa_int32, sw2_int32, masked_m, row_map, weight_of_slot,
        out, expected_m, max_active_groups,
    )


def linear_mxfp8_grouped_compact(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor,
    m_cap: int,
    expected_m: int,
    max_active_groups: int,
    slot_to_expert: torch.Tensor | None,
    problem_shapes: torch.Tensor | None,
    ptr_arrays: torch.Tensor | None,
    d: torch.Tensor,
    slot_sched: torch.Tensor | None = None,
    slot_tiles: torch.Tensor | None = None,
) -> None:
    op = "linear_mxfp8_grouped_compact"
    backend = _require_compact(_DISPATCHER.get(a.device, op), op)
    backend.linear_mxfp8_grouped_compact(
        a, b, sa, sb, masked_m, blk0, m_cap, expected_m, max_active_groups,
        slot_to_expert, problem_shapes, ptr_arrays, d, slot_sched, slot_tiles,
    )


def linear_mxfp8_grouped_compact_swiglu(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor,
    m_cap: int,
    expected_m: int,
    max_active_groups: int,
    slot_to_expert: torch.Tensor | None,
    problem_shapes: torch.Tensor | None,
    ptr_arrays: torch.Tensor | None,
    dq: torch.Tensor,
    sd: torch.Tensor,
    slot_sched: torch.Tensor | None = None,
    slot_tiles: torch.Tensor | None = None,
) -> None:
    op = "linear_mxfp8_grouped_compact_swiglu"
    backend = _require_compact(_DISPATCHER.get(a.device, op), op)
    backend.linear_mxfp8_grouped_compact_swiglu(
        a, b, sa, sb, masked_m, blk0, m_cap, expected_m, max_active_groups,
        slot_to_expert, problem_shapes, ptr_arrays, dq, sd, slot_sched, slot_tiles,
    )


def linear_mxfp8_grouped_compact_combine(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor,
    row_map: torch.Tensor,
    weight_of_slot: torch.Tensor,
    m_cap: int,
    expected_m: int,
    max_active_groups: int,
    out: torch.Tensor,
) -> None:
    op = "linear_mxfp8_grouped_compact_combine"
    backend = _require_fused_combine(_DISPATCHER.get(a.device, op), op)
    backend.linear_mxfp8_grouped_compact_combine(
        a, b, sa, sb, masked_m, blk0, row_map, weight_of_slot, m_cap, expected_m, max_active_groups, out,
    )


def linear_mxfp8_grouped_compact_fc1_fc2(
    a: torch.Tensor,
    w13: torch.Tensor,
    sa: torch.Tensor,
    sw13: torch.Tensor,
    w2: torch.Tensor,
    sw2: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor,
    m_cap: int,
    expected_m: int,
    max_active_groups: int,
    slot_to_expert: torch.Tensor,
    slot_sched: torch.Tensor,
    dq: torch.Tensor,
    sd: torch.Tensor,
    dn: torch.Tensor,
    slot_tiles: torch.Tensor | None = None,
) -> None:
    op = "linear_mxfp8_grouped_compact_fc1_fc2"
    backend = _require_slot_routing(_DISPATCHER.get(a.device, op), op)
    backend.linear_mxfp8_grouped_compact_fc1_fc2(
        a, w13, sa, sw13, w2, sw2, masked_m, blk0, m_cap, expected_m, max_active_groups,
        slot_to_expert, slot_sched, dq, sd, dn, slot_tiles,
    )


# -----------------------------------------------------------------------------
# Hopper sm_90 Grouped FP8 Raw Ops
# -----------------------------------------------------------------------------

def linear_fp8_grouped_masked(a_fp8, w_fp8, sa, sw, masked_m, expected_m):
    op = "linear_fp8_grouped_masked"
    backend = _require_sorted_routing(_DISPATCHER.get(a_fp8.device, op), op)
    return backend.linear_fp8_grouped_masked(a_fp8, w_fp8, sa, sw, masked_m, int(expected_m))


def linear_fp8_grouped_contiguous(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m, out=None):
    op = "linear_fp8_grouped_contiguous"
    backend = _require_sorted_routing(_DISPATCHER.get(a_fp8.device, op), op)
    return backend.linear_fp8_grouped_contiguous(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_m), int(expected_m), out=out,
    )


def linear_fp8_grouped_contiguous_2wg(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m):
    op = "linear_fp8_grouped_contiguous_2wg"
    backend = _require_sorted_routing(_DISPATCHER.get(a_fp8.device, op), op)
    return backend.linear_fp8_grouped_contiguous_2wg(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_m), int(expected_m),
    )


def linear_fp8_grouped_contiguous_swapab(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m, out=None):
    op = "linear_fp8_grouped_contiguous_swapab"
    backend = _require_sorted_routing(_DISPATCHER.get(a_fp8.device, op), op)
    return backend.linear_fp8_grouped_contiguous_swapab(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_n), int(expected_m), out=out,
    )


def linear_fp8_grouped_contiguous_swapab_pair(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m):
    op = "linear_fp8_grouped_contiguous_swapab_pair"
    backend = _require_sorted_routing(_DISPATCHER.get(a_fp8.device, op), op)
    return backend.linear_fp8_grouped_contiguous_swapab_pair(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_n), int(expected_m),
    )


def linear_fp8_grouped_contiguous_swapab_swiglu(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m):
    op = "linear_fp8_grouped_contiguous_swapab_swiglu"
    backend = _require_sorted_routing(_DISPATCHER.get(a_fp8.device, op), op)
    return backend.linear_fp8_grouped_contiguous_swapab_swiglu(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_n), int(expected_m),
    )


def linear_fp8_grouped_contiguous_swiglu(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m):
    op = "linear_fp8_grouped_contiguous_swiglu"
    backend = _require_sorted_routing(_DISPATCHER.get(a_fp8.device, op), op)
    return backend.linear_fp8_grouped_contiguous_swiglu(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_m), int(expected_m),
    )


__all__ = [
    "_DISPATCHER",
    "MoEBase",
    "MoESM90",
    "MoESM100",
    "MoESM120",
    "CompactRouting",
    "CompactRoutingMixin",
    "SortedRouting",
    "SlotRouting",
    "SharedExpert",
    "SharedExpertCapable",
    "FusedCombine",
    "build_moe_dispatcher",
    "get_moe_backend",
    "mxfp8_grouped_problem_shapes_consumed",
    "mxfp8_grouped_slot_possible",
    "mxfp8_grouped_swiglu_available",
    "mxfp8_grouped_swiglu_fused_route",
    "moe_topk_from_logits",
    "moe_build_routing",
    "moe_build_routing_compact",
    "moe_build_sorted",
    "moe_combine",
    "moe_combine_sorted",
    "linear_mxfp8_grouped_masked",
    "linear_mxfp8_grouped_masked_swiglu",
    "linear_mxfp8_grouped_masked_combine",
    "linear_mxfp8_grouped_compact",
    "linear_mxfp8_grouped_compact_swiglu",
    "linear_mxfp8_grouped_compact_combine",
    "linear_mxfp8_grouped_compact_fc1_fc2",
    "linear_fp8_grouped_masked",
    "linear_fp8_grouped_contiguous",
    "linear_fp8_grouped_contiguous_2wg",
    "linear_fp8_grouped_contiguous_swapab",
    "linear_fp8_grouped_contiguous_swapab_pair",
    "linear_fp8_grouped_contiguous_swapab_swiglu",
    "linear_fp8_grouped_contiguous_swiglu",
    "_resolve_moe_grouped_route",
    "_pick_decode_wide",
    "_grouped_grid_x",
    "_validate_masked_common",
    "_validate_compact_common",
    "_pack_ps_args",
    "_coprime_stride",
    "_moe_pdl_flag",
    "_moe_multi_routing_enabled",
    "_sm100_slot_route_decision",
    "_sm100_prefill_tile_n",
    "_parse_grouped_slot_knob",
    "_run_combine",
    "_ceil_div",
]
