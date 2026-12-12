"""SM100 fused shared-expert MoE internal op (`fish_scales_ops_moe::moe_layer_shared`).

Phase 1 (S7): Unified virtual expert `E..E+S-1` for same-format MXFP8+MXFP8 and
MXFP4+MXFP4 (`I_se = S * I`, `E + S <= 1024`), preserving `small_pdl`/`t256`
routing fast paths, single-read `quant_gather`, `FusedFc1Fc2` / `Prefill` GEMM,
and post-peak-liveness `moe_combine_sm100` SE folding (`REG <= 64`).
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import torch

from ..._arch import sm_major
from ..._core.workspace import caching_allocator_upper_bound
from ..._core.config import get_config
from ..._core.device_ctx import current_device_ctx, device_guard
from ..._core.loader import get_tuning_table
from ..quant.base import QuantBase
from . import get_moe_backend
from .base import _COMPACT_TILE_MAX_BLOCKS, _MAX_GROUPS
from .capabilities import SharedExpertCapable
from .sm100 import _sm100_slot_route_decision

_REGION_ALIGN = 1024
_SLOT_TOKEN_TILE = 64
_MOE_SHARED_LIB: torch.library.Library | None = None


def _align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _bf16_storage(t: torch.Tensor) -> torch.Tensor:
    if t.numel() > 0 and (not t.is_contiguous() or t.data_ptr() % 16 != 0):
        return t.contiguous() if not t.is_contiguous() else t.clone()
    return t


def _se_slot_max_expected_m() -> int:
    tbl = get_tuning_table(10)
    return int(tbl["host_family_select"].get("se_slot_max_expected_m", 63))


@dataclasses.dataclass(frozen=True)
class _Sm100SharedPlan:
    m_cap: int
    expected_m_routed: int
    se_slot_max_exp: int
    max_active_groups: int
    num_blocks: int
    rows: int
    tiles_cap: int
    want_slots: bool
    want_tiles: bool
    fused_slot: bool


def _sm100_shared_layer_plan(
    m: int,
    topk: int,
    num_routed: int,
    shared_splits: int,
    hidden: int,
    inter: int,
    *,
    w13_interleaved: bool,
    fp4_weights: bool,
    sm_count: int,
) -> _Sm100SharedPlan:
    e = int(num_routed)
    s = int(shared_splits)
    g_eff = e + s
    rows_routed = m * topk
    m_cap = (rows_routed + 3) // 4 * 4
    expected_m_routed = max(1, (rows_routed + e - 1) // e)
    se_slot_max = _se_slot_max_expected_m()
    max_active_groups = min(rows_routed, e) + s

    nb_routed = max(1, (rows_routed + 127 * min(e, rows_routed)) // 128)
    nb_se = (m + 127) // 128
    num_blocks = nb_routed + s * nb_se
    r = 128 * (num_blocks + 1)

    nt_routed = max(1, (rows_routed + 63 * min(e, rows_routed)) // _SLOT_TOKEN_TILE)
    nt_se = (m + 63) // _SLOT_TOKEN_TILE
    tiles_cap = nt_routed + s * nt_se

    cfg = get_config()
    fused_fc1 = bool(w13_interleaved) and bool(cfg.fc1_fused) and (inter % 128 == 0) and (hidden % 128 == 0)
    if not fused_fc1:
        raise RuntimeError(
            "fish_scales_ops_moe::moe_layer_shared: requires fused SwiGLU FC1 "
            "(w13_interleaved=True, hidden%128==0, inter%128==0, FSO_FC1_FUSED!=0)"
        )

    slot_fc1 = (
        _sm100_slot_route_decision(
            m_cap, 2 * inter, hidden, g_eff, max_active_groups, True, True,
            expected_m_routed, sm_count, fp4_weights=fp4_weights,
            max_expected_override=se_slot_max,
        )
        == "slot"
    )
    slot_fc2 = (
        _sm100_slot_route_decision(
            m_cap, hidden, inter, g_eff, max_active_groups, False, True,
            expected_m_routed, sm_count, fp4_weights=fp4_weights,
            max_expected_override=se_slot_max,
        )
        == "slot"
    )
    want_slots = bool(slot_fc1 or slot_fc2)
    want_tiles = bool(want_slots and m_cap > _SLOT_TOKEN_TILE)
    if want_tiles and num_blocks > _COMPACT_TILE_MAX_BLOCKS:
        want_slots = False
        want_tiles = False
        slot_fc1 = False
        slot_fc2 = False
    fused_slot = bool(cfg.moe_slot_fused and slot_fc1 and slot_fc2)
    return _Sm100SharedPlan(
        m_cap=m_cap,
        expected_m_routed=expected_m_routed,
        se_slot_max_exp=se_slot_max,
        max_active_groups=max_active_groups,
        num_blocks=num_blocks,
        rows=r,
        tiles_cap=tiles_cap,
        want_slots=want_slots,
        want_tiles=want_tiles,
        fused_slot=fused_slot,
    )


def sm100_shared_transient_bytes(
    tokens: int,
    num_routed: int,
    shared_splits: int,
    topk: int,
    hidden: int,
    inter: int,
    *,
    w13_interleaved: bool,
    fp4_weights: bool,
    sm_count: int,
) -> int:
    if tokens == 0:
        return 0
    plan = _sm100_shared_layer_plan(
        tokens, topk, num_routed, shared_splits, hidden, inter,
        w13_interleaved=w13_interleaved, fp4_weights=fp4_weights, sm_count=sm_count,
    )
    a = caching_allocator_upper_bound
    g_eff = num_routed + shared_splits
    r = plan.rows
    sh_off = _align_up(r * hidden, _REGION_ALIGN)
    reg_end = sh_off + 4 * r * (hidden // 128)
    dn_alias = 0 if plan.fused_slot else 2 * r * hidden
    reg_total = max(reg_end, dn_alias)

    total = a(4 * g_eff) + a(4 * (g_eff + 1)) + a(4 * tokens * topk)
    if plan.want_slots:
        total += a(4 * g_eff)
        total += a(4 * (2 + 2 * g_eff + (plan.num_blocks if plan.want_tiles else 0)))
    if plan.want_tiles:
        total += a(4 * (plan.tiles_cap + 1))
    total += a(reg_total)
    if plan.fused_slot:
        total += a(2 * r * hidden)
    total += a(r * inter) + a(4 * r * (inter // 128))
    total += a(2 * tokens * hidden)
    return total


def _moe_layer_shared_cuda(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    sw13: torch.Tensor,
    w2: torch.Tensor,
    sw2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    shared_w13: Optional[torch.Tensor],
    shared_sw13: Optional[torch.Tensor],
    shared_w2: Optional[torch.Tensor],
    shared_sw2: Optional[torch.Tensor],
    shared_gate: Optional[torch.Tensor],
    num_token_non_padded: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    bias_scale: Optional[torch.Tensor],
    kind: str,
    shared_kind: Optional[str],
    num_routed: int,
    shared_splits: int,
    w13_interleaved: bool,
) -> torch.Tensor:
    m = int(hidden.shape[0])
    if m == 0:
        return torch.empty_like(hidden)

    if int(shared_splits) == 0:
        return torch.ops.fish_scales_ops.moe_layer(
            hidden, w13, sw13, w2, sw2, topk_ids, topk_w, bias, bias_scale, kind, w13_interleaved,
        )

    dev = hidden.device
    if sm_major(dev) != 10:
        raise NotImplementedError(
            f"fish_scales_ops_moe::moe_layer_shared: requires Blackwell datacenter sm_100/sm_103, "
            f"got sm_{current_device_ctx(dev).arch}"
        )
    if kind not in ("mxfp8", "mxfp4"):
        raise ValueError(f"fish_scales_ops_moe::moe_layer_shared: unsupported kind {kind!r}")
    if shared_kind is not None and shared_kind != kind:
        raise NotImplementedError(
            f"fish_scales_ops_moe::moe_layer_shared: mixed format ({kind!r} + {shared_kind!r}) "
            f"is planned for Phase 2; Phase 1 supports same-format MXFP8+MXFP8 and MXFP4+MXFP4"
        )
    if shared_w13 is not None or shared_w2 is not None or shared_sw13 is not None or shared_sw2 is not None:
        raise NotImplementedError(
            "fish_scales_ops_moe::moe_layer_shared: separate shared weight tensors are planned for Phase 2; "
            "Phase 1 packs unified [E+S, ...] weights into w13/sw13/w2/sw2"
        )

    e = int(num_routed)
    s = int(shared_splits)
    g_eff = e + s
    if e < 1 or s < 1 or g_eff > _MAX_GROUPS or int(w13.shape[0]) != g_eff or int(w2.shape[0]) != g_eff:
        raise ValueError(
            f"fish_scales_ops_moe::moe_layer_shared: invalid expert counts num_routed={e}, "
            f"shared_splits={s}, w13.shape[0]={int(w13.shape[0])}, w2.shape[0]={int(w2.shape[0])}"
        )

    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        topk_ids = topk_ids.to(torch.int32).contiguous()
    if topk_w.dtype != torch.float32 or not topk_w.is_contiguous():
        topk_w = topk_w.to(torch.float32).contiguous()
    hidden = _bf16_storage(hidden)
    if shared_gate is not None:
        if shared_gate.dtype != torch.float32 or shared_gate.dim() != 1 or not shared_gate.is_contiguous():
            shared_gate = shared_gate.reshape(-1).to(torch.float32).contiguous()
    if num_token_non_padded is not None:
        if num_token_non_padded.dtype != torch.int32 or not num_token_non_padded.is_contiguous():
            num_token_non_padded = num_token_non_padded.reshape(-1).to(torch.int32).contiguous()
    if bias is not None:
        bias = _bf16_storage(bias)
    if bias_scale is not None:
        if bias is None:
            raise ValueError("fish_scales_ops_moe::moe_layer_shared: bias_scale scales bias and needs it")
        if bias_scale.dtype != torch.float32 or bias_scale.dim() != 1 or not bias_scale.is_contiguous():
            bias_scale = bias_scale.reshape(-1).to(torch.float32).contiguous()

    topk = int(topk_ids.shape[1])
    hsz = int(hidden.shape[1])
    n_w = int(w13.shape[1])
    inter = n_w // 2
    fp4_weights = w13.dtype == torch.uint8

    moe_backend = get_moe_backend(dev)
    if not isinstance(moe_backend, SharedExpertCapable) or not moe_backend.supports_shared_expert:
        raise NotImplementedError("fish_scales_ops_moe::moe_layer_shared requires MoESM100 backend")
    quant_backend = QuantBase.for_device(dev, "fish_scales_ops_moe::moe_layer_shared")

    plan = _sm100_shared_layer_plan(
        m, topk, e, s, hsz, inter,
        w13_interleaved=w13_interleaved, fp4_weights=fp4_weights, sm_count=moe_backend.ctx.sm_count,
    )
    r = plan.rows
    fp8 = torch.float8_e4m3fn

    sh_off = _align_up(r * hsz, _REGION_ALIGN)
    reg_end = sh_off + 4 * r * (hsz // 128)
    dn_alias = 0 if plan.fused_slot else 2 * r * hsz
    region = torch.empty(max(reg_end, dn_alias), device=dev, dtype=torch.uint8)
    hq = region[: r * hsz].view(fp8).view(1, r, hsz)
    sh = region[sh_off : sh_off + 4 * r * (hsz // 128)].view(torch.int32).view(1, r * (hsz // 128))
    dq = torch.empty((1, r, inter), device=dev, dtype=fp8)
    sd = torch.empty((1, r * (inter // 128)), device=dev, dtype=torch.int32)
    if plan.fused_slot:
        dn = torch.empty((1, r, hsz), device=dev, dtype=torch.bfloat16)
    else:
        dn = region[: 2 * r * hsz].view(torch.bfloat16).view(1, r, hsz)

    with device_guard(dev):
        masked_m, blk0, slot_of_flat, slots, _shapes, _ptrs, _row_map, _wos, slot_sched, slot_tiles = (
            moe_backend.build_routing_compact(
                topk_ids, e, plan.num_blocks, plan.want_slots, False,
                None, (), None, (), plan.want_tiles,
                num_se=s, n_valid=num_token_non_padded,
            )
        )
        slot_to_expert = slots if plan.want_slots else None
        sched = slot_sched if plan.want_slots else None
        tiles = slot_tiles if plan.want_tiles else None

        quant_backend.run_grouped_gather(
            hidden, slot_of_flat, topk, 1, r, True, hq, sh,
            "fish_scales_ops_moe::moe_layer_shared",
            blk0=blk0, masked_m=masked_m, se_expert0=e, num_se=s,
        )

        a1 = hq.view(r, hsz)
        if plan.fused_slot:
            moe_backend.linear_mxfp8_grouped_compact_fc1_fc2(
                a1, w13, sh, sw13, w2, sw2, masked_m, blk0,
                plan.m_cap, plan.expected_m_routed, plan.max_active_groups,
                slot_to_expert, sched, dq.view(r, inter), sd, dn.view(r, hsz), tiles,
            )
        else:
            moe_backend.linear_mxfp8_grouped_compact_swiglu(
                a1, w13, sh, sw13, masked_m, blk0,
                plan.m_cap, plan.expected_m_routed, plan.max_active_groups,
                slot_to_expert, None, None, dq.view(r, inter), sd, sched, tiles,
                max_expected_override=plan.se_slot_max_exp,
            )
            moe_backend.linear_mxfp8_grouped_compact(
                dq.view(r, inter), w2, sd, sw2, masked_m, blk0,
                plan.m_cap, plan.expected_m_routed, plan.max_active_groups,
                slot_to_expert, None, None, dn.view(r, hsz), sched, tiles,
                max_expected_override=plan.se_slot_max_exp,
            )

        return moe_backend.run_combine_shared(
            dn, slot_of_flat, topk_w, bias, bias_scale, None,
            "fish_scales_ops_moe::moe_layer_shared",
            blk0=blk0, masked_m=masked_m, se_gate=shared_gate, se_expert0=e, num_se=s,
        )


def _moe_layer_shared_fake(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    sw13: torch.Tensor,
    w2: torch.Tensor,
    sw2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    shared_w13: Optional[torch.Tensor],
    shared_sw13: Optional[torch.Tensor],
    shared_w2: Optional[torch.Tensor],
    shared_sw2: Optional[torch.Tensor],
    shared_gate: Optional[torch.Tensor],
    num_token_non_padded: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    bias_scale: Optional[torch.Tensor],
    kind: str,
    shared_kind: Optional[str],
    num_routed: int,
    shared_splits: int,
    w13_interleaved: bool,
) -> torch.Tensor:
    return hidden.new_empty(hidden.shape)


def register_moe_shared_ops() -> None:
    global _MOE_SHARED_LIB
    if _MOE_SHARED_LIB is not None:
        return
    lib = torch.library.Library("fish_scales_ops_moe", "FRAGMENT")
    lib.define(
        "moe_layer_shared("
        "Tensor hidden, "
        "Tensor w13, Tensor sw13, Tensor w2, Tensor sw2, "
        "Tensor topk_ids, Tensor topk_w, "
        "Tensor? shared_w13, Tensor? shared_sw13, Tensor? shared_w2, Tensor? shared_sw2, "
        "Tensor? shared_gate, "
        "Tensor? num_token_non_padded, "
        "Tensor? bias, Tensor? bias_scale, "
        "str kind, str? shared_kind, int num_routed, int shared_splits, bool w13_interleaved"
        ") -> Tensor"
    )
    lib.impl("moe_layer_shared", _moe_layer_shared_cuda, "CUDA")
    lib.impl("moe_layer_shared", _moe_layer_shared_fake, "Meta")
    _MOE_SHARED_LIB = lib
