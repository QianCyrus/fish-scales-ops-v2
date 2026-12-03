"""MoE raw ops & host query ops (exact 0.3.0 sm_120 contracts, Phase 4 AOT CuTe-DSL kernels)."""
from __future__ import annotations

import math
import re

import torch

from .._core.config import get_config, log_stderr
from .._core.device_ctx import current_device_ctx, device_guard, get_device_ctx
from .._core.fast_divmod import fast_divmod_u32_params
from .._core.loader import get_kernel, get_tuning_table
from .._core.routing import resolve_force_and_bi
from ._align import (
    require_bf16_vector_aligned,
    require_out_aligned,
    require_tma_aligned,
    require_tma_store_aligned,
)

_MAX_GROUPS = 1024
_MAX_PROBLEM_SHAPES = 4
_ROUTER_MAX_TOPK = 8
_COMPACT_ROWS = 128
_COMPACT_TILE_ROWS = 64
_COMPACT_TILE_MAX_BLOCKS = 1 << 13
_ROUTING_MULTI_MIN_PAIRS = 4096
_ROUTING_MULTI_PAIRS_PER_CTA = 256
_ROUTING_MULTI_MAX_CTAS = 132
_INT32_MAX = (1 << 31) - 1

_KERNEL_CACHE: dict[str, object] = {}


def _cached_kernel(name: str):
    fn = _KERNEL_CACHE.get(name)
    if fn is None:
        fn = get_kernel(name)
        _KERNEL_CACHE[name] = fn
    return fn


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _require_sm120(op: str, device: torch.device):
    ctx = get_device_ctx(device)
    if ctx.sm_major != 12:
        raise NotImplementedError(f"{op}: requires sm_120/sm_121, got {ctx.arch_label}")
    return ctx


def _require_glue_arch(op: str, device: torch.device):
    ctx = get_device_ctx(device)
    if ctx.sm_major not in (9, 10, 12):
        raise NotImplementedError(f"{op}: requires sm_90, sm_100/sm_103, or sm_120/sm_121, got {ctx.arch_label}")
    return ctx


def _require_blackwell(op: str, device: torch.device):
    ctx = get_device_ctx(device)
    if ctx.sm_major not in (10, 12):
        raise NotImplementedError(f"{op}: requires sm_100/sm_103 or sm_120/sm_121, got {ctx.arch_label}")
    return ctx


def _arch_sfx(sm_major: int) -> str:
    if sm_major == 9:
        return "sm90"
    return "sm100" if sm_major == 10 else "sm120"


def _moe_pdl_flag(arch_major: int | None = None) -> int:
    cfg = get_config()
    m_cfg = get_tuning_table(arch_major)["families"]["moe_grouped"]
    return 1 if (cfg.pdl_enabled and int(m_cfg.get("pdl_enabled", 1)) != 0) else 0


def _moe_multi_routing_enabled() -> bool:
    raw = get_config().moe_routing_multi
    if raw is not None and raw != "":
        m = re.match(r"\s*[+-]?\d+", raw)
        return m is not None and int(m.group(0)) != 0
    return True


def _pack_ps_args(problem_shapes_nk) -> tuple[int, tuple[int, ...]]:
    nk = list(problem_shapes_nk)
    if len(nk) % 2 != 0:
        raise RuntimeError(f"problem_shapes_nk must be a flat list of (N, K) pairs, got {len(nk)} ints")
    num_ps = len(nk) // 2
    if num_ps > _MAX_PROBLEM_SHAPES:
        raise RuntimeError(
            f"problem_shapes_nk names {num_ps} GEMMs; at most {_MAX_PROBLEM_SHAPES} are supported"
        )
    vals = [0] * (_MAX_PROBLEM_SHAPES * 2)
    for p in range(num_ps):
        n, k = int(nk[2 * p]), int(nk[2 * p + 1])
        if n < 1 or k < 1 or n > _INT32_MAX or k > _INT32_MAX:
            raise RuntimeError(f"problem_shapes_nk pair {p} = ({n}, {k}) must be positive int32")
        vals[2 * p] = n
        vals[2 * p + 1] = k
    return num_ps, tuple(vals)


def _coprime_stride(num_groups: int, order_hint: int) -> int:
    if order_hint == 0 or num_groups <= 2:
        return 1
    cand = (order_hint * 2 + 1) % num_groups
    if cand < 1:
        cand = 1
    while math.gcd(cand, num_groups) != 1:
        cand = (cand + 1) % num_groups
        if cand == 0:
            cand = 1
    return cand


def _resolve_moe_grouped_route(
    m_cap: int,
    expected_m: int,
    num_groups: int,
    max_active_groups: int = 0,
) -> tuple[str, int, int, int]:
    """Return (route, perm_stride, group_block, pdl) from tuned/sm120a.json + config.

    Routes: 'decode' (16x64 s4), 'dec16x128' (16x128 s2/s4), 'dec16x128s4' (16x128 s4),
            'mid32' (32x128), 'pf64' (64x128 s3), 'prefill' (128x128 s2).
    """
    cfg = get_config()
    m_cfg = get_tuning_table()["families"]["moe_grouped"]
    bi, force = resolve_force_and_bi(m_cfg, arch_major=12)

    decode_m_gate = cfg.moe_decode_gate if cfg.moe_decode_gate >= 0 else int(m_cfg["decode_m_gate"])
    group_order = cfg.moe_group_order if cfg.moe_group_order >= 0 else int(m_cfg["group_order"])
    group_block = cfg.moe_group_block if cfg.moe_group_block > 0 else int(m_cfg["group_block"])
    pdl = 1 if (cfg.pdl_enabled and int(m_cfg.get("pdl_enabled", 1)) != 0) else 0

    if bi:
        perm_stride = 1
        group_block = 1
    else:
        perm_stride = _coprime_stride(num_groups, group_order)

    if force == 0:
        route = "decode"
    elif force == 1:
        route = "prefill"
    elif not bi and cfg.force_tile is not None:
        parts = [p.strip() for p in cfg.force_tile.split(",")]
        try:
            tm = int(parts[0])
        except ValueError:
            tm = 64
        tn = 0
        st = 0
        if len(parts) >= 2:
            try:
                tn = int(parts[1])
            except ValueError:
                tn = 0
        if len(parts) >= 3:
            try:
                st = int(parts[2])
            except ValueError:
                st = 0
        if tm <= 16:
            if tn >= 128:
                route = "dec16x128s4" if st >= 4 else "dec16x128"
            else:
                route = "decode"
        elif tm <= 32:
            route = "mid32"
        elif tm <= 64:
            route = "pf64x256" if tn >= 256 else "pf64"
        else:
            route = "prefill"
    elif decode_m_gate > 0 and ((m_cap <= decode_m_gate) or (expected_m <= decode_m_gate)):
        route = "decode"
    elif decode_m_gate > 0 and (expected_m <= decode_m_gate * 2):
        route = "pf64"
    elif decode_m_gate > 0 and (expected_m <= decode_m_gate * 4):
        route = "pf64x256"
    else:
        route = "prefill"

    log_stderr(
        f"moe_grouped route={route} "
        f"m_cap={m_cap} em={expected_m} G={num_groups} mag={max_active_groups} "
        f"perm={perm_stride} gb={group_block} bi={bi}"
    )
    return route, perm_stride, group_block, pdl


def _pick_decode_wide(
    route: str,
    m_cap: int,
    n: int,
    max_active_groups: int,
    sm_count: int,
    is_swiglu: bool,
) -> str:
    """Select wide-N (16x128) for extreme small-M (M <= 8) when it reduces wave count."""
    if route != "decode" or get_config().force_tile is not None:
        return route
    m_cfg = get_tuning_table()["families"]["moe_grouped"]
    bi, force = resolve_force_and_bi(m_cfg, arch_major=12)
    if bi != 0 or force >= 0:
        return route
    if max_active_groups > 0 and m_cap <= 8:
        tiles_solo = max_active_groups * (n // 128)
        if tiles_solo <= sm_count:
            if is_swiglu:
                if tiles_solo * 5 >= sm_count * 3:
                    return "dec16x128s4"
            else:
                return "dec16x128s4"
        else:
            return "dec16x128"
    return route


def _grouped_grid_x(
    num_groups: int,
    m_cap: int,
    n: int,
    max_active_groups: int,
    bm: int,
    bn: int,
    sm_count: int,
    ctas_per_sm: int,
) -> int:
    active_bound = max_active_groups if max_active_groups > 0 else num_groups
    max_tiles = active_bound * _ceil_div(m_cap, bm) * (n // bn)
    cap = max(1, sm_count) * ctas_per_sm
    return max(1, min(max_tiles, cap))


# -----------------------------------------------------------------------------
# Host query ops (exact 0.3.0 sm_100/sm_103 & sm_120/sm_121 semantics)
# -----------------------------------------------------------------------------

_SM100_SLOT_TILE_N = 64
_SM100_SLOT_SWIGLU_CHUNK = 32
_SM100_SLOT_COMPACT_MAX_ROWS = 512
_SM100_SLOT_COMPACT_MAX_EXPECTED_ROWS = 64


def _parse_grouped_slot_knob() -> tuple[int, int]:
    """Parse FSO_GROUPED_SLOT once via RuntimeConfig:
      (0, 0)      -> disabled (always cascade)
      (1, 0)      -> auto rule (default)
      (2, 0)      -> forced whenever legal
      (3, only_n) -> forced for shape_n == only_n, cascade otherwise
    """
    raw = get_config().grouped_slot
    if not raw:
        return 1, 0
    s = raw.strip().lower()
    if s.startswith("0") or s == "off":
        return 0, 0
    if s == "force":
        return 2, 0
    if s.startswith("force@"):
        try:
            n_val = int(s[6:])
            if n_val > 0:
                return 3, n_val
        except ValueError:
            pass
    return 1, 0


def _sm100_slot_route_decision(
    m_cap: int,
    n_w: int,
    k: int,
    num_groups: int,
    max_active_groups: int,
    fused_swiglu: bool,
    compact: bool,
    expected_m: int,
    sm_count: int,
) -> str:
    """Exact 0.3.0 sm_100/sm_103 slot_route / slot_route_compact decision.

    Returns one of: 'slot', 'cascade', 'refused_bound', 'refused_mcap', 'refused_shape'.
    """
    mode, only_n = _parse_grouped_slot_knob()
    if mode == 0:
        return "cascade"
    if mode == 3 and n_w != only_n:
        return "cascade"
    forced = mode in (2, 3)
    if max_active_groups <= 0:
        return "refused_bound" if forced else "cascade"
    if not compact and m_cap > _SM100_SLOT_TILE_N:
        return "refused_mcap" if forced else "cascade"
    shape_ok = (n_w > 0) and (n_w % 128 == 0) and (k > 0) and (k % 128 == 0)
    if fused_swiglu:
        shape_ok = shape_ok and (n_w % 2 == 0) and ((n_w // 2) % 128 == 0)
    if not shape_ok:
        return "refused_shape" if forced else "cascade"
    if forced:
        return "slot"
    if compact:
        if (expected_m > _SM100_SLOT_COMPACT_MAX_EXPECTED_ROWS) if expected_m > 0 else (m_cap > _SM100_SLOT_COMPACT_MAX_ROWS):
            return "cascade"
        live_tiles = max_active_groups * _ceil_div(n_w, 128)
        if live_tiles > 28 * max(1, sm_count):
            return "cascade"
        return "slot"
    if fused_swiglu and m_cap > _SM100_SLOT_SWIGLU_CHUNK:
        return "cascade"
    live_tiles = max_active_groups * _ceil_div(n_w, 128)
    if live_tiles > 14 * max(1, sm_count):
        return "cascade"
    return "slot"


def _raise_if_slot_refused(op: str, decision: str, m_cap: int, n_w: int, k: int, max_active_groups: int) -> None:
    if decision == "refused_bound":
        raise RuntimeError(
            f"{op}: FSO_GROUPED_SLOT=force requires max_active_groups > 0, got {max_active_groups}"
        )
    if decision == "refused_mcap":
        raise RuntimeError(
            f"{op}: FSO_GROUPED_SLOT=force requires m_cap <= {_SM100_SLOT_TILE_N} on masked layout, got m_cap={m_cap}"
        )
    if decision == "refused_shape":
        raise RuntimeError(
            f"{op}: FSO_GROUPED_SLOT=force has no instantiation for N={n_w}, K={k}"
        )


def mxfp8_grouped_swiglu_available(n_w: int, k: int) -> bool:
    ctx = current_device_ctx()
    if ctx.sm_major not in (10, 12):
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
    ctx = current_device_ctx()
    if ctx.sm_major != 10:
        return False
    return (
        _sm100_slot_route_decision(
            int(m_cap), int(n_w), int(k), int(num_groups), int(max_active_groups),
            bool(fused_swiglu), bool(compact), int(expected_m), ctx.sm_count,
        )
        == "slot"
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
    return (
        _sm100_slot_route_decision(
            int(m_cap), int(n_w), int(k), int(num_groups), int(max_active_groups),
            bool(fused_swiglu), bool(compact), int(expected_m), ctx.sm_count,
        )
        != "slot"
    )


# -----------------------------------------------------------------------------
# sm_120 MoE Glue Ops: router top-k, routing builders, sorted, combine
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
    if logits.stride(1) != 1:
        raise RuntimeError("logits must have a contiguous expert dimension")
    if logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise RuntimeError("logits must be bf16, fp16 or fp32")
    ctx = _require_glue_arch("fish_scales_ops::moe_topk_from_logits", logits.device)

    M = int(logits.shape[0])
    width = int(logits.shape[1])
    E = width - (1 if with_shared_gate else 0)
    if E < 1 or E > _MAX_GROUPS:
        raise RuntimeError(f"num_experts must be in [1, {_MAX_GROUPS}], got {E}")
    if topk < 1 or topk > _ROUTER_MAX_TOPK or topk > E:
        raise RuntimeError(f"topk must be in [1, min({_ROUTER_MAX_TOPK}, num_experts)], got {topk}")

    has_n_valid = num_token_non_padded is not None and num_token_non_padded.numel() > 0
    if has_n_valid:
        if not (
            num_token_non_padded.is_cuda
            and num_token_non_padded.dtype == torch.int32
            and num_token_non_padded.numel() == 1
        ):
            raise RuntimeError("num_token_non_padded must be a CUDA int32 tensor with one element")

    has_expert_map = expert_map is not None and expert_map.numel() > 0
    if has_expert_map:
        if not (expert_map.is_cuda and expert_map.dtype == torch.int32 and expert_map.is_contiguous()):
            raise RuntimeError("expert_map must be a contiguous CUDA int32 tensor")
        if expert_map.numel() < E + 1:
            raise RuntimeError(
                "expert_map must have num_experts + 1 entries (the last one maps the padded-row sentinel)"
            )

    dev = logits.device
    if has_n_valid and num_token_non_padded.device != dev:
        raise RuntimeError(f"moe_topk_from_logits: num_token_non_padded must be on {dev}")
    if has_expert_map and expert_map.device != dev:
        raise RuntimeError(f"moe_topk_from_logits: expert_map must be on {dev}")
    ids = torch.empty((M, topk), dtype=torch.int32, device=dev)
    weights = torch.empty((M, topk), dtype=torch.float32, device=dev)
    shared_gate = torch.empty((M if with_shared_gate else 0,), dtype=torch.float32, device=dev)
    if M == 0:
        return ids, weights, shared_gate

    ids_flat = ids.reshape(-1)
    weights_flat = weights.reshape(-1)
    nv_arg = num_token_non_padded.reshape(-1) if has_n_valid else ids_flat
    em_arg = expert_map.reshape(-1) if has_expert_map else ids_flat
    sg_arg = shared_gate.reshape(-1) if with_shared_gate else weights_flat

    ctas_needed = _ceil_div(M, 4)
    grid_cap = max(1, ctx.sm_count) * 24
    grid_x = min(ctas_needed, grid_cap)
    pdl = _moe_pdl_flag(ctx.sm_major)
    sfx = _arch_sfx(ctx.sm_major)
    if ctx.sm_major == 9 and E <= 128:
        reg_sfx = "_reg128"
    elif ctx.sm_major == 9 and E <= 256:
        reg_sfx = "_reg256"
    else:
        reg_sfx = ""

    with device_guard(dev):
        if logits.dtype == torch.float32:
            _cached_kernel(f"moe_topk_from_logits_f32{reg_sfx}_{sfx}")(
                logits,
                nv_arg,
                em_arg,
                ids_flat,
                weights_flat,
                sg_arg,
                M,
                E,
                int(topk),
                1 if renormalize else 0,
                1 if has_n_valid else 0,
                1 if has_expert_map else 0,
                1 if with_shared_gate else 0,
                grid_x,
                pdl,
            )
        else:
            _cached_kernel(f"moe_topk_from_logits_u16{reg_sfx}_{sfx}")(
                logits.view(torch.uint16),
                nv_arg,
                em_arg,
                ids_flat,
                weights_flat,
                sg_arg,
                M,
                E,
                int(topk),
                1 if renormalize else 0,
                1 if logits.dtype == torch.float16 else 0,
                1 if has_n_valid else 0,
                1 if has_expert_map else 0,
                1 if with_shared_gate else 0,
                grid_x,
                pdl,
            )
    return ids, weights, shared_gate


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
    ctx = _require_glue_arch("fish_scales_ops::moe_build_routing", topk_ids.device)

    M = int(topk_ids.shape[0])
    topk = int(topk_ids.shape[1])
    if m_cap < M:
        raise RuntimeError("m_cap must be >= M (per-expert count can reach M)")
    num_ps, ps_vals = _pack_ps_args(problem_shapes_nk)

    n_pairs = M * topk
    want_w = topk_w is not None and topk_w.numel() > 0
    if want_w:
        if not (topk_w.is_cuda and topk_w.dtype == torch.float32 and topk_w.is_contiguous()):
            raise RuntimeError("topk_w must be a contiguous CUDA fp32 tensor")
        if topk_w.numel() != n_pairs:
            raise RuntimeError("topk_w must have M * topk entries, matching topk_ids")
        if num_ps != 0:
            raise RuntimeError(
                "moe_build_routing: the per-group problem shapes and the per-slot combine weights "
                "are never both consumed; ask for one"
            )

    dev = topk_ids.device
    if want_w and topk_w.device != dev:
        raise RuntimeError(f"moe_build_routing: topk_w must be on {dev}")
    masked_m = torch.empty((num_groups,), dtype=torch.int32, device=dev)
    row_map = torch.empty((num_groups * m_cap,), dtype=torch.int32, device=dev)
    slot_of_flat = torch.empty((n_pairs,), dtype=torch.int32, device=dev)
    slot_to_expert = torch.empty((num_groups if with_slots else 0,), dtype=torch.int32, device=dev)
    problem_shapes = torch.empty((num_ps, num_groups, 3), dtype=torch.int32, device=dev)
    weight_of_slot = torch.empty((num_groups * m_cap if want_w else 0,), dtype=torch.float32, device=dev)

    ids_arg = topk_ids.reshape(-1) if n_pairs > 0 else masked_m
    sof_arg = slot_of_flat if n_pairs > 0 else masked_m
    ste_arg = slot_to_expert if with_slots else masked_m
    ps_arg = problem_shapes.reshape(-1) if num_ps > 0 else masked_m
    dummy_f32 = masked_m.view(torch.float32)
    tw_arg = topk_w.reshape(-1) if want_w else dummy_f32
    wos_arg = weight_of_slot if want_w else dummy_f32
    pdl = _moe_pdl_flag(ctx.sm_major)
    sfx = _arch_sfx(ctx.sm_major)

    with device_guard(dev):
        if _moe_multi_routing_enabled() and n_pairs >= _ROUTING_MULTI_MIN_PAIRS:
            g_scratch = torch.zeros((num_groups + 1,), dtype=torch.int32, device=dev)
            blocks = max(1, min(_ROUTING_MULTI_MAX_CTAS, _ceil_div(n_pairs, _ROUTING_MULTI_PAIRS_PER_CTA)))
            _cached_kernel(f"moe_build_routing_multi_{sfx}")(
                ids_arg,
                masked_m,
                row_map,
                sof_arg,
                g_scratch,
                ste_arg,
                ps_arg,
                tw_arg,
                wos_arg,
                n_pairs,
                max(1, topk),
                int(num_groups),
                int(m_cap),
                1 if with_slots else 0,
                1 if want_w else 0,
                num_ps,
                *ps_vals,
                blocks,
                pdl,
            )
        else:
            _cached_kernel(f"moe_build_routing_{sfx}")(
                ids_arg,
                masked_m,
                row_map,
                sof_arg,
                ste_arg,
                ps_arg,
                tw_arg,
                wos_arg,
                n_pairs,
                max(1, topk),
                int(num_groups),
                int(m_cap),
                1 if with_slots else 0,
                1 if want_w else 0,
                num_ps,
                *ps_vals,
                pdl,
            )
    return masked_m, row_map, slot_of_flat, slot_to_expert, problem_shapes, weight_of_slot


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
    ctx = _require_blackwell("fish_scales_ops::moe_build_routing_compact", topk_ids.device)

    M = int(topk_ids.shape[0])
    topk = int(topk_ids.shape[1])
    pairs = M * topk
    if pairs > (1 << 30):
        raise RuntimeError(f"moe_build_routing_compact: M * topk = {pairs} routed pairs is too many")
    bound = max(1, (pairs + 127 * min(num_groups, pairs)) // _COMPACT_ROWS)
    if num_blocks < bound:
        raise RuntimeError(
            f"moe_build_routing_compact: num_blocks = {num_blocks} is below the bound {bound} "
            f"for M * topk = {pairs} and num_groups = {num_groups}; "
            f"pass max(1, (M*topk + 127*min(G, M*topk)) // 128)"
        )
    if num_blocks * _COMPACT_ROWS > _INT32_MAX:
        raise RuntimeError("num_blocks * 128 must fit int32 rows")

    tiles_cap = max(1, (pairs + 63 * min(num_groups, pairs)) // _COMPACT_TILE_ROWS)
    if with_tiles:
        if not with_slots:
            raise RuntimeError("moe_build_routing_compact: with_tiles needs with_slots")
        if num_blocks > _COMPACT_TILE_MAX_BLOCKS:
            raise RuntimeError(
                f"moe_build_routing_compact: with_tiles packs a 128-row block index into 13 bits, "
                f"so num_blocks must be at most {_COMPACT_TILE_MAX_BLOCKS}, got {num_blocks}"
            )

    num_ps, ps_vals = _pack_ps_args(problem_shapes_nk)
    p_bases_list = list(ptr_bases) if ptr_bases is not None else []
    p_strides_list = [int(s) for s in ptr_strides]
    want_ptrs = len(p_bases_list) > 0
    pb_vals = [0] * (_MAX_PROBLEM_SHAPES * 3)
    st_vals = [0] * (_MAX_PROBLEM_SHAPES * 3)
    if want_ptrs:
        if len(p_bases_list) != 3 * num_ps:
            raise RuntimeError(
                f"ptr_bases must hold 3 tensors per problem_shapes_nk pair: expected {3 * num_ps}, "
                f"got {len(p_bases_list)}"
            )
        if len(p_strides_list) != 3 * num_ps:
            raise RuntimeError(
                f"ptr_strides must hold 3 byte strides per pair: expected {3 * num_ps}, "
                f"got {len(p_strides_list)}"
            )
        for p in range(num_ps):
            for j in range(3):
                idx = 3 * p + j
                t = p_bases_list[idx]
                if not isinstance(t, torch.Tensor):
                    raise RuntimeError(f"ptr_bases[{idx}] is undefined")
                s = p_strides_list[idx]
                if s < 0:
                    raise RuntimeError(f"ptr_strides[{idx}] = {s} must be non-negative")
                pb_vals[idx] = int(t.data_ptr())
                st_vals[idx] = s if j == 1 else (s * _COMPACT_ROWS)
    else:
        if len(p_strides_list) > 0:
            raise RuntimeError("ptr_strides given without ptr_bases")

    want_w = topk_w is not None and topk_w.numel() > 0
    if want_w:
        if not (topk_w.is_cuda and topk_w.dtype == torch.float32 and topk_w.is_contiguous()):
            raise RuntimeError("topk_w must be a contiguous CUDA fp32 tensor")
        if topk_w.numel() != pairs:
            raise RuntimeError("topk_w must have M * topk entries, matching topk_ids")

    G = int(num_groups)
    rows = int(num_blocks) * _COMPACT_ROWS
    dev = topk_ids.device
    if want_w and topk_w.device != dev:
        raise RuntimeError(f"moe_build_routing_compact: topk_w must be on {dev}")

    masked_m = torch.empty((G,), dtype=torch.int32, device=dev)
    blk0 = torch.empty((G + 1,), dtype=torch.int32, device=dev)
    slot_of_flat = torch.empty((pairs,), dtype=torch.int32, device=dev)
    slot_to_expert = torch.empty((G if with_slots else 0,), dtype=torch.int32, device=dev)
    problem_shapes = torch.empty((num_ps, G, 3), dtype=torch.int32, device=dev)
    ptr_arrays = torch.empty((num_ps if want_ptrs else 0, 3, G), dtype=torch.int64, device=dev)
    row_map = torch.empty((rows if with_row_map else 0,), dtype=torch.int32, device=dev)
    weight_of_slot = torch.empty((rows if want_w else 0,), dtype=torch.float32, device=dev)
    if with_slots:
        sched_len = (2 + 2 * G + (int(num_blocks) if with_tiles else 0)) if ctx.sm_major == 10 else 2
    else:
        sched_len = 0
    slot_sched = torch.empty((sched_len,), dtype=torch.int32, device=dev)
    slot_tiles = torch.empty((tiles_cap + 1 if with_tiles else 0,), dtype=torch.int32, device=dev)

    ids_arg = topk_ids.reshape(-1) if pairs > 0 else blk0
    sof_arg = slot_of_flat if pairs > 0 else blk0
    ste_arg = slot_to_expert if with_slots else blk0
    sched_arg = slot_sched if with_slots else blk0
    ps_arg = problem_shapes.reshape(-1) if num_ps > 0 else blk0
    rm_arg = row_map if with_row_map else blk0
    tiles_arg = slot_tiles if with_tiles else blk0
    dummy_f32 = blk0.view(torch.float32)
    tw_arg = topk_w.reshape(-1) if want_w else dummy_f32
    wos_arg = weight_of_slot if want_w else dummy_f32
    ptrs_arg = ptr_arrays.reshape(-1) if want_ptrs else blk0[:2].view(torch.int64)
    pdl = _moe_pdl_flag(ctx.sm_major)
    sfx = _arch_sfx(ctx.sm_major)

    forced_path = get_config().routing_compact_path or ""
    can_small = (pairs <= 128) and (G <= 256) and (not want_ptrs) and (not with_tiles)
    use_small = can_small and (forced_path == "" or forced_path == "small")
    use_cluster8_sm100 = (
        ctx.sm_major == 10
        and (not use_small)
        and (
            forced_path in ("cluster2", "cluster4", "cluster8")
            or (forced_path == "" and pairs > 4096)
        )
    )
    use_cluster_sm120 = (
        ctx.sm_major != 10
        and (not use_small)
        and (forced_path.startswith("cluster") or (forced_path == "" and pairs > 8192))
    )
    use_cta256_sm120 = (
        ctx.sm_major != 10
        and (not use_small)
        and (not use_cluster_sm120)
        and (G <= 256)
        and (pairs <= 1024)
        and (forced_path == "" or forced_path == "cta")
    )

    with device_guard(dev):
        if use_small:
            _cached_kernel(f"moe_build_routing_compact_small_{sfx}")(
                ids_arg,
                tw_arg,
                masked_m,
                blk0,
                sof_arg,
                ste_arg,
                sched_arg,
                ps_arg,
                rm_arg,
                wos_arg,
                pairs,
                max(1, topk),
                G,
                1 if with_slots else 0,
                1 if with_row_map else 0,
                1 if want_w else 0,
                num_ps,
                *ps_vals,
                pdl,
            )
        else:
            if ctx.sm_major == 10:
                kern_name = (
                    "moe_build_routing_compact_cluster8_sm100"
                    if use_cluster8_sm100
                    else "moe_build_routing_compact_sm100"
                )
            elif use_cluster_sm120:
                kern_name = "moe_build_routing_compact_cluster_sm120"
            elif use_cta256_sm120:
                kern_name = "moe_build_routing_compact_cta256_sm120"
            else:
                kern_name = "moe_build_routing_compact_sm120"
            _cached_kernel(kern_name)(
                ids_arg,
                tw_arg,
                masked_m,
                blk0,
                sof_arg,
                ste_arg,
                sched_arg,
                ps_arg,
                ptrs_arg,
                rm_arg,
                wos_arg,
                tiles_arg,
                pairs,
                max(1, topk),
                G,
                tiles_cap if with_tiles else 0,
                1 if with_slots else 0,
                1 if with_row_map else 0,
                1 if want_w else 0,
                1 if want_ptrs else 0,
                1 if with_tiles else 0,
                num_ps,
                *ps_vals,
                *pb_vals,
                *st_vals,
                pdl,
            )

    return (
        masked_m,
        blk0,
        slot_of_flat,
        slot_to_expert,
        problem_shapes,
        ptr_arrays,
        row_map,
        weight_of_slot,
        slot_sched,
        slot_tiles,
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
    ctx = _require_glue_arch("fish_scales_ops::moe_build_sorted", topk_ids.device)

    M = int(topk_ids.shape[0])
    topk = int(topk_ids.shape[1])
    R = M * topk
    active_max = min(R, int(num_groups))
    bm = int(block_m)
    p_max = ((R + active_max * (bm - 1) + bm - 1) // bm) * bm

    dev = topk_ids.device
    sorted_expert_ids = torch.empty((p_max,), dtype=torch.int32, device=dev)
    flat_to_sorted = torch.empty((R,), dtype=torch.int32, device=dev)
    num_padded_dev = torch.empty((1,), dtype=torch.int32, device=dev)
    if p_max == 0:
        num_padded_dev.zero_()
        return sorted_expert_ids, flat_to_sorted, num_padded_dev

    ids_arg = topk_ids.reshape(-1) if R > 0 else num_padded_dev
    fts_arg = flat_to_sorted if R > 0 else num_padded_dev
    pdl = _moe_pdl_flag(ctx.sm_major)
    with device_guard(dev):
        if ctx.sm_major == 9:
            E = int(num_groups)
            if R <= 2048:
                _cached_kernel("moe_build_sorted_sm90")(
                    ids_arg,
                    sorted_expert_ids,
                    fts_arg,
                    num_padded_dev,
                    R,
                    E,
                    bm,
                    p_max,
                    pdl,
                )
            else:
                max_warps_smem = max(1, (11520 - E) // (E + 1))
                num_pair_warps = min(32, max(1, _ceil_div(R, 256)), max_warps_smem)
                chunk = (_ceil_div(R, num_pair_warps) + 31) & ~31
                num_blocks = p_max // bm
                _cached_kernel("moe_build_sorted_private_sm90")(
                    ids_arg,
                    sorted_expert_ids,
                    fts_arg,
                    num_padded_dev,
                    R,
                    E,
                    bm,
                    num_blocks,
                    num_pair_warps,
                    chunk,
                    pdl,
                )
        else:
            _cached_kernel(f"moe_build_sorted_{_arch_sfx(ctx.sm_major)}")(
                ids_arg,
                sorted_expert_ids,
                fts_arg,
                num_padded_dev,
                R,
                int(num_groups),
                bm,
                p_max,
                pdl,
            )
    return sorted_expert_ids, flat_to_sorted, num_padded_dev


def _run_combine(
    dn: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk_w: torch.Tensor,
    bias: torch.Tensor | None,
    bias_scale: torch.Tensor | None,
    out_opt: torch.Tensor | None,
    op_name: str,
) -> torch.Tensor:
    ctx = _require_glue_arch(op_name, dn.device)
    dev = dn.device
    if slot_of_flat.device != dev or topk_w.device != dev:
        raise RuntimeError(f"{op_name}: every tensor must be on {dev}")
    M = int(topk_w.shape[0])
    topk = int(topk_w.shape[1])
    H = int(dn.shape[-1])
    dn_rows = dn.numel() // H if H > 0 else 0

    if H % 8 != 0:
        raise RuntimeError("H must be a multiple of 8 (16-byte vectorised combine)")
    if slot_of_flat.numel() != M * topk:
        raise RuntimeError("slot_of_flat must have M*topk entries")

    if M > 0:
        require_bf16_vector_aligned(dn, dn_rows, H, 16, op_name, "dn")

    has_bias = bias is not None and bias.numel() > 0
    if has_bias:
        if not (bias.is_cuda and bias.dtype == torch.bfloat16 and bias.is_contiguous()):
            raise RuntimeError("bias must be a contiguous CUDA bf16 tensor")
        if bias.device != dev:
            raise RuntimeError(f"{op_name}: bias must be on {dev}")
        if bias.dim() != 2 or int(bias.shape[0]) != M or int(bias.shape[1]) != H:
            raise RuntimeError("bias must be [M, H]")
        require_bf16_vector_aligned(bias, M, H, 16, op_name, "bias")

    has_bias_scale = bias_scale is not None and bias_scale.numel() > 0
    if has_bias_scale:
        if not (bias_scale.is_cuda and bias_scale.dtype == torch.float32 and bias_scale.is_contiguous()):
            raise RuntimeError("bias_scale must be a contiguous CUDA fp32 tensor")
        if bias_scale.device != dev:
            raise RuntimeError(f"{op_name}: bias_scale must be on {dev}")
        if bias_scale.numel() != M:
            raise RuntimeError("bias_scale must have one entry per token")
        if not has_bias:
            raise RuntimeError("bias_scale needs a bias to scale")

    if out_opt is not None and out_opt.numel() > 0:
        out = out_opt
        if not (out.is_cuda and out.dtype == torch.bfloat16 and out.is_contiguous()):
            raise RuntimeError("out must be a contiguous CUDA bf16 tensor")
        if out.device != dev:
            raise RuntimeError(f"{op_name}: out must be on {dev}")
        if out.dim() != 2 or int(out.shape[0]) != M or int(out.shape[1]) != H:
            raise RuntimeError("out must be [M, H]")
        require_out_aligned(out, M, H * 2, 16, op_name, "out")
        if dn.numel() > 0 and out.untyped_storage().data_ptr() == dn.untyped_storage().data_ptr():
            o_lo = out.data_ptr()
            o_hi = o_lo + out.numel() * out.element_size()
            d_lo = dn.data_ptr()
            d_hi = d_lo + dn.numel() * dn.element_size()
            if o_lo < d_hi and d_lo < o_hi:
                raise RuntimeError(f"{op_name}: out must not alias dn")
    else:
        out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)

    if M == 0 or H == 0:
        return out

    total_items = M * (H // 8)
    pdl = _moe_pdl_flag(ctx.sm_major)
    bscale_arg = bias_scale.reshape(-1) if has_bias_scale else topk_w.reshape(-1)

    if ctx.sm_major == 9:
        ctas = _ceil_div(total_items, 128)
        wave = max(1, ctx.sm_count) * 8
        grid_x = ctas if ctas <= wave * 16 else min(ctas, wave * 4)
        hv_mul, hv_slo, hv_shi = fast_divmod_u32_params(H // 8)
        dn_u32 = dn.view(-1).view(torch.uint32)
        out_u32 = out.view(-1).view(torch.uint32)
        bias_u32 = bias.view(-1).view(torch.uint32) if has_bias else out_u32
        with device_guard(dev):
            _cached_kernel("moe_combine_sm90")(
                dn_u32,
                slot_of_flat.reshape(-1),
                topk_w.reshape(-1),
                out_u32,
                bias_u32,
                bscale_arg,
                M,
                topk,
                H,
                hv_mul,
                hv_slo,
                hv_shi,
                1 if has_bias else 0,
                1 if has_bias_scale else 0,
                grid_x,
                pdl,
            )
        return out

    if ctx.sm_major == 10:
        ctas = M * _ceil_div(H // 8, 64)
        grid_x = min(ctas, max(1, ctx.sm_count) * 32)
        dn_u32 = dn.view(-1).view(torch.uint32)
        out_u32 = out.view(-1).view(torch.uint32)
        bias_u32 = bias.view(-1).view(torch.uint32) if has_bias else out_u32
        with device_guard(dev):
            _cached_kernel("moe_combine_sm100")(
                dn_u32,
                slot_of_flat.reshape(-1),
                topk_w.reshape(-1),
                out_u32,
                bias_u32,
                bscale_arg,
                M,
                topk,
                H,
                1 if has_bias else 0,
                1 if has_bias_scale else 0,
                grid_x,
                _moe_pdl_flag(10),
            )
        return out

    use_small = total_items <= 256 * 128

    dn_i64 = dn.view(-1).view(torch.int64)
    out_i64 = out.view(-1).view(torch.int64)
    bias_i64 = bias.view(-1).view(torch.int64) if has_bias else out_i64

    with device_guard(dev):
        if use_small:
            grid_x = _ceil_div(total_items, 128)
            _cached_kernel("moe_combine_small_sm120")(
                dn_i64,
                slot_of_flat.reshape(-1),
                topk_w.reshape(-1),
                out_i64,
                bias_i64,
                bscale_arg,
                M,
                topk,
                H,
                1 if has_bias else 0,
                1 if has_bias_scale else 0,
                grid_x,
                _moe_pdl_flag(12),
            )
        else:
            grid_x = _ceil_div(total_items, 256)
            _cached_kernel("moe_combine_sm120")(
                dn_i64,
                slot_of_flat.reshape(-1),
                topk_w.reshape(-1),
                out_i64,
                bias_i64,
                bscale_arg,
                M,
                topk,
                H,
                1 if has_bias else 0,
                1 if has_bias_scale else 0,
                grid_x,
                _moe_pdl_flag(12),
            )
    return out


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
# sm_120 Native Grouped MXFP8 GEMMs (masked + compact; plain, SwiGLU, combine)
# -----------------------------------------------------------------------------

def _given(t: torch.Tensor | None) -> bool:
    return t is not None and t.numel() > 0


def _validate_masked_common(
    op: str,
    a_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sa_int32: torch.Tensor,
    sw_int32: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    max_active_groups: int,
    w_name: str,
    sw_name: str,
):
    ctx = _require_blackwell(op, a_fp8.device)
    if not (a_fp8.is_cuda and w_fp8.is_cuda):
        raise RuntimeError(f"{op}: a/w must be on CUDA")
    if a_fp8.dtype != torch.float8_e4m3fn or w_fp8.dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"{op}: a_fp8 / {w_name} must be float8_e4m3fn")
    if sa_int32.dtype != torch.int32 or sw_int32.dtype != torch.int32:
        raise RuntimeError(f"{op}: sa / {sw_name} must be int32 (packed UE8M0)")
    if not (masked_m.is_cuda and masked_m.dtype == torch.int32):
        raise RuntimeError(f"{op}: masked_m must be CUDA int32")
    if a_fp8.dim() != 3 or w_fp8.dim() != 3:
        raise RuntimeError(f"{op}: a_fp8 [G,m_cap,K] / {w_name} [G,N,K] must be 3D")
    if not (a_fp8.is_contiguous() and w_fp8.is_contiguous() and masked_m.is_contiguous()):
        raise RuntimeError(f"{op}: a/w/masked_m must be contiguous")
    if not (sa_int32.is_cuda and sw_int32.is_cuda and sa_int32.is_contiguous() and sw_int32.is_contiguous()):
        raise RuntimeError(f"{op}: sa/sw must be contiguous CUDA int32")
    dev = a_fp8.device
    if not (w_fp8.device == dev and sa_int32.device == dev and sw_int32.device == dev and masked_m.device == dev):
        raise RuntimeError(f"{op}: every tensor must be on {dev}")

    G = int(a_fp8.shape[0])
    m_cap = int(a_fp8.shape[1])
    K = int(a_fp8.shape[2])
    N = int(w_fp8.shape[1])
    if int(w_fp8.shape[0]) != G or int(w_fp8.shape[2]) != K:
        raise RuntimeError(f"{op}: {w_name} must match a_fp8 G={G}, K={K}")
    if G < 1 or G > _MAX_GROUPS:
        raise RuntimeError(f"{op}: the grouped MXFP8 path supports 1 to {_MAX_GROUPS} experts, got {G}")
    if masked_m.numel() != G:
        raise RuntimeError(f"{op}: masked_m must have G entries")
    if K % 128 != 0:
        raise RuntimeError(f"{op}: K must be a multiple of 128")
    if N % 128 != 0:
        raise RuntimeError(f"{op}: N must be a multiple of 128 (BlockScaled atom requires it)")
    if m_cap % 4 != 0:
        raise RuntimeError(f"{op}: m_cap must be a multiple of 4 (per-group scale padding)")
    if expected_m < 1:
        raise RuntimeError(f"{op}: expected_m must be >= 1")
    if max_active_groups < 0 or max_active_groups > G:
        raise RuntimeError(f"{op}: max_active_groups must be in [0, G]; got {max_active_groups} with G={G}")

    kp = K // 128
    m_sf = (_ceil_div(m_cap, 128) * 128) if ctx.sm_major == 10 else m_cap
    if sa_int32.numel() != G * m_sf * kp:
        raise RuntimeError(f"{op}: sa_int32 must hold G * {m_sf} * (K/128) int32 words, got {sa_int32.numel()}")
    if sw_int32.numel() != G * kp * N:
        raise RuntimeError(f"{op}: {sw_name} must hold G * (K/128) * N int32 words, got {sw_int32.numel()}")

    if a_fp8.numel() > 0:
        require_tma_aligned(a_fp8, op, "a_fp8")
        require_tma_aligned(sa_int32, op, "sa_int32")
        require_tma_aligned(w_fp8, op, w_name)
        require_tma_aligned(sw_int32, op, sw_name)

    return G, m_cap, N, K, ctx


def _validate_compact_common(
    op: str,
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor,
    m_cap: int,
    expected_m: int,
    max_active_groups: int,
    b_name: str = "b",
    sb_name: str = "sb",
):
    ctx = _require_blackwell(op, a.device)
    if not (a.is_cuda and b.is_cuda):
        raise RuntimeError(f"{op}: a and {b_name} must be CUDA tensors")
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"{op}: a and {b_name} must be float8_e4m3fn")
    if not (a.is_contiguous() and b.is_contiguous()):
        raise RuntimeError(f"{op}: a and {b_name} must be contiguous")
    if not (a.dim() == 2 or (a.dim() == 3 and int(a.shape[0]) == 1)):
        raise RuntimeError(f"{op}: a must be [R, K] or [1, R, K], got {tuple(a.shape)}")
    if b.dim() != 3:
        raise RuntimeError(f"{op}: {b_name} must be [G, N, K], got {tuple(b.shape)}")

    R = int(a.shape[-2])
    K = int(a.shape[-1])
    G = int(b.shape[0])
    N = int(b.shape[1])
    if int(b.shape[2]) != K:
        raise RuntimeError(f"{op}: {b_name} [G, N, K] must have a's K = {K}, got {tuple(b.shape)}")
    if G < 1 or G > _MAX_GROUPS:
        raise RuntimeError(f"{op}: the grouped MXFP8 path supports 1 to {_MAX_GROUPS} experts, got G = {G}")
    if K % 128 != 0:
        raise RuntimeError(f"{op}: K must be a multiple of 128, got {K}")
    if N % 128 != 0:
        raise RuntimeError(f"{op}: N must be a multiple of 128, got {N}")
    if R < 128 or R % 128 != 0 or R > _INT32_MAX:
        raise RuntimeError(f"{op}: the compact activation has R = 128 * B rows (B >= 1), got R = {R}")
    if not (sa.is_cuda and sb.is_cuda and sa.dtype == torch.int32 and sb.dtype == torch.int32):
        raise RuntimeError(f"{op}: sa / {sb_name} must be CUDA int32 (packed UE8M0)")
    if not (sa.is_contiguous() and sb.is_contiguous()):
        raise RuntimeError(f"{op}: sa / {sb_name} must be contiguous")
    kp = K // 128
    if sa.numel() != R * kp:
        raise RuntimeError(f"{op}: sa must hold R * (K/128) = {R * kp} int32 words, got {sa.numel()}")
    if sb.numel() != G * kp * N:
        raise RuntimeError(f"{op}: {sb_name} must hold G * (K/128) * N = {G * kp * N} int32 words, got {sb.numel()}")
    if not (masked_m.is_cuda and masked_m.dtype == torch.int32 and masked_m.is_contiguous() and masked_m.numel() == G):
        raise RuntimeError(f"{op}: masked_m must be contiguous CUDA int32 [{G}], got {tuple(masked_m.shape)}")
    if not (blk0.is_cuda and blk0.dtype == torch.int32 and blk0.is_contiguous() and blk0.numel() == G + 1):
        raise RuntimeError(f"{op}: blk0 must be contiguous CUDA int32 [{G + 1}], got {tuple(blk0.shape)}")
    if m_cap < 4 or m_cap % 4 != 0 or m_cap > _INT32_MAX:
        raise RuntimeError(f"{op}: m_cap must be a positive multiple of 4, got {m_cap}")
    if expected_m < 1 or expected_m > _INT32_MAX:
        raise RuntimeError(f"{op}: expected_m must be >= 1, got {expected_m}")
    if max_active_groups < 0 or max_active_groups > G:
        raise RuntimeError(f"{op}: max_active_groups must be in [0, G]; got {max_active_groups} with G = {G}")
    dev = a.device
    if not (b.device == dev and sa.device == dev and sb.device == dev and masked_m.device == dev and blk0.device == dev):
        raise RuntimeError(f"{op}: every tensor must be on {dev}")

    require_tma_aligned(a, op, "a")
    require_tma_aligned(sa, op, "sa")
    require_tma_aligned(b, op, b_name)
    require_tma_aligned(sb, op, sb_name)
    return R, G, N, K, ctx


def _sm100_prefill_tile_n(n_w: int, k: int, m_cap: int, expected_m: int) -> int:
    ft = get_config().force_tile
    if ft:
        parts = [p.strip() for p in ft.split(",")]
        if len(parts) >= 2:
            try:
                tn = int(parts[1])
                if tn == 256 and n_w % 256 == 0:
                    return 256
                if tn == 192 and n_w % 192 == 0:
                    return 192
                if tn == 128:
                    return 128
            except ValueError:
                pass
    if n_w % 192 == 0 and (expected_m >= 64 or m_cap >= 128):
        return 192
    return 128


def _sm100_validate_compact_extras(
    op: str,
    dev: torch.device,
    G: int,
    b_alloc: int,
    slot_to_expert: torch.Tensor | None,
    problem_shapes: torch.Tensor | None,
    ptr_arrays: torch.Tensor | None,
    slot_sched: torch.Tensor | None,
    slot_tiles: torch.Tensor | None,
) -> None:
    if _given(slot_to_expert):
        if not (
            slot_to_expert.is_cuda and slot_to_expert.dtype == torch.int32
            and slot_to_expert.is_contiguous() and slot_to_expert.numel() == G
            and slot_to_expert.device == dev
        ):
            raise RuntimeError(f"{op}: slot_to_expert must be contiguous CUDA int32 [{G}] on {dev}")
    if _given(problem_shapes):
        if not (
            problem_shapes.is_cuda and problem_shapes.dtype == torch.int32
            and problem_shapes.is_contiguous() and tuple(problem_shapes.shape) == (G, 3)
            and problem_shapes.device == dev
        ):
            raise RuntimeError(f"{op}: problem_shapes must be contiguous CUDA int32 [{G}, 3] on {dev}")
    if _given(ptr_arrays):
        if not (
            ptr_arrays.is_cuda and ptr_arrays.dtype == torch.int64
            and ptr_arrays.is_contiguous() and tuple(ptr_arrays.shape) == (3, G)
            and ptr_arrays.device == dev
        ):
            raise RuntimeError(f"{op}: ptr_arrays must be contiguous CUDA int64 [3, {G}] on {dev}")
    if _given(slot_sched):
        if not (
            slot_sched.is_cuda and slot_sched.dtype == torch.int32
            and slot_sched.is_contiguous() and slot_sched.numel() >= 2
            and slot_sched.device == dev
        ):
            raise RuntimeError(f"{op}: slot_sched must be contiguous CUDA int32 [>= 2] on {dev}")
    if _given(slot_tiles):
        if not (
            slot_tiles.is_cuda and slot_tiles.dtype == torch.int32
            and slot_tiles.is_contiguous() and slot_tiles.dim() == 1 and slot_tiles.numel() >= 2
            and slot_tiles.device == dev
        ):
            raise RuntimeError(f"{op}: slot_tiles must be contiguous 1-D CUDA int32 [T+1 >= 2] on {dev}")
        if slot_tiles.numel() - 1 > 2 * b_alloc:
            raise RuntimeError(
                f"{op}: slot_tiles holds {slot_tiles.numel() - 1} entries, more than 2 * B_alloc = {2 * b_alloc}"
            )
        if b_alloc > _COMPACT_TILE_MAX_BLOCKS or G > _MAX_GROUPS:
            raise RuntimeError(
                f"{op}: token-tile list needs B_alloc <= {_COMPACT_TILE_MAX_BLOCKS} and G <= {_MAX_GROUPS}, "
                f"got B_alloc={b_alloc}, G={G}"
            )


def _byte_ranges_overlap(p: int, pn: int, q: int, qn: int) -> bool:
    return pn > 0 and qn > 0 and (p < q + qn) and (q < p + pn)


def _refuse_sm100_compact_extras(
    op: str,
    slot_to_expert: torch.Tensor | None,
    problem_shapes: torch.Tensor | None,
    ptr_arrays: torch.Tensor | None,
    slot_sched: torch.Tensor | None,
    slot_tiles: torch.Tensor | None,
) -> None:
    if _given(slot_tiles):
        raise RuntimeError(f"{op}: sm_120/121 has no slot-bound route (pass slot_tiles=None)")
    if _given(slot_to_expert):
        raise RuntimeError(f"{op}: sm_120/121 has no slot-bound route (pass slot_to_expert=None)")
    if _given(slot_sched):
        raise RuntimeError(f"{op}: sm_120/121 has no slot-bound route (pass slot_sched=None)")
    if _given(problem_shapes):
        raise RuntimeError(f"{op}: sm_120/121 has no pointer-array route (pass problem_shapes=None)")
    if _given(ptr_arrays):
        raise RuntimeError(f"{op}: sm_120/121 has no pointer-array route (pass ptr_arrays=None)")


_BF16_3D_ROUTES: dict[str, tuple[str, int, int, int]] = {
    "decode": ("moe_grouped_bf16_decode_sm120", 16, 64, 2),
    "dec16x128": ("moe_grouped_bf16_dec16x128_sm120", 16, 128, 2),
    "dec16x128s4": ("moe_grouped_bf16_dec16x128s4_sm120", 16, 128, 1),
    "mid32": ("moe_grouped_bf16_mid32_sm120", 32, 128, 1),
    "pf64": ("moe_grouped_bf16_pf64_sm120", 64, 128, 1),
    "pf64x256": ("moe_grouped_bf16_pf64x256_sm120", 64, 256, 1),
}

_SWIGLU_3D_ROUTES: dict[str, tuple[str, int, int, int]] = {
    "decode": ("moe_grouped_swiglu_decode_sm120", 16, 64, 2),
    "dec16x128": ("moe_grouped_swiglu_dec16x128_sm120", 16, 128, 1),
    "dec16x128s4": ("moe_grouped_swiglu_dec16x128_sm120", 16, 128, 1),
    "mid32": ("moe_grouped_swiglu_mid32_sm120", 32, 128, 2),
    "pf64": ("moe_grouped_swiglu_pf64_sm120", 64, 128, 1),
    "pf64x256": ("moe_grouped_swiglu_pf64x256_sm120", 64, 256, 1),
}

_COMBINE_3D_ROUTES: dict[str, tuple[str, int, int, int]] = {
    "decode": ("moe_grouped_combine_decode_sm120", 16, 64, 2),
    "dec16x128": ("moe_grouped_combine_decode_sm120", 16, 64, 2),
    "dec16x128s4": ("moe_grouped_combine_decode_sm120", 16, 64, 2),
    "mid32": ("moe_grouped_combine_mid32_sm120", 32, 128, 1),
    "pf64": ("moe_grouped_combine_pf64_sm120", 64, 128, 1),
    "pf64x256": ("moe_grouped_combine_pf64_sm120", 64, 128, 1),
}


def _launch_grouped_bf16(
    a: torch.Tensor,
    w: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor | None,
    out: torch.Tensor,
    G: int,
    m_cap: int,
    act_rows: int,
    N: int,
    K: int,
    expected_m: int,
    max_active_groups: int,
    sm_count: int,
    is_compact: int,
) -> None:
    route, perm_stride, group_block, pdl = _resolve_moe_grouped_route(
        m_cap, expected_m, G, max_active_groups
    )
    route = _pick_decode_wide(route, m_cap, N, max_active_groups, sm_count, is_swiglu=False)
    if route == "prefill" and (N % 256 == 0) and get_config().force_tile is None:
        m_cfg = get_tuning_table()["families"]["moe_grouped"]
        bi, force = resolve_force_and_bi(m_cfg, arch_major=12)
        if bi == 0 and force == -1:
            route = "pf64x256"
    if route == "pf64x256" and (N % 256 != 0):
        route = "pf64"
    spec = _BF16_3D_ROUTES.get(route)
    with device_guard(a.device):
        if spec is not None:
            kern_name, bm, bn, cps = spec
            grid_x = _grouped_grid_x(G, m_cap, N, max_active_groups, bm, bn, sm_count, cps)
            a_3d = a.view(1, act_rows, K) if is_compact else a.view(G, m_cap, K)
            blk0_arg = blk0.reshape(-1) if is_compact else masked_m.reshape(-1)
            _cached_kernel(kern_name)(
                a_3d.view(torch.uint8),
                w.view(G, N, K).view(torch.uint8),
                sa.view(-1).view(torch.uint32),
                sw.view(-1).view(torch.uint32),
                masked_m.reshape(-1),
                blk0_arg,
                out.view(-1).view(torch.uint32),
                G, m_cap, act_rows, N, K, is_compact,
                perm_stride, group_block, grid_x, pdl,
            )
        else:
            grid_x = _grouped_grid_x(G, m_cap, N, max_active_groups, 128, 128, sm_count, 1)
            if is_compact:
                _cached_kernel("moe_grouped_compact_bf16_sm120")(
                    a.view(act_rows, K).view(torch.uint8),
                    w.view(G, N, K).view(torch.uint8),
                    sa.view(-1).view(torch.uint32),
                    sw.view(-1).view(torch.uint32),
                    masked_m.reshape(-1),
                    blk0.reshape(-1),
                    out.view(-1).view(torch.uint32),
                    G, m_cap, act_rows, N, K,
                    perm_stride, group_block, grid_x, pdl,
                )
            else:
                _cached_kernel("moe_grouped_masked_bf16_sm120")(
                    a.view(G, m_cap, K).view(torch.uint8),
                    w.view(G, N, K).view(torch.uint8),
                    sa.view(-1).view(torch.uint32),
                    sw.view(-1).view(torch.uint32),
                    masked_m.reshape(-1),
                    out.view(-1).view(torch.uint32),
                    G, m_cap, N, K,
                    perm_stride, group_block, grid_x, pdl,
                )


def _launch_grouped_swiglu(
    a: torch.Tensor,
    w: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor | None,
    dq: torch.Tensor,
    sd: torch.Tensor,
    G: int,
    m_cap: int,
    act_rows: int,
    N: int,
    K: int,
    expected_m: int,
    max_active_groups: int,
    sm_count: int,
    is_compact: int,
) -> None:
    route, perm_stride, group_block, pdl = _resolve_moe_grouped_route(
        m_cap, expected_m, G, max_active_groups
    )
    route = _pick_decode_wide(route, m_cap, N, max_active_groups, sm_count, is_swiglu=True)
    if route == "pf64x256" and (N % 256 != 0):
        route = "pf64"
    spec = _SWIGLU_3D_ROUTES.get(route)
    with device_guard(a.device):
        if spec is not None:
            kern_name, bm, bn, cps = spec
            grid_x = _grouped_grid_x(G, m_cap, N, max_active_groups, bm, bn, sm_count, cps)
            a_3d = a.view(1, act_rows, K) if is_compact else a.view(G, m_cap, K)
            blk0_arg = blk0.reshape(-1) if is_compact else masked_m.reshape(-1)
            _cached_kernel(kern_name)(
                a_3d.view(torch.uint8),
                w.view(G, N, K).view(torch.uint8),
                sa.view(-1).view(torch.uint32),
                sw.view(-1).view(torch.uint32),
                masked_m.reshape(-1),
                blk0_arg,
                dq.view(-1).view(torch.uint32),
                sd.view(-1).view(torch.uint8),
                G, m_cap, act_rows, N, K, is_compact,
                perm_stride, group_block, grid_x, pdl,
            )
        else:
            grid_x = _grouped_grid_x(G, m_cap, N, max_active_groups, 128, 128, sm_count, 1)
            if is_compact:
                _cached_kernel("moe_grouped_compact_swiglu_sm120")(
                    a.view(act_rows, K).view(torch.uint8),
                    w.view(G, N, K).view(torch.uint8),
                    sa.view(-1).view(torch.uint32),
                    sw.view(-1).view(torch.uint32),
                    masked_m.reshape(-1),
                    blk0.reshape(-1),
                    dq.view(-1).view(torch.uint32),
                    sd.view(-1).view(torch.uint8),
                    G, m_cap, act_rows, N, K,
                    perm_stride, group_block, grid_x, pdl,
                )
            else:
                _cached_kernel("moe_grouped_masked_swiglu_sm120")(
                    a.view(G, m_cap, K).view(torch.uint8),
                    w.view(G, N, K).view(torch.uint8),
                    sa.view(-1).view(torch.uint32),
                    sw.view(-1).view(torch.uint32),
                    masked_m.reshape(-1),
                    dq.view(-1).view(torch.uint32),
                    sd.view(-1).view(torch.uint8),
                    G, m_cap, N, K,
                    perm_stride, group_block, grid_x, pdl,
                )


def _launch_grouped_combine(
    a: torch.Tensor,
    w: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor | None,
    row_map: torch.Tensor,
    weight_of_slot: torch.Tensor,
    out: torch.Tensor,
    G: int,
    m_cap: int,
    act_rows: int,
    N: int,
    K: int,
    expected_m: int,
    max_active_groups: int,
    sm_count: int,
    is_compact: int,
) -> None:
    route, perm_stride, group_block, pdl = _resolve_moe_grouped_route(
        m_cap, expected_m, G, max_active_groups
    )
    spec = _COMBINE_3D_ROUTES.get(route)
    with device_guard(a.device):
        if spec is not None:
            kern_name, bm, bn, cps = spec
            grid_x = _grouped_grid_x(G, m_cap, N, max_active_groups, bm, bn, sm_count, cps)
            a_3d = a.view(1, act_rows, K) if is_compact else a.view(G, m_cap, K)
            blk0_arg = blk0.reshape(-1) if is_compact else masked_m.reshape(-1)
            _cached_kernel(kern_name)(
                a_3d.view(torch.uint8),
                w.view(G, N, K).view(torch.uint8),
                sa.view(-1).view(torch.uint32),
                sw.view(-1).view(torch.uint32),
                masked_m.reshape(-1),
                blk0_arg,
                row_map.reshape(-1),
                weight_of_slot.reshape(-1),
                out.view(-1).view(torch.uint16),
                G, m_cap, act_rows, N, K, is_compact,
                perm_stride, group_block, grid_x, pdl,
            )
        else:
            grid_x = _grouped_grid_x(G, m_cap, N, max_active_groups, 128, 128, sm_count, 1)
            if is_compact:
                _cached_kernel("moe_grouped_compact_combine_sm120")(
                    a.view(act_rows, K).view(torch.uint8),
                    w.view(G, N, K).view(torch.uint8),
                    sa.view(-1).view(torch.uint32),
                    sw.view(-1).view(torch.uint32),
                    masked_m.reshape(-1),
                    blk0.reshape(-1),
                    row_map.reshape(-1),
                    weight_of_slot.reshape(-1),
                    out.view(-1).view(torch.uint16),
                    G, m_cap, act_rows, N, K,
                    perm_stride, group_block, grid_x, pdl,
                )
            else:
                _cached_kernel("moe_grouped_masked_combine_sm120")(
                    a.view(G, m_cap, K).view(torch.uint8),
                    w.view(G, N, K).view(torch.uint8),
                    sa.view(-1).view(torch.uint32),
                    sw.view(-1).view(torch.uint32),
                    masked_m.reshape(-1),
                    row_map.reshape(-1),
                    weight_of_slot.reshape(-1),
                    out.view(-1).view(torch.uint16),
                    G, m_cap, N, K,
                    perm_stride, group_block, grid_x, pdl,
                )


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
    G, m_cap, N, K, ctx = _validate_masked_common(
        op, a_fp8, w_fp8, sa_int32, sw_int32, masked_m, expected_m, max_active_groups, "w_fp8", "sw_int32"
    )
    sm_count = ctx.sm_count
    if _given(slot_to_expert):
        if not (slot_to_expert.is_cuda and slot_to_expert.dtype == torch.int32 and slot_to_expert.is_contiguous() and slot_to_expert.numel() == G):
            raise RuntimeError(f"{op}: slot_to_expert must be contiguous CUDA int32 [G]")
    if _given(problem_shapes):
        if not (problem_shapes.is_cuda and problem_shapes.dtype == torch.int32 and problem_shapes.is_contiguous() and tuple(problem_shapes.shape) == (G, 3)):
            raise RuntimeError(f"{op}: problem_shapes must be contiguous CUDA int32 [G, 3]")

    if ctx.sm_major == 10:
        dec = _sm100_slot_route_decision(
            m_cap, N, K, G, int(max_active_groups), False, False, int(expected_m), sm_count
        )
        _raise_if_slot_refused(op, dec, m_cap, N, K, int(max_active_groups))
        y = torch.empty((G, m_cap, N), dtype=torch.bfloat16, device=a_fp8.device)
        if m_cap == 0:
            return y
        mm = masked_m.reshape(-1)
        sf_m = _ceil_div(m_cap, 128)
        with device_guard(a_fp8.device):
            if dec == "slot":
                use_slots = 1 if _given(slot_to_expert) else 0
                num_slots = (min(int(max_active_groups), G) if int(max_active_groups) > 0 else G) if use_slots else G
                grid_x = min(max(1, sm_count), max(1, num_slots * (N // 128)))
                _cached_kernel("sm100_moe_slot_plain")(
                    a_fp8.view(-1),
                    w_fp8.view(-1),
                    sa_int32.view(-1).view(torch.uint8),
                    sw_int32.view(-1).view(torch.uint8),
                    y.view(-1).view(torch.uint16),
                    y.view(-1).view(torch.uint8)[:1],
                    mm,
                    mm,
                    slot_to_expert.reshape(-1) if use_slots else mm,
                    mm,
                    mm,
                    N, K, G, m_cap, G, sf_m, m_cap, num_slots, 0,
                    0, 0, use_slots, 0, grid_x,
                )
            else:
                tn = _sm100_prefill_tile_n(N, K, m_cap, int(expected_m))
                active_bound = int(max_active_groups) if int(max_active_groups) > 0 else G
                grid_x = min(max(1, sm_count), max(1, active_bound * sf_m * (N // tn)))
                _cached_kernel(f"sm100_moe_prefill_128x{tn}_plain")(
                    a_fp8.view(-1),
                    w_fp8.view(-1),
                    sa_int32.view(-1).view(torch.uint8),
                    sw_int32.view(-1).view(torch.uint8),
                    y.view(-1).view(torch.uint32),
                    mm[:1].view(torch.uint16),
                    mm,
                    mm,
                    N, K, G, m_cap, G, sf_m, m_cap, 0, grid_x,
                )
        return y

    y = torch.empty((G, m_cap, N), dtype=torch.bfloat16, device=a_fp8.device)
    if m_cap == 0:
        return y

    _launch_grouped_bf16(
        a_fp8, w_fp8, sa_int32, sw_int32, masked_m, None, y,
        G, m_cap, m_cap, N, K, int(expected_m), int(max_active_groups), sm_count, 0,
    )
    return y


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
    G, m_cap, N, K, ctx = _validate_masked_common(
        op, a_fp8, w13_fp8, sa_int32, sw13_int32, masked_m, expected_m, max_active_groups, "w13_fp8", "sw13_int32"
    )
    sm_count = ctx.sm_count
    if ctx.sm_major != 10:
        if _given(slot_to_expert):
            raise RuntimeError(f"{op}: the sm_120/121 grouped path has no slot-bound route")
        if _given(problem_shapes):
            raise RuntimeError(f"{op}: the sm_120/121 grouped path has no pointer-array route")
    else:
        if _given(slot_to_expert):
            if not (slot_to_expert.is_cuda and slot_to_expert.dtype == torch.int32 and slot_to_expert.is_contiguous() and slot_to_expert.numel() == G):
                raise RuntimeError(f"{op}: slot_to_expert must be contiguous CUDA int32 [G]")
        if _given(problem_shapes):
            if not (problem_shapes.is_cuda and problem_shapes.dtype == torch.int32 and problem_shapes.is_contiguous() and tuple(problem_shapes.shape) == (G, 3)):
                raise RuntimeError(f"{op}: problem_shapes must be contiguous CUDA int32 [G, 3]")

    inter = N // 2
    if N % 2 != 0 or inter % 128 != 0:
        raise RuntimeError(
            f"{op}: w13_fp8.size(1) must be 2*I with I a multiple of 128, got N={N}"
        )

    if ctx.sm_major == 10:
        dec = _sm100_slot_route_decision(
            m_cap, N, K, G, int(max_active_groups), True, False, int(expected_m), sm_count
        )
        _raise_if_slot_refused(op, dec, m_cap, N, K, int(max_active_groups))
        sf_m = _ceil_div(m_cap, 128)
        m_sf = sf_m * 128
        h = torch.empty((G, m_cap, inter), dtype=torch.float8_e4m3fn, device=a_fp8.device)
        sh = torch.zeros((G, m_sf * (inter // 128)), dtype=torch.int32, device=a_fp8.device)
        if m_cap == 0:
            return h, sh
        mm = masked_m.reshape(-1)
        with device_guard(a_fp8.device):
            if dec == "slot":
                use_slots = 1 if _given(slot_to_expert) else 0
                num_slots = (min(int(max_active_groups), G) if int(max_active_groups) > 0 else G) if use_slots else G
                grid_x = min(max(1, sm_count), max(1, num_slots * (N // 128)))
                _cached_kernel("sm100_moe_slot_swiglu")(
                    a_fp8.view(-1),
                    w13_fp8.view(-1),
                    sa_int32.view(-1).view(torch.uint8),
                    sw13_int32.view(-1).view(torch.uint8),
                    h.view(-1).view(torch.uint8),
                    sh.view(-1).view(torch.uint8),
                    mm,
                    mm,
                    slot_to_expert.reshape(-1) if use_slots else mm,
                    mm,
                    mm,
                    N, K, G, m_cap, G, sf_m, m_cap, num_slots, 0,
                    0, 0, use_slots, 0, grid_x,
                )
            else:
                tn = _sm100_prefill_tile_n(N, K, m_cap, int(expected_m))
                active_bound = int(max_active_groups) if int(max_active_groups) > 0 else G
                grid_x = min(max(1, sm_count), max(1, active_bound * sf_m * (N // tn)))
                sh_view = sh.view(-1).view(torch.uint8) if tn == 192 else sh.view(-1).view(torch.uint16)
                _cached_kernel(f"sm100_moe_prefill_128x{tn}_swiglu")(
                    a_fp8.view(-1),
                    w13_fp8.view(-1),
                    sa_int32.view(-1).view(torch.uint8),
                    sw13_int32.view(-1).view(torch.uint8),
                    h.view(-1).view(torch.uint32),
                    sh_view,
                    mm,
                    mm,
                    N, K, G, m_cap, G, sf_m, m_cap, 0, grid_x,
                )
        return h, sh

    h = torch.empty((G, m_cap, inter), dtype=torch.float8_e4m3fn, device=a_fp8.device)
    sh = torch.empty((G, inter // 128, m_cap), dtype=torch.int32, device=a_fp8.device)
    if m_cap == 0:
        return h, sh

    _launch_grouped_swiglu(
        a_fp8, w13_fp8, sa_int32, sw13_int32, masked_m, None, h, sh,
        G, m_cap, m_cap, N, K, int(expected_m), int(max_active_groups), sm_count, 0,
    )
    return h, sh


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
    _require_sm120(op, a_fp8.device)
    G, m_cap, N, K, ctx = _validate_masked_common(
        op, a_fp8, w2_fp8, sa_int32, sw2_int32, masked_m, expected_m, max_active_groups, "w2_fp8", "sw2_int32"
    )
    sm_count = ctx.sm_count
    if not (row_map.is_cuda and row_map.dtype == torch.int32 and row_map.is_contiguous()):
        raise RuntimeError(f"{op}: row_map must be contiguous CUDA int32")
    if not (weight_of_slot.is_cuda and weight_of_slot.dtype == torch.float32 and weight_of_slot.is_contiguous()):
        raise RuntimeError(f"{op}: weight_of_slot must be contiguous CUDA fp32")
    if not (out.is_cuda and out.dtype == torch.bfloat16 and out.dim() == 2 and out.is_contiguous()):
        raise RuntimeError(f"{op}: out must be a contiguous bf16 [M, HIDDEN] tensor")
    if int(out.shape[1]) != N:
        raise RuntimeError(f"{op}: out must have HIDDEN={N} columns matching w2_fp8.size(1)")
    if row_map.numel() < G * m_cap or weight_of_slot.numel() < G * m_cap:
        raise RuntimeError(f"{op}: row_map and weight_of_slot must have G * m_cap entries")
    dev = a_fp8.device
    if row_map.device != dev or weight_of_slot.device != dev or out.device != dev:
        raise RuntimeError(f"{op}: every tensor must be on {dev}")
    require_tma_store_aligned(out, op, "out")

    if m_cap == 0 or int(out.shape[0]) == 0:
        return out

    _launch_grouped_combine(
        a_fp8, w2_fp8, sa_int32, sw2_int32, masked_m, None, row_map, weight_of_slot, out,
        G, m_cap, m_cap, N, K, int(expected_m), int(max_active_groups), sm_count, 0,
    )
    return out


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
    R, G, N, K, ctx = _validate_compact_common(
        op, a, b, sa, sb, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups)
    )
    sm_count = ctx.sm_count
    if not (d.is_cuda and d.dtype == torch.bfloat16 and d.is_contiguous()):
        raise RuntimeError(f"{op}: d must be a contiguous CUDA bf16 tensor")
    if d.numel() != R * N or int(d.shape[-1]) != N:
        raise RuntimeError(f"{op}: d must be [R, N] = [{R}, {N}], got {tuple(d.shape)}")
    if d.device != a.device:
        raise RuntimeError(f"{op}: d must be on {a.device}")

    if ctx.sm_major == 10:
        b_alloc = R // 128
        _sm100_validate_compact_extras(
            op, a.device, G, b_alloc, slot_to_expert, problem_shapes, ptr_arrays, slot_sched, slot_tiles
        )
        dec = _sm100_slot_route_decision(
            int(m_cap), N, K, G, int(max_active_groups), False, True, int(expected_m), sm_count
        )
        _raise_if_slot_refused(op, dec, int(m_cap), N, K, int(max_active_groups))
        if dec != "slot":
            require_tma_store_aligned(d, op, "d")
        mm = masked_m.reshape(-1)
        b0 = blk0.reshape(-1)
        with device_guard(a.device):
            if dec == "slot":
                list_mode = 1 if int(m_cap) > _SM100_SLOT_TILE_N else 0
                if list_mode:
                    if _given(slot_tiles):
                        tiles_t = slot_tiles.reshape(-1)
                        tiles_cap = int(slot_tiles.numel()) - 1
                    else:
                        if b_alloc > _COMPACT_TILE_MAX_BLOCKS or G > _MAX_GROUPS:
                            raise RuntimeError(
                                f"{op}: token-tile list needs B_alloc <= {_COMPACT_TILE_MAX_BLOCKS} and G <= {_MAX_GROUPS}"
                            )
                        tiles_cap = 2 * b_alloc
                        tiles_t = torch.empty((tiles_cap + 1,), dtype=torch.int32, device=a.device)
                        _cached_kernel("moe_build_slot_tiles_sm100")(
                            mm, b0, tiles_t, G, tiles_cap, _moe_pdl_flag(10)
                        )
                else:
                    tiles_t = mm
                    tiles_cap = 0
                use_slots = 1 if _given(slot_to_expert) else 0
                use_sched = 1 if _given(slot_sched) else 0
                num_slots = (min(int(max_active_groups), G) if int(max_active_groups) > 0 else G) if use_slots else G
                item_bound = tiles_cap if list_mode else num_slots
                grid_x = min(max(1, sm_count), max(1, item_bound * (N // 128)))
                _cached_kernel("sm100_moe_slot_plain")(
                    a.view(-1),
                    b.view(-1),
                    sa.view(-1).view(torch.uint8),
                    sb.view(-1).view(torch.uint8),
                    d.view(-1).view(torch.uint16),
                    d.view(-1).view(torch.uint8)[:1],
                    mm,
                    b0,
                    slot_to_expert.reshape(-1) if use_slots else mm,
                    slot_sched.reshape(-1) if use_sched else mm,
                    tiles_t,
                    N, K, G, R, 1, b_alloc, int(m_cap), num_slots, tiles_cap,
                    1, list_mode, use_slots, use_sched, grid_x,
                )
            else:
                tn = _sm100_prefill_tile_n(N, K, int(m_cap), int(expected_m))
                grid_x = min(max(1, sm_count), max(1, b_alloc * (N // tn)))
                _cached_kernel(f"sm100_moe_prefill_128x{tn}_plain")(
                    a.view(-1),
                    b.view(-1),
                    sa.view(-1).view(torch.uint8),
                    sb.view(-1).view(torch.uint8),
                    d.view(-1).view(torch.uint32),
                    mm[:1].view(torch.uint16),
                    mm,
                    b0,
                    N, K, G, R, 1, b_alloc, int(m_cap), 1, grid_x,
                )
        return

    _refuse_sm100_compact_extras(op, slot_to_expert, problem_shapes, ptr_arrays, slot_sched, slot_tiles)
    require_tma_store_aligned(d, op, "d")

    _launch_grouped_bf16(
        a, b, sa, sb, masked_m, blk0, d,
        G, int(m_cap), R, N, K, int(expected_m), int(max_active_groups), sm_count, 1,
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
    R, G, N, K, ctx = _validate_compact_common(
        op, a, b, sa, sb, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups)
    )
    sm_count = ctx.sm_count
    inter = N // 2
    if N % 2 != 0 or inter % 128 != 0:
        raise RuntimeError(f"{op}: b must be [G, 2*I, K] with I a multiple of 128, got N = {N}")
    if not (dq.is_cuda and dq.dtype == torch.float8_e4m3fn and dq.is_contiguous()):
        raise RuntimeError(f"{op}: dq must be a contiguous CUDA float8_e4m3fn tensor")
    if dq.numel() != R * inter or int(dq.shape[-1]) != inter:
        raise RuntimeError(f"{op}: dq must be [R, I] = [{R}, {inter}], got {tuple(dq.shape)}")
    if not (sd.is_cuda and sd.dtype == torch.int32 and sd.is_contiguous() and sd.numel() == R * (inter // 128)):
        raise RuntimeError(f"{op}: sd must be contiguous CUDA int32 holding R * (I/128) words, got {sd.dtype} {tuple(sd.shape)}")
    if dq.device != a.device or sd.device != a.device:
        raise RuntimeError(f"{op}: dq and sd must be on {a.device}")

    if ctx.sm_major == 10:
        b_alloc = R // 128
        _sm100_validate_compact_extras(
            op, a.device, G, b_alloc, slot_to_expert, problem_shapes, ptr_arrays, slot_sched, slot_tiles
        )
        dec = _sm100_slot_route_decision(
            int(m_cap), N, K, G, int(max_active_groups), True, True, int(expected_m), sm_count
        )
        _raise_if_slot_refused(op, dec, int(m_cap), N, K, int(max_active_groups))
        if dec != "slot":
            require_tma_store_aligned(dq, op, "dq")
        mm = masked_m.reshape(-1)
        b0 = blk0.reshape(-1)
        with device_guard(a.device):
            if dec == "slot":
                list_mode = 1 if int(m_cap) > _SM100_SLOT_TILE_N else 0
                if list_mode:
                    if _given(slot_tiles):
                        tiles_t = slot_tiles.reshape(-1)
                        tiles_cap = int(slot_tiles.numel()) - 1
                    else:
                        if b_alloc > _COMPACT_TILE_MAX_BLOCKS or G > _MAX_GROUPS:
                            raise RuntimeError(
                                f"{op}: token-tile list needs B_alloc <= {_COMPACT_TILE_MAX_BLOCKS} and G <= {_MAX_GROUPS}"
                            )
                        tiles_cap = 2 * b_alloc
                        tiles_t = torch.empty((tiles_cap + 1,), dtype=torch.int32, device=a.device)
                        _cached_kernel("moe_build_slot_tiles_sm100")(
                            mm, b0, tiles_t, G, tiles_cap, _moe_pdl_flag(10)
                        )
                else:
                    tiles_t = mm
                    tiles_cap = 0
                use_slots = 1 if _given(slot_to_expert) else 0
                use_sched = 1 if _given(slot_sched) else 0
                num_slots = (min(int(max_active_groups), G) if int(max_active_groups) > 0 else G) if use_slots else G
                item_bound = tiles_cap if list_mode else num_slots
                grid_x = min(max(1, sm_count), max(1, item_bound * (N // 128)))
                _cached_kernel("sm100_moe_slot_swiglu")(
                    a.view(-1),
                    b.view(-1),
                    sa.view(-1).view(torch.uint8),
                    sb.view(-1).view(torch.uint8),
                    dq.view(-1).view(torch.uint8),
                    sd.view(-1).view(torch.uint8),
                    mm,
                    b0,
                    slot_to_expert.reshape(-1) if use_slots else mm,
                    slot_sched.reshape(-1) if use_sched else mm,
                    tiles_t,
                    N, K, G, R, 1, b_alloc, int(m_cap), num_slots, tiles_cap,
                    1, list_mode, use_slots, use_sched, grid_x,
                )
            else:
                tn = _sm100_prefill_tile_n(N, K, int(m_cap), int(expected_m))
                grid_x = min(max(1, sm_count), max(1, b_alloc * (N // tn)))
                sd_view = sd.view(-1).view(torch.uint8) if tn == 192 else sd.view(-1).view(torch.uint16)
                _cached_kernel(f"sm100_moe_prefill_128x{tn}_swiglu")(
                    a.view(-1),
                    b.view(-1),
                    sa.view(-1).view(torch.uint8),
                    sb.view(-1).view(torch.uint8),
                    dq.view(-1).view(torch.uint32),
                    sd_view,
                    mm,
                    b0,
                    N, K, G, R, 1, b_alloc, int(m_cap), 1, grid_x,
                )
        return

    _refuse_sm100_compact_extras(op, slot_to_expert, problem_shapes, ptr_arrays, slot_sched, slot_tiles)
    require_tma_store_aligned(dq, op, "dq")

    _launch_grouped_swiglu(
        a, b, sa, sb, masked_m, blk0, dq, sd,
        G, int(m_cap), R, N, K, int(expected_m), int(max_active_groups), sm_count, 1,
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
    _require_sm120(op, a.device)
    R, G, N, K, ctx = _validate_compact_common(
        op, a, b, sa, sb, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups)
    )
    sm_count = ctx.sm_count
    if not (row_map.is_cuda and row_map.dtype == torch.int32 and row_map.is_contiguous()):
        raise RuntimeError(f"{op}: row_map must be contiguous CUDA int32")
    if not (weight_of_slot.is_cuda and weight_of_slot.dtype == torch.float32 and weight_of_slot.is_contiguous()):
        raise RuntimeError(f"{op}: weight_of_slot must be contiguous CUDA fp32")
    if row_map.numel() < R - 128 or weight_of_slot.numel() < R - 128:
        raise RuntimeError(f"{op}: row_map and weight_of_slot must have at least R - 128 = {R - 128} entries")
    if not (out.is_cuda and out.dtype == torch.bfloat16 and out.dim() == 2 and out.is_contiguous()):
        raise RuntimeError(f"{op}: out must be a contiguous CUDA bf16 [M, N] tensor")
    if int(out.shape[1]) != N:
        raise RuntimeError(f"{op}: out must have N = {N} columns, got {tuple(out.shape)}")
    dev = a.device
    if row_map.device != dev or weight_of_slot.device != dev or out.device != dev:
        raise RuntimeError(f"{op}: every tensor must be on {dev}")
    require_tma_store_aligned(out, op, "out")

    if int(out.shape[0]) == 0:
        return

    _launch_grouped_combine(
        a, b, sa, sb, masked_m, blk0, row_map, weight_of_slot, out,
        G, int(m_cap), R, N, K, int(expected_m), int(max_active_groups), sm_count, 1,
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
    ctx = get_device_ctx(a.device)
    if ctx.sm_major != 10:
        raise NotImplementedError(f"{op} is sm_100/sm_103 only, got {ctx.arch_label}")
    R, G, N1, K1, _ = _validate_compact_common(
        op, a, w13, sa, sw13, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups),
        b_name="w13", sb_name="sw13",
    )
    inter = N1 // 2
    if N1 % 2 != 0 or inter % 128 != 0:
        raise RuntimeError(f"{op}: w13.size(1) must be 2*I with I a multiple of 128, got N={N1}")
    dev = a.device
    if not (
        w2.is_cuda and w2.dtype == torch.float8_e4m3fn and w2.is_contiguous()
        and w2.dim() == 3 and int(w2.shape[0]) == G and int(w2.shape[2]) == inter
        and w2.device == dev
    ):
        raise RuntimeError(f"{op}: w2 must be contiguous CUDA fp8 [{G}, N2, {inter}], got {tuple(w2.shape)}")
    n2 = int(w2.shape[1])
    if n2 <= 0 or n2 % 128 != 0:
        raise RuntimeError(f"{op}: w2.size(1) must be a positive multiple of 128, got {n2}")
    if n2 != K1:
        raise RuntimeError(f"{op}: fused FC1 + FC2 requires w2.size(1) == w13.size(2) (H), got N2={n2}, H={K1}")
    if not (
        sw2.is_cuda and sw2.dtype == torch.int32 and sw2.is_contiguous()
        and sw2.numel() == G * n2 * (inter // 128) and sw2.device == dev
    ):
        raise RuntimeError(f"{op}: sw2 must be contiguous CUDA int32 holding G * N2 * (I/128) words")
    require_tma_aligned(w2, op, "w2")
    require_tma_aligned(sw2, op, "sw2")

    list_mode = int(m_cap) > _SM100_SLOT_TILE_N
    if int(max_active_groups) < 1:
        raise RuntimeError(f"{op}: max_active_groups (= min(M * topk, G)) must be >= 1")
    if not (
        dq.is_cuda and dq.dtype == torch.float8_e4m3fn and dq.is_contiguous()
        and dq.dim() == 2 and int(dq.shape[0]) == R and int(dq.shape[1]) == inter
        and dq.device == dev
    ):
        raise RuntimeError(f"{op}: dq must be contiguous CUDA float8_e4m3fn [{R}, {inter}], got {tuple(dq.shape)}")
    if not (
        sd.is_cuda and sd.dtype == torch.int32 and sd.is_contiguous()
        and sd.numel() == R * (inter // 128) and sd.device == dev
    ):
        raise RuntimeError(f"{op}: sd must be contiguous CUDA int32 holding R * (I/128) words")
    if not (
        dn.is_cuda and dn.dtype == torch.bfloat16 and dn.is_contiguous()
        and dn.dim() == 2 and int(dn.shape[0]) == R and int(dn.shape[1]) == n2
        and dn.device == dev
    ):
        raise RuntimeError(f"{op}: dn must be contiguous CUDA bf16 [{R}, {n2}], got {tuple(dn.shape)}")
    require_tma_aligned(dq, op, "dq")
    require_tma_aligned(sd, op, "sd")

    dn_ptr = dn.data_ptr()
    dn_bytes = dn.numel() * 2
    if (
        _byte_ranges_overlap(dn_ptr, dn_bytes, a.data_ptr(), a.numel())
        or _byte_ranges_overlap(dn_ptr, dn_bytes, sa.data_ptr(), sa.numel() * 4)
        or _byte_ranges_overlap(dn_ptr, dn_bytes, dq.data_ptr(), dq.numel())
        or _byte_ranges_overlap(dn_ptr, dn_bytes, sd.data_ptr(), sd.numel() * 4)
    ):
        raise RuntimeError(
            f"{op}: dn must not overlap a, sa, dq or sd: in one kernel an FC2 tile may store while an FC1 tile "
            f"of another entry still reads its input"
        )

    if not (
        slot_to_expert.is_cuda and slot_to_expert.dtype == torch.int32 and slot_to_expert.is_contiguous()
        and slot_to_expert.numel() == G and slot_to_expert.device == dev
    ):
        raise RuntimeError(f"{op}: slot_to_expert must be contiguous CUDA int32 [{G}] on {dev}")
    b_alloc = R // 128
    sched_need = 2 + 2 * G + (max(1, b_alloc - 1) if list_mode else 0)
    if not (
        slot_sched.is_cuda and slot_sched.dtype == torch.int32 and slot_sched.is_contiguous()
        and slot_sched.numel() >= sched_need and slot_sched.device == dev
    ):
        raise RuntimeError(
            f"{op}: slot_sched must be contiguous CUDA int32 of at least {sched_need} entries, "
            f"got {tuple(slot_sched.shape)} {slot_sched.dtype}"
        )

    if list_mode:
        if slot_tiles is None or slot_tiles.numel() == 0:
            raise RuntimeError(
                f"{op}: past a row capacity of one token tile (m_cap={m_cap}) the fused kernel walks "
                f"the routing op's live token-tile list; pass `slot_tiles` "
                f"(moe_build_routing_compact(..., with_tiles=True)'s output)"
            )
        if not (
            slot_tiles.is_cuda and slot_tiles.dtype == torch.int32 and slot_tiles.is_contiguous()
            and slot_tiles.dim() == 1 and slot_tiles.numel() >= 2 and slot_tiles.device == dev
        ):
            raise RuntimeError(
                f"{op}: slot_tiles must be contiguous 1-D CUDA int32 [T+1 >= 2], got {tuple(slot_tiles.shape)}"
            )
        tiles_cap = int(slot_tiles.numel()) - 1
        if tiles_cap > 2 * b_alloc:
            raise RuntimeError(f"{op}: slot_tiles holds {tiles_cap} entries > 2 * B_alloc = {2 * b_alloc}")
        if b_alloc > _COMPACT_TILE_MAX_BLOCKS or G > _MAX_GROUPS:
            raise RuntimeError(f"{op}: token-tile list needs B_alloc <= {_COMPACT_TILE_MAX_BLOCKS} and G <= {_MAX_GROUPS}")
        tiles_t = slot_tiles.reshape(-1)
    else:
        tiles_cap = 0
        tiles_t = masked_m.reshape(-1)

    num_slots = min(int(max_active_groups), G)
    t1 = N1 // 128
    t2 = n2 // 128
    item_bound = tiles_cap if list_mode else num_slots
    grid_x = min(max(1, ctx.sm_count), max(1, item_bound * (t1 + t2)))

    with device_guard(dev):
        _cached_kernel("sm100_moe_fused_fc1_fc2")(
            a.view(-1),
            w13.view(-1),
            sa.view(-1).view(torch.uint8),
            sw13.view(-1).view(torch.uint8),
            w2.view(-1),
            sw2.view(-1).view(torch.uint8),
            dq.view(-1),
            sd.view(-1).view(torch.uint8),
            dn.view(-1).view(torch.uint16),
            blk0.reshape(-1),
            slot_sched.reshape(-1),
            tiles_t,
            R, G, K1, inter, num_slots, tiles_cap, 1 if list_mode else 0, grid_x,
        )


# -----------------------------------------------------------------------------
# sm_90-only grouped FP8 raw ops (dispatched on sm_90, refused cleanly elsewhere)
# -----------------------------------------------------------------------------

def _require_sm90_moe(op: str, device: torch.device):
    ctx = get_device_ctx(device)
    if ctx.sm_major != 9:
        raise NotImplementedError(f"{op} is the sm_90 (H200) grouped path, got {ctx.arch_label}")
    return ctx


def linear_fp8_grouped_masked(a_fp8, w_fp8, sa, sw, masked_m, expected_m):
    ctx = _require_sm90_moe("linear_fp8_grouped_masked", a_fp8.device)
    from ._moe_sm90 import linear_fp8_grouped_masked_sm90

    return linear_fp8_grouped_masked_sm90(ctx, a_fp8, w_fp8, sa, sw, masked_m, int(expected_m))


def linear_fp8_grouped_contiguous(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m, out=None):
    ctx = _require_sm90_moe("linear_fp8_grouped_contiguous", a_fp8.device)
    from ._moe_sm90 import linear_fp8_grouped_contiguous_sm90

    return linear_fp8_grouped_contiguous_sm90(
        ctx, a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_m), int(expected_m), out=out
    )


def linear_fp8_grouped_contiguous_2wg(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m):
    ctx = _require_sm90_moe("linear_fp8_grouped_contiguous_2wg", a_fp8.device)
    from ._moe_sm90 import linear_fp8_grouped_contiguous_2wg_sm90

    return linear_fp8_grouped_contiguous_2wg_sm90(
        ctx, a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_m), int(expected_m)
    )


def linear_fp8_grouped_contiguous_swapab(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m, out=None):
    ctx = _require_sm90_moe("linear_fp8_grouped_contiguous_swapab", a_fp8.device)
    from ._moe_sm90 import linear_fp8_grouped_contiguous_swapab_sm90

    return linear_fp8_grouped_contiguous_swapab_sm90(
        ctx, a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_n), int(expected_m), out=out
    )


def linear_fp8_grouped_contiguous_swapab_pair(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m):
    ctx = _require_sm90_moe("linear_fp8_grouped_contiguous_swapab_pair", a_fp8.device)
    from ._moe_sm90 import linear_fp8_grouped_contiguous_swapab_pair_sm90

    return linear_fp8_grouped_contiguous_swapab_pair_sm90(
        ctx, a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_n), int(expected_m)
    )


def linear_fp8_grouped_contiguous_swapab_swiglu(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m):
    ctx = _require_sm90_moe("linear_fp8_grouped_contiguous_swapab_swiglu", a_fp8.device)
    from ._moe_sm90 import linear_fp8_grouped_contiguous_swapab_swiglu_sm90

    return linear_fp8_grouped_contiguous_swapab_swiglu_sm90(
        ctx, a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_n), int(expected_m)
    )


def linear_fp8_grouped_contiguous_swiglu(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m):
    ctx = _require_sm90_moe("linear_fp8_grouped_contiguous_swiglu", a_fp8.device)
    from ._moe_sm90 import linear_fp8_grouped_contiguous_swiglu_sm90

    return linear_fp8_grouped_contiguous_swiglu_sm90(
        ctx, a_fp8, w_fp8, sa, sw, sorted_expert_ids, int(block_m), int(expected_m)
    )
