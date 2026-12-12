"""Blackwell datacenter sm_100 / sm_103 (B200 / B300) MoE backend.

Cleanly isolates:
- Slot / pointer-array routing queries (`_sm100_slot_route_decision`)
- `moe_build_routing_compact` SM100 path (small / standard / cluster8 + slot_sched/slot_tiles)
- `linear_mxfp8_grouped_{masked,compact}{,_swiglu}` (slot + prefill 128x{128,192,256})
- `linear_mxfp8_grouped_compact_fc1_fc2` (fused FC1 + FC2 slot kernel)
- `moe_combine` SM100 launch
"""
from __future__ import annotations

from typing import ClassVar

import torch

from ..._core.config import get_config
from ..._core.device_ctx import device_guard
from .._align import require_tma_aligned, require_tma_store_aligned
from .capabilities import CompactRoutingMixin
from .base import (
    _COMPACT_ROWS,
    _COMPACT_TILE_MAX_BLOCKS,
    _COMPACT_TILE_ROWS,
    _INT32_MAX,
    _MAX_GROUPS,
    _ROUTER_MAX_TOPK,
    MoEBase,
    _byte_ranges_overlap,
    _ceil_div,
    _given,
    _validate_compact_common,
    _validate_masked_common,
)

_SM100_SLOT_TILE_N = 64
_SM100_SLOT_SWIGLU_CHUNK = 32
_SM100_SLOT_COMPACT_MAX_ROWS = 512
_SM100_SLOT_COMPACT_MAX_EXPECTED_ROWS = 64
_SM100_SLOT_COMPACT_MAX_EXPECTED_ROWS_FP4 = 63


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
    fp4_weights: bool = False,
    max_expected_override: int | None = None,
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
        if max_expected_override is not None:
            max_exp = int(max_expected_override)
        else:
            max_exp = _SM100_SLOT_COMPACT_MAX_EXPECTED_ROWS_FP4 if fp4_weights else _SM100_SLOT_COMPACT_MAX_EXPECTED_ROWS
        if (expected_m > max_exp) if expected_m > 0 else (m_cap > _SM100_SLOT_COMPACT_MAX_ROWS):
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
    if n_w % 256 == 0 and (expected_m >= 64 or m_cap >= 128):
        return 256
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


class MoESM100(CompactRoutingMixin, MoEBase):
    """Blackwell sm_100 / sm_103 MoE backend."""

    arch_sfx: ClassVar[str] = "sm100"
    supports_shared_expert: bool = True

    # ------------------------------------------------------------------
    # Host queries
    # ------------------------------------------------------------------

    def swiglu_available(self, n_w: int, k: int) -> bool:
        if not get_config().fc1_fused:
            return False
        return (n_w % 2 == 0) and ((n_w // 2) % 128 == 0) and (k % 128 == 0)

    def slot_possible(
        self,
        m_cap: int,
        n_w: int,
        k: int,
        num_groups: int,
        max_active_groups: int,
        fused_swiglu: bool,
        compact: bool,
        expected_m: int,
    ) -> bool:
        return (
            _sm100_slot_route_decision(
                int(m_cap), int(n_w), int(k), int(num_groups), int(max_active_groups),
                bool(fused_swiglu), bool(compact), int(expected_m), self.ctx.sm_count,
            )
            == "slot"
        )

    def problem_shapes_consumed(
        self,
        m_cap: int,
        n_w: int,
        k: int,
        num_groups: int,
        max_active_groups: int,
        fused_swiglu: bool,
        compact: bool,
        expected_m: int,
    ) -> bool:
        return (
            _sm100_slot_route_decision(
                int(m_cap), int(n_w), int(k), int(num_groups), int(max_active_groups),
                bool(fused_swiglu), bool(compact), int(expected_m), self.ctx.sm_count,
            )
            != "slot"
        )

    # ------------------------------------------------------------------
    # Glue paths (router top-k, compact routing + combine)
    # ------------------------------------------------------------------

    def _topk_reg_suffix(self, num_experts: int) -> str:
        if num_experts <= 128:
            return "_reg128"
        if num_experts <= 256:
            return "_reg256"
        return ""

    def _compact_sched_len(self, num_groups: int, num_blocks: int, with_tiles: bool) -> int:
        return 2 + 2 * num_groups + (int(num_blocks) if with_tiles else 0)

    def _kernel(self, name: str):
        if name == "moe_build_routing_compact_small_sm100" and not get_config().routing_compact_path:
            name = "moe_build_routing_compact_small_pdl_sm100"
        return super()._kernel(name)

    def _compact_kernel_name(self, pairs: int, num_groups: int, forced_path: str) -> str:
        if forced_path in ("cluster2", "cluster4", "cluster8") or (forced_path == "" and pairs > 4096):
            return "moe_build_routing_compact_cluster8_sm100"
        if (forced_path == "" or forced_path == "cta256") and num_groups <= 256 and pairs <= 1024:
            return "moe_build_routing_compact_t256_sm100"
        return "moe_build_routing_compact_sm100"

    def _compact_se_kernel_name(
        self, pairs: int, num_groups: int, forced_path: str, *, has_n_valid: bool = False
    ) -> str:
        if forced_path in ("cluster2", "cluster4", "cluster8") or (forced_path == "" and pairs > 4096):
            return "moe_build_routing_compact_cluster8_se_sm100"
        t256_lim = 2048 if has_n_valid else 1024
        if (forced_path == "" or forced_path == "cta256") and num_groups <= 256 and pairs <= t256_lim:
            return "moe_build_routing_compact_t256_se_sm100"
        return "moe_build_routing_compact_se_sm100"

    def build_routing_compact(
        self,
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
        *,
        num_se: int = 0,
        n_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        S = int(num_se)
        if S == 0 and n_valid is None:
            return self._run_build_routing_compact(
                topk_ids, num_groups, num_blocks, with_slots, with_row_map,
                topk_w, problem_shapes_nk, ptr_bases, ptr_strides, with_tiles,
            )
        if problem_shapes_nk or ptr_bases is not None or ptr_strides:
            raise RuntimeError(
                "moe_build_routing_compact: problem_shapes_nk/ptr_bases are not supported with shared experts"
            )
        M = int(topk_ids.shape[0])
        topk = int(topk_ids.shape[1])
        pairs = M * topk
        if pairs > (1 << 30):
            raise RuntimeError(f"moe_build_routing_compact: M * topk = {pairs} routed pairs is too many")
        E = int(num_groups)
        G_eff = E + S
        if E < 1 or S < 0 or G_eff > _MAX_GROUPS:
            raise RuntimeError(
                f"moe_build_routing_compact: need E>=1, S>=0, E+S<={_MAX_GROUPS}, got E={E}, S={S}"
            )
        nb_routed = max(1, (pairs + 127 * min(E, pairs)) // _COMPACT_ROWS)
        nb_se = ((M + 127) // _COMPACT_ROWS) if S > 0 else 0
        bound = nb_routed + S * nb_se
        if num_blocks < bound:
            raise RuntimeError(
                f"moe_build_routing_compact: num_blocks = {num_blocks} is below the bound {bound} "
                f"for M * topk = {pairs}, E = {E}, S = {S}"
            )
        if num_blocks * _COMPACT_ROWS > _INT32_MAX:
            raise RuntimeError("num_blocks * 128 must fit int32 rows")

        nt_routed = max(1, (pairs + 63 * min(E, pairs)) // _COMPACT_TILE_ROWS)
        nt_se = ((M + 63) // _COMPACT_TILE_ROWS) if S > 0 else 0
        tiles_cap = nt_routed + S * nt_se
        if with_tiles:
            if not with_slots:
                raise RuntimeError("moe_build_routing_compact: with_tiles needs with_slots")
            if num_blocks > _COMPACT_TILE_MAX_BLOCKS:
                raise RuntimeError(
                    f"moe_build_routing_compact: with_tiles packs a 128-row block index into 13 bits, "
                    f"so num_blocks must be at most {_COMPACT_TILE_MAX_BLOCKS}, got {num_blocks}"
                )

        want_w = topk_w is not None and topk_w.numel() > 0
        if want_w:
            if not (topk_w.is_cuda and topk_w.dtype == torch.float32 and topk_w.is_contiguous()):
                raise RuntimeError("topk_w must be a contiguous CUDA fp32 tensor")
            if topk_w.numel() != pairs:
                raise RuntimeError("topk_w must have M * topk entries, matching topk_ids")

        rows = int(num_blocks) * _COMPACT_ROWS
        dev = topk_ids.device
        if want_w and topk_w.device != dev:
            raise RuntimeError(f"moe_build_routing_compact: topk_w must be on {dev}")

        has_n_valid = 1 if (n_valid is not None and n_valid.numel() > 0) else 0
        if has_n_valid:
            if not (n_valid.is_cuda and n_valid.dtype == torch.int32 and n_valid.is_contiguous()):
                raise RuntimeError("num_token_non_padded must be a contiguous CUDA int32 tensor")
            if n_valid.device != dev:
                raise RuntimeError(f"moe_build_routing_compact: num_token_non_padded must be on {dev}")

        masked_m = torch.empty((G_eff,), dtype=torch.int32, device=dev)
        blk0 = torch.empty((G_eff + 1,), dtype=torch.int32, device=dev)
        slot_of_flat = torch.empty((pairs,), dtype=torch.int32, device=dev)
        slot_to_expert = torch.empty((G_eff if with_slots else 0,), dtype=torch.int32, device=dev)
        problem_shapes = torch.empty((0, G_eff, 3), dtype=torch.int32, device=dev)
        ptr_arrays = torch.empty((0, 3, G_eff), dtype=torch.int64, device=dev)
        row_map = torch.empty((rows if with_row_map else 0,), dtype=torch.int32, device=dev)
        weight_of_slot = torch.empty((rows if want_w else 0,), dtype=torch.float32, device=dev)
        sched_len = self._compact_sched_len(G_eff, num_blocks, with_tiles) if with_slots else 0
        slot_sched = torch.empty((sched_len,), dtype=torch.int32, device=dev)
        slot_tiles = torch.empty((tiles_cap + 1 if with_tiles else 0,), dtype=torch.int32, device=dev)

        ids_arg = topk_ids.reshape(-1) if pairs > 0 else blk0
        sof_arg = slot_of_flat if pairs > 0 else blk0
        ste_arg = slot_to_expert if with_slots else blk0
        sched_arg = slot_sched if with_slots else blk0
        rm_arg = row_map if with_row_map else blk0
        tiles_arg = slot_tiles if with_tiles else blk0
        n_valid_arg = n_valid.reshape(-1) if has_n_valid else blk0
        dummy_f32 = blk0.view(torch.float32)
        tw_arg = topk_w.reshape(-1) if want_w else dummy_f32
        wos_arg = weight_of_slot if want_w else dummy_f32
        pdl = self._pdl_flag()

        forced_path = get_config().routing_compact_path or ""
        # Trap 1 preservation: select fast paths strictly by routed expert count E <= 256!
        can_small = (pairs <= 128) and (E <= 256) and (not with_tiles)
        use_small = can_small and (forced_path == "" or forced_path == "small")

        with device_guard(dev):
            if use_small:
                small_kern = (
                    "moe_build_routing_compact_small_se_sm100"
                    if forced_path == "small"
                    else "moe_build_routing_compact_small_pdl_se_sm100"
                )
                super()._kernel(small_kern)(
                    ids_arg,
                    tw_arg,
                    masked_m,
                    blk0,
                    sof_arg,
                    ste_arg,
                    sched_arg,
                    rm_arg,
                    wos_arg,
                    n_valid_arg,
                    pairs,
                    max(1, topk),
                    E,
                    1 if with_slots else 0,
                    1 if with_row_map else 0,
                    1 if want_w else 0,
                    S,
                    M,
                    has_n_valid,
                    pdl,
                )
            else:
                kern_name = self._compact_se_kernel_name(pairs, E, forced_path, has_n_valid=bool(has_n_valid))
                super()._kernel(kern_name)(
                    ids_arg,
                    tw_arg,
                    masked_m,
                    blk0,
                    sof_arg,
                    ste_arg,
                    sched_arg,
                    rm_arg,
                    wos_arg,
                    tiles_arg,
                    n_valid_arg,
                    pairs,
                    max(1, topk),
                    E,
                    tiles_cap if with_tiles else 0,
                    1 if with_slots else 0,
                    1 if with_row_map else 0,
                    1 if want_w else 0,
                    1 if with_tiles else 0,
                    S,
                    M,
                    has_n_valid,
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

    def topk_build_routing_compact(
        self,
        logits: torch.Tensor,
        num_groups: int,
        num_blocks: int,
        topk: int,
        *,
        renormalize: bool = True,
        with_slots: bool = False,
        with_tiles: bool = False,
        with_shared_gate: bool = False,
        num_se: int = 0,
        n_valid: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
        return_topk_ids: bool = False,
        force_mode: str = "",
    ) -> tuple[torch.Tensor, ...]:
        """Fused SM100 Router Top-K + Compact Routing (1-CTA / 8-CTA DSMEM cluster, fallback for E>256/large M)."""
        if not (logits.is_cuda and logits.dim() == 2 and logits.is_contiguous()):
            raise RuntimeError("moe_topk_build_routing_compact: logits must be contiguous 2-D CUDA tensor")
        if logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise RuntimeError(f"moe_topk_build_routing_compact: logits must be bf16/fp16/fp32, got {logits.dtype}")

        M = int(logits.shape[0])
        width = int(logits.shape[1])
        E = width - (1 if with_shared_gate else 0)
        E_local = int(num_groups)
        S = int(num_se)
        G_eff = E_local + S
        k = int(topk)
        if E < 1 or E > _MAX_GROUPS:
            raise RuntimeError(f"moe_topk_build_routing_compact: router num_experts must be in [1, {_MAX_GROUPS}], got {E}")
        if E_local < 1 or S < 0 or G_eff > _MAX_GROUPS:
            raise RuntimeError(
                f"moe_topk_build_routing_compact: need E_local>=1, S>=0, E_local+S<={_MAX_GROUPS}, got E_local={E_local}, S={S}"
            )
        if k < 1 or k > 16 or k > E:
            raise RuntimeError(f"moe_topk_build_routing_compact: topk must be in [1, min(16, {E})], got {k}")

        pairs = M * k
        if pairs > (1 << 30):
            raise RuntimeError(f"moe_topk_build_routing_compact: M * topk = {pairs} pairs is too many")

        nb_routed = max(1, (pairs + 127 * min(E_local, pairs)) // _COMPACT_ROWS)
        nb_se = ((M + 127) // _COMPACT_ROWS) if S > 0 else 0
        bound = nb_routed + S * nb_se
        if num_blocks < bound:
            raise RuntimeError(
                f"moe_topk_build_routing_compact: num_blocks = {num_blocks} < bound {bound} "
                f"(M*topk={pairs}, E_local={E_local}, S={S})"
            )
        if num_blocks * _COMPACT_ROWS > _INT32_MAX:
            raise RuntimeError("moe_topk_build_routing_compact: num_blocks * 128 must fit int32")

        nt_routed = max(1, (pairs + 63 * min(E_local, pairs)) // _COMPACT_TILE_ROWS)
        nt_se = ((M + 63) // _COMPACT_TILE_ROWS) if S > 0 else 0
        tiles_cap = nt_routed + S * nt_se
        if with_tiles:
            if not with_slots:
                raise RuntimeError("moe_topk_build_routing_compact: with_tiles requires with_slots")
            if num_blocks > _COMPACT_TILE_MAX_BLOCKS:
                raise RuntimeError(
                    f"moe_topk_build_routing_compact: with_tiles requires num_blocks <= {_COMPACT_TILE_MAX_BLOCKS}, got {num_blocks}"
                )

        dev = logits.device
        has_n_valid = n_valid is not None and n_valid.numel() > 0
        if has_n_valid:
            if not (n_valid.is_cuda and n_valid.dtype == torch.int32 and n_valid.numel() == 1 and n_valid.device == dev):
                raise RuntimeError("moe_topk_build_routing_compact: num_token_non_padded must be CUDA int32[1]")
            if not n_valid.is_contiguous():
                n_valid = n_valid.contiguous()

        has_expert_map = expert_map is not None and expert_map.numel() > 0
        if has_expert_map:
            if not (expert_map.is_cuda and expert_map.dtype == torch.int32 and expert_map.is_contiguous() and expert_map.device == dev):
                raise RuntimeError("moe_topk_build_routing_compact: expert_map must be contiguous CUDA int32")
            if expert_map.numel() < E + 1:
                raise RuntimeError(f"moe_topk_build_routing_compact: expert_map must have >= {E + 1} entries")
        elif E_local != E:
            raise RuntimeError(
                f"moe_topk_build_routing_compact: router width E={E} != num_groups={E_local} without expert_map"
            )

        # Decide fused single-launch (1-CTA / 8-CTA cluster) vs unfused 2-kernel fallback.
        # Unfused topk_from_logits only supports topk <= _ROUTER_MAX_TOPK (8); for topk in 9..16,
        # never fall back — use fused cta/cluster8 across all supported shapes and raise cleanly outside limits.
        can_fused = (E <= 256) and (E_local <= 256) and (k <= 16)
        can_cta = can_fused and (pairs <= 4096)
        can_c8 = can_fused and (((M + 7) // 8) * k <= 2048)
        if k > _ROUTER_MAX_TOPK and not (can_cta or can_c8):
            raise NotImplementedError(
                f"moe_topk_build_routing_compact: topk={k} > {_ROUTER_MAX_TOPK} requires fused "
                f"SM100 routing (E<=256, E_local<=256, and ((M+7)//8)*topk<=2048), "
                f"got M={M}, E={E}, E_local={E_local}"
            )

        if M == 0:
            ids_empty = torch.empty((0, k), dtype=torch.int32, device=dev) if return_topk_ids else torch.empty((0,), dtype=torch.int32, device=dev)
            w_empty = torch.empty((0, k), dtype=torch.float32, device=dev)
            sg_empty = torch.empty((0,), dtype=torch.float32, device=dev)
            mm_empty = torch.zeros((G_eff,), dtype=torch.int32, device=dev)
            b0_empty = torch.zeros((G_eff + 1,), dtype=torch.int32, device=dev)
            sof_empty = torch.empty((0,), dtype=torch.int32, device=dev)
            ste_empty = torch.full((G_eff if with_slots else 0,), -1, dtype=torch.int32, device=dev)
            sched_len = self._compact_sched_len(G_eff, num_blocks, with_tiles) if with_slots else 0
            sched_empty = torch.zeros((sched_len,), dtype=torch.int32, device=dev)
            tiles_empty = torch.zeros((tiles_cap + 1 if with_tiles else 0,), dtype=torch.int32, device=dev)
            return ids_empty, w_empty, sg_empty, mm_empty, b0_empty, sof_empty, ste_empty, sched_empty, tiles_empty

        mode = force_mode
        if not mode:
            if k > _ROUTER_MAX_TOPK:
                if can_cta and (M <= 8 or not can_c8):
                    mode = "cta"
                else:
                    mode = "cluster8"
            else:
                # Empirically tuned on B300 (SM103) under PDL=ON CUDA Graph + PDL=OFF CUPTI:
                # - 1-CTA fused wins on S7 / shared-gate decode (M <= 4: -1.1..-2.2%) & E=256 M=1 (-0.8%).
                # - 8-CTA cluster fused wins across M in [16..64] (-0.5..-2.4% on both routed & S7, FP8 & FP4).
                # - Elsewhere (S=0 E=128 M<=8, M=8, M>64): unfused topk_from_logits + padded-skip compact routing
                #   preserves 100% PDL overlap & multi-SM parallelism while keeping tight m_cap = align_up(M, 4).
                if can_cta and ((M <= 4 and (S > 0 or with_shared_gate)) or (M == 1 and E == 256)):
                    mode = "cta"
                elif can_c8 and 16 <= M <= 64:
                    mode = "cluster8"
                else:
                    mode = "fallback"
        elif mode == "cta" and not can_cta:
            mode = "cluster8" if can_c8 else "fallback"
        elif mode == "cluster8" and not can_c8:
            mode = "cta" if can_cta else "fallback"

        if mode == "fallback":
            if k > _ROUTER_MAX_TOPK:
                raise NotImplementedError(
                    f"moe_topk_build_routing_compact: topk={k} > {_ROUTER_MAX_TOPK} requires fused "
                    f"SM100 routing (E<=256, E_local<=256, and ((M+7)//8)*topk<=2048), "
                    f"got M={M}, E={E}, E_local={E_local}"
                )
            ids_t, w_t, sg_t = self.topk_from_logits(
                logits, k, renormalize=renormalize, with_shared_gate=with_shared_gate,
                num_token_non_padded=n_valid, expert_map=expert_map,
            )
            mm, b0, sof, ste, _ps, _ptrs, _rm, _wos, sched, tiles = self.build_routing_compact(
                ids_t, E_local, num_blocks, with_slots, False, None, (), None, (), with_tiles,
                num_se=S, n_valid=n_valid,
            )
            ids_out = ids_t if return_topk_ids else torch.empty((0,), dtype=torch.int32, device=dev)
            return ids_out, w_t, sg_t, mm, b0, sof, ste, sched, tiles

        topk_ids = torch.empty((M, k), dtype=torch.int32, device=dev) if return_topk_ids else torch.empty((0,), dtype=torch.int32, device=dev)
        topk_w = torch.empty((M, k), dtype=torch.float32, device=dev)
        shared_gate = torch.empty((M if with_shared_gate else 0,), dtype=torch.float32, device=dev)
        masked_m = torch.empty((G_eff,), dtype=torch.int32, device=dev)
        blk0 = torch.empty((G_eff + 1,), dtype=torch.int32, device=dev)
        slot_of_flat = torch.empty((pairs,), dtype=torch.int32, device=dev)
        slot_to_expert = torch.empty((G_eff if with_slots else 0,), dtype=torch.int32, device=dev)
        sched_len = self._compact_sched_len(G_eff, num_blocks, with_tiles) if with_slots else 0
        slot_sched = torch.empty((sched_len,), dtype=torch.int32, device=dev)
        slot_tiles = torch.empty((tiles_cap + 1 if with_tiles else 0,), dtype=torch.int32, device=dev)

        nv_arg = n_valid.reshape(-1) if has_n_valid else blk0
        em_arg = expert_map.reshape(-1) if has_expert_map else blk0
        ids_arg = topk_ids.reshape(-1) if return_topk_ids else blk0
        w_arg = topk_w.reshape(-1)
        sg_arg = shared_gate.reshape(-1) if with_shared_gate else w_arg
        ste_arg = slot_to_expert if with_slots else blk0
        sched_arg = slot_sched if with_slots else blk0
        tiles_arg = slot_tiles if with_tiles else blk0
        pdl = self._pdl_flag()

        with device_guard(dev):
            if logits.dtype == torch.float32:
                kname = (
                    "moe_topk_routing_compact_cta_f32_sm100"
                    if mode == "cta"
                    else "moe_topk_routing_compact_cluster8_f32_sm100"
                )
                super()._kernel(kname)(
                    logits, nv_arg, em_arg, ids_arg, w_arg, sg_arg,
                    masked_m, blk0, slot_of_flat, ste_arg, sched_arg, tiles_arg,
                    M, E, E_local, k, tiles_cap if with_tiles else 0,
                    1 if renormalize else 0,
                    1 if has_n_valid else 0,
                    1 if has_expert_map else 0,
                    1 if with_shared_gate else 0,
                    1 if with_slots else 0,
                    1 if with_tiles else 0,
                    1 if return_topk_ids else 0,
                    S, pdl,
                )
            else:
                kname = (
                    "moe_topk_routing_compact_cta_u16_sm100"
                    if mode == "cta"
                    else "moe_topk_routing_compact_cluster8_u16_sm100"
                )
                super()._kernel(kname)(
                    logits.view(torch.uint16), nv_arg, em_arg, ids_arg, w_arg, sg_arg,
                    masked_m, blk0, slot_of_flat, ste_arg, sched_arg, tiles_arg,
                    M, E, E_local, k, tiles_cap if with_tiles else 0,
                    1 if renormalize else 0,
                    1 if logits.dtype == torch.float16 else 0,
                    1 if has_n_valid else 0,
                    1 if has_expert_map else 0,
                    1 if with_shared_gate else 0,
                    1 if with_slots else 0,
                    1 if with_tiles else 0,
                    1 if return_topk_ids else 0,
                    S, pdl,
                )

        return (
            topk_ids,
            topk_w,
            shared_gate,
            masked_m,
            blk0,
            slot_of_flat,
            slot_to_expert,
            slot_sched,
            slot_tiles,
        )

    def _launch_combine(
        self,
        dn: torch.Tensor,
        slot_of_flat: torch.Tensor,
        topk_w: torch.Tensor,
        out: torch.Tensor,
        bias: torch.Tensor | None,
        bscale_arg: torch.Tensor,
        M: int,
        topk: int,
        H: int,
        total_items: int,
        has_bias: bool,
        has_bias_scale: bool,
        pdl: int,
    ) -> None:
        ctas = M * _ceil_div(H // 8, 256)
        grid_x = min(ctas, max(1, self.ctx.sm_count) * 8)
        out_u32 = out.view(-1).view(torch.uint32)
        dn_u32 = dn.view(-1).view(torch.uint32) if dn.numel() > 0 else out_u32
        bias_u32 = bias.view(-1).view(torch.uint32) if has_bias else out_u32
        self._kernel("moe_combine_sm100")(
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
            pdl,
        )

    def run_combine_shared(
        self,
        dn: torch.Tensor,
        slot_of_flat: torch.Tensor,
        topk_w: torch.Tensor,
        bias: torch.Tensor | None,
        bias_scale: torch.Tensor | None,
        out_opt: torch.Tensor | None,
        op_name: str,
        *,
        blk0: torch.Tensor,
        masked_m: torch.Tensor,
        se_gate: torch.Tensor | None,
        se_expert0: int,
        num_se: int,
    ) -> torch.Tensor:
        dev = dn.device
        M = int(topk_w.shape[0])
        topk = int(topk_w.shape[1])
        H = int(dn.shape[-1])
        if M == 0 or H == 0:
            return out_opt if (out_opt is not None and out_opt.numel() > 0) else torch.empty((M, H), dtype=torch.bfloat16, device=dev)
        has_bias = bias is not None and bias.numel() > 0
        has_bias_scale = bias_scale is not None and bias_scale.numel() > 0
        has_se_gate = se_gate is not None and se_gate.numel() > 0
        if has_bias_scale and not has_bias:
            raise RuntimeError("bias_scale needs a bias to scale")
        out = out_opt if (out_opt is not None and out_opt.numel() > 0) else torch.empty((M, H), dtype=torch.bfloat16, device=dev)
        ctas = M * _ceil_div(H // 8, 256)
        grid_x = min(ctas, max(1, self.ctx.sm_count) * 8)
        out_u32 = out.view(-1).view(torch.uint32)
        dn_u32 = dn.view(-1).view(torch.uint32) if dn.numel() > 0 else out_u32
        bias_u32 = bias.view(-1).view(torch.uint32) if has_bias else out_u32
        sof = slot_of_flat.reshape(-1)
        tw = topk_w.reshape(-1)
        bscale_arg = bias_scale.reshape(-1) if has_bias_scale else tw
        seg_arg = se_gate.reshape(-1) if has_se_gate else tw
        se_flags = (int(se_expert0) & 0x3FF) | ((int(num_se) & 0x3FF) << 10) | ((1 if has_se_gate else 0) << 20)
        pdl = self._pdl_flag()
        with device_guard(dev):
            super()._kernel("moe_combine_se_sm100")(
                dn_u32,
                sof,
                tw,
                out_u32,
                bias_u32,
                bscale_arg,
                blk0.reshape(-1),
                masked_m.reshape(-1),
                seg_arg,
                M,
                topk,
                H,
                1 if has_bias else 0,
                1 if has_bias_scale else 0,
                se_flags,
                grid_x,
                pdl,
            )
        return out

    # ------------------------------------------------------------------
    # Compact slot launch helper + Grouped MXFP8 GEMMs
    # ------------------------------------------------------------------

    def _prepare_compact_slot_args(
        self,
        op: str,
        dev: torch.device,
        mm: torch.Tensor,
        b0: torch.Tensor,
        G: int,
        N: int,
        b_alloc: int,
        m_cap: int,
        max_active_groups: int,
        slot_to_expert: torch.Tensor | None,
        slot_sched: torch.Tensor | None,
        slot_tiles: torch.Tensor | None,
    ) -> tuple[int, torch.Tensor, int, int, int, int, int]:
        list_mode = 1 if m_cap > _SM100_SLOT_TILE_N else 0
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
                tiles_t = torch.empty((tiles_cap + 1,), dtype=torch.int32, device=dev)
                self._kernel("moe_build_slot_tiles_sm100")(
                    mm, b0, tiles_t, G, tiles_cap, self._pdl_flag()
                )
        else:
            tiles_t = mm
            tiles_cap = 0
        use_slots = 1 if _given(slot_to_expert) else 0
        use_sched = 1 if _given(slot_sched) else 0
        num_slots = (min(max_active_groups, G) if max_active_groups > 0 else G) if use_slots else G
        item_bound = tiles_cap if list_mode else num_slots
        grid_x = min(max(1, self.ctx.sm_count), max(1, item_bound * (N // 128)))
        return list_mode, tiles_t, tiles_cap, use_slots, use_sched, num_slots, grid_x

    def linear_mxfp8_grouped_masked(
        self,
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
        G, m_cap, N, K, _ = _validate_masked_common(
            op, a_fp8, w_fp8, sa_int32, sw_int32, masked_m, expected_m, max_active_groups,
            "w_fp8", "sw_int32", ctx=self.ctx,
        )
        self._validate_masked_extras(op, G, slot_to_expert, problem_shapes)
        sm_count = self.ctx.sm_count

        dec = _sm100_slot_route_decision(
            m_cap, N, K, G, int(max_active_groups), False, False, int(expected_m), sm_count
        )
        _raise_if_slot_refused(op, dec, m_cap, N, K, int(max_active_groups))
        y = torch.empty((G, m_cap, N), dtype=torch.bfloat16, device=a_fp8.device)
        if m_cap == 0:
            return y
        mm = masked_m.reshape(-1)
        sf_m = _ceil_div(m_cap, 128)
        wsuf = "_fp4" if w_fp8.dtype == torch.uint8 else ""
        pdl = self._pdl_flag()
        with device_guard(a_fp8.device):
            if dec == "slot":
                use_slots = 1 if _given(slot_to_expert) else 0
                num_slots = (min(int(max_active_groups), G) if int(max_active_groups) > 0 else G) if use_slots else G
                grid_x = min(max(1, sm_count), max(1, num_slots * (N // 128)))
                self._kernel(f"sm100_moe_slot_plain{wsuf}")(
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
                    0, 0, use_slots, 0, grid_x, pdl,
                )
            else:
                tn = _sm100_prefill_tile_n(N, K, m_cap, int(expected_m))
                active_bound = int(max_active_groups) if int(max_active_groups) > 0 else G
                grid_x = min(max(1, sm_count), max(1, active_bound * sf_m * (N // tn)))
                self._kernel(f"sm100_moe_prefill_128x{tn}_plain{wsuf}")(
                    a_fp8.view(-1),
                    w_fp8.view(-1),
                    sa_int32.view(-1).view(torch.uint8),
                    sw_int32.view(-1).view(torch.uint8),
                    y.view(-1).view(torch.uint32),
                    mm[:1].view(torch.uint16),
                    mm,
                    mm,
                    N, K, G, m_cap, G, sf_m, m_cap, 0, grid_x, pdl,
                )
        return y

    def linear_mxfp8_grouped_masked_swiglu(
        self,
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
        G, m_cap, N, K, _ = _validate_masked_common(
            op, a_fp8, w13_fp8, sa_int32, sw13_int32, masked_m, expected_m, max_active_groups,
            "w13_fp8", "sw13_int32", ctx=self.ctx,
        )
        self._validate_masked_extras(op, G, slot_to_expert, problem_shapes)
        sm_count = self.ctx.sm_count

        inter = N // 2
        if N % 2 != 0 or inter % 128 != 0:
            raise RuntimeError(
                f"{op}: w13_fp8.size(1) must be 2*I with I a multiple of 128, got N={N}"
            )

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
        wsuf = "_fp4" if w13_fp8.dtype == torch.uint8 else ""
        pdl = self._pdl_flag()
        with device_guard(a_fp8.device):
            if dec == "slot":
                use_slots = 1 if _given(slot_to_expert) else 0
                num_slots = (min(int(max_active_groups), G) if int(max_active_groups) > 0 else G) if use_slots else G
                grid_x = min(max(1, sm_count), max(1, num_slots * (N // 128)))
                self._kernel(f"sm100_moe_slot_swiglu{wsuf}")(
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
                    0, 0, use_slots, 0, grid_x, pdl,
                )
            else:
                tn = _sm100_prefill_tile_n(N, K, m_cap, int(expected_m))
                active_bound = int(max_active_groups) if int(max_active_groups) > 0 else G
                grid_x = min(max(1, sm_count), max(1, active_bound * sf_m * (N // tn)))
                sh_view = sh.view(-1).view(torch.uint8) if tn == 192 else sh.view(-1).view(torch.uint16)
                self._kernel(f"sm100_moe_prefill_128x{tn}_swiglu{wsuf}")(
                    a_fp8.view(-1),
                    w13_fp8.view(-1),
                    sa_int32.view(-1).view(torch.uint8),
                    sw13_int32.view(-1).view(torch.uint8),
                    h.view(-1).view(torch.uint32),
                    sh_view,
                    mm,
                    mm,
                    N, K, G, m_cap, G, sf_m, m_cap, 0, grid_x, pdl,
                )
        return h, sh

    def linear_mxfp8_grouped_compact(
        self,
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
        *,
        max_expected_override: int | None = None,
    ) -> None:
        op = "linear_mxfp8_grouped_compact"
        R, G, N, K = self._validate_compact_bf16(
            op, a, b, sa, sb, masked_m, blk0, m_cap, expected_m, max_active_groups, d
        )
        sm_count = self.ctx.sm_count
        b_alloc = R // 128
        _sm100_validate_compact_extras(
            op, a.device, G, b_alloc, slot_to_expert, problem_shapes, ptr_arrays, slot_sched, slot_tiles
        )
        b_is_fp4 = b.dtype == torch.uint8
        dec = _sm100_slot_route_decision(
            int(m_cap), N, K, G, int(max_active_groups), False, True, int(expected_m), sm_count,
            fp4_weights=b_is_fp4, max_expected_override=max_expected_override,
        )
        _raise_if_slot_refused(op, dec, int(m_cap), N, K, int(max_active_groups))
        if dec != "slot":
            require_tma_store_aligned(d, op, "d")
        mm = masked_m.reshape(-1)
        b0 = blk0.reshape(-1)
        wsuf = "_fp4" if b_is_fp4 else ""
        pdl = self._pdl_flag()
        with device_guard(a.device):
            if dec == "slot":
                list_mode, tiles_t, tiles_cap, use_slots, use_sched, num_slots, grid_x = (
                    self._prepare_compact_slot_args(
                        op, a.device, mm, b0, G, N, b_alloc, int(m_cap), int(max_active_groups),
                        slot_to_expert, slot_sched, slot_tiles,
                    )
                )
                self._kernel(f"sm100_moe_slot_plain{wsuf}")(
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
                    1, list_mode, use_slots, use_sched, grid_x, pdl,
                )
            else:
                tn = _sm100_prefill_tile_n(N, K, int(m_cap), int(expected_m))
                grid_x = min(max(1, sm_count), max(1, b_alloc * (N // tn)))
                self._kernel(f"sm100_moe_prefill_128x{tn}_plain{wsuf}")(
                    a.view(-1),
                    b.view(-1),
                    sa.view(-1).view(torch.uint8),
                    sb.view(-1).view(torch.uint8),
                    d.view(-1).view(torch.uint32),
                    mm[:1].view(torch.uint16),
                    mm,
                    b0,
                    N, K, G, R, 1, b_alloc, int(m_cap), 1, grid_x, pdl,
                )

    def linear_mxfp8_grouped_compact_swiglu(
        self,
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
        *,
        max_expected_override: int | None = None,
    ) -> None:
        op = "linear_mxfp8_grouped_compact_swiglu"
        R, G, N, K, _inter = self._validate_compact_swiglu(
            op, a, b, sa, sb, masked_m, blk0, m_cap, expected_m, max_active_groups, dq, sd
        )
        sm_count = self.ctx.sm_count
        b_alloc = R // 128
        _sm100_validate_compact_extras(
            op, a.device, G, b_alloc, slot_to_expert, problem_shapes, ptr_arrays, slot_sched, slot_tiles
        )
        b_is_fp4 = b.dtype == torch.uint8
        dec = _sm100_slot_route_decision(
            int(m_cap), N, K, G, int(max_active_groups), True, True, int(expected_m), sm_count,
            fp4_weights=b_is_fp4, max_expected_override=max_expected_override,
        )
        _raise_if_slot_refused(op, dec, int(m_cap), N, K, int(max_active_groups))
        if dec != "slot":
            require_tma_store_aligned(dq, op, "dq")
        mm = masked_m.reshape(-1)
        b0 = blk0.reshape(-1)
        wsuf = "_fp4" if b_is_fp4 else ""
        pdl = self._pdl_flag()
        with device_guard(a.device):
            if dec == "slot":
                list_mode, tiles_t, tiles_cap, use_slots, use_sched, num_slots, grid_x = (
                    self._prepare_compact_slot_args(
                        op, a.device, mm, b0, G, N, b_alloc, int(m_cap), int(max_active_groups),
                        slot_to_expert, slot_sched, slot_tiles,
                    )
                )
                self._kernel(f"sm100_moe_slot_swiglu{wsuf}")(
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
                    1, list_mode, use_slots, use_sched, grid_x, pdl,
                )
            else:
                tn = _sm100_prefill_tile_n(N, K, int(m_cap), int(expected_m))
                grid_x = min(max(1, sm_count), max(1, b_alloc * (N // tn)))
                sd_view = sd.view(-1).view(torch.uint8) if tn == 192 else sd.view(-1).view(torch.uint16)
                self._kernel(f"sm100_moe_prefill_128x{tn}_swiglu{wsuf}")(
                    a.view(-1),
                    b.view(-1),
                    sa.view(-1).view(torch.uint8),
                    sb.view(-1).view(torch.uint8),
                    dq.view(-1).view(torch.uint32),
                    sd_view,
                    mm,
                    b0,
                    N, K, G, R, 1, b_alloc, int(m_cap), 1, grid_x, pdl,
                )

    def linear_mxfp8_grouped_compact_fc1_fc2(
        self,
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
        R, G, N1, K1, _ = _validate_compact_common(
            op, a, w13, sa, sw13, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups),
            b_name="w13", sb_name="sw13", ctx=self.ctx,
        )
        inter = N1 // 2
        if N1 % 2 != 0 or inter % 128 != 0:
            raise RuntimeError(f"{op}: w13.size(1) must be 2*I with I a multiple of 128, got N={N1}")
        dev = a.device
        w_is_fp4 = w13.dtype == torch.uint8
        want_w2_k = (inter // 2) if w_is_fp4 else inter
        if not (
            w2.is_cuda and w2.dtype == w13.dtype and w2.is_contiguous()
            and w2.dim() == 3 and int(w2.shape[0]) == G and int(w2.shape[2]) == want_w2_k
            and w2.device == dev
        ):
            raise RuntimeError(f"{op}: w2 must match w13 dtype {w13.dtype} with shape [{G}, N2, {want_w2_k}], got {w2.dtype} {tuple(w2.shape)}")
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
                raise RuntimeError(
                    f"{op}: token-tile list needs B_alloc <= {_COMPACT_TILE_MAX_BLOCKS} and G <= {_MAX_GROUPS}"
                )
            tiles_t = slot_tiles.reshape(-1)
        else:
            tiles_cap = 0
            tiles_t = masked_m.reshape(-1)

        num_slots = min(int(max_active_groups), G)
        t1 = N1 // 128
        t2 = n2 // 128
        item_bound = tiles_cap if list_mode else num_slots
        grid_x = min(max(1, self.ctx.sm_count), max(1, item_bound * (t1 + t2)))

        wsuf = "_fp4" if w_is_fp4 else ""
        pdl = self._pdl_flag()
        with device_guard(dev):
            self._kernel(f"sm100_moe_fused_fc1_fc2{wsuf}")(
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
                R, G, K1, inter, num_slots, tiles_cap, 1 if list_mode else 0, grid_x, pdl,
            )
