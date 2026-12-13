"""Blackwell consumer sm_120 / sm_121 (RTX 5090 / RTX PRO 6000) MoE backend.

Cleanly isolates:
- Route resolution (`_resolve_moe_grouped_route`, `_pick_decode_wide`) with explicit
  `get_tuning_table(12)` (zero device-0 leaks) and R4-S2 `bi/force` guard
- `moe_build_routing_compact` SM120 path (small / cta256 / cluster / standard)
- Masked & compact MXFP8 grouped GEMMs (bf16, SwiGLU, fused-combine)
- `moe_combine` SM120 small / flat launch
"""
from __future__ import annotations

from typing import ClassVar

import torch

from ..._core.config import get_config, log_stderr
from ..._core.device_ctx import device_guard
from ..._core.loader import get_tuning_table
from ..._core.routing import resolve_force_and_bi
from .._align import require_tma_store_aligned
from .prewait import routing_prewait_active
from .capabilities import CompactRoutingMixin
from .base import (
    MoEBase,
    _ceil_div,
    _coprime_stride,
    _given,
    _validate_compact_common,
    _validate_masked_common,
)

_BF16_3D_ROUTES: dict[str, tuple[str, int, int, int]] = {
    "decode": ("moe_grouped_bf16_decode_sm120", 16, 64, 2),
    "dec16x128": ("moe_grouped_bf16_dec16x128_sm120", 16, 128, 2),
    "dec16x128s4": ("moe_grouped_bf16_dec16x128s4_sm120", 16, 128, 1),
    "mid32": ("moe_grouped_bf16_mid32_sm120", 32, 128, 1),
    "mid32x64": ("moe_grouped_bf16_mid32x64s3_sm120", 32, 64, 2),
    "pf64": ("moe_grouped_bf16_pf64_sm120", 64, 128, 1),
    "pf64x256": ("moe_grouped_bf16_pf64x256_sm120", 64, 256, 1),
}

_BF16_3D_FP4_ROUTES: dict[str, tuple[str, int, int, int]] = {
    "decode": ("moe_grouped_bf16_decode_sm120_fp4", 16, 64, 2),
    "dec16x128": ("moe_grouped_bf16_dec16x128_sm120_fp4", 16, 128, 2),
    "dec16x128s4": ("moe_grouped_bf16_dec16x128s4_sm120_fp4", 16, 128, 1),
    "pf64": ("moe_grouped_bf16_pf64_sm120_fp4", 64, 128, 1),
    "pf64x256": ("moe_grouped_bf16_pf64x256_sm120_fp4", 64, 256, 1),
}

_SWIGLU_3D_ROUTES: dict[str, tuple[str, int, int, int]] = {
    "decode": ("moe_grouped_swiglu_decode_sm120", 16, 64, 2),
    "dec16x128": ("moe_grouped_swiglu_dec16x128_sm120", 16, 128, 1),
    "dec16x128s4": ("moe_grouped_swiglu_dec16x128_sm120", 16, 128, 1),
    "mid32": ("moe_grouped_swiglu_mid32_sm120", 32, 128, 2),
    "mid32x64": ("moe_grouped_swiglu_mid32_sm120", 32, 128, 2),
    "pf64": ("moe_grouped_swiglu_pf64_sm120", 64, 128, 1),
    "pf64x256": ("moe_grouped_swiglu_pf64x256_sm120", 64, 256, 1),
}

_SWIGLU_3D_FP4_ROUTES: dict[str, tuple[str, int, int, int]] = {
    "decode": ("moe_grouped_swiglu_decode_sm120_fp4", 16, 64, 2),
    "dec16x128": ("moe_grouped_swiglu_dec16x128_sm120_fp4", 16, 128, 2),
    "dec16x128s4": ("moe_grouped_swiglu_dec16x128_sm120_fp4", 16, 128, 2),
    "pf64": ("moe_grouped_swiglu_pf64_sm120_fp4", 64, 128, 1),
    "pf64x256": ("moe_grouped_swiglu_pf64x256_sm120_fp4", 64, 256, 1),
}

_COMBINE_3D_ROUTES: dict[str, tuple[str, int, int, int]] = {
    "decode": ("moe_grouped_combine_decode_sm120", 16, 64, 2),
    "dec16x128": ("moe_grouped_combine_decode_sm120", 16, 64, 2),
    "dec16x128s4": ("moe_grouped_combine_decode_sm120", 16, 64, 2),
    "mid32": ("moe_grouped_combine_mid32_sm120", 32, 128, 1),
    "mid32x64": ("moe_grouped_combine_mid32_sm120", 32, 128, 1),
    "pf64": ("moe_grouped_combine_pf64_sm120", 64, 128, 1),
    "pf64x256": ("moe_grouped_combine_pf64_sm120", 64, 128, 1),
}

def _resolve_moe_grouped_route(
    m_cap: int,
    expected_m: int,
    num_groups: int,
    max_active_groups: int = 0,
) -> tuple[str, int, int, int]:
    """Return (route, perm_stride, group_block, pdl) from tuned/sm120a.json + config.

    Routes: 'decode' (16x64 s4), 'dec16x128' (16x128 s2/s4), 'dec16x128s4' (16x128 s4),
            'pf64' (64x128 s3), 'pf64x256' (64x256), 'prefill' (128x128 s2).
    """
    cfg = get_config()
    m_cfg = get_tuning_table(12)["families"]["moe_grouped"]
    bi, force = resolve_force_and_bi(m_cfg, arch_major=12)

    decode_m_gate = cfg.moe_decode_gate if cfg.moe_decode_gate >= 0 else int(m_cfg["decode_m_gate"])
    group_order = cfg.moe_group_order if cfg.moe_group_order >= 0 else int(m_cfg["group_order"])
    group_block = cfg.moe_group_block if cfg.moe_group_block > 0 else int(m_cfg["group_block"])
    pdl = 1 if (cfg.pdl_enabled and int(m_cfg.get("pdl_enabled", 1)) != 0) else 0
    # D2' (T5, REVERT_NOTES.md): inside fso's own MoE layer chains (gemm/mxfp8.py opens routing_prewait_ok()) the
    # kernel's pdl == 2 branch reads masked_m / blk0 and prefetches expert weights before griddepcontrol.wait. Valid
    # only because there the routing kernel is never the direct predecessor and the gather kernel right after it waits
    # before releasing anything (see _ops/moe/prewait.py). Raw grouped entries keep pdl == 1.
    if pdl == 1 and routing_prewait_active():
        pdl = 2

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
            route = "mid32x64" if (tn > 0 and tn <= 64) else "mid32"
        elif tm <= 64:
            route = "pf64x256" if tn >= 256 else "pf64"
        else:
            route = "prefill"
    elif decode_m_gate > 0 and ((m_cap <= decode_m_gate) or (expected_m <= decode_m_gate)):
        route = "decode"
    elif decode_m_gate > 0 and (expected_m <= max(128, decode_m_gate * 2)):
        route = "pf64"
    elif decode_m_gate > 0 and (expected_m <= max(256, decode_m_gate * 4)):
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
    # R4-S2: preserve force_route / batch_invariant precedence over decode-wide promotion.
    m_cfg = get_tuning_table(12)["families"]["moe_grouped"]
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


class MoESM120(CompactRoutingMixin, MoEBase):
    """Blackwell sm_120 / sm_121 MoE backend."""

    arch_sfx: ClassVar[str] = "sm120"

    # ------------------------------------------------------------------
    # Host queries
    # ------------------------------------------------------------------

    def swiglu_available(self, n_w: int, k: int) -> bool:
        if not get_config().fc1_fused:
            return False
        return (n_w % 2 == 0) and ((n_w // 2) % 128 == 0) and (k % 128 == 0)

    # ------------------------------------------------------------------
    # Glue paths (compact routing + combine)
    # ------------------------------------------------------------------

    def _topk_reg_suffix(self, num_experts: int) -> str:
        return "_reg256" if num_experts <= 256 else ""

    def _compact_sched_len(self, num_groups: int, num_blocks: int, with_tiles: bool) -> int:
        return 2

    def _compact_kernel_name(self, pairs: int, num_groups: int, forced_path: str) -> str:
        use_cluster = forced_path.startswith("cluster") or (forced_path == "" and pairs > 8192)
        use_cta256 = (
            (not use_cluster)
            and (num_groups <= 256)
            and (pairs <= 1024)
            and (forced_path == "" or forced_path == "cta")
        )
        if use_cluster:
            return "moe_build_routing_compact_cluster_sm120"
        if use_cta256:
            return "moe_build_routing_compact_cta256_sm120"
        return "moe_build_routing_compact_sm120"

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
    ) -> tuple[torch.Tensor, ...]:
        return self._run_build_routing_compact(
            topk_ids, num_groups, num_blocks, with_slots, with_row_map,
            topk_w, problem_shapes_nk, ptr_bases, ptr_strides, with_tiles,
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
        use_small = total_items <= 256 * 128
        dn_i64 = dn.view(-1).view(torch.int64)
        out_i64 = out.view(-1).view(torch.int64)
        bias_i64 = bias.view(-1).view(torch.int64) if has_bias else out_i64
        if use_small:
            grid_x = _ceil_div(total_items, 128)
            kname = "moe_combine_small_sm120"
        else:
            grid_x = _ceil_div(total_items, 256)
            kname = "moe_combine_sm120"
        self._kernel(kname)(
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
            pdl,
        )

    # ------------------------------------------------------------------
    # Grouped MXFP8 Launchers (bf16, SwiGLU, combine)
    # ------------------------------------------------------------------

    def _launch_grouped_bf16(
        self,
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
        cfg = get_config()
        route = _pick_decode_wide(route, m_cap, N, max_active_groups, sm_count, is_swiglu=False)
        if cfg.force_tile is None:
            m_cfg = get_tuning_table(12)["families"]["moe_grouped"]
            bi, force = resolve_force_and_bi(m_cfg, arch_major=12)
            if bi == 0 and force == -1:
                if route == "prefill" and (N % 256 == 0):
                    route = "pf64x256"
                elif not is_compact and K > 512:
                    g_gate = cfg.moe_decode_gate if cfg.moe_decode_gate >= 0 else int(m_cfg["decode_m_gate"])
                    if g_gate > 0:
                        if (g_gate // 4) < expected_m <= ((g_gate * 3) // 4):
                            route = "mid32x64"
                        elif ((g_gate * 3) // 4) < expected_m <= ((g_gate * 3) // 2):
                            route = "pf64"
                        elif ((g_gate * 3) // 2) < expected_m <= (g_gate * 3):
                            route = "mid32x64"
        if route == "pf64x256" and (N % 256 != 0):
            route = "pf64"
        w_is_fp4 = w.dtype == torch.uint8
        if w_is_fp4 and route in ("mid32", "mid32x64"):
            route = "pf64"
        wk = (K // 2) if w_is_fp4 else K
        w_3d = w.view(G, N, wk).view(torch.uint8)
        spec = (_BF16_3D_FP4_ROUTES if w_is_fp4 else _BF16_3D_ROUTES).get(route)
        with device_guard(a.device):
            if spec is not None:
                kern_name, bm, bn, cps = spec
                grid_x = _grouped_grid_x(G, m_cap, N, max_active_groups, bm, bn, sm_count, cps)
                a_3d = a.view(1, act_rows, K) if is_compact else a.view(G, m_cap, K)
                blk0_arg = blk0.reshape(-1) if is_compact else masked_m.reshape(-1)
                self._kernel(kern_name)(
                    a_3d.view(torch.uint8),
                    w_3d,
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
                    self._kernel("moe_grouped_compact_bf16_sm120_fp4" if w_is_fp4 else "moe_grouped_compact_bf16_sm120")(
                        a.view(act_rows, K).view(torch.uint8),
                        w_3d,
                        sa.view(-1).view(torch.uint32),
                        sw.view(-1).view(torch.uint32),
                        masked_m.reshape(-1),
                        blk0.reshape(-1),
                        out.view(-1).view(torch.uint32),
                        G, m_cap, act_rows, N, K,
                        perm_stride, group_block, grid_x, pdl,
                    )
                else:
                    self._kernel("moe_grouped_masked_bf16_sm120_fp4" if w_is_fp4 else "moe_grouped_masked_bf16_sm120")(
                        a.view(G, m_cap, K).view(torch.uint8),
                        w_3d,
                        sa.view(-1).view(torch.uint32),
                        sw.view(-1).view(torch.uint32),
                        masked_m.reshape(-1),
                        out.view(-1).view(torch.uint32),
                        G, m_cap, N, K,
                        perm_stride, group_block, grid_x, pdl,
                    )

    def _launch_grouped_swiglu(
        self,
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
        w_is_fp4 = w.dtype == torch.uint8
        if w_is_fp4 and route in ("mid32", "mid32x64"):
            route = "pf64"
        wk = (K // 2) if w_is_fp4 else K
        w_3d = w.view(G, N, wk).view(torch.uint8)
        spec = (_SWIGLU_3D_FP4_ROUTES if w_is_fp4 else _SWIGLU_3D_ROUTES).get(route)
        with device_guard(a.device):
            if spec is not None:
                kern_name, bm, bn, cps = spec
                grid_x = _grouped_grid_x(G, m_cap, N, max_active_groups, bm, bn, sm_count, cps)
                a_3d = a.view(1, act_rows, K) if is_compact else a.view(G, m_cap, K)
                blk0_arg = blk0.reshape(-1) if is_compact else masked_m.reshape(-1)
                self._kernel(kern_name)(
                    a_3d.view(torch.uint8),
                    w_3d,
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
                    self._kernel("moe_grouped_compact_swiglu_sm120_fp4" if w_is_fp4 else "moe_grouped_compact_swiglu_sm120")(
                        a.view(act_rows, K).view(torch.uint8),
                        w_3d,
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
                    self._kernel("moe_grouped_masked_swiglu_sm120_fp4" if w_is_fp4 else "moe_grouped_masked_swiglu_sm120")(
                        a.view(G, m_cap, K).view(torch.uint8),
                        w_3d,
                        sa.view(-1).view(torch.uint32),
                        sw.view(-1).view(torch.uint32),
                        masked_m.reshape(-1),
                        dq.view(-1).view(torch.uint32),
                        sd.view(-1).view(torch.uint8),
                        G, m_cap, N, K,
                        perm_stride, group_block, grid_x, pdl,
                    )

    def _launch_grouped_combine(
        self,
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
        if w.dtype == torch.uint8:
            raise ValueError("MXFP4 FC2 requires ordered route reduction after BF16 output")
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
                self._kernel(kern_name)(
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
                    self._kernel("moe_grouped_compact_combine_sm120")(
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
                    self._kernel("moe_grouped_masked_combine_sm120")(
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

    # ------------------------------------------------------------------
    # Grouped MXFP8 Ops
    # ------------------------------------------------------------------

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
        y = torch.empty((G, m_cap, N), dtype=torch.bfloat16, device=a_fp8.device)
        if m_cap == 0 or N == 0:
            return y
        if K == 0:
            y.zero_()
            return y

        self._launch_grouped_bf16(
            a_fp8, w_fp8, sa_int32, sw_int32, masked_m, None, y,
            G, m_cap, m_cap, N, K, int(expected_m), int(max_active_groups), self.ctx.sm_count, 0,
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
        if _given(slot_to_expert):
            raise RuntimeError(f"{op}: the sm_120/121 grouped path has no slot-bound route")
        if _given(problem_shapes):
            raise RuntimeError(f"{op}: the sm_120/121 grouped path has no pointer-array route")

        inter = N // 2
        if N % 2 != 0 or inter % 128 != 0:
            raise RuntimeError(
                f"{op}: w13_fp8.size(1) must be 2*I with I a multiple of 128, got N={N}"
            )

        h = torch.empty((G, m_cap, inter), dtype=torch.float8_e4m3fn, device=a_fp8.device)
        sh = torch.empty((G, inter // 128, m_cap), dtype=torch.int32, device=a_fp8.device)
        if m_cap == 0 or N == 0:
            return h, sh
        if K == 0:
            h.zero_()
            sh.fill_(0x55555555)
            return h, sh

        self._launch_grouped_swiglu(
            a_fp8, w13_fp8, sa_int32, sw13_int32, masked_m, None, h, sh,
            G, m_cap, m_cap, N, K, int(expected_m), int(max_active_groups), self.ctx.sm_count, 0,
        )
        return h, sh

    def linear_mxfp8_grouped_masked_combine(
        self,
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
        G, m_cap, N, K, _ = _validate_masked_common(
            op, a_fp8, w2_fp8, sa_int32, sw2_int32, masked_m, expected_m, max_active_groups,
            "w2_fp8", "sw2_int32", ctx=self.ctx,
        )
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

        if m_cap == 0 or int(out.shape[0]) == 0 or N == 0 or K == 0:
            return out

        self._launch_grouped_combine(
            a_fp8, w2_fp8, sa_int32, sw2_int32, masked_m, None, row_map, weight_of_slot, out,
            G, m_cap, m_cap, N, K, int(expected_m), int(max_active_groups), self.ctx.sm_count, 0,
        )
        return out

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
    ) -> None:
        op = "linear_mxfp8_grouped_compact"
        R, G, N, K = self._validate_compact_bf16(
            op, a, b, sa, sb, masked_m, blk0, m_cap, expected_m, max_active_groups, d
        )
        _refuse_sm100_compact_extras(op, slot_to_expert, problem_shapes, ptr_arrays, slot_sched, slot_tiles)
        require_tma_store_aligned(d, op, "d")
        if N == 0:
            return
        if K == 0:
            d.zero_()
            return

        self._launch_grouped_bf16(
            a, b, sa, sb, masked_m, blk0, d,
            G, int(m_cap), R, N, K, int(expected_m), int(max_active_groups), self.ctx.sm_count, 1,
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
    ) -> None:
        op = "linear_mxfp8_grouped_compact_swiglu"
        R, G, N, K, _inter = self._validate_compact_swiglu(
            op, a, b, sa, sb, masked_m, blk0, m_cap, expected_m, max_active_groups, dq, sd
        )
        _refuse_sm100_compact_extras(op, slot_to_expert, problem_shapes, ptr_arrays, slot_sched, slot_tiles)
        require_tma_store_aligned(dq, op, "dq")
        if N == 0:
            return
        if K == 0:
            dq.zero_()
            sd.fill_(0x55555555)
            return

        self._launch_grouped_swiglu(
            a, b, sa, sb, masked_m, blk0, dq, sd,
            G, int(m_cap), R, N, K, int(expected_m), int(max_active_groups), self.ctx.sm_count, 1,
        )

    def linear_mxfp8_grouped_compact_combine(
        self,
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
        R, G, N, K, _ = _validate_compact_common(
            op, a, b, sa, sb, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups),
            ctx=self.ctx,
        )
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

        if int(out.shape[0]) == 0 or N == 0 or K == 0:
            return

        self._launch_grouped_combine(
            a, b, sa, sb, masked_m, blk0, row_map, weight_of_slot, out,
            G, int(m_cap), R, N, K, int(expected_m), int(max_active_groups), self.ctx.sm_count, 1,
        )
