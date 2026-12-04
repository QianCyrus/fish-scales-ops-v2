"""Base class, shared validation, glue scaffolding, and ArchDispatcher for MoE ops.

Zero CUDA calls happen at import or class-definition time (Gate 3 clean-import safe).
"""
from __future__ import annotations

import math
import re
from typing import ClassVar

import torch

from ..._core.config import get_config
from ..._core.device_ctx import ArchDispatcher, DeviceContext, device_guard
from ..._core.loader import get_kernel, get_tuning_table
from .._align import require_bf16_vector_aligned, require_out_aligned, require_tma_aligned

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


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _given(t: torch.Tensor | None) -> bool:
    return t is not None and t.numel() > 0


def _byte_ranges_overlap(p: int, pn: int, q: int, qn: int) -> bool:
    return pn > 0 and qn > 0 and (p < q + qn) and (q < p + pn)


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
    ctx: DeviceContext | None = None,
):
    if ctx is None:
        from ..._core.device_ctx import get_device_ctx

        ctx = get_device_ctx(a_fp8.device)
    if ctx.sm_major not in (10, 12):
        raise NotImplementedError(f"{op}: requires sm_100/sm_103 or sm_120/sm_121, got {ctx.arch_label}")
    if not (a_fp8.is_cuda and w_fp8.is_cuda):
        raise RuntimeError(f"{op}: a/w must be on CUDA")
    w_is_fp4 = (ctx.sm_major == 10) and (w_fp8.dtype == torch.uint8)
    if a_fp8.dtype != torch.float8_e4m3fn or (w_fp8.dtype != torch.float8_e4m3fn and not w_is_fp4):
        raise RuntimeError(f"{op}: a_fp8 must be float8_e4m3fn and {w_name} float8_e4m3fn (or packed uint8 MXFP4 on sm_100)")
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
    want_wk = (K // 2) if w_is_fp4 else K
    if int(w_fp8.shape[0]) != G or int(w_fp8.shape[2]) != want_wk:
        raise RuntimeError(f"{op}: {w_name} must match a_fp8 G={G}, K_stored={want_wk}")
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
    ctx: DeviceContext | None = None,
):
    if ctx is None:
        from ..._core.device_ctx import get_device_ctx

        ctx = get_device_ctx(a.device)
    if ctx.sm_major not in (10, 12):
        raise NotImplementedError(f"{op}: requires sm_100/sm_103 or sm_120/sm_121, got {ctx.arch_label}")
    if not (a.is_cuda and b.is_cuda):
        raise RuntimeError(f"{op}: a and {b_name} must be CUDA tensors")
    b_is_fp4 = (ctx.sm_major == 10) and (b.dtype == torch.uint8)
    if a.dtype != torch.float8_e4m3fn or (b.dtype != torch.float8_e4m3fn and not b_is_fp4):
        raise RuntimeError(f"{op}: a must be float8_e4m3fn and {b_name} float8_e4m3fn (or packed uint8 MXFP4 on sm_100)")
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
    want_bk = (K // 2) if b_is_fp4 else K
    if int(b.shape[2]) != want_bk:
        raise RuntimeError(f"{op}: {b_name} [G, N, K_stored] must have K_stored = {want_bk}, got {tuple(b.shape)}")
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


class MoEBase:
    """Shared MoE validation, routing/combine scaffolding, and arch backend contract."""

    arch_sfx: ClassVar[str] = ""

    def __init__(self, ctx: DeviceContext) -> None:
        self.ctx = ctx

    def _kernel(self, name: str):
        return get_kernel(name, self.ctx.sm_major)

    def _pdl_flag(self) -> int:
        return _moe_pdl_flag(self.ctx.sm_major)

    # ------------------------------------------------------------------
    # Host queries (overridden by Blackwell / SM100 subclasses)
    # ------------------------------------------------------------------

    def swiglu_available(self, n_w: int, k: int) -> bool:
        return False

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
        return False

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
        return False

    # ------------------------------------------------------------------
    # Common glue ops (shared across sm_90, sm_100, sm_120)
    # ------------------------------------------------------------------

    def _topk_reg_suffix(self, num_experts: int) -> str:
        return ""

    def topk_from_logits(
        self,
        logits: torch.Tensor,
        topk: int,
        renormalize: bool = True,
        with_shared_gate: bool = False,
        num_token_non_padded: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        grid_cap = max(1, self.ctx.sm_count) * 24
        grid_x = min(ctas_needed, grid_cap)
        pdl = self._pdl_flag()
        sfx = self.arch_sfx
        reg_sfx = self._topk_reg_suffix(E)

        with device_guard(dev):
            if logits.dtype == torch.float32:
                self._kernel(f"moe_topk_from_logits_f32{reg_sfx}_{sfx}")(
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
                self._kernel(f"moe_topk_from_logits_u16{reg_sfx}_{sfx}")(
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

    def build_routing(
        self,
        topk_ids: torch.Tensor,
        num_groups: int,
        m_cap: int,
        with_slots: bool = False,
        problem_shapes_nk=(),
        topk_w: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        pdl = self._pdl_flag()
        sfx = self.arch_sfx

        with device_guard(dev):
            if _moe_multi_routing_enabled() and n_pairs >= _ROUTING_MULTI_MIN_PAIRS:
                g_scratch = torch.zeros((num_groups + 1,), dtype=torch.int32, device=dev)
                blocks = max(1, min(_ROUTING_MULTI_MAX_CTAS, _ceil_div(n_pairs, _ROUTING_MULTI_PAIRS_PER_CTA)))
                self._kernel(f"moe_build_routing_multi_{sfx}")(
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
                self._kernel(f"moe_build_routing_{sfx}")(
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

    def _compact_sched_len(self, num_groups: int, num_blocks: int, with_tiles: bool) -> int:
        raise NotImplementedError(
            f"fish_scales_ops::moe_build_routing_compact: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}"
        )

    def _compact_kernel_name(self, pairs: int, num_groups: int, forced_path: str) -> str:
        raise NotImplementedError(
            f"fish_scales_ops::moe_build_routing_compact: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}"
        )

    def _run_build_routing_compact(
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
        sched_len = self._compact_sched_len(G, num_blocks, with_tiles) if with_slots else 0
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
        pdl = self._pdl_flag()

        forced_path = get_config().routing_compact_path or ""
        can_small = (pairs <= 128) and (G <= 256) and (not want_ptrs) and (not with_tiles)
        use_small = can_small and (forced_path == "" or forced_path == "small")

        with device_guard(dev):
            if use_small:
                self._kernel(f"moe_build_routing_compact_small_{self.arch_sfx}")(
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
                kern_name = self._compact_kernel_name(pairs, G, forced_path)
                self._kernel(kern_name)(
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
        raise NotImplementedError(
            f"fish_scales_ops::moe_build_routing_compact: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}"
        )

    def _launch_build_sorted(
        self,
        ids_arg: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        fts_arg: torch.Tensor,
        num_padded_dev: torch.Tensor,
        R: int,
        num_groups: int,
        bm: int,
        p_max: int,
        pdl: int,
    ) -> None:
        self._kernel(f"moe_build_sorted_{self.arch_sfx}")(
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

    def build_sorted(
        self,
        topk_ids: torch.Tensor,
        num_groups: int,
        block_m: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        pdl = self._pdl_flag()
        with device_guard(dev):
            self._launch_build_sorted(
                ids_arg, sorted_expert_ids, fts_arg, num_padded_dev, R, int(num_groups), bm, p_max, pdl
            )
        return sorted_expert_ids, flat_to_sorted, num_padded_dev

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
        raise NotImplementedError(
            f"moe_combine: unsupported architecture {self.ctx.arch_label}"
        )

    def run_combine(
        self,
        dn: torch.Tensor,
        slot_of_flat: torch.Tensor,
        topk_w: torch.Tensor,
        bias: torch.Tensor | None,
        bias_scale: torch.Tensor | None,
        out_opt: torch.Tensor | None,
        op_name: str,
    ) -> torch.Tensor:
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
            # R4-S3: reject overlapping out and dn storage (cross-row read/write race).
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
        pdl = self._pdl_flag()
        bscale_arg = bias_scale.reshape(-1) if has_bias_scale else topk_w.reshape(-1)
        with device_guard(dev):
            self._launch_combine(
                dn, slot_of_flat, topk_w, out, bias, bscale_arg,
                M, topk, H, total_items, has_bias, has_bias_scale, pdl,
            )
        return out

    # ------------------------------------------------------------------
    # Shared Blackwell MXFP8 validation helpers
    # ------------------------------------------------------------------

    def _validate_masked_extras(
        self,
        op: str,
        G: int,
        slot_to_expert: torch.Tensor | None,
        problem_shapes: torch.Tensor | None,
    ) -> None:
        if _given(slot_to_expert):
            if not (
                slot_to_expert.is_cuda and slot_to_expert.dtype == torch.int32
                and slot_to_expert.is_contiguous() and slot_to_expert.numel() == G
            ):
                raise RuntimeError(f"{op}: slot_to_expert must be contiguous CUDA int32 [G]")
        if _given(problem_shapes):
            if not (
                problem_shapes.is_cuda and problem_shapes.dtype == torch.int32
                and problem_shapes.is_contiguous() and tuple(problem_shapes.shape) == (G, 3)
            ):
                raise RuntimeError(f"{op}: problem_shapes must be contiguous CUDA int32 [G, 3]")

    def _validate_compact_bf16(
        self,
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
        d: torch.Tensor,
    ) -> tuple[int, int, int, int]:
        R, G, N, K, _ = _validate_compact_common(
            op, a, b, sa, sb, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups),
            ctx=self.ctx,
        )
        if not (d.is_cuda and d.dtype == torch.bfloat16 and d.is_contiguous()):
            raise RuntimeError(f"{op}: d must be a contiguous CUDA bf16 tensor")
        if d.numel() != R * N or int(d.shape[-1]) != N:
            raise RuntimeError(f"{op}: d must be [R, N] = [{R}, {N}], got {tuple(d.shape)}")
        if d.device != a.device:
            raise RuntimeError(f"{op}: d must be on {a.device}")
        return R, G, N, K

    def _validate_compact_swiglu(
        self,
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
        dq: torch.Tensor,
        sd: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        R, G, N, K, _ = _validate_compact_common(
            op, a, b, sa, sb, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups),
            ctx=self.ctx,
        )
        inter = N // 2
        if N % 2 != 0 or inter % 128 != 0:
            raise RuntimeError(f"{op}: b must be [G, 2*I, K] with I a multiple of 128, got N = {N}")
        if not (dq.is_cuda and dq.dtype == torch.float8_e4m3fn and dq.is_contiguous()):
            raise RuntimeError(f"{op}: dq must be a contiguous CUDA float8_e4m3fn tensor")
        if dq.numel() != R * inter or int(dq.shape[-1]) != inter:
            raise RuntimeError(f"{op}: dq must be [R, I] = [{R}, {inter}], got {tuple(dq.shape)}")
        if not (sd.is_cuda and sd.dtype == torch.int32 and sd.is_contiguous() and sd.numel() == R * (inter // 128)):
            raise RuntimeError(
                f"{op}: sd must be contiguous CUDA int32 holding R * (I/128) words, got {sd.dtype} {tuple(sd.shape)}"
            )
        if dq.device != a.device or sd.device != a.device:
            raise RuntimeError(f"{op}: dq and sd must be on {a.device}")
        return R, G, N, K, inter

    # ------------------------------------------------------------------
    # Default refusal stubs for arch-specific GEMM ops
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
        raise NotImplementedError(
            f"fish_scales_ops::linear_mxfp8_grouped_masked: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}"
        )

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
        raise NotImplementedError(
            f"fish_scales_ops::linear_mxfp8_grouped_masked_swiglu: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}"
        )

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
        raise NotImplementedError(
            f"fish_scales_ops::linear_mxfp8_grouped_masked_combine: requires sm_120/sm_121, got {self.ctx.arch_label}"
        )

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
        raise NotImplementedError(
            f"linear_mxfp8_grouped_compact: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}"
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
        raise NotImplementedError(
            f"linear_mxfp8_grouped_compact_swiglu: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}"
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
        raise NotImplementedError(
            f"linear_mxfp8_grouped_compact_combine: requires sm_120/sm_121, got {self.ctx.arch_label}"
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
        raise NotImplementedError(
            f"linear_mxfp8_grouped_compact_fc1_fc2 is sm_100/sm_103 only, got {self.ctx.arch_label}"
        )

    def linear_fp8_grouped_masked(self, a_fp8, w_fp8, sa, sw, masked_m, expected_m: int):
        raise NotImplementedError(
            f"linear_fp8_grouped_masked is the sm_90 (H200) grouped path, got {self.ctx.arch_label}"
        )

    def linear_fp8_grouped_contiguous(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m: int, expected_m: int, out=None):
        raise NotImplementedError(
            f"linear_fp8_grouped_contiguous is the sm_90 (H200) grouped path, got {self.ctx.arch_label}"
        )

    def linear_fp8_grouped_contiguous_2wg(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m: int, expected_m: int):
        raise NotImplementedError(
            f"linear_fp8_grouped_contiguous_2wg is the sm_90 (H200) grouped path, got {self.ctx.arch_label}"
        )

    def linear_fp8_grouped_contiguous_swapab(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n: int, expected_m: int, out=None):
        raise NotImplementedError(
            f"linear_fp8_grouped_contiguous_swapab is the sm_90 (H200) grouped path, got {self.ctx.arch_label}"
        )

    def linear_fp8_grouped_contiguous_swapab_pair(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n: int, expected_m: int):
        raise NotImplementedError(
            f"linear_fp8_grouped_contiguous_swapab_pair is the sm_90 (H200) grouped path, got {self.ctx.arch_label}"
        )

    def linear_fp8_grouped_contiguous_swapab_swiglu(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n: int, expected_m: int):
        raise NotImplementedError(
            f"linear_fp8_grouped_contiguous_swapab_swiglu is the sm_90 (H200) grouped path, got {self.ctx.arch_label}"
        )

    def linear_fp8_grouped_contiguous_swiglu(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m: int, expected_m: int):
        raise NotImplementedError(
            f"linear_fp8_grouped_contiguous_swiglu is the sm_90 (H200) grouped path, got {self.ctx.arch_label}"
        )


def build_moe_dispatcher() -> ArchDispatcher:
    from .sm100 import MoESM100
    from .sm120 import MoESM120
    from .sm90 import MoESM90

    return ArchDispatcher("moe", {9: MoESM90, 10: MoESM100, 12: MoESM120})
