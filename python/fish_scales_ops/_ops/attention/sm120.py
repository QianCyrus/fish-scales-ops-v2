"""SM120 (RTX 5090 / sm_120a) MXFP8 attention AOT kernel launchers."""
from __future__ import annotations

import math
import os
from typing import Any, Callable, Optional

import torch

from ..._core.config import get_config
from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.loader import get_kernel, get_tuning_table
from ..._core.plan import LaunchPlan, cached_planner
from ..._core.routing import resolve_force_and_bi
from .base import _SUPPORTED_D, DecodeBase, PagedPrefillBase, PrefillBase
from .capabilities import decode_dynamic_split_workspace_spec, decode_paged_workspace_spec

_RAW_STREAM_FN = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _get_raw_stream(dev_idx: int) -> int:
    if _RAW_STREAM_FN is not None:
        return int(_RAW_STREAM_FN(dev_idx))
    return int(torch.cuda.current_stream(dev_idx).cuda_stream)


def _attn_tuning_flags() -> tuple[int, bool]:
    """Return `(prefill_tile_order, tuned_pdl_enabled)` from sm_120 tuning table."""
    attn_cfg = get_tuning_table(12)["families"]["attention"]
    tile_order = int(attn_cfg.get("prefill_tile_order", 0))
    tuned_pdl = int(attn_cfg.get("pdl_enabled", 1)) != 0
    return tile_order, tuned_pdl


_PREFILL_CTAS_PER_SM: dict[int, int] = {32: 2, 64: 2, 128: 2, 256: 1}


class PrefillSM120(PrefillBase):
    """SM120 AOT contiguous MXFP8 attention prefill."""

    __slots__ = ("_tile_order", "_tuned_pdl", "_dev_idx", "_fns")

    def __init__(self, ctx: DeviceContext) -> None:
        super().__init__(ctx)
        self._tile_order, self._tuned_pdl = _attn_tuning_flags()
        self._dev_idx = int(ctx.device_index)
        self._fns: dict[int, Callable[..., Any]] = {}

    @property
    def _pdl(self) -> int:
        return 1 if (self._tuned_pdl and get_config().pdl_enabled) else 0

    def _get_fn(self, D: int) -> Callable[..., Any]:
        fn = self._fns.get(D)
        if fn is None:
            fn = get_kernel(f"mxfp8_attn_fwd_d{D}_sm120", 12)
            self._fns[D] = fn
        return fn

    def _launch(
        self,
        q_c: torch.Tensor,
        qs_c: torch.Tensor,
        k_c: torch.Tensor,
        ks_c: torch.Tensor,
        v_c: torch.Tensor,
        vs_c: torch.Tensor,
        o: torch.Tensor,
        B: int,
        H_q: int,
        H_kv: int,
        Sq: int,
        Sk: int,
        scale_log2: float,
        causal_i: int,
        total_work: int,
        D: int,
        dev: torch.device,
    ) -> None:
        fn = self._get_fn(D)
        grid_x = min(total_work, self.sm_count * _PREFILL_CTAS_PER_SM.get(D, 2))
        dev_idx = self._dev_idx if self._dev_idx >= 0 else (
            dev.index if dev.index is not None else torch.cuda.current_device()
        )
        q_v = q_c.view(-1).view(torch.uint32)
        qs_v = qs_c.view(-1)
        k_v = k_c.view(torch.uint8).view(-1)
        ks_v = ks_c.view(-1)
        v_v = v_c.view(torch.uint8).view(-1)
        vs_v = vs_c.view(-1)
        o_v = o.view(-1).view(torch.uint32)
        if torch.cuda.current_device() != dev_idx:
            with device_guard(dev):
                fn(
                    q_v,
                    qs_v,
                    k_v,
                    ks_v,
                    v_v,
                    vs_v,
                    o_v,
                    B,
                    H_q,
                    H_kv,
                    Sq,
                    Sk,
                    scale_log2,
                    causal_i,
                    total_work,
                    grid_x,
                    self._tile_order,
                    self._pdl,
                )
        else:
            fn(
                q_v,
                qs_v,
                k_v,
                ks_v,
                v_v,
                vs_v,
                o_v,
                B,
                H_q,
                H_kv,
                Sq,
                Sk,
                scale_log2,
                causal_i,
                total_work,
                grid_x,
                self._tile_order,
                self._pdl,
            )


class PagedPrefillSM120(PagedPrefillBase):
    """SM120 AOT paged-KV ragged MXFP8 attention prefill."""

    __slots__ = ("_tuned_pdl", "_dev_idx", "_max_grid", "_fns")

    def __init__(self, ctx: DeviceContext) -> None:
        super().__init__(ctx)
        _, self._tuned_pdl = _attn_tuning_flags()
        self._dev_idx = int(ctx.device_index)
        self._max_grid = int(self.sm_count * 2)
        self._fns: dict[int, Callable[..., Any]] = {}

    @property
    def _pdl(self) -> int:
        return 1 if (self._tuned_pdl and get_config().pdl_enabled) else 0

    def _get_fn(self, D: int) -> Callable[..., Any]:
        fn = self._fns.get(D)
        if fn is None:
            fn = get_kernel(f"mxfp8_attn_paged_d{D}_sm120", 12)
            self._fns[D] = fn
        return fn

    def _launch(
        self,
        q_ptr: int,
        qs_ptr: int,
        k_ptr: int,
        ks_ptr: int,
        v_ptr: int,
        vs_ptr: int,
        qo_ptr: int,
        kv_idx_ptr: int,
        kv_ind_ptr: int,
        kv_last_ptr: int,
        wu_ptr: int,
        o_ptr: int,
        num_pages: int,
        tw: int,
        H_q: int,
        H_kv: int,
        page_size: int,
        causal_i: int,
        scale_log2: float,
        D: int,
        dev: torch.device,
    ) -> None:
        fn = self._get_fn(D)
        grid_x = min(tw, self.sm_count * 2)
        dev_idx = self._dev_idx if self._dev_idx >= 0 else (
            dev.index if dev.index is not None else torch.cuda.current_device()
        )
        stream_handle = _get_raw_stream(dev_idx)
        if torch.cuda.current_device() != dev_idx:
            with device_guard(dev):
                fn(
                    q_ptr,
                    qs_ptr,
                    k_ptr,
                    ks_ptr,
                    v_ptr,
                    vs_ptr,
                    qo_ptr,
                    kv_idx_ptr,
                    kv_ind_ptr,
                    kv_last_ptr,
                    wu_ptr,
                    o_ptr,
                    num_pages,
                    tw,
                    H_q,
                    H_kv,
                    page_size,
                    causal_i,
                    scale_log2,
                    grid_x,
                    self._pdl,
                    stream_handle,
                )
        else:
            fn(
                q_ptr,
                qs_ptr,
                k_ptr,
                ks_ptr,
                v_ptr,
                vs_ptr,
                qo_ptr,
                kv_idx_ptr,
                kv_ind_ptr,
                kv_last_ptr,
                wu_ptr,
                o_ptr,
                num_pages,
                tw,
                H_q,
                H_kv,
                page_size,
                causal_i,
                scale_log2,
                grid_x,
                self._pdl,
                stream_handle,
            )



@cached_planner(maxsize=4096)
def _plan_sm120_decode_paged_cached(
    B: int,
    H_q: int,
    H_kv: int,
    D: int,
    max_blocks: Optional[int],
    kv_split_k: Optional[int],
    page_size: int,
    dynamic_split: bool,
    max_ctas: Optional[int],
    sm_count: int,
    sm_minor: int,
    target_waves: int,
    bi: int,
    force: int,
    pdl: int,
) -> LaunchPlan:
    """Pure scalar-keyed cached SM120 paged-decode LaunchPlan (static & dynamic split-K)."""
    if D not in _SUPPORTED_D:
        raise NotImplementedError(f"mxfp8_decode_paged: unsupported head_dim={D}")
    if H_kv <= 0 or (H_q % H_kv) != 0:
        raise ValueError(f"mxfp8_decode_paged: H_q ({H_q}) must be a positive multiple of H_kv ({H_kv})")
    gqa_group = H_q // H_kv
    if gqa_group > 64:
        raise NotImplementedError(f"gqa_group={gqa_group} > 64 exceeds kernel M-row capacity (kBr=64)")

    sm = max(1, sm_count)
    q_groups = (gqa_group + 15) >> 4
    h_wu = H_kv * q_groups
    arch = "sm_121a" if sm_minor >= 1 else "sm_120a"

    if dynamic_split:
        if B < 0 or B > 65535:
            raise ValueError(f"B={B} must be in [0, 65535]")
        min_ctas = max(1, B * h_wu) if B > 0 else 1
        if max_ctas is None:
            grid_cap = max(min_ctas, 2 * sm)
        else:
            grid_cap = int(max_ctas)
            if B > 0 and grid_cap < min_ctas:
                raise ValueError(
                    f"max_ctas={grid_cap} must be >= B * H_kv * ceil(GQA/16) = {min_ctas}"
                )
        partial_stride = max(1, grid_cap // max(1, h_wu))
        ws = decode_dynamic_split_workspace_spec(B, H_q, H_kv, D, grid_cap)
        return LaunchPlan(
            arch=arch,
            op_family="sm120.attention.decode_paged_dynamic",
            kernel_id=f"mxfp8_decode_paged_dyn_d{D}_sm120",
            grid=(grid_cap, 1, 1),
            cluster=(1, 1, 1),
            tile=(64, 32, D),
            split_k=partial_stride,
            input_layout="mxfp8_paged_kv",
            output_layout="bf16_bhd",
            workspace=ws,
            pdl=bool(pdl),
            weights_ready=True,
            epilogue="identity",
            extra=(
                ("planner_kernel", "mxfp8_decode_plan_splits_sm120"),
                ("max_ctas", grid_cap),
                ("partial_stride", partial_stride),
                ("force_unsplit", 1 if bi != 0 else 0),
                ("page_size", int(page_size)),
                ("gqa_group", gqa_group),
            ),
        )

    if kv_split_k is not None:
        ns = int(kv_split_k)
        if ns < 1:
            raise ValueError(f"kv_split_k must be >= 1, got {ns}")
    elif bi != 0:
        ns = 1
    elif force >= 1:
        ns = int(force)
    else:
        work_units = max(B * h_wu, 1)
        if work_units * 4 >= sm * 3:
            ns = 1
        else:
            target = max(max(1, target_waves) * sm // work_units, 1)
            is_d256 = D == 256
            s_cap = 32 if D >= 128 else 64
            if max_blocks is not None and max_blocks > 0:
                mb = int(max_blocks)
                k_factor = 4 if is_d256 else 8
                s_red = max(1, math.isqrt(k_factor * mb))
                s_cap = min(s_cap, mb, s_red)
            elif is_d256:
                s_cap = 16
            target = min(target, s_cap)
            ns = 1
            while ns * 2 <= target:
                ns *= 2

    grid_x = max(1, B * h_wu)
    ws = decode_paged_workspace_spec(B, H_q, D, ns)
    return LaunchPlan(
        arch=arch,
        op_family="sm120.attention.decode_paged",
        kernel_id=f"mxfp8_decode_paged_d{D}_sm120",
        grid=(grid_x, ns, 1),
        cluster=(1, 1, 1),
        tile=(64, 32, D),
        split_k=ns,
        input_layout="mxfp8_paged_kv",
        output_layout="bf16_bhd",
        workspace=ws,
        pdl=bool(pdl),
        weights_ready=True,
        epilogue="identity",
        extra=(
            ("has_sync", 2 if ns > 1 else 0),
            ("target_counter", ns if ns > 1 else 1),
            ("page_size", int(page_size)),
            ("gqa_group", gqa_group),
        ),
    )


def plan_sm120_decode_paged(
    B: int,
    H_q: int,
    H_kv: int,
    D: int,
    *,
    ctx: DeviceContext,
    max_blocks: Optional[int] = None,
    kv_split_k: Optional[int] = None,
    page_size: int = 32,
    dynamic_split: bool = False,
    max_ctas: Optional[int] = None,
) -> LaunchPlan:
    """Return the cached SM120 paged-decode LaunchPlan including honest split-K workspace bytes."""
    attn_cfg = get_tuning_table(12)["families"]["attention"]
    raw_split = os.environ.get("FSO_ATTN_DECODE_SPLIT")
    env_split = -1
    if raw_split:
        try:
            v = int(raw_split)
            if v >= 1:
                env_split = v
        except ValueError:
            pass
    bi, force = resolve_force_and_bi(attn_cfg, force_override=env_split, arch_major=ctx.sm_major)
    tuned_pdl = int(attn_cfg.get("pdl_enabled", 1)) != 0
    pdl = 1 if (tuned_pdl and get_config().pdl_enabled) else 0
    return _plan_sm120_decode_paged_cached(
        int(B),
        int(H_q),
        int(H_kv),
        int(D),
        None if max_blocks is None else int(max_blocks),
        None if kv_split_k is None else int(kv_split_k),
        int(page_size),
        bool(dynamic_split),
        None if max_ctas is None else int(max_ctas),
        max(1, int(ctx.sm_count)),
        int(ctx.sm_minor),
        max(1, int(attn_cfg["decode_split_target_waves"])),
        int(bi),
        int(force),
        int(pdl),
    )

class DecodeSM120(DecodeBase):
    """SM120 AOT paged-KV single-token MXFP8 decode."""

    __slots__ = ("_tuned_pdl", "_dev_idx", "_fns")

    def __init__(self, ctx: DeviceContext) -> None:
        super().__init__(ctx)
        _, self._tuned_pdl = _attn_tuning_flags()
        self._dev_idx = int(ctx.device_index)
        self._fns: dict[int, Callable[..., Any]] = {}

    @property
    def _pdl(self) -> int:
        return 1 if (self._tuned_pdl and get_config().pdl_enabled) else 0

    def _get_fn(self, D: int) -> Callable[..., Any]:
        fn = self._fns.get(D)
        if fn is None:
            fn = get_kernel(f"mxfp8_decode_paged_d{D}_sm120", 12)
            self._fns[D] = fn
        return fn

    def plan(
        self,
        B: int,
        H_q: int,
        H_kv: int,
        D: int,
        *,
        max_blocks: Optional[int] = None,
        kv_split_k: Optional[int] = None,
        page_size: int = 32,
        dynamic_split: bool = False,
        max_ctas: Optional[int] = None,
    ) -> LaunchPlan:
        return plan_sm120_decode_paged(
            B,
            H_q,
            H_kv,
            D,
            ctx=self.ctx,
            max_blocks=max_blocks,
            kv_split_k=kv_split_k,
            page_size=page_size,
            dynamic_split=dynamic_split,
            max_ctas=max_ctas,
        )

    def _launch(
        self,
        q_ptr: int,
        qs_ptr: int,
        k_ptr: int,
        ks_ptr: int,
        v_ptr: int,
        vs_ptr: int,
        bt_ptr: int,
        sl_ptr: int,
        o_ptr: int,
        mp_ptr: int,
        lp_ptr: int,
        op_ptr: int,
        sc_ptr: int,
        B: int,
        H_q: int,
        H_kv: int,
        max_blocks: int,
        ns: int,
        tc: int,
        has_sync: int,
        page_size: int,
        scale_log2: float,
        grid_x: int,
        D: int,
        dev: torch.device,
    ) -> None:
        fn = self._get_fn(D)
        dev_idx = self._dev_idx if self._dev_idx >= 0 else (
            dev.index if dev.index is not None else torch.cuda.current_device()
        )
        stream_handle = _get_raw_stream(dev_idx)
        if torch.cuda.current_device() != dev_idx:
            with device_guard(dev):
                fn(
                    q_ptr,
                    qs_ptr,
                    k_ptr,
                    ks_ptr,
                    v_ptr,
                    vs_ptr,
                    bt_ptr,
                    sl_ptr,
                    o_ptr,
                    mp_ptr,
                    lp_ptr,
                    op_ptr,
                    sc_ptr,
                    B,
                    H_q,
                    H_kv,
                    max_blocks,
                    ns,
                    tc,
                    has_sync,
                    page_size,
                    scale_log2,
                    grid_x,
                    self._pdl,
                    stream_handle,
                )
        else:
            fn(
                q_ptr,
                qs_ptr,
                k_ptr,
                ks_ptr,
                v_ptr,
                vs_ptr,
                bt_ptr,
                sl_ptr,
                o_ptr,
                mp_ptr,
                lp_ptr,
                op_ptr,
                sc_ptr,
                B,
                H_q,
                H_kv,
                max_blocks,
                ns,
                tc,
                has_sync,
                page_size,
                scale_log2,
                grid_x,
                self._pdl,
                stream_handle,
            )
