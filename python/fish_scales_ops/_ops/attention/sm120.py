"""SM120 (RTX 5090 / sm_120a) MXFP8 attention AOT kernel launchers."""
from __future__ import annotations

from typing import Any, Callable

import torch

from ..._core.config import get_config
from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.loader import get_kernel, get_tuning_table
from .base import DecodeBase, PagedPrefillBase, PrefillBase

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
