"""SM120 (RTX 5090 / sm_120a) MXFP8 attention AOT kernel launchers."""
from __future__ import annotations

import torch

from ..._core.config import get_config
from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.loader import get_kernel, get_tuning_table
from .base import DecodeBase, PagedPrefillBase, PrefillBase


def _attn_tuning_flags() -> tuple[int, int]:
    """Return `(prefill_tile_order, pdl)` from sm_120 tuning table + RuntimeConfig."""
    attn_cfg = get_tuning_table(12)["families"]["attention"]
    tile_order = int(attn_cfg.get("prefill_tile_order", 0))
    pdl = 1 if (get_config().pdl_enabled and int(attn_cfg.get("pdl_enabled", 1)) != 0) else 0
    return tile_order, pdl


class PrefillSM120(PrefillBase):
    """SM120 AOT contiguous MXFP8 attention prefill."""

    __slots__ = ("_tile_order", "_pdl")

    def __init__(self, ctx: DeviceContext) -> None:
        super().__init__(ctx)
        self._tile_order, self._pdl = _attn_tuning_flags()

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
        fn = get_kernel(f"mxfp8_attn_fwd_d{D}_sm120", 12)
        with device_guard(dev):
            fn(
                q_c.view(-1).view(torch.uint32),
                qs_c.view(-1),
                k_c.view(torch.uint8).view(-1),
                ks_c.view(-1),
                v_c.view(torch.uint8).view(-1),
                vs_c.view(-1),
                o.view(-1).view(torch.uint32),
                B,
                H_q,
                H_kv,
                Sq,
                Sk,
                scale_log2,
                causal_i,
                total_work,
                total_work,
                self._tile_order,
                self._pdl,
            )


class PagedPrefillSM120(PagedPrefillBase):
    """SM120 AOT paged-KV ragged MXFP8 attention prefill."""

    __slots__ = ("_pdl",)

    def __init__(self, ctx: DeviceContext) -> None:
        super().__init__(ctx)
        _, self._pdl = _attn_tuning_flags()

    def _launch(
        self,
        q_c: torch.Tensor,
        qs_c: torch.Tensor,
        k_u8: torch.Tensor,
        ks_c: torch.Tensor,
        v_u8: torch.Tensor,
        vs_c: torch.Tensor,
        qo_c: torch.Tensor,
        kv_idx_c: torch.Tensor,
        kv_ind_c: torch.Tensor,
        kv_last_c: torch.Tensor,
        wu_c: torch.Tensor,
        o: torch.Tensor,
        tw: int,
        H_q: int,
        H_kv: int,
        page_size: int,
        causal_i: int,
        scale_log2: float,
        D: int,
        dev: torch.device,
    ) -> None:
        fn = get_kernel(f"mxfp8_attn_paged_d{D}_sm120", 12)
        with device_guard(dev):
            fn(
                q_c.view(-1).view(torch.uint32),
                qs_c.view(-1),
                k_u8,
                ks_c.view(-1),
                v_u8,
                vs_c.view(-1),
                qo_c.view(-1),
                kv_idx_c.view(-1),
                kv_ind_c.view(-1),
                kv_last_c.view(-1),
                wu_c.view(-1),
                o.view(-1).view(torch.uint32),
                tw,
                H_q,
                H_kv,
                page_size,
                causal_i,
                scale_log2,
                tw,
                self._pdl,
            )


class DecodeSM120(DecodeBase):
    """SM120 AOT paged-KV single-token MXFP8 decode."""

    __slots__ = ("_pdl",)

    def __init__(self, ctx: DeviceContext) -> None:
        super().__init__(ctx)
        _, self._pdl = _attn_tuning_flags()

    def _launch(
        self,
        q_c: torch.Tensor,
        qs_c: torch.Tensor,
        k_u8: torch.Tensor,
        ks_c: torch.Tensor,
        v_u8: torch.Tensor,
        vs_c: torch.Tensor,
        bt_c: torch.Tensor,
        sl_c: torch.Tensor,
        o: torch.Tensor,
        mp_f32: torch.Tensor,
        lp_f32: torch.Tensor,
        op_f32: torch.Tensor,
        sc_i32: torch.Tensor,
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
        fn = get_kernel(f"mxfp8_decode_paged_d{D}_sm120", 12)
        with device_guard(dev):
            fn(
                q_c.view(-1).view(torch.uint32),
                qs_c.view(-1),
                k_u8,
                ks_c.view(-1),
                v_u8,
                vs_c.view(-1),
                bt_c.view(-1),
                sl_c.view(-1),
                o.view(torch.uint16).view(-1),
                mp_f32,
                lp_f32,
                op_f32,
                sc_i32,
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
            )
