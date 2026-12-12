"""Single-point architecture registration for MXFP8 attention backends."""
from __future__ import annotations

import torch

from ..._core.device_ctx import ArchDispatcher
from .base import DecodeBase, PagedPrefillBase, PrefillBase
from .sm90 import DecodeSM90, PagedPrefillSM90, PrefillSM90
from .sm100 import DecodeSM100, PagedPrefillSM100, PrefillSM100
from .sm120 import DecodeSM120, PagedPrefillSM120, PrefillSM120, plan_sm120_decode_paged

_PREFILL_DISPATCH = ArchDispatcher(
    "mxfp8_attn_fwd",
    {12: PrefillSM120, 10: PrefillSM100, 9: PrefillSM90},
    err_cls=RuntimeError,
)
_PAGED_PREFILL_DISPATCH = ArchDispatcher(
    "mxfp8_attn_fwd_paged",
    {12: PagedPrefillSM120, 10: PagedPrefillSM100, 9: PagedPrefillSM90},
    err_cls=RuntimeError,
)
_DECODE_DISPATCH = ArchDispatcher(
    "mxfp8_decode_paged",
    {12: DecodeSM120, 10: DecodeSM100, 9: DecodeSM90},
    err_cls=RuntimeError,
)


def get_prefill_op(device) -> PrefillBase:
    return _PREFILL_DISPATCH.get(device, "mxfp8_attn_fwd")


def get_paged_prefill_op(device) -> PagedPrefillBase:
    return _PAGED_PREFILL_DISPATCH.get(device, "mxfp8_attn_fwd_paged")


def get_decode_op(device) -> DecodeBase:
    return _DECODE_DISPATCH.get(device, "mxfp8_decode_paged")


def mxfp8_attn_fwd(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scales: torch.Tensor,
    v_fp8: torch.Tensor,
    v_scales: torch.Tensor,
    softmax_scale: float,
    causal: bool,
) -> torch.Tensor:
    if not (q_fp8.is_cuda and k_fp8.is_cuda and v_fp8.is_cuda):
        raise RuntimeError("q/k/v must be CUDA tensors")
    return _PREFILL_DISPATCH.get(q_fp8.device, "mxfp8_attn_fwd")(
        q_fp8, q_scales, k_fp8, k_scales, v_fp8, v_scales, softmax_scale, causal
    )


def mxfp8_attn_fwd_paged(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_pool: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_pool: torch.Tensor,
    v_chan_scale: torch.Tensor,
    qo_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    work_units: torch.Tensor,
    total_work: int,
    causal: bool,
    softmax_scale: float,
) -> torch.Tensor:
    if not (q_fp8.is_cuda and k_pool.is_cuda and v_pool.is_cuda):
        raise RuntimeError("q / k_pool / v_pool must be CUDA")
    return _PAGED_PREFILL_DISPATCH.get(q_fp8.device, "mxfp8_attn_fwd_paged")(
        q_fp8,
        q_scales,
        k_pool,
        k_chan_scale,
        v_pool,
        v_chan_scale,
        qo_indptr,
        paged_kv_indices,
        paged_kv_indptr,
        paged_kv_last_page_len,
        work_units,
        total_work,
        causal,
        softmax_scale,
    )


def mxfp8_decode_paged(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_pool: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_pool: torch.Tensor,
    v_chan_scale: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    m_partial: torch.Tensor,
    l_partial: torch.Tensor,
    o_partial: torch.Tensor,
    sync_counter: torch.Tensor,
    num_splits: int,
    target_counter: int,
    softmax_scale: float,
) -> torch.Tensor:
    if not (q_fp8.is_cuda and k_pool.is_cuda and v_pool.is_cuda):
        raise RuntimeError("q / k_pool / v_pool must be CUDA")
    return _DECODE_DISPATCH.get(q_fp8.device, "mxfp8_decode_paged")(
        q_fp8,
        q_scales,
        k_pool,
        k_chan_scale,
        v_pool,
        v_chan_scale,
        block_table,
        seq_lens,
        m_partial,
        l_partial,
        o_partial,
        sync_counter,
        num_splits,
        target_counter,
        softmax_scale,
    )


__all__ = [
    "_DECODE_DISPATCH",
    "_PAGED_PREFILL_DISPATCH",
    "_PREFILL_DISPATCH",
    "DecodeSM90",
    "DecodeSM100",
    "DecodeSM120",
    "PagedPrefillSM90",
    "PagedPrefillSM100",
    "PagedPrefillSM120",
    "PrefillSM90",
    "PrefillSM100",
    "PrefillSM120",
    "get_decode_op",
    "get_paged_prefill_op",
    "get_prefill_op",
    "mxfp8_attn_fwd",
    "mxfp8_attn_fwd_paged",
    "mxfp8_decode_paged",
    "plan_sm120_decode_paged",
]
