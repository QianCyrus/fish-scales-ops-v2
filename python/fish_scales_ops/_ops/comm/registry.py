"""Single-point architecture registration & torch.library binding for P2P comm ops."""
from __future__ import annotations

from typing import Optional

import torch

from ..._core.device_ctx import ArchDispatcher
from .base import (
    _validate_allreduce_x,
    _validate_combine_inputs,
    _validate_rmsnorm_tensors,
)
from .sm120 import CommSM120

_COMM_LIB: Optional[torch.library.Library] = None


_COMM_DISPATCH = ArchDispatcher(
    "fish_scales_ops_comm",
    {12: CommSM120},
    err_cls=NotImplementedError,
)


def run_selftest_kernel(
    local_selftest: int,
    peer_selftest: int,
    rank: int,
    device: torch.device,
    timeout_ms: int = 5000,
) -> tuple[int, int, int, int]:
    dev = torch.device(device) if isinstance(device, str) else device
    return _COMM_DISPATCH.get(dev, "fish_scales_ops.comm.connect").selftest(
        local_selftest, peer_selftest, rank, dev, timeout_ms=timeout_ms
    )


# =============================================================================
# Raw CUDA Op Implementations
# =============================================================================


def p2p_allreduce_cuda(
    x: torch.Tensor,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
) -> torch.Tensor:
    return _COMM_DISPATCH.get(x.device, "fish_scales_ops_comm::p2p_allreduce").allreduce(
        x,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
        None,
    )


def p2p_allreduce_out_cuda(
    x: torch.Tensor,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
    out: torch.Tensor,
) -> None:
    _COMM_DISPATCH.get(x.device, "fish_scales_ops_comm::p2p_allreduce_out").allreduce(
        x,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
        out,
    )


def p2p_allreduce_rmsnorm_cuda(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    norm_weight_offset: float,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _COMM_DISPATCH.get(x.device, "fish_scales_ops_comm::p2p_allreduce_rmsnorm").allreduce_rmsnorm(
        x,
        residual,
        norm_weight,
        norm_eps,
        norm_weight_offset,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
    )


def moe_combine_p2p_cuda(
    dn: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk_w: torch.Tensor,
    bias: Optional[torch.Tensor],
    bias_scale: Optional[torch.Tensor],
    bias_after_reduce: bool,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
) -> torch.Tensor:
    return _COMM_DISPATCH.get(dn.device, "fish_scales_ops_comm::moe_combine_p2p").moe_combine(
        dn,
        slot_of_flat,
        topk_w,
        bias,
        bias_scale,
        bias_after_reduce,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
        None,
    )


def moe_combine_p2p_out_cuda(
    dn: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk_w: torch.Tensor,
    bias: Optional[torch.Tensor],
    bias_scale: Optional[torch.Tensor],
    bias_after_reduce: bool,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
    out: torch.Tensor,
) -> None:
    _COMM_DISPATCH.get(dn.device, "fish_scales_ops_comm::moe_combine_p2p_out").moe_combine(
        dn,
        slot_of_flat,
        topk_w,
        bias,
        bias_scale,
        bias_after_reduce,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
        out,
    )


def moe_combine_p2p_rmsnorm_cuda(
    dn: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk_w: torch.Tensor,
    bias: Optional[torch.Tensor],
    bias_scale: Optional[torch.Tensor],
    bias_after_reduce: bool,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    norm_weight_offset: float,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _COMM_DISPATCH.get(dn.device, "fish_scales_ops_comm::moe_combine_p2p_rmsnorm").moe_combine_rmsnorm(
        dn,
        slot_of_flat,
        topk_w,
        bias,
        bias_scale,
        bias_after_reduce,
        residual,
        norm_weight,
        norm_eps,
        norm_weight_offset,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
    )


# =============================================================================
# Fake / Meta Implementations (torch.compile(fullgraph=True) Safe)
# =============================================================================


def _p2p_allreduce_meta(
    x,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
):
    out_rows = x.shape[0] if reduce_mode == 0 else (x.shape[0] // 2)
    return x.new_empty((out_rows, x.shape[1]))


def _p2p_allreduce_out_meta(
    x,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
    out,
):
    return None


def _p2p_allreduce_rmsnorm_meta(
    x,
    residual,
    norm_weight,
    norm_eps,
    norm_weight_offset,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
):
    out_rows = x.shape[0] if reduce_mode == 0 else (x.shape[0] // 2)
    return x.new_empty((out_rows, x.shape[1])), x.new_empty((out_rows, x.shape[1]))


def _moe_combine_p2p_meta(
    dn,
    slot_of_flat,
    topk_w,
    bias,
    bias_scale,
    bias_after_reduce,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
):
    out_rows = topk_w.shape[0] if reduce_mode == 0 else (topk_w.shape[0] // 2)
    return dn.new_empty((out_rows, dn.shape[-1]))


def _moe_combine_p2p_out_meta(
    dn,
    slot_of_flat,
    topk_w,
    bias,
    bias_scale,
    bias_after_reduce,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
    out,
):
    return None


def _moe_combine_p2p_rmsnorm_meta(
    dn,
    slot_of_flat,
    topk_w,
    bias,
    bias_scale,
    bias_after_reduce,
    residual,
    norm_weight,
    norm_eps,
    norm_weight_offset,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
):
    out_rows = topk_w.shape[0] if reduce_mode == 0 else (topk_w.shape[0] // 2)
    return dn.new_empty((out_rows, dn.shape[-1])), dn.new_empty((out_rows, dn.shape[-1]))


def register_comm_ops() -> None:
    """Register isolated `fish_scales_ops_comm::*` custom ops and Meta/fake kernels lazily once."""
    global _COMM_LIB
    if _COMM_LIB is not None:
        return
    lib = torch.library.Library("fish_scales_ops_comm", "DEF")

    specs = (
        (
            "p2p_allreduce",
            "p2p_allreduce(Tensor x, int local_buf, int peer_buf, int local_flags, int peer_flags, "
            "int local_epochs, int slot_hidden, int stage_rows, int slot_mask, int flag_stride, int max_ctas, "
            "int rank, int reduce_mode) -> Tensor",
            p2p_allreduce_cuda,
            _p2p_allreduce_meta,
        ),
        (
            "p2p_allreduce_out",
            "p2p_allreduce_out(Tensor x, int local_buf, int peer_buf, int local_flags, int peer_flags, "
            "int local_epochs, int slot_hidden, int stage_rows, int slot_mask, int flag_stride, int max_ctas, "
            "int rank, int reduce_mode, Tensor(a!) out) -> ()",
            p2p_allreduce_out_cuda,
            _p2p_allreduce_out_meta,
        ),
        (
            "p2p_allreduce_rmsnorm",
            "p2p_allreduce_rmsnorm(Tensor x, Tensor residual, Tensor norm_weight, float norm_eps, "
            "float norm_weight_offset, int local_buf, int peer_buf, int local_flags, int peer_flags, "
            "int local_epochs, int slot_hidden, int stage_rows, int slot_mask, int flag_stride, int max_ctas, "
            "int rank, int reduce_mode) -> (Tensor, Tensor)",
            p2p_allreduce_rmsnorm_cuda,
            _p2p_allreduce_rmsnorm_meta,
        ),
        (
            "moe_combine_p2p",
            "moe_combine_p2p(Tensor dn, Tensor slot_of_flat, Tensor topk_w, Tensor? bias, "
            "Tensor? bias_scale, bool bias_after_reduce, int local_buf, int peer_buf, "
            "int local_flags, int peer_flags, int local_epochs, int slot_hidden, int stage_rows, int slot_mask, "
            "int flag_stride, int max_ctas, int rank, int reduce_mode) -> Tensor",
            moe_combine_p2p_cuda,
            _moe_combine_p2p_meta,
        ),
        (
            "moe_combine_p2p_out",
            "moe_combine_p2p_out(Tensor dn, Tensor slot_of_flat, Tensor topk_w, Tensor? bias, "
            "Tensor? bias_scale, bool bias_after_reduce, int local_buf, int peer_buf, "
            "int local_flags, int peer_flags, int local_epochs, int slot_hidden, int stage_rows, int slot_mask, "
            "int flag_stride, int max_ctas, int rank, int reduce_mode, Tensor(a!) out) -> ()",
            moe_combine_p2p_out_cuda,
            _moe_combine_p2p_out_meta,
        ),
        (
            "moe_combine_p2p_rmsnorm",
            "moe_combine_p2p_rmsnorm(Tensor dn, Tensor slot_of_flat, Tensor topk_w, Tensor? bias, "
            "Tensor? bias_scale, bool bias_after_reduce, Tensor residual, Tensor norm_weight, "
            "float norm_eps, float norm_weight_offset, int local_buf, int peer_buf, "
            "int local_flags, int peer_flags, int local_epochs, int slot_hidden, int stage_rows, int slot_mask, "
            "int flag_stride, int max_ctas, int rank, int reduce_mode) -> (Tensor, Tensor)",
            moe_combine_p2p_rmsnorm_cuda,
            _moe_combine_p2p_rmsnorm_meta,
        ),
    )

    for name, schema, cuda_fn, meta_fn in specs:
        lib.define(schema)
        lib.impl(name, cuda_fn, "CUDA")
        lib.impl(name, meta_fn, "Meta")

    _COMM_LIB = lib
