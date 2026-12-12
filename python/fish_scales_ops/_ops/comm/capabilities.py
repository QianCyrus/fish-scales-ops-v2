"""Strongly-typed P2P comm launch argument structs & capability protocols."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Union, runtime_checkable

import torch


@dataclass(frozen=True, slots=True)
class CommRingDesc:
    """Shared ring-buffer, flag, and CTA scheduling parameters for P2P kernels."""

    local_buf: int
    peer_buf: int
    local_flags: int
    peer_flags: int
    local_epochs: int
    slot_hidden: int
    stage_rows: int
    slot_rows_per_cta: int
    slot_mask: int
    flag_stride: int
    rank: int
    reduce_mode: int
    grid_x: int
    pdl: int
    sync_mode: int
    max_spin: int


@dataclass(frozen=True, slots=True)
class CommSelftestArgs:
    """Strongly-typed launch payload for P2P link selftest."""

    local_selftest: int
    peer_selftest: int
    rank: int
    timeout_ns: int
    device: torch.device


@dataclass(frozen=True, slots=True)
class CommAllReduceArgs:
    """Strongly-typed launch payload for P2P all-reduce."""

    x: torch.Tensor
    out: torch.Tensor
    M: int
    H: int
    ring: CommRingDesc


@dataclass(frozen=True, slots=True)
class CommAllReduceRMSNormArgs:
    """Strongly-typed launch payload for fused P2P all-reduce + residual + RMSNorm."""

    x: torch.Tensor
    residual: torch.Tensor
    norm_weight: torch.Tensor
    norm_out: torch.Tensor
    res_out: torch.Tensor
    M: int
    H: int
    norm_eps: float
    norm_weight_offset: float
    ring: CommRingDesc


@dataclass(frozen=True, slots=True)
class CommMoeCombineArgs:
    """Strongly-typed launch payload for fused MoE combine + P2P all-reduce."""

    dn_i64: torch.Tensor
    slot_of_flat_1d: torch.Tensor
    topk_w_1d: torch.Tensor
    out_i64: torch.Tensor
    bias_i64: torch.Tensor
    bscale_arg: torch.Tensor
    M: int
    topk: int
    H: int
    has_bias_i: int
    has_bias_scale_i: int
    bias_after_reduce_i: int
    ring: CommRingDesc
    device: torch.device


@dataclass(frozen=True, slots=True)
class CommMoeCombineRMSNormArgs:
    """Strongly-typed launch payload for fused MoE combine + P2P all-reduce + RMSNorm."""

    dn_i64: torch.Tensor
    slot_of_flat_1d: torch.Tensor
    topk_w_1d: torch.Tensor
    bias_i64: torch.Tensor
    bscale_arg: torch.Tensor
    residual_i64: torch.Tensor
    norm_weight_i64: torch.Tensor
    norm_out_i64: torch.Tensor
    res_out_i64: torch.Tensor
    M: int
    topk: int
    H: int
    has_bias_i: int
    has_bias_scale_i: int
    bias_after_reduce_i: int
    norm_eps: float
    norm_weight_offset: float
    ring: CommRingDesc
    device: torch.device


CommLaunchArgs = Union[
    CommSelftestArgs,
    CommAllReduceArgs,
    CommAllReduceRMSNormArgs,
    CommMoeCombineArgs,
    CommMoeCombineRMSNormArgs,
]


@runtime_checkable
class P2PAllReduceCapable(Protocol):
    """P2P all-reduce & selftest capability."""

    def selftest(
        self,
        local_selftest: int,
        peer_selftest: int,
        rank: int,
        device: torch.device,
        timeout_ms: int = 5000,
    ) -> tuple[int, int, int, int]: ...

    def allreduce(
        self,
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
        out_opt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor: ...


@runtime_checkable
class P2PMoeCombineCapable(Protocol):
    """Fused MoE weighted-combine + P2P all-reduce capability."""

    def moe_combine(self, *args, **kwargs) -> torch.Tensor: ...


@runtime_checkable
class P2PRMSNormCapable(Protocol):
    """Fused P2P collective + residual-add + RMSNorm capability."""

    def allreduce_rmsnorm(self, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]: ...

    def moe_combine_rmsnorm(self, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]: ...


__all__ = [
    "CommAllReduceArgs",
    "CommAllReduceRMSNormArgs",
    "CommLaunchArgs",
    "CommMoeCombineArgs",
    "CommMoeCombineRMSNormArgs",
    "CommRingDesc",
    "CommSelftestArgs",
    "P2PAllReduceCapable",
    "P2PMoeCombineCapable",
    "P2PRMSNormCapable",
]
