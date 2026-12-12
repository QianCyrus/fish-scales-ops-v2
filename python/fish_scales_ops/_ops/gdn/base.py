"""Narrow architecture-agnostic base contract for GDN ops."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch

from ..._core.device_ctx import DeviceContext


class GdnBase(ABC):
    """Base contract for architecture-dispatched GDN decode & causal Conv1D kernels."""

    __slots__ = ("ctx", "sm_count", "sm_major")

    def __init__(self, ctx: DeviceContext) -> None:
        self.ctx = ctx
        self.sm_count = max(1, ctx.sm_count)
        self.sm_major = ctx.sm_major

    @abstractmethod
    def decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        scale: float,
        *,
        z: Optional[torch.Tensor] = None,
        norm_weight: Optional[torch.Tensor] = None,
        norm_eps: float = 1e-6,
        use_qk_l2norm: bool = True,
        a_col_off: int = 0,
        b_col_off: int = 0,
        z_col_off: int = 0,
        pad_slot_id: int = -1,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Launch fused GDN recurrent decode."""

    @abstractmethod
    def conv1d_update(
        self,
        mixed_qkvz: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state_indices: torch.Tensor,
        *,
        conv_bias: Optional[torch.Tensor] = None,
        qkv_dim: Optional[int] = None,
        silu_activation: bool = True,
        pad_slot_id: int = -1,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Launch causal Conv1D state update."""
