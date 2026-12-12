"""Composable runtime-checkable capability protocols for GDN backends."""
from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import torch


@runtime_checkable
class GdnDecodeCapable(Protocol):
    """Fused Gated Delta Network recurrent decode capability."""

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
    ) -> torch.Tensor: ...


@runtime_checkable
class GdnConv1DCapable(Protocol):
    """Causal Conv1D recurrent state update capability."""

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
    ) -> torch.Tensor: ...


__all__ = [
    "GdnConv1DCapable",
    "GdnDecodeCapable",
]
