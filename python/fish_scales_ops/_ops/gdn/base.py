"""Architecture-agnostic base validation & torch.library registration for GDN ops."""
from __future__ import annotations

from typing import Optional

import torch

_GDN_LIB: torch.library.Library | None = None


def _as_flat_u8(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8).reshape(-1)


def _as_flat_u16(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint16).reshape(-1)


class GdnBase:
    """Base contract for SM100+ GDN decode & causal Conv1D kernels."""

    __slots__ = ()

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
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError("fish_scales_ops.gdn.decode requires SM100/SM103 (Blackwell datacenter).")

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
        raise NotImplementedError("fish_scales_ops.gdn.conv1d_update requires SM100/SM103 (Blackwell datacenter).")
