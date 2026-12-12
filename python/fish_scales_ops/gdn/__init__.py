"""``fish_scales_ops.gdn`` — SM100/SM103 AOT Gated Delta Network (GDN) decode & Conv1D ops.

Public API:
  - supported(device=None) -> bool
  - decode(mixed_qkv, a, b, A_log, dt_bias, ssm_states, ssm_state_indices, scale, *,
           z=None, norm_weight=None, norm_eps=1e-6, use_qk_l2norm=True,
           a_col_off=0, b_col_off=0, z_col_off=0, pad_slot_id=-1, out=None) -> Tensor
  - conv1d_update(mixed_qkvz, conv_state, conv_weight, conv_state_indices, *,
                  conv_bias=None, qkv_dim=None, silu_activation=True,
                  pad_slot_id=-1, out=None) -> Tensor
  - decode_step(mixed_qkvz, mixed_ba, conv_state, conv_weight, A_log, dt_bias,
                ssm_states, cache_indices, scale, *, norm_weight, conv_bias=None,
                norm_eps=1e-6, silu_activation=True, use_qk_l2norm=True,
                pad_slot_id=-1, out=None) -> Tensor

Contract notes:
  - `conv1d_update` requires `conv_state` shape `[num_slots, D, 3]` (STATE_LEN == 3,
    kernel width W == 4) with contiguous inner dims `[D, 3]`.
  - Duplicate active (non-pad, in-bounds) slot indices within the same batch are
    undefined behavior (concurrent in-place state updates).
"""
from __future__ import annotations

from typing import Optional

import torch

from .._arch import sm_major
from .._core.loader import has_aot_library
from .._ops.gdn import register_gdn_ops
from .._ops.gdn.sm100 import validate_decode_inputs

register_gdn_ops()

__all__ = [
    "supported",
    "decode",
    "conv1d_update",
    "decode_step",
]


def supported(device=None) -> bool:
    """Return True if SM100/SM103 AOT GDN kernels are available on `device`; never raises."""
    try:
        if not torch.cuda.is_available():
            return False
        dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
        if dev.type != "cuda":
            return False
        return sm_major(dev) == 10 and has_aot_library(10)
    except Exception:
        return False


def decode(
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
    """SM100/SM103 register-resident streaming GDN decode (FP32 or BF16 state, optional fused Gated-RMSNorm)."""
    if out is not None:
        torch.ops.fish_scales_ops_gdn.gdn_decode_out(
            mixed_qkv, a, b, A_log, dt_bias, ssm_states, ssm_state_indices, float(scale),
            z, norm_weight, float(norm_eps), bool(use_qk_l2norm),
            int(a_col_off), int(b_col_off), int(z_col_off), int(pad_slot_id), out,
        )
        return out
    return torch.ops.fish_scales_ops_gdn.gdn_decode(
        mixed_qkv, a, b, A_log, dt_bias, ssm_states, ssm_state_indices, float(scale),
        z, norm_weight, float(norm_eps), bool(use_qk_l2norm),
        int(a_col_off), int(b_col_off), int(z_col_off), int(pad_slot_id),
    )


def conv1d_update(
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
    """SM100/SM103 128-bit coalesced causal Conv1D decode update (W=4, STATE_LEN=3, zero z/a/b copy)."""
    if qkv_dim is not None and int(qkv_dim) < 0:
        raise ValueError(f"gdn.conv1d_update: qkv_dim must be non-negative, got {qkv_dim}")
    qdim = 0 if qkv_dim is None else int(qkv_dim)
    if out is not None:
        torch.ops.fish_scales_ops_gdn.gdn_conv1d_update_out(
            mixed_qkvz, conv_state, conv_weight, conv_state_indices,
            conv_bias, qdim, bool(silu_activation), int(pad_slot_id), out,
        )
        return out
    return torch.ops.fish_scales_ops_gdn.gdn_conv1d_update(
        mixed_qkvz, conv_state, conv_weight, conv_state_indices,
        conv_bias, qdim, bool(silu_activation), int(pad_slot_id),
    )


def decode_step(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scale: float,
    *,
    norm_weight: torch.Tensor,
    conv_bias: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    silu_activation: bool = True,
    use_qk_l2norm: bool = True,
    pad_slot_id: int = -1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """2-kernel PDL-pipelined Qwen3.5/Drama3 GDN decode step with ZERO z/a/b copy:
    `conv1d_update` -> `decode(..., fused Gated-RMSNorm reading z directly from mixed_qkvz)`.

    Assumes Qwen3.5 contiguous projection layout:
      - `mixed_qkvz`: `[B, qkv_dim + HV * V]` (`[all_q | all_k | all_v | all_z]`)
      - `mixed_ba`:   `[B, 2 * HV]`           (`[(b | a)]`: `b = [:, :HV]`, `a = [:, HV:2*HV]`)
    Returns BF16 `[B, HV * V]` ready for `out_proj`.
    """
    if mixed_qkvz.ndim != 2 or mixed_qkvz.dtype != torch.bfloat16 or mixed_qkvz.stride(-1) != 1:
        raise ValueError(f"gdn.decode_step: mixed_qkvz must be 2D bf16 stride(-1)==1, got {mixed_qkvz.dtype} {tuple(mixed_qkvz.shape)}")
    if conv_weight.ndim != 2:
        raise ValueError(f"gdn.decode_step: conv_weight must be 2D [qkv_dim, 4], got {tuple(conv_weight.shape)}")
    if ssm_states.ndim != 4:
        raise ValueError(f"gdn.decode_step: ssm_states must be 4D [slots, HV, V, K], got {tuple(ssm_states.shape)}")

    B = int(mixed_qkvz.shape[0])
    HV = int(ssm_states.shape[1])
    V = int(ssm_states.shape[2])
    qkv_dim = int(conv_weight.shape[0])
    # Atomic pre-validation: reject invalid decode inputs BEFORE conv1d_update mutates conv_state!
    validate_decode_inputs(
        B, qkv_dim, mixed_qkvz.device, mixed_ba, mixed_ba, A_log, dt_bias, ssm_states, cache_indices,
        z=mixed_qkvz, norm_weight=norm_weight,
        a_col_off=HV, b_col_off=0, z_col_off=qkv_dim, out=out,
    )
    mixed_qkv = conv1d_update(
        mixed_qkvz,
        conv_state,
        conv_weight,
        cache_indices,
        conv_bias=conv_bias,
        qkv_dim=qkv_dim,
        silu_activation=silu_activation,
        pad_slot_id=pad_slot_id,
    )
    y = decode(
        mixed_qkv,
        mixed_ba,
        mixed_ba,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        scale,
        z=mixed_qkvz,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        use_qk_l2norm=use_qk_l2norm,
        a_col_off=HV,
        b_col_off=0,
        z_col_off=qkv_dim,
        pad_slot_id=pad_slot_id,
        out=out,
    )
    return y.view(B, HV * V)
