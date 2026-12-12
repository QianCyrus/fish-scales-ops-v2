"""SM100 GDN op dispatcher and lazy torch.library registration (separate namespace)."""
from __future__ import annotations

from typing import Optional

import torch

from ..._arch import sm_major
from .base import GdnBase
from .sm100 import GdnSM100

_GdnImpl: GdnBase = GdnBase()
_SM100 = GdnSM100()
_GDN_LIB: torch.library.Library | None = None


def _impl(device: torch.device | None = None) -> GdnBase:
    if sm_major(device) == 10:
        return _SM100
    return _GdnImpl


def _decode_cuda(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    scale: float,
    z: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    use_qk_l2norm: bool = True,
    a_col_off: int = 0,
    b_col_off: int = 0,
    z_col_off: int = 0,
    pad_slot_id: int = -1,
) -> torch.Tensor:
    return _impl(mixed_qkv.device).decode(
        mixed_qkv, a, b, A_log, dt_bias, ssm_states, ssm_state_indices, scale,
        z=z, norm_weight=norm_weight, norm_eps=norm_eps, use_qk_l2norm=use_qk_l2norm,
        a_col_off=a_col_off, b_col_off=b_col_off, z_col_off=z_col_off,
        pad_slot_id=pad_slot_id, out=None,
    )


def _decode_fake(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    scale: float,
    z: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    use_qk_l2norm: bool = True,
    a_col_off: int = 0,
    b_col_off: int = 0,
    z_col_off: int = 0,
    pad_slot_id: int = -1,
) -> torch.Tensor:
    B = mixed_qkv.shape[0]
    HV, V = ssm_states.shape[1], ssm_states.shape[2]
    return mixed_qkv.new_empty((B, HV, V))


def _decode_out_cuda(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    scale: float,
    z: Optional[torch.Tensor],
    norm_weight: Optional[torch.Tensor],
    norm_eps: float,
    use_qk_l2norm: bool,
    a_col_off: int,
    b_col_off: int,
    z_col_off: int,
    pad_slot_id: int,
    out: torch.Tensor,
) -> None:
    _impl(mixed_qkv.device).decode(
        mixed_qkv, a, b, A_log, dt_bias, ssm_states, ssm_state_indices, scale,
        z=z, norm_weight=norm_weight, norm_eps=norm_eps, use_qk_l2norm=use_qk_l2norm,
        a_col_off=a_col_off, b_col_off=b_col_off, z_col_off=z_col_off,
        pad_slot_id=pad_slot_id, out=out,
    )


def _decode_out_fake(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    scale: float,
    z: Optional[torch.Tensor],
    norm_weight: Optional[torch.Tensor],
    norm_eps: float,
    use_qk_l2norm: bool,
    a_col_off: int,
    b_col_off: int,
    z_col_off: int,
    pad_slot_id: int,
    out: torch.Tensor,
) -> None:
    return None


def _conv1d_update_cuda(
    mixed_qkvz: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state_indices: torch.Tensor,
    conv_bias: Optional[torch.Tensor] = None,
    qkv_dim: int = 0,
    silu_activation: bool = True,
    pad_slot_id: int = -1,
) -> torch.Tensor:
    return _impl(mixed_qkvz.device).conv1d_update(
        mixed_qkvz, conv_state, conv_weight, conv_state_indices,
        conv_bias=conv_bias,
        qkv_dim=qkv_dim if qkv_dim > 0 else None,
        silu_activation=silu_activation,
        pad_slot_id=pad_slot_id,
        out=None,
    )


def _conv1d_update_fake(
    mixed_qkvz: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state_indices: torch.Tensor,
    conv_bias: Optional[torch.Tensor] = None,
    qkv_dim: int = 0,
    silu_activation: bool = True,
    pad_slot_id: int = -1,
) -> torch.Tensor:
    D = qkv_dim if qkv_dim > 0 else conv_weight.shape[0]
    return mixed_qkvz.new_empty((mixed_qkvz.shape[0], D))


def _conv1d_update_out_cuda(
    mixed_qkvz: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state_indices: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    qkv_dim: int,
    silu_activation: bool,
    pad_slot_id: int,
    out: torch.Tensor,
) -> None:
    _impl(mixed_qkvz.device).conv1d_update(
        mixed_qkvz, conv_state, conv_weight, conv_state_indices,
        conv_bias=conv_bias,
        qkv_dim=qkv_dim if qkv_dim > 0 else None,
        silu_activation=silu_activation,
        pad_slot_id=pad_slot_id,
        out=out,
    )


def _conv1d_update_out_fake(
    mixed_qkvz: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state_indices: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    qkv_dim: int,
    silu_activation: bool,
    pad_slot_id: int,
    out: torch.Tensor,
) -> None:
    return None


def register_gdn_ops() -> None:
    global _GDN_LIB
    if _GDN_LIB is not None:
        return
    lib = torch.library.Library("fish_scales_ops_gdn", "FRAGMENT")
    lib.define(
        "gdn_decode(Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
        "Tensor(s!) ssm_states, Tensor ssm_state_indices, float scale, "
        "Tensor? z=None, Tensor? norm_weight=None, float norm_eps=1e-6, "
        "bool use_qk_l2norm=True, int a_col_off=0, int b_col_off=0, int z_col_off=0, "
        "int pad_slot_id=-1) -> Tensor"
    )
    lib.impl("gdn_decode", _decode_cuda, "CUDA")
    lib.impl("gdn_decode", _decode_fake, "Meta")

    lib.define(
        "gdn_decode_out(Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
        "Tensor(s!) ssm_states, Tensor ssm_state_indices, float scale, "
        "Tensor? z, Tensor? norm_weight, float norm_eps, "
        "bool use_qk_l2norm, int a_col_off, int b_col_off, int z_col_off, "
        "int pad_slot_id, Tensor(a!) out) -> ()"
    )
    lib.impl("gdn_decode_out", _decode_out_cuda, "CUDA")
    lib.impl("gdn_decode_out", _decode_out_fake, "Meta")

    lib.define(
        "gdn_conv1d_update(Tensor mixed_qkvz, Tensor(s!) conv_state, Tensor conv_weight, "
        "Tensor conv_state_indices, Tensor? conv_bias=None, int qkv_dim=0, "
        "bool silu_activation=True, int pad_slot_id=-1) -> Tensor"
    )
    lib.impl("gdn_conv1d_update", _conv1d_update_cuda, "CUDA")
    lib.impl("gdn_conv1d_update", _conv1d_update_fake, "Meta")

    lib.define(
        "gdn_conv1d_update_out(Tensor mixed_qkvz, Tensor(s!) conv_state, Tensor conv_weight, "
        "Tensor conv_state_indices, Tensor? conv_bias, int qkv_dim, "
        "bool silu_activation, int pad_slot_id, Tensor(a!) out) -> ()"
    )
    lib.impl("gdn_conv1d_update_out", _conv1d_update_out_cuda, "CUDA")
    lib.impl("gdn_conv1d_update_out", _conv1d_update_out_fake, "Meta")
    _GDN_LIB = lib
