"""The sm_120/sm_121 MXFP8 attention backends."""
from __future__ import annotations

from typing import Union

import torch

from ..._core.device_ctx import current_device_ctx


def _require_sm120(
    name: Union[str, torch.Tensor, torch.device, int] = "mxfp8",
    device: Union[torch.Tensor, torch.device, str, int, None] = None,
) -> None:
    """Verify `device` (or the active CUDA device when omitted) is sm_120/sm_121."""
    if isinstance(name, torch.Tensor):
        device = name.device if name.is_cuda else None
        op_name = "mxfp8"
    elif isinstance(name, (torch.device, int)):
        device = name
        op_name = "mxfp8"
    elif isinstance(name, str) and device is None and (
        name in ("cuda", "cpu") or name.startswith("cuda:")
    ):
        device = torch.device(name)
        op_name = "mxfp8"
    else:
        op_name = str(name)

    if isinstance(device, torch.Tensor):
        device = device.device if device.is_cuda else None
    elif isinstance(device, str):
        device = torch.device(device)

    ctx = current_device_ctx(device)
    if ctx.sm_major != 12:
        raise NotImplementedError(
            f"fish_scales_ops.attention.{op_name} runs the sm_120/sm_121 MXFP8 attention kernel and this "
            f"device is sm_{ctx.sm_major}x. On sm_90 and sm_100/103 fso has no native attention kernel; use "
            "fish_scales_ops.attention.flash_attn_fwd (torch SDPA)."
        )
