"""BF16-in-BF16-out convenience wrapper around the FP8 1x128 path."""
from __future__ import annotations

import torch


def linear_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.ops.fish_scales_ops.linear_bf16(x.contiguous(), w.contiguous())
