"""Forward-only attention through torch SDPA, on every architecture."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from .._core.device_ctx import get_device_ctx


@dataclass
class FlashAttnDispatch:
    kernel_id: str
    sm_version: int
    backend: str


def _is_fp8(t: torch.Tensor) -> bool:
    return t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


def _torch_sdpa_fwd(q, k, v, softmax_scale, causal, window_left, window_right):
    if _is_fp8(q):
        q = q.to(torch.bfloat16)
    if _is_fp8(k):
        k = k.to(torch.bfloat16)
    if _is_fp8(v):
        v = v.to(torch.bfloat16)

    h_q, h_kv = q.size(2), k.size(2)
    if h_kv != h_q:
        rep = h_q // h_kv
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)
    qH = q.transpose(1, 2)
    kH = k.transpose(1, 2)
    vH = v.transpose(1, 2)
    if window_left >= 0 or window_right >= 0:
        sq, sk = q.size(1), k.size(1)
        device = q.device
        ii = torch.arange(sq, device=device).view(-1, 1)
        jj = torch.arange(sk, device=device).view(1, -1)
        mask = torch.zeros(sq, sk, device=device, dtype=torch.bool)
        if window_left >= 0:
            mask |= jj < ii - window_left
        if window_right >= 0:
            mask |= jj > ii + window_right
        if causal:
            mask |= jj > ii
        attn_mask = torch.zeros(sq, sk, device=device, dtype=q.dtype)
        attn_mask.masked_fill_(mask, float("-inf"))
        out = torch.nn.functional.scaled_dot_product_attention(
            qH, kH, vH, attn_mask=attn_mask, scale=softmax_scale
        )
    else:
        out = torch.nn.functional.scaled_dot_product_attention(
            qH, kH, vH, is_causal=causal, scale=softmax_scale
        )
    return out.transpose(1, 2).contiguous()


def flash_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    return_dispatch: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, FlashAttnDispatch]:
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("inputs must be CUDA")
    if not (q.dim() == k.dim() == v.dim() == 4):
        raise ValueError("q/k/v must be 4D [B,S,H,D]")
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.size(-1))
    out = _torch_sdpa_fwd(q, k, v, softmax_scale, causal, window_left, window_right)
    if return_dispatch:
        sm_version = get_device_ctx(q.device).arch
        return out, FlashAttnDispatch(
            kernel_id="torch_fallback_fwd",
            sm_version=sm_version,
            backend="torch_sdpa",
        )
    return out
