"""SM120 MXFP8 FlashAttention — contiguous prefill entrypoint (exact 0.3.0 contract)."""
from __future__ import annotations

import math
from typing import Optional

import torch

from ..._ops.attention import get_prefill_op
from . import _require_sm120

FP8_E4M3_MAX = 448.0
_BC_BY_D = {32: 128, 64: 64, 128: 64, 256: 32}


def mxfp8_fwd(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scales: torch.Tensor,
    v_fp8: torch.Tensor,
    v_scales: torch.Tensor,
    *,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Contiguous SM120 MXFP8 FlashAttention forward.

    Causal masking uses top-left alignment (``k_pos <= q_pos``), matching
    fish-scales-ops 0.3.0 ``mxfp8_fwd`` and PyTorch ``scaled_dot_product_attention(..., is_causal=True)``.
    """
    _require_sm120("mxfp8_fwd", q_fp8)
    if softmax_scale is None:
        if q_fp8.dim() != 4:
            raise RuntimeError("q/k/v must be 4D")
        softmax_scale = 1.0 / math.sqrt(int(q_fp8.size(3)))

    if out is not None and not torch.compiler.is_compiling():
        if not (q_fp8.is_cuda and k_fp8.is_cuda and v_fp8.is_cuda):
            raise RuntimeError("q/k/v must be CUDA tensors")
        return get_prefill_op(q_fp8.device)(
            q_fp8,
            q_scales,
            k_fp8,
            k_scales,
            v_fp8,
            v_scales,
            float(softmax_scale),
            bool(causal),
            out=out,
        )

    o = torch.ops.fish_scales_ops.mxfp8_attn_fwd(
        q_fp8,
        q_scales,
        k_fp8,
        k_scales,
        v_fp8,
        v_scales,
        float(softmax_scale),
        bool(causal),
    )
    if out is not None:
        out.copy_(o)
        return out
    return o


def _ue8m0_pack(log2_scale: torch.Tensor) -> torch.Tensor:
    e = log2_scale.clamp(-127, 127).round().to(torch.int32)
    return (e + 127).to(torch.uint8)


def pre_quantize_q(q_bf16: torch.Tensor, q_tile_rows: int = 16, block: int = 32):
    if q_bf16.dim() != 4:
        raise ValueError(f"pre_quantize_q expects 4D [B, S, H, D], got shape {tuple(q_bf16.shape)}")
    B, S, H, D = q_bf16.shape
    if q_tile_rows <= 0 or S % q_tile_rows != 0:
        raise ValueError(f"S={S} must be a multiple of positive q_tile_rows={q_tile_rows}")
    if block <= 0 or D % block != 0:
        raise ValueError(f"D={D} must be a multiple of positive block={block}")
    n_tiles, n_kblk = S // q_tile_rows, D // block
    if B == 0 or S == 0 or H == 0 or D == 0:
        return (
            torch.empty((B, S, H, D), dtype=torch.float8_e4m3fn, device=q_bf16.device),
            torch.empty((B, n_tiles, H, n_kblk), dtype=torch.uint8, device=q_bf16.device),
        )
    t6 = q_bf16.float().reshape(B, n_tiles, q_tile_rows, H, n_kblk, block)
    amax = t6.abs().amax(dim=(2, 5)).clamp_min(1e-30)
    log2_s = torch.ceil(torch.log2(amax / FP8_E4M3_MAX))
    sc = _ue8m0_pack(log2_s).contiguous()
    sf = torch.pow(2.0, log2_s.to(torch.float32))
    fp8 = (
        (t6 / sf.unsqueeze(2).unsqueeze(5))
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape(B, S, H, D)
        .contiguous()
    )
    return fp8, sc


def pre_quantize_k(k_bf16: torch.Tensor, kv_tile_rows: Optional[int] = None, block: int = 32):
    if kv_tile_rows is None:
        D = k_bf16.size(-1)
        if D not in _BC_BY_D:
            raise ValueError(f"no default kv_tile_rows for D={D}; pass explicitly")
        kv_tile_rows = _BC_BY_D[D]
    return pre_quantize_q(k_bf16, q_tile_rows=kv_tile_rows, block=block)


def pre_quantize_v(v_bf16: torch.Tensor, kv_tile_rows: Optional[int] = None, block: int = 32):
    if v_bf16.dim() != 4:
        raise ValueError(f"pre_quantize_v expects 4D [B, S, H, D], got shape {tuple(v_bf16.shape)}")
    B, S, H, D = v_bf16.shape
    if kv_tile_rows is None:
        if D not in _BC_BY_D:
            raise ValueError(f"no default kv_tile_rows for D={D}; pass explicitly")
        kv_tile_rows = _BC_BY_D[D]
    if kv_tile_rows <= 0 or S % kv_tile_rows != 0:
        raise ValueError(f"S={S} must be a multiple of positive kv_tile_rows={kv_tile_rows}")
    if block <= 0 or kv_tile_rows % block != 0:
        raise ValueError(f"kv_tile_rows={kv_tile_rows} must be a multiple of positive block={block}")
    n_tiles, n_kblk = S // kv_tile_rows, kv_tile_rows // block
    if B == 0 or S == 0 or H == 0 or D == 0:
        return (
            torch.empty((B, D, H, S), dtype=torch.float8_e4m3fn, device=v_bf16.device),
            torch.empty((B, H, n_tiles, n_kblk), dtype=torch.uint8, device=v_bf16.device),
        )
    V_bdhs = v_bf16.permute(0, 3, 2, 1).contiguous()
    V_t6 = V_bdhs.view(B, D, H, n_tiles, n_kblk, block)
    amax = V_t6.float().abs().amax(dim=(1, 5)).clamp_min(1e-30)
    log2_s = torch.ceil(torch.log2(amax / FP8_E4M3_MAX))
    sb = _ue8m0_pack(log2_s)
    sf = torch.pow(2.0, log2_s.to(torch.float32))
    sc = sf.unsqueeze(1).unsqueeze(-1)
    V_q = (V_t6.float() / sc).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    V_t = V_q.reshape(B, D, H, S).contiguous()
    Vs = sb.permute(0, 2, 1, 3).contiguous()
    return V_t, Vs
