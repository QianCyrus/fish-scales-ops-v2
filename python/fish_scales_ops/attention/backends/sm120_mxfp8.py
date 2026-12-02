"""SM120 MXFP8 FlashAttention — contiguous prefill entrypoint (exact 0.3.0 contract)."""
from __future__ import annotations

import math
from typing import Optional

import torch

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
    _require_sm120("mxfp8_fwd")
    assert q_fp8.dtype == torch.float8_e4m3fn, "q_fp8 must be float8_e4m3fn"
    assert k_fp8.dtype == torch.float8_e4m3fn, "k_fp8 must be float8_e4m3fn"
    assert v_fp8.dtype == torch.float8_e4m3fn, "v_fp8 must be float8_e4m3fn"
    assert q_scales.dtype == torch.uint8 and k_scales.dtype == torch.uint8
    assert v_scales.dtype == torch.uint8

    B, Sq, H_q, D = q_fp8.shape
    Sk = k_fp8.size(1)
    H_kv = k_fp8.size(2)
    assert k_fp8.shape == (B, Sk, H_kv, D), "K must be [B,Sk,H_kv,D]"
    assert v_fp8.shape == (B, D, H_kv, Sk), "V must be [B,D,H_kv,Sk] (pre-transposed)"
    assert H_q % H_kv == 0, f"H_q ({H_q}) must be a multiple of H_kv ({H_kv}) for GQA"
    if D not in _BC_BY_D:
        raise RuntimeError(f"SM120 MXFP8 kernel supports head_dim in {sorted(_BC_BY_D)} (got D={D})")
    bc = _BC_BY_D[D]
    assert Sq % 64 == 0 and Sk % bc == 0, f"D={D} requires Sq%64==0 and Sk%{bc}==0 (got Sq={Sq}, Sk={Sk})"

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D)

    o = torch.ops.fish_scales_ops.mxfp8_attn_fwd(
        q_fp8.contiguous(), q_scales.contiguous(),
        k_fp8.contiguous(), k_scales.contiguous(),
        v_fp8.contiguous(), v_scales.contiguous(),
        float(softmax_scale), bool(causal),
    )
    if out is not None:
        out.copy_(o)
        return out
    return o


def _ue8m0_pack(log2_scale: torch.Tensor) -> torch.Tensor:
    e = log2_scale.clamp(-127, 127).round().to(torch.int32)
    return (e + 127).to(torch.uint8)


def pre_quantize_q(q_bf16: torch.Tensor, q_tile_rows: int = 16, block: int = 32):
    B, S, H, D = q_bf16.shape
    n_tiles, n_kblk = S // q_tile_rows, D // block
    fp8 = torch.empty_like(q_bf16, dtype=torch.float8_e4m3fn)
    sc = torch.empty(B, n_tiles, H, n_kblk, dtype=torch.uint8, device=q_bf16.device)
    for b in range(B):
        for h in range(H):
            for qt in range(n_tiles):
                tile = q_bf16[b, qt * q_tile_rows : (qt + 1) * q_tile_rows, h, :].float()
                t3 = tile.reshape(q_tile_rows, n_kblk, block)
                amax = t3.abs().amax(dim=(0, 2)).clamp_min(1e-30)
                log2_s = torch.ceil(torch.log2(amax / FP8_E4M3_MAX))
                sb = _ue8m0_pack(log2_s)
                sf = torch.pow(torch.tensor(2.0, device=q_bf16.device), log2_s.to(torch.float32))
                q = (t3 / sf.view(1, -1, 1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).reshape(q_tile_rows, D)
                fp8[b, qt * q_tile_rows : (qt + 1) * q_tile_rows, h, :] = q
                sc[b, qt, h, :] = sb
    return fp8, sc


def pre_quantize_k(k_bf16: torch.Tensor, kv_tile_rows: Optional[int] = None, block: int = 32):
    if kv_tile_rows is None:
        D = k_bf16.size(-1)
        if D not in _BC_BY_D:
            raise ValueError(f"no default kv_tile_rows for D={D}; pass explicitly")
        kv_tile_rows = _BC_BY_D[D]
    return pre_quantize_q(k_bf16, q_tile_rows=kv_tile_rows, block=block)


def pre_quantize_v(v_bf16: torch.Tensor, kv_tile_rows: Optional[int] = None, block: int = 32):
    B, S, H, D = v_bf16.shape
    if kv_tile_rows is None:
        if D not in _BC_BY_D:
            raise ValueError(f"no default kv_tile_rows for D={D}; pass explicitly")
        kv_tile_rows = _BC_BY_D[D]
    n_tiles, n_kblk = S // kv_tile_rows, kv_tile_rows // block
    V_bdhs = v_bf16.permute(0, 3, 2, 1).contiguous()
    V_t6 = V_bdhs.view(B, D, H, n_tiles, n_kblk, block)
    amax = V_t6.float().abs().amax(dim=(1, 5)).clamp_min(1e-30)
    log2_s = torch.ceil(torch.log2(amax / FP8_E4M3_MAX))
    sb = _ue8m0_pack(log2_s)
    sf = torch.pow(torch.tensor(2.0, device=v_bf16.device), log2_s.to(torch.float32))
    sc = sf.unsqueeze(1).unsqueeze(-1)
    V_q = (V_t6.float() / sc).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    V_t = V_q.reshape(B, D, H, S).contiguous()
    Vs = sb.permute(0, 2, 1, 3).contiguous()
    return V_t, Vs
