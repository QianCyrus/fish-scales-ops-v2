"""In-process PyTorch FP32/FP64 reference implementations for all operator families."""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F


_SQRT1_2_F32 = float(torch.tensor(0x3F3504F3, dtype=torch.int32).view(torch.float32).item())


def gelu_erf(x: torch.Tensor) -> torch.Tensor:
    """Exact erf-GELU matching ``dense_gelu_erf`` in float32/float64."""
    return (0.5 * x) * (1.0 + torch.erf(x * _SQRT1_2_F32))


def ref_dense_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    activation: str | None = None,
    dtype: torch.dtype = torch.float64,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """FP32/FP64 reference for ``fso.dense.linear`` (with bias / erf-GELU / residual)."""
    acc = x.to(dtype) @ w.to(dtype).t()
    if bias is not None:
        acc = acc + bias.to(dtype)
    if activation == "gelu_erf":
        acc = gelu_erf(acc)
    elif activation is not None:
        raise ValueError(f"Unsupported activation {activation!r}")
    if residual is not None:
        acc = acc + residual.to(dtype)
    return acc.to(out_dtype)


def _unpack_sm100_scales_u8(packed_i32: torch.Tensor, g: int, n: int, k: int) -> torch.Tensor:
    num_kp = k // 128
    p = packed_i32.detach().cpu().reshape(g, -1)
    r = torch.arange(n, dtype=torch.long) % 128
    m_blk = torch.arange(n, dtype=torch.long) // 128
    base = m_blk * (num_kp * 128) + (r % 32) * 4 + (r // 32)
    kp = torch.arange(num_kp, dtype=torch.long)
    idx = base[:, None] + kp[None, :] * 128  # [n, num_kp]
    w = p[:, idx].to(torch.int64) & 0xFFFFFFFF
    bytes_u8 = torch.stack([(w >> s) & 0xFF for s in (0, 8, 16, 24)], dim=-1).to(torch.uint8)
    return bytes_u8.reshape(g, n, k // 32)


def dequantize_moe_experts_fp64(experts) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize ``MoeExperts`` (MXFP8 or BSFP8) into ``(w13_f64, w2_f64)`` in ``[gate; up]`` order."""
    g, two_i, h = (int(v) for v in experts.w13.shape)
    inter = experts.inter
    dev = experts.w13.device

    if experts.kind == "bsfp8":
        w13_f = experts.w13.to(torch.float64)
        s13 = experts.sw13.to(torch.float64)
        w13_d = (
            w13_f.view(g, two_i // 128, 128, h // 128, 128)
            * s13.view(g, two_i // 128, 1, h // 128, 1)
        ).reshape(g, two_i, h)

        w2_f = experts.w2.to(torch.float64)
        s2 = experts.sw2.to(torch.float64)
        w2_d = (
            w2_f.view(g, h // 128, 128, inter // 128, 128)
            * s2.view(g, h // 128, 1, inter // 128, 1)
        ).reshape(g, h, inter)
        return w13_d, w2_d

    if experts.kind != "mxfp8":
        raise ValueError(f"Unsupported MoeExperts.kind={experts.kind!r}")

    major = int(experts.arch) // 10

    def _deq_mx(w_fp8: torch.Tensor, sw_i32: torch.Tensor) -> torch.Tensor:
        gg, nn, kk = (int(v) for v in w_fp8.shape)
        if major == 12:
            # sw_i32 is [G, K//128, N] int32 contiguous -> transpose to [G, N, K//128] -> uint8 [G, N, K//32]
            sw_u8 = sw_i32.permute(0, 2, 1).reshape(-1).contiguous().view(torch.uint8).reshape(gg, nn, kk // 32)
        else:
            sw_u8 = _unpack_sm100_scales_u8(sw_i32, gg, nn, kk).to(dev)
        exps = sw_u8.to(torch.int64) - 127
        sf = torch.ldexp(torch.ones((gg, nn, kk // 32), dtype=torch.float64, device=dev), exps)
        sf = torch.where(sw_u8 == 255, torch.full_like(sf, float("nan")), sf)
        wf = w_fp8.to(torch.float64).reshape(gg, nn, kk // 32, 32)
        return (wf * sf.unsqueeze(-1)).reshape(gg, nn, kk)

    w13_d = _deq_mx(experts.w13, experts.sw13)
    if experts.w13_interleaved:
        gate = w13_d[:, 0::2, :]
        up = w13_d[:, 1::2, :]
        w13_d = torch.cat([gate, up], dim=1)
    w2_d = _deq_mx(experts.w2, experts.sw2)
    return w13_d, w2_d


def ref_moe_layer(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float64,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference MoE layer in FP32/FP64 (``w13`` in ``[gate; up]`` order)."""
    m, h = int(hidden.shape[0]), int(hidden.shape[1])
    g, two_i, _ = (int(v) for v in w13.shape)
    inter = two_i // 2
    topk = int(topk_ids.shape[1])
    out = torch.zeros((m, h), dtype=dtype, device=hidden.device)
    if m == 0:
        return out.to(out_dtype)

    x_d = hidden.to(dtype)
    w13_d = w13.to(dtype)
    w2_d = w2.to(dtype)
    wts_d = topk_w.to(dtype)
    ids_cpu = topk_ids.detach().cpu().tolist()

    for tok in range(m):
        for slot in range(topk):
            eid = int(ids_cpu[tok][slot])
            if 0 <= eid < g:
                gu = x_d[tok] @ w13_d[eid].t()
                gate, up = gu[:inter], gu[inter:]
                act = F.silu(gate) * up
                down = act @ w2_d[eid].t()
                out[tok] = out[tok] + wts_d[tok, slot] * down

    if bias is not None:
        b_d = bias.to(dtype)
        if bias_scale is not None:
            out = out + b_d * bias_scale.reshape(-1, 1).to(dtype)
        else:
            out = out + b_d
    return out.to(out_dtype)


def ref_moe_layer_dequantized(
    hidden: torch.Tensor,
    experts,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float64,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize ``MoeExperts`` weights to FP64 and compute exact reference MoE output."""
    w13_d, w2_d = dequantize_moe_experts_fp64(experts)
    return ref_moe_layer(
        hidden,
        w13_d,
        w2_d,
        topk_ids,
        topk_w,
        bias=bias,
        bias_scale=bias_scale,
        dtype=dtype,
        out_dtype=out_dtype,
    )


def ref_attention_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    use_fp64: bool = False,
    top_left_causal: bool = True,
) -> torch.Tensor:
    """PyTorch SDPA / FP64 reference for contiguous attention ``[B, S, H, D]``."""
    b, sq, hq, d = q.shape
    sk = k.size(1)
    hkv = k.size(2)
    scale = (1.0 / math.sqrt(d)) if softmax_scale is None else float(softmax_scale)
    if sk == 0:
        return torch.zeros((b, sq, hq, d), dtype=torch.bfloat16, device=q.device)

    rep = hq // hkv
    if not use_fp64:
        kf = k.repeat_interleave(rep, dim=2) if rep > 1 else k
        vf = v.repeat_interleave(rep, dim=2) if rep > 1 else v
        if causal and (sq != sk or not top_left_causal):
            ii = torch.arange(sq, device=q.device).view(-1, 1)
            jj = torch.arange(sk, device=q.device).view(1, -1)
            hist = 0 if top_left_causal else (sk - sq)
            mask = torch.where(jj <= hist + ii, 0.0, float("-inf")).to(q.dtype)
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), kf.transpose(1, 2), vf.transpose(1, 2),
                attn_mask=mask, scale=scale, is_causal=False,
            )
        else:
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), kf.transpose(1, 2), vf.transpose(1, 2),
                is_causal=causal, scale=scale,
            )
        return out.transpose(1, 2).contiguous()

    qf = q.to(torch.float64).permute(0, 2, 1, 3)
    kf = (k.repeat_interleave(rep, dim=2) if rep > 1 else k).to(torch.float64).permute(0, 2, 1, 3)
    vf = (v.repeat_interleave(rep, dim=2) if rep > 1 else v).to(torch.float64).permute(0, 2, 1, 3)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if causal:
        ii = torch.arange(sq, device=q.device).unsqueeze(1)
        jj = torch.arange(sk, device=q.device).unsqueeze(0)
        hist = 0 if top_left_causal else (sk - sq)
        scores = scores.masked_fill((jj > hist + ii).unsqueeze(0).unsqueeze(0), float("-inf"))
    all_neg_inf = torch.isneginf(scores).all(dim=-1, keepdim=True)
    scores_safe = torch.where(all_neg_inf, torch.zeros_like(scores), scores)
    p = torch.softmax(scores_safe, dim=-1)
    p = torch.where(all_neg_inf, torch.zeros_like(p), p)
    return torch.matmul(p, vf).permute(0, 2, 1, 3).contiguous().to(torch.bfloat16)


def ref_attention_paged_prefill(
    q_list: Sequence[torch.Tensor],
    k_list: Sequence[torch.Tensor],
    v_list: Sequence[torch.Tensor],
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    use_fp64: bool = False,
) -> torch.Tensor:
    """PyTorch SDPA / FP64 reference for ragged/extend paged prefill."""
    outs = []
    for q, k, v in zip(q_list, k_list, v_list):
        o = ref_attention_prefill(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            softmax_scale=softmax_scale,
            causal=causal,
            use_fp64=use_fp64,
            top_left_causal=False,
        )
        outs.append(o.squeeze(0))
    return torch.cat(outs, dim=0).contiguous()


def ref_attention_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_lens: Sequence[int] | torch.Tensor,
    *,
    softmax_scale: float | None = None,
    use_fp64: bool = False,
) -> torch.Tensor:
    """PyTorch SDPA / FP64 reference for paged single-token decode ``[B, H_q, D]``."""
    b, hq, d = q.shape
    hkv = k.size(2)
    rep = hq // hkv
    scale = (1.0 / math.sqrt(d)) if softmax_scale is None else float(softmax_scale)
    sl_list = seq_lens.detach().cpu().tolist() if isinstance(seq_lens, torch.Tensor) else list(seq_lens)
    out = torch.zeros((b, hq, d), dtype=torch.bfloat16, device=q.device)
    for bi in range(b):
        sl = int(sl_list[bi])
        if sl <= 0:
            continue
        qb = q[bi : bi + 1].unsqueeze(1)
        kb = k[bi : bi + 1, :sl]
        vb = v[bi : bi + 1, :sl]
        if use_fp64:
            ob = ref_attention_prefill(qb, kb, vb, softmax_scale=scale, causal=False, use_fp64=True)
        else:
            if rep > 1:
                kb = kb.repeat_interleave(rep, dim=2)
                vb = vb.repeat_interleave(rep, dim=2)
            ob = F.scaled_dot_product_attention(
                qb.transpose(1, 2), kb.transpose(1, 2), vb.transpose(1, 2),
                is_causal=False, scale=scale,
            ).transpose(1, 2)
        out[bi] = ob.squeeze(1).squeeze(0)
    return out


def ref_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference fused ``(x + residual, rmsnorm(x + residual) * (w + offset))``."""
    res_acc = x.to(dtype) + residual.to(dtype)
    res_out = res_acc.to(torch.bfloat16)
    mean_sq = (res_acc * res_acc).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_sq + float(eps))
    normed = (res_acc * inv_rms * (norm_weight.to(dtype) + float(weight_offset))).to(torch.bfloat16)
    return normed, res_out


def ref_all_reduce(
    xs: Sequence[torch.Tensor],
    *,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Deterministic rank-ordered FP32 sum -> single RN bf16 round (+ optional RMSNorm)."""
    assert len(xs) >= 1
    acc = xs[0].float().clone()
    for xr in xs[1:]:
        acc = acc + xr.to(acc.device).float()
    reduced = acc.to(torch.bfloat16)
    if residual is not None and norm_weight is not None:
        return ref_rmsnorm(
            reduced,
            residual.to(reduced.device),
            norm_weight.to(reduced.device),
            eps=norm_eps,
            weight_offset=norm_weight_offset,
        )
    return reduced


def ref_reduce_scatter(
    xs: Sequence[torch.Tensor],
    rank: int,
    *,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Deterministic rank-ordered FP32 Reduce-Scatter for ``rank`` (+ optional RMSNorm)."""
    world = len(xs)
    m = int(xs[0].shape[0])
    assert m % world == 0
    chunk = m // world
    lo, hi = rank * chunk, (rank + 1) * chunk
    acc = xs[0][lo:hi].float().clone()
    for xr in xs[1:]:
        acc = acc + xr[lo:hi].to(acc.device).float()
    reduced = acc.to(torch.bfloat16)
    if residual is not None and norm_weight is not None:
        res_slice = residual if int(residual.shape[0]) == chunk else residual[lo:hi]
        return ref_rmsnorm(
            reduced,
            res_slice.to(reduced.device),
            norm_weight.to(reduced.device),
            eps=norm_eps,
            weight_offset=norm_weight_offset,
        )
    return reduced


__all__ = [
    "gelu_erf",
    "ref_dense_linear",
    "dequantize_moe_experts_fp64",
    "ref_moe_layer",
    "ref_moe_layer_dequantized",
    "ref_attention_prefill",
    "ref_attention_paged_prefill",
    "ref_attention_decode",
    "ref_rmsnorm",
    "ref_all_reduce",
    "ref_reduce_scatter",
]


def ref_rmsnorm_keel_tree(
    y_bf16: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    is_offset: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 emulation of keel's rmsnorm_quantize_kernel (keel kernels/fso/fso_api.cu:718-814, M < 512 variant),
    the norm keel's V2 backend runs after a projection today and the reference of the S1-D fused epilogue.

    Returns (s, out): s = RN_bf16(RN_f32(y + r)) (the updated residual) and out = RN_bf16(RN(RN(s * inv) * g)), with
    inv = rsqrt(div_rn(tot, N) + eps), g = RN(1 + w) when is_offset else w. tot follows the kernel's tree exactly:
    thread t (N / 8 threads) sums its 8 columns as (((0 + t0) + t1) + t2) + t3 with t_p = RN(s_2p^2 + s_2p+1^2) (both
    squares are exact in fp32 for bf16 s), then an xor butterfly 16, 8, 4, 2, 1 inside each warp, then the same
    butterfly over the N / 256 warp sums (other lanes +0.0). Every step is one IEEE fp32 operation (torch elementwise
    ops, no reductions), so the result is bit-exact except for rsqrt, which uses torch.rsqrt on the tensor's device
    (the kernel uses rsqrt.approx.f32; the tests check that both agree)."""
    M, N = int(y_bf16.shape[0]), int(y_bf16.shape[1])
    if N % 256 != 0:
        raise ValueError("N must be a multiple of 256")
    s = (y_bf16.float() + residual.float()).to(torch.bfloat16)
    x = s.float()
    sq = x * x
    t = sq[:, 0::2] + sq[:, 1::2]  # [M, N/2] = RN(s_2p^2 + s_2p+1^2)
    t = t.reshape(M, N // 8, 4)
    part = ((t[..., 0] + 0.0) + t[..., 1]) + t[..., 2]
    part = part + t[..., 3]  # [M, N/8] per-thread partials, thread order = column order

    def butterfly(v: torch.Tensor) -> torch.Tensor:  # v [M, W, 32] -> every lane holds the warp total
        lanes = torch.arange(32, device=v.device)
        for off in (16, 8, 4, 2, 1):
            v = v + v[..., lanes ^ off]
        return v

    nthreads = N // 8
    warp_tot = butterfly(part.reshape(M, nthreads // 32, 32))[..., 0]  # [M, nwarps]
    lanes32 = torch.zeros((M, 1, 32), dtype=torch.float32, device=x.device)
    lanes32[:, 0, : nthreads // 32] = warp_tot
    tot = butterfly(lanes32)[:, 0, 0]  # [M]
    # div.rn.f32(tot, N): torch divides by a Python scalar as a multiply by its reciprocal, so divide in float64 and
    # round once (exact for N = 2048; for N = 2560 = 5 * 2^9 the float64 quotient is never within 2^-53 of a float32
    # rounding boundary, so the double rounding equals div.rn.f32).
    q = (tot.double() / float(N)).float()
    inv = torch.rsqrt(q + eps)
    w = norm_weight.float().reshape(1, N)
    g = (1.0 + w) if is_offset else w
    out = ((x * inv.reshape(M, 1)) * g).to(torch.bfloat16)
    return s, out


# -----------------------------------------------------------------------------
# S2 (H200 dense SwiGLU; spec ~/fso-work/opt/specs/S2-h200-fused-swiglu.md section 6.2)
# -----------------------------------------------------------------------------

def ref_gate_up_swiglu_quant_sm90(xq, sx, w, sw, silu_form=None):
    """Bitwise reference of fish_scales_ops._dense_swiglu.gate_up_swiglu_quant (and of the fused kernel): the unfused
    V2 path, gu = linear_fp8(xq, w, sx, sw) (bf16 [M, 2I]) then the standalone SiLU * up + 1x128 quantize with keel's
    numerics (silu_form None = keel's for this M). Returns (hq, hs, gu)."""
    from fish_scales_ops import _dense_swiglu as dsw
    from fish_scales_ops._ops.dense import linear_fp8

    gu = linear_fp8(xq, w, sx, sw)
    hq, hs = dsw.silu_mul_quantize_1x128(gu, silu_form)
    return hq, hs, gu


def ref_silu_mul_fp64(gu: torch.Tensor) -> torch.Tensor:
    """Math reference h64 = silu(g) * u in float64 from the same bf16 gu [M, 2I] (g = gu[:, :I], u = gu[:, I:])."""
    inter = gu.shape[1] // 2
    g = gu[:, :inter].to(torch.float64)
    u = gu[:, inter:].to(torch.float64)
    return g * torch.sigmoid(g) * u


def dequant_1x128_fp64(hq: torch.Tensor, hs: torch.Tensor) -> torch.Tensor:
    """hq [M, I] e4m3 times its 1x128 fp32 scales in float64; hs [align4(M), I/128] follows activation contract v1
    (hs[m, j] is the scale of row m, group j; the M-fastest view fso.dense.quantize_activation returns)."""
    M, inter = hq.shape
    s = hs[:M].to(torch.float64)  # [M, I/128]
    return (hq.to(torch.float64).reshape(M, inter // 128, 128) * s.unsqueeze(-1)).reshape(M, inter)
