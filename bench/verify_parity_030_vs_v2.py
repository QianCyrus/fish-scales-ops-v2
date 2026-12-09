#!/usr/bin/env python3
"""Strict isolated-subprocess correctness parity verifier: FSO V2 vs FSO 0.3.0.

Runs every operator from the V1 benchmark suite + mandatory workload points on
identical deterministic inputs in two completely isolated Python subprocesses:
  1. Subprocess A (--fso-030-path) computes outputs + FP32/BF16 references and saves them.
  2. Subprocess B (--fso-v2-path) computes outputs on the exact same inputs and compares
     directly against BOTH 0.3.0 outputs AND FP32/BF16 references:
       - cos_v2_030, rel_l2_v2_030, max_abs_v2_030, exact_bit_match
       - cos_030_ref, cos_v2_ref, cos_delta = cos_v2_ref - cos_030_ref

B300 Exclusive_Process safe: parent process NEVER imports torch or creates any
CUDA context before spawning worker subprocesses; CPU comparison runs only after
both workers have exited.

Usage:
    python3 bench/verify_parity_030_vs_v2.py \
        --fso-030-path /home/aniya/fish-scales-ops/python \
        --fso-v2-path /home/aniya/fish-scales-ops-v2/python \
        --out parity_h200.json
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import socket
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "gemm", "python"))
import serving_cases  # noqa: E402
from _bench_common import (  # noqa: E402
    collect_fso_build_info,
    detect_flock_context,
    full_cmdline,
    resolve_provenance,
)


def _same_bits(a, b) -> bool:
    import torch

    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    a, b = a.contiguous(), b.contiguous()
    if a.dtype == torch.float8_e4m3fn:
        return bool(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
    if a.dtype == torch.bfloat16:
        return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))
    if a.dtype == torch.float32:
        return bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))
    return bool(torch.equal(a, b))


def _cos(a, b) -> float:
    import torch.nn.functional as F

    af, bf = a.double().flatten(), b.double().flatten()
    if af.numel() == 0:
        return 1.0
    if float(af.abs().max().item()) == 0.0 and float(bf.abs().max().item()) == 0.0:
        return 1.0
    val = float(F.cosine_similarity(af, bf, dim=0).item())
    return max(-1.0, min(1.0, val))


def _rel_l2(a, b) -> float:
    import torch

    af, bf = a.float().flatten(), b.float().flatten()
    den = float(torch.linalg.vector_norm(bf).item())
    num = float(torch.linalg.vector_norm(af - bf).item())
    return num / den if den > 0 else num


def _max_abs(a, b) -> float:
    if a.numel() == 0:
        return 0.0
    return float((a.float() - b.float()).abs().max().item())


def _fp32_linear_ref(x, w, bias=None, residual=None, activation=None):
    import torch
    import torch.nn.functional as F

    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        y = x.float() @ w.float().T
        if bias is not None:
            y = y + bias.float()
        if activation == "gelu_erf":
            y = F.gelu(y, approximate="none")
        elif activation == "silu":
            y = F.silu(y)
        if residual is not None:
            y = y + residual.float()
        return y
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def _make_routing(M, E, topk, routing="uniform", skew_s=None, bucket=None, live=None, ep_size=1, seed=None):
    import torch

    if routing == "padded":
        B, L = int(bucket), int(live)
        ids_live, w_live = _make_routing(L, E, topk, routing="uniform", seed=seed)
        ids = torch.full((B, topk), -1, dtype=torch.int32, device="cuda")
        ws = torch.zeros((B, topk), dtype=torch.float32, device="cuda")
        ids[:L] = ids_live
        ws[:L] = w_live
        return ids, ws
    if routing == "ep":
        E_global = E * ep_size
        ids, ws = _make_routing(M, E_global, topk, routing="uniform", seed=seed)
        mask = ids >= E
        ids = ids.masked_fill(mask, -1)
        ws = ws.masked_fill(mask, 0.0)
        return ids, ws
    g = torch.Generator(device="cuda").manual_seed(int(seed) if seed is not None else (M * 7919 + 3))
    if routing == "skew":
        perm = torch.randperm(E, generator=g, device="cuda")
        ranks = torch.arange(E, dtype=torch.float64, device="cuda")
        probs = (ranks + 1.0).pow(-float(skew_s))
        probs = probs / probs.sum()
        p_exp = torch.empty(E, dtype=torch.float64, device="cuda")
        p_exp[perm] = probs
        idx = torch.multinomial(p_exp.expand(M, E), topk, replacement=False, generator=g).to(torch.int32)
    else:
        scores = torch.rand(M, E, generator=g, device="cuda")
        idx = scores.topk(topk, dim=-1).indices.to(torch.int32)
    raw = torch.rand(M, topk, generator=g, device="cuda") + 0.1
    ws = (raw / raw.sum(dim=-1, keepdim=True)).to(torch.float32)
    return idx.contiguous(), ws.contiguous()


def _moe_fp32_ref(hidden, w13, w2, topk_ids, topk_w):
    import torch
    import torch.nn.functional as F

    M, H = hidden.shape
    E, two_I, _ = w13.shape
    I = two_I // 2
    out = torch.zeros(M, H, dtype=torch.float32, device=hidden.device)
    hf = hidden.float()
    for e in range(E):
        tok_idx, slot_idx = (topk_ids == e).nonzero(as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        x_e = hf[tok_idx]
        gu = x_e @ w13[e].float().T
        gate, up = gu[:, :I], gu[:, I:]
        act = F.silu(gate) * up
        y_e = act @ w2[e].float().T
        out.index_add_(0, tok_idx, y_e * topk_w[tok_idx, slot_idx].unsqueeze(-1))
    return out


def _dequant_mxfp8_contract(yq, sy, sm_major: int):
    """Dequantize activation-contract v1 (yq [M, N] fp8, sy int32) -> fp32 [M, N]."""
    import torch

    M, N = int(yq.shape[0]), int(yq.shape[1])
    kb = N // 128
    if sm_major == 12:
        words = sy[:M, :kb].contiguous()
    else:
        m_idx = torch.arange(M, device=sy.device, dtype=torch.long).unsqueeze(1)
        kp_idx = torch.arange(kb, device=sy.device, dtype=torch.long).unsqueeze(0)
        word_idx = ((m_idx // 128) * kb + kp_idx) * 128 + (m_idx % 32) * 4 + (m_idx % 128) // 32
        words = sy[word_idx].contiguous()
    scale_u8 = words.view(torch.uint8)  # [M, N // 32]
    scales = torch.ldexp(torch.ones_like(scale_u8, dtype=torch.float32), scale_u8.to(torch.int32) - 127)
    return (yq.float().view(M, N // 32, 32) * scales.unsqueeze(-1)).reshape(M, N)


def _run_all_ops(dump_dir: str) -> list[dict]:
    import torch
    import torch.nn.functional as F
    import fish_scales_ops as fso

    cap = torch.cuda.get_device_capability(0)
    sm_major, sm_minor = cap
    sm = sm_major * 10 + sm_minor
    device = torch.device("cuda")
    records: list[dict] = []

    def record(
        op_family: str,
        op_name: str,
        case_id: str,
        out_t,
        ref_t=None,
        tol_cos_030: float = 0.9999,
        tol_rel_l2_030: float = 0.015,
        extra_tensors: dict | None = None,
    ):
        key = f"{op_family}__{op_name}__{case_id}".replace("/", "_").replace(" ", "_").replace("=", "_")
        payload = {"out": out_t.detach().cpu()}
        if extra_tensors:
            for k, v in extra_tensors.items():
                payload[f"extra_{k}"] = v.detach().cpu()
        torch.save(payload, os.path.join(dump_dir, f"{key}.pt"))
        cos_ref = _cos(out_t, ref_t) if ref_t is not None else None
        rel_l2_ref = _rel_l2(out_t, ref_t) if ref_t is not None else None
        has_nan = bool(torch.isnan(out_t.float()).any().item() or torch.isinf(out_t.float()).any().item())
        records.append({
            "key": key,
            "op_family": op_family,
            "op_name": op_name,
            "case_id": case_id,
            "dtype": str(out_t.dtype),
            "shape": list(out_t.shape),
            "cos_ref": cos_ref if (cos_ref is not None and math.isfinite(cos_ref)) else None,
            "rel_l2_ref": rel_l2_ref if (rel_l2_ref is not None and math.isfinite(rel_l2_ref)) else None,
            "has_nan_inf": has_nan,
            "tol_cos_030": tol_cos_030,
            "tol_rel_l2_030": tol_rel_l2_030,
        })

    # =========================================================================
    # 1. Quantization & MoE Router TopK operators
    # =========================================================================
    for M, K in [(1, 2560), (64, 2560), (512, 9728), (4096, 4096)]:
        torch.manual_seed(M * 1009 + K * 17)
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.5
        use_ue8m0 = sm_major >= 10
        xq, sx = fso.compat.quantize_1x128_fp8(x, use_ue8m0=use_ue8m0)
        record("quant", "quantize_1x128_fp8", f"{M}x{K}", xq.float(), extra_tensors={"scale": sx})
        if sm_major in (10, 12):
            xqp, sxp = fso.compat.quantize_1x128_fp8_packed(x)
            record("quant", "quantize_1x128_fp8_packed", f"{M}x{K}", xqp.float(), extra_tensors={"scale": sxp})
            xqm, sxm = fso.compat.quantize_1x32_fp8(x)
            record("quant", "quantize_1x32_fp8", f"{M}x{K}", xqm.float(), extra_tensors={"scale": sxm})

    for N, K in [(6144, 2560), (2560, 9728), (4096, 4096)]:
        torch.manual_seed(N * 31 + K)
        w = torch.randn(N, K, dtype=torch.bfloat16, device=device) / (K ** 0.5)
        wq, sw = fso.compat.quantize_128x128_fp8(w)
        record("quant", "quantize_128x128_fp8", f"{N}x{K}", wq.float(), extra_tensors={"scale": sw})

    if sm_major in (10, 12):
        for M, K2 in [(1, 19456), (64, 19456), (512, 19456)]:
            torch.manual_seed(M * 97 + K2)
            gu = torch.randn(M, K2, dtype=torch.bfloat16, device=device) * 0.5
            hq, sh = fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu)
            record("quant", "silu_chunk_mul_quantize_1x32_fp8", f"{M}x{K2}", hq.float(), extra_tensors={"scale": sh})

    for E in (128, 256):
        for M in (1, 64, 512):
            torch.manual_seed(M * 131 + E)
            logits = torch.randn(M, E, dtype=torch.bfloat16, device=device)
            ids_l, ws_l, _ = fso.compat.moe_topk_from_logits(logits, 8, renormalize=True)
            record("quant", "moe_topk_from_logits", f"E{E}_M{M}", ws_l, extra_tensors={"ids": ids_l},
                   tol_cos_030=0.99999, tol_rel_l2_030=1e-3)

            torch.manual_seed(M * 137 + E)
            h_r = torch.randn(M, 2048, dtype=torch.bfloat16, device=device) * 0.5
            w_r = torch.randn(E, 2048, dtype=torch.bfloat16, device=device) / (2048 ** 0.5)
            ids_r, ws_r, _ = fso.compat.moe_router_topk(h_r, w_r, 8, renormalize=True)
            record("quant", "moe_router_topk", f"E{E}_M{M}", ws_r, extra_tensors={"ids": ids_r},
                   tol_cos_030=0.9999, tol_rel_l2_030=5e-3)

    # =========================================================================
    # 2. Dense GEMM (compat: linear_fp8 BSFP8 & linear_mxfp8 MXFP8)
    #    Includes Qwen3-4B, Cubic, AND Qwen3.5-35B-A3B projections at M=1,256
    # =========================================================================
    dense_shapes = [
        ("wqkv_4b", 1, 6144, 2560),
        ("wqkv_4b", 16, 6144, 2560),
        ("wqkv_4b", 64, 6144, 2560),
        ("gate_up_4b", 512, 19456, 2560),
        ("down_4b", 128, 2560, 9728),
        ("down_4b", 2048, 2560, 9728),
        # Qwen3.5-35B-A3B projections at M = 1, 256
        ("wqkv_gated_35a3", 1, 9216, 2048),
        ("wqkv_gated_35a3", 256, 9216, 2048),
        ("wo_35a3", 1, 2048, 4096),
        ("wo_35a3", 256, 2048, 4096),
        ("gdn_in_proj_35a3", 1, 12288, 2048),
        ("gdn_in_proj_35a3", 256, 12288, 2048),
        ("gdn_out_proj_35a3", 1, 2048, 4096),
        ("gdn_out_proj_35a3", 256, 2048, 4096),
        ("shared_gate_up_35a3", 1, 1024, 2048),
        ("shared_gate_up_35a3", 256, 1024, 2048),
        ("shared_down_35a3", 1, 2048, 512),
        ("shared_down_35a3", 256, 2048, 512),
        ("cubic", 4096, 4096, 4096),
    ]
    for tag, M, N, K in dense_shapes:
        torch.manual_seed(M * 1009 + N * 17 + K)
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.1
        w = torch.randn(N, K, dtype=torch.bfloat16, device=device) / (K ** 0.5)
        ref = _fp32_linear_ref(x, w)

        xq, sxq = fso.compat.quantize_1x128_fp8(x, use_ue8m0=(sm_major >= 10))
        sxqp = fso.compat.repack_fp8_act_scales(sxq) if sm_major >= 10 else sxq
        wq, swq = fso.compat.quantize_128x128_fp8(w)
        swqp = fso.compat.repack_fp8_wgt_scales(swq) if sm_major >= 10 else swq
        y_bs = fso.compat.linear_fp8(xq, wq, sxqp, swqp)
        record("dense_gemm", "linear_fp8_bsfp8", f"{tag}_{M}x{N}x{K}", y_bs, ref,
               tol_cos_030=0.9999, tol_rel_l2_030=0.015)

        if sm_major in (10, 12):
            xqm, sxqm = fso.compat.quantize_1x32_fp8(x)
            wqm, swqm = fso.compat.quantize_1x32_fp8(w)
            y_mx = fso.compat.linear_mxfp8(xqm, wqm, sxqm, swqm)
            record("dense_gemm", "linear_mxfp8", f"{tag}_{M}x{N}x{K}", y_mx, ref,
                   tol_cos_030=0.9999, tol_rel_l2_030=0.015)

    # =========================================================================
    # 3. Dense MLP Forward (Qwen3-4B SwiGLU block)
    # =========================================================================
    torch.manual_seed(0xC0FFEE)
    H_4B, I_4B = 2560, 9728
    wgu_bf = (torch.randn(2 * I_4B, H_4B, dtype=torch.bfloat16, device=device) / (H_4B ** 0.5)).contiguous()
    wd_bf = (torch.randn(H_4B, I_4B, dtype=torch.bfloat16, device=device) / (I_4B ** 0.5)).contiguous()
    wgu_bs, sgu_bs = fso.compat.quantize_128x128_fp8(wgu_bf)
    wd_bs, sd_bs = fso.compat.quantize_128x128_fp8(wd_bf)
    if sm_major >= 10:
        sgu_bs = fso.compat.repack_fp8_wgt_scales(sgu_bs)
        sd_bs = fso.compat.repack_fp8_wgt_scales(sd_bs)
        wgu_mx, sgu_mx = fso.compat.quantize_1x32_fp8(wgu_bf)
        wd_mx, sd_mx = fso.compat.quantize_1x32_fp8(wd_bf)

    for M in (1, 16, 64, 512, 2048):
        torch.manual_seed(M * 1009 + 7)
        x = torch.randn(M, H_4B, dtype=torch.bfloat16, device=device) * 0.5
        gu_ref = _fp32_linear_ref(x, wgu_bf)
        g_ref, u_ref = gu_ref.chunk(2, dim=-1)
        h_ref = F.silu(g_ref) * u_ref
        mlp_ref = h_ref @ wd_bf.float().T

        if sm_major >= 10:
            xq, sx = fso.compat.quantize_1x128_fp8_packed(x)
            gu = fso.compat.linear_fp8(xq, wgu_bs, sx, sgu_bs)
            g_, u_ = gu.chunk(2, dim=-1)
            h = F.silu(g_) * u_
            hq, sh = fso.compat.quantize_1x128_fp8_packed(h)
            y_bs = fso.compat.linear_fp8(hq, wd_bs, sh, sd_bs)
        else:
            xq, sx = fso.compat.quantize_1x128_fp8(x, use_ue8m0=False)
            gu = fso.compat.linear_fp8(xq, wgu_bs, sx, sgu_bs)
            g_, u_ = gu.chunk(2, dim=-1)
            h = F.silu(g_) * u_
            hq, sh = fso.compat.quantize_1x128_fp8(h, use_ue8m0=False)
            y_bs = fso.compat.linear_fp8(hq, wd_bs, sh, sd_bs)
        record("dense_mlp", "mlp_fwd_bsfp8", f"M{M}", y_bs, mlp_ref,
               tol_cos_030=0.9995, tol_rel_l2_030=0.025)

        if sm_major in (10, 12):
            xq, sx = fso.compat.quantize_1x32_fp8(x)
            gu = fso.compat.linear_mxfp8(xq, wgu_mx, sx, sgu_mx)
            hq, sh = fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu)
            y_mx = fso.compat.linear_mxfp8(hq, wd_mx, sh, sd_mx)
            record("dense_mlp", "mlp_fwd_mxfp8", f"M{M}", y_mx, mlp_ref,
                   tol_cos_030=0.9995, tol_rel_l2_030=0.025)

    # =========================================================================
    # 4. Dense High-Level API (fso.dense.linear + epilogues + linear_quantized)
    #    - Audio Tower ALL 7 roles at M = 78, 533, 1079
    #    - Issue #12 LLM roles (qkv, o)
    #    - Qwen3.5-35B-A3B dense projections at M = 1, 256
    # =========================================================================
    fmt = "mxfp8" if sm_major in (10, 12) else "bsfp8"
    dense_api_cases = []
    # Audio Tower: all 7 roles x M in (78, 533, 1079)
    tower_roles = [
        ("q",        1280, 1280, True,  False, None),
        ("out_proj", 1280, 1280, True,  True,  None),
        ("fc1",      5120, 1280, True,  False, "gelu_erf"),
        ("fc2",      1280, 5120, True,  True,  None),
        ("conv_out", 1280, 7680, False, False, None),
        ("proj1",    1280, 1280, True,  False, "gelu_erf"),
        ("proj2",    2048, 1280, True,  False, None),
    ]
    for role, N, K, has_b, has_r, act in tower_roles:
        for M in (78, 533, 1079):
            dense_api_cases.append((f"tower_{role}", M, N, K, has_b, has_r, act))

    # Issue #12 LLM roles
    dense_api_cases.extend([
        ("llm_qkv", 1, 2560 if sm_major == 12 else 5120, 2048, False, False, None),
        ("llm_qkv", 32, 2560 if sm_major == 12 else 5120, 2048, False, False, None),
        ("llm_o", 48, 2048, 2048 if sm_major == 12 else 4096, False, False, None),
        ("llm_o", 2048, 2048, 2048 if sm_major == 12 else 4096, False, False, None),
    ])

    # Qwen3.5-35B-A3B dense projections at M = 1, 256
    q35_dense_roles = [
        ("q35_wqkv_gated",     9216,  2048),
        ("q35_gdn_in_proj",    12288, 2048),
        ("q35_gdn_out_proj",   2048,  4096),
        ("q35_shared_gate_up", 1024,  2048),
        ("q35_shared_down",    2048,  512),
    ]
    for role, N, K in q35_dense_roles:
        for M in (1, 256):
            dense_api_cases.append((role, M, N, K, False, False, None))

    for role, M, N, K, has_b, has_r, act in dense_api_cases:
        torch.manual_seed(M * 1009 + N * 17 + K)
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.5
        w = torch.randn(N, K, dtype=torch.bfloat16, device=device) / (K ** 0.5)
        b = torch.randn(N, dtype=torch.bfloat16, device=device) * 0.1 if has_b else None
        r = torch.randn(M, N, dtype=torch.bfloat16, device=device) * 0.5 if has_r else None
        dw = fso.dense.prepare_weight(w, format=fmt)
        ref = _fp32_linear_ref(x, w, bias=b, residual=r, activation=act)

        y_epi = fso.dense.linear(x, dw, bias=b, residual=r, activation=act)
        record("dense_api", "dense_linear_epi", f"{role}_M{M}", y_epi, ref,
               tol_cos_030=0.9999, tol_rel_l2_030=0.015)

        xq, sx = fso.dense.quantize_activation(x)
        y_2b = fso.dense.linear(xq, dw, x_scale=sx, bias=b, residual=r, activation=act)
        record("dense_api", "dense_linear_epi_2b", f"{role}_M{M}", y_2b, ref,
               tol_cos_030=0.9999, tol_rel_l2_030=0.015)

        if act == "gelu_erf" and sm_major in (10, 12):
            yq, sy = fso.dense.linear_quantized(xq, dw, x_scale=sx, bias=b, activation=act)
            deq = _dequant_mxfp8_contract(yq, sy, sm_major)
            record("dense_api", "dense_linear_quantized", f"{role}_M{M}", deq, ref,
                   extra_tensors={"scale": sy, "yq_u8": yq.view(torch.uint8)},
                   tol_cos_030=0.999, tol_rel_l2_030=0.05)

    # =========================================================================
    # 5. MoE Layer & Grouped GEMM (Family B & C: uniform / shared / skew / padded / ep2 / grouped)
    # =========================================================================
    moe_models = [
        ("30a3", 128, 8, 2048, 768, 0, serving_cases.SKEW_S["qwen3-30a3"]),
        ("35a3", 256, 8, 2048, 512, 512, serving_cases.SKEW_S["qwen3.5-35a3"]),
    ]
    for fam, E_full, topk, H, I, shared_I, skew_s in moe_models:
        torch.manual_seed(42 + E_full)
        w13_full = (torch.randn(E_full, 2 * I, H, dtype=torch.bfloat16, device=device) / (H ** 0.5)).contiguous()
        w2_full = (torch.randn(E_full, H, I, dtype=torch.bfloat16, device=device) / (I ** 0.5)).contiguous()

        if sm_major == 9:
            w13_q, sw13_q = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w13_full)
            w2_q, sw2_q = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w2_full)

            def run_moe(h_in, ids_in, ws_in, ep_half=False):
                if ep_half:
                    E_loc = E_full // 2
                    return fso.compat.moe_layer_fp8_sm90(
                        h_in, w13_q[:E_loc], sw13_q[:E_loc], w2_q[:E_loc], sw2_q[:E_loc], ids_in, ws_in)
                return fso.compat.moe_layer_fp8_sm90(h_in, w13_q, sw13_q, w2_q, sw2_q, ids_in, ws_in)
        else:
            experts_full = fso.moe.prepare_experts(w13_full, w2_full, format="mxfp8")
            experts_ep2 = fso.moe.prepare_experts(w13_full[:E_full // 2], w2_full[:E_full // 2], format="mxfp8")

            def run_moe(h_in, ids_in, ws_in, ep_half=False):
                return fso.moe.layer(h_in, experts_ep2 if ep_half else experts_full, ids_in, ws_in)

        # Uniform
        for M in (1, 16, 64, 512, 2048):
            torch.manual_seed(M * 1009 + E_full)
            h_in = torch.randn(M, H, dtype=torch.bfloat16, device=device) * 0.5
            ids, ws = _make_routing(M, E_full, topk, routing="uniform")
            ref = _moe_fp32_ref(h_in, w13_full, w2_full, ids, ws)
            y = run_moe(h_in, ids, ws, ep_half=False)
            record("moe_layer", f"moe_{fam}_uniform", f"M{M}", y, ref,
                   tol_cos_030=0.999, tol_rel_l2_030=0.03)

        # Shared expert (Family C)
        if shared_I > 0:
            torch.manual_seed(777 + E_full)
            w13s = (torch.randn(2 * shared_I, H, dtype=torch.bfloat16, device=device) / (H ** 0.5)).contiguous()
            w2s = (torch.randn(H, shared_I, dtype=torch.bfloat16, device=device) / (shared_I ** 0.5)).contiguous()
            if sm_major == 9:
                w13s_q, s13s = fso.compat.quantize_128x128_fp8(w13s)
                w2s_q, s2s = fso.compat.quantize_128x128_fp8(w2s)
            else:
                w13s_q, s13s = fso.compat.quantize_1x32_fp8(w13s)
                w2s_q, s2s = fso.compat.quantize_1x32_fp8(w2s)

            for M in (1, 64, 512):
                torch.manual_seed(M * 1009 + E_full + 5)
                h_in = torch.randn(M, H, dtype=torch.bfloat16, device=device) * 0.5
                ids, ws = _make_routing(M, E_full, topk, routing="uniform")
                ref_r = _moe_fp32_ref(h_in, w13_full, w2_full, ids, ws)
                gus = h_in.float() @ w13s.float().T
                ref_s = (F.silu(gus[:, :shared_I]) * gus[:, shared_I:]) @ w2s.float().T
                y_r = run_moe(h_in, ids, ws, ep_half=False)
                if sm_major == 9:
                    xq, sx = fso.compat.quantize_1x128_fp8(h_in, use_ue8m0=False)
                    gu_s = fso.compat.linear_fp8(xq, w13s_q, sx, s13s)
                    g_, u_ = gu_s.chunk(2, dim=-1)
                    hq, sh = fso.compat.quantize_1x128_fp8(F.silu(g_) * u_, use_ue8m0=False)
                    y_s = fso.compat.linear_fp8(hq, w2s_q, sh, s2s)
                else:
                    xq, sx = fso.compat.quantize_1x32_fp8(h_in)
                    gu_s = fso.compat.linear_mxfp8(xq, w13s_q, sx, s13s)
                    hq, sh = fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu_s)
                    y_s = fso.compat.linear_mxfp8(hq, w2s_q, sh, s2s)
                record("moe_layer", f"moe_{fam}_shared", f"M{M}", y_r + y_s, ref_r + ref_s,
                       tol_cos_030=0.999, tol_rel_l2_030=0.03)

        # Skew
        for M in (64, 1024):
            torch.manual_seed(M * 1009 + E_full + 1)
            h_in = torch.randn(M, H, dtype=torch.bfloat16, device=device) * 0.5
            ids, ws = _make_routing(M, E_full, topk, routing="skew", skew_s=skew_s)
            ref = _moe_fp32_ref(h_in, w13_full, w2_full, ids, ws)
            y = run_moe(h_in, ids, ws, ep_half=False)
            record("moe_layer", f"moe_{fam}_skew", f"M{M}", y, ref,
                   tol_cos_030=0.999, tol_rel_l2_030=0.03)

        # Padded — explicitly includes (256, 1) along with (64, 16), (512, 1), (512, 128)
        for B_pad, L_live in ((64, 16), (256, 1), (512, 1), (512, 128)):
            torch.manual_seed(B_pad * 1009 + L_live * 13 + E_full)
            h_in = torch.randn(B_pad, H, dtype=torch.bfloat16, device=device) * 0.5
            ids, ws = _make_routing(B_pad, E_full, topk, routing="padded", bucket=B_pad, live=L_live)
            ref = _moe_fp32_ref(h_in, w13_full, w2_full, ids, ws)
            y = run_moe(h_in, ids, ws, ep_half=False)
            record("moe_layer", f"moe_{fam}_padded", f"B{B_pad}_L{L_live}", y, ref,
                   tol_cos_030=0.999, tol_rel_l2_030=0.03)

        # EP=2
        for M in (16, 512):
            torch.manual_seed(M * 1009 + E_full + 2)
            h_in = torch.randn(M, H, dtype=torch.bfloat16, device=device) * 0.5
            ids, ws = _make_routing(M, E_full // 2, topk, routing="ep", ep_size=2)
            ref = _moe_fp32_ref(h_in, w13_full[:E_full // 2], w2_full[:E_full // 2], ids, ws)
            y = run_moe(h_in, ids, ws, ep_half=True)
            record("moe_layer", f"moe_{fam}_ep2", f"M{M}", y, ref,
                   tol_cos_030=0.999, tol_rel_l2_030=0.03)

        # Grouped GEMM kernel-level (Blackwell, exact canonical V1 masked call)
        if sm_major in (10, 12):
            w13_g, sw13_g = fso.compat.quantize_moe_weights_1x32_fp8(w13_full)
            N_g, K_g = 2 * I, H
            for M in (16, 64, 512):
                torch.manual_seed(M * 1009 + E_full + 9)
                h_in = torch.randn(M, K_g, dtype=torch.bfloat16, device=device) * 0.5
                ids, _ws = _make_routing(M, E_full, topk, routing="uniform")
                m_cap = (M + 3) // 4 * 4
                expected_m = max(1, (M * topk + E_full - 1) // E_full)
                max_active = min(E_full, M * topk)
                want_slots = fso.compat.mxfp8_grouped_slot_possible(m_cap, N_g, K_g, E_full, max_active)
                want_ps = fso.compat.mxfp8_grouped_problem_shapes_consumed(m_cap, N_g, K_g, E_full, max_active)
                routing = fso.compat.moe_build_routing(
                    ids, E_full, m_cap, with_slots=want_slots,
                    problem_shapes_for=[(N_g, K_g)] if want_ps else None)
                masked_dev, row_map, slot_of_flat = routing[:3]
                slot_to_expert = routing[3] if want_slots else None
                problem_shapes = routing[-1][0] if want_ps else None
                a_fp8, sa = fso.compat.quantize_1x32_grouped_gather_fp8(
                    h_in, slot_of_flat, topk, E_full, m_cap)
                y_grp = fso.compat.linear_mxfp8_grouped_masked(
                    a_fp8, w13_g, sa, sw13_g, masked_dev, expected_m, max_active,
                    slot_to_expert, problem_shapes)
                rm = row_map.cpu().view(E_full, m_cap)
                mm = masked_dev.cpu()
                valid_y, valid_ref = [], []
                for e in range(E_full):
                    n_e = int(mm[e].item())
                    if n_e > 0:
                        # Canonicalize into deterministic (expert_id, token_id) order because
                        # moe_build_routing scatters tokens within each expert via GPU atomics.
                        tids = rm[e, :n_e].long()
                        order = torch.argsort(tids)
                        src = tids[order].to(device)
                        valid_y.append(y_grp[e, :n_e][order.to(device)])
                        valid_ref.append(h_in[src].float() @ w13_full[e].float().T)
                y_cat = torch.cat(valid_y, dim=0) if valid_y else y_grp[:0, :0]
                ref_cat = torch.cat(valid_ref, dim=0) if valid_ref else y_cat.float()
                record("moe_grouped", f"mxfp8_grouped_{fam}_gate_up", f"M{M}", y_cat, ref_cat,
                       tol_cos_030=0.9999, tol_rel_l2_030=0.015)

    # =========================================================================
    # 6. MXFP8 Attention (RTX 5090 sm_120 only)
    # =========================================================================
    if sm_major == 12:
        from fish_scales_ops.attention.backends import sm120_mxfp8 as fwd_bk
        from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk
        from fish_scales_ops.attention.backends import sm120_mxfp8_paged_prefill as pp_bk

        # 6a. Contiguous prefill
        for tag, B, S, Hq, Hkv, D, causal in [
            ("qwen3_4b_c", 1, 2048, 32, 8, 128, True),
            ("qwen3_4b_nc", 1, 2048, 32, 8, 128, False),
            ("llama3_70b_c", 2, 2048, 64, 8, 128, True),
            ("d256_c", 2, 2048, 16, 4, 256, True),
        ]:
            torch.manual_seed(B * 31 + S * 13 + Hq + D)
            q = torch.randn(B, S, Hq, D, dtype=torch.bfloat16, device=device) * 0.5
            k = torch.randn(B, S, Hkv, D, dtype=torch.bfloat16, device=device) * 0.5
            v = torch.randn(B, S, Hkv, D, dtype=torch.bfloat16, device=device) * 0.5
            scale = 1.0 / math.sqrt(D)
            q_fp8, q_sc = fwd_bk.pre_quantize_q(q)
            k_fp8, k_sc = fwd_bk.pre_quantize_k(k)
            v_fp8, v_sc = fwd_bk.pre_quantize_v(v)
            out_a = fwd_bk.mxfp8_fwd(q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc,
                                     softmax_scale=scale, causal=causal)
            rep = Hq // Hkv
            ref_a = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.repeat_interleave(rep, 2).transpose(1, 2),
                v.repeat_interleave(rep, 2).transpose(1, 2),
                is_causal=causal, scale=scale).transpose(1, 2).contiguous()
            record("attention", "mxfp8_prefill", tag, out_a, ref_a,
                   tol_cos_030=0.998, tol_rel_l2_030=0.06)

        # 6b. Paged decode — covers all mandatory (B, S) = (4,1024), (1,512), (16,2048), (4,4096)
        #     across all 5 FSO GQA head configs
        decode_parity_cases = [
            ("qwen3_4b_b4_s1024",     4, 1024, 32, 8, 128),
            ("qwen3_4b_b1_s512",      1,  512, 32, 8, 128),
            ("qwen3_4b_b16_s2048",   16, 2048, 32, 8, 128),
            ("qwen3_4b_b4_s4096",     4, 4096, 32, 8, 128),
            ("qwen3_30a3_b4_s1024",   4, 1024, 32, 4, 128),
            ("qwen3_30a3_b16_s2048", 16, 2048, 32, 4, 128),
            ("qwen3_32b_b4_s1024",    4, 1024, 64, 8, 128),
            ("qwen3_32b_b1_s512",     1,  512, 64, 8, 128),
            ("qwen3_32b_b16_s2048",  16, 2048, 64, 8, 128),
            ("qwen3_32b_b4_s4096",    4, 4096, 64, 8, 128),
            ("qwen35_35a3_b4_s1024",  4, 1024, 16, 2, 256),
            ("qwen35_35a3_b1_s512",   1,  512, 16, 2, 256),
            ("qwen35_35a3_b16_s2048",16, 2048, 16, 2, 256),
            ("d256_gqa4_b4_s1024",    4, 1024, 16, 4, 256),
            ("d256_gqa4_b4_s4096",    4, 4096, 16, 4, 256),
        ]
        for tag, B, KV, Hq, Hkv, D in decode_parity_cases:
            page_size = 64 if D == 128 else 128
            num_pages = KV // page_size
            torch.manual_seed(B * 31 + KV * 13 + Hq + D)
            q = torch.randn(B, Hq, D, dtype=torch.bfloat16, device=device) * 0.5
            k_full = torch.randn(B, KV, Hkv, D, dtype=torch.bfloat16, device=device) * 0.5
            v_full = torch.randn(B, KV, Hkv, D, dtype=torch.bfloat16, device=device) * 0.5
            scale = 1.0 / math.sqrt(D)
            q_fp8, q_sc = dec_bk.quantize_q_grouped(q, Hkv)
            Kc, k_cs, Vc, v_cs = dec_bk.quantize_kv_to_paged(k_full, v_full, page_size)
            Kp = Kc.reshape(B * num_pages, page_size, Hkv, D).contiguous()
            Vp = Vc.reshape(B * num_pages, D, Hkv, page_size).contiguous()
            bt = torch.arange(B * num_pages, dtype=torch.int32, device=device).reshape(B, num_pages)
            sl = torch.full((B,), KV, dtype=torch.int32, device=device)
            plan = dec_bk.plan_decode_paged(B=B, H_q=Hq, H_kv=Hkv, D=D, max_blocks=num_pages)
            out_d = plan.run(q_fp8, q_sc, Kp, k_cs, Vp, v_cs, bt, sl, softmax_scale=scale)
            rep = Hq // Hkv
            ref_d = F.scaled_dot_product_attention(
                q.unsqueeze(1).transpose(1, 2),
                k_full.repeat_interleave(rep, 2).transpose(1, 2),
                v_full.repeat_interleave(rep, 2).transpose(1, 2),
                scale=scale).transpose(1, 2).squeeze(1).contiguous()
            record("attention", "mxfp8_decode_paged", tag, out_d, ref_d,
                   tol_cos_030=0.998, tol_rel_l2_030=0.06)

        # 6c. Ragged paged prefill (extend)
        for tag, Hq, Hkv, D, q_lens, kv_hists in [
            ("mixed_d128", 32, 8, 128, [1, 17, 64, 256], [1024, 2048, 4096, 4096]),
            ("extend64_d256", 16, 4, 256, [64, 64, 64, 64], [4096, 4096, 4096, 4096]),
        ]:
            page_size = 32
            torch.manual_seed(777 + D)
            B = len(q_lens)
            total_kv = [ql + kh for ql, kh in zip(q_lens, kv_hists)]
            q_list = [torch.randn(ql, Hq, D, dtype=torch.bfloat16, device=device) * 0.5 for ql in q_lens]
            k_list = [torch.randn(tk, Hkv, D, dtype=torch.bfloat16, device=device) * 0.5 for tk in total_kv]
            v_list = [torch.randn(tk, Hkv, D, dtype=torch.bfloat16, device=device) * 0.5 for tk in total_kv]
            q_full = torch.cat(q_list, dim=0).contiguous()
            qo_indptr = torch.zeros(B + 1, dtype=torch.int32, device=device)
            qo_indptr[1:] = torch.tensor(q_lens, dtype=torch.int32, device=device).cumsum(0)
            scale = 1.0 / math.sqrt(D)

            padded_K, padded_V, pages_per_b, last_lens = [], [], [], []
            for kb, vb in zip(k_list, v_list):
                S_k = kb.size(0)
                n_p = max((S_k + page_size - 1) // page_size, 1)
                S_pad = n_p * page_size
                if S_pad > S_k:
                    kb = torch.cat([kb, torch.zeros(S_pad - S_k, Hkv, D, dtype=kb.dtype, device=device)], dim=0)
                    vb = torch.cat([vb, torch.zeros(S_pad - S_k, Hkv, D, dtype=vb.dtype, device=device)], dim=0)
                padded_K.append(kb.reshape(1, S_pad, Hkv, D))
                padded_V.append(vb.reshape(1, S_pad, Hkv, D))
                pages_per_b.append(n_p)
                last_lens.append(S_k - (n_p - 1) * page_size)
            k_cs = dec_bk.compute_k_chan_scale(torch.cat([x.reshape(-1, Hkv, D) for x in padded_K], dim=0))
            v_cs = dec_bk.compute_v_chan_scale(torch.cat([x.reshape(-1, Hkv, D) for x in padded_V], dim=0))
            K_c, V_c = [], []
            for kf, vf in zip(padded_K, padded_V):
                Kq, _, Vq, _ = dec_bk.quantize_kv_to_paged(kf, vf, page_size, k_chan_scale=k_cs, v_chan_scale=v_cs)
                K_c.append(Kq.squeeze(0))
                V_c.append(Vq.squeeze(0))
            k_pool = torch.cat(K_c, dim=0).contiguous()
            v_pool = torch.cat(V_c, dim=0).contiguous()
            idx_p = torch.arange(k_pool.size(0), dtype=torch.int32, device=device)
            ind_p = torch.zeros(B + 1, dtype=torch.int32, device=device)
            ind_p[1:] = torch.tensor(pages_per_b, dtype=torch.int32, device=device).cumsum(0)
            lpl = torch.tensor(last_lens, dtype=torch.int32, device=device)
            q_fp8, q_sc = pp_bk.quantize_q_ragged(q_full, Hq)
            plan = pp_bk.plan_paged_prefill(qo_indptr_cpu=qo_indptr.cpu(), num_q_heads=Hq, device=device)
            out_pp = plan.run(q_fp8, q_sc, k_pool, k_cs, v_pool, v_cs, qo_indptr, idx_p, ind_p, lpl,
                              softmax_scale=scale, causal=True)
            rep = Hq // Hkv
            ref_parts = []
            for qb, kb, vb in zip(q_list, k_list, v_list):
                sq, sk = qb.size(0), kb.size(0)
                q_idx = torch.arange(sq, device=device).unsqueeze(1) + (sk - sq)
                k_idx = torch.arange(sk, device=device).unsqueeze(0)
                ob = F.scaled_dot_product_attention(
                    qb.unsqueeze(0).transpose(1, 2),
                    kb.repeat_interleave(rep, 1).unsqueeze(0).transpose(1, 2),
                    vb.repeat_interleave(rep, 1).unsqueeze(0).transpose(1, 2),
                    attn_mask=(k_idx <= q_idx), scale=scale)
                ref_parts.append(ob.squeeze(0).transpose(0, 1))
            ref_pp = torch.cat(ref_parts, dim=0).contiguous()
            record("attention", "mxfp8_paged_prefill", tag, out_pp, ref_pp,
                   tol_cos_030=0.998, tol_rel_l2_030=0.06)

    # =========================================================================
    # 7. Composite Chains (true end-to-end multi-layer parity for Row 7)
    #    7a. Audio Tower 32L (fso_today, fso_epi, and sm100/120 fso_best_fsoquant at M=78, 533)
    #    7b. Qwen3.5-35B-A3B 40L multi-layer operator chain (M=1, 256, padded_256_1)
    # =========================================================================
    gc.collect()
    torch.cuda.empty_cache()

    # 7a. Audio Tower 32-layer composite chain
    n_tower_layers = 32
    torch.manual_seed(32 * 1280 + 77)

    def _prep_tower_proj(n: int, k: int, has_bias: bool):
        w = (torch.randn(n, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)).contiguous()
        dw = fso.dense.prepare_weight(w, format=fmt)
        b = (torch.randn(n, dtype=torch.bfloat16, device=device) * 0.1).contiguous() if has_bias else None
        return w, dw, b

    tower_layers = []
    for _ in range(n_tower_layers):
        tower_layers.append({
            "q": _prep_tower_proj(1280, 1280, True),
            "k": _prep_tower_proj(1280, 1280, True),
            "v": _prep_tower_proj(1280, 1280, True),
            "out_proj": _prep_tower_proj(1280, 1280, True),
            "fc1": _prep_tower_proj(5120, 1280, True),
            "fc2": _prep_tower_proj(1280, 5120, True),
        })
    tower_head = {
        "conv_out": _prep_tower_proj(1280, 7680, False),
        "proj1": _prep_tower_proj(1280, 1280, True),
        "proj2": _prep_tower_proj(2048, 1280, True),
    }

    tower_modes = ["fso_today", "fso_epi"]
    if sm_major in (10, 12):
        tower_modes.append("fso_best_fsoquant")

    for M_t in (78, 533):
        torch.manual_seed(M_t * 1009 + 1280 * 17 + 32)
        x_1280 = torch.randn(M_t, 1280, dtype=torch.bfloat16, device=device) * 0.5
        x_conv = torch.randn(M_t, 7680, dtype=torch.bfloat16, device=device) * 0.5
        res_1280 = torch.randn(M_t, 1280, dtype=torch.bfloat16, device=device) * 0.5

        # Exact FP32 reference across all 32 layers + head
        h_ref = x_1280.float()
        qkv_ref = torch.zeros(M_t, 1280, dtype=torch.float32, device=device)
        for ly in tower_layers:
            yq = _fp32_linear_ref(h_ref, ly["q"][0], bias=ly["q"][2])
            yk = _fp32_linear_ref(h_ref, ly["k"][0], bias=ly["k"][2])
            yv = _fp32_linear_ref(h_ref, ly["v"][0], bias=ly["v"][2])
            qkv_ref = qkv_ref + (yq + yk + yv) / (3.0 * n_tower_layers)
            h_ref = _fp32_linear_ref(h_ref, ly["out_proj"][0], bias=ly["out_proj"][2], residual=res_1280)
            fc1_r = _fp32_linear_ref(h_ref, ly["fc1"][0], bias=ly["fc1"][2], activation="gelu_erf")
            h_ref = _fp32_linear_ref(fc1_r, ly["fc2"][0], bias=ly["fc2"][2], residual=res_1280)
        c_r = _fp32_linear_ref(x_conv, tower_head["conv_out"][0])
        p1_r = _fp32_linear_ref(c_r, tower_head["proj1"][0], bias=tower_head["proj1"][2], activation="gelu_erf")
        head_r = _fp32_linear_ref(p1_r, tower_head["proj2"][0], bias=tower_head["proj2"][2])
        tower_ref = torch.cat([h_ref, qkv_ref, head_r], dim=-1)

        for mode_t in tower_modes:
            h = x_1280
            qkv_acc = torch.zeros(M_t, 1280, dtype=torch.float32, device=device)
            if mode_t == "fso_today":
                for ly in tower_layers:
                    yq = fso.dense.linear(h, ly["q"][1]) + ly["q"][2]
                    yk = fso.dense.linear(h, ly["k"][1]) + ly["k"][2]
                    yv = fso.dense.linear(h, ly["v"][1]) + ly["v"][2]
                    qkv_acc = qkv_acc + (yq.float() + yk.float() + yv.float()) / (3.0 * n_tower_layers)
                    h = (fso.dense.linear(h, ly["out_proj"][1]) + ly["out_proj"][2]) + res_1280
                    fc1_y = F.gelu(fso.dense.linear(h, ly["fc1"][1]) + ly["fc1"][2], approximate="none")
                    h = (fso.dense.linear(fc1_y, ly["fc2"][1]) + ly["fc2"][2]) + res_1280
                c_y = fso.dense.linear(x_conv, tower_head["conv_out"][1])
                p1_y = F.gelu(fso.dense.linear(c_y, tower_head["proj1"][1]) + tower_head["proj1"][2], approximate="none")
                head_y = fso.dense.linear(p1_y, tower_head["proj2"][1]) + tower_head["proj2"][2]
            elif mode_t == "fso_epi":
                for ly in tower_layers:
                    yq = fso.dense.linear(h, ly["q"][1], bias=ly["q"][2])
                    yk = fso.dense.linear(h, ly["k"][1], bias=ly["k"][2])
                    yv = fso.dense.linear(h, ly["v"][1], bias=ly["v"][2])
                    qkv_acc = qkv_acc + (yq.float() + yk.float() + yv.float()) / (3.0 * n_tower_layers)
                    h = fso.dense.linear(h, ly["out_proj"][1], bias=ly["out_proj"][2], residual=res_1280)
                    fc1_y = fso.dense.linear(h, ly["fc1"][1], bias=ly["fc1"][2], activation="gelu_erf")
                    h = fso.dense.linear(fc1_y, ly["fc2"][1], bias=ly["fc2"][2], residual=res_1280)
                c_y = fso.dense.linear(x_conv, tower_head["conv_out"][1])
                p1_y = fso.dense.linear(c_y, tower_head["proj1"][1], bias=tower_head["proj1"][2], activation="gelu_erf")
                head_y = fso.dense.linear(p1_y, tower_head["proj2"][1], bias=tower_head["proj2"][2])
            else:  # fso_best_fsoquant (sm_100 / sm_120)
                for ly in tower_layers:
                    xq, sx = fso.dense.quantize_activation(h)
                    yq = fso.dense.linear(xq, ly["q"][1], x_scale=sx, bias=ly["q"][2])
                    yk = fso.dense.linear(xq, ly["k"][1], x_scale=sx, bias=ly["k"][2])
                    yv = fso.dense.linear(xq, ly["v"][1], x_scale=sx, bias=ly["v"][2])
                    qkv_acc = qkv_acc + (yq.float() + yk.float() + yv.float()) / (3.0 * n_tower_layers)
                    h = fso.dense.linear(h, ly["out_proj"][1], bias=ly["out_proj"][2], residual=res_1280)
                    xq_f, sx_f = fso.dense.quantize_activation(h)
                    hq_f, sh_f = fso.dense.linear_quantized(
                        xq_f, ly["fc1"][1], x_scale=sx_f, bias=ly["fc1"][2], activation="gelu_erf"
                    )
                    h = fso.dense.linear(hq_f, ly["fc2"][1], x_scale=sh_f, bias=ly["fc2"][2], residual=res_1280)
                c_y = fso.dense.linear(x_conv, tower_head["conv_out"][1])
                xq_p, sx_p = fso.dense.quantize_activation(c_y)
                hq_p, sh_p = fso.dense.linear_quantized(
                    xq_p, tower_head["proj1"][1], x_scale=sx_p, bias=tower_head["proj1"][2], activation="gelu_erf"
                )
                head_y = fso.dense.linear(hq_p, tower_head["proj2"][1], x_scale=sh_p, bias=tower_head["proj2"][2])

            tower_out = torch.cat([h.float(), qkv_acc, head_y.float()], dim=-1)
            record(
                "composite_chains",
                f"audio_tower_32l_{mode_t}",
                f"M{M_t}",
                tower_out,
                tower_ref,
                tol_cos_030=0.998,
                tol_rel_l2_030=0.06,
            )

    del tower_layers, tower_head
    gc.collect()
    torch.cuda.empty_cache()

    # 7b. Qwen3.5-35B-A3B 40-layer operator chain (10 Full-Attn + 30 GDN + 40 Routed & Shared MoE)
    n_q35_layers = 40
    H_q35, I_q35, I_sh35, E_q35, topk_q35 = 2048, 512, 512, 256, 8
    R_moe_q35 = 2
    torch.manual_seed(40 * 2048 + 3535)

    def _prep_q35_dense(n: int, k: int):
        w = (torch.randn(n, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)).contiguous()
        dw = fso.dense.prepare_weight(w, format=fmt)
        return w, dw

    q35_attn = [(_prep_q35_dense(9216, H_q35), _prep_q35_dense(H_q35, 4096)) for _ in range(10)]
    q35_gdn = [(_prep_q35_dense(12288, H_q35), _prep_q35_dense(H_q35, 4096)) for _ in range(30)]

    q35_shared = []
    for _ in range(n_q35_layers):
        w13s = (torch.randn(2 * I_sh35, H_q35, dtype=torch.bfloat16, device=device) / (H_q35 ** 0.5)).contiguous()
        w2s = (torch.randn(H_q35, I_sh35, dtype=torch.bfloat16, device=device) / (I_sh35 ** 0.5)).contiguous()
        if sm_major == 9:
            w13sq, s13s = fso.compat.quantize_128x128_fp8(w13s)
            w2sq, s2s = fso.compat.quantize_128x128_fp8(w2s)
        else:
            w13sq, s13s = fso.compat.quantize_1x32_fp8(w13s)
            w2sq, s2s = fso.compat.quantize_1x32_fp8(w2s)
        q35_shared.append((w13s, w2s, w13sq, s13s, w2sq, s2s))

    q35_moe_ring = []
    for r_i in range(R_moe_q35):
        torch.manual_seed(42 + E_q35 + r_i * 101)
        w13m = (torch.randn(E_q35, 2 * I_q35, H_q35, dtype=torch.bfloat16, device=device) / (H_q35 ** 0.5)).contiguous()
        w2m = (torch.randn(E_q35, H_q35, I_q35, dtype=torch.bfloat16, device=device) / (I_q35 ** 0.5)).contiguous()
        if sm_major == 9:
            w13q, sw13q = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w13m)
            w2q, sw2q = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w2m)
            q35_moe_ring.append((w13m, w2m, (w13q, sw13q, w2q, sw2q)))
        else:
            q35_moe_ring.append((w13m, w2m, fso.moe.prepare_experts(w13m, w2m, format="mxfp8")))

    def _run_q35_routed(h_in, exp_obj, ids_in, ws_in):
        if sm_major == 9:
            w13q, sw13q, w2q, sw2q = exp_obj
            return fso.compat.moe_layer_fp8_sm90(h_in, w13q, sw13q, w2q, sw2q, ids_in, ws_in)
        return fso.moe.layer(h_in, exp_obj, ids_in, ws_in)

    def _run_q35_shared(h_in, sh):
        _, _, w13sq, s13s, w2sq, s2s = sh
        if sm_major == 9:
            xq, sx = fso.compat.quantize_1x128_fp8(h_in, use_ue8m0=False)
            gu = fso.compat.linear_fp8(xq, w13sq, sx, s13s)
            g_, u_ = gu.chunk(2, dim=-1)
            hq, sh_s = fso.compat.quantize_1x128_fp8(F.silu(g_) * u_, use_ue8m0=False)
            return fso.compat.linear_fp8(hq, w2sq, sh_s, s2s)
        xq, sx = fso.compat.quantize_1x32_fp8(h_in)
        gu = fso.compat.linear_mxfp8(xq, w13sq, sx, s13s)
        hq, sh_s = fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu)
        return fso.compat.linear_mxfp8(hq, w2sq, sh_s, s2s)

    def _fold_qkv(y_qkv_f):
        # [M, 9216] -> fold all 9216 cols into [M, 2048]
        return y_qkv_f[:, :8192].reshape(-1, 4, H_q35).mean(dim=1) + F.pad(y_qkv_f[:, 8192:], (0, H_q35 - 1024))

    for cid, M_q, routing_q, live_q in [
        ("M1", 1, "uniform", None),
        ("M256", 256, "uniform", None),
        ("padded_256_1", 256, "padded", 1),
    ]:
        torch.manual_seed(M_q * 1009 + 3535)
        x_h = torch.randn(M_q, H_q35, dtype=torch.bfloat16, device=device) * 0.1
        x_wo = torch.randn(M_q, 4096, dtype=torch.bfloat16, device=device) * 0.1
        x_gdn_out = torch.randn(M_q, 4096, dtype=torch.bfloat16, device=device) * 0.1
        layer_routings = [
            _make_routing(
                M_q, E_q35, topk_q35,
                routing=routing_q,
                bucket=M_q if routing_q == "padded" else None,
                live=live_q,
                seed=M_q * 7919 + 3 + l_i * 997,
            )
            for l_i in range(n_q35_layers)
        ]

        h_fso = x_h
        h_ref = x_h.float()
        acc_fso = torch.zeros(M_q, H_q35, dtype=torch.float32, device=device)
        acc_ref = torch.zeros(M_q, H_q35, dtype=torch.float32, device=device)
        pad_abs_sum = (
            torch.zeros(M_q - int(live_q), H_q35, dtype=torch.float32, device=device)
            if routing_q == "padded"
            else None
        )

        attn_i = 0
        gdn_i = 0
        for l_i in range(n_q35_layers):
            if l_i % 4 == 3:
                (w_qkv, dw_qkv), (w_o, dw_o) = q35_attn[attn_i]
                attn_i += 1
                y_qkv = fso.dense.linear(h_fso, dw_qkv)
                y_o = fso.dense.linear(x_wo, dw_o)
                dense_fso = _fold_qkv(y_qkv.float()) + y_o.float()

                r_qkv = _fp32_linear_ref(h_ref, w_qkv)
                r_o = _fp32_linear_ref(x_wo, w_o)
                dense_ref = _fold_qkv(r_qkv) + r_o
            else:
                (w_in, dw_in), (w_out, dw_out) = q35_gdn[gdn_i]
                gdn_i += 1
                y_in = fso.dense.linear(h_fso, dw_in)
                y_out = fso.dense.linear(x_gdn_out, dw_out)
                dense_fso = y_in.float().reshape(M_q, 6, H_q35).mean(dim=1) + y_out.float()

                r_in = _fp32_linear_ref(h_ref, w_in)
                r_out = _fp32_linear_ref(x_gdn_out, w_out)
                dense_ref = r_in.reshape(M_q, 6, H_q35).mean(dim=1) + r_out

            ids_l, ws_l = layer_routings[l_i]
            w13m, w2m, exp_obj = q35_moe_ring[l_i % R_moe_q35]
            sh_l = q35_shared[l_i]

            y_r = _run_q35_routed(h_fso, exp_obj, ids_l, ws_l)
            y_s = _run_q35_shared(h_fso, sh_l)
            if pad_abs_sum is not None:
                pad_abs_sum = pad_abs_sum + y_r[int(live_q):].float().abs()

            r_r = _moe_fp32_ref(h_ref, w13m, w2m, ids_l, ws_l)
            gu_sr = _fp32_linear_ref(h_ref, sh_l[0])
            r_s = _fp32_linear_ref(F.silu(gu_sr[:, :I_sh35]) * gu_sr[:, I_sh35:], sh_l[1])

            layer_fso = 0.25 * dense_fso + y_r.float() + y_s.float()
            layer_ref = 0.25 * dense_ref + r_r + r_s
            acc_fso = acc_fso + layer_fso / n_q35_layers
            acc_ref = acc_ref + layer_ref / n_q35_layers
            h_fso = (x_h.float() + 0.1 * layer_fso).to(torch.bfloat16)
            h_ref = x_h.float() + 0.1 * layer_ref

        extras_q35 = {"routed_pad_rows": pad_abs_sum} if pad_abs_sum is not None else None
        record(
            "composite_chains",
            "qwen35_35a3_40l",
            cid,
            acc_fso,
            acc_ref,
            extra_tensors=extras_q35,
            tol_cos_030=0.998,
            tol_rel_l2_030=0.06,
        )

    del q35_attn, q35_gdn, q35_shared, q35_moe_ring
    gc.collect()
    torch.cuda.empty_cache()

    fso_file = os.path.dirname(os.path.abspath(fso.__file__))
    meta = {
        "device": torch.cuda.get_device_name(0),
        "sm": sm,
        "torch_version": str(torch.__version__),
        "fso_version": getattr(fso, "__version__", None),
        "fso_file": fso_file,
        "build_info": collect_fso_build_info(fso),
        "provenance": resolve_provenance(fso_file),
    }
    with open(os.path.join(dump_dir, "manifest.json"), "w") as f:
        json.dump({"meta": meta, "records": records}, f, indent=2, allow_nan=False)
    return records


def _safe_round(v: float | None, nd: int = 6) -> float | None:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return round(float(v), nd)
    return None


def _compare_dumps(dir_030: str, dir_v2: str) -> dict:
    """CPU-only comparison (runs AFTER both isolated GPU workers have exited)."""
    import torch

    with open(os.path.join(dir_030, "manifest.json")) as f:
        m030 = json.load(f)
    with open(os.path.join(dir_v2, "manifest.json")) as f:
        mv2 = json.load(f)

    by_key_030 = {r["key"]: r for r in m030["records"]}
    by_key_v2 = {r["key"]: r for r in mv2["records"]}
    ordered_keys = list(dict.fromkeys([r["key"] for r in m030["records"]] + [r["key"] for r in mv2["records"]]))

    results = []
    all_pass = bool(ordered_keys)

    for k in ordered_keys:
        r0 = by_key_030.get(k)
        r2 = by_key_v2.get(k)
        if r0 is None or r2 is None:
            all_pass = False
            ref_rec = r2 or r0
            results.append({
                "op_family": ref_rec["op_family"],
                "op_name": ref_rec["op_name"],
                "case_id": ref_rec["case_id"],
                "pass": False,
                "error": "missing_in_030" if r0 is None else "missing_in_v2",
                "bit_exact": False,
                "cos_v2_030": None,
                "rel_l2_v2_030": None,
                "max_abs_v2_030": None,
                "cos_030_ref": _safe_round(r0.get("cos_ref")) if r0 else None,
                "cos_v2_ref": _safe_round(r2.get("cos_ref")) if r2 else None,
                "cos_delta": None,
                "rel_l2_030_ref": _safe_round(r0.get("rel_l2_ref")) if r0 else None,
                "rel_l2_v2_ref": _safe_round(r2.get("rel_l2_ref")) if r2 else None,
                "has_nan_inf": bool((r0 and r0.get("has_nan_inf")) or (r2 and r2.get("has_nan_inf"))),
                "extras": {},
            })
            continue

        p0 = torch.load(os.path.join(dir_030, f"{k}.pt"), map_location="cpu", weights_only=True)
        p2 = torch.load(os.path.join(dir_v2, f"{k}.pt"), map_location="cpu", weights_only=True)
        o0, o2 = p0["out"], p2["out"]

        shape_dtype_ok = (o0.dtype == o2.dtype) and (tuple(o0.shape) == tuple(o2.shape))
        if shape_dtype_ok:
            cos_v2_030 = _cos(o2, o0)
            rel_l2 = _rel_l2(o2, o0)
            max_abs = _max_abs(o2, o0)
            bit_eq = _same_bits(o2, o0)
        else:
            cos_v2_030 = None
            rel_l2 = None
            max_abs = None
            bit_eq = False

        extras_ok = True
        extras_info = {}
        extra_keys = sorted({ek for ek in p0 if ek.startswith("extra_")} | {ek for ek in p2 if ek.startswith("extra_")})
        int_dtypes = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
        for ek in extra_keys:
            if ek not in p0 or ek not in p2:
                extras_ok = False
                extras_info[ek] = {"exact": False, "missing_in": "030" if ek not in p0 else "v2"}
                continue
            e0, e2 = p0[ek], p2[ek]
            if e2.dtype != e0.dtype or tuple(e2.shape) != tuple(e0.shape):
                extras_ok = False
                extras_info[ek] = {
                    "exact": False,
                    "shape_dtype_mismatch": True,
                    "shape_030": list(e0.shape),
                    "shape_v2": list(e2.shape),
                    "dtype_030": str(e0.dtype),
                    "dtype_v2": str(e2.dtype),
                }
                continue
            eq = _same_bits(e2, e0)
            if e2.dtype in int_dtypes:
                mismatch = int((e2 != e0).sum().item())
                numel = max(int(e2.numel()), 1)
                if r2["op_name"] == "dense_linear_quantized" and ek == "extra_scale":
                    # Check UE8M0 byte-level mismatch rate & zero NaN byte (255);
                    # dequantized values are already validated against 0.3.0 & FP32 ref.
                    b0 = e0.contiguous().view(torch.uint8)
                    b2 = e2.contiguous().view(torch.uint8)
                    byte_mis = int((b2 != b0).sum().item())
                    byte_rate = byte_mis / max(int(b2.numel()), 1)
                    nan_bytes = int((b2 == 255).sum().item()) + int((b0 == 255).sum().item())
                    extras_info[ek] = {
                        "exact": eq,
                        "word_mismatch": mismatch,
                        "byte_mismatch": byte_mis,
                        "byte_mismatch_rate": round(byte_rate, 6),
                        "ue8m0_nan_bytes": nan_bytes,
                    }
                    if nan_bytes != 0 or byte_rate > 0.05:
                        extras_ok = False
                elif r2["op_name"] == "dense_linear_quantized" and ek == "extra_yq_u8":
                    extras_info[ek] = {
                        "exact": eq,
                        "mismatch": mismatch,
                        "mismatch_rate": round(mismatch / numel, 6),
                    }
                else:
                    # Standalone quant ops (packed UE8M0 scales) & moe_router_topk / moe_topk_from_logits ids
                    extras_info[ek] = {"exact": eq, "mismatch": mismatch}
                    if mismatch != 0:
                        extras_ok = False
            else:
                nan_e = bool(
                    torch.isnan(e0.float()).any().item()
                    or torch.isinf(e0.float()).any().item()
                    or torch.isnan(e2.float()).any().item()
                    or torch.isinf(e2.float()).any().item()
                )
                e_rel_l2 = _rel_l2(e2, e0)
                e_max_abs = _max_abs(e2, e0)
                extras_info[ek] = {
                    "exact": eq,
                    "rel_l2": _safe_round(e_rel_l2, 8),
                    "max_abs": _safe_round(e_max_abs, 8),
                    "has_nan_inf": nan_e,
                }
                if nan_e or not (e_rel_l2 <= 1e-4 and e_max_abs <= 1e-5):
                    extras_ok = False

        cos_030_ref = r0.get("cos_ref")
        cos_v2_ref = r2.get("cos_ref")
        cos_delta = (cos_v2_ref - cos_030_ref) if (cos_030_ref is not None and cos_v2_ref is not None) else None
        rel_l2_030_ref = r0.get("rel_l2_ref")
        rel_l2_v2_ref = r2.get("rel_l2_ref")

        any_nan = bool(r0.get("has_nan_inf") or r2.get("has_nan_inf"))
        ok = shape_dtype_ok and (not any_nan) and extras_ok
        if ok and cos_v2_030 is not None and rel_l2 is not None:
            direct_ok = (cos_v2_030 >= r2["tol_cos_030"]) and (rel_l2 <= r2["tol_rel_l2_030"])
            ref_ok = (
                cos_delta is not None
                and cos_delta >= -5e-4
                and cos_v2_ref is not None
                and cos_v2_ref >= 0.99
                and cos_v2_030 >= 0.995
                and rel_l2 <= max(2.0 * r2["tol_rel_l2_030"], 0.05)
                and rel_l2_030_ref is not None
                and rel_l2_v2_ref is not None
                and rel_l2_v2_ref <= rel_l2_030_ref + 5e-3
            )
            if not (direct_ok or ref_ok):
                ok = False
        else:
            ok = False
        if not ok:
            all_pass = False

        results.append({
            "op_family": r2["op_family"],
            "op_name": r2["op_name"],
            "case_id": r2["case_id"],
            "pass": ok,
            "bit_exact": bit_eq,
            "cos_v2_030": _safe_round(cos_v2_030),
            "rel_l2_v2_030": _safe_round(rel_l2),
            "max_abs_v2_030": _safe_round(max_abs),
            "cos_030_ref": _safe_round(cos_030_ref),
            "cos_v2_ref": _safe_round(cos_v2_ref),
            "cos_delta": _safe_round(cos_delta),
            "rel_l2_030_ref": _safe_round(rel_l2_030_ref),
            "rel_l2_v2_ref": _safe_round(rel_l2_v2_ref),
            "has_nan_inf": any_nan,
            "extras": extras_info,
        })

    if not results:
        all_pass = False

    return {
        "meta_030": m030["meta"],
        "meta_v2": mv2["meta"],
        "all_pass": all_pass,
        "total": len(results),
        "passed": sum(1 for r in results if r["pass"]),
        "failed": sum(1 for r in results if not r["pass"]),
        "results": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fso-030-path", help="Path to 0.3.0 python/ dir")
    ap.add_argument("--fso-v2-path", help="Path to V2 python/ dir")
    ap.add_argument("--out", help="Output JSON report path")
    ap.add_argument("--worker-dump", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker_dump:
        _run_all_ops(args.worker_dump)
        return

    if not args.fso_030_path or not args.fso_v2_path:
        ap.error("--fso-030-path and --fso-v2-path are required")

    with tempfile.TemporaryDirectory(prefix="fso_parity_") as tmp:
        d030 = os.path.join(tmp, "030")
        dv2 = os.path.join(tmp, "v2")
        os.makedirs(d030)
        os.makedirs(dv2)

        for label, fso_path, dump_dir in [
            ("0.3.0", args.fso_030_path, d030),
            ("V2", args.fso_v2_path, dv2),
        ]:
            env = {k: v for k, v in os.environ.items() if not k.startswith("FSO_")}
            env["PYTHONPATH"] = os.path.abspath(fso_path)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            cmd = [sys.executable, os.path.abspath(__file__), "--worker-dump", dump_dir]
            print(f"[parity] Running isolated {label} worker ({fso_path})...", flush=True)
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
            if proc.returncode != 0:
                print(f"[parity] {label} worker FAILED (rc={proc.returncode}):", file=sys.stderr)
                print(proc.stdout[-2000:], file=sys.stderr)
                print(proc.stderr[-3000:], file=sys.stderr)
                sys.exit(1)

        report = _compare_dumps(d030, dv2)

    sm = int(report["meta_v2"].get("sm") or 0)
    machine = "h200" if sm == 90 else ("b300" if sm >= 100 and sm < 120 else ("5090" if sm >= 120 else None))
    report["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    report["hostname"] = socket.gethostname()
    report["cmdline"] = full_cmdline()
    report["lock"] = detect_flock_context(machine)
    report["fso_030_path"] = os.path.abspath(args.fso_030_path)
    report["fso_v2_path"] = os.path.abspath(args.fso_v2_path)
    report["provenance"] = {
        "030": report["meta_030"].get("provenance") or resolve_provenance(args.fso_030_path),
        "v2": report["meta_v2"].get("provenance") or resolve_provenance(args.fso_v2_path),
    }

    print(f"\n=== Parity Summary on {report['meta_v2']['device']} (sm_{report['meta_v2']['sm']}) ===")
    print(f"0.3.0: {report['meta_030']['fso_version']} ({report['meta_030']['fso_file']})")
    print(f"V2   : {report['meta_v2']['fso_version']} ({report['meta_v2']['fso_file']})")
    print(f"Total: {report['passed']}/{report['total']} PASSED (failed={report['failed']})\n")
    print(f"{'family':<12} {'op':<32} {'case':<32} {'cos(v2,030)':>11} {'rel_l2':>9} {'cos_030':>9} {'cos_v2':>9} {'bit':>4} {'ok':>4}")
    print("-" * 130)
    for r in report["results"]:
        cv = f"{r['cos_v2_030']:>11.6f}" if r["cos_v2_030"] is not None else f"{'—':>11}"
        rl = f"{r['rel_l2_v2_030']:>9.5f}" if r["rel_l2_v2_030"] is not None else f"{'—':>9}"
        c0 = f"{r['cos_030_ref']:.5f}" if r["cos_030_ref"] is not None else "    —   "
        c2 = f"{r['cos_v2_ref']:.5f}" if r["cos_v2_ref"] is not None else "    —   "
        print(f"{r['op_family']:<12} {r['op_name']:<32} {r['case_id']:<32} "
              f"{cv} {rl} {c0:>9} {c2:>9} "
              f"{'Y' if r['bit_exact'] else 'N':>4} {'PASS' if r['pass'] else 'FAIL':>4}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print(f"\nSaved parity report to {args.out}")

    sys.exit(0 if report["all_pass"] else 1)


if __name__ == "__main__":
    main()
