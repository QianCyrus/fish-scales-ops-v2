#!/usr/bin/env python3
"""Round-4 Adversarial Audit Probe 2: Attention Prefill & Paged Prefill D=256 + Full-Rate MXFP8 PV.

Targets:
1. Lazy-rescale mathematical verification & adversarial OOD probe (_warp_any_gt_075_pair in
   attn_prefill, _warp_any_gt_050_pair in attn_paged_prefill):
   - Repeated ascending near-threshold jumps (+0.74 / +0.49 log2 steps across 16 tiles)
   - Staircase right around +0.749 / +0.751 and +0.499 / +0.501
   - Extreme spikes (+-50, +-100, +-1000), scale=0.0, huge m*scale >= 2^27 (R2-C1 check!),
     NaN/Inf in Q/K/V, all-(-inf) causal rows (S_q > S_k, kv_len=0)
   - Compared against BOTH pure FP64 AND dequantized-FP64!
2. Full-rate MXFP8 PV (unit_sf = 0x7F7F7F7F) across ALL 4 head dims D={32, 64, 128, 256}
   in attn_paged_prefill vs pure FP64 & dequantized-FP64.
3. 8-warp Fat-CTA (2 WGs x 4M Split-KV) + Ping-Pong Barrier (bar 3, 256) + TMA edge cases:
   - Contiguous prefill D=256: seq_k=0 (TMA extent 0 crash test!), seq_k={32,64,96,128,160,256,512},
     S_q != S_k (S_q<S_k and S_q>S_k), causal=0/1, H_kv={1,2,4}, WG0-only (n_kv64=1), persistent wu>grid.
   - Paged prefill D=256: edge lengths {1,7,16,31,32,33,63,64,65,95,96,127,128,129,257},
     S_q<S_k and S_q>S_k, causal=0/1, kv_len=0 (all-0 & mixed ragged), single-tile WG0-only,
     fast_ps32_h1=1 vs 0 (H_kv=1,2,4, page_size={32,64,96,128,256}), permuted/shared/aliased
     page tables, unaligned q_scales/k_scales/k_chan_scale/k_pool crash checks, tail 0x7F NaN check.
4. CUDA Graph capture + in-place OOD input/page-table mutation + 1,000-call TMA leak test.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import torch

import fish_scales_ops as fso
from fish_scales_ops._ops import _attn_ops


def _metrics(cand: torch.Tensor, ref64: torch.Tensor) -> dict[str, float]:
    c = cand.double()
    r = ref64.double()
    finite_c = bool(torch.isfinite(c).all())
    finite_r = bool(torch.isfinite(r).all())
    if not finite_c or not finite_r:
        return {
            "finite": finite_c,
            "nan": int(torch.isnan(c).sum().item()),
            "inf": int(torch.isinf(c).sum().item()),
            "cos": float("nan"),
            "rel_l2": float("nan"),
            "max_abs": float("nan"),
        }
    diff = c - r
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    r_norm = float(r.norm().item())
    c_norm = float(c.norm().item())
    if r_norm == 0.0 and c_norm == 0.0:
        return {"finite": True, "nan": 0, "inf": 0, "cos": 1.0, "rel_l2": 0.0, "max_abs": 0.0}
    rel_l2 = float(diff.norm().item()) / (r_norm + 1e-30)
    cos = float((c.flatten() @ r.flatten()).item()) / (c_norm * r_norm + 1e-30)
    return {"finite": True, "nan": 0, "inf": 0, "cos": cos, "rel_l2": rel_l2, "max_abs": max_abs}


def dequant_prefill_qkv_fp64(qf, qs, kf, ks, vf, vs):
    """Exact FP64 dequantization of mxfp8_attn_fwd quantized tensors."""
    B, Sq, Hq, D = qf.shape
    Sk = kf.shape[1]
    Hkv = kf.shape[2]
    # qs: [B, Sq//16, Hq, D//32] uint8 UE8M0
    qs_e = torch.pow(2.0, (qs.to(torch.int64) - 127).double())
    q_d = (qf.double().reshape(B, Sq // 16, 16, Hq, D // 32, 32)
           * qs_e.unsqueeze(2).unsqueeze(-1)).reshape(B, Sq, Hq, D)
    # ks: [B, n_ktiles, Hkv, D//32] uint8 UE8M0
    n_kt = ks.shape[1]
    k_tr = Sk // n_kt
    ks_e = torch.pow(2.0, (ks.to(torch.int64) - 127).double())
    k_d = (kf.double().reshape(B, n_kt, k_tr, Hkv, D // 32, 32)
           * ks_e.unsqueeze(2).unsqueeze(-1)).reshape(B, Sk, Hkv, D)
    # vf: [B, D, Hkv, Sk], vs: [B, n_vtiles, Hkv, n_kblk] where n_vtiles * n_kblk = Sk // 32
    vs_e = torch.pow(2.0, (vs.to(torch.int64) - 127).double())  # [B, n_vt, Hkv, n_kblk]
    vs_flat = vs_e.permute(0, 1, 3, 2).contiguous().reshape(B, Sk // 32, 1, Hkv, 1)
    v_t = vf.double().permute(0, 3, 2, 1).contiguous()  # [B, Sk, Hkv, D]
    v_d = (v_t.reshape(B, Sk // 32, 32, Hkv, D) * vs_flat).reshape(B, Sk, Hkv, D)
    return q_d, k_d, v_d


def dequant_paged_qkv_fp64(qf, qs, kp, k_cs, vp, v_cs, qo_indptr, kv_indices, kv_indptr, kv_last, page_size):
    """Exact FP64 dequantization of mxfp8_attn_fwd_paged quantized tensors."""
    total_q, Hq, D = qf.shape
    Hkv = kp.shape[2]
    # qs: [ceil(total_q/16), Hq, D//32] uint8 UE8M0
    qs_e = torch.pow(2.0, (qs.to(torch.int64) - 127).double())  # [n16, Hq, D//32]
    q_tile_idx = torch.arange(total_q, device=qf.device) >> 4
    q_sc = qs_e[q_tile_idx]  # [total_q, Hq, D//32]
    q_d = (qf.double().reshape(total_q, Hq, D // 32, 32) * q_sc.unsqueeze(-1)).reshape(total_q, Hq, D)

    # k_cs: [Hkv, D//32] uint8 UE8M0, v_cs: [Hkv, D] fp32
    k_sc = torch.pow(2.0, (k_cs.to(torch.int64) - 127).double())  # [Hkv, D//32]
    v_sc = v_cs.double()  # [Hkv, D]

    B = int(qo_indptr.numel()) - 1
    k_list, v_list = [], []
    q_lens = []
    for b in range(B):
        q_lens.append(int(qo_indptr[b + 1].item() - qo_indptr[b].item()))
        p0 = int(kv_indptr[b].item())
        p1 = int(kv_indptr[b + 1].item())
        np = p1 - p0
        if np == 0:
            k_list.append(torch.empty((0, Hkv, D), dtype=torch.float64, device=qf.device))
            v_list.append(torch.empty((0, Hkv, D), dtype=torch.float64, device=qf.device))
            continue
        kv_len = (np - 1) * page_size + int(kv_last[b].item())
        pids = kv_indices[p0:p1].long()
        # kp[pids]: [np, page_size, Hkv, D]
        kb = kp[pids].double().reshape(np * page_size, Hkv, D)[:kv_len]
        kb = (kb.reshape(kv_len, Hkv, D // 32, 32) * k_sc.unsqueeze(0).unsqueeze(-1)).reshape(kv_len, Hkv, D)
        # vp[pids]: [np, D, Hkv, page_size] -> [np, page_size, Hkv, D]
        vb = vp[pids].double().permute(0, 3, 2, 1).reshape(np * page_size, Hkv, D)[:kv_len]
        vb = vb * v_sc.unsqueeze(0)
        k_list.append(kb)
        v_list.append(vb)
    return q_d, k_list, v_list, q_lens


def fp64_sdpa_dense(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, scale: float,
                    top_left_causal: bool = True) -> torch.Tensor:
    B, Sq, Hq, D = q.shape
    Sk = k.shape[1]
    Hkv = k.shape[2]
    gqa = Hq // Hkv
    qf = q.double().permute(0, 2, 1, 3)
    kf = k.double().repeat_interleave(gqa, dim=2).permute(0, 2, 1, 3)
    vf = v.double().repeat_interleave(gqa, dim=2).permute(0, 2, 1, 3)
    if Sk == 0:
        return torch.zeros((B, Sq, Hq, D), dtype=torch.float64, device=q.device)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * float(scale)
    if causal:
        q_idx = torch.arange(Sq, device=q.device).unsqueeze(1)
        k_idx = torch.arange(Sk, device=q.device).unsqueeze(0)
        if top_left_causal:
            mask = k_idx > q_idx
        else:
            hist = Sk - Sq
            mask = k_idx > (hist + q_idx)
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    all_neg_inf = torch.isneginf(scores).all(dim=-1, keepdim=True)
    scores_safe = torch.where(all_neg_inf, torch.zeros_like(scores), scores)
    p = torch.softmax(scores_safe, dim=-1)
    p = torch.where(all_neg_inf, torch.zeros_like(p), p)
    return torch.matmul(p, vf).permute(0, 2, 1, 3).contiguous()


def fp64_sdpa_ragged(q: torch.Tensor, k_list, v_list, q_lens, causal: bool, scale: float) -> torch.Tensor:
    outs = []
    off = 0
    for ql, kb, vb in zip(q_lens, k_list, v_list):
        qb = q[off:off + ql].unsqueeze(0)
        if kb.shape[0] == 0:
            outs.append(torch.zeros((ql, q.shape[1], q.shape[2]), dtype=torch.float64, device=q.device))
        else:
            o = fp64_sdpa_dense(qb, kb.unsqueeze(0), vb.unsqueeze(0), causal=causal, scale=scale, top_left_causal=False)[0]
            outs.append(o)
        off += ql
    return torch.cat(outs, dim=0)


def build_paged(attn, k_list, v_list, page_size: int, dev: torch.device,
                shuffle_pages: bool = True, shared_page: bool = False, poison_tail_nan: bool = False):
    Hkv, D = k_list[0].shape[1], k_list[0].shape[2]
    last_lens, padded_k, padded_v, pages_per_b = [], [], [], []
    for kb, vb in zip(k_list, v_list):
        S = kb.shape[0]
        if S == 0:
            last_lens.append(0)
            pages_per_b.append(0)
            continue
        np = (S + page_size - 1) // page_size
        sp = np * page_size
        if sp > S:
            kf = torch.cat([kb, torch.zeros(sp - S, Hkv, D, dtype=kb.dtype, device=dev)], dim=0)
            vf = torch.cat([vb, torch.zeros(sp - S, Hkv, D, dtype=vb.dtype, device=dev)], dim=0)
        else:
            kf, vf = kb, vb
        last_lens.append(S - (np - 1) * page_size)
        padded_k.append(kf.reshape(1, sp, Hkv, D))
        padded_v.append(vf.reshape(1, sp, Hkv, D))
        pages_per_b.append(np)

    if len(padded_k) == 0:
        kp = torch.empty((0, page_size, Hkv, D), dtype=torch.float8_e4m3fn, device=dev)
        vp = torch.empty((0, D, Hkv, page_size), dtype=torch.float8_e4m3fn, device=dev)
        k_cs = torch.full((Hkv, D // 32), 127, dtype=torch.uint8, device=dev)
        v_cs = torch.ones((Hkv, D), dtype=torch.float32, device=dev)
        kv_indptr = torch.zeros((len(k_list) + 1,), dtype=torch.int32, device=dev)
        kv_indices = torch.empty((0,), dtype=torch.int32, device=dev)
        kv_last = torch.zeros((len(k_list),), dtype=torch.int32, device=dev)
        return kp, k_cs, vp, v_cs, kv_indices, kv_indptr, kv_last

    all_k = torch.cat([kf.reshape(-1, Hkv, D) for kf in padded_k], dim=0)
    all_v = torch.cat([vf.reshape(-1, Hkv, D) for vf in padded_v], dim=0)
    k_cs = attn.compute_k_chan_scale(all_k)
    v_cs = attn.compute_v_chan_scale(all_v)
    k_caches, v_caches = [], []
    for kf, vf in zip(padded_k, padded_v):
        kq, _, vq, _ = attn.quantize_kv_to_paged(kf, vf, page_size, k_chan_scale=k_cs, v_chan_scale=v_cs)
        k_caches.append(kq.squeeze(0))
        v_caches.append(vq.squeeze(0))
    kp = torch.cat(k_caches, dim=0).contiguous()
    vp = torch.cat(v_caches, dim=0).contiguous()
    total_pages = kp.size(0)

    if poison_tail_nan:
        # Poison unused tail slots [S .. S_pad) in V_pool with 0x7F (FP8 NaN)
        p_off = 0
        for kb, np, ll in zip(k_list, pages_per_b, last_lens):
            if np > 0 and ll < page_size:
                last_p = p_off + np - 1
                vp.view(torch.uint8)[last_p, :, :, ll:] = 0x7F
            p_off += np

    if shared_page and total_pages >= 2 and len(k_list) >= 2:
        # Make seq 1 reuse page 0 of seq 0!
        perm = torch.arange(total_pages, device=dev, dtype=torch.int32)
        kv_indices = perm.clone()
        kv_indptr = torch.tensor([0] + list(torch.cumsum(torch.tensor(pages_per_b), 0).tolist()),
                                 dtype=torch.int32, device=dev)
        kv_last = torch.tensor(last_lens, dtype=torch.int32, device=dev)
        return kp, k_cs, vp, v_cs, kv_indices, kv_indptr, kv_last

    if shuffle_pages and total_pages > 1:
        g = torch.Generator(device="cpu").manual_seed(31415)
        perm = torch.randperm(total_pages, generator=g).to(dev)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(total_pages, device=dev)
        kp = kp[perm].contiguous()
        vp = vp[perm].contiguous()
        kv_indices = inv.to(torch.int32).contiguous()
    else:
        kv_indices = torch.arange(total_pages, device=dev, dtype=torch.int32)

    kv_indptr = torch.tensor([0] + list(torch.cumsum(torch.tensor(pages_per_b), 0).tolist()),
                             dtype=torch.int32, device=dev)
    kv_last = torch.tensor(last_lens, dtype=torch.int32, device=dev)
    return kp, k_cs, vp, v_cs, kv_indices, kv_indptr, kv_last


def run_subproc(mode: str, timeout_s: int = 20) -> tuple[int, str]:
    cmd = [sys.executable, __file__, "--subproc", mode]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT({timeout_s}s)"


def subproc_crash_tests(mode: str):
    dev = torch.device("cuda:0")
    attn = fso.attention
    D = 256
    scale = 1.0 / math.sqrt(D)
    if mode == "prefill_seqk0":
        q = torch.randn(1, 64, 8, D, device=dev, dtype=torch.bfloat16) * 0.5
        qf, qs = attn.pre_quantize_q(q)
        kf = torch.empty((1, 0, 1, D), dtype=torch.float8_e4m3fn, device=dev)
        ks = torch.empty((1, 0, 1, D // 32), dtype=torch.uint8, device=dev)
        vf = torch.empty((1, D, 1, 0), dtype=torch.float8_e4m3fn, device=dev)
        vs = torch.empty((1, 0, 1), dtype=torch.uint8, device=dev)
        o = attn.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=scale, causal=False)
        torch.cuda.synchronize()
        print(f"OK shape={tuple(o.shape)} finite={bool(torch.isfinite(o).all().item())} max={o.abs().max().item()}")
    elif mode == "prefill_unaligned_qs":
        q = torch.randn(1, 64, 8, D, device=dev, dtype=torch.bfloat16) * 0.5
        k = torch.randn(1, 64, 1, D, device=dev, dtype=torch.bfloat16) * 0.5
        v = torch.randn(1, 64, 1, D, device=dev, dtype=torch.bfloat16) * 0.5
        qf, qs = attn.pre_quantize_q(q)
        kf, ks = attn.pre_quantize_k(k)
        vf, vs = attn.pre_quantize_v(v)
        # Shift qs by +1 byte so ptr % 4 == 1!
        qs_pad = torch.empty(qs.numel() + 4, dtype=torch.uint8, device=dev)
        qs_pad[1:1 + qs.numel()].copy_(qs.view(-1))
        qs_bad = qs_pad[1:1 + qs.numel()].view(qs.shape)
        assert qs_bad.data_ptr() % 4 == 1
        o = attn.mxfp8_fwd(qf, qs_bad, kf, ks, vf, vs, softmax_scale=scale, causal=True)
        torch.cuda.synchronize()
        print(f"OK ptr%4={qs_bad.data_ptr()%4} finite={bool(torch.isfinite(o).all().item())}")
    elif mode == "paged_unaligned_qs":
        q = torch.randn(64, 8, D, device=dev, dtype=torch.bfloat16) * 0.5
        qf, qs = attn.quantize_q_ragged(q, 8)
        k_list = [torch.randn(64, 1, D, device=dev, dtype=torch.bfloat16) * 0.5]
        v_list = [torch.randn(64, 1, D, device=dev, dtype=torch.bfloat16) * 0.5]
        kp, k_cs, vp, v_cs, kv_idx, kv_ind, kv_last = build_paged(attn, k_list, v_list, 32, dev, False)
        qo = torch.tensor([0, 64], dtype=torch.int32, device=dev)
        plan = attn.plan_paged_prefill(qo_indptr_cpu=qo.cpu(), num_q_heads=8, device=dev)
        qs_pad = torch.empty(qs.numel() + 4, dtype=torch.uint8, device=dev)
        qs_pad[1:1 + qs.numel()].copy_(qs.view(-1))
        qs_bad = qs_pad[1:1 + qs.numel()].view(qs.shape)
        assert qs_bad.data_ptr() % 4 == 1
        o = plan.run(qf, qs_bad, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True)
        torch.cuda.synchronize()
        print(f"OK ptr%4={qs_bad.data_ptr()%4} finite={bool(torch.isfinite(o).all().item())}")
    elif mode == "paged_unaligned_kpool":
        q = torch.randn(64, 8, D, device=dev, dtype=torch.bfloat16) * 0.5
        qf, qs = attn.quantize_q_ragged(q, 8)
        k_list = [torch.randn(64, 1, D, device=dev, dtype=torch.bfloat16) * 0.5]
        v_list = [torch.randn(64, 1, D, device=dev, dtype=torch.bfloat16) * 0.5]
        kp, k_cs, vp, v_cs, kv_idx, kv_ind, kv_last = build_paged(attn, k_list, v_list, 32, dev, False)
        qo = torch.tensor([0, 64], dtype=torch.int32, device=dev)
        plan = attn.plan_paged_prefill(qo_indptr_cpu=qo.cpu(), num_q_heads=8, device=dev)
        kp_pad = torch.empty(kp.numel() + 16, dtype=torch.uint8, device=dev)
        kp_pad[4:4 + kp.numel()].copy_(kp.view(torch.uint8).view(-1))
        kp_bad = kp_pad[4:4 + kp.numel()].view(torch.float8_e4m3fn).view(kp.shape)
        assert kp_bad.data_ptr() % 16 == 4
        o = plan.run(qf, qs, kp_bad, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True)
        torch.cuda.synchronize()
        print(f"OK ptr%16={kp_bad.data_ptr()%16} finite={bool(torch.isfinite(o).all().item())}")


def run_main():
    dev = torch.device("cuda:0")
    attn = fso.attention
    print("=" * 72)
    print("ROUND-4 AUDIT PROBE 2: ATTENTION PREFILL & PAGED PREFILL D=256 + FULL-RATE PV")
    print("=" * 72)

    # ------------------------------------------------------------------
    # [1] Lazy-Rescale Adversarial OOD Probe (Contiguous D=256 & Paged D=256)
    # ------------------------------------------------------------------
    print("\n[1] Lazy-Rescale Adversarial OOD Probe (ascending +0.74/+0.49 jumps, spikes, scale=0, huge m*scale, NaN/Inf)")
    D = 256
    scale = 1.0 / math.sqrt(D)  # 1/16 = 0.0625
    log2e = 1.4426950408889634
    # Craft Q = [1, 0, 0, ...]*16 so Q @ K = 16 * K[..., 0], score * scale_log2 = K[..., 0] * log2e!
    # For contiguous prefill (Bc=64, 2 WGs strided -> each WG sees tiles 0,2,4... and 1,3,5...):
    # Use 32 tiles (Sk=2048 -> 16 tiles per WG!) with K[..., 0] ramping by +0.74/log2e per WG-tile!
    # Tile t64 has K_val = (t64 // 2) * (0.74 / log2e) so within EACH WG consecutive tiles jump by EXACTLY +0.74 log2!
    # Also craft staircase right at +0.749 (skip!) and +0.751 (trigger!) and alternating V sign so any scaling error explodes!
    for label, step_log2, sk_tiles in [
        ("pf_ramp_0.74_x16", 0.74, 32),
        ("pf_ramp_0.749_x16", 0.749, 32),
        ("pf_ramp_0.49_x16", 0.49, 32),
        ("pf_ramp_0.37_x32", 0.37, 64),
        ("pf_spike_pm100",   0.0,  8),
        ("pf_spike_pm1000",  0.0,  8),
    ]:
        Sk = sk_tiles * 64
        Sq = 64
        Hq, Hkv = 8, 1
        q = torch.zeros((1, Sq, Hq, D), device=dev, dtype=torch.bfloat16)
        k = torch.zeros((1, Sk, Hkv, D), device=dev, dtype=torch.bfloat16)
        torch.manual_seed(42)
        v = torch.randn((1, Sk, Hkv, D), device=dev, dtype=torch.bfloat16) * 0.5
        if step_log2 > 0:
            # Make Q[:, :, :, 0] = 16.0 -> dot = 16 * k0, scaled_log2 = k0 * log2e
            q[:, :, :, 0] = 16.0
            for t64 in range(sk_tiles):
                wg_it = t64 // 2
                k_val = (wg_it * step_log2) / log2e
                k[:, t64 * 64:(t64 + 1) * 64, :, 0] = k_val
                # Add slight variation across columns
                k[:, t64 * 64 + 32:(t64 + 1) * 64, :, 0] = k_val - 0.1
                # Flip V sign per tile so any mis-scaling between tiles causes huge error!
                v[:, t64 * 64:(t64 + 1) * 64, :, :] *= (1.0 if (wg_it % 2 == 0) else -1.0)
        elif "1000" in label:
            q = torch.randn((1, Sq, Hq, D), device=dev, dtype=torch.bfloat16) * 32.0
            k = torch.randn((1, Sk, Hkv, D), device=dev, dtype=torch.bfloat16) * 32.0
        else:
            q = torch.randn((1, Sq, Hq, D), device=dev, dtype=torch.bfloat16) * 10.0
            k = torch.randn((1, Sk, Hkv, D), device=dev, dtype=torch.bfloat16) * 10.0

        qf, qs = attn.pre_quantize_q(q)
        kf, ks = attn.pre_quantize_k(k)
        vf, vs = attn.pre_quantize_v(v)
        o_pf = attn.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=scale, causal=False)
        qd, kd, vd = dequant_prefill_qkv_fp64(qf, qs, kf, ks, vf, vs)
        ref_deq = fp64_sdpa_dense(qd, kd, vd, causal=False, scale=scale)
        ref_pure = fp64_sdpa_dense(q, k, v, causal=False, scale=scale)
        md = _metrics(o_pf, ref_deq)
        mp = _metrics(o_pf, ref_pure)
        print(f"  CONTIG {label:18s}: vs_deq64(cos={md['cos']:.6f} rel={md['rel_l2']:.4e} max={md['max_abs']:.4f} fin={md['finite']}) | vs_pure64(cos={mp['cos']:.6f} rel={mp['rel_l2']:.4e})", flush=True)

        # Same adversarial Q,K,V on Paged Prefill D=256 (fast_ps32_h1=1 AND fast_ps32_h1=0 via ps=64)!
        q_r = q.reshape(Sq, Hq, D).contiguous()
        qfr, qsr = attn.quantize_q_ragged(q_r, Hq)
        for ps in (32, 64):
            kp, k_cs, vp, v_cs, kv_idx, kv_ind, kv_last = build_paged(
                attn, [k[0]], [v[0]], ps, dev, shuffle_pages=True
            )
            qo = torch.tensor([0, Sq], dtype=torch.int32, device=dev)
            plan = attn.plan_paged_prefill(qo_indptr_cpu=qo.cpu(), num_q_heads=Hq, device=dev)
            o_pg = plan.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=False)
            qdp, kdp, vdp, qlp = dequant_paged_qkv_fp64(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, ps)
            ref_pg_deq = fp64_sdpa_ragged(qdp, kdp, vdp, qlp, causal=False, scale=scale)
            mdp = _metrics(o_pg, ref_pg_deq)
            print(f"  PAGED(ps={ps:2d}) {label:15s}: vs_deq64(cos={mdp['cos']:.6f} rel={mdp['rel_l2']:.4e} max={mdp['max_abs']:.4f} fin={mdp['finite']})", flush=True)

    # Check R2-C1 carry-over on NEW Round-4 D=256 kernels: scale=0.0 AND huge m*scale >= 2^27!
    print("\n  -- R2-C1 Exponent-Folding & scale=0.0 Check on New Round-4 D=256 Kernels --")
    torch.manual_seed(7)
    q = torch.randn((1, 64, 8, D), device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn((1, 96, 1, D), device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn((1, 96, 1, D), device=dev, dtype=torch.bfloat16) * 0.5
    qf, qs = attn.pre_quantize_q(q); kf, ks = attn.pre_quantize_k(k); vf, vs = attn.pre_quantize_v(v)
    o_z0 = attn.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=0.0, causal=True)
    qd, kd, vd = dequant_prefill_qkv_fp64(qf, qs, kf, ks, vf, vs)
    ref_z0 = fp64_sdpa_dense(qd, kd, vd, causal=True, scale=0.0)
    m_z0 = _metrics(o_z0, ref_z0)
    print(f"  D256_contig scale=0.0 causal=1 (Sk=96): finite={m_z0['finite']} nan={m_z0['nan']} cos={m_z0['cos']} rel={m_z0['rel_l2']}", flush=True)

    # Huge magnitude (natural 1e4 BF16 Q/K at normal 1/sqrt(D)) -> m*scale_log2 ~ 1.8e8 >= 2^27!
    q_big = torch.full((1, 64, 8, D), 3500.0, device=dev, dtype=torch.bfloat16)
    k_big = torch.full((1, 128, 1, D), 3500.0, device=dev, dtype=torch.bfloat16)
    v_big = torch.randn((1, 128, 1, D), device=dev, dtype=torch.bfloat16) * 0.5
    qfb, qsb = attn.pre_quantize_q(q_big); kfb, ksb = attn.pre_quantize_k(k_big); vfb, vsb = attn.pre_quantize_v(v_big)
    o_big = attn.mxfp8_fwd(qfb, qsb, kfb, ksb, vfb, vsb, softmax_scale=scale, causal=False)
    qdb, kdb, vdb = dequant_prefill_qkv_fp64(qfb, qsb, kfb, ksb, vfb, vsb)
    ref_big = fp64_sdpa_dense(qdb, kdb, vdb, causal=False, scale=scale)
    m_big = _metrics(o_big, ref_big)
    print(f"  D256_contig natural_3500 (scale=1/16):  finite={m_big['finite']} cos={m_big['cos']:.6f} rel={m_big['rel_l2']:.4e} max={m_big['max_abs']:.4f}", flush=True)

    # Same on Paged Prefill D=256!
    q_r = q.reshape(64, 8, D).contiguous()
    qfr, qsr = attn.quantize_q_ragged(q_r, 8)
    kp, k_cs, vp, v_cs, kv_idx, kv_ind, kv_last = build_paged(attn, [k[0]], [v[0]], 32, dev, False)
    qo = torch.tensor([0, 64], dtype=torch.int32, device=dev)
    plan = attn.plan_paged_prefill(qo_indptr_cpu=qo.cpu(), num_q_heads=8, device=dev)
    o_pz0 = plan.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=0.0, causal=True)
    m_pz0 = _metrics(o_pz0, ref_z0[0])
    print(f"  D256_paged  scale=0.0 causal=1 (Sk=96): finite={m_pz0['finite']} nan={m_pz0['nan']}", flush=True)

    qfr_b, qsr_b = attn.quantize_q_ragged(q_big.reshape(64, 8, D).contiguous(), 8)
    kp_b, k_cs_b, vp_b, v_cs_b, kv_idx_b, kv_ind_b, kv_last_b = build_paged(attn, [k_big[0]], [v_big[0]], 32, dev, False)
    o_pbig = plan.run(qfr_b, qsr_b, kp_b, k_cs_b, vp_b, v_cs_b, qo, kv_idx_b, kv_ind_b, kv_last_b, softmax_scale=scale, causal=False)
    qdpb, kdpb, vdpb, qlpb = dequant_paged_qkv_fp64(qfr_b, qsr_b, kp_b, k_cs_b, vp_b, v_cs_b, qo, kv_idx_b, kv_ind_b, kv_last_b, 32)
    ref_pbig = fp64_sdpa_ragged(qdpb, kdpb, vdpb, qlpb, causal=False, scale=scale)
    m_pbig = _metrics(o_pbig, ref_pbig)
    print(f"  D256_paged  natural_3500 (scale=1/16):  finite={m_pbig['finite']} cos={m_pbig['cos']:.6f} rel={m_pbig['rel_l2']:.4e} max={m_pbig['max_abs']:.4f}", flush=True)

    # NaN isolation check (single NaN in Q row 0 head 0)
    q_nan = q.clone(); q_nan[0, 0, 0, 0] = float("nan")
    qfn, qsn = attn.pre_quantize_q(q_nan)
    o_nan = attn.mxfp8_fwd(qfn, qsn, kf, ks, vf, vs, softmax_scale=scale, causal=True)
    row0_h0_nan = bool(torch.isnan(o_nan[0, 0, 0]).any().item())
    other_fin = bool(torch.isfinite(o_nan[0, 1:]).all().item()) and bool(torch.isfinite(o_nan[0, 0, 1:]).all().item())
    print(f"  D256_contig NaN_isolation (row0,h0): row0_h0_has_nan={row0_h0_nan} other_all_finite={other_fin}", flush=True)

    # ------------------------------------------------------------------
    # [2] Full-Rate MXFP8 PV across ALL 4 head dims D={32, 64, 128, 256}
    # ------------------------------------------------------------------
    print("\n[2] Full-Rate MXFP8 PV Verification Across D={32, 64, 128, 256} (Paged Prefill vs FP64)")
    fail_pv = 0
    for d in (32, 64, 128, 256):
        sc = 1.0 / math.sqrt(d)
        for hkv in (1, 2):
            for ps in (32, 64, 96):
                for causal in (False, True):
                    torch.manual_seed(d * 17 + ps + hkv + int(causal))
                    q_lens = [1, 7, 17, 64, 129]
                    kv_lens = [33, 64, 96, 129, 257]
                    Hq = 8
                    q_cat = torch.randn(sum(q_lens), Hq, d, device=dev, dtype=torch.bfloat16) * 0.5
                    k_list = [torch.randn(kl, hkv, d, device=dev, dtype=torch.bfloat16) * 0.5 for kl in kv_lens]
                    v_list = [torch.randn(kl, hkv, d, device=dev, dtype=torch.bfloat16) * 0.5 for kl in kv_lens]
                    qfr, qsr = attn.quantize_q_ragged(q_cat, Hq)
                    kp, k_cs, vp, v_cs, kv_idx, kv_ind, kv_last = build_paged(attn, k_list, v_list, ps, dev, True)
                    qo = torch.tensor([0] + list(torch.cumsum(torch.tensor(q_lens), 0).tolist()), dtype=torch.int32, device=dev)
                    plan = attn.plan_paged_prefill(qo_indptr_cpu=qo.cpu(), num_q_heads=Hq, device=dev)
                    o = plan.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=sc, causal=causal)
                    qd, kd, vd, ql = dequant_paged_qkv_fp64(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, ps)
                    ref = fp64_sdpa_ragged(qd, kd, vd, ql, causal=causal, scale=sc)
                    m = _metrics(o, ref)
                    if not m["finite"] or m["cos"] < 0.9985 or m["rel_l2"] > 0.055:
                        fail_pv += 1
                        print(f"  FAIL D={d} Hkv={hkv} ps={ps} c={int(causal)}: cos={m['cos']:.6f} rel={m['rel_l2']:.4e} max={m['max_abs']:.4f} fin={m['finite']}", flush=True)
    print(f"  Full-rate PV sweep (4 D x 2 Hkv x 3 ps x 2 causal = 48 ragged cases): fails={fail_pv}/48", flush=True)

    # ------------------------------------------------------------------
    # [3] 8-Warp Fat-CTA D=256 Edge Lengths, WG0/WG1 Imbalance, Page Sizes, Shared Pages, Crash Checks
    # ------------------------------------------------------------------
    print("\n[3] 8-Warp Fat-CTA D=256 Edge Cases (Contiguous + Paged + Crash/Poison Probes)")
    # 3a: Contiguous D=256 edge sweep
    fail_c256 = 0
    for B, Sq, Sk, Hq, Hkv, causal in [
        (1, 64, 32, 8, 1, False),   # WG0 has 1 half-tile (has_sub1=0), WG1 has 0 tiles!
        (1, 64, 32, 8, 1, True),    # S_q > S_k causal=1 (rows 32..63 attend 0..31)
        (1, 64, 64, 8, 1, False),   # n_kv64 = 1 -> WG0=1, WG1=0
        (1, 64, 64, 8, 1, True),
        (1, 64, 96, 8, 1, False),   # n_kv64 = 2 -> WG0=1(full), WG1=1(half, has_sub1=0)!
        (1, 64, 96, 8, 1, True),
        (1, 64, 128, 8, 2, True),   # Hkv=2, S_q < S_k
        (1, 128, 64, 8, 1, True),   # S_q > S_k
        (1, 128, 160, 8, 4, False), # n_kv64 = 3 -> WG0=2(last half), WG1=1(full)!
        (1, 128, 160, 8, 4, True),
        (2, 256, 288, 8, 1, True),  # multi-batch, odd-32 tail, causal diagonal across tiles
        (4, 128, 256, 16, 2, True), # large total_work=128
    ]:
        torch.manual_seed(Sq * 31 + Sk * 7 + Hkv)
        q = torch.randn(B, Sq, Hq, D, device=dev, dtype=torch.bfloat16) * 0.5
        k = torch.randn(B, Sk, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5
        v = torch.randn(B, Sk, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5
        qf, qs = attn.pre_quantize_q(q); kf, ks = attn.pre_quantize_k(k); vf, vs = attn.pre_quantize_v(v)
        o = attn.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=scale, causal=causal)
        qd, kd, vd = dequant_prefill_qkv_fp64(qf, qs, kf, ks, vf, vs)
        ref = fp64_sdpa_dense(qd, kd, vd, causal=causal, scale=scale, top_left_causal=True)
        m = _metrics(o, ref)
        if not m["finite"] or m["cos"] < 0.9985 or m["rel_l2"] > 0.055:
            fail_c256 += 1
            print(f"  FAIL contig256 B={B} Sq={Sq} Sk={Sk} H={Hq}/{Hkv} c={int(causal)}: cos={m['cos']:.6f} rel={m['rel_l2']:.4e} max={m['max_abs']:.4f} fin={m['finite']}", flush=True)
    print(f"  Contiguous D=256 edge sweep (12 cases): fails={fail_c256}/12", flush=True)

    # 3b: Paged D=256 extreme edge lengths, kv_len=0, S_q > S_k all-(-inf) rows, page_sizes={32,64,96,128,256}, shared pages
    fail_p256 = 0
    edge_lens = [1, 7, 16, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 257]
    for label, q_lens, kv_lens, Hkv, ps, causal, shared in [
        ("all_edge_fast32_c0",   edge_lens, edge_lens, 1, 32, False, False),
        ("all_edge_fast32_c1",   edge_lens, edge_lens, 1, 32, True,  False),
        ("all_edge_hkv4_ps32",   edge_lens, edge_lens, 4, 32, True,  False),
        ("all_edge_ps64_c1",     edge_lens, edge_lens, 1, 64, True,  False),
        ("all_edge_ps96_c1",     edge_lens, edge_lens, 2, 96, True,  False),
        ("all_edge_ps128_c1",    edge_lens, edge_lens, 1, 128, True, False),
        ("all_edge_ps256_c1",    edge_lens, edge_lens, 2, 256, True, False),
        ("all_kv0_fast32",       [1, 64, 129], [0, 0, 0], 1, 32, True, False),
        ("all_kv0_ps64",         [1, 64, 129], [0, 0, 0], 2, 64, False, False),
        ("mixed_kv0_and_long",   [1, 33, 65, 129, 7], [0, 1, 0, 257, 32], 1, 32, True, False),
        ("sq_gt_sk_allneginf_c1",[64, 129, 33], [1, 32, 16], 1, 32, True, False),
        ("sq_gt_sk_allneginf_p64",[64, 129, 33], [1, 32, 16], 2, 64, True, False),
        ("sq_lt_sk_extend_c1",   [1, 7, 33, 65], [129, 257, 65, 513], 1, 32, True, False),
        ("shared_aliased_pages", [64, 64], [96, 96], 1, 32, True, True),
    ]:
        torch.manual_seed(hash(label) & 0xFFFF)
        Hq = 8
        q_cat = torch.randn(sum(q_lens), Hq, D, device=dev, dtype=torch.bfloat16) * 0.5
        k_list = [torch.randn(kl, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5 for kl in kv_lens]
        v_list = [torch.randn(kl, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5 for kl in kv_lens]
        qfr, qsr = attn.quantize_q_ragged(q_cat, Hq)
        kp, k_cs, vp, v_cs, kv_idx, kv_ind, kv_last = build_paged(
            attn, k_list, v_list, ps, dev, shuffle_pages=not shared, shared_page=shared
        )
        if shared:
            # Make seq 1 share seq 0's exact physical pages!
            n0 = int(kv_ind[1].item() - kv_ind[0].item())
            kv_idx[n0:2 * n0] = kv_idx[0:n0]
        qo = torch.tensor([0] + list(torch.cumsum(torch.tensor(q_lens), 0).tolist()), dtype=torch.int32, device=dev)
        plan = attn.plan_paged_prefill(qo_indptr_cpu=qo.cpu(), num_q_heads=Hq, device=dev)
        o = plan.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=causal)
        qd, kd, vd, ql = dequant_paged_qkv_fp64(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, ps)
        ref = fp64_sdpa_ragged(qd, kd, vd, ql, causal=causal, scale=scale)
        m = _metrics(o, ref)
        ok = m["finite"] and m["cos"] >= 0.9985 and m["rel_l2"] <= 0.055
        if not ok:
            fail_p256 += 1
        print(f"  {label:24s}: cos={m['cos']:.6f} rel={m['rel_l2']:.4e} max={m['max_abs']:.4f} fin={m['finite']} {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"  Paged D=256 edge sweep: fails={fail_p256}/14", flush=True)

    # 3c: V_pool tail 0x7F NaN check on new D=256
    q_cat = torch.randn(64, 8, D, device=dev, dtype=torch.bfloat16) * 0.5
    qfr, qsr = attn.quantize_q_ragged(q_cat, 8)
    kp, k_cs, vp, v_cs, kv_idx, kv_ind, kv_last = build_paged(
        attn, [torch.randn(33, 1, D, device=dev, dtype=torch.bfloat16) * 0.5],
        [torch.randn(33, 1, D, device=dev, dtype=torch.bfloat16) * 0.5],
        32, dev, shuffle_pages=False, poison_tail_nan=True
    )
    qo = torch.tensor([0, 64], dtype=torch.int32, device=dev)
    plan = attn.plan_paged_prefill(qo_indptr_cpu=qo.cpu(), num_q_heads=8, device=dev)
    o_pois = plan.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True)
    print(f"  D256_paged V_pool_tail_0x7F (kv_len=33, ps=32): nan={int(torch.isnan(o_pois).sum().item())}/{o_pois.numel()}", flush=True)

    # 3d: Subprocess crash checks (seq_k=0 TMA extent 0, misaligned q_scales, misaligned k_pool)
    print("\n  -- Subprocess Crash / Alignment Probes on New D=256 --")
    for m_name in ("prefill_seqk0", "prefill_unaligned_qs", "paged_unaligned_qs", "paged_unaligned_kpool"):
        rc, out = run_subproc(m_name, timeout_s=15)
        last_line = out.splitlines()[-1] if out else ""
        print(f"  {m_name:24s}: rc={rc} | {last_line[:140]}", flush=True)

    # ------------------------------------------------------------------
    # [4] CUDA Graph Capture + In-Place OOD Mutation + 1,000-Call TMA Leak Test
    # ------------------------------------------------------------------
    print("\n[4] CUDA Graph In-Place OOD Mutation & 1,000-Call TMA Descriptor Leak Test (D=256)")
    # 4a: Contiguous D=256 Graph + OOD mutation
    q = torch.randn(1, 128, 8, D, device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn(1, 160, 1, D, device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, 160, 1, D, device=dev, dtype=torch.bfloat16) * 0.5
    qf, qs = attn.pre_quantize_q(q); kf, ks = attn.pre_quantize_k(k); vf, vs = attn.pre_quantize_v(v)
    s_cap = torch.cuda.Stream()
    with torch.cuda.stream(s_cap):
        _ = attn.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=scale, causal=True)
    torch.cuda.synchronize()
    g_pf = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_pf, stream=s_cap):
        o_pf_g = attn.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=scale, causal=True)
    # Mutate in-place with OOD 20x values!
    q2 = torch.randn_like(q) * 10.0; k2 = torch.randn_like(k) * 10.0; v2 = torch.randn_like(v) * 10.0
    qf2, qs2 = attn.pre_quantize_q(q2); kf2, ks2 = attn.pre_quantize_k(k2); vf2, vs2 = attn.pre_quantize_v(v2)
    qf.copy_(qf2); qs.copy_(qs2); kf.copy_(kf2); ks.copy_(ks2); vf.copy_(vf2); vs.copy_(vs2)
    g_pf.replay(); torch.cuda.synchronize()
    o_pf_e = attn.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=scale, causal=True)
    torch.cuda.synchronize()
    print(f"  Contig D=256 Graph OOD mutation exact_eq_eager={torch.equal(o_pf_g, o_pf_e)} finite={bool(torch.isfinite(o_pf_g).all().item())}", flush=True)

    # 4b: Paged D=256 Graph + In-Place Page-Table + OOD KV Mutation (fast=1 and fast=0)
    for tag, Hkv, ps in [("fast32_h1", 1, 32), ("gen_ps64_h2", 2, 64)]:
        q_lens = [33, 65]
        kv_lens = [96, 129]
        q_cat = torch.randn(sum(q_lens), 8, D, device=dev, dtype=torch.bfloat16) * 0.5
        k_list = [torch.randn(kl, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5 for kl in kv_lens]
        v_list = [torch.randn(kl, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5 for kl in kv_lens]
        qfr, qsr = attn.quantize_q_ragged(q_cat, 8)
        kp, k_cs, vp, v_cs, kv_idx, kv_ind, kv_last = build_paged(attn, k_list, v_list, ps, dev, True)
        qo = torch.tensor([0, 33, 98], dtype=torch.int32, device=dev)
        plan = attn.plan_paged_prefill(qo_indptr_cpu=qo.cpu(), num_q_heads=8, device=dev)
        with torch.cuda.stream(s_cap):
            _ = plan.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True)
        torch.cuda.synchronize()
        g_pg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_pg, stream=s_cap):
            o_pg_g = plan.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True)
        # Mutate Q, K/V pools, AND reverse page table AND shorten kv_last in-place!
        q_cat2 = torch.randn_like(q_cat) * 8.0
        qfr2, qsr2 = attn.quantize_q_ragged(q_cat2, 8)
        qfr.copy_(qfr2); qsr.copy_(qsr2)
        kv_idx.copy_(kv_idx.flip(0))
        kv_last.copy_(torch.tensor([1, 17], dtype=torch.int32, device=dev))
        v_cs.mul_(5.0)
        g_pg.replay(); torch.cuda.synchronize()
        o_pg_e = plan.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True)
        torch.cuda.synchronize()
        print(f"  Paged D=256 ({tag:11s}) Graph OOD+pagetable mutation exact_eq_eager={torch.equal(o_pg_g, o_pg_e)} finite={bool(torch.isfinite(o_pg_g).all().item())}", flush=True)

    # 4c: 1,000-call TMA descriptor leak test across varying shapes & page sizes
    shapes_c = [(64, 32), (64, 96), (128, 128), (128, 256), (256, 320)]
    c_inputs = []
    for Sq, Sk in shapes_c:
        q_ = torch.randn(1, Sq, 8, D, device=dev, dtype=torch.bfloat16) * 0.2
        k_ = torch.randn(1, Sk, 1, D, device=dev, dtype=torch.bfloat16) * 0.2
        v_ = torch.randn(1, Sk, 1, D, device=dev, dtype=torch.bfloat16) * 0.2
        c_inputs.append((*attn.pre_quantize_q(q_), *attn.pre_quantize_k(k_), *attn.pre_quantize_v(v_)))
        _ = attn.mxfp8_fwd(*c_inputs[-1], softmax_scale=scale, causal=True)
    p_inputs = []
    for Hkv, ps, kl in [(1, 32, 96), (1, 32, 160), (2, 32, 128), (1, 64, 192), (2, 96, 192)]:
        q_ = torch.randn(65, 8, D, device=dev, dtype=torch.bfloat16) * 0.2
        qfr, qsr = attn.quantize_q_ragged(q_, 8)
        kp, k_cs, vp, v_cs, kv_idx, kv_ind, kv_last = build_paged(
            attn, [torch.randn(kl, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.2],
            [torch.randn(kl, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.2], ps, dev, False
        )
        qo = torch.tensor([0, 65], dtype=torch.int32, device=dev)
        plan = attn.plan_paged_prefill(qo_indptr_cpu=qo.cpu(), num_q_heads=8, device=dev)
        p_inputs.append((plan, qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last))
        _ = plan.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True)
    torch.cuda.synchronize()
    free0, _ = torch.cuda.mem_get_info(dev)
    alloc0 = torch.cuda.memory_allocated(dev)
    for i in range(500):
        o = attn.mxfp8_fwd(*c_inputs[i % len(c_inputs)], softmax_scale=scale, causal=(i % 2 == 0))
        del o
        pl, qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last = p_inputs[i % len(p_inputs)]
        o2 = pl.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=(i % 2 == 1))
        del o2
    torch.cuda.synchronize()
    free1, _ = torch.cuda.mem_get_info(dev)
    alloc1 = torch.cuda.memory_allocated(dev)
    print(f"  1000 varying-shape D=256 TMA calls (500 contig + 500 paged): driver_free_delta_MB={(free0-free1)/1048576.0:+.2f} torch_alloc_delta_MB={(alloc1-alloc0)/1048576.0:+.2f}", flush=True)


def subproc_d256_racecheck():
    """Single launch of each new Round-4 D=256 attention kernel for compute-sanitizer --tool racecheck."""
    dev = torch.device("cuda:0")
    attn = fso.attention
    D = 256
    scale = 1.0 / math.sqrt(D)
    torch.manual_seed(11)
    # 1. Contig D=256 multi-tile (Sq=128, Sk=256, Hq=8, Hkv=1, causal=True)
    q = torch.randn(1, 128, 8, D, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn(1, 256, 1, D, device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn(1, 256, 1, D, device=dev, dtype=torch.bfloat16) * 0.25
    qf, qs = attn.pre_quantize_q(q); kf, ks = attn.pre_quantize_k(k); vf, vs = attn.pre_quantize_v(v)
    torch.cuda.synchronize()
    print("LAUNCH attn_fwd_d256", flush=True)
    o = attn.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=scale, causal=True)
    torch.cuda.synchronize()
    print(f"DONE   attn_fwd_d256 o[0,0,0,0]={float(o[0,0,0,0]):.4f}", flush=True)

    # 2. Paged D=256 fast_ps32_h1=1 (Sq=65, Sk=193, Hq=8, Hkv=1, ps=32)
    qfr, qsr = attn.quantize_q_ragged(torch.randn(65, 8, D, device=dev, dtype=torch.bfloat16) * 0.25, 8)
    kp, k_cs, vp, v_cs, kv_idx, kv_ind, kv_last = build_paged(
        attn, [torch.randn(193, 1, D, device=dev, dtype=torch.bfloat16) * 0.25],
        [torch.randn(193, 1, D, device=dev, dtype=torch.bfloat16) * 0.25], 32, dev, True
    )
    qo = torch.tensor([0, 65], dtype=torch.int32, device=dev)
    plan = attn.plan_paged_prefill(qo_indptr_cpu=qo.cpu(), num_q_heads=8, device=dev)
    torch.cuda.synchronize()
    print("LAUNCH attn_paged_d256_fast32_h1", flush=True)
    o2 = plan.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True)
    torch.cuda.synchronize()
    print(f"DONE   attn_paged_d256_fast32_h1 o2[0,0,0]={float(o2[0,0,0]):.4f}", flush=True)

    # 3. Paged D=256 general path (Sq=65, Sk=193, Hq=8, Hkv=2, ps=64)
    kp2, k_cs2, vp2, v_cs2, kv_idx2, kv_ind2, kv_last2 = build_paged(
        attn, [torch.randn(193, 2, D, device=dev, dtype=torch.bfloat16) * 0.25],
        [torch.randn(193, 2, D, device=dev, dtype=torch.bfloat16) * 0.25], 64, dev, True
    )
    torch.cuda.synchronize()
    print("LAUNCH attn_paged_d256_gen_ps64", flush=True)
    o3 = plan.run(qfr, qsr, kp2, k_cs2, vp2, v_cs2, qo, kv_idx2, kv_ind2, kv_last2, softmax_scale=scale, causal=True)
    torch.cuda.synchronize()
    print(f"DONE   attn_paged_d256_gen_ps64 o3[0,0,0]={float(o3[0,0,0]):.4f}", flush=True)


def subproc_d256_r2c1_nan():
    """Verify R2-C1 magnitude collapse (m*scale >= 2^27, non-uniform K) & direct FP8 NaN isolation."""
    dev = torch.device("cuda:0")
    attn = fso.attention
    D = 256
    scale = 1.0 / math.sqrt(D)
    torch.manual_seed(9)
    # Non-uniform huge magnitude: Q=3500, K[0:64]=3500, K[64:128]=3499.9 -> diff in scaled_log2 ~ 0.8 (small!)
    # Wait: BF16 at 3500 has step 16 -> use Q[:, :, :, 0]=3500, Q[:, :, :, 1]=1.0, K[0:64, 0]=3500, K[64:128, 0]=3500, K[0:64, 1]=16.0, K[64:128, 1]=0.0
    # Better: Q=4096 on dim 0..254, 1.0 on dim 255 -> dot_base = 255 * 4096 * 4096 = 4.28e9 -> m*scale_log2 = 3.86e8 > 2^28!
    # Dim 255: K[0:64]=16 -> +16*scale_log2=+1.44; K[64:128]=0 -> diff = -1.44 log2!
    # True softmax gives ~73% weight to tile 0 and ~27% to tile 1; if +8.0 is lost in m_bias = 8.0 - 3.86e8,
    # tile 0 gets 2^0=1.0 and tile 1 gets 2^-1.44=0.37 (still non-zero), whereas with diff=-6.0 log2:
    # true: tile 0 gets 2^8=256, tile 1 gets 2^2=4.0; broken m_bias: tile 0 gets 2^0=1.0, tile 1 gets 2^-6=0.0156 (or 0 for -10)!
    # Even simpler: Q=3000 on 0..255 gives m*scale_log2 = 256*9e6*0.09017 = 2.08e8 -> f32 ULP at 2.08e8 is 16.0!
    # So 8.0 - m*scale_log2 rounds to -m*scale_log2 (exact!) or -m*scale_log2 + 16.0 (OVERFLOWS FP8 448 -> NaN/Inf!!)!
    # Let's test a sweep of Q/K magnitudes around 2^27..2^30!
    # Non-zero-ref R2-C1 exponent-folding collapse check:
    # Set Q[.., 0:224] = mag, K[.., 0:224] = mag (constant huge base dot = 224*mag^2 -> m*scale_log2 ~ 2e8 > 2^27,
    # where FP32 ULP >= 16.0 so 8.0 - m*scale_log2 drops or rounds +8.0!).
    # Put a tiny genuine score diff (-2.0 log2) in a separate 32-elem MXFP8 block (dims 224:256, independent scale!),
    # and distinct non-cancelling V (+1.0 on tile 0, -3.0 on tile 1) so true FP64 ref is strictly non-zero!
    v = torch.ones((1, 128, 1, D), device=dev, dtype=torch.bfloat16)
    v[:, 64:, :, :] = -3.0
    vf, vs = attn.pre_quantize_v(v)
    for mag in (2000.0, 2600.0, 3000.0, 4096.0, 8192.0):
        q = torch.zeros((1, 64, 8, D), device=dev, dtype=torch.bfloat16)
        k = torch.zeros((1, 128, 1, D), device=dev, dtype=torch.bfloat16)
        q[:, :, :, :224] = mag
        k[:, :, :, :224] = mag
        # Separate 32-elem block dims 224:256: Q=1.0, K[:64]=1.0, K[64:]=-1.0 -> delta_dot = -64 -> delta_log2 ~ -5.77
        #Wait: at 224*mag^2 ~ 2e9, FP32 addition (2e9 + 32) loses 32 anyway; use exact tile-0/tile-1 diff = 0 on QK
        # and inspect if m_bias rounding (+16 or -16!) causes FP8 overflow to NaN/Inf or P=0 collapse!
        # Wait: when 8.0 - m*sc_log2 rounds UP to -m*sc_log2 + 16.0, ex2(16) = 65536 -> saturates FP8 to 448/NaN;
        # when 8.0 - m*sc_log2 rounds DOWN to -m*sc_log2 - 8.0 (at ULP=32), fma = -8.0 -> ex2(-8) = 1/256 -> OK,
        # and at m*sc_log2 = 2^28..2^30 (ULP=32..64), fma(s, sc_log2, 8 - m*sc_log2) can become -16 -> ex2(-16) = 0 -> l=0 -> 0.0 output!
        q[:, :, :, 224:] = 1.0
        k[:, :64, :, 224:] = 1.0
        k[:, 64:, :, 224:] = 0.0
        qf, qs = attn.pre_quantize_q(q); kf, ks = attn.pre_quantize_k(k)
        qd, kd, vd = dequant_prefill_qkv_fp64(qf, qs, kf, ks, vf, vs)
        s0 = float((qd[0, 0, 0] * kd[0, 0, 0]).sum().item()) * scale * math.log2(math.e)
        o_pf = attn.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=scale, causal=False)
        ref = fp64_sdpa_dense(qd, kd, vd, causal=False, scale=scale)
        m = _metrics(o_pf, ref)
        qfr, qsr = attn.quantize_q_ragged(q.reshape(64, 8, D).contiguous(), 8)
        kp, k_cs, vp, v_cs, kv_idx, kv_ind, kv_last = build_paged(attn, [k[0]], [v[0]], 32, dev, False)
        qo = torch.tensor([0, 64], dtype=torch.int32, device=dev)
        plan = attn.plan_paged_prefill(qo_indptr_cpu=qo.cpu(), num_q_heads=8, device=dev)
        o_pg = plan.run(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=False)
        qdp, kdp, vdp, qlp = dequant_paged_qkv_fp64(qfr, qsr, kp, k_cs, vp, v_cs, qo, kv_idx, kv_ind, kv_last, 32)
        mp = _metrics(o_pg, fp64_sdpa_ragged(qdp, kdp, vdp, qlp, causal=False, scale=scale))
        print(f"  R2-C1 mag={mag:6.1f} m*sc_log2={s0:.3e} ref_norm={float(ref.norm()):.1f}: contig(fin={m['finite']} cos={m['cos']:.6f} rel={m['rel_l2']:.4e} max={m['max_abs']:.4f} mean={float(o_pf.float().mean()):.4f}) | paged(fin={mp['finite']} cos={mp['cos']:.6f} rel={mp['rel_l2']:.4e} mean={float(o_pg.float().mean()):.4f})", flush=True)

    # Direct FP8 NaN isolation (set q_fp8[0, 0, 0, 0] = 0x7F directly, leaving q_scales clean!)
    q = torch.randn((1, 64, 8, D), device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn((1, 96, 1, D), device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn((1, 96, 1, D), device=dev, dtype=torch.bfloat16) * 0.5
    qf, qs = attn.pre_quantize_q(q); kf, ks = attn.pre_quantize_k(k); vf, vs = attn.pre_quantize_v(v)
    qf_nan = qf.clone()
    qf_nan.view(torch.uint8)[0, 0, 0, 0] = 0x7F  # FP8 NaN only at row 0, head 0
    o_nan = attn.mxfp8_fwd(qf_nan, qs, kf, ks, vf, vs, softmax_scale=scale, causal=True)
    r0h0 = bool(torch.isnan(o_nan[0, 0, 0]).all().item())
    r1_15_h0_nan = int(torch.isnan(o_nan[0, 1:16, 0]).sum().item())
    r16_63_h0_nan = int(torch.isnan(o_nan[0, 16:, 0]).sum().item())
    other_h_nan = int(torch.isnan(o_nan[0, :, 1:]).sum().item())
    print(f"  Direct FP8 NaN at (row0,h0): row0_all_nan={r0h0} rows1..15_h0_nan={r1_15_h0_nan} rows16..63_h0_nan={r16_63_h0_nan} other_heads_nan={other_h_nan}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--subproc":
        mode = sys.argv[2]
        if mode == "d256_racecheck":
            subproc_d256_racecheck()
        elif mode == "d256_r2c1_nan":
            subproc_d256_r2c1_nan()
        else:
            subproc_crash_tests(mode)
    else:
        run_main()
