#!/usr/bin/env python3
"""Adversarial FP64 & OOD audit probe for SM120 MXFP8 Attention family.

Covers:
1. Lead 1: Exact root-cause analysis of `paged_d128_ps32_c1_n5`
   (q_lens=[1,7,17,64,129], kv_lens=[129,135,145,192,257], Hq=8, Hkv=2, D=128, ps=32)
   comparing BOTH v2 and 0.3.0 against pure FP64 SDPA (both BF16 inputs AND exact
   dequantized FP8 inputs) + synthetic unaligned q_lo=8 scale-jump trap (10^5 jump!).
2. Extreme-value & OOD probes across prefill, paged_prefill, and decode_paged
   (splits=1 & splits=8) vs pure FP64 SDPA:
   - logits +-20, +-80, single +50 dominant key, all-equal keys, all -100
   - huge Q/K scale magnitudes (testing 8.0 - new_max * scale bias loss!)
   - softmax_scale = 0.0 with causal mask / partial tile mask
   - seq_lens = [0, 1, 31, 32, 33], non-power-of-2 page_size = 96
   - V_pool / K_pool tail slot NaN (0x7F) poisoning
   - alpha == 1.0 skip path (equal max across tiles + single-lane NaN)
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile

import torch


def _metrics(cand: torch.Tensor, ref64: torch.Tensor) -> dict[str, float]:
    c = cand.double()
    r = ref64.double()
    finite_c = bool(torch.isfinite(c).all())
    finite_r = bool(torch.isfinite(r).all())
    if not finite_c or not finite_r:
        return {
            "finite_c": finite_c,
            "finite_r": finite_r,
            "nan_c": int(torch.isnan(c).sum().item()),
            "inf_c": int(torch.isinf(c).sum().item()),
            "cos": float("nan"),
            "rel_l2": float("nan"),
            "max_abs": float("nan"),
        }
    diff = c - r
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    r_norm = float(r.norm().item())
    c_norm = float(c.norm().item())
    rel_l2 = float(diff.norm().item()) / (r_norm + 1e-30)
    cos = float((c.flatten() @ r.flatten()).item()) / (c_norm * r_norm + 1e-30)
    if r_norm == 0.0 and c_norm == 0.0:
        cos = 1.0
        rel_l2 = 0.0
    return {
        "finite_c": True,
        "finite_r": True,
        "nan_c": 0,
        "inf_c": 0,
        "cos": cos,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
    }


def _fp64_sdpa_dense(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, scale: float) -> torch.Tensor:
    B, Sq, Hq, D = q.shape
    Sk = k.shape[1]
    Hkv = k.shape[2]
    gqa = Hq // Hkv
    qf = q.double().permute(0, 2, 1, 3)
    kf = k.double().repeat_interleave(gqa, dim=2).permute(0, 2, 1, 3)
    vf = v.double().repeat_interleave(gqa, dim=2).permute(0, 2, 1, 3)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * float(scale)
    if causal:
        hist = Sk - Sq
        q_idx = torch.arange(Sq, device=q.device).unsqueeze(1)
        k_idx = torch.arange(Sk, device=q.device).unsqueeze(0)
        mask = k_idx > (hist + q_idx)
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    all_neg_inf = torch.isneginf(scores).all(dim=-1, keepdim=True)
    scores_safe = torch.where(all_neg_inf, torch.zeros_like(scores), scores)
    p = torch.softmax(scores_safe, dim=-1)
    p = torch.where(all_neg_inf, torch.zeros_like(p), p)
    return torch.matmul(p, vf).permute(0, 2, 1, 3).contiguous()


def _fp64_sdpa_ragged(
    q: torch.Tensor,
    k_list: list[torch.Tensor],
    v_list: list[torch.Tensor],
    q_lens: list[int],
    causal: bool,
    scale: float,
) -> torch.Tensor:
    outs = []
    q_off = 0
    for ql, k_b, v_b in zip(q_lens, k_list, v_list):
        q_b = q[q_off : q_off + ql].unsqueeze(0)
        if k_b.shape[0] == 0:
            outs.append(torch.zeros((ql, q.shape[1], q.shape[2]), dtype=torch.float64, device=q.device))
        else:
            o_b = _fp64_sdpa_dense(q_b, k_b.unsqueeze(0), v_b.unsqueeze(0), causal=causal, scale=scale)[0]
            outs.append(o_b)
        q_off += ql
    return torch.cat(outs, dim=0)


def _build_paged_kv_ragged(dec_bk, k_list, v_list, page_size: int, device: torch.device, shuffle_pages: bool = True):
    H_kv, D = k_list[0].size(1), k_list[0].size(2)
    last_lens, padded_K, padded_V, pages_per_b = [], [], [], []
    for k_bf16, v_bf16 in zip(k_list, v_list):
        S = k_bf16.size(0)
        if S == 0:
            last_lens.append(0)
            pages_per_b.append(0)
            continue
        n_pages = (S + page_size - 1) // page_size
        S_pad = n_pages * page_size
        if S_pad > S:
            k_full = torch.cat([k_bf16, torch.zeros(S_pad - S, H_kv, D, dtype=k_bf16.dtype, device=device)], dim=0)
            v_full = torch.cat([v_bf16, torch.zeros(S_pad - S, H_kv, D, dtype=v_bf16.dtype, device=device)], dim=0)
        else:
            k_full, v_full = k_bf16, v_bf16
        last_lens.append(S - (n_pages - 1) * page_size)
        padded_K.append(k_full.reshape(1, S_pad, H_kv, D))
        padded_V.append(v_full.reshape(1, S_pad, H_kv, D))
        pages_per_b.append(n_pages)

    all_K = torch.cat([kf.reshape(-1, H_kv, D) for kf in padded_K], dim=0)
    all_V = torch.cat([vf.reshape(-1, H_kv, D) for vf in padded_V], dim=0)
    k_chan_scale = dec_bk.compute_k_chan_scale(all_K)
    v_chan_scale = dec_bk.compute_v_chan_scale(all_V)

    K_caches, V_caches = [], []
    for kf, vf in zip(padded_K, padded_V):
        Kq, _, Vq, _ = dec_bk.quantize_kv_to_paged(
            kf, vf, page_size, k_chan_scale=k_chan_scale, v_chan_scale=v_chan_scale
        )
        K_caches.append(Kq.squeeze(0))
        V_caches.append(Vq.squeeze(0))

    k_pool_lin = torch.cat(K_caches, dim=0).contiguous()
    v_pool_lin = torch.cat(V_caches, dim=0).contiguous()
    total_P = k_pool_lin.size(0)

    if shuffle_pages and total_P > 1:
        g = torch.Generator(device=device)
        g.manual_seed(12345 + total_P + page_size + D)
        perm = torch.randperm(total_P, generator=g, device=device, dtype=torch.int64)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(total_P, device=device, dtype=torch.int64)
        k_pool = k_pool_lin[inv_perm].contiguous()
        v_pool = v_pool_lin[inv_perm].contiguous()
        paged_kv_indices = perm.to(torch.int32).contiguous()
    else:
        k_pool, v_pool = k_pool_lin, v_pool_lin
        paged_kv_indices = torch.arange(total_P, dtype=torch.int32, device=device)

    paged_kv_indptr = torch.zeros(len(pages_per_b) + 1, dtype=torch.int32, device=device)
    paged_kv_indptr[1:] = torch.tensor(pages_per_b, dtype=torch.int32, device=device).cumsum(0)
    last_page_len = torch.tensor(last_lens, dtype=torch.int32, device=device)
    return k_pool, k_chan_scale, v_pool, v_chan_scale, paged_kv_indices, paged_kv_indptr, last_page_len


def _dequant_q_ragged(q_fp8: torch.Tensor, q_scales: torch.Tensor) -> torch.Tensor:
    total_q, Hq, D = q_fp8.shape
    n_kblk = D // 32
    qf = q_fp8.double().reshape(total_q, Hq, n_kblk, 32)
    tile_ids = torch.arange(total_q, device=q_fp8.device) // 16
    s_exp = q_scales[tile_ids].to(torch.int32) - 127
    sf = torch.pow(2.0, s_exp.double()).unsqueeze(-1)
    return (qf * sf).reshape(total_q, Hq, D)


def _dequant_kv_paged(
    k_pool: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_pool: torch.Tensor,
    v_chan_scale: torch.Tensor,
    page_ids: list[int],
    kv_len: int,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    Hkv = k_pool.shape[2]
    D = k_pool.shape[3]
    if kv_len == 0:
        empty = torch.zeros((0, Hkv, D), dtype=torch.float64, device=k_pool.device)
        return empty, empty
    n_kblk = D // 32
    ks_exp = k_chan_scale.to(torch.int32) - 127
    ks = torch.pow(2.0, ks_exp.double())
    vs = v_chan_scale.double()

    k_chunks, v_chunks = [], []
    rem = kv_len
    for pid in page_ids:
        take = min(page_size, rem)
        kp = k_pool[pid, :take].double().reshape(take, Hkv, n_kblk, 32) * ks.unsqueeze(0).unsqueeze(-1)
        k_chunks.append(kp.reshape(take, Hkv, D))
        vp = v_pool[pid, :, :, :take].permute(2, 1, 0).double() * vs.unsqueeze(0)
        v_chunks.append(vp)
        rem -= take
    return torch.cat(k_chunks, dim=0), torch.cat(v_chunks, dim=0)


def _build_lead1_inputs(device: torch.device) -> dict:
    out = {}

    # Case A: EXACT paged_d128_ps32_c1_n5 from tests/test_attn_parity.py:219
    q_lens = [1, 7, 17, 64, 129]
    kv_lens = [129, 135, 145, 192, 257]
    H_q, H_kv, D, ps, causal = 8, 2, 128, 32, True
    g = torch.Generator(device=device)
    g.manual_seed(2000 + D * 17 + ps * 7 + int(causal) + sum(q_lens))
    q_list = [torch.randn((ql, H_q, D), generator=g, dtype=torch.bfloat16, device=device) * 0.5 for ql in q_lens]
    k_list = [torch.randn((kvl, H_kv, D), generator=g, dtype=torch.bfloat16, device=device) * 0.5 for kvl in kv_lens]
    v_list = [torch.randn((kvl, H_kv, D), generator=g, dtype=torch.bfloat16, device=device) * 0.5 for kvl in kv_lens]
    out["paged_d128_ps32_c1_n5"] = {
        "q_bf": torch.cat(q_list, dim=0).contiguous(),
        "k_seqs": k_list,
        "v_seqs": v_list,
        "q_lens": q_lens,
        "kv_lens": kv_lens,
        "H_q": H_q,
        "H_kv": H_kv,
        "D": D,
        "ps": ps,
        "causal": causal,
    }

    # Case B: Synthetic unaligned q_lo=8 crossing 16-row scale tile boundary with 10^5 scale jump!
    g2 = torch.Generator(device=device).manual_seed(999)
    q_lens2 = [8, 16]
    kv_lens2 = [32, 32]
    q_bf2 = torch.randn(24, 4, 128, device=device, dtype=torch.bfloat16, generator=g2)
    q_bf2[:16] = (q_bf2[:16].float() * 1e-3).bfloat16()
    q_bf2[16:] = (q_bf2[16:].float() * 100.0).bfloat16()
    k_seqs2 = [torch.randn(32, 2, 128, device=device, dtype=torch.bfloat16, generator=g2) * 0.1 for _ in kv_lens2]
    v_seqs2 = [torch.randn(32, 2, 128, device=device, dtype=torch.bfloat16, generator=g2) * 0.5 for _ in kv_lens2]
    out["unaligned_qlo8_scale_jump"] = {
        "q_bf": q_bf2,
        "k_seqs": k_seqs2,
        "v_seqs": v_seqs2,
        "q_lens": q_lens2,
        "kv_lens": kv_lens2,
        "H_q": 4,
        "H_kv": 2,
        "D": 128,
        "ps": 32,
        "causal": False,
    }
    return out


def _run_lead1_worker(in_path: str, out_path: str) -> None:
    from fish_scales_ops.attention.backends import (
        sm120_mxfp8_decode as dec_bk,
        sm120_mxfp8_paged_prefill as pp_bk,
    )

    dev = torch.device("cuda:0")
    cases = torch.load(in_path, map_location=dev, weights_only=False)
    res = {}
    for name, c in cases.items():
        q_bf = c["q_bf"]
        k_seqs = c["k_seqs"]
        v_seqs = c["v_seqs"]
        q_lens = c["q_lens"]
        H_q = c["H_q"]
        D = c["D"]
        ps = c["ps"]
        causal = c["causal"]

        qo_indptr = torch.zeros(len(q_lens) + 1, dtype=torch.int32, device=dev)
        qo_indptr[1:] = torch.tensor(q_lens, dtype=torch.int32, device=dev).cumsum(0)
        qf, qs = pp_bk.quantize_q_ragged(q_bf, H_q)
        k_pool, k_sc, v_pool, v_sc, kv_indices, kv_indptr, kv_last = _build_paged_kv_ragged(
            dec_bk, k_seqs, v_seqs, ps, dev, shuffle_pages=True
        )
        o = pp_bk.mxfp8_paged_prefill_fwd(
            qf, qs, k_pool, k_sc, v_pool, v_sc,
            qo_indptr, kv_indices, kv_indptr, kv_last,
            softmax_scale=1.0 / math.sqrt(D), causal=causal,
        )
        res[name] = {
            "o": o.cpu(),
            "qf": qf.view(torch.uint8).cpu(),
            "qs": qs.cpu(),
            "k_pool": k_pool.view(torch.uint8).cpu(),
            "v_pool": v_pool.view(torch.uint8).cpu(),
            "k_sc": k_sc.cpu(),
            "v_sc": v_sc.cpu(),
            "kv_indptr": kv_indptr.cpu(),
            "kv_indices": kv_indices.cpu(),
        }
    torch.save(res, out_path)


def _run_extreme_probes_v2() -> None:
    from fish_scales_ops.attention.backends import (
        sm120_mxfp8 as pf_bk,
        sm120_mxfp8_decode as dec_bk,
        sm120_mxfp8_paged_prefill as pp_bk,
    )

    dev = torch.device("cuda:0")
    print("\n================ EXTREME-VALUE & OOD ATTENTION PROBES (v2 vs FP64) ================")

    # --- A. Prefill (attn_prefill.py) extreme logits & scale magnitudes ---
    print("\n--- [A] Prefill (sm120_mxfp8.mxfp8_fwd) ---")
    B, S, Hq, Hkv, D = 1, 128, 8, 2, 128
    g = torch.Generator(device=dev).manual_seed(1234)
    v_base = torch.randn(B, S, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    scale = 1.0 / math.sqrt(D)

    def _run_prefill_case(label: str, q_t: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor,
                          causal: bool = True, sc: float | None = None):
        sc_eff = scale if sc is None else sc
        qf, qs = pf_bk.pre_quantize_q(q_t)
        kf, ks = pf_bk.pre_quantize_k(k_t)
        vf, vs = pf_bk.pre_quantize_v(v_t)
        o_v2 = pf_bk.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=sc_eff, causal=causal)
        ref64 = _fp64_sdpa_dense(q_t, k_t, v_t, causal=causal, scale=sc_eff)
        m = _metrics(o_v2, ref64)
        print(f"  {label:38s} finite={m['finite_c']} nan={m['nan_c']} cos={m['cos']:.6f} rel_l2={m['rel_l2']:.4e} max_abs={m['max_abs']:.4e}")

    q0 = torch.randn(B, S, Hq, D, device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    k0 = torch.randn(B, S, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    _run_prefill_case("baseline_normal_c1", q0, k0, v_base, causal=True)

    for target_logit in (20.0, 80.0):
        a = math.sqrt(target_logit / math.sqrt(D))
        q_ext = torch.randn(B, S, Hq, D, device=dev, dtype=torch.bfloat16, generator=g) * a
        k_ext = torch.randn(B, S, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g) * a
        _run_prefill_case(f"extreme_logits_pm{int(target_logit)}_c1", q_ext, k_ext, v_base, causal=True)

    q_dom = torch.ones(B, S, Hq, D, device=dev, dtype=torch.bfloat16)
    k_dom = torch.zeros(B, S, Hkv, D, device=dev, dtype=torch.bfloat16)
    k_dom[:, 0, :, :] = 50.0 / math.sqrt(D)
    _run_prefill_case("saturated_dominant_key0_plus50", q_dom, k_dom, v_base, causal=True)

    q_eq = torch.ones(B, S, Hq, D, device=dev, dtype=torch.bfloat16)
    k_eq = torch.ones(B, S, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5
    _run_prefill_case("all_equal_keys_c0", q_eq, k_eq, v_base, causal=False)

    q_neg = torch.ones(B, S, Hq, D, device=dev, dtype=torch.bfloat16)
    k_neg = torch.full((B, S, Hkv, D), -100.0 / math.sqrt(D), device=dev, dtype=torch.bfloat16)
    _run_prefill_case("deep_negative_scores_m100_c0", q_neg, k_neg, v_base, causal=False)

    # EXPONENT-FOLDED BIAS LOSS PROBE: huge Q/K scale -> new_max * scale_log2 ~ 2^22 .. 2^28!
    for mag_q, mag_k in ((1024.0, 1024.0), (4096.0, 4096.0), (16384.0, 16384.0), (32768.0, 32768.0), (65536.0, 32768.0), (1e5, 1e5)):
        q_h = torch.ones(B, S, Hq, D, device=dev, dtype=torch.bfloat16) * mag_q
        k_h = torch.ones(B, S, Hkv, D, device=dev, dtype=torch.bfloat16) * mag_k
        # Keep two keys equal at max, rest smaller, so exact softmax = mean of first half of V!
        k_h[:, S // 2 :, :, :] = mag_k * 0.5
        _run_prefill_case(f"huge_qk_{int(mag_q)}x{int(mag_k)}_c0", q_h, k_h, v_base, causal=False)

    # Also test huge NEGATIVE score where m_bias = 8.0 - (-2^27) -> +2^27!
    q_hn = torch.ones(B, S, Hq, D, device=dev, dtype=torch.bfloat16) * 32768.0
    k_hn = torch.ones(B, S, Hkv, D, device=dev, dtype=torch.bfloat16) * (-32768.0)
    _run_prefill_case("huge_neg_qk_32768x-32768_c0", q_hn, k_hn, v_base, causal=False)

    # softmax_scale = 0.0 with causal=True (tests fma(-inf, 0.0, 8.0) = NaN!)
    _run_prefill_case("softmax_scale_zero_causal1", q0, k0, v_base, causal=True, sc=0.0)
    _run_prefill_case("softmax_scale_zero_causal0", q0, k0, v_base, causal=False, sc=0.0)

    # alpha == 1.0 warp-uniform skip probe (equal max across tiles + NaN lane isolation)
    q_a1 = torch.ones(B, 128, Hq, D, device=dev, dtype=torch.bfloat16)
    k_a1 = torch.ones(B, 128, Hkv, D, device=dev, dtype=torch.bfloat16) * (10.0 / math.sqrt(D))
    _run_prefill_case("alpha_eq_1_multi_tile_c0", q_a1, k_a1, v_base, causal=False)
    qf_n, qs_n = pf_bk.pre_quantize_q(q_a1)
    kf_n, ks_n = pf_bk.pre_quantize_k(k_a1)
    vf_n, vs_n = pf_bk.pre_quantize_v(v_base)
    qf_n.view(torch.uint8)[0, 0, 0, 0] = 0x7F  # FP8 NaN in row 0, head 0 only!
    o_nan = pf_bk.mxfp8_fwd(qf_n, qs_n, kf_n, ks_n, vf_n, vs_n, softmax_scale=scale, causal=False)
    other_rows_fin = bool(torch.isfinite(o_nan[:, 1:, :, :]).all())
    row0_h0_nan = bool(torch.isnan(o_nan[0, 0, 0, :]).any())
    row0_other_h_fin = bool(torch.isfinite(o_nan[0, 0, 1:, :]).all())
    print(f"  {'alpha_eq_1_row0_nan_isolation':38s} row0_h0_nan={row0_h0_nan} row0_other_h_fin={row0_other_h_fin} rows1+_fin={other_rows_fin}")

    # --- B. Paged Prefill (attn_paged_prefill.py) OOD, seq_len=0/1/31/32/33, ps=96, V_pool NaN ---
    print("\n--- [B] Paged Prefill (sm120_mxfp8_paged_prefill.mxfp8_paged_prefill_fwd) ---")
    for label, q_lens, kv_lens, ps, causal, sc_override in (
        ("edge_seq_0_1_31_32_33_ps32_c0", [1, 1, 31, 32, 33], [0, 1, 31, 32, 33], 32, False, None),
        ("edge_seq_0_1_31_32_33_ps32_c1", [1, 1, 31, 32, 33], [0, 1, 31, 32, 33], 32, True, None),
        ("non_pow2_ps96_c1", [17, 96, 130], [96, 128, 224], 96, True, None),
        ("non_pow2_ps96_c0", [17, 96, 130], [96, 128, 224], 96, False, None),
        ("q_gt_kv_causal1", [32, 16], [16, 4], 32, True, None),
        ("softmax_scale_zero_causal1", [17, 33], [32, 64], 32, True, 0.0),
    ):
        g_p = torch.Generator(device=dev).manual_seed(4321)
        tq = sum(q_lens)
        q_p = torch.randn(tq, 8, 128, device=dev, dtype=torch.bfloat16, generator=g_p) * 0.5
        ks = [torch.randn(kl, 2, 128, device=dev, dtype=torch.bfloat16, generator=g_p) * 0.5 for kl in kv_lens]
        vs = [torch.randn(kl, 2, 128, device=dev, dtype=torch.bfloat16, generator=g_p) * 0.5 for kl in kv_lens]
        qf_p, qs_p = pp_bk.quantize_q_ragged(q_p, 8)
        k_pool, k_sc, v_pool, v_sc, kv_indices, kv_indptr, kv_last = _build_paged_kv_ragged(
            dec_bk, ks, vs, ps, dev, shuffle_pages=True
        )
        # POISON unused tail slots of last page with FP8 NaN (0x7F)!
        k_u8 = k_pool.view(torch.uint8)
        v_u8 = v_pool.view(torch.uint8)
        for bi, kl in enumerate(kv_lens):
            p_lo, p_hi = int(kv_indptr[bi]), int(kv_indptr[bi + 1])
            if p_hi > p_lo:
                last_pid = int(kv_indices[p_hi - 1])
                last_len = int(kv_last[bi])
                if last_len < ps:
                    k_u8[last_pid, last_len:, :, :] = 0x7F
                    v_u8[last_pid, :, :, last_len:] = 0x7F
        qo_indptr = torch.zeros(len(q_lens) + 1, dtype=torch.int32, device=dev)
        qo_indptr[1:] = torch.tensor(q_lens, dtype=torch.int32, device=dev).cumsum(0)
        sc_eff = (1.0 / math.sqrt(128)) if sc_override is None else sc_override
        o_p = pp_bk.mxfp8_paged_prefill_fwd(
            qf_p, qs_p, k_pool, k_sc, v_pool, v_sc,
            qo_indptr, kv_indices, kv_indptr, kv_last,
            softmax_scale=sc_eff, causal=causal,
        )
        ref64_p = _fp64_sdpa_ragged(q_p, ks, vs, q_lens, causal=causal, scale=sc_eff)
        m = _metrics(o_p, ref64_p)
        print(f"  {label:38s} finite={m['finite_c']} nan={m['nan_c']} cos={m['cos']:.6f} rel_l2={m['rel_l2']:.4e} max_abs={m['max_abs']:.4e}")

    # --- C. Decode Paged (attn_decode_paged.py) OOD, splits=1 vs splits=8 ---
    print("\n--- [C] Decode Paged (sm120_mxfp8_decode.mxfp8_decode_paged_fwd, splits=1 & splits=8) ---")
    for label, seq_lens_list, ps, qk_scale, sc_override in (
        ("edge_sl_0_1_31_32_33_ps32", [0, 1, 31, 32, 33], 32, 0.5, None),
        ("non_pow2_ps96_sl_1_95_96_97_193", [1, 95, 96, 97, 193], 96, 0.5, None),
        ("extreme_logits_pm80_sl128", [128, 97], 32, math.sqrt(80.0 / math.sqrt(128)), None),
        ("huge_qk_16384_sl128", [128, 128], 32, 16384.0, None),
        ("huge_qk_32768_sl128", [128, 128], 32, 32768.0, None),
        ("softmax_scale_zero_sl33", [33, 64], 32, 0.5, 0.0),
    ):
        g_d = torch.Generator(device=dev).manual_seed(5555)
        Bd = len(seq_lens_list)
        Hq_d, Hkv_d, D_d = 16, 2, 128
        max_sl = max(max(seq_lens_list), ps)
        S_alloc = ((max_sl + ps - 1) // ps) * ps
        if "huge_qk" in label:
            q_d = torch.ones(Bd, Hq_d, D_d, device=dev, dtype=torch.bfloat16) * qk_scale
            k_d = torch.ones(Bd, S_alloc, Hkv_d, D_d, device=dev, dtype=torch.bfloat16) * qk_scale
            k_d[:, S_alloc // 2 :, :, :] = qk_scale * 0.5
        else:
            q_d = torch.randn(Bd, Hq_d, D_d, device=dev, dtype=torch.bfloat16, generator=g_d) * qk_scale
            k_d = torch.randn(Bd, S_alloc, Hkv_d, D_d, device=dev, dtype=torch.bfloat16, generator=g_d) * qk_scale
        v_d = torch.randn(Bd, S_alloc, Hkv_d, D_d, device=dev, dtype=torch.bfloat16, generator=g_d) * 0.5
        qf, qs = dec_bk.quantize_q_grouped(q_d, Hkv_d)
        kc, ksc, vc, vsc = dec_bk.quantize_kv_to_paged(k_d, v_d, page_size=ps)
        n_pages_per_seq = S_alloc // ps
        kc_pool = kc.reshape(Bd * n_pages_per_seq, ps, Hkv_d, D_d).contiguous()
        vc_pool = vc.reshape(Bd * n_pages_per_seq, D_d, Hkv_d, ps).contiguous()
        bt = torch.arange(Bd * n_pages_per_seq, device=dev, dtype=torch.int32).reshape(Bd, n_pages_per_seq)
        sl_t = torch.tensor(seq_lens_list, device=dev, dtype=torch.int32)

        # Poison ALL unused KV slots (idx >= seq_len) with FP8 NaN (0x7F)!
        ku = kc_pool.view(torch.uint8)
        vu = vc_pool.view(torch.uint8)
        for bi, sl_v in enumerate(seq_lens_list):
            for p_local in range(n_pages_per_seq):
                pid = bi * n_pages_per_seq + p_local
                tok0 = p_local * ps
                if tok0 >= sl_v:
                    ku[pid].fill_(0x7F)
                    vu[pid].fill_(0x7F)
                elif tok0 + ps > sl_v:
                    rem = sl_v - tok0
                    ku[pid, rem:].fill_(0x7F)
                    vu[pid, :, :, rem:].fill_(0x7F)

        sc_eff = (1.0 / math.sqrt(D_d)) if sc_override is None else sc_override
        ref_list = []
        for bi, sl_v in enumerate(seq_lens_list):
            if sl_v == 0:
                ref_list.append(torch.zeros((1, Hq_d, D_d), dtype=torch.float64, device=dev))
            else:
                r_b = _fp64_sdpa_dense(
                    q_d[bi : bi + 1].unsqueeze(1),
                    k_d[bi : bi + 1, :sl_v],
                    v_d[bi : bi + 1, :sl_v],
                    causal=False,
                    scale=sc_eff,
                )[:, 0]
                ref_list.append(r_b)
        ref64_d = torch.cat(ref_list, dim=0)

        for nsplits in (1, 8):
            o_d = dec_bk.mxfp8_decode_paged_fwd(
                qf, qs, kc_pool, ksc, vc_pool, vsc, bt, sl_t,
                softmax_scale=sc_eff, kv_split_k=nsplits,
            )
            m = _metrics(o_d, ref64_d)
            print(f"  {label + f'_sp{nsplits}':38s} finite={m['finite_c']} nan={m['nan_c']} cos={m['cos']:.6f} rel_l2={m['rel_l2']:.4e} max_abs={m['max_abs']:.4e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead1-in", default="")
    ap.add_argument("--lead1-out", default="")
    ap.add_argument("--ref-python", default="/home/aniya/fso-030-kit/python")
    args = ap.parse_args()

    if args.lead1_in and args.lead1_out:
        _run_lead1_worker(args.lead1_in, args.lead1_out)
        return 0

    dev = torch.device("cuda:0")
    print("================ LEAD 1: paged_d128_ps32_c1_n5 & UNALIGNED q_lo vs PURE FP64 ================")
    with tempfile.TemporaryDirectory() as td:
        in_pt = os.path.join(td, "in.pt")
        v2_pt = os.path.join(td, "v2.pt")
        r030_pt = os.path.join(td, "r030.pt")
        cases = _build_lead1_inputs(dev)
        cases_cpu = {
            k: {
                kk: ([x.cpu() for x in vv] if isinstance(vv, list) and vv and isinstance(vv[0], torch.Tensor)
                     else (vv.cpu() if isinstance(vv, torch.Tensor) else vv))
                for kk, vv in v.items()
            }
            for k, v in cases.items()
        }
        torch.save(cases_cpu, in_pt)

        r_v2 = subprocess.run(
            [sys.executable, __file__, "--lead1-in", in_pt, "--lead1-out", v2_pt],
            env=dict(os.environ), capture_output=True, text=True,
        )
        if r_v2.returncode != 0:
            print("V2 WORKER FAILED:", r_v2.stdout, r_v2.stderr)
            return 1

        env_ref = dict(os.environ)
        env_ref["PYTHONPATH"] = args.ref_python
        r_030 = subprocess.run(
            [sys.executable, __file__, "--lead1-in", in_pt, "--lead1-out", r030_pt],
            env=env_ref, capture_output=True, text=True,
        )
        if r_030.returncode != 0:
            print("0.3.0 WORKER FAILED:", r_030.stdout, r_030.stderr)
            return 1

        d_v2 = torch.load(v2_pt, map_location=dev, weights_only=False)
        d_030 = torch.load(r030_pt, map_location=dev, weights_only=False)

        for name, c in cases.items():
            q_bf = c["q_bf"]
            k_seqs = c["k_seqs"]
            v_seqs = c["v_seqs"]
            q_lens = c["q_lens"]
            kv_lens = c["kv_lens"]
            ps = c["ps"]
            causal = c["causal"]
            sc = 1.0 / math.sqrt(c["D"])

            o_v2 = d_v2[name]["o"]
            o_030 = d_030[name]["o"]

            same_q = torch.equal(d_v2[name]["qf"], d_030[name]["qf"]) and torch.equal(d_v2[name]["qs"], d_030[name]["qs"])
            same_kv = torch.equal(d_v2[name]["k_pool"], d_030[name]["k_pool"]) and torch.equal(d_v2[name]["v_pool"], d_030[name]["v_pool"])

            ref_bf16 = _fp64_sdpa_ragged(q_bf, k_seqs, v_seqs, q_lens, causal=causal, scale=sc)

            qf = d_v2[name]["qf"].view(torch.float8_e4m3fn)
            qs = d_v2[name]["qs"]
            q_deq = _dequant_q_ragged(qf, qs)
            kp = d_v2[name]["k_pool"].view(torch.float8_e4m3fn)
            vp = d_v2[name]["v_pool"].view(torch.float8_e4m3fn)
            k_sc = d_v2[name]["k_sc"]
            v_sc = d_v2[name]["v_sc"]
            kv_indptr = d_v2[name]["kv_indptr"]
            kv_indices = d_v2[name]["kv_indices"]
            k_deq_list, v_deq_list = [], []
            for bi, kl in enumerate(kv_lens):
                pids = kv_indices[int(kv_indptr[bi]) : int(kv_indptr[bi + 1])].tolist()
                kd, vd = _dequant_kv_paged(kp, k_sc, vp, v_sc, pids, kl, ps)
                k_deq_list.append(kd)
                v_deq_list.append(vd)
            ref_deq = _fp64_sdpa_ragged(q_deq, k_deq_list, v_deq_list, q_lens, causal=causal, scale=sc)

            print(f"\n>>> Case: {name} (q_lens={q_lens}, kv_lens={kv_lens}, causal={causal}, same_q={same_q}, same_kv={same_kv})")
            for tag, cand, ref in (
                ("v2    vs 0.3.0    ", o_v2, o_030),
                ("v2    vs FP64_bf16", o_v2, ref_bf16),
                ("0.3.0 vs FP64_bf16", o_030, ref_bf16),
                ("v2    vs FP64_deq ", o_v2, ref_deq),
                ("0.3.0 vs FP64_deq ", o_030, ref_deq),
            ):
                m = _metrics(cand, ref)
                print(f"  OVERALL {tag}: cos={m['cos']:.6f} rel_l2={m['rel_l2']:.4e} max_abs={m['max_abs']:.4e}")

            q_off = 0
            for bi, ql in enumerate(q_lens):
                sl = slice(q_off, q_off + ql)
                m_v2 = _metrics(o_v2[sl], ref_deq[sl])
                m_030 = _metrics(o_030[sl], ref_deq[sl])
                m_diff = _metrics(o_v2[sl], o_030[sl])
                print(
                    f"    seq[{bi}] q_lo={q_off:3d} len={ql:3d} (q_lo%16={q_off%16:2d}): "
                    f"v2_vs_deq(cos={m_v2['cos']:.6f}, rel={m_v2['rel_l2']:.3e}, max={m_v2['max_abs']:.3e}) | "
                    f"030_vs_deq(cos={m_030['cos']:.6f}, rel={m_030['rel_l2']:.3e}, max={m_030['max_abs']:.3e}) | "
                    f"v2_vs_030(max={m_diff['max_abs']:.3e})"
                )
                q_off += ql

    _run_extreme_probes_v2()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
