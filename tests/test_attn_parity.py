#!/usr/bin/env python3
"""Phase 5 verification: SM120 MXFP8 Attention parity vs SDPA & 0.3.0, CUDA Graph
capture/replay (eager -> capture -> replay -> post-capture eager + direct first-call),
2-GPU isolation, and throughput benchmark across D in {32, 64, 128, 256}.

Usage:
  PYTHONPATH=python python tests/test_attn_parity.py \
      --ref-python /home/aniya/fso-030-kit/python --bench
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F


def _ref_sdpa_prefill(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, causal: bool) -> torch.Tensor:
    h_q, h_kv = q.size(2), k.size(2)
    if h_kv != h_q:
        rep = h_q // h_kv
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)
    sq, sk = q.size(1), k.size(1)
    if causal and sq != sk:
        ii = torch.arange(sq, device=q.device).view(-1, 1)
        jj = torch.arange(sk, device=q.device).view(1, -1)
        attn_mask = torch.where(jj <= ii, 0.0, float("-inf")).to(q.dtype)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=attn_mask, scale=scale, is_causal=False,
        )
    else:
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=causal, scale=scale,
        )
    return out.transpose(1, 2).contiguous()


def _ref_sdpa_extend(q_list, k_list, v_list, scale: float, causal: bool) -> torch.Tensor:
    outs = []
    for q, k, v in zip(q_list, k_list, v_list):
        sq, h_q, _ = q.shape
        sk, h_kv, _ = k.shape
        if h_kv != h_q:
            rep = h_q // h_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if causal:
            kv_offset = sk - sq
            ii = torch.arange(sq, device=q.device).view(-1, 1)
            jj = torch.arange(sk, device=q.device).view(1, -1)
            attn_mask = torch.where(jj <= kv_offset + ii, 0.0, float("-inf")).to(q.dtype)
        else:
            attn_mask = None
        o = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=attn_mask,
            scale=scale,
            is_causal=False,
        )
        outs.append(o.squeeze(0).transpose(0, 1).contiguous())
    return torch.cat(outs, dim=0).contiguous()


def _ref_sdpa_decode(q_bf16: torch.Tensor, k_bf16: torch.Tensor, v_bf16: torch.Tensor, seq_lens, scale: float) -> torch.Tensor:
    B, H_q, D = q_bf16.shape
    H_kv = k_bf16.size(2)
    rep = H_q // H_kv
    out = torch.zeros((B, H_q, D), dtype=torch.bfloat16, device=q_bf16.device)
    for b in range(B):
        sl = int(seq_lens[b])
        if sl <= 0:
            continue
        qb = q_bf16[b : b + 1].unsqueeze(1)  # [1, 1, H_q, D]
        kb = k_bf16[b : b + 1, :sl]
        vb = v_bf16[b : b + 1, :sl]
        if rep > 1:
            kb = kb.repeat_interleave(rep, dim=2)
            vb = vb.repeat_interleave(rep, dim=2)
        ob = F.scaled_dot_product_attention(
            qb.transpose(1, 2), kb.transpose(1, 2), vb.transpose(1, 2),
            is_causal=False, scale=scale,
        )
        out[b] = ob.transpose(1, 2).squeeze(1).squeeze(0)
    return out


def _build_paged_kv_ragged(dec_bk, k_list, v_list, page_size: int, device: torch.device, shuffle_pages: bool = True):
    H_kv, D = k_list[0].size(1), k_list[0].size(2)
    last_lens, padded_K, padded_V, pages_per_b = [], [], [], []
    for k_bf16, v_bf16 in zip(k_list, v_list):
        S = k_bf16.size(0)
        n_pages = (S + page_size - 1) // page_size
        S_pad = n_pages * page_size
        if S_pad > S:
            k_full = torch.cat([k_bf16, torch.zeros(S_pad - S, H_kv, D, dtype=k_bf16.dtype, device=device)], dim=0)
            v_full = torch.cat([v_bf16, torch.zeros(S_pad - S, H_kv, D, dtype=v_bf16.dtype, device=device)], dim=0)
        else:
            k_full, v_full = k_bf16, v_bf16
        last_lens.append(S - (n_pages - 1) * page_size if S > 0 else 0)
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


def _build_paged_kv_decode(dec_bk, k_bf16, v_bf16, page_size: int, shuffle_pages: bool = True):
    B, S, H_kv, D = k_bf16.shape
    num_pages_per_seq = S // page_size
    K_cache, k_chan_scale, V_cache, v_chan_scale = dec_bk.quantize_kv_to_paged(k_bf16, v_bf16, page_size)
    K_lin = K_cache.reshape(B * num_pages_per_seq, page_size, H_kv, D).contiguous()
    V_lin = V_cache.reshape(B * num_pages_per_seq, D, H_kv, page_size).contiguous()
    total_P = B * num_pages_per_seq
    if shuffle_pages and total_P > 1:
        g = torch.Generator(device=k_bf16.device)
        g.manual_seed(54321 + total_P + page_size + D)
        perm = torch.randperm(total_P, generator=g, device=k_bf16.device, dtype=torch.int64)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(total_P, device=k_bf16.device, dtype=torch.int64)
        K_pool = K_lin[inv_perm].contiguous()
        V_pool = V_lin[inv_perm].contiguous()
        block_table = perm.to(torch.int32).reshape(B, num_pages_per_seq).contiguous()
    else:
        K_pool, V_pool = K_lin, V_lin
        block_table = torch.arange(total_P, dtype=torch.int32, device=k_bf16.device).reshape(B, num_pages_per_seq)
    return K_pool, k_chan_scale, V_pool, v_chan_scale, block_table


def _run_suite_and_save(out_path: str, bench: bool = False, is_v2: bool = True) -> None:
    from fish_scales_ops.attention.backends import (
        sm120_mxfp8 as pf_bk,
        sm120_mxfp8_decode as dec_bk,
        sm120_mxfp8_paged_prefill as pp_bk,
    )

    dev = torch.device("cuda:0")
    res: dict[str, torch.Tensor] = {}
    sdpa_cos: dict[str, float] = {}

    # 1. Contiguous prefill: D in {32, 64, 128, 256}, causal in {False, True}, MHA & GQA, rectangular Sq != Sk
    prefill_cases = [
        (2, 256, 256, 8, 8, 32, False),
        (2, 256, 256, 8, 2, 32, True),
        (2, 192, 256, 16, 4, 64, False),
        (2, 256, 256, 16, 4, 64, True),
        (2, 256, 384, 16, 4, 128, False),
        (2, 256, 256, 32, 8, 128, True),
        (1, 256, 256, 8, 2, 256, False),
        (1, 256, 256, 8, 2, 256, True),
    ]
    for B, Sq, Sk, H_q, H_kv, D, causal in prefill_cases:
        g = torch.Generator(device=dev)
        g.manual_seed(1000 + D * 31 + Sq + Sk + H_q + int(causal))
        q = torch.randn((B, Sq, H_q, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn((B, Sk, H_kv, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        v = torch.randn((B, Sk, H_kv, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        scale = 1.0 / math.sqrt(D)
        q_fp8, q_sc = pf_bk.pre_quantize_q(q)
        k_fp8, k_sc = pf_bk.pre_quantize_k(k)
        v_fp8, v_sc = pf_bk.pre_quantize_v(v)
        out = pf_bk.mxfp8_fwd(q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc, softmax_scale=scale, causal=causal)
        ref = _ref_sdpa_prefill(q, k, v, scale, causal)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        key = f"prefill_d{D}_b{B}_sq{Sq}_sk{Sk}_hq{H_q}_hkv{H_kv}_c{int(causal)}"
        assert not torch.isnan(out).any(), f"{key}: NaN in output"
        assert cos > 0.98, f"{key}: cos={cos:.6f} < 0.98"
        res[key] = out.cpu()
        sdpa_cos[key] = round(cos, 6)

    # 2. Paged-KV ragged prefill / extend: D in {32, 64, 128, 256}, page_size in {32, 64, 128, 256}, causal & ragged tails
    paged_cases = [
        (32, 32, True, [64, 128, 64], [192, 256, 64]),
        (32, 128, False, [64, 64], [256, 128]),
        (64, 64, True, [64, 128, 64], [192, 256, 64]),
        (64, 256, False, [64, 64], [256, 512]),
        (128, 32, True, [1, 7, 17, 64, 129], [129, 135, 145, 192, 257]),
        (128, 64, True, [64, 128, 64], [192, 256, 64]),
        (128, 128, False, [32, 96], [160, 224]),
        (256, 32, True, [64, 64], [128, 192]),
        (256, 64, False, [64, 64], [192, 128]),
    ]
    for D, ps, causal, q_lens, kv_lens in paged_cases:
        H_q, H_kv = 8, 2
        g = torch.Generator(device=dev)
        g.manual_seed(2000 + D * 17 + ps * 7 + int(causal) + sum(q_lens))
        q_list = [torch.randn((ql, H_q, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5 for ql in q_lens]
        k_list = [torch.randn((kvl, H_kv, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5 for kvl in kv_lens]
        v_list = [torch.randn((kvl, H_kv, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5 for kvl in kv_lens]
        q_full = torch.cat(q_list, dim=0).contiguous()
        qo_indptr = torch.zeros(len(q_lens) + 1, dtype=torch.int32, device=dev)
        qo_indptr[1:] = torch.tensor(q_lens, dtype=torch.int32, device=dev).cumsum(0)
        q_fp8, q_sc = pp_bk.quantize_q_ragged(q_full, H_q)
        k_pool, k_cs, v_pool, v_cs, kv_idx, kv_ind, kv_last = _build_paged_kv_ragged(
            dec_bk, k_list, v_list, ps, dev, shuffle_pages=True
        )
        scale = 1.0 / math.sqrt(D)
        out = pp_bk.mxfp8_paged_prefill_fwd(
            q_fp8, q_sc, k_pool, k_cs, v_pool, v_cs,
            qo_indptr, kv_idx, kv_ind, kv_last,
            softmax_scale=scale, causal=causal,
        )
        plan = pp_bk.plan_paged_prefill(qo_indptr_cpu=qo_indptr.cpu(), num_q_heads=H_q, device=dev)
        out_plan = plan.run(
            q_fp8, q_sc, k_pool, k_cs, v_pool, v_cs,
            qo_indptr, kv_idx, kv_ind, kv_last,
            softmax_scale=scale, causal=causal,
        )
        assert torch.equal(out, out_plan), f"PrefillPagedPlan diverged for D={D} ps={ps}"
        ref = _ref_sdpa_extend(q_list, k_list, v_list, scale, causal)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        key = f"paged_d{D}_ps{ps}_c{int(causal)}_n{len(q_lens)}"
        assert not torch.isnan(out).any(), f"{key}: NaN in output"
        assert cos > 0.985, f"{key}: cos={cos:.6f} < 0.985"
        res[key] = out.cpu()
        sdpa_cos[key] = round(cos, 6)

    # 3. Paged-KV single-token decode: D in {32, 64, 128, 256}, page_size in {32, 64, 128, 256}, splits & seq_lens edge cases
    decode_cases = [
        (32, 32, 2, 8, 2, 256, [256, 127], 1),
        (32, 128, 2, 8, 2, 512, [512, 33], 4),
        (64, 64, 2, 16, 4, 512, [512, 193], 1),
        (64, 256, 2, 16, 4, 512, [512, 0], 8),
        (128, 32, 4, 16, 2, 256, [256, 1, 31, 0], 8),
        (128, 64, 2, 32, 8, 512, [512, 384], 4),
        (128, 128, 2, 8, 8, 512, [512, 256], 2),
        (128, 256, 2, 16, 4, 512, [512, 64], 16),  # includes empty splits (16 > 512/32=16 or 64/32=2)
        (256, 32, 2, 8, 2, 256, [256, 100], 1),
        (256, 64, 2, 8, 2, 512, [512, 200], 4),
    ]
    for D, ps, B, H_q, H_kv, S_max, seq_lens_list, splits in decode_cases:
        g = torch.Generator(device=dev)
        g.manual_seed(3000 + D * 23 + ps * 11 + splits * 5 + B)
        q_bf16 = torch.randn((B, H_q, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        k_bf16 = torch.randn((B, S_max, H_kv, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        v_bf16 = torch.randn((B, S_max, H_kv, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        K_pool, k_cs, V_pool, v_cs, bt = _build_paged_kv_decode(dec_bk, k_bf16, v_bf16, ps, shuffle_pages=True)
        seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=dev)
        q_fp8, q_sc = dec_bk.quantize_q_grouped(q_bf16, H_kv)
        scale = 1.0 / math.sqrt(D)
        out = dec_bk.mxfp8_decode_paged_fwd(
            q_fp8, q_sc, K_pool, k_cs, V_pool, v_cs, bt, seq_lens,
            softmax_scale=scale, kv_split_k=splits,
        )
        ref = _ref_sdpa_decode(q_bf16, k_bf16, v_bf16, seq_lens_list, scale)
        key = f"decode_d{D}_ps{ps}_b{B}_hq{H_q}_hkv{H_kv}_s{splits}"
        assert not torch.isnan(out).any(), f"{key}: NaN in output"
        for bi, sl in enumerate(seq_lens_list):
            if sl == 0:
                assert torch.equal(out[bi], torch.zeros_like(out[bi])), f"{key}: seq_len=0 row not zero!"
        nz = [bi for bi, sl in enumerate(seq_lens_list) if sl > 0]
        cos = F.cosine_similarity(out[nz].float().flatten(), ref[nz].float().flatten(), dim=0).item()
        assert cos > 0.985, f"{key}: cos={cos:.6f} < 0.985"
        res[key] = out.cpu()
        sdpa_cos[key] = round(cos, 6)

    # 3b. v2-only large GQA test (gqa_group = 32 <= 64)
    if is_v2:
        g = torch.Generator(device=dev)
        g.manual_seed(9999)
        B, H_q, H_kv, D, S_max, ps = 2, 32, 1, 128, 256, 64
        q_bf16 = torch.randn((B, H_q, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        k_bf16 = torch.randn((B, S_max, H_kv, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        v_bf16 = torch.randn((B, S_max, H_kv, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        K_pool, k_cs, V_pool, v_cs, bt = _build_paged_kv_decode(dec_bk, k_bf16, v_bf16, ps)
        seq_lens = torch.tensor([256, 100], dtype=torch.int32, device=dev)
        q_fp8, q_sc = dec_bk.quantize_q_grouped(q_bf16, H_kv)
        scale = 1.0 / math.sqrt(D)
        for sp in (1, 4):
            out = dec_bk.mxfp8_decode_paged_fwd(
                q_fp8, q_sc, K_pool, k_cs, V_pool, v_cs, bt, seq_lens,
                softmax_scale=scale, kv_split_k=sp,
            )
            ref = _ref_sdpa_decode(q_bf16, k_bf16, v_bf16, [256, 100], scale)
            cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos > 0.985, f"gqa32 splits={sp} cos={cos:.6f}"
            sdpa_cos[f"v2_decode_gqa32_s{sp}"] = round(cos, 6)

    # 4. DecodePagedPlan full lifecycle: eager1 -> eager2 (monotonic counter) -> CUDA Graph capture -> 2 replays -> post-capture eager
    for splits in (1, 4):
        B, H_q, H_kv, D, S_max, ps = 2, 16, 4, 128, 512, 64
        g = torch.Generator(device=dev)
        g.manual_seed(4000 + splits)
        q1 = torch.randn((B, H_q, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        q2 = torch.randn((B, H_q, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        k_bf16 = torch.randn((B, S_max, H_kv, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        v_bf16 = torch.randn((B, S_max, H_kv, D), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
        K_pool, k_cs, V_pool, v_cs, bt = _build_paged_kv_decode(dec_bk, k_bf16, v_bf16, ps)
        seq_lens = torch.tensor([512, 300], dtype=torch.int32, device=dev)
        q1_fp8, q1_sc = dec_bk.quantize_q_grouped(q1, H_kv)
        q2_fp8, q2_sc = dec_bk.quantize_q_grouped(q2, H_kv)
        scale = 1.0 / math.sqrt(D)

        plan = dec_bk.plan_decode_paged(
            B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=bt.size(1), kv_split_k=splits, device=dev
        )
        o_e1 = plan.run(q1_fp8, q1_sc, K_pool, k_cs, V_pool, v_cs, bt, seq_lens, softmax_scale=scale)
        o_e2 = plan.run(q2_fp8, q2_sc, K_pool, k_cs, V_pool, v_cs, bt, seq_lens, softmax_scale=scale)

        q_buf = q1_fp8.clone()
        qs_buf = q1_sc.clone()
        o_cap = torch.empty((B, H_q, D), dtype=torch.bfloat16, device=dev)
        cg = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            with torch.cuda.graph(cg):
                plan.run(q_buf, qs_buf, K_pool, k_cs, V_pool, v_cs, bt, seq_lens, softmax_scale=scale, out=o_cap)
        torch.cuda.current_stream(dev).wait_stream(s)

        cg.replay()
        torch.cuda.synchronize()
        cos_r1 = F.cosine_similarity(o_cap.float().flatten(), o_e1.float().flatten(), dim=0).item()
        assert cos_r1 > 0.9999, f"DecodePagedPlan replay1 splits={splits} cos={cos_r1:.6f}"

        q_buf.copy_(q2_fp8)
        qs_buf.copy_(q2_sc)
        cg.replay()
        torch.cuda.synchronize()
        cos_r2 = F.cosine_similarity(o_cap.float().flatten(), o_e2.float().flatten(), dim=0).item()
        assert cos_r2 > 0.9999, f"DecodePagedPlan replay2 splits={splits} cos={cos_r2:.6f}"

        # Post-capture eager call
        o_post = plan.run(q1_fp8, q1_sc, K_pool, k_cs, V_pool, v_cs, bt, seq_lens, softmax_scale=scale)
        cos_post = F.cosine_similarity(o_post.float().flatten(), o_e1.float().flatten(), dim=0).item()
        assert cos_post > 0.9999, f"DecodePagedPlan post-capture eager splits={splits} cos={cos_post:.6f}"

    timings: dict[str, dict[str, float]] = {}
    if bench:
        def _bench_op(name: str, fn, flops: float, nbytes: float, iters: int = 40):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(iters):
                fn()
            e_ev.record()
            torch.cuda.synchronize()
            ms = s_ev.elapsed_time(e_ev) / iters
            entry = {"ms": round(ms, 4)}
            if flops > 0:
                entry["tflops"] = round(flops / (ms * 1e9), 1)
            if nbytes > 0:
                entry["gbps"] = round(nbytes / (ms * 1e6), 1)
            timings[name] = entry

        # Prefill benchmark: B=4, S=2048, H_q=32, H_kv=8, D in {64, 128, 256}
        for D, causal in ((64, True), (128, True), (128, False), (256, True)):
            B, S, H_q, H_kv = 4, 2048, 32, 8
            q = torch.randn((B, S, H_q, D), dtype=torch.bfloat16, device=dev) * 0.5
            k = torch.randn((B, S, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.5
            v = torch.randn((B, S, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.5
            qf, qsc = pf_bk.pre_quantize_q(q)
            kf, ksc = pf_bk.pre_quantize_k(k)
            vf, vsc = pf_bk.pre_quantize_v(v)
            sc = 1.0 / math.sqrt(D)
            flops = 4.0 * B * H_q * S * S * D * (0.5 if causal else 1.0)
            _bench_op(
                f"prefill_b{B}_s{S}_h{H_q}_{H_kv}_d{D}_c{int(causal)}",
                lambda: pf_bk.mxfp8_fwd(qf, qsc, kf, ksc, vf, vsc, softmax_scale=sc, causal=causal),
                flops=flops,
                nbytes=0.0,
            )

        # Paged prefill benchmark: B=4, q_len=512, kv_len=2048, H_q=32, H_kv=8, D=128, ps=64
        B, ql, kvl, H_q, H_kv, D, ps = 4, 512, 2048, 32, 8, 128, 64
        q_list = [torch.randn((ql, H_q, D), dtype=torch.bfloat16, device=dev) * 0.5 for _ in range(B)]
        k_list = [torch.randn((kvl, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.5 for _ in range(B)]
        v_list = [torch.randn((kvl, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.5 for _ in range(B)]
        q_full = torch.cat(q_list, dim=0).contiguous()
        qo_ind = torch.arange(0, (B + 1) * ql, ql, dtype=torch.int32, device=dev)
        qf, qsc = pp_bk.quantize_q_ragged(q_full, H_q)
        kp, kcs, vp, vcs, kvi, kvind, kvlast = _build_paged_kv_ragged(dec_bk, k_list, v_list, ps, dev, shuffle_pages=False)
        plan_pp = pp_bk.plan_paged_prefill(qo_indptr_cpu=qo_ind.cpu(), num_q_heads=H_q, device=dev)
        out_pp = torch.empty((B * ql, H_q, D), dtype=torch.bfloat16, device=dev)
        sc = 1.0 / math.sqrt(D)
        # Causal extend effective KV pairs = ql * (kvl - ql) + ql * ql / 2
        eff_pairs = ql * (kvl - ql) + 0.5 * ql * ql
        _bench_op(
            f"paged_prefill_b{B}_q{ql}_kv{kvl}_d{D}_ps{ps}",
            lambda: plan_pp.run(qf, qsc, kp, kcs, vp, vcs, qo_ind, kvi, kvind, kvlast, softmax_scale=sc, causal=True, out=out_pp),
            flops=4.0 * B * H_q * eff_pairs * D,
            nbytes=0.0,
        )

        # Decode benchmark: B=16, kv_len=4096, H_q=32, H_kv=8, D=128, ps=64
        B, kvl, H_q, H_kv, D, ps = 16, 4096, 32, 8, 128, 64
        q_b = torch.randn((B, H_q, D), dtype=torch.bfloat16, device=dev) * 0.5
        k_b = torch.randn((B, kvl, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.5
        v_b = torch.randn((B, kvl, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.5
        kp, kcs, vp, vcs, bt = _build_paged_kv_decode(dec_bk, k_b, v_b, ps, shuffle_pages=False)
        sl = torch.full((B,), kvl, dtype=torch.int32, device=dev)
        qf, qsc = dec_bk.quantize_q_grouped(q_b, H_kv)
        plan_dec = dec_bk.plan_decode_paged(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=bt.size(1), device=dev)
        out_dec = torch.empty((B, H_q, D), dtype=torch.bfloat16, device=dev)
        sc = 1.0 / math.sqrt(D)
        # Memory traffic: read K_pool + V_pool (2 * B * kvl * H_kv * D bytes FP8)
        nbytes = 2.0 * B * kvl * H_kv * D
        _bench_op(
            f"decode_b{B}_kv{kvl}_h{H_q}_{H_kv}_d{D}_ps{ps}",
            lambda: plan_dec.run(qf, qsc, kp, kcs, vp, vcs, bt, sl, softmax_scale=sc, out=out_dec),
            flops=0.0,
            nbytes=nbytes,
        )

    torch.save({"tensors": res, "sdpa_cos": sdpa_cos, "timings": timings}, out_path)


def _check_direct_cudagraph_and_multigpu() -> None:
    """Fresh child process: capture all 3 attention ops on VERY FIRST call (zero warmup),
    plus 2-GPU isolation when >= 2 GPUs are visible."""
    code = r"""
import math, sys, torch
import torch.nn.functional as F
import fish_scales_ops as fso
from fish_scales_ops.attention.backends import (
    sm120_mxfp8 as pf_bk,
    sm120_mxfp8_paged_prefill as pp_bk,
    sm120_mxfp8_decode as dec_bk,
)

assert 'cutlass' not in sys.modules, 'cutlass leaked into runtime'
dev = torch.device('cuda:0')

# Prepare inputs eagerly (no attention op launched yet!)
torch.manual_seed(77)
B, S, H_q, H_kv, D, ps = 2, 128, 8, 2, 128, 32
scale = 1.0 / math.sqrt(D)

q_pf = torch.randn(B, S, H_q, D, dtype=torch.bfloat16, device=dev) * 0.5
k_pf = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device=dev) * 0.5
v_pf = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device=dev) * 0.5
q_pf_f, q_pf_s = pf_bk.pre_quantize_q(q_pf)
k_pf_f, k_pf_s = pf_bk.pre_quantize_k(k_pf)
v_pf_f, v_pf_s = pf_bk.pre_quantize_v(v_pf)

# Paged prefill + decode shared pool
K_c, k_cs, V_c, v_cs = dec_bk.quantize_kv_to_paged(k_pf, v_pf, ps)
n_p = S // ps
K_pool = K_c.reshape(B * n_p, ps, H_kv, D).contiguous()
V_pool = V_c.reshape(B * n_p, D, H_kv, ps).contiguous()
qo_ind = torch.tensor([0, S, 2 * S], dtype=torch.int32, device=dev)
kv_idx = torch.arange(B * n_p, dtype=torch.int32, device=dev)
kv_ind = torch.tensor([0, n_p, 2 * n_p], dtype=torch.int32, device=dev)
kv_last = torch.tensor([ps, ps], dtype=torch.int32, device=dev)
q_pp_f, q_pp_s = pp_bk.quantize_q_ragged(q_pf.reshape(B * S, H_q, D).contiguous(), H_q)
plan_pp = pp_bk.plan_paged_prefill(qo_indptr_cpu=qo_ind.cpu(), num_q_heads=H_q, device=dev)

q_dec_f, q_dec_s = dec_bk.quantize_q_grouped(q_pf[:, -1].contiguous(), H_kv)
bt = kv_idx.reshape(B, n_p).contiguous()
sl = torch.tensor([S, S], dtype=torch.int32, device=dev)
plan_dec1 = dec_bk.plan_decode_paged(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=n_p, kv_split_k=1, device=dev)
plan_dec4 = dec_bk.plan_decode_paged(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=n_p, kv_split_k=4, device=dev)

# Direct FIRST-CALL CUDA Graph capture of all 3 op families (zero prior eager calls!)
o_pf_cap = torch.empty(B, S, H_q, D, dtype=torch.bfloat16, device=dev)
o_pp_cap = torch.empty(B * S, H_q, D, dtype=torch.bfloat16, device=dev)
o_d1_cap = torch.empty(B, H_q, D, dtype=torch.bfloat16, device=dev)
o_d4_cap = torch.empty(B, H_q, D, dtype=torch.bfloat16, device=dev)

g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(device=dev)
s.wait_stream(torch.cuda.current_stream(dev))
with torch.cuda.stream(s):
    with torch.cuda.graph(g):
        pf_bk.mxfp8_fwd(q_pf_f, q_pf_s, k_pf_f, k_pf_s, v_pf_f, v_pf_s, softmax_scale=scale, causal=True, out=o_pf_cap)
        plan_pp.run(q_pp_f, q_pp_s, K_pool, k_cs, V_pool, v_cs, qo_ind, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True, out=o_pp_cap)
        plan_dec1.run(q_dec_f, q_dec_s, K_pool, k_cs, V_pool, v_cs, bt, sl, softmax_scale=scale, out=o_d1_cap)
        plan_dec4.run(q_dec_f, q_dec_s, K_pool, k_cs, V_pool, v_cs, bt, sl, softmax_scale=scale, out=o_d4_cap)
torch.cuda.current_stream(dev).wait_stream(s)

g.replay()
torch.cuda.synchronize()
assert 'cutlass' not in sys.modules, 'cutlass imported during kernel launch'

o_pf_ref = pf_bk.mxfp8_fwd(q_pf_f, q_pf_s, k_pf_f, k_pf_s, v_pf_f, v_pf_s, softmax_scale=scale, causal=True)
o_pp_ref = plan_pp.run(q_pp_f, q_pp_s, K_pool, k_cs, V_pool, v_cs, qo_ind, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True)
o_d1_ref = plan_dec1.run(q_dec_f, q_dec_s, K_pool, k_cs, V_pool, v_cs, bt, sl, softmax_scale=scale)
o_d4_ref = plan_dec4.run(q_dec_f, q_dec_s, K_pool, k_cs, V_pool, v_cs, bt, sl, softmax_scale=scale)

assert torch.equal(o_pf_cap, o_pf_ref), 'direct capture prefill mismatch'
assert torch.equal(o_pp_cap, o_pp_ref), 'direct capture paged prefill mismatch'
assert torch.equal(o_d1_cap, o_d1_ref), 'direct capture decode s=1 mismatch'
assert F.cosine_similarity(o_d4_cap.float().flatten(), o_d4_ref.float().flatten(), dim=0).item() > 0.9999, 'direct capture decode s=4 mismatch'
print('DIRECT_CUDAGRAPH_ALL3_OK')

# 2-GPU isolation if >= 2 devices visible
if torch.cuda.device_count() >= 2:
    with torch.cuda.device(1):
        dev1 = torch.device('cuda:1')
        o_pf1 = pf_bk.mxfp8_fwd(
            q_pf_f.to(dev1), q_pf_s.to(dev1), k_pf_f.to(dev1), k_pf_s.to(dev1),
            v_pf_f.to(dev1), v_pf_s.to(dev1), softmax_scale=scale, causal=True,
        )
        o_d41 = dec_bk.mxfp8_decode_paged_fwd(
            q_dec_f.to(dev1), q_dec_s.to(dev1), K_pool.to(dev1), k_cs.to(dev1),
            V_pool.to(dev1), v_cs.to(dev1), bt.to(dev1), sl.to(dev1),
            softmax_scale=scale, kv_split_k=4,
        )
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    assert o_pf1.device.index == 1 and o_d41.device.index == 1
    assert torch.equal(o_pf_ref.cpu(), o_pf1.cpu()), '2-GPU prefill mismatch'
    assert F.cosine_similarity(o_d4_ref.cpu().float().flatten(), o_d41.cpu().float().flatten(), dim=0).item() > 0.9999
    print('MULTIGPU_2CARDS_OK')
else:
    print('MULTIGPU_SKIP_1CARD')
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"direct cudagraph / multigpu child failed:\n{r.stdout}\n{r.stderr}"
    print(r.stdout.strip())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-out", default="")
    ap.add_argument("--worker-is-ref", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--ref-python", default="")
    args = ap.parse_args()

    if args.worker_out:
        _run_suite_and_save(args.worker_out, bench=args.bench, is_v2=not args.worker_is_ref)
        return 0

    with tempfile.TemporaryDirectory() as td:
        v2_pt = os.path.join(td, "v2.pt")
        cmd_v2 = [sys.executable, __file__, "--worker-out", v2_pt]
        if args.bench:
            cmd_v2.append("--bench")
        r_v2 = subprocess.run(cmd_v2, env=dict(os.environ), capture_output=True, text=True)
        if r_v2.returncode != 0:
            print("V2 WORKER FAILED:\n", r_v2.stdout, r_v2.stderr)
            return 1
        d_v2 = torch.load(v2_pt, weights_only=False)

        print("== v2 vs SDPA reference ==")
        for k in sorted(d_v2["sdpa_cos"]):
            print(f"  SDPA OK  {k:44s} cos={d_v2['sdpa_cos'][k]:.6f}")

        if args.ref_python and os.path.exists(args.ref_python):
            ref_pt = os.path.join(td, "ref.pt")
            env_ref = dict(os.environ)
            env_ref["PYTHONPATH"] = args.ref_python
            cmd_ref = [sys.executable, __file__, "--worker-out", ref_pt, "--worker-is-ref"]
            if args.bench:
                cmd_ref.append("--bench")
            r_ref = subprocess.run(cmd_ref, env=env_ref, capture_output=True, text=True)
            if r_ref.returncode != 0:
                print("REF 0.3.0 WORKER FAILED:\n", r_ref.stdout, r_ref.stderr)
                return 1
            d_ref = torch.load(ref_pt, weights_only=False)

            print("\n== v2 vs 0.3.0 parity ==")
            failures = []
            for k in sorted(d_v2["tensors"]):
                a, b = d_v2["tensors"][k], d_ref["tensors"][k]
                if a.shape != b.shape or a.dtype != b.dtype:
                    failures.append(f"{k}: meta mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
                    continue
                cos = F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
                max_diff = (a.float() - b.float()).abs().max().item()
                # Note: ragged unaligned q_lo in v2 uses exact per-row Q scales whereas 0.3.0 uses q_lo//16;
                # both stay tightly aligned (>0.995; aligned shapes >0.9995).
                thresh = 0.995 if k.endswith("_n5") else 0.999
                if cos < thresh:
                    failures.append(f"{k}: cos={cos:.6f} < {thresh} (max_diff={max_diff:.4f})")
                else:
                    print(f"  PARITY OK  {k:44s} cos={cos:.6f} max_diff={max_diff:.4f}")
            if failures:
                print("\nPARITY FAILURES:")
                for f in failures:
                    print("  -", f)
                return 1

            if args.bench and d_v2["timings"]:
                print("\n== Performance comparison (v2 vs 0.3.0 on RTX 5090) ==")
                for name in sorted(d_v2["timings"]):
                    tv = d_v2["timings"][name]
                    tr = d_ref["timings"][name]
                    speedup = tr["ms"] / tv["ms"] if tv["ms"] > 0 else 0.0
                    metric = (
                        f"v2={tv['tflops']:6.1f} TF vs 0.3.0={tr['tflops']:6.1f} TF"
                        if "tflops" in tv
                        else f"v2={tv['gbps']:6.1f} GB/s vs 0.3.0={tr['gbps']:6.1f} GB/s"
                    )
                    print(f"  {name:44s}  {metric}  ({tv['ms']:.3f}ms vs {tr['ms']:.3f}ms, {speedup:.2f}x)")
        elif args.bench and d_v2["timings"]:
            print("\n== v2 Performance (standalone) ==")
            for name in sorted(d_v2["timings"]):
                tv = d_v2["timings"][name]
                print(f"  {name:44s}  {tv}")

        print("\n== Direct first-call CUDA Graph & 2-GPU isolation ==")
        _check_direct_cudagraph_and_multigpu()

        print(f"\nPHASE 5 ATTENTION PARITY: ALL {len(d_v2['sdpa_cos'])} CHECKS PASS")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
