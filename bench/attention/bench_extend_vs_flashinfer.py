"""Extend (paged prefill + paged decode) microbench: fish-scales-ops MXFP8 vs flashinfer/SDPA BF16.

Compares the SAME sglang-style ragged extend/decode workload on:
  - fish_scales_ops.attention.backends.sm120_mxfp8_paged_prefill / sm120_mxfp8_decode (MXFP8 + paged)
  - flashinfer.BatchPrefillWithPagedKVCacheWrapper / PyTorch SDPA (BF16 reference)

Uses Stage 0 measurement methodology:
  - Cold-L2 KV+Q+O rotation (``R * total_io_bytes >= 3 * L2`` where VRAM allows,
    explicit ``l2_hot`` flag otherwise).
  - Multi-call CUDA Graph capturing all ``R`` calls with distinct input/output buffers
    and post-capture in-place mutation replay verification.
  - Separate fresh plan for Eager timing (never shared with the Graph plan).
  - Same-session ``copy_floor_gbps``, empty-graph launch floor, nominal boost
    ``mfu_boost_pct`` (with diagnostic ``mfu_live_pct`` + ``live_sm_mhz``), and
    full provenance in an isolated worker subprocess per shape (parent never
    initializes a CUDA context).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import List

BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from _bench_common import (  # noqa: E402
    clone_preserve_layout,
    collect_fso_build_info,
    compute_cold_rotations,
    detect_flock_context,
    evaluate_roofline,
    full_cmdline,
    get_gpu_spec,
    measure_copy_floor_gbps,
    measure_empty_graph_launch_floor_us,
    resolve_provenance,
    time_cudagraph,
)


# ----------------------------- shape definitions ---------------------------- #

@dataclass
class ExtendShape:
    name: str
    H_q: int
    H_kv: int
    D: int
    q_lens: List[int]
    kv_histories: List[int]


def _seq(name, H_q, H_kv, D, q_lens, kv_hist) -> ExtendShape:
    return ExtendShape(name, H_q, H_kv, D, q_lens, kv_hist)


SHAPES: List[ExtendShape] = [
    _seq("Llama3-8B  decode B=8 kv=1024",   32, 8, 128, [1] * 8,   [1024] * 8),
    _seq("Llama3-8B  decode B=8 kv=8192",   32, 8, 128, [1] * 8,   [8192] * 8),
    _seq("Llama3-8B  extend64 B=4 kv=1024", 32, 8, 128, [64] * 4,  [1024] * 4),
    _seq("Llama3-8B  extend256 B=4 kv=4096", 32, 8, 128, [256] * 4, [4096] * 4),
    _seq("Llama3-8B  prefill B=2 S=2048",   32, 8, 128, [2048] * 2, [0] * 2),
    _seq("Llama3-8B  prefill B=1 S=8192",   32, 8, 128, [8192],    [0]),
    _seq("Qwen3-32B  decode B=8 kv=4096",   32, 8, 128, [1] * 8,   [4096] * 8),
    _seq("Qwen3-32B  extend64 B=8 kv=4096", 32, 8, 128, [64] * 8,  [4096] * 8),
    _seq("Qwen2-72B  decode B=8 kv=4096",   64, 8, 128, [1] * 8,   [4096] * 8),
    _seq("Qwen2-72B  extend64 B=8 kv=4096", 64, 8, 128, [64] * 8,  [4096] * 8),
    _seq("Qwen3-32B  mixed B=4",            32, 8, 128, [1, 17, 64, 256], [1024, 2048, 4096, 4096]),
    _seq("D=256      decode B=8 kv=4096",   16, 4, 256, [1] * 8,   [4096] * 8),
    _seq("D=256      extend64 B=4 kv=4096", 16, 4, 256, [64] * 4,  [4096] * 4),
    _seq("D=256      prefill B=1 S=4096",   16, 4, 256, [4096],    [0]),
    _seq("D=256      prefill B=1 S=8192",   16, 4, 256, [8192],    [0]),
]


def _clock_warm_spin():
    import torch

    ms = int(os.environ.get("FSO_BENCH_WARM_MS", "0"))
    if ms <= 0:
        return
    a = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    t0 = time.monotonic()
    while (time.monotonic() - t0) * 1000.0 < ms:
        a = a @ a * 1e-3
    torch.cuda.synchronize()


def _build_qo_indptr(q_lens, device):
    import torch

    qo = torch.zeros(len(q_lens) + 1, dtype=torch.int32, device=device)
    qo[1:] = torch.tensor(q_lens, dtype=torch.int32, device=device).cumsum(0)
    return qo


def _build_paged_kv_bf16(k_per_b, v_per_b, page_size: int, device):
    import torch

    H_kv = k_per_b[0].size(1)
    D = k_per_b[0].size(2)
    pages_per_b = []
    last_lens = []
    K_pages, V_pages = [], []
    for kb, vb in zip(k_per_b, v_per_b):
        S = kb.size(0)
        n_pages = max((S + page_size - 1) // page_size, 1)
        S_pad = n_pages * page_size
        if S_pad > S:
            kpad = torch.zeros(S_pad - S, H_kv, D, dtype=kb.dtype, device=device)
            vpad = torch.zeros(S_pad - S, H_kv, D, dtype=vb.dtype, device=device)
            k_full = torch.cat([kb, kpad], dim=0)
            v_full = torch.cat([vb, vpad], dim=0)
        else:
            k_full = kb
            v_full = vb
        last_lens.append(S - (n_pages - 1) * page_size if S > 0 else 0)
        K_pages.append(k_full.reshape(n_pages, page_size, H_kv, D))
        V_pages.append(v_full.reshape(n_pages, page_size, H_kv, D))
        pages_per_b.append(n_pages)
    K = torch.cat(K_pages, dim=0).contiguous()
    V = torch.cat(V_pages, dim=0).contiguous()
    paged_kv_indices = torch.arange(K.size(0), dtype=torch.int32, device=device)
    paged_kv_indptr = torch.zeros(len(pages_per_b) + 1, dtype=torch.int32, device=device)
    paged_kv_indptr[1:] = torch.tensor(pages_per_b, dtype=torch.int32, device=device).cumsum(0)
    last_page_len = torch.tensor(last_lens, dtype=torch.int32, device=device)
    return K, V, paged_kv_indices, paged_kv_indptr, last_page_len


def _build_paged_kv_mxfp8(k_per_b, v_per_b, page_size: int, device, dec_bk):
    import torch

    H_kv = k_per_b[0].size(1)
    D = k_per_b[0].size(2)
    pages_per_b = []
    last_lens = []
    padded_K, padded_V = [], []
    for kb, vb in zip(k_per_b, v_per_b):
        S = kb.size(0)
        n_pages = max((S + page_size - 1) // page_size, 1)
        S_pad = n_pages * page_size
        if S_pad > S:
            kpad = torch.zeros(S_pad - S, H_kv, D, dtype=kb.dtype, device=device)
            vpad = torch.zeros(S_pad - S, H_kv, D, dtype=vb.dtype, device=device)
            k_full = torch.cat([kb, kpad], dim=0).reshape(1, S_pad, H_kv, D)
            v_full = torch.cat([vb, vpad], dim=0).reshape(1, S_pad, H_kv, D)
        else:
            k_full = kb.reshape(1, S_pad, H_kv, D)
            v_full = vb.reshape(1, S_pad, H_kv, D)
        padded_K.append(k_full)
        padded_V.append(v_full)
        pages_per_b.append(n_pages)
        last_lens.append(S - (n_pages - 1) * page_size if S > 0 else 0)

    all_K_flat = torch.cat([kf.reshape(-1, H_kv, D) for kf in padded_K], dim=0)
    all_V_flat = torch.cat([vf.reshape(-1, H_kv, D) for vf in padded_V], dim=0)
    k_chan_scale = dec_bk.compute_k_chan_scale(all_K_flat)
    v_chan_scale = dec_bk.compute_v_chan_scale(all_V_flat)

    K_caches, V_caches = [], []
    for kf, vf in zip(padded_K, padded_V):
        Kq, _, Vq, _ = dec_bk.quantize_kv_to_paged(
            kf, vf, page_size,
            k_chan_scale=k_chan_scale, v_chan_scale=v_chan_scale,
        )
        K_caches.append(Kq.squeeze(0))
        V_caches.append(Vq.squeeze(0))
    k_pool = torch.cat(K_caches, dim=0).contiguous()
    v_pool = torch.cat(V_caches, dim=0).contiguous()
    paged_kv_indices = torch.arange(k_pool.size(0), dtype=torch.int32, device=device)
    paged_kv_indptr = torch.zeros(len(pages_per_b) + 1, dtype=torch.int32, device=device)
    paged_kv_indptr[1:] = torch.tensor(pages_per_b, dtype=torch.int32, device=device).cumsum(0)
    last_page_len = torch.tensor(last_lens, dtype=torch.int32, device=device)
    return (
        k_pool, k_chan_scale, v_pool, v_chan_scale,
        paged_kv_indices, paged_kv_indptr, last_page_len,
    )


def _causal_flops(q_lens, kv_histories, H_q, D) -> float:
    flops = 0.0
    for q_len, kv_hist in zip(q_lens, kv_histories):
        for q in range(q_len):
            kv_cols = kv_hist + q + 1
            flops += 4.0 * kv_cols * H_q * D
    return flops


def _cuda_event_time_us(fn, n_warmup: int = 5, n_iter: int = 15, repeats: int = 3) -> float:
    import torch

    torch.cuda.synchronize()
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n_iter):
            fn()
        e1.record()
        torch.cuda.synchronize()
        samples.append((float(e0.elapsed_time(e1)) * 1000.0) / n_iter)
    return float(statistics.median(samples))


def _effective_iters(base_iters: int, rotations: int, is_decode_only: bool) -> int:
    if is_decode_only:
        if rotations <= 8:
            return max(10, int(base_iters))
        return max(4, min(int(base_iters), max(4, (int(base_iters) * 8) // rotations)))
    return max(3, min(int(base_iters), max(3, (int(base_iters) * 2) // max(rotations, 1))))


def bench_worker(cell: dict) -> dict:
    import torch
    import torch.nn.functional as F
    import fish_scales_ops as fso
    from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk
    from fish_scales_ops.attention.backends import sm120_mxfp8_paged_prefill as pp_bk

    try:
        import flashinfer
    except ImportError:
        flashinfer = None

    _clock_warm_spin()
    shape = ExtendShape(
        name=str(cell["name"]),
        H_q=int(cell["H_q"]),
        H_kv=int(cell["H_kv"]),
        D=int(cell["D"]),
        q_lens=[int(x) for x in cell["q_lens"]],
        kv_histories=[int(x) for x in cell["kv_histories"]],
    )
    page_size = int(cell["page_size"])
    seed = int(cell["seed"])
    use_flashinfer = bool(cell["use_flashinfer"])
    iters = int(cell.get("iters", 30))
    repeats = int(cell.get("repeats", 3))
    device = torch.device("cuda")

    spec = get_gpu_spec()
    l2_bytes = int(cell.get("l2_bytes") or spec.l2_bytes)
    peak_dram_gbps = float(cell.get("peak_dram_gbps") or spec.peak_dram_gbps)
    copy_floor_gbps = float(cell["copy_floor_gbps"]) if cell.get("copy_floor_gbps") else float(measure_copy_floor_gbps())
    launch_floor = cell.get("launch_floor")
    if not isinstance(launch_floor, dict):
        launch_floor = measure_empty_graph_launch_floor_us()

    torch.manual_seed(seed)
    B = len(shape.q_lens)
    H_q, H_kv, D = shape.H_q, shape.H_kv, shape.D
    q_lens = shape.q_lens
    kv_hist = shape.kv_histories
    total_q = sum(q_lens)
    total_kv = [q + h for q, h in zip(q_lens, kv_hist)]
    is_decode_only = all(q == 1 for q in q_lens)

    q_list = [torch.randn(q_lens[b], H_q, D, dtype=torch.bfloat16, device=device) * 0.5 for b in range(B)]
    k_list = [torch.randn(total_kv[b], H_kv, D, dtype=torch.bfloat16, device=device) * 0.5 for b in range(B)]
    v_list = [torch.randn(total_kv[b], H_kv, D, dtype=torch.bfloat16, device=device) * 0.5 for b in range(B)]
    q_full = torch.cat(q_list, dim=0).contiguous()
    qo_indptr = _build_qo_indptr(q_lens, device)
    scale = 1.0 / math.sqrt(D)
    flops = _causal_flops(q_lens, kv_hist, H_q, D)

    # --- 1. Reference (FlashInfer BF16 or PyTorch SDPA BF16) ---
    if use_flashinfer and flashinfer is not None:
        K_bf16, V_bf16, indices_fi, indptr_fi, last_page_len_fi = _build_paged_kv_bf16(
            k_list, v_list, page_size, device
        )
        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        paged_kv = (K_bf16, V_bf16)
        if is_decode_only:
            wrapper_fi = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
            wrapper_fi.plan(
                indptr_fi, indices_fi, last_page_len_fi,
                num_qo_heads=H_q, num_kv_heads=H_kv,
                head_dim=D, page_size=page_size,
                sm_scale=scale,
                q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
            )
            q_decode = torch.stack([q_list[b][0] for b in range(B)], dim=0).contiguous()
            _ref_fn = lambda: wrapper_fi.run(q_decode, paged_kv)
        else:
            wrapper_fi = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
            wrapper_fi.plan(
                qo_indptr, indptr_fi, indices_fi, last_page_len_fi,
                num_qo_heads=H_q, num_kv_heads=H_kv,
                head_dim_qk=D, page_size=page_size,
                causal=True, sm_scale=scale,
                q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
            )
            _ref_fn = lambda: wrapper_fi.run(q_full, paged_kv)
        out_ref = _ref_fn().detach().clone()
        t_ref_us = _cuda_event_time_us(_ref_fn, n_warmup=3, n_iter=15, repeats=repeats)
        ref_kind = "flashinfer"
        del K_bf16, V_bf16, indices_fi, indptr_fi, last_page_len_fi, workspace, paged_kv, wrapper_fi
    else:
        rep = H_q // H_kv
        sdpa_items = []
        for qb, kb, vb in zip(q_list, k_list, v_list):
            sq, sk = qb.size(0), kb.size(0)
            qH = qb.unsqueeze(0).transpose(1, 2).contiguous()
            kH = kb.repeat_interleave(rep, dim=1).unsqueeze(0).transpose(1, 2).contiguous()
            vH = vb.repeat_interleave(rep, dim=1).unsqueeze(0).transpose(1, 2).contiguous()
            mask = None
            is_c = False
            if not is_decode_only:
                kv_off = sk - sq
                if kv_off == 0:
                    is_c = True
                else:
                    q_idx = torch.arange(sq, device=device).unsqueeze(1) + kv_off
                    k_idx = torch.arange(sk, device=device).unsqueeze(0)
                    mask = k_idx <= q_idx
            sdpa_items.append((qH, kH, vH, is_c, mask))

        def _sdpa_run():
            outs = []
            for qH, kH, vH, is_c, mask in sdpa_items:
                if is_decode_only:
                    ob = F.scaled_dot_product_attention(qH, kH, vH, scale=scale)
                    outs.append(ob.squeeze(0).transpose(0, 1).squeeze(0))
                elif is_c:
                    ob = F.scaled_dot_product_attention(qH, kH, vH, is_causal=True, scale=scale)
                    outs.append(ob.squeeze(0).transpose(0, 1))
                else:
                    ob = F.scaled_dot_product_attention(qH, kH, vH, attn_mask=mask, scale=scale)
                    outs.append(ob.squeeze(0).transpose(0, 1))
            return torch.stack(outs, dim=0).contiguous() if is_decode_only else torch.cat(outs, dim=0).contiguous()

        out_ref = _sdpa_run().detach().clone()
        t_ref_us = _cuda_event_time_us(_sdpa_run, n_warmup=3, n_iter=15, repeats=repeats)
        ref_kind = "sdpa"
        del sdpa_items

    out_ref_cpu = out_ref.cpu()
    del out_ref
    gc.collect()
    torch.cuda.empty_cache()

    # --- 2. FSO MXFP8: build paged KV, check accuracy + Eager, then Cold-L2 Multi-Call CUDA Graph ---
    (
        k_pool, k_chan_scale, v_pool, v_chan_scale,
        indices_fso, indptr_fso, last_page_len_fso,
    ) = _build_paged_kv_mxfp8(k_list, v_list, page_size, device, dec_bk)
    del k_list, v_list

    kv_bytes = int(
        k_pool.numel() * k_pool.element_size()
        + v_pool.numel() * v_pool.element_size()
        + k_chan_scale.numel() * k_chan_scale.element_size()
        + v_chan_scale.numel() * v_chan_scale.element_size()
    )

    if is_decode_only:
        max_pages_per_b = max(
            int((indptr_fso[b + 1] - indptr_fso[b]).item()) for b in range(B)
        )
        block_table = torch.zeros(B, max_pages_per_b, dtype=torch.int32, device=device)
        for b in range(B):
            n = int((indptr_fso[b + 1] - indptr_fso[b]).item())
            block_table[b, :n] = indices_fso[int(indptr_fso[b].item()): int(indptr_fso[b + 1].item())]
        seq_lens = torch.tensor(total_kv, dtype=torch.int32, device=device)
        q_decode_bf16 = torch.stack([q_list[b][0] for b in range(B)], dim=0).contiguous()
        q_fp8, q_sc = dec_bk.quantize_q_grouped(q_decode_bf16, H_kv)
        del q_list, q_full, q_decode_bf16

        # Separate fresh eager plan for accuracy + eager latency
        plan_eager = dec_bk.plan_decode_paged(
            B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=max_pages_per_b, device=device
        )
        out_buf_eager = torch.empty(B, H_q, D, dtype=torch.bfloat16, device=device)

        def _fso_eager():
            return plan_eager.run(
                q_fp8, q_sc, k_pool, k_chan_scale, v_pool, v_chan_scale,
                block_table, seq_lens, softmax_scale=scale, out=out_buf_eager,
            )

        out_fso = _fso_eager()
        torch.cuda.synchronize()
        cos = float(F.cosine_similarity(out_fso.double().flatten().cpu(), out_ref_cpu.double().flatten(), dim=0).item())
        cos = max(-1.0, min(1.0, cos))
        t_fso_eager_us = _cuda_event_time_us(_fso_eager, n_warmup=5, n_iter=20, repeats=repeats)
        del plan_eager, out_buf_eager, out_fso, out_ref_cpu

        q_bytes = int(q_fp8.numel() * q_fp8.element_size() + q_sc.numel() * q_sc.element_size())
        o_bytes = int(B * H_q * D * 2)
        idx_bytes = int(block_table.numel() * block_table.element_size() + seq_lens.numel() * seq_lens.element_size())
        total_io_bytes = kv_bytes + q_bytes + o_bytes
        slot_bytes = total_io_bytes + idx_bytes

        gc.collect()
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info()
        R = compute_cold_rotations(
            total_io_bytes,
            l2_bytes,
            target_mult=3.0,
            max_r=512,
            full_copy_bytes=slot_bytes + 2 * o_bytes,
            vram_budget_bytes=int(free_bytes * 0.45),
            min_graph_calls=8,
        )
        cold_bytes = R * total_io_bytes

        q_fp8_slots = [q_fp8] + [clone_preserve_layout(q_fp8) for _ in range(R - 1)]
        q_sc_slots = [q_sc] + [clone_preserve_layout(q_sc) for _ in range(R - 1)]
        k_slots = [k_pool] + [clone_preserve_layout(k_pool) for _ in range(R - 1)]
        kcs_slots = [k_chan_scale] + [clone_preserve_layout(k_chan_scale) for _ in range(R - 1)]
        v_slots = [v_pool] + [clone_preserve_layout(v_pool) for _ in range(R - 1)]
        vcs_slots = [v_chan_scale] + [clone_preserve_layout(v_chan_scale) for _ in range(R - 1)]
        bt_slots = [block_table] + [clone_preserve_layout(block_table) for _ in range(R - 1)]
        sl_slots = [seq_lens] + [clone_preserve_layout(seq_lens) for _ in range(R - 1)]
        out_slots = [torch.empty(B, H_q, D, dtype=torch.bfloat16, device=device) for _ in range(R)]

        plan_graph = dec_bk.plan_decode_paged(
            B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=max_pages_per_b, device=device
        )

        def _make_dec_slot(idx: int):
            qf, qs = q_fp8_slots[idx], q_sc_slots[idx]
            kp, kc = k_slots[idx], kcs_slots[idx]
            vp, vc = v_slots[idx], vcs_slots[idx]
            bt, sl, ob = bt_slots[idx], sl_slots[idx], out_slots[idx]
            return lambda: plan_graph.run(qf, qs, kp, kc, vp, vc, bt, sl, softmax_scale=scale, out=ob)

        fso_fns = [_make_dec_slot(i) for i in range(R)]
    else:
        q_fp8, q_sc = pp_bk.quantize_q_ragged(q_full, H_q)
        del q_list, q_full
        qo_indptr_cpu = qo_indptr.detach().cpu()

        # Separate fresh eager plan for accuracy + eager latency
        plan_eager = pp_bk.plan_paged_prefill(qo_indptr_cpu=qo_indptr_cpu, num_q_heads=H_q, device=device)
        out_buf_eager = torch.empty(total_q, H_q, D, dtype=torch.bfloat16, device=device)

        def _fso_eager():
            return plan_eager.run(
                q_fp8, q_sc, k_pool, k_chan_scale, v_pool, v_chan_scale,
                qo_indptr, indices_fso, indptr_fso, last_page_len_fso,
                softmax_scale=scale, causal=True, out=out_buf_eager,
            )

        out_fso = _fso_eager()
        torch.cuda.synchronize()
        cos = float(F.cosine_similarity(out_fso.double().flatten().cpu(), out_ref_cpu.double().flatten(), dim=0).item())
        cos = max(-1.0, min(1.0, cos))
        t_fso_eager_us = _cuda_event_time_us(_fso_eager, n_warmup=5, n_iter=15, repeats=repeats)
        del plan_eager, out_buf_eager, out_fso, out_ref_cpu

        q_bytes = int(q_fp8.numel() * q_fp8.element_size() + q_sc.numel() * q_sc.element_size())
        o_bytes = int(total_q * H_q * D * 2)
        idx_bytes = int(
            qo_indptr.numel() * 4 + indices_fso.numel() * 4
            + indptr_fso.numel() * 4 + last_page_len_fso.numel() * 4
        )
        total_io_bytes = kv_bytes + q_bytes + o_bytes
        slot_bytes = total_io_bytes + idx_bytes

        gc.collect()
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info()
        R = compute_cold_rotations(
            total_io_bytes,
            l2_bytes,
            target_mult=3.0,
            max_r=128,
            full_copy_bytes=slot_bytes + 2 * o_bytes,
            vram_budget_bytes=int(free_bytes * 0.45),
            min_graph_calls=4,
        )
        cold_bytes = R * total_io_bytes

        q_fp8_slots = [q_fp8] + [clone_preserve_layout(q_fp8) for _ in range(R - 1)]
        q_sc_slots = [q_sc] + [clone_preserve_layout(q_sc) for _ in range(R - 1)]
        k_slots = [k_pool] + [clone_preserve_layout(k_pool) for _ in range(R - 1)]
        kcs_slots = [k_chan_scale] + [clone_preserve_layout(k_chan_scale) for _ in range(R - 1)]
        v_slots = [v_pool] + [clone_preserve_layout(v_pool) for _ in range(R - 1)]
        vcs_slots = [v_chan_scale] + [clone_preserve_layout(v_chan_scale) for _ in range(R - 1)]
        qo_slots = [qo_indptr] + [clone_preserve_layout(qo_indptr) for _ in range(R - 1)]
        idx_slots = [indices_fso] + [clone_preserve_layout(indices_fso) for _ in range(R - 1)]
        ind_slots = [indptr_fso] + [clone_preserve_layout(indptr_fso) for _ in range(R - 1)]
        lpl_slots = [last_page_len_fso] + [clone_preserve_layout(last_page_len_fso) for _ in range(R - 1)]
        out_slots = [torch.empty(total_q, H_q, D, dtype=torch.bfloat16, device=device) for _ in range(R)]

        plan_graph = pp_bk.plan_paged_prefill(qo_indptr_cpu=qo_indptr_cpu, num_q_heads=H_q, device=device)

        def _make_ext_slot(idx: int):
            qf, qs = q_fp8_slots[idx], q_sc_slots[idx]
            kp, kc = k_slots[idx], kcs_slots[idx]
            vp, vc = v_slots[idx], vcs_slots[idx]
            qoi, idi, ini, lpi = qo_slots[idx], idx_slots[idx], ind_slots[idx], lpl_slots[idx]
            ob = out_slots[idx]
            return lambda: plan_graph.run(
                qf, qs, kp, kc, vp, vc, qoi, idi, ini, lpi,
                softmax_scale=scale, causal=True, out=ob,
            )

        fso_fns = [_make_ext_slot(i) for i in range(R)]

    def _mutate_fso():
        for qf in q_fp8_slots:
            qf.view(torch.uint8).bitwise_xor_(0x80)

    fso_iters = _effective_iters(iters, R, is_decode_only=is_decode_only)
    tr_fso = time_cudagraph(
        fso_fns,
        warmup_eager=3,
        warmup_graph=3,
        iters=fso_iters,
        rounds=repeats,
        mutate_verify_fn=_mutate_fso,
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    t_fso_us = float(tr_fso.us)
    tflops_fi = flops / (t_ref_us * 1e6)
    tflops_fso = flops / (t_fso_us * 1e6)

    live_sm = tr_fso.telemetry.sm_mhz if tr_fso.telemetry else None
    empty_multi_us = launch_floor.get("multi_call_per_node_us")
    roof = evaluate_roofline(
        t_fso_us,
        flops=flops,
        io_bytes=total_io_bytes,
        peak_tflops=spec.peak_fp8_tflops,
        boost_clk_mhz=spec.boost_clk_mhz,
        live_sm_mhz=live_sm,
        copy_floor_gbps=copy_floor_gbps,
        peak_dram_gbps=peak_dram_gbps,
        empty_graph_floor_us=empty_multi_us,
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
    )

    return {
        "shape": shape.name,
        "mode": "decode" if is_decode_only else "extend",
        "ref_kind": ref_kind,
        "B": B,
        "total_q": total_q,
        "H_q": H_q,
        "H_kv": H_kv,
        "D": D,
        "t_fi_us": round(t_ref_us, 4),
        "t_fso_us": round(t_fso_us, 4),
        "t_fso_eager_us": round(t_fso_eager_us, 4),
        "graph_rounds_us": tr_fso.rounds_us,
        "tflops_fi": round(tflops_fi, 3),
        "tflops_fso": round(tflops_fso, 3),
        "speedup": round(t_ref_us / t_fso_us, 4),
        "cos": round(cos, 6),
        "kv_bytes": kv_bytes,
        "total_io_bytes": total_io_bytes,
        "rotations": int(R),
        "cold_bytes": int(cold_bytes),
        "l2_bytes": int(l2_bytes),
        "l2_hot": roof["l2_hot"],
        "copy_floor_gbps": round(copy_floor_gbps, 2),
        "launch_floor_multi_us": empty_multi_us,
        "regime": roof["regime"],
        "theoretical_floor_us": roof["theoretical_floor_us"],
        "mfu_boost_pct": roof["mfu_boost_pct"],
        "mfu_live_pct": roof["mfu_live_pct"],
        "mbu_copy_floor_pct": roof["mbu_copy_floor_pct"],
        "mbu_spec_pct": roof["mbu_spec_pct"],
        "acceptance_roofline_pct": roof["acceptance_roofline_pct"],
        "acceptance_roofline_metric": roof["acceptance_roofline_metric"],
        "roofline_pass": roof["roofline_pass"],
        "physical_sanity_ok": roof["physical_sanity_ok"],
        "sanity_alarm": roof["sanity_alarm"],
        "sanity_reason": roof["sanity_reason"],
        "live_sm_mhz": live_sm,
        "power_w": tr_fso.telemetry.power_w if tr_fso.telemetry else None,
        "temp_c": tr_fso.telemetry.temp_c if tr_fso.telemetry else None,
        "replay_ok": tr_fso.replay_ok,
        "fso_version": getattr(fso, "__version__", None),
        "fso_file": os.path.dirname(os.path.abspath(fso.__file__)),
    }


def _probe_device() -> dict:
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--probe"],
        capture_output=True, text=True, timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"device probe failed (rc={proc.returncode}): {(proc.stderr or '')[-500:]}")
    line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), None)
    if line is None:
        raise RuntimeError(f"device probe produced no JSON: {(proc.stderr or '')[-500:]}")
    return json.loads(line)


def main():
    if "--official-030" in sys.argv[1:]:
        import runpy
        sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a not in ("--official-030", "--cold-l2")]
        runpy.run_path(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_extend_vs_flashinfer_030.py"),
            run_name="__main__",
        )
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--page-size", type=int, default=32,
                    help="MXFP8 minimum is 32 (sf_vec_size).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-flashinfer", action="store_true",
                    help="use PyTorch SDPA BF16 reference instead of FlashInfer")
    ap.add_argument("--shapes", default=None, help="Optional comma-separated substring filter")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None, help="optional JSONL output path")
    ap.add_argument("--cold-l2", action="store_true", default=True,
                    help="Cold-L2 KV+Q+O multi-call CUDA-Graph protocol (default for V2 contract supplement)")
    ap.add_argument("--official-030", action="store_true",
                    help="run verbatim official 0.3.0 bench_extend_vs_flashinfer_030.py protocol")
    ap.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.probe:
        import torch
        import fish_scales_ops as fso

        try:
            import flashinfer
            has_fi = flashinfer is not None
        except ImportError:
            has_fi = False

        cap = torch.cuda.get_device_capability(0)
        spec = get_gpu_spec()
        copy_floor = float(measure_copy_floor_gbps())
        launch_floor = measure_empty_graph_launch_floor_us()
        fso_file = os.path.dirname(os.path.abspath(fso.__file__))
        sys.stdout.write(json.dumps({
            "device": torch.cuda.get_device_name(0),
            "sm_major": int(cap[0]),
            "sm_minor": int(cap[1]),
            "has_flashinfer": has_fi,
            "l2_bytes": int(spec.l2_bytes),
            "peak_dram_gbps": float(spec.peak_dram_gbps),
            "peak_fp8_tflops": float(spec.peak_fp8_tflops),
            "boost_clk_mhz": float(spec.boost_clk_mhz),
            "copy_floor_gbps": round(copy_floor, 2),
            "launch_floor": launch_floor,
            "fso_version": getattr(fso, "__version__", None),
            "fso_file": fso_file,
            "provenance": resolve_provenance(fso_file),
            "build_info": collect_fso_build_info(fso),
            "lock": detect_flock_context("5090"),
        }) + "\n")
        sys.stdout.flush()
        return

    if args.worker:
        cell = json.loads(sys.stdin.read())
        try:
            res = bench_worker(cell)
        except Exception as e:
            res = {"shape": cell.get("name"), "error": f"{type(e).__name__}: {str(e)[:250]}"}
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()
        return

    probe = _probe_device()
    sm = int(probe["sm_major"]) * 10 + int(probe["sm_minor"])
    name = probe["device"]
    use_fi = (not args.no_flashinfer) and bool(probe.get("has_flashinfer"))
    copy_floor_gbps = probe["copy_floor_gbps"]
    launch_floor = probe["launch_floor"]

    shapes = SHAPES
    if args.shapes:
        subs = [s.strip() for s in args.shapes.split(",") if s.strip()]
        shapes = [sh for sh in SHAPES if any(sub in sh.name for sub in subs)]

    print(
        f"# Device: {name} (sm_{sm})  fso={probe.get('fso_version')} ({probe.get('fso_file')})\n"
        f"# page_size={args.page_size}  ref={'flashinfer' if use_fi else 'sdpa'}  "
        f"L2={probe['l2_bytes']/(1024*1024):.1f} MiB  copy_floor={copy_floor_gbps:.1f} GB/s  "
        f"launch_floor: multi={launch_floor['multi_call_per_node_us']:.2f} µs/node\n",
        flush=True,
    )
    ref_lbl = "FI" if use_fi else "SDPA"
    header = (
        f"{'Shape':40s} {'mode':>6s} {'B':>3s} {'tQ':>6s} {'R':>4s}"
        f" {ref_lbl+' µs':>8s} {'FSO µs':>8s} {'Eag µs':>8s}"
        f" {'FSO TF':>7s} {'Roof%':>6s} {'L2':>4s} {'speedup':>7s} {'cos':>6s}"
    )
    print(header)
    print("-" * len(header), flush=True)

    fout = None
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        fout = open(args.out, "w")
        fout.write(json.dumps({
            "_device": name,
            "_sm": sm,
            "_page_size": args.page_size,
            "_ref": ref_lbl,
            "_l2_bytes": probe["l2_bytes"],
            "_peak_dram_gbps": probe["peak_dram_gbps"],
            "_peak_fp8_tflops": probe["peak_fp8_tflops"],
            "_copy_floor_gbps": copy_floor_gbps,
            "_launch_floor": launch_floor,
            "_fso_version": probe.get("fso_version"),
            "_fso_file": probe.get("fso_file"),
            "_provenance": probe.get("provenance"),
            "_build_info": probe.get("build_info"),
            "_lock": probe.get("lock"),
            "_cmdline": full_cmdline(),
            "_methodology": "cold_l2_kv_q_o_multi_call_cudagraph_separate_eager_plan",
        }) + "\n")
        fout.flush()

    try:
        for shape in shapes:
            cell = {
                "name": shape.name,
                "H_q": shape.H_q,
                "H_kv": shape.H_kv,
                "D": shape.D,
                "q_lens": shape.q_lens,
                "kv_histories": shape.kv_histories,
                "page_size": args.page_size,
                "seed": args.seed,
                "use_flashinfer": use_fi,
                "iters": args.iters,
                "repeats": args.repeats,
                "copy_floor_gbps": copy_floor_gbps,
                "launch_floor": launch_floor,
                "l2_bytes": probe["l2_bytes"],
                "peak_dram_gbps": probe["peak_dram_gbps"],
            }
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--worker"],
                input=json.dumps(cell) + "\n",
                capture_output=True, text=True, timeout=600,
            )
            line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), "")
            if not line.startswith("{"):
                r = {"shape": shape.name, "error": (proc.stderr or f"rc={proc.returncode}")[-300:]}
            else:
                r = json.loads(line)
            if fout:
                fout.write(json.dumps(r) + "\n")
                fout.flush()
            if "t_fso_us" in r:
                rp = f"{r['acceptance_roofline_pct']:>5.1f}%" if r.get("acceptance_roofline_pct") is not None else "   N/A"
                l2_s = "HOT " if r.get("l2_hot") else "COLD"
                alarm_s = f" [SANITY ALARM: {r['sanity_reason']}]" if r.get("sanity_alarm") else ""
                print(
                    f"{r['shape']:40s} {r['mode']:>6s} {r['B']:>3d} {r['total_q']:>6d} {r['rotations']:>4d}"
                    f" {r['t_fi_us']:>8.1f} {r['t_fso_us']:>8.1f} {r['t_fso_eager_us']:>8.1f}"
                    f" {r['tflops_fso']:>7.1f} {rp} {l2_s} {r['speedup']:>6.2f}x {r['cos']:>6.4f}{alarm_s}",
                    flush=True,
                )
            else:
                print(f"{shape.name:40s}  FAIL: {r.get('error', '?')[:80]}", flush=True)
    finally:
        if fout:
            fout.close()


if __name__ == "__main__":
    main()
