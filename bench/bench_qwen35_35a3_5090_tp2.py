#!/usr/bin/env python3
"""Qwen3.5-35B-A3B (Family C) 2x RTX 5090 (TP=2 / EP=2) Business Benchmark Suite.

Grounded directly in fishaudio/fish-scales-ops official GitHub Issues (#3, #4,
#6, #8, #10, #11, #12) and docs/perf/{layer,gemm,attention}/sm120.md:

  Model: Qwen3.5-35B-A3B (40 decoder layers: 10 Full-Attention + 30 Gated DeltaNet)
  Deployment: 2x RTX 5090 (sm_120a), TP=2 / EP=2
    - Routed MoE (40 layers): E=256 -> E_local=128/rank, top_k=8, H=2048, I=512
      (remote experts mapped to -1, padded CUDA-graph bucket rows mapped to -1)
    - Shared Expert (40 layers): shared_gate_up [1024, 2048], shared_down [2048, 512]
      (and TP=2 sharded [512, 2048] / [2048, 256])
    - Full-Attention Dense TP=2 (10 layers): wqkv_gated [4608, 2048], wo [2048, 2048]
    - Gated DeltaNet Dense TP=2 (30 layers): gdn_in_proj [6144, 2048], gdn_out_proj [2048, 2048]
    - Full-Attention MXFP8 TP=2 (10 layers): H_q=8, H_kv=1, D=256, page_size=32

Timing protocol (identical to fish-scales-ops 0.3.0 official harness):
  - Cold-L2 CUDA-Graph replay rotating R distinct weight copies so
    R * active_weight_bytes >= 2 * L2 (RTX 5090 L2 = 96 MiB -> >= 192 MiB),
    reporting median(replay_us / R) over 3 repeats of 50 replays.
  - Also records RTX 5090 SM clock, effective TFLOPS / MFU (838 TF FP8 peak),
    DRAM weight GB/s / MBU (1792 GB/s peak), cosine & rel_l2 vs BF16 reference,
    and fso.moe.transient_bytes (Issue #10).

Usage:
  # Run full single-rank EP=2/TP=2 benchmark for v2 or 0.3.0:
  python bench/bench_qwen35_35a3_5090_tp2.py --tag v2 --out runs/q35_v2.jsonl
  python bench/bench_qwen35_35a3_5090_tp2.py --tag 030 --out runs/q35_030.jsonl

  # Compare two JSONL runs + 40-layer Qwen3.5-35B-A3B step-time rollup:
  python bench/bench_qwen35_35a3_5090_tp2.py --diff runs/q35_030.jsonl runs/q35_v2.jsonl

  # Run live 2-GPU (GPUs 0,1 visible via CUDA_VISIBLE_DEVICES=2,3) EP=2 verification:
  python bench/bench_qwen35_35a3_5090_tp2.py --two-gpu --tag v2
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# RTX 5090 (sm_120a) hardware peaks (for MFU / MBU reporting)
PEAK_FP8_BASE_MHZ = 2407.0
PEAK_FP8_TFLOPS = 838.0   # 170 SMs * 2407 MHz * 2048 FP8 ops/clk/SM
PEAK_DRAM_GBPS = 1792.0   # GDDR7 512-bit @ 28 Gbps


def live_mfu_pct(tf: float, sm_mhz: int) -> Optional[float]:
    """MFU% normalized against actual measured SM clock (None if invalid/idle < 1500 MHz)."""
    if sm_mhz < 1500:
        return None
    peak_live = PEAK_FP8_TFLOPS * (sm_mhz / PEAK_FP8_BASE_MHZ)
    return 100.0 * tf / peak_live


def fmt_live_mfu(mfu_l: Optional[float], clk: int) -> str:
    if mfu_l is None:
        return f" n/a@{clk}MHz"
    return f"{mfu_l:4.1f}%@{clk}MHz"

# Official Qwen3.5-35B-A3B (Family C) geometry (Issue #3, #6, #8, #10)
E_TOTAL = 256
E_LOCAL = 128
TOPK = 8
HIDDEN = 2048
MOE_INTER = 512
NUM_LAYERS = 40
NUM_FULL_ATTN_LAYERS = 10
NUM_GDN_LAYERS = 30
ATTN_HQ_TP2 = 8
ATTN_HKV_TP2 = 1
ATTN_D = 256
ATTN_PAGE_SIZE = 32

# Official calibrated Zipf exponent from fish-scales-ops/bench/gemm/python/serving_cases.py
SKEW_S_35A3 = 0.386

# Official M grids & padded buckets from Issue #8 & serving_cases.py
MOE_MS_UNIFORM = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
MOE_MS_SKEW = [1, 4, 8, 16, 32, 64, 256, 1024, 2048, 4096]
MOE_MS_BLOCK = [1, 4, 8, 16, 32, 64, 256, 1024, 2048]
PADDED_BUCKETS = [
    (8, 1), (32, 1), (64, 1), (64, 16),
    (128, 1), (256, 1), (256, 8), (256, 64),
    (512, 1), (512, 128),
]

DENSE_SHAPES_TP2 = [
    # (role, N, K, layer_count_per_step)
    ("wqkv_gated_tp2", 4608, 2048, 10),
    ("wo_tp2",         2048, 2048, 10),
    ("gdn_in_tp2",     6144, 2048, 30),
    ("gdn_out_tp2",    2048, 2048, 30),
    ("shared_gate_up", 1024, 2048, 40),
    ("shared_down",    2048,  512, 40),
]
DENSE_MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]

ATTN_PREFILL_S = [512, 1024, 2048, 4096, 8192]
ATTN_PAGED_PREFILL_CASES = [
    # (label, B, Sq_per_req, kv_hist_per_req)
    ("pp_b4_q128_kv1024", 4, 128, 1024),
    ("pp_b8_q256_kv2048", 8, 256, 2048),
    ("pp_b4_q512_kv4096", 4, 512, 4096),
]
ATTN_DECODE_CASES = [
    # (B, kv_len)
    (1, 1024), (1, 4096), (1, 8192),
    (4, 4096), (8, 4096), (16, 4096),
    (32, 4096), (64, 4096),
    (32, 8192), (64, 8192),
]


def query_sm_clock_mhz(device_idx: int = 0) -> int:
    try:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        phys = vis.split(",")[device_idx].strip() if vis else str(device_idx)
        out = subprocess.check_output(
            ["nvidia-smi", "-i", phys, "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def weight_copies(active_bytes: int, min_r: int = 2, max_r: int = 128) -> int:
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    target = max(2 * l2, 192 * 1024 * 1024)
    if active_bytes <= 0:
        return min_r
    r = (target + active_bytes - 1) // active_bytes
    return max(min_r, min(max_r, int(r)))


def time_graph_cold(
    step_fns: List[Callable[[], Any]],
    warmup: int = 10,
    iters: int = 40,
    repeats: int = 3,
) -> float:
    """Capture R rotated copies inside one CUDA graph; return median us / single call."""
    R = len(step_fns)
    # Eager warmup on default stream (populates caches / kernels)
    for i in range(min(warmup, R)):
        step_fns[i]()
    if warmup > R:
        for _ in range(min(3, warmup - R)):
            step_fns[0]()
    torch.cuda.synchronize()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for fn in step_fns:
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for fn in step_fns:
            fn()
    torch.cuda.synchronize()

    # Warm up replay once
    g.replay()
    torch.cuda.synchronize()

    samples = []
    for _ in range(repeats):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        samples.append(e0.elapsed_time(e1) * 1000.0 / (iters * R))
    return float(statistics.median(samples))


def metrics_vs_ref(out: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float]:
    a = out.float().flatten()
    b = ref.float().flatten()
    if a.norm().item() == 0.0 and b.norm().item() == 0.0:
        return 1.0, 0.0
    cos = float(F.cosine_similarity(a, b, dim=0).item())
    rel_l2 = float((a - b).norm().item() / (b.norm().item() + 1e-12))
    return cos, rel_l2


def make_routing(
    M: int,
    E_total: int,
    E_local: int,
    topk: int,
    mode: str,
    dev: torch.device,
    live_rows: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int, float]:
    """Generate official serving_cases.py routing (uniform, skew, padded) mapped to EP rank 0."""
    live = M if live_rows is None else live_rows
    g = torch.Generator(device="cpu").manual_seed(live * 7919 + 3)
    if mode == "skew":
        perm = torch.randperm(E_total, generator=g)
        ranks = torch.arange(1, E_total + 1, dtype=torch.float64)
        probs = ranks.pow(-SKEW_S_35A3)
        probs = probs / probs.sum()
        # Sample topk distinct experts per row according to Zipf popularity
        ids_cpu = torch.multinomial(probs.expand(live, E_total), topk, replacement=False, generator=g)
        ids_global = perm[ids_cpu].to(dtype=torch.int32, device=dev)
    else:
        scores = torch.rand(live, E_total, generator=g)
        ids_global = scores.topk(topk, dim=1).indices.to(dtype=torch.int32, device=dev)

    w_live = torch.softmax(torch.randn(live, topk, generator=g), dim=1).to(dtype=torch.float32, device=dev)

    if live < M:
        ids_full = torch.full((M, topk), -1, dtype=torch.int32, device=dev)
        w_full = torch.zeros((M, topk), dtype=torch.float32, device=dev)
        ids_full[:live] = ids_global
        w_full[:live] = w_live
        ids_global = ids_full
        w_live = w_full

    # Map global [0, E_total) -> local rank 0 [0, E_local), remote -> -1
    ids_local = torch.where((ids_global >= 0) & (ids_global < E_local), ids_global, torch.full_like(ids_global, -1))
    valid = ids_local[ids_local >= 0]
    if valid.numel() > 0:
        counts = torch.bincount(valid, minlength=E_local)
        active = int((counts > 0).sum().item())
        max_on_one = float(counts.max().item())
        mean_per_e = max(float(valid.numel()) / float(E_local), 1e-6)
        h_ratio = max_on_one / mean_per_e
    else:
        active = 0
        h_ratio = 0.0
    return ids_local.contiguous(), w_live.contiguous(), active, h_ratio


def bf16_moe_ref(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
) -> torch.Tensor:
    M, H = x.shape
    E_loc = w13.shape[0]
    I = w2.shape[2]
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in range(E_loc):
        mask = (ids == e)
        if not mask.any():
            continue
        tok_idx, slot_idx = mask.nonzero(as_tuple=True)
        h_e = xf[tok_idx] @ w13[e].float().t()
        gate, up = h_e[:, :I], h_e[:, I:]
        mid = F.silu(gate) * up
        y_e = mid @ w2[e].float().t()
        out.index_add_(0, tok_idx, y_e * wts[tok_idx, slot_idx].unsqueeze(-1))
    return out.to(torch.bfloat16)


def emit(rec: Dict[str, Any], fh) -> None:
    line = json.dumps(rec)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


def bench_moe_suite(fso, dev: torch.device, tag: str, quick: bool, fh) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    # Prepare experts: 128 local experts, FP8 bytes per expert = (1024*2048 + 2048*512) * (1 + 1/32) = 3.244 MB
    # 128 experts = ~415 MB > 2 * L2 (192 MB) already! For small M where active_experts << 128, rotate R copies!
    bytes_per_expert = int((2 * MOE_INTER * HIDDEN + HIDDEN * MOE_INTER) * (1.0 + 1.0 / 32.0))

    print(f"\n=== [Suite 1] Qwen3.5-35B-A3B MoE EP=2 (E_local={E_LOCAL}/{E_TOTAL}, H={HIDDEN}, I={MOE_INTER}, topk={TOPK}) [{tag}] ===", flush=True)
    torch.manual_seed(42)
    w13_base = (torch.randn(E_LOCAL, 2 * MOE_INTER, HIDDEN, device=dev, dtype=torch.bfloat16) / math.sqrt(HIDDEN))
    w2_base = (torch.randn(E_LOCAL, HIDDEN, MOE_INTER, device=dev, dtype=torch.bfloat16) / math.sqrt(MOE_INTER))
    ex0 = fso.moe.prepare_experts(w13_base, w2_base, format="mxfp8")

    # Issue #10: transient_bytes check
    for tm in (64, 2048, 8192):
        tb = fso.moe.transient_bytes(ex0, tm, TOPK)
        tb_gib = tb / float(1 << 30)
        rec = {
            "suite": "moe_transient", "tag": tag, "name": f"transient_ep2_M{tm}",
            "M": tm, "E_local": E_LOCAL, "transient_bytes": int(tb), "transient_gib": round(tb_gib, 4),
        }
        records.append(rec)
        emit(rec, fh)
        print(f"  [Issue #10] transient_bytes(E_local=128, M={tm:4d}) = {tb_gib:.4f} GiB", flush=True)

    # Cache up to 8 cold expert copies for tiny M (M=1 has ~4 active experts = 13 MB -> R=16 -> 208 MB > 2*L2)
    # 8 copies * 415 MB = 3.3 GiB (fits comfortably in 32 GiB RTX 5090). Cap max_copies=16 (~6.6 GiB).
    ex_pool = [ex0]

    def _clone_layout(t: torch.Tensor) -> torch.Tensor:
        if t.is_contiguous():
            return t.clone()
        return t.contiguous().clone()

    def get_ex_pool(r: int):
        while len(ex_pool) < r:
            ex_pool.append(
                dataclasses.replace(
                    ex0,
                    w13=_clone_layout(ex0.w13),
                    sw13=_clone_layout(ex0.sw13),
                    w2=_clone_layout(ex0.w2),
                    sw2=_clone_layout(ex0.sw2),
                )
            )
        return ex_pool[:r]

    # 1A: Uniform EP=2
    ms_u = [1, 2, 4, 8, 16, 32, 64, 256, 1024, 2048, 4096] if quick else MOE_MS_UNIFORM
    print("  --- 1A. EP=2 Uniform Routing (E_local=128/256) ---", flush=True)
    for M in ms_u:
        x = torch.randn(M, HIDDEN, device=dev, dtype=torch.bfloat16) * 0.5
        ids, wts, active, h_ratio = make_routing(M, E_TOTAL, E_LOCAL, TOPK, "uniform", dev)
        active_bytes = max(active, 1) * bytes_per_expert
        R = weight_copies(active_bytes, min_r=2, max_r=32)
        pool = get_ex_pool(R)

        # Correctness check (for M <= 256 check full bf16 ref; larger M check finite)
        y0 = fso.moe.layer(x, pool[0], ids, wts)
        torch.cuda.synchronize()
        finite = bool(torch.isfinite(y0).all().item())
        assert finite, f"moe_ep2_M{M}: non-finite output!"
        if M <= 256:
            ref = bf16_moe_ref(x, w13_base, w2_base, ids, wts)
            cos, rel_l2 = metrics_vs_ref(y0, ref)
            assert cos > 0.99, f"moe_ep2_M{M}: low cosine {cos:.5f}"
        else:
            cos, rel_l2 = float("nan"), float("nan")

        fns = [lambda ex=ex: fso.moe.layer(x, ex, ids, wts) for ex in pool]
        iters = 30 if M <= 512 else 12
        us = time_graph_cold(fns, warmup=6, iters=iters, repeats=3)
        clk = query_sm_clock_mhz()
        pairs = int((ids >= 0).sum().item())
        flops = 2.0 * pairs * (2 * MOE_INTER * HIDDEN + HIDDEN * MOE_INTER)
        tf = flops / (us * 1e-6) / 1e12
        gbps = active_bytes / (us * 1e-6) / 1e9
        mfu_s = 100.0 * tf / PEAK_FP8_TFLOPS
        mfu_l = live_mfu_pct(tf, clk)
        rec = {
            "suite": "moe_ep2_uniform", "tag": tag, "name": f"moe_ep2_M{M}",
            "M": M, "active_experts": active, "R": R, "us": round(us, 3),
            "tflops": round(tf, 2), "mfu_pct": round(mfu_s, 2),
            "mfu_live_pct": round(mfu_l, 2) if mfu_l is not None else None,
            "w_gbps": round(gbps, 1), "mbu_pct": round(100.0 * gbps / PEAK_DRAM_GBPS, 2),
            "cos": round(cos, 6) if not math.isnan(cos) else None,
            "rel_l2": round(rel_l2, 5) if not math.isnan(rel_l2) else None,
            "finite": finite, "sm_mhz": clk,
        }
        records.append(rec)
        emit(rec, fh)
        cos_s = f"{cos:.5f}" if not math.isnan(cos) else "  n/a  "
        print(f"    M={M:4d} (act={active:3d}, R={R:2d}): {us:7.2f} us | {tf:6.1f} TF ({mfu_s:4.1f}%/{fmt_live_mfu(mfu_l, clk)}) | {gbps:6.0f} GB/s ({100*gbps/PEAK_DRAM_GBPS:4.1f}% MBU) | cos={cos_s}", flush=True)

    # 1B: Zipf Skewed Routing EP=2 (Issue #8)
    ms_s = [1, 8, 32, 64, 256, 1024, 2048, 4096] if quick else MOE_MS_SKEW
    print("  --- 1B. EP=2 Zipf Skewed Routing (s=0.386, Issue #8) ---", flush=True)
    for M in ms_s:
        x = torch.randn(M, HIDDEN, device=dev, dtype=torch.bfloat16) * 0.5
        ids, wts, active, h_ratio = make_routing(M, E_TOTAL, E_LOCAL, TOPK, "skew", dev)
        active_bytes = max(active, 1) * bytes_per_expert
        R = weight_copies(active_bytes, min_r=2, max_r=32)
        pool = get_ex_pool(R)
        fns = [lambda ex=ex: fso.moe.layer(x, ex, ids, wts) for ex in pool]
        iters = 30 if M <= 512 else 12
        us = time_graph_cold(fns, warmup=6, iters=iters, repeats=3)
        clk = query_sm_clock_mhz()
        pairs = int((ids >= 0).sum().item())
        flops = 2.0 * pairs * (2 * MOE_INTER * HIDDEN + HIDDEN * MOE_INTER)
        tf = flops / (us * 1e-6) / 1e12
        gbps = active_bytes / (us * 1e-6) / 1e9
        mfu_s = 100.0 * tf / PEAK_FP8_TFLOPS
        mfu_l = live_mfu_pct(tf, clk)
        mbu_s = 100.0 * gbps / PEAK_DRAM_GBPS
        rec = {
            "suite": "moe_ep2_skew", "tag": tag, "name": f"moe_ep2_skew_M{M}",
            "M": M, "active_experts": active, "h_ratio": round(h_ratio, 2), "R": R,
            "us": round(us, 3), "tflops": round(tf, 2), "mfu_pct": round(mfu_s, 2),
            "mfu_live_pct": round(mfu_l, 2) if mfu_l is not None else None,
            "w_gbps": round(gbps, 1), "mbu_pct": round(mbu_s, 2), "sm_mhz": clk,
        }
        records.append(rec)
        emit(rec, fh)
        print(f"    M={M:4d} (act={active:3d}, h={h_ratio:4.2f}, R={R:2d}): {us:7.2f} us | {tf:6.1f} TF ({mfu_s:4.1f}%/{fmt_live_mfu(mfu_l, clk)}) | {gbps:6.0f} GB/s ({mbu_s:4.1f}% MBU)", flush=True)

    # 1C: Padded CUDA-Graph Buckets EP=2 (Issue #8)
    buckets = [(8, 1), (64, 1), (64, 16), (256, 1), (256, 8), (256, 64), (512, 128)] if quick else PADDED_BUCKETS
    print("  --- 1C. EP=2 Padded CUDA-Graph Buckets (Issue #8) ---", flush=True)
    for B, L in buckets:
        x = torch.randn(B, HIDDEN, device=dev, dtype=torch.bfloat16) * 0.5
        ids, wts, active, _ = make_routing(B, E_TOTAL, E_LOCAL, TOPK, "uniform", dev, live_rows=L)
        active_bytes = max(active, 1) * bytes_per_expert
        R = weight_copies(active_bytes, min_r=2, max_r=32)
        pool = get_ex_pool(R)
        fns = [lambda ex=ex: fso.moe.layer(x, ex, ids, wts) for ex in pool]
        us = time_graph_cold(fns, warmup=6, iters=30, repeats=3)
        rec = {
            "suite": "moe_ep2_padded", "tag": tag, "name": f"moe_ep2_pad_B{B}_L{L}",
            "bucket": B, "live": L, "active_experts": active, "R": R, "us": round(us, 3),
        }
        records.append(rec)
        emit(rec, fh)
        print(f"    bucket={B:3d} live={L:3d} (act={active:3d}): {us:7.2f} us", flush=True)

    # 1D: Whole MoE Block (Routed EP=2 + Shared Expert overlapped on side stream, PR #4)
    if hasattr(fso.moe, "block") and hasattr(fso.moe, "prepare_shared_expert"):
        ms_blk = [1, 8, 32, 64, 256, 1024, 2048] if quick else MOE_MS_BLOCK
        print("  --- 1D. Whole MoE Block (Routed EP=2 + Shared Expert overlap, PR #4) ---", flush=True)
        sh_w13_b = torch.randn(2 * MOE_INTER, HIDDEN, device=dev, dtype=torch.bfloat16) / math.sqrt(HIDDEN)
        sh_w2_b = torch.randn(HIDDEN, MOE_INTER, device=dev, dtype=torch.bfloat16) / math.sqrt(MOE_INTER)
        sh_gate_w = torch.randn(1, HIDDEN, device=dev, dtype=torch.bfloat16) * 0.02
        router_w = torch.randn(E_TOTAL, HIDDEN, device=dev, dtype=torch.bfloat16) * 0.02
        expert_map = torch.full((E_TOTAL + 1,), -1, dtype=torch.int32, device=dev)
        expert_map[:E_LOCAL] = torch.arange(E_LOCAL, dtype=torch.int32, device=dev)
        sh_pool = [fso.moe.prepare_shared_expert(sh_w13_b, sh_w2_b, format="mxfp8") for _ in range(len(ex_pool))]
        for M in ms_blk:
            x = torch.randn(M, HIDDEN, device=dev, dtype=torch.bfloat16) * 0.5
            logits = F.linear(x, router_w)
            sh_gate = F.linear(x, sh_gate_w).squeeze(-1)
            active_est = min(E_LOCAL, max(1, int(E_LOCAL * (1.0 - (1.0 - TOPK / E_TOTAL) ** M))))
            R = weight_copies(active_est * bytes_per_expert, min_r=2, max_r=min(16, len(ex_pool)))
            pool_e = get_ex_pool(R)
            while len(sh_pool) < R:
                sh_pool.append(fso.moe.prepare_shared_expert(sh_w13_b, sh_w2_b, format="mxfp8"))
            fns = [
                lambda ex=ex, sh=sh: fso.moe.block(
                    x, logits, ex, sh,
                    topk=TOPK, shared_gate=sh_gate, expert_map=expert_map,
                )
                for ex, sh in zip(pool_e, sh_pool[:R])
            ]
            iters = 30 if M <= 512 else 12
            us = time_graph_cold(fns, warmup=6, iters=iters, repeats=3)
            rec = {
                "suite": "moe_ep2_block", "tag": tag, "name": f"moe_ep2_block_M{M}",
                "M": M, "R": R, "us": round(us, 3),
            }
            records.append(rec)
            emit(rec, fh)
            print(f"    M={M:4d} (R={R:2d}): {us:7.2f} us (routed EP=2 + shared overlap + router)", flush=True)

    del ex_pool, w13_base, w2_base
    torch.cuda.empty_cache()
    return records


def bench_dense_suite(fso, dev: torch.device, tag: str, quick: bool, fh) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    ms = [1, 4, 8, 16, 32, 64, 256, 1024, 2048, 4096] if quick else DENSE_MS
    print(f"\n=== [Suite 2] Qwen3.5-35B-A3B Dense TP=2 Projections (MXFP8 vs cuBLAS BF16) [{tag}] ===", flush=True)

    for role, N, K, n_layers in DENSE_SHAPES_TP2:
        w_bytes = int(N * K * (1.0 + 1.0 / 32.0))
        R = weight_copies(w_bytes, min_r=4, max_r=256)
        torch.manual_seed(N * 31 + K)
        w_bf16_list = [
            (torch.randn(N, K, device=dev, dtype=torch.bfloat16) / math.sqrt(K))
            for _ in range(R)
        ]
        w_fso_list = [fso.dense.prepare_weight(w, format="mxfp8") for w in w_bf16_list]
        print(f"  --- {role} [{N}x{K}] ({n_layers} layers/step, R={R} copies = {R*w_bytes/(1<<20):.0f} MiB) ---", flush=True)
        for M in ms:
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
            y0 = fso.dense.linear(x, w_fso_list[0])
            ref = F.linear(x, w_bf16_list[0])
            torch.cuda.synchronize()
            assert bool(torch.isfinite(y0).all().item()), f"{role}_M{M}: non-finite output!"
            cos, rel_l2 = metrics_vs_ref(y0, ref)
            assert cos > 0.995, f"{role}_M{M}: low cosine {cos:.5f}"

            fns_fso = [lambda w=w: fso.dense.linear(x, w) for w in w_fso_list]
            fns_bf16 = [lambda w=w: F.linear(x, w) for w in w_bf16_list]
            iters = 40 if M <= 512 else 15
            us_fso = time_graph_cold(fns_fso, warmup=6, iters=iters, repeats=3)
            clk = query_sm_clock_mhz()
            us_bf16 = time_graph_cold(fns_bf16, warmup=6, iters=iters, repeats=3)
            flops = 2.0 * M * N * K
            tf = flops / (us_fso * 1e-6) / 1e12
            gbps = w_bytes / (us_fso * 1e-6) / 1e9
            mfu_s = 100.0 * tf / PEAK_FP8_TFLOPS
            mfu_l = live_mfu_pct(tf, clk)
            rec = {
                "suite": "dense_tp2", "tag": tag, "name": f"{role}_M{M}",
                "role": role, "N": N, "K": K, "M": M, "n_layers": n_layers, "R": R,
                "us": round(us_fso, 3), "bf16_us": round(us_bf16, 3),
                "vs_bf16": round(us_bf16 / us_fso, 3),
                "tflops": round(tf, 2), "mfu_pct": round(mfu_s, 2),
                "mfu_live_pct": round(mfu_l, 2) if mfu_l is not None else None,
                "w_gbps": round(gbps, 1), "mbu_pct": round(100.0 * gbps / PEAK_DRAM_GBPS, 2),
                "cos": round(cos, 6), "rel_l2": round(rel_l2, 5), "sm_mhz": clk,
            }
            records.append(rec)
            emit(rec, fh)
            print(f"    M={M:4d}: {us_fso:6.2f} us (bf16 {us_bf16:6.2f} us, {us_bf16/us_fso:4.2f}x) | {tf:5.1f} TF ({mfu_s:4.1f}%/{fmt_live_mfu(mfu_l, clk)}) | {gbps:5.0f} GB/s | cos={cos:.5f}", flush=True)
        del w_bf16_list, w_fso_list
        torch.cuda.empty_cache()
    return records


def bench_attn_suite(fso, dev: torch.device, tag: str, quick: bool, fh) -> List[Dict[str, Any]]:
    attn = fso.attention
    records: List[Dict[str, Any]] = []
    Hq, Hkv, D, PS = ATTN_HQ_TP2, ATTN_HKV_TP2, ATTN_D, ATTN_PAGE_SIZE
    scale = 1.0 / math.sqrt(D)
    print(f"\n=== [Suite 3] Qwen3.5-35B-A3B Full-Attention TP=2 (H_q={Hq}, H_kv={Hkv}, D={D}, PS={PS}, 10 layers) [{tag}] ===", flush=True)

    # 3A: Contiguous causal prefill (Cold-L2 KV rotated)
    ss = [1024, 2048, 4096, 8192] if quick else ATTN_PREFILL_S
    print("  --- 3A. Prefill Contiguous Causal (B=1) ---", flush=True)
    for S in ss:
        torch.manual_seed(S + D)
        q = torch.randn(1, S, Hq, D, device=dev, dtype=torch.bfloat16) * 0.5
        k = torch.randn(1, S, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5
        v = torch.randn(1, S, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5
        qf, qs = attn.pre_quantize_q(q)
        kf0, ks0 = attn.pre_quantize_k(k)
        vf0, vs0 = attn.pre_quantize_v(v)
        out = attn.mxfp8_fwd(qf, qs, kf0, ks0, vf0, vs0, softmax_scale=scale, causal=True)
        q_r = q.transpose(1, 2)
        k_r = k.transpose(1, 2).repeat_interleave(Hq // Hkv, dim=1)
        v_r = v.transpose(1, 2).repeat_interleave(Hq // Hkv, dim=1)
        ref = F.scaled_dot_product_attention(q_r, k_r, v_r, is_causal=True, scale=scale).transpose(1, 2)
        torch.cuda.synchronize()
        assert bool(torch.isfinite(out).all().item()), f"attn_pf_d256_S{S}: non-finite output!"
        cos, rel_l2 = metrics_vs_ref(out, ref)
        assert cos > 0.995, f"attn_pf_d256_S{S}: low cosine {cos:.5f}"

        qkv_bytes = qf.nbytes + qs.nbytes + kf0.nbytes + ks0.nbytes + vf0.nbytes + vs0.nbytes
        R = weight_copies(qkv_bytes, min_r=2, max_r=256)
        qkvs = [(qf, qs, kf0, ks0, vf0, vs0)] + [
            (qf.clone(), qs.clone(), kf0.clone(), ks0.clone(), vf0.clone(), vs0.clone()) for _ in range(R - 1)
        ]
        fns = [
            lambda qf_=a0, qs_=b0, kf=a, ks=b_, vf=c, vs=d_: attn.mxfp8_fwd(
                qf_, qs_, kf, ks, vf, vs, softmax_scale=scale, causal=True,
            )
            for a0, b0, a, b_, c, d_ in qkvs
        ]
        us = time_graph_cold(fns, warmup=5, iters=25 if S <= 4096 else 10, repeats=3)
        clk = query_sm_clock_mhz()
        us_sdpa = time_graph_cold([lambda: F.scaled_dot_product_attention(q_r, k_r, v_r, is_causal=True, scale=scale)], warmup=5, iters=25 if S <= 4096 else 10, repeats=3)
        flops = 2.0 * Hq * S * S * D
        tf = flops / (us * 1e-6) / 1e12
        mfu_s = 100.0 * tf / PEAK_FP8_TFLOPS
        mfu_l = live_mfu_pct(tf, clk)
        rec = {
            "suite": "attn_prefill_tp2", "tag": tag, "name": f"attn_pf_d256_S{S}",
            "S": S, "R": R, "us": round(us, 3), "sdpa_us": round(us_sdpa, 3),
            "vs_sdpa": round(us_sdpa / us, 3),
            "tflops": round(tf, 2), "mfu_pct": round(mfu_s, 2),
            "mfu_live_pct": round(mfu_l, 2) if mfu_l is not None else None,
            "cos": round(cos, 6), "rel_l2": round(rel_l2, 5), "sm_mhz": clk,
        }
        records.append(rec)
        emit(rec, fh)
        print(f"    S={S:4d} (R={R:3d}): {us:7.2f} us (sdpa {us_sdpa:7.2f} us, {us_sdpa/us:4.2f}x) | {tf:5.1f} TF ({mfu_s:4.1f}%/{fmt_live_mfu(mfu_l, clk)}) | cos={cos:.5f}", flush=True)
        del qkvs, q, k, v, q_r, k_r, v_r
        torch.cuda.empty_cache()

    # 3B: Paged Prefill / Extend (ragged, page_size=32)
    print("  --- 3B. Paged Prefill / Extend Causal (page_size=32) ---", flush=True)
    for label, B, Sq, kv_hist in ATTN_PAGED_PREFILL_CASES:
        torch.manual_seed(B * 101 + Sq + kv_hist)
        kv_len = kv_hist + Sq
        pages_per_req = (kv_len + PS - 1) // PS
        s_pad = pages_per_req * PS
        q_cat = torch.randn(B * Sq, Hq, D, device=dev, dtype=torch.bfloat16) * 0.5
        qf, qs = attn.quantize_q_ragged(q_cat, Hq)
        k_list = [torch.randn(kv_len, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5 for _ in range(B)]
        v_list = [torch.randn(kv_len, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5 for _ in range(B)]

        padded_k, padded_v = [], []
        for kb, vb in zip(k_list, v_list):
            if s_pad > kv_len:
                kb = torch.cat([kb, torch.zeros(s_pad - kv_len, Hkv, D, dtype=kb.dtype, device=dev)], dim=0)
                vb = torch.cat([vb, torch.zeros(s_pad - kv_len, Hkv, D, dtype=vb.dtype, device=dev)], dim=0)
            padded_k.append(kb.reshape(1, s_pad, Hkv, D))
            padded_v.append(vb.reshape(1, s_pad, Hkv, D))
        all_k = torch.cat([kf.reshape(-1, Hkv, D) for kf in padded_k], dim=0)
        all_v = torch.cat([vf.reshape(-1, Hkv, D) for vf in padded_v], dim=0)
        k_cs = attn.compute_k_chan_scale(all_k)
        v_cs = attn.compute_v_chan_scale(all_v)
        k_caches, v_caches = [], []
        for kf, vf in zip(padded_k, padded_v):
            kq, _, vq, _ = attn.quantize_kv_to_paged(kf, vf, PS, k_chan_scale=k_cs, v_chan_scale=v_cs)
            k_caches.append(kq.squeeze(0))
            v_caches.append(vq.squeeze(0))
        kp0 = torch.cat(k_caches, dim=0).contiguous()
        vp0 = torch.cat(v_caches, dim=0).contiguous()
        qo_indptr = torch.arange(0, B + 1, device=dev, dtype=torch.int32) * Sq
        kv_indptr = torch.arange(0, B + 1, device=dev, dtype=torch.int32) * pages_per_req
        kv_indices = torch.arange(0, kp0.size(0), device=dev, dtype=torch.int32)
        last_len = kv_len - (pages_per_req - 1) * PS
        kv_last = torch.full((B,), last_len, device=dev, dtype=torch.int32)

        plan_pp = attn.plan_paged_prefill(qo_indptr_cpu=qo_indptr.detach().cpu(), num_q_heads=Hq, device=dev)
        out = plan_pp.run(
            qf, qs, kp0, k_cs, vp0, v_cs,
            qo_indptr, kv_indices, kv_indptr, kv_last,
            softmax_scale=scale, causal=True,
        )
        q0 = q_cat[:Sq].unsqueeze(0).transpose(1, 2)
        k0 = k_list[0].unsqueeze(0).transpose(1, 2).repeat_interleave(Hq // Hkv, dim=1)
        v0 = v_list[0].unsqueeze(0).transpose(1, 2).repeat_interleave(Hq // Hkv, dim=1)
        qi = torch.arange(Sq, device=dev)[:, None] + kv_hist
        ki = torch.arange(kv_len, device=dev)[None, :]
        ref0 = F.scaled_dot_product_attention(q0, k0, v0, attn_mask=(ki <= qi), scale=scale).transpose(1, 2)[0]
        torch.cuda.synchronize()
        assert bool(torch.isfinite(out).all().item()), f"{label}: non-finite output!"
        cos, rel_l2 = metrics_vs_ref(out[:Sq], ref0)
        assert cos > 0.995, f"{label}: low cosine {cos:.5f}"

        kv_bytes = qf.nbytes + qs.nbytes + kp0.nbytes + vp0.nbytes + k_cs.nbytes + v_cs.nbytes
        R = weight_copies(kv_bytes, min_r=2, max_r=128)
        pools = [(qf, qs, kp0, vp0)] + [
            (qf.clone(), qs.clone(), kp0.clone(), vp0.clone()) for _ in range(R - 1)
        ]
        fns = [
            lambda qf_=qf_, qs_=qs_, kp=kp, vp=vp: plan_pp.run(
                qf_, qs_, kp, k_cs, vp, v_cs,
                qo_indptr, kv_indices, kv_indptr, kv_last,
                softmax_scale=scale, causal=True,
            )
            for qf_, qs_, kp, vp in pools
        ]
        us = time_graph_cold(fns, warmup=5, iters=25, repeats=3)
        clk = query_sm_clock_mhz()
        flops = 4.0 * B * Hq * Sq * (kv_hist + 0.5 * Sq) * D
        tf = flops / (us * 1e-6) / 1e12
        mfu_s = 100.0 * tf / PEAK_FP8_TFLOPS
        mfu_l = live_mfu_pct(tf, clk)
        rec = {
            "suite": "attn_paged_prefill_tp2", "tag": tag, "name": label,
            "B": B, "Sq": Sq, "kv_len": kv_len, "R": R, "us": round(us, 3),
            "tflops": round(tf, 2), "mfu_pct": round(mfu_s, 2),
            "mfu_live_pct": round(mfu_l, 2) if mfu_l is not None else None,
            "cos": round(cos, 6), "rel_l2": round(rel_l2, 5), "sm_mhz": clk,
        }
        records.append(rec)
        emit(rec, fh)
        print(f"    {label:20s} (R={R:2d}): {us:7.2f} us | {tf:5.1f} TF ({mfu_s:4.1f}%/{fmt_live_mfu(mfu_l, clk)}) | cos={cos:.5f}", flush=True)
        del pools, k_list, v_list, padded_k, padded_v, all_k, all_v
        torch.cuda.empty_cache()

    # 3C: Paged Decode (S_q=1, cold KV cache rotated >= 2*L2)
    dec_cases = [(1, 4096), (8, 4096), (32, 4096), (64, 4096), (64, 8192)] if quick else ATTN_DECODE_CASES
    print("  --- 3C. Paged Decode (S_q=1, page_size=32, Cold KV) ---", flush=True)
    for B, kv_len in dec_cases:
        torch.manual_seed(B * 37 + kv_len)
        num_pages = (kv_len + PS - 1) // PS
        q_b = torch.randn(B, Hq, D, device=dev, dtype=torch.bfloat16) * 0.5
        k_b = torch.randn(B, num_pages * PS, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5
        v_b = torch.randn(B, num_pages * PS, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5

        k_cache, kcs0, v_cache, vcs0 = attn.quantize_kv_to_paged(k_b, v_b, PS)
        kp0 = k_cache.reshape(B * num_pages, PS, Hkv, D).contiguous()
        vp0 = v_cache.reshape(B * num_pages, D, Hkv, PS).contiguous()
        qf, qs = attn.quantize_q_grouped(q_b, Hkv)
        block_table = torch.arange(B * num_pages, device=dev, dtype=torch.int32).view(B, num_pages).contiguous()
        seq_lens = torch.full((B,), kv_len, device=dev, dtype=torch.int32)

        plan_dec = attn.plan_decode_paged(B=B, H_q=Hq, H_kv=Hkv, D=D, max_blocks=num_pages, device=dev)
        out = plan_dec.run(qf, qs, kp0, kcs0, vp0, vcs0, block_table, seq_lens, softmax_scale=scale)
        q_r = q_b.unsqueeze(2)
        k_r = k_b[:, :kv_len].transpose(1, 2).repeat_interleave(Hq // Hkv, dim=1)
        v_r = v_b[:, :kv_len].transpose(1, 2).repeat_interleave(Hq // Hkv, dim=1)
        ref = F.scaled_dot_product_attention(q_r, k_r, v_r, scale=scale).squeeze(2)
        torch.cuda.synchronize()
        cos, rel_l2 = metrics_vs_ref(out, ref)
        del k_b, v_b, k_cache, v_cache, q_b, q_r, k_r, v_r
        torch.cuda.empty_cache()

        kv_bytes = kp0.nbytes + vp0.nbytes + kcs0.nbytes + vcs0.nbytes
        R = weight_copies(kv_bytes, min_r=2, max_r=512)
        pools = [(kp0, kcs0, vp0, vcs0)] + [(kp0.clone(), kcs0.clone(), vp0.clone(), vcs0.clone()) for _ in range(R - 1)]
        fns = [
            lambda kp=kp, ksc=ksc, vp=vp, vsc=vsc: plan_dec.run(
                qf, qs, kp, ksc, vp, vsc, block_table, seq_lens, softmax_scale=scale,
            )
            for kp, ksc, vp, vsc in pools
        ]
        us = time_graph_cold(fns, warmup=6, iters=30, repeats=3)
        gbps = kv_bytes / (us * 1e-6) / 1e9
        rec = {
            "suite": "attn_decode_tp2", "tag": tag, "name": f"attn_dec_d256_B{B}_KV{kv_len}",
            "B": B, "kv_len": kv_len, "R": R, "us": round(us, 3),
            "kv_gbps": round(gbps, 1), "mbu_pct": round(100.0 * gbps / PEAK_DRAM_GBPS, 2),
            "cos": round(cos, 6), "rel_l2": round(rel_l2, 5),
        }
        records.append(rec)
        emit(rec, fh)
        print(f"    B={B:2d} KV={kv_len:5d} (R={R:2d}): {us:6.2f} us | {gbps:6.0f} GB/s ({100*gbps/PEAK_DRAM_GBPS:4.1f}% MBU) | cos={cos:.5f}", flush=True)
        del pools
        torch.cuda.empty_cache()
    return records


def _two_gpu_worker(rank: int, world_size: int, tag: str, out_q) -> None:
    import fish_scales_ops as fso

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29577")
    torch.distributed.init_process_group("gloo", rank=rank, world_size=world_size)

    # Identical seeded full 256-expert weights on CPU, each rank slices its 128 local experts
    g_cpu = torch.Generator(device="cpu").manual_seed(2026)
    w13_full = (torch.randn(E_TOTAL, 2 * MOE_INTER, HIDDEN, generator=g_cpu, dtype=torch.bfloat16) / math.sqrt(HIDDEN))
    w2_full = (torch.randn(E_TOTAL, HIDDEN, MOE_INTER, generator=g_cpu, dtype=torch.bfloat16) / math.sqrt(MOE_INTER))

    lo, hi = rank * E_LOCAL, (rank + 1) * E_LOCAL
    w13_loc = w13_full[lo:hi].to(dev)
    w2_loc = w2_full[lo:hi].to(dev)
    ex_loc = fso.moe.prepare_experts(w13_loc, w2_loc, format="mxfp8")

    results = {}
    for M in (1, 4, 8, 16, 32, 64, 256, 1024, 2048):
        g_in = torch.Generator(device="cpu").manual_seed(1000 + M)
        x = (torch.randn(M, HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.5).to(dev)
        ids_g = torch.rand(M, E_TOTAL, generator=g_in).topk(TOPK, dim=1).indices.to(torch.int32).to(dev)
        wts = torch.softmax(torch.randn(M, TOPK, generator=g_in), dim=1).to(torch.float32).to(dev)
        # Local remap: [lo, hi) -> [0, E_LOCAL), else -1
        ids_loc = torch.where((ids_g >= lo) & (ids_g < hi), ids_g - lo, torch.full_like(ids_g, -1)).contiguous()

        y_part = fso.moe.layer(x, ex_loc, ids_loc, wts)
        torch.cuda.synchronize()

        # Verify EP=2 sum (rank0 + rank1) against full E=256 single-GPU reference for M <= 64
        cos_ep2 = None
        if M <= 64:
            y_cpu = y_part.float().cpu()
            torch.distributed.all_reduce(y_cpu, op=torch.distributed.ReduceOp.SUM)
            if rank == 0:
                ref_full = bf16_moe_ref(x, w13_full.to(dev), w2_full.to(dev), ids_g, wts)
                cos_ep2, _ = metrics_vs_ref(y_cpu.to(dev), ref_full)

        # Time concurrent 2-GPU per-rank cold-L2 CUDA graph replay (sync barrier before timing!)
        active = int((torch.bincount(ids_loc[ids_loc >= 0], minlength=E_LOCAL) > 0).sum().item()) if (ids_loc >= 0).any() else 1
        bpe = int((2 * MOE_INTER * HIDDEN + HIDDEN * MOE_INTER) * (1.0 + 1.0 / 32.0))
        R = weight_copies(active * bpe, min_r=2, max_r=12)
        pool = [ex_loc] + [fso.moe.prepare_experts(w13_loc, w2_loc, format="mxfp8") for _ in range(R - 1)]
        fns = [lambda ex=ex: fso.moe.layer(x, ex, ids_loc, wts) for ex in pool]
        torch.distributed.barrier()
        us = time_graph_cold(fns, warmup=5, iters=30 if M <= 256 else 12, repeats=3)
        torch.distributed.barrier()
        results[M] = {"us": round(us, 3), "active": active, "R": R, "cos_ep2_vs_full256": round(cos_ep2, 6) if cos_ep2 is not None else None}
        del pool
        torch.cuda.empty_cache()

    out_q.put((rank, results))
    torch.distributed.destroy_process_group()


def run_two_gpu(tag: str) -> int:
    import torch.multiprocessing as mp
    n_gpu = torch.cuda.device_count()
    if n_gpu < 2:
        print(f"ERROR: --two-gpu requires >=2 visible GPUs, found {n_gpu}", flush=True)
        return 1
    print(f"\n=== [Suite 4] Live 2x RTX 5090 Concurrent EP=2 Verification & Timing ({n_gpu} GPUs visible) [{tag}] ===", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_two_gpu_worker, args=(r, 2, tag, q)) for r in range(2)]
    for p in procs:
        p.start()
    got = {}
    for _ in range(2):
        r, res = q.get(timeout=300)
        got[r] = res
    for p in procs:
        p.join()
        if p.exitcode != 0:
            print(f"ERROR: worker exitcode={p.exitcode}")
            return p.exitcode
    print(f"  {'M':>5s} | {'Rank0 us':>9s} | {'Rank1 us':>9s} | {'Max(Step)':>9s} | {'EP2 Sum cos vs Full256':>22s}", flush=True)
    for M in (1, 4, 8, 16, 32, 64, 256, 1024, 2048):
        r0, r1 = got[0][M], got[1][M]
        step_us = max(r0["us"], r1["us"])
        cs = f"{r0['cos_ep2_vs_full256']:.6f}" if r0["cos_ep2_vs_full256"] is not None else "n/a"
        print(f"  {M:5d} | {r0['us']:9.2f} | {r1['us']:9.2f} | {step_us:9.2f} | {cs:>22s}", flush=True)
    return 0


def print_diff(base_path: str, cand_path: str) -> int:
    def load(p: str) -> Dict[str, Dict[str, Any]]:
        d = {}
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                d[f"{r['suite']}::{r['name']}"] = r
        return d

    base = load(base_path)
    cand = load(cand_path)
    suites = [
        ("moe_ep2_uniform", "MoE EP=2 Uniform (E_local=128/256)"),
        ("moe_ep2_skew", "MoE EP=2 Zipf Skewed (s=0.386, Issue #8)"),
        ("moe_ep2_padded", "MoE EP=2 Padded Buckets (Issue #8)"),
        ("moe_ep2_block", "Whole MoE Block (Routed EP=2 + Shared Overlap)"),
        ("dense_tp2", "Dense TP=2 Projections (Qwen3.5-35B-A3B)"),
        ("attn_prefill_tp2", "Full-Attention TP=2 Prefill (H=8/1, D=256)"),
        ("attn_paged_prefill_tp2", "Full-Attention TP=2 Paged Prefill (D=256)"),
        ("attn_decode_tp2", "Full-Attention TP=2 Paged Decode (D=256)"),
    ]
    print(f"# Qwen3.5-35B-A3B (2x RTX 5090, TP=2/EP=2): `{cand_path}` vs `{base_path}`\n")
    for s_key, title in suites:
        keys = [k for k in cand if k.startswith(s_key + "::") and k in base]
        if not keys:
            continue
        print(f"## {title}")
        print("| Case | 0.3.0 µs | v2 µs | Speedup | v2 TF / GB/s | v2 cos |")
        print("|---|---:|---:|---:|---:|---:|")
        ratios = []
        for k in keys:
            b, c = base[k], cand[k]
            bu, cu = b.get("us"), c.get("us")
            if bu is None or cu is None:
                continue
            sp = bu / cu
            ratios.append(sp)
            perf = ""
            if "tflops" in c and c["tflops"] and c["tflops"] >= 20:
                ml = c.get("mfu_live_pct")
                live_s = f"/{ml:.1f}%@{c.get('sm_mhz', '?')}MHz" if ml is not None else ""
                perf = f"{c['tflops']:.1f} TF ({c.get('mfu_pct', 0):.1f}%{live_s})"
            elif "w_gbps" in c and c["w_gbps"]:
                perf = f"{c['w_gbps']:.0f} GB/s ({c.get('mbu_pct', 0):.1f}%)"
            elif "kv_gbps" in c and c["kv_gbps"]:
                perf = f"{c['kv_gbps']:.0f} GB/s ({c.get('mbu_pct', 0):.1f}%)"
            elif "tflops" in c and c["tflops"]:
                perf = f"{c['tflops']:.1f} TF"
            cos_s = f"{c['cos']:.5f}" if c.get("cos") is not None else "—"
            mark = " **" if sp >= 1.05 else (" (!)" if sp < 0.97 else "")
            endm = "**" if sp >= 1.05 else ""
            print(f"| `{c['name']}` | {bu:.2f} | {cu:.2f} |{mark}{sp:.2f}x{endm} | {perf} | {cos_s} |")
        if ratios:
            gm = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
            print(f"\n**Geomean speedup ({title})**: **{gm:.3f}x** (min {min(ratios):.2f}x, max {max(ratios):.2f}x)\n")

    # 40-Layer Qwen3.5-35B-A3B TP=2/EP=2 Step-Time Compute Rollup
    print("## 40-Layer Qwen3.5-35B-A3B Compute Step Rollup (per RTX 5090 rank, excl. P2P AllReduce & GDN recurrence)")
    print("| Regime | M | 0.3.0 ms/step | v2 ms/step | Speedup | Breakdown (v2: MoE40 / Dense40 / Attn10) |")
    print("|---|---:|---:|---:|---:|---|")

    def get_us(d, suite, name):
        r = d.get(f"{suite}::{name}")
        return r["us"] if r and "us" in r else None

    for M in (1, 4, 8, 16, 32, 64):
        b_moe = get_us(base, "moe_ep2_uniform", f"moe_ep2_M{M}")
        c_moe = get_us(cand, "moe_ep2_uniform", f"moe_ep2_M{M}")
        b_att = get_us(base, "attn_decode_tp2", f"attn_dec_d256_B{M}_KV4096")
        c_att = get_us(cand, "attn_decode_tp2", f"attn_dec_d256_B{M}_KV4096")
        b_den = c_den = 0.0
        ok_d = True
        for role, _, _, nl in DENSE_SHAPES_TP2:
            bu = get_us(base, "dense_tp2", f"{role}_M{M}")
            cu = get_us(cand, "dense_tp2", f"{role}_M{M}")
            if bu is None or cu is None:
                ok_d = False; break
            b_den += nl * bu; c_den += nl * cu
        if b_moe is not None and c_moe is not None and ok_d:
            b_tot = (NUM_LAYERS * b_moe + b_den + (NUM_FULL_ATTN_LAYERS * b_att if b_att else 0.0)) / 1000.0
            c_tot = (NUM_LAYERS * c_moe + c_den + (NUM_FULL_ATTN_LAYERS * c_att if c_att else 0.0)) / 1000.0
            att_ms = (NUM_FULL_ATTN_LAYERS * c_att / 1000.0) if c_att else 0.0
            print(f"| Decode (KV=4096) | {M:4d} | {b_tot:.3f} | {c_tot:.3f} | **{b_tot/c_tot:.3f}x** | {NUM_LAYERS*c_moe/1000:.2f} / {c_den/1000:.2f} / {att_ms:.2f} ms |")

    for M in (1024, 2048, 4096):
        b_moe = get_us(base, "moe_ep2_uniform", f"moe_ep2_M{M}")
        c_moe = get_us(cand, "moe_ep2_uniform", f"moe_ep2_M{M}")
        b_att = get_us(base, "attn_prefill_tp2", f"attn_pf_d256_S{M}")
        c_att = get_us(cand, "attn_prefill_tp2", f"attn_pf_d256_S{M}")
        b_den = c_den = 0.0
        ok_d = True
        for role, _, _, nl in DENSE_SHAPES_TP2:
            bu = get_us(base, "dense_tp2", f"{role}_M{M}")
            cu = get_us(cand, "dense_tp2", f"{role}_M{M}")
            if bu is None or cu is None:
                ok_d = False; break
            b_den += nl * bu; c_den += nl * cu
        if b_moe is not None and c_moe is not None and ok_d:
            b_tot = (NUM_LAYERS * b_moe + b_den + (NUM_FULL_ATTN_LAYERS * b_att if b_att else 0.0)) / 1000.0
            c_tot = (NUM_LAYERS * c_moe + c_den + (NUM_FULL_ATTN_LAYERS * c_att if c_att else 0.0)) / 1000.0
            att_ms = (NUM_FULL_ATTN_LAYERS * c_att / 1000.0) if c_att else 0.0
            print(f"| Prefill (B=1) | {M:4d} | {b_tot:.3f} | {c_tot:.3f} | **{b_tot/c_tot:.3f}x** | {NUM_LAYERS*c_moe/1000:.2f} / {c_den/1000:.2f} / {att_ms:.2f} ms |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen3.5-35B-A3B 2x RTX 5090 (TP=2/EP=2) Business Benchmark")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--out", default=None, help="Output JSONL path")
    ap.add_argument("--suites", default="moe,dense,attn", help="Comma-separated: moe,dense,attn")
    ap.add_argument("--quick", action="store_true", help="Run compact subset of M grid")
    ap.add_argument("--two-gpu", action="store_true", help="Run live 2-GPU EP=2 concurrent verification")
    ap.add_argument("--diff", nargs=2, metavar=("BASE_JSONL", "CAND_JSONL"), help="Compare two JSONL files")
    args = ap.parse_args()

    if args.diff:
        return print_diff(args.diff[0], args.diff[1])
    if args.two_gpu:
        return run_two_gpu(args.tag)

    import fish_scales_ops as fso

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"Device: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, L2={props.L2_cache_size//(1<<20)} MiB)", flush=True)
    print(f"fso version: {getattr(fso, '__version__', '?')} | tag={args.tag} | SM clock={query_sm_clock_mhz()} MHz", flush=True)

    fh = None
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        fh = open(args.out, "w")

    selected = set(s.strip() for s in args.suites.split(",") if s.strip())
    t0 = time.time()
    try:
        if "moe" in selected:
            bench_moe_suite(fso, dev, args.tag, args.quick, fh)
        if "dense" in selected:
            bench_dense_suite(fso, dev, args.tag, args.quick, fh)
        if "attn" in selected:
            bench_attn_suite(fso, dev, args.tag, args.quick, fh)
    finally:
        if fh is not None:
            fh.close()
    print(f"\nDone in {time.time() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
