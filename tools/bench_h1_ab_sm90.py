#!/usr/bin/env python3
"""Interleaved A/B micro-benchmark comparing Stage H1 kernels (v2 sm_90a vs 0.3.0) on H200.

Runs each worker in an isolated subprocess (alternating A -> B -> B -> A rounds)
so CUDA libraries and allocator states never collide, with L2 cache flush (>60 MiB H200 L2)
and CUDA event timing around CUDA-graph replay (eliminating Python launch overhead).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

WORKER_SCRIPT = r"""
import json
import sys
import torch
import fish_scales_ops as fso

dev = "cuda"
torch.manual_seed(7)
T = torch.ops.fish_scales_ops

# 128 MiB L2 flush buffer (> 60 MiB H200 L2)
l2_flush = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device=dev)

def bench_graph(fn, warmup=10, iters=60, reps_per_iter=8):
    # Warmup eagerly then capture graph of `reps_per_iter` back-to-back calls
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps_per_iter):
            fn()
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        l2_flush.zero_()
        start.record()
        g.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / reps_per_iter)  # us
    times.sort()
    return times[len(times) // 2]

results = {}

# 1. Dense quantize_1x128 & quantize_1x128_contract
for M, K in ((1, 4096), (16, 4096), (128, 4096), (1024, 4096), (4096, 4096), (128, 9216), (4096, 9216)):
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    reps = 16 if M <= 128 else 4
    results[f"q1x128_M{M}_K{K}"] = bench_graph(lambda: T.quantize_1x128(x, False), reps_per_iter=reps)
    results[f"q1x128c_M{M}_K{K}"] = bench_graph(lambda: T.quantize_1x128_contract(x), reps_per_iter=reps)

# 2. MoE sorted pipeline glue (Qwen3-30A3 / 35A3 representative dims: E=128/256, H=2048, INTER=768, topk=8)
for M, E, H, INTER, topk in (
    (1, 128, 2048, 768, 8),
    (16, 128, 2048, 768, 8),
    (128, 128, 2048, 768, 8),
    (1024, 128, 2048, 768, 8),
    (4096, 128, 2048, 768, 8),
    (1024, 256, 2048, 768, 8),
):
    reps = 16 if M <= 128 else 4
    logits = torch.randn(M, E, device=dev, dtype=torch.bfloat16)
    ids, w, _ = fso.compat.moe_topk_from_logits(logits, topk)
    se, fts, _ = fso.compat.moe_build_sorted(ids, E, 64)
    P_max = int(se.shape[0])
    x = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
    gu = torch.randn(P_max, 2 * INTER, device=dev, dtype=torch.bfloat16)
    dn = torch.randn(P_max, H, device=dev, dtype=torch.bfloat16)
    bias = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
    bs = torch.ones(M, device=dev, dtype=torch.float32)

    tag = f"M{M}_E{E}"
    results[f"topk_{tag}"] = bench_graph(lambda: fso.compat.moe_topk_from_logits(logits, topk), reps_per_iter=reps)
    results[f"sort_{tag}"] = bench_graph(lambda: fso.compat.moe_build_sorted(ids, E, 64), reps_per_iter=reps)
    results[f"sgather_{tag}"] = bench_graph(lambda: fso.compat.quantize_1x128_sorted_gather_sm90(x, fts, P_max, topk), reps_per_iter=reps)
    results[f"ssilu_{tag}"] = bench_graph(lambda: fso.compat.silu_chunk_mul_quantize_1x128_sorted_sm90(gu, fts), reps_per_iter=reps)
    results[f"combine_{tag}"] = bench_graph(lambda: fso.compat.moe_combine_sorted(dn, fts, w), reps_per_iter=reps)
    dn_3d = dn.view(1, P_max, H)
    results[f"combine_bias_{tag}"] = bench_graph(lambda: fso.compat.moe_combine(dn_3d, fts, w, bias=bias, bias_scale=bs), reps_per_iter=reps)

print("JSON_RESULT:" + json.dumps(results))
"""


def _run_once(py_path: Path) -> dict[str, float]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{py_path}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", WORKER_SCRIPT], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"Worker failed for {py_path}: rc={proc.returncode}")
    for line in proc.stdout.splitlines():
        if line.startswith("JSON_RESULT:"):
            return json.loads(line[len("JSON_RESULT:") :])
    raise RuntimeError(f"No JSON_RESULT from worker {py_path}:\n{proc.stdout}\n{proc.stderr}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fso-030-path", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=3, help="Number of interleaved A/B pairs (ABBA order)")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    v2_path = REPO_ROOT / "python"
    runs_030: list[dict[str, float]] = []
    runs_v2: list[dict[str, float]] = []

    for r in range(args.rounds):
        order = [("030", args.fso_030_path), ("v2", v2_path)] if (r % 2 == 0) else [("v2", v2_path), ("030", args.fso_030_path)]
        for tag, path in order:
            print(f"[round {r + 1}/{args.rounds}] running {tag} ...", flush=True)
            res = _run_once(path)
            (runs_030 if tag == "030" else runs_v2).append(res)

    keys = list(runs_030[0].keys())
    summary = {}
    print(f"\n{'Benchmark':30s} | {'0.3.0 (us)':>10s} | {'v2 (us)':>10s} | {'Speedup':>8s}")
    print("-" * 68)
    slower = []
    for k in keys:
        t0 = statistics.median(d[k] for d in runs_030)
        t1 = statistics.median(d[k] for d in runs_v2)
        sp = t0 / t1
        summary[k] = {"t030_us": round(t0, 3), "tv2_us": round(t1, 3), "speedup": round(sp, 4)}
        flag = "  <-- SLOWER" if sp < 0.95 else ""
        if sp < 0.95:
            slower.append((k, t0, t1, sp))
        print(f"{k:30s} | {t0:10.2f} | {t1:10.2f} | {sp:7.3f}x{flag}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nWrote {args.out_json}")

    geomean = 1.0
    for k in keys:
        geomean *= summary[k]["speedup"]
    geomean **= 1.0 / len(keys)
    print(f"\nGeo-mean speedup (v2 vs 0.3.0 across {len(keys)} H1 cells): {geomean:.3f}x")
    if slower:
        print(f"Cells below 0.95x ({len(slower)}):")
        for k, t0, t1, sp in slower:
            print(f"  {k}: 0.3.0={t0:.2f}us, v2={t1:.2f}us ({sp:.3f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
