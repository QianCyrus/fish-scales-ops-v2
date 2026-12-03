#!/usr/bin/env python3
"""Cold-start benchmark for fish-scales-ops on H200 (sm_90): 0.3.0 JIT vs fish-scales-ops V2 AOT.

Measures two cold-start scenarios (Stage 2 Plan §8.3):
  1. Single-shape first call in a fresh Python subprocess (cold disk JIT cache for 0.3.0
     via FSO_JIT_CACHE_DIR=<fresh tmpdir>, measuring time from op entry to first result).
  2. Full serving bucket warmup + CUDA graph capture time across representative dense
     and MoE shapes (Qwen3-4B dense projections + Qwen3.5-35B-A3B MoE buckets).

Usage:
  python3 tools/cold_start_bench.py --fso-path ~/fish-scales-ops/python --label fso_0.3.0 --out /tmp/cold_030.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time


SINGLE_SHAPES = [
    ("dense_wo_m1", "dense", {"M": 1, "N": 2560, "K": 4096}),
    ("dense_wo_m16", "dense", {"M": 16, "N": 2560, "K": 4096}),
    ("dense_wo_m128", "dense", {"M": 128, "N": 2560, "K": 4096}),
    ("dense_wo_m2048", "dense", {"M": 2048, "N": 2560, "K": 4096}),
    ("dense_conv_out_m117", "dense", {"M": 117, "N": 1280, "K": 7680}),
    ("dense_fc1_gelu_m364", "dense_epi", {"M": 364, "N": 5120, "K": 1280}),
    ("moe_35a3_m1", "moe", {"M": 1, "E": 256, "topk": 8, "H": 2048, "I": 512}),
    ("moe_35a3_m64", "moe", {"M": 64, "E": 256, "topk": 8, "H": 2048, "I": 512}),
    ("moe_35a3_m1024", "moe", {"M": 1024, "E": 256, "topk": 8, "H": 2048, "I": 512}),
]

SERVING_DENSE_SHAPES = [
    ("wqkv", 6144, 2560),
    ("wo", 2560, 4096),
    ("gate_up", 19456, 2560),
    ("down", 2560, 9728),
]
SERVING_MS = [1, 2, 4, 8, 16, 32, 64, 96, 128, 256, 512, 1024]


def _worker_single(kind: str, cfg: dict) -> dict:
    import torch
    import fish_scales_ops as fso

    torch.cuda.synchronize()
    t_prep0 = time.perf_counter()
    if kind in ("dense", "dense_epi"):
        M, N, K = cfg["M"], cfg["N"], cfg["K"]
        torch.manual_seed(0)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / (K ** 0.5)
        dw = fso.dense.prepare_weight(w, format="bsfp8")
        bias = torch.randn(N, dtype=torch.bfloat16, device="cuda") * 0.1 if kind == "dense_epi" else None
        act = "gelu_erf" if kind == "dense_epi" else None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = fso.dense.linear(x, dw, bias=bias, activation=act)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        t2 = time.perf_counter()
        y2 = fso.dense.linear(x, dw, bias=bias, activation=act)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        assert torch.equal(y, y2)
    elif kind == "moe":
        M, E, topk, H, I = cfg["M"], cfg["E"], cfg["topk"], cfg["H"], cfg["I"]
        torch.manual_seed(0)
        w13, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(
            torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device="cuda") * 0.02
        )
        w2, sw2 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(
            torch.randn(E, H, I, dtype=torch.bfloat16, device="cuda") * 0.02
        )
        exp = fso.moe.prepare_experts(w13, w2, format="bsfp8", sw13=sw13, sw2=sw2)
        h = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.5
        ids = torch.rand(M, E, device="cuda").topk(topk, dim=1).indices.to(torch.int32).contiguous()
        wts = torch.softmax(torch.rand(M, topk, device="cuda"), dim=1).float().contiguous()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = fso.moe.layer(h, exp, ids, wts)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        t2 = time.perf_counter()
        y2 = fso.moe.layer(h, exp, ids, wts)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        assert torch.equal(y, y2)
    else:
        raise ValueError(kind)

    return {
        "prep_ms": round((t0 - t_prep0) * 1000.0, 2),
        "first_call_ms": round((t1 - t0) * 1000.0, 2),
        "second_call_ms": round((t3 - t2) * 1000.0, 3),
    }


def _worker_serving_capture(domain: str) -> dict:
    import torch
    import fish_scales_ops as fso

    torch.cuda.synchronize()
    t_total0 = time.perf_counter()
    per_bucket: dict[str, dict[str, float]] = {}

    if domain == "dense":
        weights = {}
        for name, N, K in SERVING_DENSE_SHAPES:
            torch.manual_seed(N * 17 + K)
            w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / (K ** 0.5)
            weights[name] = (N, K, fso.dense.prepare_weight(w, format="bsfp8"))
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        s = torch.cuda.Stream()
        for M in SERVING_MS:
            xs = {name: torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5 for name, (_, K, _) in weights.items()}
            torch.cuda.synchronize()
            tw0 = time.perf_counter()
            for name, (_, _, dw) in weights.items():
                fso.dense.linear(xs[name], dw)
            torch.cuda.synchronize()
            tw1 = time.perf_counter()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                for name, (_, _, dw) in weights.items():
                    fso.dense.linear(xs[name], dw)
            g.replay()
            torch.cuda.synchronize()
            tc1 = time.perf_counter()
            per_bucket[str(M)] = {
                "warmup_ms": round((tw1 - tw0) * 1000.0, 2),
                "capture_and_replay_ms": round((tc1 - tw1) * 1000.0, 2),
            }
            del g, xs
        t_end = time.perf_counter()
    elif domain == "moe":
        E, topk, H, I = 256, 8, 2048, 512
        torch.manual_seed(0)
        w13, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(
            torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device="cuda") * 0.02
        )
        w2, sw2 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(
            torch.randn(E, H, I, dtype=torch.bfloat16, device="cuda") * 0.02
        )
        exp = fso.moe.prepare_experts(w13, w2, format="bsfp8", sw13=sw13, sw2=sw2)
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        s = torch.cuda.Stream()
        for M in SERVING_MS:
            h = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.5
            ids = torch.rand(M, E, device="cuda").topk(topk, dim=1).indices.to(torch.int32).contiguous()
            wts = torch.softmax(torch.rand(M, topk, device="cuda"), dim=1).float().contiguous()
            torch.cuda.synchronize()
            tw0 = time.perf_counter()
            fso.moe.layer(h, exp, ids, wts)
            torch.cuda.synchronize()
            tw1 = time.perf_counter()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                fso.moe.layer(h, exp, ids, wts)
            g.replay()
            torch.cuda.synchronize()
            tc1 = time.perf_counter()
            per_bucket[str(M)] = {
                "warmup_ms": round((tw1 - tw0) * 1000.0, 2),
                "capture_and_replay_ms": round((tc1 - tw1) * 1000.0, 2),
            }
            del g, h, ids, wts
        t_end = time.perf_counter()
    else:
        raise ValueError(domain)

    return {
        "domain": domain,
        "buckets": SERVING_MS,
        "prep_s": round(t_start - t_total0, 3),
        "warmup_plus_capture_s": round(t_end - t_start, 3),
        "per_bucket": per_bucket,
    }


def _run_child(fso_path: str, extra_args: list[str], cold_jit_cache: bool) -> dict:
    with tempfile.TemporaryDirectory(prefix="fso_cold_") as tmp:
        env = {k: v for k, v in os.environ.items() if not k.startswith("FSO_")}
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = fso_path + (os.pathsep + prev if prev else "")
        if cold_jit_cache:
            env["FSO_JIT_CACHE_DIR"] = tmp
        t_proc0 = time.perf_counter()
        r = subprocess.run(
            [sys.executable, os.path.abspath(__file__), *extra_args],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        t_proc1 = time.perf_counter()
        if r.returncode != 0:
            raise RuntimeError(f"child {extra_args} failed ({r.returncode}):\n{r.stderr[-2000:]}")
        for line in reversed(r.stdout.splitlines()):
            if line.startswith("RESULT "):
                d = json.loads(line[7:])
                d["process_wall_s"] = round(t_proc1 - t_proc0, 3)
                return d
        raise RuntimeError(f"child {extra_args} produced no RESULT:\n{r.stdout[-1000:]}\n{r.stderr[-1000:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fso-path", type=str)
    ap.add_argument("--label", type=str, default="fso")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--worker-single", nargs=2, metavar=("KIND", "JSON"))
    ap.add_argument("--worker-serving", type=str, choices=("dense", "moe"))
    ap.add_argument("--dense-only", action="store_true", help="Measure only dense shapes & dense serving capture")
    args = ap.parse_args()

    if args.worker_single:
        res = _worker_single(args.worker_single[0], json.loads(args.worker_single[1]))
        print("RESULT " + json.dumps(res), flush=True)
        return 0
    if args.worker_serving:
        res = _worker_serving_capture(args.worker_serving)
        print("RESULT " + json.dumps(res), flush=True)
        return 0

    assert args.fso_path and args.out, "--fso-path and --out required"
    fso_path = str(pathlib.Path(args.fso_path).resolve())
    report: dict = {
        "label": args.label,
        "fso_path": fso_path,
        "single_shapes_cold_jit": {},
        "serving_capture_cold_jit": {},
    }
    print(f"[cold_start] Measuring {args.label} ({fso_path})...")
    for name, kind, cfg in SINGLE_SHAPES:
        if args.dense_only and kind == "moe":
            continue
        r = _run_child(fso_path, ["--worker-single", kind, json.dumps(cfg)], cold_jit_cache=True)
        report["single_shapes_cold_jit"][name] = r
        print(f"  single {name:22s}: first={r['first_call_ms']:8.2f} ms  second={r['second_call_ms']:6.3f} ms  wall={r['process_wall_s']:.2f}s")

    domains = ("dense",) if args.dense_only else ("dense", "moe")
    for domain in domains:
        r = _run_child(fso_path, ["--worker-serving", domain], cold_jit_cache=True)
        report["serving_capture_cold_jit"][domain] = r
        print(f"  serving {domain:6s} ({len(SERVING_MS)} buckets): warmup+capture={r['warmup_plus_capture_s']:.2f}s  wall={r['process_wall_s']:.2f}s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[cold_start] Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
