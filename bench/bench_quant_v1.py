#!/usr/bin/env python3
"""Standalone quantization & MoE router microbenchmark using the exact V1 Cold-L2
CUDA-Graph protocol (same timing & rotation logic as bench_qwen3_4b_mlp.py).

Measures every FSO quantization / router op across Qwen3-4B, Qwen3-30B-A3B, and
Qwen3.5-35B-A3B shapes on H200 (sm_90), B300 (sm_103), and RTX 5090 (sm_120).

B300 Exclusive_Process safe: parent process never imports torch or initializes
a CUDA context; device metadata is queried via a short-lived ``--probe`` child
subprocess before running each cell in its own ``--worker`` subprocess.

Usage:
    PYTHONPATH=python python3 bench/bench_quant_v1.py --run --out quant.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time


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


def _weight_copies(active_bytes: int) -> int:
    import torch

    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    if os.environ.get("FSO_BENCH_WEIGHT_COPIES"):
        return max(1, int(os.environ["FSO_BENCH_WEIGHT_COPIES"]))
    mult = float(os.environ.get("FSO_BENCH_L2_MULT", "2"))
    return max(2, min(512, int(math.ceil(mult * l2 / max(int(active_bytes), 1)))))


def _time_fn_graph(fn, iters: int = 50, warmup: int = 15, repeats: int = 3) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn()

    samples = []
    for _ in range(repeats):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        samples.append(e0.elapsed_time(e1) / iters)
    return statistics.median(samples) * 1000.0  # us


# Exact Qwen3-4B / Qwen3-30A3 / Qwen3.5-35A3 shapes
def build_cases(sm_major: int) -> list[dict]:
    cases: list[dict] = []

    # 1. quantize_1x128_fp8 (activations: Qwen3-4B H=2560, I=9728; Qwen3-30A3/35A3 H=2048, K=4096)
    for m, k in [
        (1, 2560), (16, 2560), (64, 2560), (512, 2560), (4096, 2560), (8192, 2560),
        (64, 9728), (512, 9728), (4096, 9728), (4096, 4096), (16384, 4096),
    ]:
        cases.append({"op": "quantize_1x128_fp8", "M": m, "K": k})

    # 2. quantize_1x128_fp8_packed (Blackwell sm_100 / sm_120)
    if sm_major in (10, 12):
        for m, k in [
            (1, 2560), (16, 2560), (64, 2560), (512, 2560), (4096, 2560),
            (64, 9728), (4096, 9728), (4096, 4096), (16384, 4096),
        ]:
            cases.append({"op": "quantize_1x128_fp8_packed", "M": m, "K": k})

    # 3. quantize_128x128_fp8 (Qwen3-4B weights + large square)
    for n, k in [
        (6144, 2560), (2560, 4096), (19456, 2560), (2560, 9728),
        (4096, 4096), (16384, 4096),
    ]:
        cases.append({"op": "quantize_128x128_fp8", "M": n, "K": k})

    # 4. quantize_1x32_fp8 (Blackwell MXFP8 activations + weights)
    if sm_major in (10, 12):
        for m, k in [
            (1, 2560), (16, 2560), (64, 2560), (512, 2560), (4096, 2560), (8192, 2560),
            (64, 9728), (4096, 9728), (19456, 2560), (4096, 4096), (16384, 4096),
        ]:
            cases.append({"op": "quantize_1x32_fp8", "M": m, "K": k})

    # 5. silu_chunk_mul_quantize_1x32_fp8 (Blackwell Qwen3-4B MLP gate_up [M, 19456] + [M, 8192])
    if sm_major in (10, 12):
        for m, k2 in [
            (1, 19456), (16, 19456), (64, 19456), (512, 19456), (4096, 19456),
            (4096, 8192), (16384, 8192),
        ]:
            cases.append({"op": "silu_chunk_mul_quantize_1x32_fp8", "M": m, "K": k2})

    # 6. moe_topk_from_logits (standalone softmax + top-8 + renorm kernel on [M, E] logits)
    for e in (128, 256):
        for m in (1, 16, 64, 512, 4096):
            cases.append({"op": "moe_topk_from_logits", "M": m, "K": e, "topk": 8})

    # 7. moe_router_topk (full 2-launch router: hidden [M, 2048] x gate [E, 2048] -> top-8)
    for e in (128, 256):
        for m in (1, 16, 64, 512, 4096):
            cases.append({"op": "moe_router_topk", "M": m, "K": e, "H": 2048, "topk": 8})

    return cases


def bench_worker(case: dict) -> dict:
    import torch
    import fish_scales_ops as fso

    sm_major = torch.cuda.get_device_capability(0)[0]
    _clock_warm_spin()
    op = case["op"]
    M, K = int(case["M"]), int(case["K"])
    torch.manual_seed(M * 1009 + K * 17 + len(op))

    out = dict(case)
    out["fso_version"] = getattr(fso, "__version__", None)
    out["fso_file"] = os.path.dirname(os.path.abspath(fso.__file__))

    if op == "quantize_1x128_fp8":
        use_ue8m0 = sm_major >= 10
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        io_bytes = M * K * 2 + M * K + M * (K // 128) * (1 if use_ue8m0 else 4)
        R = _weight_copies(M * K * 2)
        xs = [x] + [x.clone() for _ in range(R - 1)]

        def fn():
            for t in xs:
                fso.compat.quantize_1x128_fp8(t, use_ue8m0=use_ue8m0)

    elif op == "quantize_1x128_fp8_packed":
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        io_bytes = M * K * 2 + M * K + M * (K // 128)
        R = _weight_copies(M * K * 2)
        xs = [x] + [x.clone() for _ in range(R - 1)]

        def fn():
            for t in xs:
                fso.compat.quantize_1x128_fp8_packed(t)

    elif op == "quantize_128x128_fp8":
        w = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") / (K ** 0.5)
        io_bytes = M * K * 2 + M * K + (M // 128) * (K // 128) * 4
        R = _weight_copies(M * K * 2)
        ws = [w] + [w.clone() for _ in range(R - 1)]

        def fn():
            for t in ws:
                fso.compat.quantize_128x128_fp8(t)

    elif op == "quantize_1x32_fp8":
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        io_bytes = M * K * 2 + M * K + M * (K // 32)
        R = _weight_copies(M * K * 2)
        xs = [x] + [x.clone() for _ in range(R - 1)]

        def fn():
            for t in xs:
                fso.compat.quantize_1x32_fp8(t)

    elif op == "silu_chunk_mul_quantize_1x32_fp8":
        gu = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        half = K // 2
        io_bytes = M * K * 2 + M * half + M * (half // 32)
        R = _weight_copies(M * K * 2)
        gs = [gu] + [gu.clone() for _ in range(R - 1)]

        def fn():
            for t in gs:
                fso.compat.silu_chunk_mul_quantize_1x32_fp8(t)

    elif op == "moe_topk_from_logits":
        topk = int(case.get("topk", 8))
        logits = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        io_bytes = M * K * 2 + M * topk * 8
        R = _weight_copies(max(M * K * 2, 1024))
        ls = [logits] + [logits.clone() for _ in range(R - 1)]

        def fn():
            for t in ls:
                fso.compat.moe_topk_from_logits(t, topk, renormalize=True)

    elif op == "moe_router_topk":
        topk = int(case.get("topk", 8))
        H = int(case.get("H", 2048))
        hidden = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.5
        router_w = torch.randn(K, H, dtype=torch.bfloat16, device="cuda") / (H ** 0.5)
        wbytes = K * H * 2
        # Input hidden [M, H] bf16 + gate weight [E, H] bf16 + intermediate logits [M, E] bf16 write+read (4*M*E) + outputs
        io_bytes = M * H * 2 + wbytes + 4 * M * K + M * topk * 8
        R = _weight_copies(wbytes)
        rws = [router_w] + [router_w.clone() for _ in range(R - 1)]

        def fn():
            for rw in rws:
                fso.compat.moe_router_topk(hidden, rw, topk, renormalize=True)

    else:
        raise ValueError(f"Unknown op: {op}")

    us = _time_fn_graph(fn) / R
    gbps = io_bytes / (us * 1e-6) / 1e9
    out["us"] = us
    out["gbps"] = gbps
    out["copies"] = R
    out["io_bytes"] = io_bytes
    return out


def _probe_device() -> dict:
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--probe"],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"device probe failed (rc={proc.returncode}): {(proc.stderr or '')[-500:]}")
    line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), None)
    if line is None:
        raise RuntimeError(f"device probe produced no JSON: {(proc.stderr or '')[-500:]}")
    return json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.probe:
        import torch
        import fish_scales_ops as fso

        cap = torch.cuda.get_device_capability(0)
        sys.stdout.write(json.dumps({
            "device": torch.cuda.get_device_name(0),
            "sm_major": int(cap[0]),
            "sm_minor": int(cap[1]),
            "fso_version": getattr(fso, "__version__", None),
            "fso_file": os.path.dirname(os.path.abspath(fso.__file__)),
        }) + "\n")
        sys.stdout.flush()
        return

    if args.worker:
        case = json.loads(sys.stdin.read())
        try:
            res = bench_worker(case)
        except Exception as e:
            res = dict(case, error=f"{type(e).__name__}: {str(e)[:200]}")
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()
        return

    if not args.run or not args.out:
        ap.error("--run --out <path> required")

    probe = _probe_device()
    sm_major, sm_minor = int(probe["sm_major"]), int(probe["sm_minor"])
    name = probe["device"]
    cases = build_cases(sm_major)
    print(f"# Device: {name} (sm_{sm_major}{sm_minor})  quant cases: {len(cases)}", flush=True)
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(json.dumps({
            "_device": name,
            "_sm": sm_major * 10 + sm_minor,
            "_fso_version": probe.get("fso_version"),
            "_fso_file": probe.get("fso_file"),
        }) + "\n")
        f.flush()
        for i, c in enumerate(cases):
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--worker"],
                input=json.dumps(c) + "\n",
                capture_output=True, text=True, timeout=300,
            )
            line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), "")
            if not line.startswith("{"):
                line = json.dumps(dict(c, error=(proc.stderr or f"rc={proc.returncode}")[-300:]))
            f.write(line + "\n")
            f.flush()
            r = json.loads(line)
            if "us" in r:
                status = f"us={r['us']:.2f}  gbps={r['gbps']:.1f}"
            else:
                status = f"ERR={r.get('error', '?')[:80]}"
            print(f"[{i+1}/{len(cases)}] {c['op']:<32} M={c['M']:5d} K={c['K']:5d}  {status}  (t={time.time()-t0:.0f}s)",
                  flush=True)


if __name__ == "__main__":
    main()
