#!/usr/bin/env python3
"""Standalone quantization & MoE router microbenchmark with Stage 0 Cold-L2 protocol.

Measures every FSO quantization / router op across Qwen3-4B, Qwen3-30B-A3B, and
Qwen3.5-35B-A3B shapes on H200 (sm_90), B300 (sm_103), and RTX 5090 (sm_120).

Key Stage 0 invariants:
  - EVERY rotation slot ``r in range(R)`` has distinct input buffer(s) AND
    distinct output buffer(s) (retaining ALL ``R`` output tensor references in
    ``outs_holder = [f() for f in fn_list]`` during CUDA Graph capture so
    PyTorch's caching allocator cannot reuse output memory across slots, verified
    via ``verify_distinct_output_ptrs``).
  - ``R`` is sized using ``unit_bytes = in_bytes + out_bytes`` so
    ``R * unit_bytes >= 3 * L2`` via ``compute_cold_rotations``.
  - Post-capture in-place mutation verification across all slots.
  - Same-session ``copy_floor_gbps``, empty-graph launch floor, and physical
    sanity enforcement (``gbps <= copy_floor_gbps`` whenever Cold-L2; any
    violation flags ``sanity_alarm=True``, ``valid_cold_l2=False``, and rejects
    the row from valid Cold-L2 reporting).
  - B300 Exclusive_Process safe: parent never imports torch or creates a CUDA context.

Usage:
    PYTHONPATH=python python3 bench/bench_quant_v1.py --run --out quant.jsonl
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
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
    verify_distinct_output_ptrs,
)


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


def _tensor_nbytes(obj) -> int:
    import torch

    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_nbytes(x) for x in obj)
    return 0


def _effective_iters(base_iters: int, rotations: int) -> int:
    if rotations <= 8:
        return max(10, int(base_iters))
    return max(4, min(int(base_iters), max(4, (int(base_iters) * 8) // rotations)))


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


def _compute_rotations(unit_bytes: int, full_copy_bytes: int, l2_bytes: int) -> int:
    import torch

    if os.environ.get("FSO_BENCH_WEIGHT_COPIES"):
        return max(1, int(os.environ["FSO_BENCH_WEIGHT_COPIES"]))
    target_mult = float(os.environ.get("FSO_BENCH_L2_MULT", "3.0"))
    free_bytes, _ = torch.cuda.mem_get_info()
    # Allow up to 1024 rotations for medium buffers so >=3x L2 is met on B300 (126.5 MiB L2),
    # while capping tiny KB-sized launch-bound buffers at 128 to keep graph capture fast.
    max_r = 1024 if unit_bytes >= 256 * 1024 else 128
    return compute_cold_rotations(
        unit_bytes,
        l2_bytes,
        target_mult=target_mult,
        max_r=max_r,
        full_copy_bytes=full_copy_bytes,
        vram_budget_bytes=int(free_bytes * 0.45),
        min_graph_calls=8,
    )


def _strip_none_tuple(res):
    if isinstance(res, tuple):
        return tuple(x for x in res if x is not None)
    return res


def bench_worker(case: dict) -> dict:
    import torch
    import fish_scales_ops as fso

    sm_major = torch.cuda.get_device_capability(0)[0]
    _clock_warm_spin()
    op = str(case["op"])
    M, K = int(case["M"]), int(case["K"])
    iters = int(case.get("iters", 50))
    repeats = int(case.get("repeats", 3))
    strict_sanity = bool(case.get("strict_sanity", False))
    torch.manual_seed(M * 1009 + K * 17 + len(op))

    spec = get_gpu_spec()
    l2_bytes = int(case.get("l2_bytes") or spec.l2_bytes)
    peak_dram_gbps = float(case.get("peak_dram_gbps") or spec.peak_dram_gbps)
    copy_floor_gbps = (
        float(case["copy_floor_gbps"])
        if case.get("copy_floor_gbps")
        else float(measure_copy_floor_gbps())
    )
    launch_floor = case.get("launch_floor")
    if not isinstance(launch_floor, dict):
        launch_floor = measure_empty_graph_launch_floor_us()

    out = dict(case)
    for k in ("copy_floor_gbps", "launch_floor", "l2_bytes", "peak_dram_gbps", "strict_sanity"):
        out.pop(k, None)
    out["fso_version"] = getattr(fso, "__version__", None)
    out["fso_file"] = os.path.dirname(os.path.abspath(fso.__file__))

    flops = 0.0
    if op == "quantize_1x128_fp8":
        use_ue8m0 = sm_major >= 10
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        in_bytes = int(M * K * 2)
        logical_out_bytes = int(M * K + M * (K // 128) * (1 if use_ue8m0 else 4))
        sample = fso.compat.quantize_1x128_fp8(x, use_ue8m0=use_ue8m0)
        actual_out_bytes = _tensor_nbytes(sample)
        del sample
        io_bytes = in_bytes + logical_out_bytes
        unit_bytes = in_bytes + min(logical_out_bytes, actual_out_bytes)
        R = _compute_rotations(unit_bytes, in_bytes + 3 * actual_out_bytes, l2_bytes)
        xs = [x] + [clone_preserve_layout(x) for _ in range(R - 1)]
        fn_list = [(lambda t=t: fso.compat.quantize_1x128_fp8(t, use_ue8m0=use_ue8m0)) for t in xs]

        def mutate_fn():
            for t in xs:
                t.mul_(-1.0)

    elif op == "quantize_1x128_fp8_packed":
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        in_bytes = int(M * K * 2)
        logical_out_bytes = int(M * K + M * (K // 128))
        sample = fso.compat.quantize_1x128_fp8_packed(x)
        actual_out_bytes = _tensor_nbytes(sample)
        del sample
        io_bytes = in_bytes + logical_out_bytes
        unit_bytes = in_bytes + min(logical_out_bytes, actual_out_bytes)
        R = _compute_rotations(unit_bytes, in_bytes + 3 * actual_out_bytes, l2_bytes)
        xs = [x] + [clone_preserve_layout(x) for _ in range(R - 1)]
        fn_list = [(lambda t=t: fso.compat.quantize_1x128_fp8_packed(t)) for t in xs]

        def mutate_fn():
            for t in xs:
                t.mul_(-1.0)

    elif op == "quantize_128x128_fp8":
        w = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") / (K ** 0.5)
        in_bytes = int(M * K * 2)
        logical_out_bytes = int(M * K + (M // 128) * (K // 128) * 4)
        sample = fso.compat.quantize_128x128_fp8(w)
        actual_out_bytes = _tensor_nbytes(sample)
        del sample
        io_bytes = in_bytes + logical_out_bytes
        unit_bytes = in_bytes + min(logical_out_bytes, actual_out_bytes)
        R = _compute_rotations(unit_bytes, in_bytes + 3 * actual_out_bytes, l2_bytes)
        ws = [w] + [clone_preserve_layout(w) for _ in range(R - 1)]
        fn_list = [(lambda t=t: fso.compat.quantize_128x128_fp8(t)) for t in ws]

        def mutate_fn():
            for t in ws:
                t.mul_(-1.0)

    elif op == "quantize_1x32_fp8":
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        in_bytes = int(M * K * 2)
        logical_out_bytes = int(M * K + M * (K // 32))
        sample = fso.compat.quantize_1x32_fp8(x)
        actual_out_bytes = _tensor_nbytes(sample)
        del sample
        io_bytes = in_bytes + logical_out_bytes
        unit_bytes = in_bytes + min(logical_out_bytes, actual_out_bytes)
        R = _compute_rotations(unit_bytes, in_bytes + 3 * actual_out_bytes, l2_bytes)
        xs = [x] + [clone_preserve_layout(x) for _ in range(R - 1)]
        fn_list = [(lambda t=t: fso.compat.quantize_1x32_fp8(t)) for t in xs]

        def mutate_fn():
            for t in xs:
                t.mul_(-1.0)

    elif op == "silu_chunk_mul_quantize_1x32_fp8":
        gu = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        half = K // 2
        in_bytes = int(M * K * 2)
        logical_out_bytes = int(M * half + M * (half // 32))
        sample = fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu)
        actual_out_bytes = _tensor_nbytes(sample)
        del sample
        io_bytes = in_bytes + logical_out_bytes
        unit_bytes = in_bytes + min(logical_out_bytes, actual_out_bytes)
        R = _compute_rotations(unit_bytes, in_bytes + 3 * actual_out_bytes, l2_bytes)
        gs = [gu] + [clone_preserve_layout(gu) for _ in range(R - 1)]
        fn_list = [(lambda t=t: fso.compat.silu_chunk_mul_quantize_1x32_fp8(t)) for t in gs]

        def mutate_fn():
            for t in gs:
                t.mul_(-1.0)

    elif op == "moe_topk_from_logits":
        topk = int(case.get("topk", 8))
        logits = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        in_bytes = int(M * K * 2)
        logical_out_bytes = int(M * topk * 8)
        sample = _strip_none_tuple(fso.compat.moe_topk_from_logits(logits, topk, renormalize=True))
        actual_out_bytes = _tensor_nbytes(sample)
        del sample
        io_bytes = in_bytes + logical_out_bytes
        unit_bytes = in_bytes + min(logical_out_bytes, actual_out_bytes)
        R = _compute_rotations(unit_bytes, in_bytes + 3 * actual_out_bytes, l2_bytes)
        ls = [logits] + [clone_preserve_layout(logits) for _ in range(R - 1)]
        fn_list = [
            (lambda t=t: _strip_none_tuple(fso.compat.moe_topk_from_logits(t, topk, renormalize=True)))
            for t in ls
        ]

        def mutate_fn():
            for t in ls:
                t.mul_(-1.0)

    elif op == "moe_router_topk":
        topk = int(case.get("topk", 8))
        H = int(case.get("H", 2048))
        hidden = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.5
        router_w = torch.randn(K, H, dtype=torch.bfloat16, device="cuda") / (H ** 0.5)
        wbytes = int(K * H * 2)
        hbytes = int(M * H * 2)
        in_bytes = hbytes + wbytes
        logical_out_bytes = int(M * topk * 8)
        sample = _strip_none_tuple(fso.compat.moe_router_topk(hidden, router_w, topk, renormalize=True))
        actual_out_bytes = _tensor_nbytes(sample)
        del sample
        # External DRAM traffic: hidden [M,H] + gate [E,H] + output topk ids/weights.
        # Intermediate logits [M,E] (<=2 MiB) stay L2-resident between linear and topk.
        io_bytes = in_bytes + logical_out_bytes
        unit_bytes = in_bytes + min(logical_out_bytes, actual_out_bytes)
        flops = 2.0 * M * K * H
        R = _compute_rotations(unit_bytes, in_bytes + 3 * actual_out_bytes, l2_bytes)
        # Rotate BOTH hidden AND router_w across all R slots!
        hs = [hidden] + [clone_preserve_layout(hidden) for _ in range(R - 1)]
        rws = [router_w] + [clone_preserve_layout(router_w) for _ in range(R - 1)]
        fn_list = [
            (lambda h_i=hs[i], rw_i=rws[i]: _strip_none_tuple(
                fso.compat.moe_router_topk(h_i, rw_i, topk, renormalize=True)
            ))
            for i in range(R)
        ]

        def mutate_fn():
            for h_i in hs:
                h_i.mul_(-1.0)

    else:
        raise ValueError(f"Unknown op: {op}")

    cold_bytes = int(R * unit_bytes)
    # Explicitly confirm functional ops allocate distinct output addresses across all R slots
    distinct_outputs_ok = verify_distinct_output_ptrs(fn_list)
    if not distinct_outputs_ok and R > 1:
        raise AssertionError(
            f"{op} M={M} K={K}: output buffers were reused across rotation slots (R={R})!"
        )
    gc.collect()
    torch.cuda.empty_cache()

    eff_iters = _effective_iters(iters, R)
    tr = time_cudagraph(
        fn_list,
        warmup_eager=3,
        warmup_graph=3,
        iters=eff_iters,
        rounds=repeats,
        mutate_verify_fn=mutate_fn,
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    us = float(tr.us)
    gbps = io_bytes / (us * 1e-6) / 1e9
    live_sm = tr.telemetry.sm_mhz if tr.telemetry else None
    empty_multi_us = launch_floor.get("multi_call_per_node_us")

    roof = evaluate_roofline(
        us,
        flops=flops,
        io_bytes=io_bytes,
        peak_tflops=spec.peak_bf16_tflops if flops > 0 else None,
        boost_clk_mhz=spec.boost_clk_mhz,
        live_sm_mhz=live_sm,
        copy_floor_gbps=copy_floor_gbps,
        peak_dram_gbps=peak_dram_gbps,
        empty_graph_floor_us=empty_multi_us,
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
    )

    valid_cold_l2 = (not roof["l2_hot"]) and bool(roof["physical_sanity_ok"])
    if (not roof["l2_hot"]) and gbps > copy_floor_gbps:
        msg = (
            f"PHYSICAL SANITY VIOLATION ({op} M={M} K={K}): "
            f"gbps={gbps:.1f} > copy_floor_gbps={copy_floor_gbps:.1f} "
            f"(R={R}, cold_bytes={cold_bytes}, l2_bytes={l2_bytes})"
        )
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()
        if strict_sanity:
            raise AssertionError(msg)

    out.update({
        "us": round(us, 4),
        "rounds_us": tr.rounds_us,
        "gbps": round(gbps, 2),
        "copies": int(R),
        "rotations": int(R),
        "in_bytes": int(in_bytes),
        "out_bytes": int(logical_out_bytes),
        "actual_out_bytes": int(actual_out_bytes),
        "io_bytes": int(io_bytes),
        "cold_bytes": int(cold_bytes),
        "l2_bytes": int(l2_bytes),
        "l2_hot": roof["l2_hot"],
        "valid_cold_l2": valid_cold_l2,
        "distinct_output_buffers": distinct_outputs_ok,
        "copy_floor_gbps": round(copy_floor_gbps, 2),
        "peak_dram_gbps": round(peak_dram_gbps, 2),
        "launch_floor_single_us": launch_floor.get("single_call_graph_us"),
        "launch_floor_multi_us": empty_multi_us,
        "regime": roof["regime"],
        "theoretical_floor_us": roof["theoretical_floor_us"],
        "mbu_copy_floor_pct": roof["mbu_copy_floor_pct"],
        "mbu_spec_pct": roof["mbu_spec_pct"],
        "mfu_boost_pct": roof["mfu_boost_pct"],
        "mfu_live_pct": roof["mfu_live_pct"],
        "acceptance_roofline_pct": roof["acceptance_roofline_pct"],
        "acceptance_roofline_metric": roof["acceptance_roofline_metric"],
        "roofline_pass": roof["roofline_pass"],
        "physical_sanity_ok": roof["physical_sanity_ok"],
        "sanity_alarm": roof["sanity_alarm"],
        "sanity_reason": roof["sanity_reason"],
        "live_sm_mhz": live_sm,
        "power_w": tr.telemetry.power_w if tr.telemetry else None,
        "temp_c": tr.telemetry.temp_c if tr.telemetry else None,
        "replay_ok": tr.replay_ok,
    })
    return out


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


def _guess_machine(sm_major: int) -> str | None:
    return {9: "h200", 10: "b300", 12: "5090"}.get(sm_major)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--ops", default=None, help="Optional comma-separated op filter")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--strict-sanity", action="store_true",
                    help="Fail worker with AssertionError if Cold-L2 gbps > copy_floor_gbps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.probe:
        import torch
        import fish_scales_ops as fso

        cap = torch.cuda.get_device_capability(0)
        spec = get_gpu_spec()
        copy_floor = float(measure_copy_floor_gbps())
        launch_floor = measure_empty_graph_launch_floor_us()
        fso_file = os.path.dirname(os.path.abspath(fso.__file__))
        sys.stdout.write(json.dumps({
            "device": torch.cuda.get_device_name(0),
            "sm_major": int(cap[0]),
            "sm_minor": int(cap[1]),
            "l2_bytes": int(spec.l2_bytes),
            "peak_dram_gbps": float(spec.peak_dram_gbps),
            "copy_floor_gbps": round(copy_floor, 2),
            "launch_floor": launch_floor,
            "fso_version": getattr(fso, "__version__", None),
            "fso_file": fso_file,
            "provenance": resolve_provenance(fso_file),
            "build_info": collect_fso_build_info(fso),
            "lock": detect_flock_context(_guess_machine(int(cap[0]))),
        }) + "\n")
        sys.stdout.flush()
        return

    if args.worker:
        case = json.loads(sys.stdin.read())
        try:
            res = bench_worker(case)
        except Exception as e:
            res = dict(case, error=f"{type(e).__name__}: {str(e)[:250]}")
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()
        return

    if not args.run or not args.out:
        ap.error("--run --out <path> required")

    probe = _probe_device()
    sm_major, sm_minor = int(probe["sm_major"]), int(probe["sm_minor"])
    name = probe["device"]
    copy_floor_gbps = probe["copy_floor_gbps"]
    launch_floor = probe["launch_floor"]

    cases = build_cases(sm_major)
    if args.ops:
        want = {x.strip() for x in args.ops.split(",") if x.strip()}
        cases = [c for c in cases if c["op"] in want]

    print(
        f"# Device: {name} (sm_{sm_major}{sm_minor})  quant cases: {len(cases)}\n"
        f"# L2={probe['l2_bytes']/(1024*1024):.1f} MiB  copy_floor={copy_floor_gbps:.1f} GB/s  "
        f"launch_floor: multi={launch_floor['multi_call_per_node_us']:.2f} µs/node",
        flush=True,
    )
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(json.dumps({
            "_device": name,
            "_sm": sm_major * 10 + sm_minor,
            "_l2_bytes": probe["l2_bytes"],
            "_peak_dram_gbps": probe["peak_dram_gbps"],
            "_copy_floor_gbps": copy_floor_gbps,
            "_launch_floor": launch_floor,
            "_fso_version": probe.get("fso_version"),
            "_fso_file": probe.get("fso_file"),
            "_provenance": probe.get("provenance"),
            "_build_info": probe.get("build_info"),
            "_lock": probe.get("lock"),
            "_cmdline": full_cmdline(),
            "_methodology": "cold_l2_in_and_out_multi_call_cudagraph",
        }) + "\n")
        f.flush()
        for i, c in enumerate(cases):
            payload = dict(
                c,
                iters=args.iters,
                repeats=args.repeats,
                strict_sanity=args.strict_sanity,
                copy_floor_gbps=copy_floor_gbps,
                launch_floor=launch_floor,
                l2_bytes=probe["l2_bytes"],
                peak_dram_gbps=probe["peak_dram_gbps"],
            )
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--worker"],
                input=json.dumps(payload) + "\n",
                capture_output=True, text=True, timeout=300,
            )
            line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), "")
            if not line.startswith("{"):
                line = json.dumps(dict(c, error=(proc.stderr or f"rc={proc.returncode}")[-300:]))
            f.write(line + "\n")
            f.flush()
            r = json.loads(line)
            if "us" in r:
                mbu_s = f"{r['mbu_copy_floor_pct']:.1f}%" if r.get("mbu_copy_floor_pct") is not None else "N/A"
                l2_s = "HOT" if r.get("l2_hot") else "COLD"
                alarm_s = f" [SANITY ALARM: {r['sanity_reason']}]" if r.get("sanity_alarm") else ""
                status = (
                    f"R={r['rotations']:4d} us={r['us']:7.2f} gbps={r['gbps']:6.1f} "
                    f"MBU={mbu_s:>6s} {l2_s:<4s} [{r.get('regime', '?')}]{alarm_s}"
                )
            else:
                status = f"ERR={r.get('error', '?')[:90]}"
            print(
                f"[{i+1:2d}/{len(cases)}] {c['op']:<32} M={c['M']:5d} K={c['K']:5d}  {status}  (t={time.time()-t0:.0f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
