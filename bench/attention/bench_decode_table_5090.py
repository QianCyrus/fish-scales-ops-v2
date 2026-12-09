#!/usr/bin/env python3
"""RTX 5090 (sm_120) MXFP8 Paged Decode Attention benchmark: Cold-L2 CUDA-Graph AND Eager modes.

Measures the mandatory RTX 5090 Decode Attention workload table:
  - (B, S) = (4, 1024), (1, 512), (16, 2048), plus (4, 4096) for reference
  - Exact FSO GQA head configs:
      Qwen3-4B        (32 / 8 / 128)
      Qwen3-30B-A3B   (32 / 4 / 128)
      Qwen3-32B       (64 / 8 / 128)
      Qwen3.5-35B-A3B (16 / 2 / 256)
      D=256-GQA4      (16 / 4 / 256)
  - page_size = 64 for D=128, 128 for D=256 (512/1024/2048/4096 are divisible by both)
  - Cold-L2 multi-call CUDA Graph: rotates R distinct (K, V, scales, Q, O) buffers
    sized so R * unit_bytes >= 3 * L2 (and R >= 8 when VRAM allows) and captures all R
    calls inside ONE CUDA Graph with post-capture mutation replay verification.
  - Dedicated fresh DecodePagedPlan for Eager timing (never shared with Graph plan).
  - Same-session copy_floor_gbps + empty-graph launch floor + physical sanity checks.
  - Isolated worker subprocess per cell; parent never initializes a CUDA context.

Usage:
    PYTHONPATH=python python3 bench/attention/bench_decode_table_5090.py --out decode_5090.jsonl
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


MODELS = [
    # (name, H_q, H_kv, D)
    ("Qwen3-4B",        32, 8, 128),
    ("Qwen3-30B-A3B",   32, 4, 128),
    ("Qwen3-32B",       64, 8, 128),
    ("Qwen3.5-35B-A3B", 16, 2, 256),
    ("D=256-GQA4",      16, 4, 256),
]

DEFAULT_CASES = [
    # (B, S)
    (4, 1024),
    (1, 512),
    (16, 2048),
    (4, 4096),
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


def _time_fn_eager_us(fn, iters: int = 50, warmup: int = 15, repeats: int = 3) -> tuple[float, float, float, list[float]]:
    """Measure eager GPU-event time, host CPU-submit time, and full wall-clock time per call (µs)."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    gpu_samples = []
    wall_samples = []
    submit_samples = []
    for _ in range(repeats):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        e0.record()
        for _ in range(iters):
            fn()
        t_sub = time.perf_counter()
        e1.record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gpu_samples.append((e0.elapsed_time(e1) * 1000.0) / iters)
        submit_samples.append(((t_sub - t0) * 1e6) / iters)
        wall_samples.append(((t1 - t0) * 1e6) / iters)
    return (
        round(float(statistics.median(gpu_samples)), 4),
        round(float(statistics.median(wall_samples)), 4),
        round(float(statistics.median(submit_samples)), 4),
        [round(float(x), 4) for x in gpu_samples],
    )


def _profile_eager_fn(fn, n_calls: int = 10) -> dict:
    """Profile eager CPU + CUDA breakdown using torch.profiler (CUPTI)."""
    import torch

    for _ in range(3):
        fn()
    torch.cuda.synchronize()

    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
        for _ in range(n_calls):
            fn()
        torch.cuda.synchronize()

    avgs = prof.key_averages()
    cpu_ops = []
    cuda_kernels = []
    total_cpu_us = 0.0
    total_cuda_us = 0.0
    for evt in avgs:
        self_cpu = float(getattr(evt, "self_cpu_time_total", 0.0))
        self_cuda = float(getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0)))
        if self_cpu > 0.0:
            total_cpu_us += self_cpu
            cpu_ops.append((evt.key, self_cpu / n_calls, int(evt.count)))
        if self_cuda > 0.0:
            total_cuda_us += self_cuda
            cuda_kernels.append((evt.key, self_cuda / n_calls, int(evt.count)))

    cpu_ops.sort(key=lambda x: -x[1])
    cuda_kernels.sort(key=lambda x: -x[1])
    return {
        "n_calls": n_calls,
        "total_cpu_us_per_call": round(total_cpu_us / n_calls, 3),
        "total_cuda_us_per_call": round(total_cuda_us / n_calls, 3),
        "top_cpu_ops": [
            {"name": k[:160], "self_cpu_us_per_call": round(u, 3), "calls_per_iter": round(c / n_calls, 2)}
            for k, u, c in cpu_ops[:12]
        ],
        "top_cuda_kernels": [
            {"name": k[:180], "self_cuda_us_per_call": round(u, 3), "calls_per_iter": round(c / n_calls, 2)}
            for k, u, c in cuda_kernels[:12]
        ],
    }


def _effective_iters(base_iters: int, rotations: int) -> int:
    if rotations <= 8:
        return max(10, int(base_iters))
    return max(4, min(int(base_iters), max(4, (int(base_iters) * 8) // rotations)))


def bench_worker(cell: dict) -> dict:
    import torch
    import torch.nn.functional as F
    import fish_scales_ops as fso
    from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk

    _clock_warm_spin()
    model = str(cell["model"])
    B = int(cell["B"])
    S = int(cell["S"])
    H_q = int(cell["H_q"])
    H_kv = int(cell["H_kv"])
    D = int(cell["D"])
    iters = int(cell.get("iters", 50))
    repeats = int(cell.get("repeats", 3))
    profile_eager = bool(cell.get("profile_eager", False))

    spec = get_gpu_spec()
    l2_bytes = int(cell.get("l2_bytes") or spec.l2_bytes)
    peak_dram_gbps = float(cell.get("peak_dram_gbps") or spec.peak_dram_gbps)
    copy_floor_gbps = cell.get("copy_floor_gbps")
    if copy_floor_gbps is None:
        copy_floor_gbps = float(measure_copy_floor_gbps())
    else:
        copy_floor_gbps = float(copy_floor_gbps)
    launch_floor = cell.get("launch_floor")
    if not isinstance(launch_floor, dict):
        launch_floor = measure_empty_graph_launch_floor_us()

    page_size = 64 if D in (64, 128) else 128
    if S % page_size != 0:
        raise ValueError(f"S={S} must be divisible by page_size={page_size} for D={D}")
    num_pages = S // page_size

    # Exact V1 bench_qwen3_llama3.py deterministic seed & input scale
    torch.manual_seed(B * 31 + S * 13 + H_q + D)
    q = torch.randn(B, H_q, D, dtype=torch.bfloat16, device="cuda") * 0.5
    k_full = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device="cuda") * 0.5
    v_full = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device="cuda") * 0.5
    softmax_scale = 1.0 / math.sqrt(D)

    q_fp8, q_sc = dec_bk.quantize_q_grouped(q, H_kv)
    K_cache, k_chan_scale, V_cache, v_chan_scale = dec_bk.quantize_kv_to_paged(
        k_full, v_full, page_size
    )
    K_pool = K_cache.reshape(B * num_pages, page_size, H_kv, D).contiguous()
    V_pool = V_cache.reshape(B * num_pages, D, H_kv, page_size).contiguous()
    del K_cache, V_cache
    block_table = torch.arange(B * num_pages, dtype=torch.int32, device="cuda").reshape(B, num_pages)
    seq_lens = torch.full((B,), S, dtype=torch.int32, device="cuda")

    kv_bytes = int(
        K_pool.numel() * K_pool.element_size()
        + V_pool.numel() * V_pool.element_size()
        + k_chan_scale.numel() * k_chan_scale.element_size()
        + v_chan_scale.numel() * v_chan_scale.element_size()
    )
    q_bytes = int(q_fp8.numel() * q_fp8.element_size() + q_sc.numel() * q_sc.element_size())
    o_bytes = int(B * H_q * D * 2)
    idx_bytes = int(block_table.numel() * block_table.element_size() + seq_lens.numel() * seq_lens.element_size())
    total_io_bytes = kv_bytes + q_bytes + o_bytes
    slot_bytes = total_io_bytes + idx_bytes

    # 1. Accuracy check + Eager timing on a DEDICATED fresh plan (never shared with graph plan)
    plan_eager = dec_bk.plan_decode_paged(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=num_pages)
    out_buf_eager = torch.empty(B, H_q, D, dtype=torch.bfloat16, device="cuda")

    def mxfp8_eager_call():
        return plan_eager.run(
            q_fp8, q_sc, K_pool, k_chan_scale, V_pool, v_chan_scale,
            block_table, seq_lens, softmax_scale=softmax_scale, out=out_buf_eager,
        )

    rep = H_q // H_kv
    kE = k_full.repeat_interleave(rep, dim=2)
    vE = v_full.repeat_interleave(rep, dim=2)
    qH = q.unsqueeze(1).transpose(1, 2).contiguous()
    kH = kE.transpose(1, 2).contiguous()
    vH = vE.transpose(1, 2).contiguous()
    del kE, vE

    def sdpa_eager_call():
        return F.scaled_dot_product_attention(qH, kH, vH, scale=softmax_scale)

    mxfp8_out = mxfp8_eager_call()
    sdpa_out = sdpa_eager_call().transpose(1, 2).squeeze(1).contiguous()
    torch.cuda.synchronize()
    cos = float(F.cosine_similarity(mxfp8_out.double().flatten(), sdpa_out.double().flatten(), dim=0).item())
    cos = max(-1.0, min(1.0, cos))
    del mxfp8_out, sdpa_out

    eager_us, eager_wall_us, eager_cpu_submit_us, eager_rounds_us = _time_fn_eager_us(
        mxfp8_eager_call, iters=iters, repeats=repeats
    )
    eager_host_overhead_us = round(max(0.0, eager_wall_us - eager_us), 4)
    eager_profile = _profile_eager_fn(mxfp8_eager_call, n_calls=10) if profile_eager else None
    sdpa_eager_us, sdpa_eager_wall_us, _sdpa_sub, _ = _time_fn_eager_us(
        sdpa_eager_call, iters=iters, repeats=repeats
    )
    del plan_eager, out_buf_eager

    # 2. Cold-L2 Multi-Call CUDA Graph for FSO Decode (separate fresh plan_graph!)
    torch.cuda.synchronize()
    free_bytes, _ = torch.cuda.mem_get_info()
    R = compute_cold_rotations(
        total_io_bytes,
        l2_bytes,
        target_mult=3.0,
        max_r=1024,
        full_copy_bytes=slot_bytes + 2 * o_bytes,
        vram_budget_bytes=int(free_bytes * 0.45),
        min_graph_calls=8,
    )
    cold_bytes = R * total_io_bytes

    q_fp8_slots = [q_fp8] + [clone_preserve_layout(q_fp8) for _ in range(R - 1)]
    q_sc_slots = [q_sc] + [clone_preserve_layout(q_sc) for _ in range(R - 1)]
    K_slots = [K_pool] + [clone_preserve_layout(K_pool) for _ in range(R - 1)]
    kcs_slots = [k_chan_scale] + [clone_preserve_layout(k_chan_scale) for _ in range(R - 1)]
    V_slots = [V_pool] + [clone_preserve_layout(V_pool) for _ in range(R - 1)]
    vcs_slots = [v_chan_scale] + [clone_preserve_layout(v_chan_scale) for _ in range(R - 1)]
    bt_slots = [block_table] + [clone_preserve_layout(block_table) for _ in range(R - 1)]
    sl_slots = [seq_lens] + [clone_preserve_layout(seq_lens) for _ in range(R - 1)]
    out_slots = [torch.empty(B, H_q, D, dtype=torch.bfloat16, device="cuda") for _ in range(R)]

    plan_graph = dec_bk.plan_decode_paged(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=num_pages)

    def _make_fso_slot_fn(idx: int):
        qf = q_fp8_slots[idx]
        qs = q_sc_slots[idx]
        kp = K_slots[idx]
        kc = kcs_slots[idx]
        vp = V_slots[idx]
        vc = vcs_slots[idx]
        bt = bt_slots[idx]
        sl = sl_slots[idx]
        ob = out_slots[idx]

        def _call():
            return plan_graph.run(
                qf, qs, kp, kc, vp, vc, bt, sl, softmax_scale=softmax_scale, out=ob
            )
        return _call

    graph_fns = [_make_fso_slot_fn(i) for i in range(R)]

    def _mutate_fso():
        # Flip sign bit of FP8 Q across all slots in-place (zero alloc, finite E4M3FN)
        for qf in q_fp8_slots:
            qf.view(torch.uint8).bitwise_xor_(0x80)

    fso_iters = _effective_iters(iters, R)
    tr_fso = time_cudagraph(
        graph_fns,
        warmup_eager=3,
        warmup_graph=3,
        iters=fso_iters,
        rounds=repeats,
        mutate_verify_fn=_mutate_fso,
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    graph_us = float(tr_fso.us)

    # Free FSO rotation slots before allocating SDPA rotation slots
    del (
        graph_fns, plan_graph,
        q_fp8_slots, q_sc_slots, K_slots, kcs_slots, V_slots, vcs_slots, bt_slots, sl_slots, out_slots,
        q_fp8, q_sc, K_pool, k_chan_scale, V_pool, v_chan_scale, block_table, seq_lens,
    )
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Cold-L2 Multi-Call CUDA Graph for BF16 SDPA reference
    free_bytes2, _ = torch.cuda.mem_get_info()
    sdpa_unit_bytes = int(
        qH.numel() * qH.element_size()
        + kH.numel() * kH.element_size()
        + vH.numel() * vH.element_size()
        + o_bytes
    )
    R_sdpa = compute_cold_rotations(
        sdpa_unit_bytes,
        l2_bytes,
        target_mult=3.0,
        max_r=512,
        full_copy_bytes=sdpa_unit_bytes,
        vram_budget_bytes=int(free_bytes2 * 0.40),
        min_graph_calls=8,
    )
    sdpa_cold_bytes = R_sdpa * sdpa_unit_bytes
    qH_slots = [qH] + [clone_preserve_layout(qH) for _ in range(R_sdpa - 1)]
    kH_slots = [kH] + [clone_preserve_layout(kH) for _ in range(R_sdpa - 1)]
    vH_slots = [vH] + [clone_preserve_layout(vH) for _ in range(R_sdpa - 1)]

    def _make_sdpa_slot_fn(idx: int):
        qi, ki, vi = qH_slots[idx], kH_slots[idx], vH_slots[idx]
        return lambda: F.scaled_dot_product_attention(qi, ki, vi, scale=softmax_scale)

    sdpa_fns = [_make_sdpa_slot_fn(i) for i in range(R_sdpa)]
    sdpa_iters = _effective_iters(iters, R_sdpa)
    def _mutate_sdpa():
        for qi in qH_slots:
            qi.mul_(-1.0)

    tr_sdpa = time_cudagraph(
        sdpa_fns,
        warmup_eager=3,
        warmup_graph=3,
        iters=sdpa_iters,
        rounds=repeats,
        mutate_verify_fn=_mutate_sdpa,
        cold_bytes=sdpa_cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=False,
    )
    sdpa_graph_us = float(tr_sdpa.us)

    flops = 4.0 * B * S * H_q * D
    kv_gbps_graph = kv_bytes / (graph_us * 1e-6) / 1e9
    kv_gbps_eager = kv_bytes / (eager_us * 1e-6) / 1e9
    total_gbps_graph = total_io_bytes / (graph_us * 1e-6) / 1e9

    live_sm = tr_fso.telemetry.sm_mhz if tr_fso.telemetry else None
    empty_multi_us = launch_floor.get("multi_call_per_node_us")
    roof = evaluate_roofline(
        graph_us,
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
    kv_mbu_cf = (
        None
        if roof["l2_hot"]
        else round(100.0 * kv_gbps_graph / copy_floor_gbps, 2)
    )

    rec = {
        "mode": "decode_5090_table",
        "model": model,
        "B": B,
        "S": S,
        "H_q": H_q,
        "H_kv": H_kv,
        "D": D,
        "gqa": rep,
        "page_size": page_size,
        "graph_us": round(graph_us, 4),
        "graph_rounds_us": tr_fso.rounds_us,
        "eager_us": eager_us,
        "eager_wall_us": eager_wall_us,
        "eager_cpu_submit_us": eager_cpu_submit_us,
        "eager_host_overhead_us": eager_host_overhead_us,
        "eager_rounds_us": eager_rounds_us,
        "sdpa_graph_us": round(sdpa_graph_us, 4),
        "sdpa_eager_us": sdpa_eager_us,
        "sdpa_eager_wall_us": sdpa_eager_wall_us,
        "graph_speedup_vs_sdpa": round(sdpa_graph_us / graph_us, 4),
        "eager_speedup_vs_sdpa": round(sdpa_eager_us / eager_us, 4),
        "fso_tflops_graph": round(flops / (graph_us * 1e6), 3),
        "sdpa_tflops_graph": round(flops / (sdpa_graph_us * 1e6), 3),
        "kv_bytes": kv_bytes,
        "total_io_bytes": total_io_bytes,
        "kv_gbps_graph": round(kv_gbps_graph, 2),
        "total_gbps_graph": round(total_gbps_graph, 2),
        "kv_gbps_eager": round(kv_gbps_eager, 2),
        "rotations": int(R),
        "sdpa_rotations": int(R_sdpa),
        "cold_bytes": int(cold_bytes),
        "l2_bytes": int(l2_bytes),
        "l2_hot": roof["l2_hot"],
        "copy_floor_gbps": round(copy_floor_gbps, 2),
        "peak_dram_gbps": round(peak_dram_gbps, 2),
        "mbu_copy_floor_pct": roof["mbu_copy_floor_pct"],
        "kv_mbu_copy_floor_pct": kv_mbu_cf,
        "mbu_spec_pct": roof["mbu_spec_pct"],
        "mfu_boost_pct": roof["mfu_boost_pct"],
        "mfu_live_pct": roof["mfu_live_pct"],
        "physical_sanity_ok": roof["physical_sanity_ok"],
        "sanity_alarm": roof["sanity_alarm"],
        "sanity_reason": roof["sanity_reason"],
        "launch_floor_single_us": launch_floor.get("single_call_graph_us"),
        "launch_floor_multi_us": empty_multi_us,
        "regime": roof["regime"],
        "theoretical_floor_us": roof["theoretical_floor_us"],
        "acceptance_roofline_pct": roof["acceptance_roofline_pct"],
        "acceptance_roofline_metric": roof["acceptance_roofline_metric"],
        "roofline_pass": roof["roofline_pass"],
        "live_sm_mhz": live_sm,
        "power_w": tr_fso.telemetry.power_w if tr_fso.telemetry else None,
        "temp_c": tr_fso.telemetry.temp_c if tr_fso.telemetry else None,
        "replay_ok": tr_fso.replay_ok,
        "sdpa_replay_ok": tr_sdpa.replay_ok,
        "cos": round(cos, 6),
        "fso_version": getattr(fso, "__version__", None),
        "fso_file": os.path.dirname(os.path.abspath(fso.__file__)),
    }
    if eager_profile is not None:
        rec["eager_profile"] = eager_profile
    return rec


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


def _parse_cases(spec: str) -> list[tuple[int, int]]:
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        b_s, s_s = item.split(":")
        out.append((int(b_s), int(s_s)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="-", help="JSONL output path or - for stdout-only")
    ap.add_argument("--models", default=None, help="Comma-separated substring filter for MODELS")
    ap.add_argument("--cases", default=None, help="Comma-separated B:S pairs (default: 4:1024,1:512,16:2048,4:4096)")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--profile-eager", action="store_true",
                    help="Also collect CUPTI CPU+CUDA breakdown on eager decode calls")
    ap.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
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
            res = dict(cell, error=f"{type(e).__name__}: {str(e)[:250]}")
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()
        return

    probe = _probe_device()
    sm = int(probe["sm_major"]) * 10 + int(probe["sm_minor"])
    dev = probe["device"]
    copy_floor_gbps = probe["copy_floor_gbps"]
    launch_floor = probe["launch_floor"]

    models = MODELS
    if args.models:
        subs = [s.strip() for s in args.models.split(",") if s.strip()]
        models = [m for m in MODELS if any(sub in m[0] for sub in subs)]
    cases = _parse_cases(args.cases) if args.cases else list(DEFAULT_CASES)

    cells = [
        {
            "model": name, "H_q": hq, "H_kv": hkv, "D": d, "B": b, "S": s,
            "iters": args.iters, "repeats": args.repeats,
            "profile_eager": args.profile_eager,
            "copy_floor_gbps": copy_floor_gbps,
            "launch_floor": launch_floor,
            "l2_bytes": probe["l2_bytes"],
            "peak_dram_gbps": probe["peak_dram_gbps"],
        }
        for (b, s) in cases
        for (name, hq, hkv, d) in models
    ]

    print(
        f"# Device: {dev} (sm_{sm})  fso={probe.get('fso_version')} ({probe.get('fso_file')})\n"
        f"# L2={probe['l2_bytes']/(1024*1024):.1f} MiB  copy_floor={copy_floor_gbps:.1f} GB/s  "
        f"launch_floor: single={launch_floor['single_call_graph_us']:.2f} µs, "
        f"multi={launch_floor['multi_call_per_node_us']:.2f} µs/node"
    )
    print(f"# Decode table cells: {len(cells)} (isolated subprocess per cell, Cold-L2 multi-call graph)\n", flush=True)
    header = (
        f"{'model':<16s} {'B':>3s} {'S':>5s} {'Hq/Hkv/D':>10s} {'R':>4s}  "
        f"{'graph µs':>9s} {'eager µs':>9s} {'sdpa_g µs':>9s} {'sdpa_e µs':>9s}  "
        f"{'KV GB/s':>8s} {'MBU%':>6s} {'L2':>4s} {'cos':>7s}"
    )
    print(header)
    print("-" * len(header), flush=True)

    fout = None
    if args.out != "-":
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        fout = open(args.out, "w")
        fout.write(json.dumps({
            "_device": dev,
            "_sm": sm,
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
            "_methodology": "cold_l2_multi_call_cudagraph_separate_eager_plan",
        }) + "\n")
        fout.flush()

    t0 = time.time()
    try:
        for i, cell in enumerate(cells):
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--worker"],
                input=json.dumps(cell) + "\n",
                capture_output=True, text=True, timeout=300,
            )
            line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), "")
            if not line.startswith("{"):
                line = json.dumps(dict(cell, error=(proc.stderr or f"rc={proc.returncode}")[-300:]))
            r = json.loads(line)
            if fout:
                fout.write(json.dumps(r) + "\n")
                fout.flush()
            cfg_s = f"{cell['H_q']}/{cell['H_kv']}/{cell['D']}"
            if "graph_us" in r:
                mbu_s = f"{r['mbu_copy_floor_pct']:>5.1f}%" if r.get("mbu_copy_floor_pct") is not None else "   N/A"
                l2_s = "HOT " if r.get("l2_hot") else "COLD"
                alarm_s = f"  [SANITY ALARM: {r['sanity_reason']}]" if r.get("sanity_alarm") else ""
                print(
                    f"{cell['model']:<16s} {cell['B']:>3d} {cell['S']:>5d} {cfg_s:>10s} {r['rotations']:>4d}  "
                    f"{r['graph_us']:>9.2f} {r['eager_us']:>9.2f} "
                    f"{r['sdpa_graph_us']:>9.2f} {r['sdpa_eager_us']:>9.2f}  "
                    f"{r['kv_gbps_graph']:>8.1f} {mbu_s} {l2_s} {r['cos']:>7.4f}  "
                    f"[{i+1}/{len(cells)} t={time.time()-t0:.0f}s]{alarm_s}",
                    flush=True,
                )
            else:
                print(
                    f"{cell['model']:<16s} {cell['B']:>3d} {cell['S']:>5d} {cfg_s:>10s}  "
                    f"ERR: {r.get('error', '?')[:90]}  [{i+1}/{len(cells)}]",
                    flush=True,
                )
    finally:
        if fout:
            fout.close()


if __name__ == "__main__":
    main()
