#!/usr/bin/env python3
"""DD-931 CUPTI torch.profiler per-kernel breakdown + CUDA-Graph latency benchmark.

Because container ``nsys`` can be incompatible with the host driver, this script
uses PyTorch's built-in CUPTI profiler (``torch.profiler.ProfilerActivity.CUDA``)
to attribute GPU time per kernel category, running BOTH:
  - ``pdl_on``  (default, ``FSO_DISABLE_PDL`` unset): true production wall-clock
    ``graph_us`` with Programmatic Dependent Launch enabled; note that CUPTI
    per-kernel durations include ``griddepcontrol.wait`` time and overlapping
    kernels can cause ``cupti_sum_us > graph_us``.
  - ``pdl_off`` (``FSO_DISABLE_PDL=1``): disables PDL overlap so per-kernel CUPTI
    durations reflect pure compute / memory execution time without wait inflation.

Workloads:
  1. ``audio_tower_32l`` (M = 78, 533, 1079): full 32-layer Issue #12 Audio Tower
     plus head projections (conv_out, proj1, proj2) in three serving modes:
       - ``fso_today``         (fso.dense.linear + torch bias / gelu_erf / residual)
       - ``fso_epi``           (fso.dense.linear with fused bias / residual / gelu_erf)
       - ``fso_best_fsoquant`` (shared QKV quantize_activation + fso_epi_2b +
                                fc1/proj1 linear_quantized -> fc2/proj2 fso_epi_2b)
     CUPTI categories: ``GEMM``, ``Quant``, ``Epilogue_Torch``, ``Other``.
  2. ``qwen35_35a3_40l`` (M = 1, 256, 4096, and padded (256, 1)): full 40-layer
     Qwen3.5-35B-A3B operator chain:
       - 10 full-attention dense projections (wqkv_gated 9216x2048, wo 2048x4096;
         or TP2 4608x2048, 2048x2048 with ``--llm-tp 2``)
       - 30 GDN dense projections (gdn_in_proj 12288x2048, gdn_out_proj 2048x4096;
         or TP2 6144x2048, 2048x2048 with ``--llm-tp 2``)
       - 40 MoE blocks (routed E=256 top-8 H=2048 I=512 [EP2 E_local=128 if tp=2]
         + shared_gate_up 1024x2048 + SwiGLU + shared_down 2048x512 + residual)
     CUPTI categories: ``Dense_GEMM``, ``MoE_GEMM``, ``MoE_Routing_Combine``,
     ``Quant``, ``Other``.

B300 Exclusive_Process safe: parent never imports torch or creates a CUDA context;
every (workload, case, pdl_mode) runs in its own isolated worker subprocess.

Usage:
    PYTHONPATH=python python3 bench/bench_cupti_breakdown.py \
        --machine b300 --llm-tp 1 --out cupti_breakdown_b300.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import statistics
import subprocess
import sys
import time


DEFAULT_TOWER_MS = [78, 533, 1079]
DEFAULT_TOWER_MODES = ["fso_today", "fso_epi", "fso_best_fsoquant"]
DEFAULT_LLM_CASES = ["1", "256", "4096", "padded_256_1"]
DEFAULT_PDL_MODES = ["pdl_on", "pdl_off"]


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


def _capture_and_time_graph(fn, warmup: int = 8, iters: int = 20, repeats: int = 3):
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
    g.replay()
    torch.cuda.synchronize()

    _clock_warm_spin()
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
    return g, statistics.median(samples) * 1000.0, [x * 1000.0 for x in samples]


def _extract_cuda_events(prof) -> list[tuple[str, float, float, float]]:
    """Return list of (name, start_us, end_us, dur_us) for all CUDA device events."""
    import torch

    out = []
    for e in prof.events():
        dt = getattr(e, "device_type", None)
        if dt != torch.autograd.DeviceType.CUDA:
            continue
        name = str(e.name)
        tr = getattr(e, "time_range", None)
        if tr is not None:
            st, en = float(tr.start), float(tr.end)
            dur = max(0.0, en - st)
        else:
            st, en = 0.0, 0.0
            dur = float(getattr(e, "device_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0) or 0.0)
        if dur <= 0.0:
            d2 = float(getattr(e, "self_device_time_total", 0.0) or getattr(e, "device_time_total", 0.0) or 0.0)
            if d2 > 0.0:
                dur = d2
        out.append((name, st, en, dur))
    return out


def _union_duration_us(events: list[tuple[str, float, float, float]]) -> float:
    intervals = sorted((st, en) for _, st, en, dur in events if en > st and dur > 0.0)
    if not intervals:
        return sum(dur for _, _, _, dur in events)
    total = 0.0
    cur_s, cur_e = intervals[0]
    for st, en in intervals[1:]:
        if st <= cur_e:
            if en > cur_e:
                cur_e = en
        else:
            total += cur_e - cur_s
            cur_s, cur_e = st, en
    total += cur_e - cur_s
    return total


def _profile_cuda_events(g, eager_fn, prof_iters: int = 3) -> tuple[list[tuple[str, float, float, float]], str]:
    """Profile CUDA kernels with CUPTI. Prefers CUDA Graph replay (so PDL overlap
    matches production); falls back to eager if CUPTI only emits cudaGraphLaunch."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    def _run_prof(call_fn):
        call_fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(prof_iters):
                call_fn()
            torch.cuda.synchronize()
        return _extract_cuda_events(prof)

    evs = _run_prof(g.replay)
    # Filter out pure graph-launch wrapper records if individual kernel nodes are present
    non_launch = [e for e in evs if "cudagraphlaunch" not in e[0].lower() and "graphlaunch" not in e[0].lower()]
    if len(non_launch) >= 5:
        return non_launch, "graph"
    evs_eager = _run_prof(eager_fn)
    return evs_eager, "eager"


def _discover_kernel_names(call_fn) -> set[str]:
    import torch
    from torch.profiler import ProfilerActivity, profile

    call_fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        call_fn()
        torch.cuda.synchronize()
    return {name for name, _, _, _ in _extract_cuda_events(prof)}


# ---------------------------------------------------------------------------
# Kernel classification rules
# ---------------------------------------------------------------------------
def _is_mem_op(nl: str) -> bool:
    return nl.startswith("memset") or nl.startswith("memcpy") or "cudamemset" in nl or "cudamemcpy" in nl


_FUSED_GEMM_QUANT_EXCL = (
    "dense_mxfp8_quant",
    "dense_smallm",
    "prequant",
    "kernel_quant_out",
    "splitk_reduce_quant",
    "swapab_swiglu",
    "grouped_swiglu",
    "grouped_masked_swiglu",
    "2wg_swiglu",
    "sm120blockscaledkernel",
    "sm100moe",
    "fsosm100slotgemm",
)


def _is_standalone_quant(nl: str) -> bool:
    # Exclude genuine fused GEMM + quantized/SwiGLU output kernels (do NOT blanket-exclude
    # "gemm", because 0.3.0 C++ quant kernels live inside `namespace blockscale_gemm::`).
    if any(k in nl for k in _FUSED_GEMM_QUANT_EXCL):
        return False
    return any(k in nl for k in (
        "quantize_", "quant_1x", "scale_1x128", "fp8bs_quant", "mxfp8_quant", "per_token_cast",
        "cast_to_fp8", "repack_", "silu_chunk_mul_quant", "silu_mul_quant",
        "grouped_gather", "sorted_gather", "scale_pack", "sf_pack",
    ))


_GEMM_SUBSTRINGS = (
    "gemm", "cutlass", "cute", "deep_gemm", "dense_", "smallm",
    "kernel_peak", "kernel_quant_out", "kernel_splitk", "kernel_persistent",
    "nvjet", "cublas", "tcgen05", "wgmma",
)


def _is_torch_epilogue(nl: str) -> bool:
    if _is_standalone_quant(nl):
        return False
    if any(k in nl for k in _GEMM_SUBSTRINGS):
        return False
    return any(k in nl for k in (
        "at::native", "vectorized_elementwise", "unrolled_elementwise",
        "elementwise_kernel", "gelu", "silu_kernel", "add_kernel",
        "triton_poi_fused", "catarray", "copy_kernel", "direct_copy",
    ))


def _classify_tower_kernel(name: str) -> str:
    nl = name.lower()
    if _is_mem_op(nl):
        return "Other"
    if _is_standalone_quant(nl):
        return "Quant"
    if "fillfunctor" in nl:
        return "Other"
    if _is_torch_epilogue(nl):
        return "Epilogue_Torch"
    if any(k in nl for k in (
        "gemm", "cutlass", "cute", "nvjet", "cublas", "tcgen05", "wgmma",
        "deep_gemm", "dense_", "smallm", "kernel_peak", "kernel_quant_out",
        "kernel_splitk", "kernel_persistent", "splitk_reduce", "sm90",
        "sm100", "sm120", "linear_", "_kernel",
    )):
        return "GEMM"
    return "Other"


def _classify_qwen35_kernel(name: str, dense_names: set[str], moe_names: set[str]) -> str:
    nl = name.lower()
    if _is_mem_op(nl):
        return "Other"
    if _is_standalone_quant(nl):
        return "Quant"
    if any(k in nl for k in (
        "moe_routing", "moe_build", "moe_combine", "moe_topk", "router_topk",
        "build_slot", "prepare_args", "problem_shapes", "routing_compact",
        "combine_sm", "combine_kernel", "radixsort", "devicescan", "histogram",
        "build_sorted", "slot_tiles",
    )):
        return "MoE_Routing_Combine"
    if any(k in nl for k in (
        "moe_grouped", "m_grouped", "grouped_gemm", "moe_gemm", "slotgemm",
        "kernel_slot", "kernel_fused", "kernel_prefill",
    )):
        return "MoE_GEMM"
    if _is_torch_epilogue(nl) or "fillfunctor" in nl or "at::native::" in nl:
        return "Other"
    if name in moe_names and name not in dense_names:
        return "MoE_GEMM"
    if name in dense_names and name not in moe_names:
        return "Dense_GEMM"
    if any(k in nl for k in (
        "dense_", "smallm", "kernel_peak", "kernel_quant_out",
        "kernel_splitk", "kernel_persistent", "splitk_reduce",
        "nvjet", "cublas", "cutlass", "gemm", "deep_gemm", "cute", "_kernel",
    )):
        if name in moe_names:
            return "MoE_GEMM"
        return "Dense_GEMM"
    return "Other"


def _summarize_events(
    events: list[tuple[str, float, float, float]],
    prof_iters: int,
    categories: list[str],
    classifier,
) -> dict:
    by_cat_us = {c: 0.0 for c in categories}
    by_cat_calls = {c: 0 for c in categories}
    by_kern: dict[str, dict] = {}

    for name, _st, _en, dur in events:
        cat = classifier(name)
        if cat not in by_cat_us:
            cat = "Other"
        by_cat_us[cat] += dur
        by_cat_calls[cat] += 1
        rec = by_kern.get(name)
        if rec is None:
            by_kern[name] = {"name": name[:200], "category": cat, "calls": 1, "total_us": dur}
        else:
            rec["calls"] += 1
            rec["total_us"] += dur

    cupti_sum_us = sum(by_cat_us.values()) / prof_iters
    cupti_union_us = _union_duration_us(events) / prof_iters
    cat_us_per_pass = {c: round(v / prof_iters, 3) for c, v in by_cat_us.items()}
    cat_calls_per_pass = {c: round(v / prof_iters, 2) for c, v in by_cat_calls.items()}
    cat_pct = {
        c: round((100.0 * (v / prof_iters) / cupti_sum_us), 2) if cupti_sum_us > 0 else 0.0
        for c, v in by_cat_us.items()
    }

    top_kernels = sorted(by_kern.values(), key=lambda r: r["total_us"], reverse=True)[:25]
    top_formatted = [
        {
            "name": r["name"],
            "category": r["category"],
            "calls_per_pass": round(r["calls"] / prof_iters, 2),
            "total_us_per_pass": round(r["total_us"] / prof_iters, 3),
            "avg_us": round(r["total_us"] / max(r["calls"], 1), 3),
        }
        for r in top_kernels
    ]

    return {
        "cupti_sum_us": round(cupti_sum_us, 3),
        "cupti_union_us": round(cupti_union_us, 3),
        "pdl_overlap_us": round(max(0.0, cupti_sum_us - cupti_union_us), 3),
        "total_kernels_per_pass": round(sum(by_cat_calls.values()) / prof_iters, 2),
        "categories_us": cat_us_per_pass,
        "categories_pct": cat_pct,
        "categories_calls": cat_calls_per_pass,
        "top_kernels": top_formatted,
    }


# ---------------------------------------------------------------------------
# Workload A: Audio Tower 32-layer composite
# ---------------------------------------------------------------------------
def _run_audio_tower_worker(case: dict) -> dict:
    import torch
    import torch.nn.functional as F
    import fish_scales_ops as fso

    M = int(case["M"])
    mode = str(case["mode"])
    pdl_mode = str(case["pdl_mode"])
    sm_major, sm_minor = torch.cuda.get_device_capability(0)
    fmt = "bsfp8" if sm_major == 9 else "mxfp8"
    n_layers = 32

    _clock_warm_spin()
    torch.manual_seed(M * 1009 + 1280 * 17 + 32)
    x_1280 = torch.randn(M, 1280, dtype=torch.bfloat16, device="cuda") * 0.5
    x_conv = torch.randn(M, 7680, dtype=torch.bfloat16, device="cuda") * 0.5
    res_1280 = torch.randn(M, 1280, dtype=torch.bfloat16, device="cuda") * 0.5

    def prep_proj(n: int, k: int, has_bias: bool):
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") / (k ** 0.5)
        dw = fso.dense.prepare_weight(w, format=fmt)
        b = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1 if has_bias else None
        del w
        return dw, b

    # Build 32 distinct layers (~630 MB FP8 total -> naturally > 5x B300 L2, Cold-L2)
    layers = []
    for _ in range(n_layers):
        layers.append({
            "q": prep_proj(1280, 1280, True),
            "k": prep_proj(1280, 1280, True),
            "v": prep_proj(1280, 1280, True),
            "out_proj": prep_proj(1280, 1280, True),
            "fc1": prep_proj(5120, 1280, True),
            "fc2": prep_proj(1280, 5120, True),
        })
    head = {
        "conv_out": prep_proj(1280, 7680, False),
        "proj1": prep_proj(1280, 1280, True),
        "proj2": prep_proj(2048, 1280, True),
    }
    torch.cuda.synchronize()

    # Probe linear_quantized support for fso_best_fsoquant (served on sm_100/120, NotImplementedError on sm_90)
    use_linear_quantized = False
    if mode == "fso_best_fsoquant":
        try:
            xq_t, sx_t = fso.dense.quantize_activation(x_1280)
            dw_t, b_t = layers[0]["fc1"]
            fso.dense.linear_quantized(xq_t, dw_t, x_scale=sx_t, bias=b_t, activation="gelu_erf")
            torch.cuda.synchronize()
            use_linear_quantized = True
        except NotImplementedError:
            use_linear_quantized = False

    if mode == "fso_today":
        def tower_fn():
            h = x_1280
            for ly in layers:
                for kname in ("q", "k", "v"):
                    dw, b = ly[kname]
                    _ = fso.dense.linear(h, dw) + b
                dw, b = ly["out_proj"]
                h = (fso.dense.linear(h, dw) + b) + res_1280
                dw, b = ly["fc1"]
                fc1_y = F.gelu(fso.dense.linear(h, dw) + b, approximate="none")
                dw, b = ly["fc2"]
                h = (fso.dense.linear(fc1_y, dw) + b) + res_1280
            dw, _ = head["conv_out"]
            c = fso.dense.linear(x_conv, dw)
            dw, b = head["proj1"]
            p1 = F.gelu(fso.dense.linear(c, dw) + b, approximate="none")
            dw, b = head["proj2"]
            return fso.dense.linear(p1, dw) + b

    elif mode == "fso_epi":
        def tower_fn():
            h = x_1280
            for ly in layers:
                for kname in ("q", "k", "v"):
                    dw, b = ly[kname]
                    _ = fso.dense.linear(h, dw, bias=b)
                dw, b = ly["out_proj"]
                h = fso.dense.linear(h, dw, bias=b, residual=res_1280)
                dw, b = ly["fc1"]
                fc1_y = fso.dense.linear(h, dw, bias=b, activation="gelu_erf")
                dw, b = ly["fc2"]
                h = fso.dense.linear(fc1_y, dw, bias=b, residual=res_1280)
            dw, _ = head["conv_out"]
            c = fso.dense.linear(x_conv, dw)
            dw, b = head["proj1"]
            p1 = fso.dense.linear(c, dw, bias=b, activation="gelu_erf")
            dw, b = head["proj2"]
            return fso.dense.linear(p1, dw, bias=b)

    elif mode == "fso_best_fsoquant":
        def tower_fn():
            h = x_1280
            for ly in layers:
                xq, sx = fso.dense.quantize_activation(h)
                for kname in ("q", "k", "v"):
                    dw, b = ly[kname]
                    _ = fso.dense.linear(xq, dw, x_scale=sx, bias=b)
                dw, b = ly["out_proj"]
                h = fso.dense.linear(h, dw, bias=b, residual=res_1280)
                xq_f, sx_f = fso.dense.quantize_activation(h)
                dw1, b1 = ly["fc1"]
                dw2, b2 = ly["fc2"]
                if use_linear_quantized:
                    hq, sh = fso.dense.linear_quantized(xq_f, dw1, x_scale=sx_f, bias=b1, activation="gelu_erf")
                else:
                    fc1_y = fso.dense.linear(xq_f, dw1, x_scale=sx_f, bias=b1, activation="gelu_erf")
                    hq, sh = fso.dense.quantize_activation(fc1_y)
                h = fso.dense.linear(hq, dw2, x_scale=sh, bias=b2, residual=res_1280)
            dw, _ = head["conv_out"]
            c = fso.dense.linear(x_conv, dw)
            xq_p, sx_p = fso.dense.quantize_activation(c)
            dw1, b1 = head["proj1"]
            dw2, b2 = head["proj2"]
            if use_linear_quantized:
                hq_p, sh_p = fso.dense.linear_quantized(xq_p, dw1, x_scale=sx_p, bias=b1, activation="gelu_erf")
            else:
                p1_y = fso.dense.linear(xq_p, dw1, x_scale=sx_p, bias=b1, activation="gelu_erf")
                hq_p, sh_p = fso.dense.quantize_activation(p1_y)
            return fso.dense.linear(hq_p, dw2, x_scale=sh_p, bias=b2)

    else:
        raise ValueError(f"Unknown audio tower mode: {mode}")

    iters = 20 if M <= 533 else 15
    g, graph_us, rounds_us = _capture_and_time_graph(tower_fn, warmup=8, iters=iters, repeats=3)
    prof_iters = 5
    events, cupti_source = _profile_cuda_events(g, tower_fn, prof_iters=prof_iters)
    del g
    torch.cuda.synchronize()

    cats = ["GEMM", "Quant", "Epilogue_Torch", "Other"]
    summary = _summarize_events(events, prof_iters, cats, _classify_tower_kernel)
    return {
        "workload": "audio_tower_32l",
        "M": M,
        "mode": mode,
        "pdl_mode": pdl_mode,
        "pdl_disabled": os.environ.get("FSO_DISABLE_PDL", "0") == "1",
        "format": fmt,
        "layers": n_layers,
        "linear_quantized_used": use_linear_quantized if mode == "fso_best_fsoquant" else None,
        "graph_us": round(graph_us, 3),
        "graph_ms": round(graph_us / 1000.0, 4),
        "graph_rounds_us": [round(x, 3) for x in rounds_us],
        "cupti_source": cupti_source,
        "fso_version": getattr(fso, "__version__", None),
        "fso_file": os.path.dirname(os.path.abspath(fso.__file__)),
        **summary,
    }


# ---------------------------------------------------------------------------
# Workload B: Qwen3.5-35B-A3B 40-layer operator chain
# ---------------------------------------------------------------------------
def _make_moe_routing(M: int, E_local: int, topk: int, routing: str, live: int | None, ep_size: int, seed: int):
    import torch

    if routing == "padded":
        B, L = M, int(live)
        ids_live, w_live = _make_moe_routing(L, E_local, topk, "uniform", None, ep_size, seed)
        ids = torch.full((B, topk), -1, dtype=torch.int32, device="cuda")
        ws = torch.zeros((B, topk), dtype=torch.float32, device="cuda")
        ids[:L] = ids_live
        ws[:L] = w_live
        return ids, ws
    if ep_size > 1:
        E_global = E_local * ep_size
        ids, ws = _make_moe_routing(M, E_global, topk, "uniform", None, 1, seed)
        mask = ids >= E_local
        ids = ids.masked_fill(mask, -1)
        ws = ws.masked_fill(mask, 0.0)
        return ids, ws
    g = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(M, E_local, generator=g, device="cuda")
    idx = scores.topk(topk, dim=-1).indices.to(torch.int32)
    raw = torch.rand(M, topk, generator=g, device="cuda") + 0.1
    ws = (raw / raw.sum(dim=-1, keepdim=True)).to(torch.float32)
    return idx.contiguous(), ws.contiguous()


def _parse_llm_case(spec: str) -> tuple[str, int, str, int | None]:
    if spec.startswith("padded_"):
        _, b_s, l_s = spec.split("_")
        return spec, int(b_s), "padded", int(l_s)
    m = int(spec)
    return f"M{m}", m, "uniform", None


def _run_qwen35_worker(case: dict) -> dict:
    import torch
    import torch.nn.functional as F
    import fish_scales_ops as fso

    case_id = str(case["case_id"])
    M = int(case["M"])
    routing = str(case["routing"])
    live = case.get("live")
    llm_tp = int(case.get("llm_tp", 1))
    pdl_mode = str(case["pdl_mode"])

    props = torch.cuda.get_device_properties(0)
    sm_major, _sm_minor = torch.cuda.get_device_capability(0)
    l2_bytes = int(props.L2_cache_size)
    vram_bytes = int(props.total_memory)
    fmt = "bsfp8" if sm_major == 9 else "mxfp8"

    # Qwen3.5-35B-A3B geometry
    n_layers = 40
    H = 2048
    I_moe = 512
    I_shared = 512
    topk = 8
    E_global = 256
    ep_size = llm_tp
    E_local = E_global // ep_size

    wqkv_n = 9216 // llm_tp
    wo_k = 4096 // llm_tp
    gdn_in_n = 12288 // llm_tp
    gdn_out_k = 4096 // llm_tp

    _clock_warm_spin()
    torch.manual_seed(M * 1009 + 3535)

    x_h = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.1
    x_wo = torch.randn(M, wo_k, dtype=torch.bfloat16, device="cuda") * 0.1
    x_gdn_out = torch.randn(M, gdn_out_k, dtype=torch.bfloat16, device="cuda") * 0.1

    def prep_dense(n: int, k: int):
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") / (k ** 0.5)
        dw = fso.dense.prepare_weight(w, format=fmt)
        del w
        return dw

    # Allocate full 10 full-attn + 30 GDN + 40 shared dense weights (~1.4 GB at TP1 -> Cold-L2)
    attn_layers = [(prep_dense(wqkv_n, H), prep_dense(H, wo_k)) for _ in range(10)]
    gdn_layers = [(prep_dense(gdn_in_n, H), prep_dense(H, gdn_out_k)) for _ in range(30)]

    # Shared expert weights (40 distinct layers)
    shared_layers = []
    if sm_major == 9:
        try:
            _silu_mul = torch.compile(lambda gu: F.silu(gu.chunk(2, dim=-1)[0]) * gu.chunk(2, dim=-1)[1],
                                      mode="default", dynamic=False)
        except Exception:
            def _silu_mul(gu):
                g_, u_ = gu.chunk(2, dim=-1)
                return F.silu(g_) * u_

        for _ in range(n_layers):
            w13s = torch.randn(2 * I_shared, H, dtype=torch.bfloat16, device="cuda") / (H ** 0.5)
            w2s = torch.randn(H, I_shared, dtype=torch.bfloat16, device="cuda") / (I_shared ** 0.5)
            w13sq, s13s = fso.compat.quantize_128x128_fp8(w13s)
            w2sq, s2s = fso.compat.quantize_128x128_fp8(w2s)
            del w13s, w2s
            shared_layers.append((w13sq, s13s, w2sq, s2s))

        def run_shared(x_in, sh):
            w13sq, s13s, w2sq, s2s = sh
            xq, sx = fso.compat.quantize_1x128_fp8(x_in, use_ue8m0=False)
            gu = fso.compat.linear_fp8(xq, w13sq, sx, s13s)
            h_s = _silu_mul(gu)
            hq, sh_s = fso.compat.quantize_1x128_fp8(h_s, use_ue8m0=False)
            return fso.compat.linear_fp8(hq, w2sq, sh_s, s2s)
    else:
        for _ in range(n_layers):
            w13s = torch.randn(2 * I_shared, H, dtype=torch.bfloat16, device="cuda") / (H ** 0.5)
            w2s = torch.randn(H, I_shared, dtype=torch.bfloat16, device="cuda") / (I_shared ** 0.5)
            w13sq, s13s = fso.compat.quantize_1x32_fp8(w13s)
            w2sq, s2s = fso.compat.quantize_1x32_fp8(w2s)
            del w13s, w2s
            shared_layers.append((w13sq, s13s, w2sq, s2s))

        def run_shared(x_in, sh):
            w13sq, s13s, w2sq, s2s = sh
            xq, sx = fso.compat.quantize_1x32_fp8(x_in)
            gu = fso.compat.linear_mxfp8(xq, w13sq, sx, s13s)
            hq, sh_s = fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu)
            return fso.compat.linear_mxfp8(hq, w2sq, sh_s, s2s)

    # Routed MoE weights: size R_moe for Cold-L2 while respecting VRAM headroom
    eff_live = int(live) if routing == "padded" else M
    est_active_e = min(E_local, max(1, int(round(E_local * (1.0 - (1.0 - topk / max(E_global, 1)) ** eff_live)))))
    bytes_per_expert = (2 * I_moe * H + H * I_moe) * 33 // 32
    active_moe_bytes = max(1, est_active_e * bytes_per_expert)
    one_copy_bytes = E_local * bytes_per_expert
    want_r = max(2, int(math.ceil(2.0 * l2_bytes / active_moe_bytes)))
    # Keep MoE weight ring <= 35% of VRAM (and <= 16 copies / <= 40 layers)
    max_r_vram = max(2, int((0.35 * vram_bytes) // max(one_copy_bytes, 1)))
    R_moe = min(n_layers, 16, max_r_vram, want_r)

    moe_ring = []
    for r_i in range(R_moe):
        torch.manual_seed(42 + E_local + r_i * 101)
        w13 = (torch.randn(E_local, 2 * I_moe, H, dtype=torch.bfloat16, device="cuda") / (H ** 0.5)).contiguous()
        w2 = (torch.randn(E_local, H, I_moe, dtype=torch.bfloat16, device="cuda") / (I_moe ** 0.5)).contiguous()
        if sm_major == 9:
            w13_q, sw13_q = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w13)
            w2_q, sw2_q = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w2)
            moe_ring.append((w13_q, sw13_q, w2_q, sw2_q))
        else:
            moe_ring.append(fso.moe.prepare_experts(w13, w2, format="mxfp8"))
        del w13, w2

    # Per-layer deterministic routing draws
    layer_routings = [
        _make_moe_routing(M, E_local, topk, routing, live, ep_size, seed=M * 7919 + 3 + l_i * 997)
        for l_i in range(n_layers)
    ]
    torch.cuda.synchronize()

    def run_routed(x_in, exp_obj, ids_in, ws_in):
        if sm_major == 9:
            w13_q, sw13_q, w2_q, sw2_q = exp_obj
            return fso.compat.moe_layer_fp8_sm90(x_in, w13_q, sw13_q, w2_q, sw2_q, ids_in, ws_in)
        return fso.moe.layer(x_in, exp_obj, ids_in, ws_in)

    # Full 40-layer chain (3:1 GDN : Full-Attention interleaved, matching Qwen3.5)
    def chain_fn():
        attn_i = 0
        gdn_i = 0
        out = x_h
        for l_i in range(n_layers):
            if l_i % 4 == 3:
                dw_qkv, dw_o = attn_layers[attn_i]
                attn_i += 1
                _ = fso.dense.linear(x_h, dw_qkv)
                _ = fso.dense.linear(x_wo, dw_o)
            else:
                dw_in, dw_out = gdn_layers[gdn_i]
                gdn_i += 1
                _ = fso.dense.linear(x_h, dw_in)
                _ = fso.dense.linear(x_gdn_out, dw_out)
            ids_l, ws_l = layer_routings[l_i]
            y_r = run_routed(x_h, moe_ring[l_i % R_moe], ids_l, ws_l)
            y_s = run_shared(x_h, shared_layers[l_i])
            out = y_r + y_s
        return out

    iters = 5 if M >= 4096 else (15 if M >= 256 else 25)
    warmup = 4 if M >= 4096 else 8
    g, graph_us, rounds_us = _capture_and_time_graph(chain_fn, warmup=warmup, iters=iters, repeats=3)

    prof_iters = 2 if M >= 4096 else 3
    events, cupti_source = _profile_cuda_events(g, chain_fn, prof_iters=prof_iters)
    del g
    torch.cuda.synchronize()

    # Symbol discovery pass (1 call each) so generic kernel names classify cleanly
    def _one_dense():
        fso.dense.linear(x_h, attn_layers[0][0])
        fso.dense.linear(x_wo, attn_layers[0][1])
        fso.dense.linear(x_h, gdn_layers[0][0])
        fso.dense.linear(x_gdn_out, gdn_layers[0][1])
        run_shared(x_h, shared_layers[0])

    def _one_moe():
        ids0, ws0 = layer_routings[0]
        run_routed(x_h, moe_ring[0], ids0, ws0)

    dense_names = _discover_kernel_names(_one_dense)
    moe_names = _discover_kernel_names(_one_moe)

    cats = ["Dense_GEMM", "MoE_GEMM", "MoE_Routing_Combine", "Quant", "Other"]
    summary = _summarize_events(
        events, prof_iters, cats,
        lambda nm: _classify_qwen35_kernel(nm, dense_names, moe_names),
    )

    return {
        "workload": "qwen35_35a3_40l",
        "case_id": case_id,
        "M": M,
        "routing": routing,
        "live": live,
        "llm_tp": llm_tp,
        "E_local": E_local,
        "R_moe_copies": R_moe,
        "pdl_mode": pdl_mode,
        "pdl_disabled": os.environ.get("FSO_DISABLE_PDL", "0") == "1",
        "format": fmt,
        "layers": n_layers,
        "graph_us": round(graph_us, 3),
        "graph_ms": round(graph_us / 1000.0, 4),
        "per_layer_us": round(graph_us / n_layers, 3),
        "graph_rounds_us": [round(x, 3) for x in rounds_us],
        "cupti_source": cupti_source,
        "fso_version": getattr(fso, "__version__", None),
        "fso_file": os.path.dirname(os.path.abspath(fso.__file__)),
        **summary,
    }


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


def _run_worker_subproc(task: dict, pdl_mode: str, timeout_s: int = 900) -> dict:
    env = dict(os.environ)
    if pdl_mode == "pdl_off":
        env["FSO_DISABLE_PDL"] = "1"
    else:
        env.pop("FSO_DISABLE_PDL", None)
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--worker"],
        input=json.dumps(task) + "\n",
        capture_output=True, text=True, env=env, timeout=timeout_s,
    )
    line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), None)
    if line is None:
        return dict(task, error=(proc.stderr or f"worker rc={proc.returncode}")[-400:])
    return json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="auto", help="Label (h200, b300, 5090, or auto)")
    ap.add_argument("--llm-tp", type=int, choices=(1, 2), default=1,
                    help="TP/EP shard factor for Qwen3.5-35B-A3B (default: 1 = full shapes)")
    ap.add_argument("--workloads", default="audio_tower_32l,qwen35_35a3_40l")
    ap.add_argument("--tower-ms", default="78,533,1079")
    ap.add_argument("--tower-modes", default="fso_today,fso_epi,fso_best_fsoquant")
    ap.add_argument("--llm-cases", default="1,256,4096,padded_256_1")
    ap.add_argument("--pdl-modes", default="pdl_on,pdl_off")
    ap.add_argument("--out", required=False, default=None, help="Output JSON path")
    ap.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.probe:
        import torch
        import fish_scales_ops as fso

        cap = torch.cuda.get_device_capability(0)
        props = torch.cuda.get_device_properties(0)
        sys.stdout.write(json.dumps({
            "device": torch.cuda.get_device_name(0),
            "sm": int(cap[0]) * 10 + int(cap[1]),
            "l2_bytes": int(props.L2_cache_size),
            "vram_bytes": int(props.total_memory),
            "torch": str(torch.__version__),
            "fso_version": getattr(fso, "__version__", None),
            "fso_file": os.path.dirname(os.path.abspath(fso.__file__)),
        }) + "\n")
        sys.stdout.flush()
        return

    if args.worker:
        task = json.loads(sys.stdin.read())
        try:
            if task["workload"] == "audio_tower_32l":
                res = _run_audio_tower_worker(task)
            elif task["workload"] == "qwen35_35a3_40l":
                res = _run_qwen35_worker(task)
            else:
                raise ValueError(f"Unknown workload: {task['workload']}")
        except Exception as e:
            res = dict(task, error=f"{type(e).__name__}: {str(e)[:400]}")
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()
        return

    probe = _probe_device()
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    tower_ms = [int(x) for x in args.tower_ms.split(",") if x.strip()]
    tower_modes = [x.strip() for x in args.tower_modes.split(",") if x.strip()]
    llm_cases = [_parse_llm_case(x.strip()) for x in args.llm_cases.split(",") if x.strip()]
    pdl_modes = [x.strip() for x in args.pdl_modes.split(",") if x.strip()]

    report = {
        "meta": {
            "machine": args.machine,
            "llm_tp": args.llm_tp,
            "pdl_modes": pdl_modes,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "methodology_note": (
                "DD-931 CUPTI torch.profiler accounting: pdl_on captures production wall-clock graph_us "
                "with PDL enabled (where per-kernel CUPTI durations include griddepcontrol.wait time and "
                "overlapping kernels can make cupti_sum_us > graph_us); pdl_off (FSO_DISABLE_PDL=1) "
                "isolates pure per-kernel compute time without PDL wait time."
            ),
            **probe,
        },
        "audio_tower_32l": [],
        "qwen35_35a3_40l": [],
    }

    def _save():
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(report, f, indent=2)

    print(
        f"# CUPTI Breakdown: {probe['device']} (sm_{probe['sm']})  "
        f"fso={probe.get('fso_version')} ({probe.get('fso_file')})  llm_tp={args.llm_tp}",
        flush=True,
    )
    t0 = time.time()

    if "audio_tower_32l" in workloads:
        for M in tower_ms:
            for mode in tower_modes:
                for pdl_mode in pdl_modes:
                    if mode == "fso_best_fsoquant" and int(probe["sm"]) < 100:
                        res = {
                            "workload": "audio_tower_32l",
                            "M": M,
                            "mode": mode,
                            "pdl_mode": pdl_mode,
                            "na": "linear_quantized not supported on sm_90",
                        }
                        report["audio_tower_32l"].append(res)
                        _save()
                        print(
                            f"[tower M={M:4d} {mode:<17s} {pdl_mode:<7s}] n/a (linear_quantized not supported on sm_90)",
                            flush=True,
                        )
                        continue
                    task = {"workload": "audio_tower_32l", "M": M, "mode": mode, "pdl_mode": pdl_mode}
                    res = _run_worker_subproc(task, pdl_mode)
                    report["audio_tower_32l"].append(res)
                    _save()
                    if "graph_us" in res:
                        cats = " ".join(f"{k}={v:.0f}" for k, v in res["categories_us"].items())
                        print(
                            f"[tower M={M:4d} {mode:<17s} {pdl_mode:<7s}] "
                            f"graph={res['graph_us']:8.1f}us  cupti_sum={res['cupti_sum_us']:8.1f}us  "
                            f"{cats}  (t={time.time()-t0:.0f}s)",
                            flush=True,
                        )
                    else:
                        print(
                            f"[tower M={M:4d} {mode:<17s} {pdl_mode:<7s}] ERR: {res.get('error', '?')[:120]}",
                            flush=True,
                        )

    if "qwen35_35a3_40l" in workloads:
        for cid, M, routing, live in llm_cases:
            for pdl_mode in pdl_modes:
                task = {
                    "workload": "qwen35_35a3_40l",
                    "case_id": cid,
                    "M": M,
                    "routing": routing,
                    "live": live,
                    "llm_tp": args.llm_tp,
                    "pdl_mode": pdl_mode,
                }
                res = _run_worker_subproc(task, pdl_mode)
                report["qwen35_35a3_40l"].append(res)
                _save()
                if "graph_us" in res:
                    cats = " ".join(f"{k}={v:.0f}" for k, v in res["categories_us"].items())
                    print(
                        f"[qwen35 {cid:<12s} {pdl_mode:<7s}] "
                        f"graph={res['graph_ms']:7.3f}ms ({res['per_layer_us']:7.1f}us/L)  "
                        f"cupti_sum={res['cupti_sum_us']/1000.0:7.3f}ms  {cats}  (t={time.time()-t0:.0f}s)",
                        flush=True,
                    )
                else:
                    print(
                        f"[qwen35 {cid:<12s} {pdl_mode:<7s}] ERR: {res.get('error', '?')[:120]}",
                        flush=True,
                    )

    _save()
    if args.out:
        print(f"# Saved CUPTI breakdown JSON to {args.out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
