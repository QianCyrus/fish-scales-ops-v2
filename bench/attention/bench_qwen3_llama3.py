"""MXFP8 attention bench against torch SDPA on production GQA shapes.

Covers prefill (mxfp8_attn_fwd) and decode (mxfp8_decode_paged) on the
Llama-3 / Qwen2 / Qwen3 GQA configurations using Cold-L2 KV+Q+O rotation
(R * unit_bytes >= 3 * L2 where VRAM allows, explicit ``l2_hot`` otherwise),
multi-call CUDA-Graph capture+replay with post-capture mutation verification,
same-session ``copy_floor_gbps`` and empty-graph launch floor, nominal boost
``mfu_boost_pct`` (with diagnostic ``mfu_live_pct`` + ``live_sm_mhz``), and
isolated worker subprocesses (parent never initializes CUDA).

Reproduce:
    python bench/attention/bench_qwen3_llama3.py --out runs/attn-<tag>.jsonl

Default models (H_q / H_kv / D):
    Llama3-8B    32 /  8 / 128   gqa=4
    Llama3-70B   64 /  8 / 128   gqa=8
    Qwen3-4B     32 /  8 / 128   gqa=4
    Qwen3-32B    64 /  8 / 128   gqa=8
    Qwen2-72B    64 /  8 / 128   gqa=8
    D=256-GQA4   16 /  4 / 256   gqa=4
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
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
    ("Llama3-8B",  32, 8, 128),
    ("Llama3-70B", 64, 8, 128),
    ("Qwen3-4B",   32, 8, 128),
    ("Qwen3-32B",  64, 8, 128),
    ("Qwen2-72B",  64, 8, 128),
    # D=256 — dedicated dispatch (Bc=32, 1 CTA/SM for prefill; kStages=1 decode).
    ("D=256-GQA4", 16, 4, 256),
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


def _inject_outliers(t, *, channel_dim: int = -1,
                     channel_frac: float = 0.05, channel_scale: float = 20.0,
                     element_frac: float = 0.003, element_scale: float = 8.0,
                     seed: int = 0):
    """Stress MXFP8 1x32 quantization by injecting realistic outliers."""
    import torch

    g = torch.Generator(device=t.device).manual_seed(seed)
    if channel_dim < 0:
        channel_dim += t.dim()
    K = t.size(channel_dim)
    n_channels = max(1, int(K * channel_frac))
    chan_ids = torch.randperm(K, generator=g, device=t.device)[:n_channels]
    idx = [slice(None)] * t.dim()
    idx[channel_dim] = chan_ids
    t = t.clone()
    t[tuple(idx)] = (t[tuple(idx)].float() * channel_scale).to(t.dtype)
    mask = torch.rand(t.shape, generator=g, device=t.device) < element_frac
    t = torch.where(mask, (t.float() * element_scale).to(t.dtype), t)
    return t


def _effective_iters(base_iters: int, rotations: int, is_prefill: bool = False) -> int:
    if is_prefill:
        return max(3, min(int(base_iters), max(3, (int(base_iters) * 2) // max(rotations, 1))))
    if rotations <= 8:
        return max(10, int(base_iters))
    return max(4, min(int(base_iters), max(4, (int(base_iters) * 8) // rotations)))


def bench_prefill_worker(cell: dict) -> dict:
    import torch
    import torch.nn.functional as F
    import fish_scales_ops as fso
    from fish_scales_ops.attention.backends import sm120_mxfp8 as fwd_bk

    _clock_warm_spin()
    model = str(cell["model"])
    B = int(cell["B"])
    S = int(cell["S"])
    H_q = int(cell["H_q"])
    H_kv = int(cell["H_kv"])
    D = int(cell["D"])
    causal = bool(cell["causal"])
    inject_outliers = bool(cell.get("outliers", False))
    iters = int(cell.get("iters", 30))
    repeats = int(cell.get("repeats", 3))

    spec = get_gpu_spec()
    l2_bytes = int(cell.get("l2_bytes") or spec.l2_bytes)
    peak_dram_gbps = float(cell.get("peak_dram_gbps") or spec.peak_dram_gbps)
    copy_floor_gbps = float(cell["copy_floor_gbps"]) if cell.get("copy_floor_gbps") else float(measure_copy_floor_gbps())
    launch_floor = cell.get("launch_floor")
    if not isinstance(launch_floor, dict):
        launch_floor = measure_empty_graph_launch_floor_us()

    torch.manual_seed(B * 31 + S * 13 + H_q + D)
    q = torch.randn(B, S, H_q, D, dtype=torch.bfloat16, device="cuda") * 0.5
    k = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device="cuda") * 0.5
    v = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device="cuda") * 0.5
    if inject_outliers:
        q = _inject_outliers(q, channel_dim=-1, seed=S * 31 + H_q)
        k = _inject_outliers(k, channel_dim=-1, seed=S * 31 + H_kv + 11)
        v = _inject_outliers(v, channel_dim=-1, seed=S * 31 + H_kv + 23)
    softmax_scale = 1.0 / math.sqrt(D)

    q_fp8, q_sc = fwd_bk.pre_quantize_q(q)
    k_fp8, k_sc = fwd_bk.pre_quantize_k(k)
    v_fp8, v_sc = fwd_bk.pre_quantize_v(v)

    rep = H_q // H_kv
    kE = k.repeat_interleave(rep, dim=2)
    vE = v.repeat_interleave(rep, dim=2)
    qH = q.transpose(1, 2).contiguous()
    kH = kE.transpose(1, 2).contiguous()
    vH = vE.transpose(1, 2).contiguous()
    del kE, vE, q, k, v

    # Accuracy reference (eager)
    mxfp8_out = fwd_bk.mxfp8_fwd(
        q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc,
        softmax_scale=softmax_scale, causal=causal,
    )
    sdpa_out = F.scaled_dot_product_attention(
        qH, kH, vH, is_causal=causal, scale=softmax_scale
    ).transpose(1, 2).contiguous()
    torch.cuda.synchronize()
    cos = float(F.cosine_similarity(mxfp8_out.double().flatten(), sdpa_out.double().flatten(), dim=0).item())
    cos = max(-1.0, min(1.0, cos))
    del mxfp8_out, sdpa_out
    torch.cuda.empty_cache()

    q_bytes = int(q_fp8.numel() * q_fp8.element_size() + q_sc.numel() * q_sc.element_size())
    kv_bytes = int(
        k_fp8.numel() * k_fp8.element_size() + k_sc.numel() * k_sc.element_size()
        + v_fp8.numel() * v_fp8.element_size() + v_sc.numel() * v_sc.element_size()
    )
    o_bytes = int(B * S * H_q * D * 2)
    total_io_bytes = q_bytes + kv_bytes + o_bytes

    # 1. Cold-L2 Multi-Call CUDA Graph for FSO MXFP8 Prefill (KV + Q + O rotated via outs_holder)
    free_bytes, _ = torch.cuda.mem_get_info()
    R = compute_cold_rotations(
        total_io_bytes,
        l2_bytes,
        target_mult=3.0,
        max_r=64,
        full_copy_bytes=total_io_bytes + 2 * o_bytes,
        vram_budget_bytes=int(free_bytes * 0.45),
        min_graph_calls=4,
    )
    cold_bytes = R * total_io_bytes

    q_fp8_slots = [q_fp8] + [clone_preserve_layout(q_fp8) for _ in range(R - 1)]
    q_sc_slots = [q_sc] + [clone_preserve_layout(q_sc) for _ in range(R - 1)]
    k_fp8_slots = [k_fp8] + [clone_preserve_layout(k_fp8) for _ in range(R - 1)]
    k_sc_slots = [k_sc] + [clone_preserve_layout(k_sc) for _ in range(R - 1)]
    v_fp8_slots = [v_fp8] + [clone_preserve_layout(v_fp8) for _ in range(R - 1)]
    v_sc_slots = [v_sc] + [clone_preserve_layout(v_sc) for _ in range(R - 1)]

    def _make_fso_slot(idx: int):
        qf, qs = q_fp8_slots[idx], q_sc_slots[idx]
        kf, ks = k_fp8_slots[idx], k_sc_slots[idx]
        vf, vs = v_fp8_slots[idx], v_sc_slots[idx]
        return lambda: fwd_bk.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=softmax_scale, causal=causal)

    fso_fns = [_make_fso_slot(i) for i in range(R)]

    def _mutate_fso():
        for qf in q_fp8_slots:
            qf.view(torch.uint8).bitwise_xor_(0x80)

    fso_iters = _effective_iters(iters, R, is_prefill=True)
    tr_fso = time_cudagraph(
        fso_fns,
        warmup_eager=3,
        warmup_graph=2,
        iters=fso_iters,
        rounds=repeats,
        mutate_verify_fn=_mutate_fso,
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    mxfp8_us = float(tr_fso.us)

    del (
        fso_fns,
        q_fp8_slots, q_sc_slots, k_fp8_slots, k_sc_slots, v_fp8_slots, v_sc_slots,
        q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc,
    )
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Cold-L2 Multi-Call CUDA Graph for SDPA BF16 reference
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
        max_r=32,
        full_copy_bytes=sdpa_unit_bytes + 2 * o_bytes,
        vram_budget_bytes=int(free_bytes2 * 0.40),
        min_graph_calls=4,
    )
    sdpa_cold_bytes = R_sdpa * sdpa_unit_bytes
    qH_slots = [qH] + [clone_preserve_layout(qH) for _ in range(R_sdpa - 1)]
    kH_slots = [kH] + [clone_preserve_layout(kH) for _ in range(R_sdpa - 1)]
    vH_slots = [vH] + [clone_preserve_layout(vH) for _ in range(R_sdpa - 1)]

    def _make_sdpa_slot(idx: int):
        qi, ki, vi = qH_slots[idx], kH_slots[idx], vH_slots[idx]
        return lambda: F.scaled_dot_product_attention(qi, ki, vi, is_causal=causal, scale=softmax_scale)

    sdpa_fns = [_make_sdpa_slot(i) for i in range(R_sdpa)]

    def _mutate_sdpa():
        for qi in qH_slots:
            qi.mul_(-1.0)

    sdpa_iters = _effective_iters(iters, R_sdpa, is_prefill=True)
    tr_sdpa = time_cudagraph(
        sdpa_fns,
        warmup_eager=2,
        warmup_graph=2,
        iters=sdpa_iters,
        rounds=repeats,
        mutate_verify_fn=_mutate_sdpa,
        cold_bytes=sdpa_cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=False,
    )
    sdpa_us = float(tr_sdpa.us)

    # FLOPs: 4 * B * S^2 * H_q * D (halved for causal)
    flops = 4.0 * B * S * S * H_q * D * (0.5 if causal else 1.0)
    mxfp8_tf = flops / (mxfp8_us * 1e6)
    sdpa_tf = flops / (sdpa_us * 1e6)

    live_sm = tr_fso.telemetry.sm_mhz if tr_fso.telemetry else None
    empty_multi_us = launch_floor.get("multi_call_per_node_us")
    roof = evaluate_roofline(
        mxfp8_us,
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
        "mode": "prefill",
        "model": model,
        "B": B,
        "S": S,
        "H_q": H_q,
        "H_kv": H_kv,
        "D": D,
        "causal": causal,
        "mxfp8_us": round(mxfp8_us, 4),
        "mxfp8_rounds_us": tr_fso.rounds_us,
        "mxfp8_tf": round(mxfp8_tf, 3),
        "sdpa_us": round(sdpa_us, 4),
        "sdpa_tf": round(sdpa_tf, 3),
        "speedup": round(sdpa_us / mxfp8_us, 4),
        "cos": round(cos, 6),
        "total_io_bytes": total_io_bytes,
        "rotations": int(R),
        "sdpa_rotations": int(R_sdpa),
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
        "sdpa_replay_ok": tr_sdpa.replay_ok,
        "fso_version": getattr(fso, "__version__", None),
        "fso_file": os.path.dirname(os.path.abspath(fso.__file__)),
    }


def bench_decode_worker(cell: dict) -> dict:
    import torch
    import torch.nn.functional as F
    import fish_scales_ops as fso
    from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk

    _clock_warm_spin()
    model = str(cell["model"])
    B = int(cell["B"])
    KV = int(cell["KV"])
    H_q = int(cell["H_q"])
    H_kv = int(cell["H_kv"])
    D = int(cell["D"])
    inject_outliers = bool(cell.get("outliers", False))
    iters = int(cell.get("iters", 50))
    repeats = int(cell.get("repeats", 3))

    spec = get_gpu_spec()
    l2_bytes = int(cell.get("l2_bytes") or spec.l2_bytes)
    peak_dram_gbps = float(cell.get("peak_dram_gbps") or spec.peak_dram_gbps)
    copy_floor_gbps = float(cell["copy_floor_gbps"]) if cell.get("copy_floor_gbps") else float(measure_copy_floor_gbps())
    launch_floor = cell.get("launch_floor")
    if not isinstance(launch_floor, dict):
        launch_floor = measure_empty_graph_launch_floor_us()

    page_size = 64 if D in (64, 128) else 128
    if KV % page_size != 0:
        raise ValueError(f"KV={KV} must be a multiple of page_size={page_size}")
    num_pages = KV // page_size

    torch.manual_seed(B * 31 + KV * 13 + H_q + D)
    q = torch.randn(B, H_q, D, dtype=torch.bfloat16, device="cuda") * 0.5
    k_full = torch.randn(B, KV, H_kv, D, dtype=torch.bfloat16, device="cuda") * 0.5
    v_full = torch.randn(B, KV, H_kv, D, dtype=torch.bfloat16, device="cuda") * 0.5
    if inject_outliers:
        q = _inject_outliers(q, channel_dim=-1, seed=KV * 31 + H_q)
        k_full = _inject_outliers(k_full, channel_dim=-1, seed=KV * 31 + H_kv + 11)
        v_full = _inject_outliers(v_full, channel_dim=-1, seed=KV * 31 + H_kv + 23)
    softmax_scale = 1.0 / math.sqrt(D)

    q_fp8, q_sc = dec_bk.quantize_q_grouped(q, H_kv)
    K_cache, k_chan_scale, V_cache, v_chan_scale = dec_bk.quantize_kv_to_paged(
        k_full, v_full, page_size
    )
    K_pool = K_cache.reshape(B * num_pages, page_size, H_kv, D).contiguous()
    V_pool = V_cache.reshape(B * num_pages, D, H_kv, page_size).contiguous()
    del K_cache, V_cache
    block_table = torch.arange(B * num_pages, dtype=torch.int32, device="cuda").reshape(B, num_pages)
    seq_lens = torch.full((B,), KV, dtype=torch.int32, device="cuda")

    # Separate plan for accuracy reference
    plan_check = dec_bk.plan_decode_paged(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=num_pages)
    mxfp8_out = plan_check.run(
        q_fp8, q_sc, K_pool, k_chan_scale, V_pool, v_chan_scale,
        block_table, seq_lens, softmax_scale=softmax_scale,
    )
    rep = H_q // H_kv
    qH = q.unsqueeze(1).transpose(1, 2).contiguous()
    kH = k_full.repeat_interleave(rep, dim=2).transpose(1, 2).contiguous()
    vH = v_full.repeat_interleave(rep, dim=2).transpose(1, 2).contiguous()
    del q, k_full, v_full
    sdpa_out = F.scaled_dot_product_attention(qH, kH, vH, scale=softmax_scale).transpose(1, 2).squeeze(1).contiguous()
    torch.cuda.synchronize()
    cos = float(F.cosine_similarity(mxfp8_out.double().flatten(), sdpa_out.double().flatten(), dim=0).item())
    cos = max(-1.0, min(1.0, cos))
    del plan_check, mxfp8_out, sdpa_out
    torch.cuda.empty_cache()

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

    # 1. Cold-L2 Multi-Call CUDA Graph for FSO Decode (separate fresh plan_graph)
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
    K_slots = [K_pool] + [clone_preserve_layout(K_pool) for _ in range(R - 1)]
    kcs_slots = [k_chan_scale] + [clone_preserve_layout(k_chan_scale) for _ in range(R - 1)]
    V_slots = [V_pool] + [clone_preserve_layout(V_pool) for _ in range(R - 1)]
    vcs_slots = [v_chan_scale] + [clone_preserve_layout(v_chan_scale) for _ in range(R - 1)]
    bt_slots = [block_table] + [clone_preserve_layout(block_table) for _ in range(R - 1)]
    sl_slots = [seq_lens] + [clone_preserve_layout(seq_lens) for _ in range(R - 1)]
    out_slots = [torch.empty(B, H_q, D, dtype=torch.bfloat16, device="cuda") for _ in range(R)]

    plan_graph = dec_bk.plan_decode_paged(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=num_pages)

    def _make_fso_slot(idx: int):
        qf, qs = q_fp8_slots[idx], q_sc_slots[idx]
        kp, kc = K_slots[idx], kcs_slots[idx]
        vp, vc = V_slots[idx], vcs_slots[idx]
        bt, sl, ob = bt_slots[idx], sl_slots[idx], out_slots[idx]
        return lambda: plan_graph.run(qf, qs, kp, kc, vp, vc, bt, sl, softmax_scale=softmax_scale, out=ob)

    fso_fns = [_make_fso_slot(i) for i in range(R)]

    def _mutate_fso():
        for qf in q_fp8_slots:
            qf.view(torch.uint8).bitwise_xor_(0x80)

    fso_iters = _effective_iters(iters, R, is_prefill=False)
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
    mxfp8_us = float(tr_fso.us)

    del (
        fso_fns, plan_graph,
        q_fp8_slots, q_sc_slots, K_slots, kcs_slots, V_slots, vcs_slots, bt_slots, sl_slots, out_slots,
        q_fp8, q_sc, K_pool, k_chan_scale, V_pool, v_chan_scale, block_table, seq_lens,
    )
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Cold-L2 Multi-Call CUDA Graph for SDPA reference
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
        max_r=256,
        full_copy_bytes=sdpa_unit_bytes + 2 * o_bytes,
        vram_budget_bytes=int(free_bytes2 * 0.40),
        min_graph_calls=8,
    )
    sdpa_cold_bytes = R_sdpa * sdpa_unit_bytes
    qH_slots = [qH] + [clone_preserve_layout(qH) for _ in range(R_sdpa - 1)]
    kH_slots = [kH] + [clone_preserve_layout(kH) for _ in range(R_sdpa - 1)]
    vH_slots = [vH] + [clone_preserve_layout(vH) for _ in range(R_sdpa - 1)]

    def _make_sdpa_slot(idx: int):
        qi, ki, vi = qH_slots[idx], kH_slots[idx], vH_slots[idx]
        return lambda: F.scaled_dot_product_attention(qi, ki, vi, scale=softmax_scale)

    sdpa_fns = [_make_sdpa_slot(i) for i in range(R_sdpa)]

    def _mutate_sdpa():
        for qi in qH_slots:
            qi.mul_(-1.0)

    sdpa_iters = _effective_iters(iters, R_sdpa, is_prefill=False)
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
    sdpa_us = float(tr_sdpa.us)

    flops = 4.0 * B * KV * H_q * D
    mxfp8_tf = flops / (mxfp8_us * 1e6)
    sdpa_tf = flops / (sdpa_us * 1e6)
    kv_gbps = kv_bytes / (mxfp8_us * 1e-6) / 1e9

    live_sm = tr_fso.telemetry.sm_mhz if tr_fso.telemetry else None
    empty_multi_us = launch_floor.get("multi_call_per_node_us")
    roof = evaluate_roofline(
        mxfp8_us,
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
        "mode": "decode",
        "model": model,
        "B": B,
        "KV": KV,
        "H_q": H_q,
        "H_kv": H_kv,
        "D": D,
        "mxfp8_us": round(mxfp8_us, 4),
        "mxfp8_rounds_us": tr_fso.rounds_us,
        "mxfp8_tf": round(mxfp8_tf, 3),
        "sdpa_us": round(sdpa_us, 4),
        "sdpa_tf": round(sdpa_tf, 3),
        "speedup": round(sdpa_us / mxfp8_us, 4),
        "cos": round(cos, 6),
        "kv_bytes": kv_bytes,
        "total_io_bytes": total_io_bytes,
        "kv_gbps": round(kv_gbps, 2),
        "rotations": int(R),
        "sdpa_rotations": int(R_sdpa),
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
        "sdpa_replay_ok": tr_sdpa.replay_ok,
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


def _run_worker(cell: dict) -> dict:
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--worker"],
        input=json.dumps(cell) + "\n",
        capture_output=True, text=True, timeout=600,
    )
    line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), "")
    if not line.startswith("{"):
        return dict(cell, error=(proc.stderr or f"rc={proc.returncode}")[-300:])
    return json.loads(line)


def main():
    if "--official-030" in sys.argv[1:]:
        import runpy
        sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a not in ("--official-030", "--cold-l2")]
        runpy.run_path(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_qwen3_llama3_030.py"),
            run_name="__main__",
        )
        return

    p = argparse.ArgumentParser()
    p.add_argument("--out", default="-", help="JSONL output path or - for stdout-only")
    p.add_argument("--mode", choices=("prefill", "decode", "both"), default="both")
    p.add_argument("--batch", type=int, nargs="+", default=[1, 4])
    p.add_argument("--seq-prefill", type=int, nargs="+",
                   default=[1024, 2048, 4096, 8192])
    p.add_argument("--seq-decode", type=int, nargs="+",
                   default=[1024, 4096, 16384])
    p.add_argument("--non-causal", action="store_true",
                   help="prefill: bench non-causal instead of causal")
    p.add_argument("--outliers", action="store_true",
                   help="inject channel + sparse outliers to stress MXFP8 cos")
    p.add_argument("--models", nargs="+", default=None,
                   help="filter MODELS list by name substring")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cold-l2", action="store_true", default=True,
                   help="Cold-L2 KV+Q+O multi-call CUDA-Graph protocol (default for V2 contract supplement)")
    p.add_argument("--official-030", action="store_true",
                   help="run verbatim official 0.3.0 bench_qwen3_llama3_030.py protocol")
    p.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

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
            if cell["mode"] == "prefill":
                res = bench_prefill_worker(cell)
            elif cell["mode"] == "decode":
                res = bench_decode_worker(cell)
            else:
                raise ValueError(f"Unknown mode: {cell['mode']}")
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

    print(
        f"Device: {dev}  sm_{sm}  fso={probe.get('fso_version')} ({probe.get('fso_file')})\n"
        f"L2={probe['l2_bytes']/(1024*1024):.1f} MiB  copy_floor={copy_floor_gbps:.1f} GB/s  "
        f"launch_floor: multi={launch_floor['multi_call_per_node_us']:.2f} µs/node\n",
        flush=True,
    )

    models = MODELS
    if args.models:
        models = [m for m in MODELS if any(s in m[0] for s in args.models)]

    f = None
    if args.out != "-":
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        f = open(args.out, "w")
        f.write(json.dumps({
            "_device": dev,
            "_sm": sm,
            "_outliers": args.outliers,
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
            "_methodology": "cold_l2_kv_q_o_multi_call_cudagraph",
        }) + "\n")
        f.flush()
    if args.outliers:
        print("(outlier injection: 5% channels x 20, 0.3% elements x 8)\n")

    causal = not args.non_causal

    try:
        if args.mode in ("prefill", "both"):
            tag = "causal" if causal else "non-causal"
            print(f"== Prefill ({tag}) ==")
            print(
                f"{'model':<12s} {'B':>3s} {'S':>5s} {'H_q':>4s} {'gqa':>4s} {'R':>3s}  "
                f"{'mxfp8 µs':>10s} {'mxfp8 TF':>9s} {'MFU_b%':>7s}  "
                f"{'sdpa µs':>9s} {'sdpa TF':>8s}  "
                f"{'speedup':>7s} {'L2':>4s} {'cos':>6s}",
                flush=True,
            )
            for name, h_q, h_kv, D in models:
                for B in args.batch:
                    for S in args.seq_prefill:
                        cell = {
                            "mode": "prefill", "model": name, "B": B, "S": S,
                            "H_q": h_q, "H_kv": h_kv, "D": D, "causal": causal,
                            "outliers": args.outliers,
                            "iters": args.iters, "repeats": args.repeats,
                            "copy_floor_gbps": copy_floor_gbps,
                            "launch_floor": launch_floor,
                            "l2_bytes": probe["l2_bytes"],
                            "peak_dram_gbps": probe["peak_dram_gbps"],
                        }
                        r = _run_worker(cell)
                        if f:
                            f.write(json.dumps(r) + "\n")
                            f.flush()
                        if "mxfp8_us" in r:
                            mfu_s = f"{r['mfu_boost_pct']:>6.1f}%" if r.get("mfu_boost_pct") is not None else "    N/A"
                            l2_s = "HOT " if r.get("l2_hot") else "COLD"
                            print(
                                f"{name:<12s} {B:>3d} {S:>5d} {h_q:>4d} {h_q//h_kv:>4d} {r['rotations']:>3d}  "
                                f"{r['mxfp8_us']:>10.1f} {r['mxfp8_tf']:>9.1f} {mfu_s}  "
                                f"{r['sdpa_us']:>9.1f} {r['sdpa_tf']:>8.1f}  "
                                f"{r['speedup']:>6.2f}x {l2_s} {r['cos']:>6.4f}",
                                flush=True,
                            )
                        else:
                            print(
                                f"{name:<12s} {B:>3d} {S:>5d} {h_q:>4d} {h_q//h_kv:>4d}  "
                                f"FAIL  {r.get('error', '?')[:70]}",
                                flush=True,
                            )
            print()

        if args.mode in ("decode", "both"):
            print("== Decode (paged, S_q=1) ==")
            print(
                f"{'model':<12s} {'B':>3s} {'KV':>6s} {'H_q':>4s} {'gqa':>4s} {'R':>4s}  "
                f"{'mxfp8 µs':>10s} {'mxfp8 TF':>9s} {'MBU%':>6s}  "
                f"{'sdpa µs':>9s} {'sdpa TF':>8s}  "
                f"{'speedup':>7s} {'L2':>4s} {'cos':>6s}",
                flush=True,
            )
            for name, h_q, h_kv, D in models:
                for B in args.batch:
                    for KV in args.seq_decode:
                        cell = {
                            "mode": "decode", "model": name, "B": B, "KV": KV,
                            "H_q": h_q, "H_kv": h_kv, "D": D,
                            "outliers": args.outliers,
                            "iters": max(args.iters, 50), "repeats": args.repeats,
                            "copy_floor_gbps": copy_floor_gbps,
                            "launch_floor": launch_floor,
                            "l2_bytes": probe["l2_bytes"],
                            "peak_dram_gbps": probe["peak_dram_gbps"],
                        }
                        r = _run_worker(cell)
                        if f:
                            f.write(json.dumps(r) + "\n")
                            f.flush()
                        if "mxfp8_us" in r:
                            mbu_s = f"{r['mbu_copy_floor_pct']:>5.1f}%" if r.get("mbu_copy_floor_pct") is not None else "   N/A"
                            l2_s = "HOT " if r.get("l2_hot") else "COLD"
                            alarm_s = f" [SANITY ALARM: {r['sanity_reason']}]" if r.get("sanity_alarm") else ""
                            print(
                                f"{name:<12s} {B:>3d} {KV:>6d} {h_q:>4d} {h_q//h_kv:>4d} {r['rotations']:>4d}  "
                                f"{r['mxfp8_us']:>10.1f} {r['mxfp8_tf']:>9.1f} {mbu_s}  "
                                f"{r['sdpa_us']:>9.1f} {r['sdpa_tf']:>8.1f}  "
                                f"{r['speedup']:>6.2f}x {l2_s} {r['cos']:>6.4f}{alarm_s}",
                                flush=True,
                            )
                        else:
                            print(
                                f"{name:<12s} {B:>3d} {KV:>6d} {h_q:>4d} {h_q//h_kv:>4d}  "
                                f"FAIL  {r.get('error', '?')[:70]}",
                                flush=True,
                            )
            print()
    finally:
        if f:
            f.close()


if __name__ == "__main__":
    main()
