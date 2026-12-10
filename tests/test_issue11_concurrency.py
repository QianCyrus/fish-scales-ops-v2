#!/usr/bin/env python3
"""Issue #11 concurrent-stream CUDA-Graph stress test on RTX 5090 (sm_120).

Reproduces fishaudio/fish-scales-ops#11:
  - Qwen3.5-35B-A3B EP=2 geometry: E=256, E_local=128, H=2048, I=512, top_k=8
  - Captures M in {112, 288, 2048, 6144} on a forked side stream sharing one graph MemPool
  - Replays BIG=6144 before each M bucket while a priority -1 interferer stream
    in the SAME CUDA context runs bursts of 64 MiB random gather/copy kernels
  - Verifies 100% bitwise equality with eager references (zero stale TMA / SMEM reads!)

Also verifies Round-2 TMA Dense MXFP8 under the same priority -1 stream interference.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

import pytest
import torch
import fish_scales_ops as fso
from tests.utils.arch import current_sm_major, is_exclusive_process_gpu

E, H, I, TOPK = 256, 2048, 512, 8
BIG = 6144
SIZES = (112, 288, 2048, 6144)


def gather_bursts_on_stream(priority: int, ready: threading.Event, stop: threading.Event, result: dict, device_index: int) -> None:
    torch.cuda.set_device(device_index)
    s = torch.cuda.Stream(priority=priority)
    a = torch.randn(16 * 1024 * 1024, device="cuda")  # 64 MiB
    b = torch.empty_like(a)
    idx = torch.randperm(a.numel() // 4096, device="cuda")
    torch.cuda.synchronize()
    result["priority"] = s.priority
    ready.set()
    n = 0
    while not stop.is_set():
        with torch.cuda.stream(s):
            for _ in range(8):
                b.view(-1, 4096)[idx] = a.view(-1, 4096)[idx]
        s.synchronize()
        n += 1
        time.sleep(0.002)
    result["bursts"] = n


def run_issue11_stress(
    *,
    seconds: float = 30.0,
    local_experts: int = 128,
    interferer: str = "hiprio",
    seed: int = 3,
) -> int:
    dev = torch.device("cuda", torch.cuda.current_device())
    p = torch.cuda.get_device_properties(dev)
    print(
        f"Issue #11 concurrency stress: {p.name} (sm_{p.major}{p.minor}), "
        f"E_local={local_experts}, interferer={interferer}, seconds={seconds}",
        flush=True,
    )

    el = local_experts
    torch.manual_seed(seed)
    w13 = torch.randn(el, 2 * I, H, device=dev, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(el, H, I, device=dev, dtype=torch.bfloat16) * 0.02
    experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")
    del w13, w2

    # Also test Dense TMA MXFP8 (gdn_in_tp2 [6144, 2048]) under identical concurrent hiprio stream!
    wd = torch.randn(6144, 2048, device=dev, dtype=torch.bfloat16) * 0.02
    w_dense = fso.dense.prepare_weight(wd, format="mxfp8")
    del wd

    to_local = torch.full((E,), -1, dtype=torch.int32, device=dev)
    to_local[:el] = torch.arange(el, dtype=torch.int32, device=dev)

    def make_inputs(m: int, seed: int):
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(m, H, device=dev, dtype=torch.bfloat16, generator=g)
        ids = torch.randn(m, E, device=dev, generator=g).topk(TOPK, dim=1).indices
        w = torch.softmax(torch.rand(m, TOPK, device=dev, generator=g), dim=1).float()
        return x, to_local[ids].contiguous(), w

    side = torch.cuda.Stream()

    def run_on_side(x, ids, w):
        cur = torch.cuda.current_stream()
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            y_m = fso.moe.layer(x, experts, ids, w)
            y_d = fso.dense.linear(x, w_dense)
        cur.wait_stream(side)
        return y_m, y_d

    pool = torch.cuda.graph_pool_handle()
    refs, graphs = {}, {}
    for m in SIZES:
        x, ids, w = make_inputs(m, 100 + m)
        rm = fso.moe.layer(x, experts, ids, w).clone()
        rd = fso.dense.linear(x, w_dense).clone()
        refs[m] = (rm, rd)
        run_on_side(x, ids, w)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            ym, yd = run_on_side(x, ids, w)
        graphs[m] = (g, ym, yd, x, ids, w)
    torch.cuda.synchronize()

    for m in SIZES:
        graphs[m][0].replay()
        torch.cuda.synchronize()
        if not torch.equal(graphs[m][1], refs[m][0]) or not torch.equal(graphs[m][2], refs[m][1]):
            print(f"SETUP ERROR: isolated graph M={m} != eager ref", flush=True)
            return 2

    stop = threading.Event()
    ready = threading.Event()
    result: dict = {}
    th = None
    if interferer != "none":
        prio = -1 if interferer == "hiprio" else 0
        th = threading.Thread(target=gather_bursts_on_stream, args=(prio, ready, stop, result, dev.index), daemon=True)
        th.start()
        if not ready.wait(30):
            print("SETUP ERROR: interferer failed to start", flush=True)
            stop.set()
            return 2

    rounds = mism_moe = mism_dense = 0
    t0 = time.time()
    stop_at = t0 + seconds
    while time.time() < stop_at:
        for m in SIZES:
            graphs[BIG][0].replay()
            g, ym, yd = graphs[m][0], graphs[m][1], graphs[m][2]
            g.replay()
            torch.cuda.synchronize()
            if not torch.equal(ym, refs[m][0]):
                mism_moe += 1
                if mism_moe <= 10:
                    print(f"MOE MISMATCH t={time.time()-t0:.1f}s round={rounds} M={m}", flush=True)
            if not torch.equal(yd, refs[m][1]):
                mism_dense += 1
                if mism_dense <= 10:
                    print(f"DENSE MISMATCH t={time.time()-t0:.1f}s round={rounds} M={m}", flush=True)
        rounds += 1

    elapsed = time.time() - t0
    stop.set()
    if th is not None:
        th.join()
    replays = rounds * len(SIZES)
    print(
        f"RESULT interferer={interferer} bursts={result.get('bursts', 0)} seconds={elapsed:.1f} "
        f"replays={replays} mism_moe={mism_moe} mism_dense={mism_dense}",
        flush=True,
    )
    return 1 if (mism_moe or mism_dense) else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--local-experts", type=int, default=128)
    ap.add_argument("--interferer", choices=("hiprio", "normal", "none"), default="hiprio")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    return run_issue11_stress(
        seconds=args.seconds,
        local_experts=args.local_experts,
        interferer=args.interferer,
        seed=args.seed,
    )


@pytest.mark.sm120
def test_issue11_concurrent_stream_cudagraph() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA GPU")
    if current_sm_major() != 12:
        pytest.skip("Issue #11 TMA/MoE concurrency stress targets sm_120/sm_121")
    if is_exclusive_process_gpu():
        pytest.skip("Concurrent stream stress skipped on Exclusive_Process GPUs")
    assert run_issue11_stress(seconds=1.5) == 0


if __name__ == "__main__":
    raise SystemExit(main())
