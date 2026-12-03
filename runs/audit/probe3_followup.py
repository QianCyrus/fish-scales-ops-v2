#!/usr/bin/env python3
"""Diagnostic follow-up to Probe 3:
1. Verify MUT_MOE_SORTED_COMBINE_M32 / M520 root cause:
   test with FSO_PDL=1 vs FSO_PDL=0, and compare v2 vs 0.3.0!
2. Re-measure 1000-call TMA/memory leak with ALL loop-local tensors explicitly freed
   (eliminating the lingering FP64 reference `w64` local variable) and inspect any residual GPU/host memory delta!
"""
from __future__ import annotations

import gc
import os
import subprocess
import sys
import time

import torch

V2_PY = os.environ.get("FSO_V2_PY", "/home/aniya/fso_v2_h200/python")
V030_PY = os.environ.get("FSO_030_PY", "/home/aniya/fish-scales-ops/python")

MUT_WORKER = r"""
import os, torch
import fish_scales_ops as fso

pdl_env = os.environ.get("FSO_DISABLE_PDL", "0")
for M_s, E_s in ((32, 128), (520, 128)):
    tk, H = 8, 512
    torch.manual_seed(42)
    ids = torch.randint(0, E_s, (M_s, tk), dtype=torch.int32, device="cuda")
    tw = torch.softmax(torch.randn(M_s, tk, device="cuda", dtype=torch.float32), dim=-1)
    R = M_s * tk
    p_max = ((R + min(R, E_s) * 63 + 63) // 64) * 64
    dn = (torch.randn(p_max, H, device="cuda") * 0.2).bfloat16()
    bias = (torch.randn(M_s, H, device="cuda") * 0.1).bfloat16()
    bscale = torch.rand(M_s, device="cuda", dtype=torch.float32) + 0.5

    s = torch.cuda.Stream()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        se_g, fts_g, np_g = fso.compat.moe_build_sorted(ids, E_s, 64)
        out_g = fso.compat.moe_combine(dn.view(1, p_max, H), fts_g, tw, bias=bias, bias_scale=bscale)
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()

    mismatches = 0
    first_info = ""
    for trial in range(10):
        new_ids = torch.randint(0, E_s, (M_s, tk), dtype=torch.int32, device="cuda")
        new_ids[::4, :] = -1
        ids.copy_(new_ids)
        tw.copy_(torch.softmax(torch.randn(M_s, tk, device="cuda", dtype=torch.float32), dim=-1))
        dn.copy_((torch.randn(p_max, H, device="cuda") * 0.3).bfloat16())
        bias.copy_((torch.randn(M_s, H, device="cuda") * 0.2).bfloat16())
        bscale.copy_(torch.rand(M_s, device="cuda", dtype=torch.float32) + 0.1)
        out_g.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ref_out = fso.compat.moe_combine(dn.view(1, p_max, H), fts_g, tw, bias=bias, bias_scale=bscale)
        torch.cuda.synchronize()
        if not torch.equal(out_g.view(torch.int16), ref_out.view(torch.int16)):
            mismatches += 1
            if not first_info:
                nd = (out_g.view(torch.int16) != ref_out.view(torch.int16)).sum().item()
                md = (out_g.float() - ref_out.float()).abs().max().item()
                first_info = f"trial={trial} ndiff={nd}/{out_g.numel()} max_abs={md:.3e}"
    print(f"  PDL={pdl_env:10s} M={M_s:3d}: mismatches={mismatches}/10 {first_info}")
"""

LEAK_WORKER = r"""
import gc, os, time, torch
import fish_scales_ops as fso

def rss_mb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)

shapes = [
    ("normal_c1", 128, 2560, 1024),
    ("normal_c2", 1024, 2560, 1024),
    ("swapab_c1", 16, 2048, 1024),
    ("splitk1_c3", 16, 2560, 4096),
    ("splitk2_th", 78, 1280, 4096),
    ("splitk2_wh", 72, 2560, 8192),
    ("normal_16x160", 16, 16384, 512),
]

def one_step(i):
    tag, M, N, K = shapes[(i - 1) % len(shapes)]
    bump = torch.empty(((i * 997) % 8192) + 256, dtype=torch.int32, device="cuda")
    x = torch.empty((M, K), dtype=torch.bfloat16, device="cuda").uniform_(-0.2, 0.2)
    wq = torch.ones((N, K), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    sw = torch.ones(((N + 127) // 128, K // 128), dtype=torch.float32, device="cuda")
    dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
    bias = torch.zeros((N,), dtype=torch.bfloat16, device="cuda")
    res = torch.zeros((M, N), dtype=torch.bfloat16, device="cuda")
    t0 = time.perf_counter()
    y = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0
    ptrs = (x.data_ptr(), dw.weight.data_ptr(), y.data_ptr())
    return dt, ptrs, (bump, x, wq, sw, dw, bias, res, y)

# Warmup 2 cycles so all cubins/allocators/lazy workspaces initialize before baseline!
for i in range(1, len(shapes) * 2 + 1):
    one_step(i)
gc.collect()
torch.cuda.empty_cache()
b_alloc = torch.cuda.memory_allocated()
b_resv = torch.cuda.memory_reserved()
b_rss = rss_mb()
print(f"  Baseline (post-warmup): gpu_alloc={b_alloc/1e6:.2f} MB, gpu_resv={b_resv/1e6:.2f} MB, host_rss={b_rss:.1f} MB", flush=True)

ring = []
ux, uw, uy = set(), set(), set()
dts = []
for i in range(1, 1001):
    dt, (px, pw, py), keep = one_step(i)
    dts.append(dt)
    ux.add(px); uw.add(pw); uy.add(py)
    ring.append(keep)
    if len(ring) > 16:
        ring.pop(0)
    if i % 250 == 0:
        ring.clear()
        del keep
        gc.collect()
        print(f"  After {i:4d} calls (all freed): gpu_alloc={torch.cuda.memory_allocated()/1e6:.2f} MB, gpu_resv={torch.cuda.memory_reserved()/1e6:.2f} MB, host_rss={rss_mb():.1f} MB", flush=True)

ring.clear()
gc.collect()
torch.cuda.empty_cache()
e_alloc = torch.cuda.memory_allocated()
e_resv = torch.cuda.memory_reserved()
e_rss = rss_mb()
f100, l100 = sorted(dts[:100]), sorted(dts[-100:])
print(f"  Unique ptrs: x={len(ux)}, w={len(uw)}, y={len(uy)}")
print(f"  Wall-time: first100 med={f100[50]:.3f}ms p95={f100[95]:.3f}ms | last100 med={l100[50]:.3f}ms p95={l100[95]:.3f}ms")
print(f"  Final (all freed + empty_cache): gpu_alloc={e_alloc/1e6:.2f} MB (delta={(e_alloc-b_alloc)/1e6:+.3f} MB), host_rss={e_rss:.1f} MB (delta={e_rss-b_rss:+.1f} MB)")
"""


def run_sub(label, pyp, code, extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FSO_")}
    env["PYTHONPATH"] = pyp
    if extra:
        env.update(extra)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=180)
    print(f"--- [{label}] rc={r.returncode} ---")
    if r.stdout.strip():
        print(r.stdout.strip())
    if r.stderr.strip():
        print("STDERR:", r.stderr.strip()[-500:])


def main():
    print("=== 3A Follow-up: moe_build_sorted -> moe_combine in CUDA Graph (FSO_DISABLE_PDL=0 vs 1, v2 vs 0.3.0) ===", flush=True)
    for tag, pyp in (("v2", V2_PY), ("0.3.0", V030_PY)):
        for dis in ("0", "1"):
            run_sub(f"{tag} FSO_DISABLE_PDL={dis}", pyp, MUT_WORKER, {"FSO_DISABLE_PDL": dis})


if __name__ == "__main__":
    main()
