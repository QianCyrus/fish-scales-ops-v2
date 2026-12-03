#!/usr/bin/env python3
"""Diagnostic follow-up to Probe 2:
1. Pinpoint the EXACT 2/16 boundary shapes that differed from 0.3.0 under FSO_BATCH_INVARIANT=1:
   compare quantize_128x128, quantize_activation, linear(id), and linear(epi) of v2 vs 0.3.0 AND vs FP64!
2. Re-verify Probe 2A (Huge-K epi) and Probe 2B (Boundary epi) against exact FP32 F.gelu reference
   to confirm 0 real bugs were masked by FP32 erff(-5..-8) vs FP64 tail cancellation.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

V2_PY = os.environ.get("FSO_V2_PY", "/home/aniya/fso_v2_h200/python")
V030_PY = os.environ.get("FSO_030_PY", "/home/aniya/fish-scales-ops/python")
if V2_PY not in sys.path:
    sys.path.insert(0, V2_PY)

import fish_scales_ops as fso
from fish_scales_ops._core.device_ctx import get_device_ctx
from probe_boundaries_hugek import bf16_ulp_diff, fp64_exact_ref, identify_route, make_exact_fp8


def diagnose_boundary_030_diffs():
    print("=== Diagnosing Boundary Shapes vs 0.3.0 (FSO_BATCH_INVARIANT=1) ===", flush=True)
    worker = r"""
import sys, torch
import fish_scales_ops as fso
out_p = sys.argv[1]
shapes = [(1,8,128),(3,24,256),(7,72,384),(17,136,512),(33,200,640),(65,320,768),(129,408,512),(257,160,768)]
res = {}
for M, N, K in shapes:
    g = torch.Generator(device="cuda").manual_seed(M * 997 + N * 31 + K)
    x = (torch.randn(M, K, device="cuda", generator=g) * 0.1).bfloat16()
    w = (torch.randn(N, K, device="cuda", generator=g) / K**0.5).bfloat16()
    b = (torch.randn(N, device="cuda", generator=g) * 0.1).bfloat16()
    r = (torch.randn(M, N, device="cuda", generator=g) * 0.1).bfloat16()
    dw = fso.dense.prepare_weight(w, format="bsfp8")
    xq, sx = fso.dense.quantize_activation(x)
    yid = fso.dense.linear(x, dw)
    yep = fso.dense.linear(x, dw, bias=b, residual=r, activation="gelu_erf")
    prefix = f"{M}_{N}_{K}"
    res[prefix + "_wq"] = dw.weight.view(torch.uint8).cpu()
    res[prefix + "_sw"] = dw.scale.contiguous().view(torch.int32).cpu()
    res[prefix + "_xq"] = xq.view(torch.uint8).cpu()
    res[prefix + "_sx"] = sx.contiguous().view(torch.int32).cpu()
    res[prefix + "_id"] = yid.view(torch.uint16).cpu()
    res[prefix + "_epi"] = yep.view(torch.uint16).cpu()
torch.cuda.synchronize()
torch.save(res, out_p)
"""
    ctx = get_device_ctx(torch.device("cuda"))
    with tempfile.TemporaryDirectory() as td:
        p0, p2 = os.path.join(td, "b0.pt"), os.path.join(td, "b2.pt")
        for tag, pyp, op in (("0.3.0", V030_PY, p0), ("v2", V2_PY, p2)):
            env = os.environ.copy()
            env["PYTHONPATH"] = pyp
            env["FSO_BATCH_INVARIANT"] = "1"
            r = subprocess.run([sys.executable, "-c", worker, op], env=env, capture_output=True, text=True, timeout=180)
            if r.returncode != 0:
                print(f"ERROR {tag}: {r.stderr[-600:]}")
                return
        d0 = torch.load(p0, weights_only=True)
        d2 = torch.load(p2, weights_only=True)
        shapes = [(1,8,128),(3,24,256),(7,72,384),(17,136,512),(33,200,640),(65,320,768),(129,408,512),(257,160,768)]
        for M, N, K in shapes:
            p = f"{M}_{N}_{K}"
            rt, kn = identify_route(M, N, K, ctx)
            wq_eq = torch.equal(d0[p + "_wq"], d2[p + "_wq"])
            sw_eq = torch.equal(d0[p + "_sw"], d2[p + "_sw"])
            xq_eq = torch.equal(d0[p + "_xq"], d2[p + "_xq"])
            sx_eq = torch.equal(d0[p + "_sx"], d2[p + "_sx"])
            id_eq = torch.equal(d0[p + "_id"], d2[p + "_id"])
            ep_eq = torch.equal(d0[p + "_epi"], d2[p + "_epi"])
            print(f"  ({M:3d},{N:3d},{K:3d}) [{rt:9s}:{kn}]: wq={wq_eq} sw={sw_eq} xq={xq_eq} sx={sx_eq} id={id_eq} epi={ep_eq}")
            if not (id_eq and ep_eq):
                for sfx in ("id", "epi"):
                    a0 = d0[p + "_" + sfx].view(torch.bfloat16)
                    a2 = d2[p + "_" + sfx].view(torch.bfloat16)
                    diff_m = a0.view(torch.uint16) != a2.view(torch.uint16)
                    if diff_m.any():
                        ulp = bf16_ulp_diff(a0, a2).max().item()
                        max_abs = (a0.float() - a2.float()).abs().max().item()
                        # Compare BOTH against FP64 dequantized ref!
                        xq = d2[p + "_xq"].view(torch.float8_e4m3fn).cuda()
                        sx = d2[p + "_sx"].view(torch.float32).cuda()
                        wq = d2[p + "_wq"].view(torch.float8_e4m3fn).cuda()
                        sw = d2[p + "_sw"].view(torch.float32).cuda()
                        g = torch.Generator(device="cuda").manual_seed(M * 997 + N * 31 + K)
                        _ = torch.randn(M, K, device="cuda", generator=g)
                        _ = torch.randn(N, K, device="cuda", generator=g)
                        b = (torch.randn(N, device="cuda", generator=g) * 0.1).bfloat16()
                        r = (torch.randn(M, N, device="cuda", generator=g) * 0.1).bfloat16()
                        ref64 = fp64_exact_ref(
                            xq, sx, wq, sw,
                            bias=b if sfx == "epi" else None,
                            res=r if sfx == "epi" else None,
                            act="gelu_erf" if sfx == "epi" else None,
                        ).cpu()
                        err0 = (a0.double() - ref64).abs().max().item()
                        err2 = (a2.double() - ref64).abs().max().item()
                        print(f"    MISMATCH {sfx}: {diff_m.sum().item()}/{a0.numel()} elems differ, max_ulp={ulp}, max_abs(v2-030)={max_abs:.3e}, err_vs_fp64(030)={err0:.3e}, err_vs_fp64(v2)={err2:.3e}")
                        coords = diff_m.nonzero(as_tuple=False)[:5].tolist()
                        for r_i, c_i in coords:
                            print(f"      at [{r_i},{c_i}]: 030={a0[r_i,c_i].item():.6e} (0x{a0.view(torch.uint16)[r_i,c_i].item():04x}), v2={a2[r_i,c_i].item():.6e} (0x{a2.view(torch.uint16)[r_i,c_i].item():04x}), fp64={ref64[r_i,c_i].item():.6e}")


def verify_hugek_and_boundary_epi_vs_fp32():
    print("\n=== Re-verifying Probe 2A (Huge-K) & 2B (Boundary) Epilogue vs exact FP32 F.gelu ===", flush=True)
    ctx = get_device_ctx(torch.device("cuda"))
    fails = []
    # Huge-K epi cases
    for idx, (M, N, K) in enumerate([
        (16, 2560, 16512), (64, 2560, 16512), (96, 2560, 16512), (128, 2560, 16512), (512, 2560, 16512),
        (16, 2560, 24576), (64, 2560, 24576), (96, 2560, 24576), (128, 2560, 24576), (512, 2560, 24576),
        (16, 2560, 32768), (64, 2560, 32768), (96, 2560, 32768), (128, 2560, 32768), (512, 2560, 32768),
    ]):
        xq, sx, wq, sw = make_exact_fp8(M, N, K, seed=5000 + idx)
        dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
        g = torch.Generator(device="cuda").manual_seed(999 + idx)
        bias = (torch.randint(-16, 17, (N,), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()
        res = (torch.randint(-16, 17, (M, N), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()
        ye = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, residual=res, activation="gelu_erf")
        acc64 = fp64_exact_ref(xq, sx, wq, sw)
        b32 = torch.where(bias.float() == 0.0, torch.full_like(bias.float(), -0.0), bias.float())
        ref32 = (F.gelu(acc64.float() + b32.unsqueeze(0), approximate="none") + res.float()).bfloat16()
        ulp = bf16_ulp_diff(ye, ref32).max().item()
        if ulp > 0:
            rt, kn = identify_route(M, N, K, ctx)
            fails.append(f"HUGEK_EPI_FP32 ({M},{N},{K}) [{rt}:{kn}]: ulp={ulp}")
    # Boundary epi cases
    for M in (1, 3, 7, 17, 33, 57, 65, 97, 105, 129, 257):
        for N in (8, 24, 56, 72, 136, 160, 200, 320, 408):
            for K in (128, 384, 768):
                xq, sx, wq, sw = make_exact_fp8(M, N, K, seed=M * 17 + N * 3 + K)
                dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
                g = torch.Generator(device="cuda").manual_seed(M * 31 + N + K)
                bias = (torch.randint(-16, 17, (N,), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()
                res = (torch.randint(-16, 17, (M, N), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()
                ye = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, residual=res, activation="gelu_erf")
                acc64 = fp64_exact_ref(xq, sx, wq, sw)
                b32 = torch.where(bias.float() == 0.0, torch.full_like(bias.float(), -0.0), bias.float())
                ref32 = (F.gelu(acc64.float() + b32.unsqueeze(0), approximate="none") + res.float()).bfloat16()
                ulp = bf16_ulp_diff(ye, ref32).max().item()
                if ulp > 0:
                    rt, kn = identify_route(M, N, K, ctx)
                    fails.append(f"BOUNDARY_EPI_FP32 ({M},{N},{K}) [{rt}:{kn}]: ulp={ulp}")
    torch.cuda.synchronize()
    print(f"  Huge-K (15) + Boundary (297) epilogue vs exact FP32 F.gelu: failures={len(fails)} (0 ULP tolerance!)")
    for f in fails[:20]:
        print("  FAIL:", f)


def verify_batch_invariance_row0():
    print("\n=== Verifying True Batch Invariance (row 0 across M=1..257) under FSO_BATCH_INVARIANT=1 (v2 vs 0.3.0) ===", flush=True)
    worker = r"""
import torch
import fish_scales_ops as fso
for N, K in ((2560, 4096), (408, 512)):
    g = torch.Generator(device="cuda").manual_seed(N * 13 + K)
    x_full = (torch.randn(257, K, device="cuda", generator=g) * 0.1).bfloat16()
    w = (torch.randn(N, K, device="cuda", generator=g) / K**0.5).bfloat16()
    dw = fso.dense.prepare_weight(w, format="bsfp8")
    y1 = fso.dense.linear(x_full[:1], dw)[0].clone()
    diffs = []
    for M in (7, 16, 32, 33, 64, 65, 128, 129, 256, 257):
        ym = fso.dense.linear(x_full[:M], dw)[0]
        if not torch.equal(y1.view(torch.int16), ym.view(torch.int16)):
            nd = (y1.view(torch.int16) != ym.view(torch.int16)).sum().item()
            diffs.append((M, nd))
    torch.cuda.synchronize()
    print(f"  N={N:4d} K={K:4d}: row0_diffs_vs_M1={diffs}")
"""
    for tag, pyp in (("0.3.0", V030_PY), ("v2", V2_PY)):
        env = os.environ.copy()
        env["PYTHONPATH"] = pyp
        env["FSO_BATCH_INVARIANT"] = "1"
        r = subprocess.run([sys.executable, "-c", worker], env=env, capture_output=True, text=True, timeout=180)
        print(f"  [{tag}] rc={r.returncode}")
        if r.stdout.strip():
            print(r.stdout.strip())
        if r.stderr.strip():
            print("  STDERR:", r.stderr.strip()[-400:])


if __name__ == "__main__":
    diagnose_boundary_030_diffs()
    verify_batch_invariance_row0()
    verify_hugek_and_boundary_epi_vs_fp32()
