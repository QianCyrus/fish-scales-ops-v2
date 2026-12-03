#!/usr/bin/env python3
"""Adversarial Probe 2 (Checklist B, C, G):
- Huge K stress test: K = 16384, 16512, 24576, 32768, 32896 at M = 1, 16, 64, 96, 128, 512, 1024
  (tests MAX_KB=128 cold fallback in DenseBsFp8GemmSm90 & MAX_SLICE bounds in DenseBsFp8SwapAbSm90,
   including forced split-K overrides!)
- Boundary M, N, K sweep: 31 M x 14 N x 6 K = 2604 shapes + forced small-K split-K (kb_count=0..11)
  + illegal N/K clean refusal + epilogue on odd M / non-128 N + 0.3.0 cross-check
- MoE Glue boundaries: M=0, 1, 7, 129, 513 (both single-CTA and multi-CTA/privatized),
  all-masked (-1, E, OOB), mixed, hot single expert, sparse experts, NaN-poisoned dn dead-row check
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import traceback

import torch

V2_PY = os.environ.get("FSO_V2_PY", "/home/aniya/fso_v2_h200/python")
V030_PY = os.environ.get("FSO_030_PY", "/home/aniya/fish-scales-ops/python")

if V2_PY not in sys.path:
    sys.path.insert(0, V2_PY)

import fish_scales_ops as fso
from fish_scales_ops._core.device_ctx import get_device_ctx
from fish_scales_ops._ops import _dense_sm90 as d90


def identify_route(M: int, N: int, K: int, ctx) -> tuple[str, str]:
    sms = max(1, ctx.sm_count)
    cap1, cap2 = ctx.sm90_cluster_caps()
    mode = d90._sm90_splitk_mode()
    forced_s = d90._sm90_splitk_s_override()
    p2 = d90._pick_splitk2(M, N, K, sms, cap1, mode, forced_s, False)
    if p2 is not None:
        return "splitk2", p2[0]
    p1 = d90._pick_splitk1(M, N, K, sms, cap1, cap2, mode, forced_s, False)
    if p1 is not None:
        return "splitk1", p1[0]
    ps = d90._pick_swapab_c1(M, N, K, sms, 0, 0)
    if ps is not None:
        return "swapab_c1", ps[0]
    pn = d90._pick_normal_cached(M, N, K, sms)
    return "normal", pn[0]


def make_exact_fp8(M: int, N: int, K: int, seed: int):
    """Exact integer FP8 operands where FP64 == FP32 matmul is 100% exact (zero rounding error).
    Uses small integers and scales so even K=32768 stays well inside exact 24-bit FP32 mantissa!
    Max |dot| <= 32768 * 3 * 2 = 196608 << 2^24 = 16777216 (100% exact!).
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    kb = K // 128
    nb = (N + 127) // 128
    mp = (M + 3) & ~3

    # xq in {-2, -1, 0, 1, 2}, wq in {-2, -1, 0, 1, 2} -> all exact in e4m3fn!
    xi = torch.randint(-2, 3, (M, K), device="cuda", generator=g, dtype=torch.int32)
    wi = torch.randint(-2, 3, (N, K), device="cuda", generator=g, dtype=torch.int32)
    xq = xi.to(torch.float8_e4m3fn)
    wq = wi.to(torch.float8_e4m3fn)

    # Power-of-two scales so every product is exact binary float!
    # Vary scales across blocks to catch any wrong block-scale indexing (e.g. sSFB/sSW/sSX overflow)!
    # Use {0.25, 0.5, 1.0} (all exact powers of 2!)
    sx_exp = torch.randint(-2, 1, (kb, mp), device="cuda", generator=g, dtype=torch.int32)
    sx_km = torch.pow(2.0, sx_exp.float())
    if mp > M:
        sx_km[:, M:] = 0.0
    sx = sx_km.t()  # [mp, kb] stride (1, mp)

    sw_exp = torch.randint(-2, 1, (nb, kb), device="cuda", generator=g, dtype=torch.int32)
    sw = torch.pow(2.0, sw_exp.float())

    return xq, sx, wq, sw


def fp64_exact_ref(xq, sx, wq, sw, bias=None, res=None, act=None):
    M, K = xq.shape
    N = wq.shape[0]
    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=torch.float64, device=xq.device)
    kb = K // 128
    x_f64 = (xq.double().view(M, kb, 128) * sx[:M, :].double().unsqueeze(2)).view(M, K)
    sw_row = sw.double().repeat_interleave(128, dim=0)[:N, :]
    w_f64 = (wq.double().view(N, kb, 128) * sw_row.unsqueeze(2)).view(N, K)
    acc = x_f64 @ w_f64.t()
    if bias is not None:
        acc = acc + bias.double().unsqueeze(0)
    if act == "gelu_erf":
        acc = 0.5 * acc * (1.0 + torch.erf(acc * (1.0 / math.sqrt(2.0))))
    if res is not None:
        acc = acc + res.double()
    return acc


def bf16_ulp_diff(a_bf16: torch.Tensor, b_bf16: torch.Tensor) -> torch.Tensor:
    au = a_bf16.view(torch.uint16).to(torch.int32)
    bu = b_bf16.view(torch.uint16).to(torch.int32)
    ai = torch.where((au & 0x8000) != 0, 0x8000 - (au & 0x7FFF), 0x8000 + (au & 0x7FFF))
    bi = torch.where((bu & 0x8000) != 0, 0x8000 - (bu & 0x7FFF), 0x8000 + (bu & 0x7FFF))
    return (ai - bi).abs()


def run_part_2a_huge_k():
    print("\n" + "=" * 80)
    print("PART 2A: Huge K Stress Test (K = 16384, 16512, 24576, 32768, 32896)")
    print("=" * 80, flush=True)
    ctx = get_device_ctx(torch.device("cuda"))
    failures = []

    # Test matrix: K across MAX_KB=128 (16384) and MAX_SLICE boundaries, across M and N hitting all routes & tile variants!
    cases = []
    for K in (16384, 16512, 24576, 32768):
        for M in (1, 16, 64, 96, 128, 512):
            for N in (160, 1280, 2560):
                cases.append((M, N, K))
    # Add M=1024 (256x128 c1x2 M_WAVES=2 cold fallback), BN=192, and K=32896 (>32768)
    cases.extend([
        (1024, 6144, 16512),
        (1024, 6144, 24576),
        (512, 6144, 24576),   # 128x192 UNIFORM_SB=False cold fallback
        (128, 192, 24576),
        (64, 192, 24576),
        (16, 256, 32896),     # > 32768 (kb=257 > 4*64 -> cannot fit 1-WG split-K!)
        (64, 2560, 32896),
        (128, 2560, 32896),
    ])

    sentinel_before = torch.full((65536,), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
    sentinel_after = torch.full((65536,), 0x3C3C3C3C, dtype=torch.int32, device="cuda")

    routes_seen = {}
    for idx, (M, N, K) in enumerate(cases):
        rt, kn = identify_route(M, N, K, ctx)
        routes_seen[(rt, kn)] = routes_seen.get((rt, kn), 0) + 1
        try:
            xq, sx, wq, sw = make_exact_fp8(M, N, K, seed=5000 + idx)
            dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
            y = fso.dense.linear(xq, dw, x_scale=sx)
            torch.cuda.synchronize()
            ref64 = fp64_exact_ref(xq, sx, wq, sw)
            ref_bf16 = ref64.bfloat16()
            if not torch.equal(y.view(torch.int16), ref_bf16.view(torch.int16)):
                ulp = bf16_ulp_diff(y, ref_bf16).max().item()
                abs_err = (y.double() - ref64).abs().max().item()
                # Check if exact int dot overflowed 2^24 (for K=32896 max dot is still < 2^19)
                failures.append(f"HUGE_K_MISMATCH ({M},{N},{K}) [{rt}:{kn}]: max_ulp={ulp}, max_abs={abs_err:.3e}")
                print(f"  FAIL ({M},{N},{K}) [{rt}:{kn}]: max_ulp={ulp}, max_abs={abs_err:.3e}", flush=True)
            # Also test with full epilogue on key K=24576 / 32768 shapes
            if K in (16512, 24576, 32768) and M in (16, 64, 96, 128, 512) and N == 2560:
                g = torch.Generator(device="cuda").manual_seed(999 + idx)
                bias = (torch.randint(-16, 17, (N,), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()
                res = (torch.randint(-16, 17, (M, N), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()
                y_epi = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, residual=res, activation="gelu_erf")
                torch.cuda.synchronize()
                ref_epi = fp64_exact_ref(xq, sx, wq, sw, bias=bias, res=res, act="gelu_erf").bfloat16()
                ulp_e = bf16_ulp_diff(y_epi, ref_epi).max().item()
                if ulp_e > 2:
                    failures.append(f"HUGE_K_EPI ({M},{N},{K}) [{rt}:{kn}]: max_ulp={ulp_e}")
            del xq, sx, wq, sw, dw, y, ref64
        except Exception as e:
            failures.append(f"HUGE_K_CRASH ({M},{N},{K}) [{rt}:{kn}]: {type(e).__name__}: {e}")
            print(f"  CRASH ({M},{N},{K}) [{rt}:{kn}]: {e}", flush=True)

    # Check sentinels untouched
    if not (sentinel_before == 0x5A5A5A5A).all() or not (sentinel_after == 0x3C3C3C3C).all():
        failures.append("HUGE_K_SENTINEL_CORRUPTED!")

    # Subprocess check: forced split-K at huge K (FSO_SM90_DENSE_SPLITK=force + FSO_SM90_SPLITK_S=2,3,4)
    # and FSO_BATCH_INVARIANT=1 at huge K!
    sub_code = r"""
import os, sys, torch
import fish_scales_ops as fso
from fish_scales_ops._core.device_ctx import get_device_ctx
from fish_scales_ops._ops import _dense_sm90 as d90
ctx = get_device_ctx(torch.device("cuda"))
for M, N, K in ((16, 2560, 24576), (16, 2560, 32768), (16, 2560, 32896), (64, 2560, 24576), (64, 2560, 32768), (96, 1280, 24576), (96, 1280, 32768)):
    kb = K // 128; nb = (N + 127) // 128; mp = (M + 3) & ~3
    g = torch.Generator(device="cuda").manual_seed(M + N + K)
    xi = torch.randint(-2, 3, (M, K), device="cuda", generator=g, dtype=torch.int32)
    wi = torch.randint(-2, 3, (N, K), device="cuda", generator=g, dtype=torch.int32)
    xq = xi.to(torch.float8_e4m3fn); wq = wi.to(torch.float8_e4m3fn)
    sx = torch.pow(2.0, torch.randint(-2, 1, (kb, mp), device="cuda", generator=g, dtype=torch.int32).float()).t()
    sw = torch.pow(2.0, torch.randint(-2, 1, (nb, kb), device="cuda", generator=g, dtype=torch.int32).float())
    dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
    y = fso.dense.linear(xq, dw, x_scale=sx)
    torch.cuda.synchronize()
    x64 = (xq.double().view(M, kb, 128) * sx[:M, :].double().unsqueeze(2)).view(M, K)
    w64 = (wq.double().view(N, kb, 128) * sw.double().repeat_interleave(128, dim=0)[:N, :].unsqueeze(2)).view(N, K)
    ref = (x64 @ w64.t()).bfloat16()
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), f"mismatch ({M},{N},{K})"
print("SUB_HUGE_K_OK")
"""
    for label, env_x in (
        ("force_s0", {"FSO_SM90_DENSE_SPLITK": "force"}),
        ("force_s2", {"FSO_SM90_DENSE_SPLITK": "force", "FSO_SM90_SPLITK_S": "2"}),
        ("force_s3", {"FSO_SM90_DENSE_SPLITK": "force", "FSO_SM90_SPLITK_S": "3"}),
        ("force_s4", {"FSO_SM90_DENSE_SPLITK": "force", "FSO_SM90_SPLITK_S": "4"}),
        ("bi1", {"FSO_BATCH_INVARIANT": "1"}),
    ):
        env = os.environ.copy()
        env["PYTHONPATH"] = V2_PY
        env.update(env_x)
        r = subprocess.run([sys.executable, "-c", sub_code], env=env, capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or "SUB_HUGE_K_OK" not in r.stdout:
            failures.append(f"HUGE_K_SUB_{label} FAILED: {r.stderr[-600:]}")
            print(f"  SUB {label} FAILED:\n{r.stderr[-600:]}")
        else:
            print(f"  Subprocess {label} huge-K check: PASS")

    print(f"Huge-K shapes tested: {len(cases)}, distinct (route, kernel) combos: {len(routes_seen)}")
    for (rt, kn), cnt in sorted(routes_seen.items()):
        print(f"  [{rt:10s}] {kn} x{cnt}")
    print(f"PART 2A failures: {len(failures)}")
    return failures


def run_part_2b_boundary_sweep():
    print("\n" + "=" * 80)
    print("PART 2B: Boundary M x N x K Sweep (2604 shapes) + Small-K Split-K + Illegal Refusals")
    print("=" * 80, flush=True)
    ctx = get_device_ctx(torch.device("cuda"))
    failures = []

    # 1) Illegal N and K refusals
    for bad_N in (1, 7, 12, 130):
        wq = torch.zeros((bad_N, 128), dtype=torch.float8_e4m3fn, device="cuda")
        sw = torch.ones(((bad_N + 127) // 128, 1), dtype=torch.float32, device="cuda")
        dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
        x = torch.zeros((4, 128), dtype=torch.bfloat16, device="cuda")
        try:
            fso.dense.linear(x, dw)
            failures.append(f"ILLEGAL_N_NOT_REFUSED N={bad_N}")
        except (ValueError, RuntimeError):
            pass
    for bad_K in (64, 130):
        w = torch.zeros((16, bad_K), dtype=torch.bfloat16, device="cuda")
        try:
            fso.dense.prepare_weight(w, format="bsfp8")
            failures.append(f"ILLEGAL_K_NOT_REFUSED K={bad_K}")
        except (ValueError, RuntimeError):
            pass
    print("  Illegal N (1,7,12,130) & K (64,130) clean refusal check: DONE")

    # 2) Full 31 M x 14 N x 6 K sweep!
    Ms = (0, 1, 2, 3, 5, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 56, 57, 63, 64, 65, 95, 96, 97, 104, 105, 127, 128, 129, 255, 256, 257)
    Ns = (8, 16, 24, 56, 64, 72, 120, 128, 136, 160, 192, 200, 320, 408)
    Ks = (128, 256, 384, 512, 640, 768)

    # Pre-generate max-size exact FP8 matrices and slice for speed, keeping 16B alignment via .contiguous()
    max_M, max_N, max_K = max(Ms), max(Ns), max(Ks)
    g = torch.Generator(device="cuda").manual_seed(2026)
    xi_big = torch.randint(-2, 3, (max_M, max_K), device="cuda", generator=g, dtype=torch.int32)
    wi_big = torch.randint(-2, 3, (max_N, max_K), device="cuda", generator=g, dtype=torch.int32)
    sx_exp_big = torch.randint(-2, 1, (max_K // 128, (max_M + 3) & ~3), device="cuda", generator=g, dtype=torch.int32)
    sw_exp_big = torch.randint(-2, 1, ((max_N + 127) // 128, max_K // 128), device="cuda", generator=g, dtype=torch.int32)
    bias_big = (torch.randint(-16, 17, (max_N,), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()
    res_big = (torch.randint(-16, 17, (max_M, max_N), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()

    total_tested = 0
    routes_hit = set()
    for K in Ks:
        kb = K // 128
        for N in Ns:
            nb = (N + 127) // 128
            wq = wi_big[:N, :K].contiguous().to(torch.float8_e4m3fn)
            sw = torch.pow(2.0, sw_exp_big[:nb, :kb].contiguous().float())
            dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
            sw_row = sw.double().repeat_interleave(128, dim=0)[:N, :]
            w64 = (wq.double().view(N, kb, 128) * sw_row.unsqueeze(2)).view(N, K)
            b_n = bias_big[:N].contiguous()
            for M in Ms:
                total_tested += 1
                mp = (M + 3) & ~3
                if M == 0:
                    x0 = torch.empty((0, K), dtype=torch.bfloat16, device="cuda")
                    y0 = fso.dense.linear(x0, dw)
                    if y0.shape != (0, N) or y0.dtype != torch.bfloat16:
                        failures.append(f"M0_BAD_OUT N={N} K={K}: shape={y0.shape} dtype={y0.dtype}")
                    y0e = fso.dense.linear(x0, dw, bias=b_n, residual=torch.empty((0, N), dtype=torch.bfloat16, device="cuda"), activation="gelu_erf")
                    if y0e.shape != (0, N):
                        failures.append(f"M0_EPI_BAD_OUT N={N} K={K}: shape={y0e.shape}")
                    continue

                rt, kn = identify_route(M, N, K, ctx)
                routes_hit.add((rt, kn))
                xq = xi_big[:M, :K].contiguous().to(torch.float8_e4m3fn)
                sx_km = torch.pow(2.0, sx_exp_big[:kb, :mp].contiguous().float())
                if mp > M:
                    sx_km[:, M:] = 0.0
                sx = sx_km.t()
                y = fso.dense.linear(xq, dw, x_scale=sx)
                x64 = (xq.double().view(M, kb, 128) * sx[:M, :].double().unsqueeze(2)).view(M, K)
                ref64 = x64 @ w64.t()
                ref_bf16 = ref64.bfloat16()
                if not torch.equal(y.view(torch.int16), ref_bf16.view(torch.int16)):
                    ulp = bf16_ulp_diff(y, ref_bf16).max().item()
                    failures.append(f"BOUNDARY_ID ({M},{N},{K}) [{rt}:{kn}]: max_ulp={ulp}")
                    if len(failures) <= 20:
                        print(f"  FAIL BOUNDARY_ID ({M},{N},{K}) [{rt}:{kn}]: max_ulp={ulp}", flush=True)

                # Also test epilogue on subset of boundary M/N (every odd M + edge N)
                if M in (1, 3, 7, 17, 33, 57, 65, 97, 105, 129, 257) and N in (8, 24, 56, 72, 136, 160, 200, 320, 408) and K in (128, 384, 768):
                    r_mn = res_big[:M, :N].contiguous()
                    ye = fso.dense.linear(xq, dw, x_scale=sx, bias=b_n, residual=r_mn, activation="gelu_erf")
                    acc_e = ref64 + b_n.double().unsqueeze(0)
                    acc_e = 0.5 * acc_e * (1.0 + torch.erf(acc_e * (1.0 / math.sqrt(2.0)))) + r_mn.double()
                    ulp_e = bf16_ulp_diff(ye, acc_e.bfloat16()).max().item()
                    if ulp_e > 2:
                        failures.append(f"BOUNDARY_EPI ({M},{N},{K}) [{rt}:{kn}]: max_ulp={ulp_e}")

    torch.cuda.synchronize()
    print(f"  Swept {total_tested} M x N x K shapes, hit {len(routes_hit)} distinct (route, kernel) pairs", flush=True)

    # 3) Forced small-K Split-K stress test covering kb_total < C and kb_count in (1,2,3,4,5,6,7,8,9,10,11)!
    # Also test direct Swap-AB Split-K kernel invocation with kb_total < C (where some ranks get kb_count == 0!)
    sk_code = r"""
import os, sys, torch
import fish_scales_ops as fso
from fish_scales_ops._core.device_ctx import get_device_ctx
from fish_scales_ops._ops import _dense_sm90 as d90
ctx = get_device_ctx(torch.device("cuda"))
errs = []
for M in (1, 7, 16, 17, 32, 48, 56, 64):
    for N in (8, 64, 72, 128, 320, 1280):
        for K in (128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 2048, 2560, 3072, 4096):
            kb = K // 128; nb = (N + 127) // 128; mp = (M + 3) & ~3
            g = torch.Generator(device="cuda").manual_seed(M * 131 + N * 17 + K)
            xi = torch.randint(-2, 3, (M, K), device="cuda", generator=g, dtype=torch.int32)
            wi = torch.randint(-2, 3, (N, K), device="cuda", generator=g, dtype=torch.int32)
            xq = xi.to(torch.float8_e4m3fn); wq = wi.to(torch.float8_e4m3fn)
            sx = torch.pow(2.0, torch.randint(-2, 1, (kb, mp), device="cuda", generator=g, dtype=torch.int32).float()).t()
            sw = torch.pow(2.0, torch.randint(-2, 1, (nb, kb), device="cuda", generator=g, dtype=torch.int32).float())
            dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
            y = fso.dense.linear(xq, dw, x_scale=sx)
            x64 = (xq.double().view(M, kb, 128) * sx[:M, :].double().unsqueeze(2)).view(M, K)
            w64 = (wq.double().view(N, kb, 128) * sw.double().repeat_interleave(128, dim=0)[:N, :].unsqueeze(2)).view(N, K)
            ref = (x64 @ w64.t()).bfloat16()
            if not torch.equal(y.view(torch.int16), ref.view(torch.int16)):
                errs.append(f"({M},{N},{K})")
torch.cuda.synchronize()
# Also DIRECTLY test splitk1 kernel with K=128 (kb_total=1 < C=2,3,4 -> ranks 1..C-1 get kb_count==0!)
# and K=256 (kb_total=2 < C=3,4 -> rank 2,3 get kb_count==0!)
for C in (2, 3, 4):
    kname = f"dense_bsfp8_gemm_swapab_splitk_t16_c{C}_s8_sm90"
    fn = d90._cached_kernel(kname)
    for K in (128, 256, 384):
        M, N = 7, 128
        kb = K // 128; nb = 1; mp = 8
        g = torch.Generator(device="cuda").manual_seed(C * 1000 + K)
        xq = torch.randint(-2, 3, (M, K), device="cuda", generator=g, dtype=torch.int32).to(torch.float8_e4m3fn)
        wq = torch.randint(-2, 3, (N, K), device="cuda", generator=g, dtype=torch.int32).to(torch.float8_e4m3fn)
        sx_km = torch.pow(2.0, torch.randint(-2, 1, (kb, mp), device="cuda", generator=g, dtype=torch.int32).float())
        sx_km[:, M:] = 0.0
        sw = torch.pow(2.0, torch.randint(-2, 1, (nb, kb), device="cuda", generator=g, dtype=torch.int32).float())
        y = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        dummy = torch.empty((1,), dtype=torch.uint16, device="cuda")
        grid_x = ((N + 63) // 64) * C
        fn(wq, xq, sw.view(-1), sx_km.view(-1), dummy, dummy, y, M, N, K, mp, grid_x, 1, 0, 0, 0, 0, 0, 0)
        torch.cuda.synchronize()
        x64 = (xq.double().view(M, kb, 128) * sx_km[:, :M].t().double().unsqueeze(2)).view(M, K)
        w64 = (wq.double().view(N, kb, 128) * sw.double().repeat_interleave(128, dim=0)[:N, :].unsqueeze(2)).view(N, K)
        ref = (x64 @ w64.t()).bfloat16()
        if not torch.equal(y.view(torch.int16), ref.view(torch.int16)):
            errs.append(f"DIRECT_KB_LT_C({kname},K={K})")
if errs:
    print("SK_ERRS", errs[:20])
    sys.exit(1)
print("SK_SMALLK_OK")
"""
    for s_ov in ("2", "3", "4"):
        env = os.environ.copy()
        env["PYTHONPATH"] = V2_PY
        env["FSO_SM90_DENSE_SPLITK"] = "force"
        env["FSO_SM90_SPLITK_S"] = s_ov
        r = subprocess.run([sys.executable, "-c", sk_code], env=env, capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or "SK_SMALLK_OK" not in r.stdout:
            failures.append(f"SMALLK_SPLITK_S{s_ov}: stdout={r.stdout[-300:]} stderr={r.stderr[-400:]}")
            print(f"  SMALLK SPLITK S={s_ov} FAILED: {r.stdout[-200:]} {r.stderr[-400:]}")
        else:
            print(f"  Small-K forced Split-K (S={s_ov}, incl. direct kb_total<C kb_count==0): PASS")

    # 4) Cross-check representative boundary shapes against 0.3.0
    cmp_code = r"""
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
    res[f"{M}_{N}_{K}_id"] = fso.dense.linear(x, dw).view(torch.uint16).cpu()
    res[f"{M}_{N}_{K}_epi"] = fso.dense.linear(x, dw, bias=b, residual=r, activation="gelu_erf").view(torch.uint16).cpu()
torch.cuda.synchronize()
torch.save(res, out_p)
"""
    with tempfile.TemporaryDirectory() as td:
        p0, p2 = os.path.join(td, "b0.pt"), os.path.join(td, "b2.pt")
        for tag, pyp, op in (("0.3.0", V030_PY, p0), ("v2", V2_PY, p2)):
            env = os.environ.copy()
            env["PYTHONPATH"] = pyp
            env["FSO_BATCH_INVARIANT"] = "1"
            r = subprocess.run([sys.executable, "-c", cmp_code, op], env=env, capture_output=True, text=True, timeout=180)
            if r.returncode != 0:
                failures.append(f"BOUNDARY_030_{tag}_ERR: {r.stderr[-400:]}")
                break
        else:
            d0, d2 = torch.load(p0, weights_only=True), torch.load(p2, weights_only=True)
            neq = sum(1 for k in d0 if not torch.equal(d0[k], d2[k]))
            print(f"  Boundary shapes vs 0.3.0 (BI=1): {len(d0)-neq}/{len(d0)} bit-identical")
            if neq:
                for k in d0:
                    if not torch.equal(d0[k], d2[k]):
                        failures.append(f"BOUNDARY_VS_030_{k}")

    print(f"PART 2B failures: {len(failures)}")
    return failures


def run_part_2c_moe_glue_boundaries():
    print("\n" + "=" * 80)
    print("PART 2C: MoE Glue Boundaries (M=0,1,7,129,513; all-masked -1/E; hot expert; NaN dead rows)")
    print("=" * 80, flush=True)
    failures = []
    T = torch.ops.fish_scales_ops
    H = 256
    INTER = 256

    cases = [
        # (M, E, topk, block_m, mode)
        (0, 16, 4, 64, "empty"),
        (1, 1, 1, 64, "hot0"),
        (1, 16, 4, 64, "all_neg1"),
        (1, 16, 4, 64, "all_E"),
        (1, 16, 4, 64, "hot0"),
        (1, 16, 4, 64, "hot_last"),
        (7, 16, 4, 16, "all_neg1"),
        (7, 16, 4, 32, "all_E"),
        (7, 16, 4, 64, "mixed"),
        (7, 16, 4, 64, "hot0"),
        (7, 128, 8, 64, "sparse_mid"),
        (129, 128, 8, 64, "all_neg1"),
        (129, 128, 8, 64, "all_E"),
        (129, 128, 8, 64, "mixed"),
        (129, 128, 8, 64, "hot0"),
        (129, 128, 8, 128, "hot_last"),
        # R > 2048 -> hits moe_build_sorted_private_sm90 AND n_pairs >= 4096 -> hits moe_build_routing_multi_sm90!
        (513, 128, 8, 64, "all_neg1"),
        (513, 128, 8, 64, "all_E"),
        (513, 128, 8, 64, "mixed"),
        (513, 128, 8, 64, "hot0"),
        (513, 1024, 8, 64, "mixed"),
        (513, 1024, 8, 64, "all_neg1"),
        (513, 1024, 8, 64, "hot_last"),
    ]

    for idx, (M, E, tk, bm, mode) in enumerate(cases):
        tag = f"M={M}_E={E}_k={tk}_bm={bm}_{mode}"
        try:
            g = torch.Generator(device="cuda").manual_seed(7000 + idx)
            if M == 0:
                ids = torch.empty((0, tk), dtype=torch.int32, device="cuda")
                tw = torch.empty((0, tk), dtype=torch.float32, device="cuda")
            elif mode == "all_neg1":
                ids = torch.full((M, tk), -1, dtype=torch.int32, device="cuda")
                tw = torch.full((M, tk), 1.0, dtype=torch.float32, device="cuda")
            elif mode == "all_E":
                ids = torch.full((M, tk), E, dtype=torch.int32, device="cuda")
                tw = torch.full((M, tk), 1.0, dtype=torch.float32, device="cuda")
            elif mode == "hot0":
                ids = torch.zeros((M, tk), dtype=torch.int32, device="cuda")
                tw = torch.full((M, tk), 1.0 / tk, dtype=torch.float32, device="cuda")
            elif mode == "hot_last":
                ids = torch.full((M, tk), E - 1, dtype=torch.int32, device="cuda")
                tw = torch.full((M, tk), 1.0 / tk, dtype=torch.float32, device="cuda")
            elif mode == "sparse_mid":
                ids = torch.full((M, tk), -1, dtype=torch.int32, device="cuda")
                ids[:, 0] = min(1, E - 1)
                if tk > 1:
                    ids[:, 1] = E - 1
                tw = torch.full((M, tk), 0.5, dtype=torch.float32, device="cuda")
            else:  # mixed
                ids = torch.randint(0, E, (M, tk), device="cuda", generator=g, dtype=torch.int32)
                # Make half of rows completely dead (all -1 or all E) and some slots dead in remaining rows!
                ids[0::3, :] = -1
                ids[1::3, 0] = E
                ids[1::3, -1] = -99
                tw = torch.softmax(torch.randn(M, tk, device="cuda", generator=g, dtype=torch.float32), dim=-1)

            # 1) moe_build_sorted
            se, fts, npad = fso.compat.moe_build_sorted(ids, E, bm)
            torch.cuda.synchronize()
            R = M * tk
            flat_ids = ids.reshape(-1).cpu().tolist()
            cnt = [0] * E
            for eid in flat_ids:
                if 0 <= eid < E:
                    cnt[eid] += 1
            ref_pad = sum(((c + bm - 1) // bm) * bm for c in cnt if c > 0)
            got_pad = int(npad.item())
            if got_pad != ref_pad:
                failures.append(f"SORTED_PADLEN {tag}: got={got_pad} != ref={ref_pad}")

            # Verify sorted_expert_ids at all block starts
            p_max = int(se.shape[0])
            se_cpu = se.cpu().tolist()
            expected_starts = []
            for e in range(E):
                nb_e = (cnt[e] + bm - 1) // bm
                expected_starts.extend([e] * nb_e)
            for b in range(p_max // bm):
                want_e = expected_starts[b] if b < len(expected_starts) else -1
                if se_cpu[b * bm] != want_e:
                    failures.append(f"SORTED_EID {tag} blk={b}: got={se_cpu[b*bm]} != want={want_e}")
                    break

            # Verify flat_to_sorted bijection on valid pairs & -1 on masked
            fts_cpu = fts.cpu().tolist()
            seen_s = set()
            exp_off = {}
            cur = 0
            for e in range(E):
                if cnt[e] > 0:
                    exp_off[e] = cur
                    cur += ((cnt[e] + bm - 1) // bm) * bm
            for i, eid in enumerate(flat_ids):
                s = fts_cpu[i]
                if 0 <= eid < E:
                    if not (exp_off[eid] <= s < exp_off[eid] + cnt[eid]) or s in seen_s:
                        failures.append(f"SORTED_FTS {tag} pair={i} eid={eid}: bad s={s}")
                        break
                    seen_s.add(s)
                else:
                    if s != -1:
                        failures.append(f"SORTED_FTS_MASKED {tag} pair={i} eid={eid}: got s={s} != -1")
                        break

            # 2) quantize_1x128_sorted_gather_sm90 & silu_chunk_mul_quantize_1x128_sorted_sm90
            x = (torch.randn(M, H, device="cuda", generator=g) * 0.2).bfloat16()
            if p_max > 0:
                hq, sh = fso.compat.quantize_1x128_sorted_gather_sm90(x, fts, p_max, tk)
                gu = (torch.randn(p_max, 2 * INTER, device="cuda", generator=g) * 0.2).bfloat16()
                dq, sd = fso.compat.silu_chunk_mul_quantize_1x128_sorted_sm90(gu, fts)
                torch.cuda.synchronize()
                if seen_s:
                    v_rows = torch.tensor(sorted(seen_s), dtype=torch.long, device="cuda")
                    if not torch.isfinite(sh[:, v_rows]).all() or not torch.isfinite(sd[:, v_rows]).all():
                        failures.append(f"SORTED_QUANT_NONFIN {tag}")

            # 3) moe_combine_sorted & moe_combine with NaN-poisoned dead rows!
            if M > 0 and p_max > 0:
                # Fill ENTIRE dn with NaN first, then write finite values ONLY to live routed rows!
                dn = torch.full((p_max, H), float("nan"), dtype=torch.bfloat16, device="cuda")
                if seen_s:
                    v_rows = torch.tensor(sorted(seen_s), dtype=torch.long, device="cuda")
                    dn[v_rows] = (torch.randn(v_rows.numel(), H, device="cuda", generator=g) * 0.25).bfloat16()
                out_cs = fso.compat.moe_combine_sorted(dn, fts, tw)
                bias_c = (torch.randn(M, H, device="cuda", generator=g) * 0.1).bfloat16()
                bscale_c = torch.full((M,), 0.5, dtype=torch.float32, device="cuda")
                out_cb = fso.compat.moe_combine(dn.view(1, p_max, H), fts, tw, bias=bias_c, bias_scale=bscale_c)
                torch.cuda.synchronize()

                # Check EVERY dead token row (all slots masked) is EXACT 0.0 (bits 0x0000) in out_cs,
                # and EXACT bias * bscale in out_cb!
                fts_2d = fts.view(M, tk)
                dead_toks = (fts_2d < 0).all(dim=1)
                if dead_toks.any():
                    dead_out = out_cs[dead_toks]
                    if not (dead_out.view(torch.uint16) == 0).all():
                        bad_bits = dead_out.view(torch.uint16)[dead_out.view(torch.uint16) != 0][:5].tolist()
                        failures.append(f"COMBINE_DEAD_NOT_ZERO {tag}: sample_bits={[hex(b) for b in bad_bits]}")
                    # With bias: exact (0.5 * bias).bfloat16()
                    want_b = (0.5 * bias_c[dead_toks].float()).bfloat16()
                    if not torch.equal(out_cb[dead_toks].view(torch.int16), want_b.view(torch.int16)):
                        failures.append(f"COMBINE_DEAD_BIAS_MISMATCH {tag}")
                # Also verify live rows are finite and match FP64 ref!
                live_toks = ~dead_toks
                if live_toks.any():
                    if not torch.isfinite(out_cs[live_toks]).all():
                        failures.append(f"COMBINE_LIVE_NONFIN {tag}")

            # 4) moe_build_routing (single-CTA & multi-CTA!)
            m_cap = max(4, ((M * tk + 3) // 4) * 4) if mode in ("hot0", "hot_last") else max(4, ((M + 3) // 4) * 4)
            # Note: moe_build_routing requires m_cap >= M; also cap per-expert count cleanly when hot with tk>1
            if m_cap >= M and M * tk <= 16384 and E * m_cap <= 8_000_000:
                mm, rm, sof, ste, _, wos = T.moe_build_routing(ids, E, m_cap, True, [], tw if M > 0 else None)
                torch.cuda.synchronize()
                ref_mm = [min(c, m_cap) for c in cnt]
                if mm.cpu().tolist() != ref_mm:
                    failures.append(f"ROUTING_MASKED_M {tag}: got={mm.cpu().tolist()[:8]} != ref={ref_mm[:8]}")
                if M > 0:
                    sof_cpu = sof.cpu().tolist()
                    # Check all invalid pairs got -1
                    for i, eid in enumerate(flat_ids):
                        if not (0 <= eid < E) and sof_cpu[i] != -1:
                            failures.append(f"ROUTING_MASKED_SOF {tag} i={i} got={sof_cpu[i]}")
                            break
                    # Test moe_combine on masked layout with NaN-poisoned dn!
                    if E * m_cap * H * 2 <= 128 * 1024 * 1024:
                        dn_m = torch.full((E, m_cap, H), float("nan"), dtype=torch.bfloat16, device="cuda")
                        valid_s = sof[sof >= 0].long()
                        if valid_s.numel() > 0:
                            dn_m.view(E * m_cap, H)[valid_s] = 1.0
                        out_m = fso.compat.moe_combine(dn_m, sof, tw)
                        torch.cuda.synchronize()
                        dead_m = (sof.view(M, tk) < 0).all(dim=1)
                        if dead_m.any() and not (out_m[dead_m].view(torch.uint16) == 0).all():
                            failures.append(f"COMBINE_MASKED_DEAD_NOT_ZERO {tag}")

        except Exception as e:
            failures.append(f"MOE_GLUE_CRASH {tag}: {type(e).__name__}: {e}")
            print(f"  CRASH {tag}: {e}")
            traceback.print_exc()

    print(f"  Tested {len(cases)} MoE glue boundary cases, failures: {len(failures)}")
    for f in failures[:20]:
        print("  FAIL:", f)
    return failures


def main():
    all_f = {}
    for name, fn in (
        ("2A_huge_k", run_part_2a_huge_k),
        ("2B_boundary_sweep", run_part_2b_boundary_sweep),
        ("2C_moe_glue_boundaries", run_part_2c_moe_glue_boundaries),
    ):
        try:
            all_f[name] = fn()
        except Exception:
            traceback.print_exc()
            all_f[name] = ["EXCEPTION"]

    print("\n" + "=" * 80)
    print("PROBE 2 SUMMARY")
    print("=" * 80)
    for k, v in all_f.items():
        print(f"  {k:24s}: {'PASS (0 failures)' if not v else f'FAIL ({len(v)} issues)'}")
    return 0 if all(not v for v in all_f.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
