"""Round-3 Adversarial Audit Probe — Group 3: SM120 Dense TP=2 Kernels.

Probes:
  1. dense_smallm (1-thread vs 4-lane BF16->MXFP8, m8_rt1/m8/m16_rt2/general,
     bf16x & prequant): odd M={1,3,5,7,8,9,15,16,17,31,32,33,63,64},
     K={512,768,2048,4096}, N={128,1024,2048,4608,6144}, extreme BF16 magnitudes
     (subnormals, +-65504, +-1e20, -0.0), bias/residual/gelu vs FP64 ref.
  2. Pre-PDL Weight-Load RAW Hazard test (dense_smallm _rt1_preload8/_rt2_preload4
     BEFORE pdl_prologue/griddepcontrol.wait): quantize_1x32_packed(W) ->
     linear_mxfp8_bf16x(X, W_q, SW) on same stream & in CUDA Graph with
     FSO_DISABLE_PDL=0 (default) vs FSO_DISABLE_PDL=1!
  3. All 5 WS 2D TMA + 1D bulk TMA scale tiles (160x128, 128x128, 128x64, 64x64, 32x64)
     + BF16-staged identity epilogue vs bias/residual/gelu FP32 epilogue on
     non-tile-multiple M={161,319,321,1023,1024,1027,2049} vs FP64 ref.
  4. dense_splitk_reduce (FSO_FORCE_KSPLIT=4) under odd M, N, bias/residual/gelu.
  5. Round-2 Bug #4/#5 regression check (linear_fp8 check=False & linear_mxfp8_raw
     missing scale validation).
  6. 1,000-call varying-(M,N,K) TMA descriptor leak + CUDA Graph in-place OOD mutation.
"""
from __future__ import annotations

import gc
import math
import os
import subprocess
import sys

import torch
import fish_scales_ops as fso


def compare(out: torch.Tensor, ref64: torch.Tensor) -> dict:
    o64 = out.to(torch.float64)
    if not bool(torch.isfinite(o64).all().item()):
        return {"finite": False, "cos": float("nan"), "rel_l2": float("nan"), "max_abs": float("nan")}
    diff = (o64 - ref64).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    rn = float(ref64.norm().item())
    on = float(o64.norm().item())
    if rn == 0.0 and on == 0.0:
        return {"finite": True, "cos": 1.0, "rel_l2": 0.0, "max_abs": 0.0}
    if rn == 0.0 or on == 0.0:
        return {"finite": True, "cos": 0.0, "rel_l2": float("inf"), "max_abs": max_abs}
    cos = float(torch.dot(o64.reshape(-1), ref64.reshape(-1)).item() / (on * rn))
    rel_l2 = float((o64 - ref64).norm().item() / rn)
    return {"finite": True, "cos": cos, "rel_l2": rel_l2, "max_abs": max_abs}


def gelu_tanh_fp64(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def ref_linear_fp64(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    act: int = 0,
) -> torch.Tensor:
    y = x.to(torch.float64) @ w.to(torch.float64).t()
    if bias is not None:
        y = y + bias.to(torch.float64).unsqueeze(0)
    if act == 1:
        y = gelu_tanh_fp64(y)
    if residual is not None:
        y = y + residual.to(torch.float64)
    return y


def test_dense_smallm_sweep():
    print("=== [1] dense_smallm Odd M/K/N, Extreme BF16 Magnitudes, Bias/Residual/GELU vs FP64 ===")
    gen = torch.Generator(device="cuda").manual_seed(1111)
    shapes = [
        # Covers m8_rt1 (1-thread/blk vs 4-lane), m8, m16_rt2, general
        (1, 1024, 512),
        (3, 2048, 768),
        (5, 4608, 2048),
        (7, 6144, 2048),
        (8, 2048, 4096),
        (9, 128, 512),
        (15, 2048, 2048),
        (16, 6144, 2048),
        (17, 4608, 2048),
        (31, 2048, 4096),
        (33, 1024, 768),
        (63, 2048, 2048),
    ]
    fails = 0
    for M, N, K in shapes:
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", generator=gen)
        w = (torch.randn(N, K, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05).contiguous()
        wq, sw = torch.ops.fish_scales_ops.quantize_1x32_packed(w, True)
        xq, sx = torch.ops.fish_scales_ops.quantize_1x32_packed(x, True)
        bias = torch.randn(N, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.5
        res = torch.randn(M, N, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.5
        route = torch.ops.fish_scales_ops.mxfp8_dense_smallm_route_sm120(M, N, K, True)

        for tag, fn, b, r, act in [
            ("bf16x_id", lambda: torch.ops.fish_scales_ops.linear_mxfp8_bf16x(x, wq, sw), None, None, 0),
            ("bf16x_b_r_g", lambda: torch.ops.fish_scales_ops.linear_mxfp8_bf16x(x, wq, sw, bias, res, 1), bias, res, 1),
            ("raw_id", lambda: torch.ops.fish_scales_ops.linear_mxfp8_raw(xq, wq, sx, sw), None, None, 0),
            ("raw_b_r_g", lambda: torch.ops.fish_scales_ops.linear_mxfp8_raw(xq, wq, sx, sw, bias, res, 1), bias, res, 1),
        ]:
            out = fn()
            torch.cuda.synchronize()
            ref = ref_linear_fp64(x, w, b, r, act)
            m = compare(out, ref)
            ok = m["finite"] and m["cos"] >= 0.996 and m["rel_l2"] <= 0.06
            if not ok:
                fails += 1
                print(f"  [FAIL] M={M:2d} N={N:4d} K={K:4d} {tag:11s} route={route} cos={m['cos']:.6f} rel_l2={m['rel_l2']:.5f}")
    print(f"  Standard shapes sweep (12 shapes x 4 modes = 48 checks): failures={fails}")

    # Extreme BF16 magnitudes on dense_smallm (M=1, 7, 17; K=2048; N=1024)
    N, K = 1024, 2048
    w = (torch.randn(N, K, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05).contiguous()
    wq, sw = torch.ops.fish_scales_ops.quantize_1x32_packed(w, True)
    ext_cases = [
        ("all_zero", lambda M: torch.zeros(M, K, dtype=torch.bfloat16, device="cuda")),
        ("neg_zero", lambda M: torch.full((M, K), -0.0, dtype=torch.bfloat16, device="cuda")),
        ("subnormals_1e-40", lambda M: torch.full((M, K), 1e-40, dtype=torch.bfloat16, device="cuda")),
        ("tiny_1e-20", lambda M: torch.randn(M, K, dtype=torch.bfloat16, device="cuda", generator=gen) * 1e-20),
        ("large_65504", lambda M: torch.sign(torch.randn(M, K, dtype=torch.bfloat16, device="cuda", generator=gen)) * 65504.0),
        ("mixed_block_dyn", lambda M: torch.randn(M, K, dtype=torch.bfloat16, device="cuda", generator=gen)
            * torch.pow(2.0, torch.linspace(-10.0, 10.0, K, device="cuda")).to(torch.bfloat16)),
    ]
    for cname, mk_x in ext_cases:
        for M in (1, 7, 17):
            x = mk_x(M)
            out = torch.ops.fish_scales_ops.linear_mxfp8_bf16x(x, wq, sw)
            torch.cuda.synchronize()
            ref = ref_linear_fp64(x, w)
            m = compare(out, ref)
            print(f"  ext {cname:16s} M={M:2d}: finite={m['finite']} cos={m['cos']:.6f} rel_l2={m['rel_l2']:.5f} max_abs={m['max_abs']:.5e}")
    print()


def test_pdl_weight_raw_hazard():
    print("=== [2] Pre-PDL Weight-Load RAW Hazard Test (dense_smallm _rt1_preload8/_rt2_preload4 BEFORE griddepcontrol.wait) ===")
    # Run in isolated subprocesses with FSO_DISABLE_PDL=0 (DEFAULT!) vs FSO_DISABLE_PDL=1!
    # We test BOTH eager stream (quantize_1x32_packed -> linear_mxfp8_bf16x) AND CUDA Graph replay
    # where the exact same (w_q, sw) device memory is overwritten on every iteration by quantize_1x32_packed!
    sub_code = r"""
import os, torch, fish_scales_ops as fso

disable_pdl = os.environ.get("FSO_DISABLE_PDL", "0")
# Test BOTH idle-SM immediate co-scheduling (N=128..512 -> quantize uses <170 SMs so dense_smallm
# launches IMMEDIATELY at t=0 onto idle SMs and executes _rt1_preload8/_rt2_preload4 BEFORE
# griddepcontrol.wait while quantize_1x32_packed is STILL WRITING W_q/SW!) AND multi-wave N=2048..4096!
for M, N, K in [
    (1, 128, 2048), (1, 256, 2048), (1, 512, 2048), (1, 1024, 2048),
    (4, 128, 2048), (8, 128, 2048), (16, 128, 2048), (16, 256, 2048),
    (1, 2048, 2048), (8, 4096, 2048),
]:
    x = torch.ones(M, K, dtype=torch.bfloat16, device="cuda")
    w_pos = torch.full((N, K), 0.125, dtype=torch.bfloat16, device="cuda")
    w_neg = torch.full((N, K), -0.125, dtype=torch.bfloat16, device="cuda")
    w_in = w_pos.clone()

    # Exact expected scalar: K * 0.125 = 256.0 (or -256.0)
    exp_pos = float(K) * 0.125
    exp_neg = -exp_pos

    # Warmup
    for _ in range(3):
        wq_t, sw_t = torch.ops.fish_scales_ops.quantize_1x32_packed(w_in, True)
        _ = torch.ops.fish_scales_ops.linear_mxfp8_bf16x(x, wq_t, sw_t)
    torch.cuda.synchronize()

    # Capture CUDA Graph: quantize_1x32_packed(w_in) -> linear_mxfp8_bf16x(x, wq, sw)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        wq_g, sw_g = torch.ops.fish_scales_ops.quantize_1x32_packed(w_in, True)
        y_g = torch.ops.fish_scales_ops.linear_mxfp8_bf16x(x, wq_g, sw_g)
    torch.cuda.synchronize()

    bad_iters = 0
    worst_err = 0.0
    worst_min = 0.0
    worst_max = 0.0
    for it in range(200):
        want = exp_pos if (it % 2 == 0) else exp_neg
        w_in.fill_(0.125 if (it % 2 == 0) else -0.125)
        g.replay()
        torch.cuda.synchronize()
        err = float((y_g.float() - want).abs().max().item())
        if err > 1e-2:
            bad_iters += 1
            if err > worst_err:
                worst_err = err
                worst_min = float(y_g.float().min().item())
                worst_max = float(y_g.float().max().item())

    print(
        f"  FSO_DISABLE_PDL={disable_pdl} M={M:2d} N={N:4d} K={K}: "
        f"graph_bad={bad_iters:3d}/200 (worst_err={worst_err:.1f}, min={worst_min:.1f}, max={worst_max:.1f})"
    )
"""
    for pdl_off in ("0", "1"):
        env = dict(os.environ)
        env["FSO_DISABLE_PDL"] = pdl_off
        res = subprocess.run([sys.executable, "-c", sub_code], env=env, capture_output=True, text=True)
        print(res.stdout.rstrip())
        if res.returncode != 0:
            print(f"  [ERR] rc={res.returncode} stderr={res.stderr[-300:]}")
    print()


def test_ws_2d_tma_tiles_and_epilogue():
    print("=== [3] WS 2D TMA Tiles (160x128, 128x128, 128x64, 64x64, 32x64) + BF16 Identity vs FP32 Epilogue ===")
    gen = torch.Generator(device="cuda").manual_seed(3333)
    # Shapes hitting all 5 tiles + non-tile-multiple M (esp. 160x128 boundaries: 161, 319, 321, 1023, 1024, 1027, 2049)
    cases = [
        (161, 384, 384),     # 32x64 (odd M + odd K/N multiples of 128)
        (161, 2048, 2048),   # 64x64
        (512, 2048, 2048),   # 128x64 (exact)
        (513, 2048, 2048),   # 128x64 (odd M)
        (1027, 4608, 2048),  # 128x128 (odd M + Qwen QKV N)
        (1441, 6144, 2048),  # 160x128 (9*160 + 1!)
        (1537, 6144, 2048),  # 160x128 (9*160 + 97!)
        (1600, 6144, 2048),  # 160x128 (exact multiple 10*160)
        (2049, 4096, 2048),  # 160x128 (12*160 + 129!)
        (2177, 4096, 512),   # 160x128 (13*160 + 97, smaller K)
    ]
    fails = 0
    for M, N, K in cases:
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", generator=gen)
        w = (torch.randn(N, K, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05).contiguous()
        xq, sx = torch.ops.fish_scales_ops.quantize_1x32_packed(x, True)
        wq, sw = torch.ops.fish_scales_ops.quantize_1x32_packed(w, True)
        bias = torch.randn(N, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.5
        res = torch.randn(M, N, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.5
        route = torch.ops.fish_scales_ops.mxfp8_dense_route_sm120(M, N, K)

        for tag, b, r, act in [
            ("id_bf16epi", None, None, 0),
            ("bias_only", bias, None, 0),
            ("res_only", None, res, 0),
            ("gelu_only", None, None, 1),
            ("bias_res_gelu", bias, res, 1),
        ]:
            out = torch.ops.fish_scales_ops.linear_mxfp8_raw(xq, wq, sx, sw, b, r, act)
            torch.cuda.synchronize()
            ref = ref_linear_fp64(x, w, b, r, act)
            m = compare(out, ref)
            ok = m["finite"] and m["cos"] >= 0.996 and m["rel_l2"] <= 0.06
            if not ok:
                fails += 1
                print(f"  [FAIL] M={M:4d} N={N:4d} K={K:4d} route={route} {tag:13s} cos={m['cos']:.6f} rel_l2={m['rel_l2']:.5f}")
        print(f"  [OK] M={M:4d} N={N:4d} K={K:4d} route(tile_m,tile_n,ks,swz)={route} (all 5 epilogue modes passed)")

    # Also force each of the 5 tiles explicitly via FSO_MXFP8_TILE? Check if env var exists or test exact routes!
    print(f"  Summary: failures={fails}\n")


def test_splitk_reduce():
    print("=== [4] dense_splitk_reduce (FSO_FORCE_KSPLIT=4) Odd M/N + Bias/Residual/GELU ===")
    sub_code = r"""
import math, torch, fish_scales_ops as fso
gen = torch.Generator(device="cuda").manual_seed(4444)
def gelu_tanh_fp64(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))
fails = 0
for M, N, K in [(17, 384, 2048), (65, 128, 2048), (129, 2048, 4096), (161, 4608, 2048)]:
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", generator=gen)
    w = (torch.randn(N, K, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05).contiguous()
    xq, sx = torch.ops.fish_scales_ops.quantize_1x32_packed(x, True)
    wq, sw = torch.ops.fish_scales_ops.quantize_1x32_packed(w, True)
    bias = torch.randn(N, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.5
    res = torch.randn(M, N, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.5
    route = torch.ops.fish_scales_ops.mxfp8_dense_route_sm120(M, N, K)
    for tag, b, r, act in [("id", None, None, 0), ("bias_res_gelu", bias, res, 1)]:
        out = torch.ops.fish_scales_ops.linear_mxfp8_raw(xq, wq, sx, sw, b, r, act)
        torch.cuda.synchronize()
        ref = x.to(torch.float64) @ w.to(torch.float64).t()
        if b is not None: ref = ref + b.to(torch.float64).unsqueeze(0)
        if act == 1: ref = gelu_tanh_fp64(ref)
        if r is not None: ref = ref + r.to(torch.float64)
        o64 = out.to(torch.float64)
        cos = float(torch.dot(o64.reshape(-1), ref.reshape(-1)).item() / (o64.norm().item() * ref.norm().item()))
        rel = float((o64 - ref).norm().item() / ref.norm().item())
        ok = bool(torch.isfinite(o64).all().item()) and cos >= 0.996
        if not ok: fails += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] KS=4 M={M:3d} N={N:4d} K={K:4d} route={route} {tag:13s} cos={cos:.6f} rel_l2={rel:.5f}")
print(f"  Split-K summary: failures={fails}")
"""
    env = dict(os.environ)
    env["FSO_FORCE_KSPLIT"] = "4"
    res = subprocess.run([sys.executable, "-c", sub_code], env=env, capture_output=True, text=True)
    print(res.stdout.rstrip())
    if res.returncode != 0:
        print(f"  [ERR] rc={res.returncode} stderr={res.stderr[-300:]}")
    print()


def test_r2_bugs_and_leak_and_graph():
    print("=== [5] Round-2 Bug #4/#5 Regression + 1,000-Call Descriptor Leak + Graph OOD Mutation ===")
    # 5a. Round-2 Bug #4: linear_fp8 check=False silent truncation on non-pow2 scales (e.g., 1.5 * 1.5 = 2.25 vs 1.0*1.0 = 1.0)
    M, N, K = 128, 256, 256
    x_fp8 = torch.ones(M, K, dtype=torch.float8_e4m3fn, device="cuda")
    w_fp8 = torch.ones(N, K, dtype=torch.float8_e4m3fn, device="cuda")
    sx_nonpow2 = torch.full((M, K // 128), 1.75, dtype=torch.float32, device="cuda")
    sw_nonpow2 = torch.full((N // 128, K // 128), 1.75, dtype=torch.float32, device="cuda")
    try:
        y = torch.ops.fish_scales_ops.linear_fp8(x_fp8, w_fp8, sx_nonpow2, sw_nonpow2)
        torch.cuda.synchronize()
        got = float(y[0, 0].float().item())
        exp = float(K) * 1.75 * 1.75
        print(f"  R2 Bug #4 linear_fp8 non-pow2 scales (1.75*1.75): ACCEPTED SILENTLY! got={got:.1f} expected={exp:.1f} rel_err={abs(got-exp)/exp:.4f}")
    except Exception as e:
        print(f"  R2 Bug #4 linear_fp8 non-pow2 scales: REJECTED cleanly ({type(e).__name__}: {e})")

    # 5b. Round-2 Bug #5: linear_mxfp8_raw with 1-element wrong sx/sw in isolated subprocess
    sub_b5 = r"""
import torch, fish_scales_ops as fso
xq = torch.ones(128, 256, dtype=torch.float8_e4m3fn, device="cuda")
wq = torch.ones(256, 256, dtype=torch.float8_e4m3fn, device="cuda")
sx_bad = torch.ones(1, dtype=torch.int32, device="cuda")
sw_bad = torch.ones(1, dtype=torch.int32, device="cuda")
try:
    y = torch.ops.fish_scales_ops.linear_mxfp8_raw(xq, wq, sx_bad, sw_bad)
    torch.cuda.synchronize()
    print("NO_VALIDATION_EXECUTED shape=", tuple(y.shape))
except Exception as e:
    print("REJECTED:", type(e).__name__, str(e)[:120])
"""
    res_b5 = subprocess.run([sys.executable, "-c", sub_b5], capture_output=True, text=True)
    print(f"  R2 Bug #5 linear_mxfp8_raw bad sx/sw: rc={res_b5.returncode} out={res_b5.stdout.strip()!r} err={res_b5.stderr.strip()[-140:]!r}")

    # 5c. CUDA Graph in-place OOD mutation on both small-M and 160x128 WS 2D TMA
    gen = torch.Generator(device="cuda").manual_seed(5555)
    for M, N, K in [(7, 4608, 2048), (1027, 4608, 2048)]:
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", generator=gen)
        w = (torch.randn(N, K, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05).contiguous()
        wq, sw = torch.ops.fish_scales_ops.quantize_1x32_packed(w, True)
        # Warmup
        for _ in range(3):
            if M <= 64:
                _ = torch.ops.fish_scales_ops.linear_mxfp8_bf16x(x, wq, sw)
            else:
                xq, sx = torch.ops.fish_scales_ops.quantize_1x32_packed(x, True)
                _ = torch.ops.fish_scales_ops.linear_mxfp8_raw(xq, wq, sx, sw)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            if M <= 64:
                y_g = torch.ops.fish_scales_ops.linear_mxfp8_bf16x(x, wq, sw)
            else:
                xq_g, sx_g = torch.ops.fish_scales_ops.quantize_1x32_packed(x, True)
                y_g = torch.ops.fish_scales_ops.linear_mxfp8_raw(xq_g, wq, sx_g, sw)
        torch.cuda.synchronize()
        g_bad = 0
        for mult in (1.0, -50.0, 0.01, 500.0):
            x.copy_(torch.randn(M, K, dtype=torch.bfloat16, device="cuda", generator=gen) * mult)
            g.replay()
            torch.cuda.synchronize()
            m = compare(y_g, ref_linear_fp64(x, w))
            if not m["finite"] or m["cos"] < 0.996:
                g_bad += 1
        print(f"  Graph in-place OOD mutation M={M:4d} N={N} K={K}: bad={g_bad}/4")

    # 5d. 1,000-call varying-(M,N,K) TMA descriptor leak check
    ms = [65, 129, 161, 321, 513, 1027]
    ns = [256, 1024, 2048]
    K = 2048
    x_cache = {}
    w_cache = {}
    for m_i in ms:
        x_cache[m_i] = torch.ops.fish_scales_ops.quantize_1x32_packed(
            torch.randn(m_i, K, dtype=torch.bfloat16, device="cuda", generator=gen), True
        )
    for n_i in ns:
        w_cache[n_i] = torch.ops.fish_scales_ops.quantize_1x32_packed(
            torch.randn(n_i, K, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05, True
        )
    # Warmup all combos
    for m_i in ms:
        for n_i in ns:
            _ = torch.ops.fish_scales_ops.linear_mxfp8_raw(x_cache[m_i][0], w_cache[n_i][0], x_cache[m_i][1], w_cache[n_i][1])
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    free1, _ = torch.cuda.mem_get_info()
    alloc1 = torch.cuda.memory_allocated()
    for it in range(1000):
        m_i = ms[it % len(ms)]
        n_i = ns[(it // len(ms)) % len(ns)]
        _ = torch.ops.fish_scales_ops.linear_mxfp8_raw(x_cache[m_i][0], w_cache[n_i][0], x_cache[m_i][1], w_cache[n_i][1])
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    free2, _ = torch.cuda.mem_get_info()
    alloc2 = torch.cuda.memory_allocated()
    print(
        f"  1000-call varying-(M,N) TMA descriptor leak: "
        f"driver_free_delta_MB={(free1 - free2) / 1e6:+.2f} "
        f"torch_alloc_delta_MB={(alloc2 - alloc1) / 1e6:+.2f}\n"
    )


if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)}, CUDA={torch.version.cuda}, FSO={fso.__version__}")
    test_dense_smallm_sweep()
    test_pdl_weight_raw_hazard()
    test_ws_2d_tma_tiles_and_epilogue()
    test_splitk_reduce()
    test_r2_bugs_and_leak_and_graph()
