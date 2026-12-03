#!/usr/bin/env python3
"""Round-4 Adversarial Audit Probe 1: Dense Persistent Hybrid Stream-K & Wide-N Small-M.

Targets:
1. Static-audit confirmed SMEM WAR race in dense_mxfp8_bf16_256x128_sm120 (cstate_p at
   0x132d0 overwritten at 0x3c90 by tidx==0 before Warps 1..7 read work_tile/work_mode at 0x76a0).
2. _SK_FLAGS_CACHE[(idx, stream_id)] cross-stream CUDA Graph aliasing race / deadlock.
3. Stream-K synchronization, flag self-reset, determinism, PDL interaction, alloc_workspace
   overlap, alternating SK/non-SK shapes, and direct first-call graph capture + OOD mutation.
4. Boundary shapes (odd M, varied N, K) + ALL 8 epilogue combinations on Stream-K split tiles
   vs pure FP64 dequantized reference + OOD/NaN/Inf/-0.0 + alignment/aliasing.
5. Wide-N Small-M RT=1 routing (M<=8, K>1024) + route-query check + 1000-call TMA leak test.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import torch
import torch.nn.functional as F

import fish_scales_ops as fso
from fish_scales_ops._ops import _dense_ops, _quant_ops


def dequant_mxfp8_fp64(q_fp8: torch.Tensor, s_i32: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Exact pure-FP64 dequantization of packed UE8M0 Activation Contract v1 / Weight MXFP8.

    quantize_1x32_packed returns s_i32 = packed_km.t() of shape (m_pad, kp) with stride (1, m_pad).
    """
    kp = k // 128
    q_f64 = q_fp8.to(torch.float64)
    # s_i32 has logical shape [m_pad, kp] (or [kp, m_pad] if already K-major); normalize to [rows, kp]
    if s_i32.dim() == 2 and s_i32.shape[1] == kp and s_i32.shape[0] >= rows:
        s_rk = s_i32[:rows, :].contiguous()  # [rows, kp] int32
    else:
        stride_r = s_i32.numel() // kp
        s_rk = s_i32.reshape(kp, stride_r)[:, :rows].t().contiguous()
    b0 = (s_rk & 0xFF).to(torch.int64)
    b1 = ((s_rk >> 8) & 0xFF).to(torch.int64)
    b2 = ((s_rk >> 16) & 0xFF).to(torch.int64)
    b3 = ((s_rk >> 24) & 0xFF).to(torch.int64)
    exp = torch.stack([b0, b1, b2, b3], dim=-1).reshape(rows, kp * 4)
    scale = torch.where(
        exp == 255,
        torch.tensor(float("nan"), dtype=torch.float64, device=q_fp8.device),
        torch.pow(2.0, (exp - 127).to(torch.float64)),
    )
    return (q_f64.reshape(rows, kp * 4, 32) * scale.unsqueeze(-1)).reshape(rows, k)


def dequant_mxfp8_fp32(q_fp8: torch.Tensor, s_i32: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    kp = k // 128
    if s_i32.dim() == 2 and s_i32.shape[1] == kp and s_i32.shape[0] >= rows:
        s_rk = s_i32[:rows, :].contiguous()
    else:
        stride_r = s_i32.numel() // kp
        s_rk = s_i32.reshape(kp, stride_r)[:, :rows].t().contiguous()
    exp = torch.stack([(s_rk >> (8 * i)) & 0xFF for i in range(4)], dim=-1).reshape(rows, kp * 4)
    scale = torch.pow(2.0, (exp - 127).float())
    return (q_fp8.float().reshape(rows, kp * 4, 32) * scale.unsqueeze(-1)).reshape(rows, k)


def ref_dense_fp64(
    x_q: torch.Tensor, sx: torch.Tensor,
    w_q: torch.Tensor, sw: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    act: int = 0,
) -> torch.Tensor:
    """Exact 0.3.0 epilogue order: act(acc + bias) + residual in pure FP64."""
    M, K = x_q.shape
    N = w_q.shape[0]
    xf = dequant_mxfp8_fp64(x_q, sx, M, K)
    wf = dequant_mxfp8_fp64(w_q, sw, N, K)
    acc = xf @ wf.t()
    if bias is not None:
        acc = acc + bias.to(torch.float64).unsqueeze(0)
    if act == 1:
        acc = acc * 0.5 * (1.0 + torch.erf(acc * (1.0 / math.sqrt(2.0))))
    if residual is not None:
        acc = acc + residual.to(torch.float64)
    return acc.to(torch.bfloat16)


def metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float, bool]:
    finite = bool(torch.isfinite(out).all().item())
    a = out.to(torch.float64).flatten()
    b = ref.to(torch.float64).flatten()
    max_abs = float((a - b).abs().max().item()) if a.numel() else 0.0
    bn = float(b.norm().item())
    if bn == 0.0 and float(a.norm().item()) == 0.0:
        return 1.0, 0.0, max_abs, finite
    cos = float(F.cosine_similarity(a, b, dim=0).item()) if (bn > 0 and float(a.norm().item()) > 0) else 0.0
    rel_l2 = float((a - b).norm().item() / (bn + 1e-30))
    return cos, rel_l2, max_abs, finite


def run_subproc(mode: str, extra_env: dict[str, str] | None = None, timeout_s: int = 20) -> tuple[int, str]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    cmd = [sys.executable, __file__, "--subproc", mode]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired as e:
        out = ""
        if e.stdout:
            out += e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else e.stdout
        if e.stderr:
            out += e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else e.stderr
        return 124, f"TIMEOUT({timeout_s}s) — LIKELY GPU DEADLOCK! partial={out[-400:]}"


def subproc_256x128_war_race():
    """Stress dense_mxfp8_bf16_256x128_sm120 cstate_p SMEM WAR race across DP/SK & epi/no-epi.

    Crafted to maximize Warp-0 vs Warp-1..7 skew at tile boundaries:
    - Small K (128, 256, 512) so p_done=1 quickly -> Warp 0 does ZERO TMA work in _p3_8w_prod_step!
    - Distinct per-tile values so any tile-ID overwrite shows up as huge error!
    - Asymmetric GELU branch values (Warp 0 rows in |x|>=4 fast branch, Warps 2..7 rows in |x|<1 slow branch)!
    - Both DP-only AND DP->SK transitions (where work_mode flips 0->1/2 -> deadlock or corruption!).
    """
    dev = torch.device("cuda:0")
    torch.manual_seed(12345)
    cases = [
        ("K128_DP_M4096_N4608_noepi",  4096, 4608, 128, False, False),
        ("K128_DP_M4096_N4608_epi",    4096, 4608, 128, True,  True),
        ("K128_DP_M2049_N4608_epi",    2049, 4608, 128, True,  True),
        ("K128_DP_M4097_N4608_epi",    4097, 4608, 128, True,  True),
        ("K256_DP_M4097_N4608_epi",    4097, 4608, 256, True,  True),
        ("K512_SK_M4096_N4608_noepi",  4096, 4608, 512, False, False),
        ("K512_SK_M4096_N4608_epi",    4096, 4608, 512, True,  True),
        ("K512_SK_M4097_N4608_epi",    4097, 4608, 512, True,  True),
        ("K512_SK_M2049_N6144_epi",    2049, 6144, 512, True,  True),
        ("K512_SK_M4096_N6144_asym",   4096, 6144, 512, True,  True),
        ("K2048_SK_M4097_N4608_epi",   4097, 4608, 2048, True, True),
    ]
    for name, M, N, K, use_epi, asym_gelu in cases:
        route = _dense_ops.mxfp8_dense_route_sm120(M, N, K)
        # Distinct per-256-row-tile & per-128-col-tile magnitudes so tile swap is unmistakable!
        mt = torch.arange(M, device=dev) // 256
        nt = torch.arange(N, device=dev) // 128
        in_tile_r = torch.arange(M, device=dev) % 256
        if asym_gelu:
            # Rows 0..63 (Warp 0/1) -> large value (~10.0, fast GELU |x|>=4); rows 64..255 -> small (~0.3, slow poly!)
            rmag = torch.where(in_tile_r < 64, (mt.float() + 5.0) * 0.25, (mt.float() % 7 + 1.0) * 0.015)
        else:
            rmag = ((mt % 15) - 7.0).float() * 0.1 + 0.05
        cmag = ((nt % 13) - 6.0).float() * 0.1 + 0.05
        x = (rmag[:, None].expand(M, K) + torch.randn(M, K, device=dev) * 0.01).to(torch.bfloat16).contiguous()
        w = (cmag[:, None].expand(N, K) + torch.randn(N, K, device=dev) * 0.01).to(torch.bfloat16).contiguous()
        x_q, sx = _quant_ops.quantize_1x32_packed(x, True)
        w_q, sw = _quant_ops.quantize_1x32_packed(w, True)
        bias = torch.randn(N, device=dev, dtype=torch.bfloat16) * 0.25 if use_epi else None
        res = torch.randn(M, N, device=dev, dtype=torch.bfloat16) * 0.25 if use_epi else None
        act = 1 if use_epi else 0

        ref = dequant_mxfp8_fp32(x_q, sx, M, K) @ dequant_mxfp8_fp32(w_q, sw, N, K).t()
        if bias is not None:
            ref = ref + bias.float().unsqueeze(0)
        if act == 1:
            ref = ref * 0.5 * (1.0 + torch.erf(ref * (1.0 / math.sqrt(2.0))))
        if res is not None:
            ref = ref + res.float()
        ref_bf16 = ref.to(torch.bfloat16)
        del ref
        torch.cuda.synchronize()

        n_iters = 200
        bad_iters = 0
        worst_diff = 0.0
        worst_bad_elems = 0
        first_sample = ""
        for it in range(n_iters):
            y = _dense_ops.linear_mxfp8_raw(x_q, w_q, sx, sw, bias, res, act)
            diff = (y.float() - ref_bf16.float()).abs()
            tol = 0.05 + 0.03 * ref_bf16.float().abs()
            bad_mask = (diff > tol) | (~torch.isfinite(y))
            n_bad = int(bad_mask.sum().item())
            if n_bad > 0:
                bad_iters += 1
                mx = float(diff.max().item())
                worst_diff = max(worst_diff, mx)
                worst_bad_elems = max(worst_bad_elems, n_bad)
                if not first_sample:
                    idx = bad_mask.nonzero(as_tuple=False)[0]
                    rr, cc = int(idx[0].item()), int(idx[1].item())
                    first_sample = f"it={it} @({rr},{cc}) got={y[rr,cc].item():.4f} exp={ref_bf16[rr,cc].item():.4f}"
        torch.cuda.synchronize()
        print(
            f"  {name:28s} route={route[:2]} ws={route[7]:8d} | bad={bad_iters:3d}/{n_iters} "
            f"max_bad_elems={worst_bad_elems:8d} max_diff={worst_diff:9.4f} {first_sample}",
            flush=True,
        )


def subproc_sk_flags_cross_stream():
    """Prove _SK_FLAGS_CACHE[(idx, stream_id)] cross-stream CUDA Graph aliasing corruption/deadlock."""
    dev = torch.device("cuda:0")
    # Two distinct Stream-K graphs captured on the SAME capture stream s_cap (standard PyTorch pattern!)
    # BOTH MUST have sk_ws > 0!
    # g1: M=1024, N=6144, K=2048 (128x128 SK, tiles=384, dp=170, sk=214, grid_x=170)
    # g2: M=512,  N=6144, K=1024 (128x128 SK, tiles=192, dp=0,   sk=192, grid_x=170)
    M1, N1, K1 = 1024, 6144, 2048
    M2, N2, K2 = 512, 6144, 1024
    r1 = _dense_ops.mxfp8_dense_route_sm120(M1, N1, K1)
    r2 = _dense_ops.mxfp8_dense_route_sm120(M2, N2, K2)
    print(f"  g1=({M1},{N1},{K1}) route={r1} | g2=({M2},{N2},{K2}) route={r2}", flush=True)
    assert r1[7] > 0 and r2[7] > 0, f"Both shapes must use Stream-K! got r1={r1} r2={r2}"
    x1 = torch.full((M1, K1), 1.0, device=dev, dtype=torch.bfloat16)
    w1 = torch.full((N1, K1), 1.0, device=dev, dtype=torch.bfloat16)
    x2 = torch.full((M2, K2), -2.0, device=dev, dtype=torch.bfloat16)
    w2 = torch.full((N2, K2), 1.0, device=dev, dtype=torch.bfloat16)
    xq1, sx1 = _quant_ops.quantize_1x32_packed(x1, True)
    wq1, sw1 = _quant_ops.quantize_1x32_packed(w1, True)
    xq2, sx2 = _quant_ops.quantize_1x32_packed(x2, True)
    wq2, sw2 = _quant_ops.quantize_1x32_packed(w2, True)

    s_cap = torch.cuda.Stream()
    with torch.cuda.stream(s_cap):
        _ = _dense_ops.linear_mxfp8_raw(xq1, wq1, sx1, sw1)
        _ = _dense_ops.linear_mxfp8_raw(xq2, wq2, sx2, sw2)
    torch.cuda.synchronize()
    cap_key = (0, int(s_cap.cuda_stream))
    flags_t = _dense_ops._SK_FLAGS_CACHE[cap_key]
    print(f"  cached_flags_ptr=0x{flags_t.data_ptr():x} cache_keys={len(_dense_ops._SK_FLAGS_CACHE)}", flush=True)

    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=s_cap):
        y1 = _dense_ops.linear_mxfp8_raw(xq1, wq1, sx1, sw1)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2, stream=s_cap):
        y2 = _dense_ops.linear_mxfp8_raw(xq2, wq2, sx2, sw2)
    torch.cuda.synchronize()

    # Launch bursts back-to-back on TWO concurrent streams s1, s2 WITHOUT synchronizing inside the burst!
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    corrupt1 = 0
    corrupt2 = 0
    for burst in range(30):
        # Enqueue 12 overlapping launches on each stream simultaneously!
        for _ in range(12):
            with torch.cuda.stream(s1):
                g1.replay()
            with torch.cuda.stream(s2):
                g2.replay()
        torch.cuda.synchronize()
        e1 = float((y1.float() - float(K1)).abs().max().item())
        e2 = float((y2.float() + float(2 * K2)).abs().max().item())
        if e1 > 0.0:
            corrupt1 += 1
            if corrupt1 <= 3:
                print(f"  [burst {burst}] CORRUPT y1: max_err={e1} min={y1.min().item()} max={y1.max().item()}", flush=True)
        if e2 > 0.0:
            corrupt2 += 1
            if corrupt2 <= 3:
                print(f"  [burst {burst}] CORRUPT y2: max_err={e2} min={y2.min().item()} max={y2.max().item()}", flush=True)
    flags_nz = int((flags_t != 0).sum().item())
    print(f"  RESULT: corrupt1={corrupt1}/30 corrupt2={corrupt2}/30 flags_nonzero_after={flags_nz}", flush=True)


def subproc_sk_flags_graph_vs_eager():
    """Replay graph g1 (captured on s_cap) on s_other while running eager SK on s_cap concurrently."""
    dev = torch.device("cuda:0")
    M1, N1, K1 = 1024, 6144, 2048
    M2, N2, K2 = 512, 6144, 1024
    r1 = _dense_ops.mxfp8_dense_route_sm120(M1, N1, K1)
    r2 = _dense_ops.mxfp8_dense_route_sm120(M2, N2, K2)
    assert r1[7] > 0 and r2[7] > 0, f"Both shapes must use Stream-K! got r1={r1} r2={r2}"
    x1 = torch.full((M1, K1), 1.0, device=dev, dtype=torch.bfloat16)
    w1 = torch.full((N1, K1), 1.0, device=dev, dtype=torch.bfloat16)
    x2 = torch.full((M2, K2), -2.0, device=dev, dtype=torch.bfloat16)
    w2 = torch.full((N2, K2), 1.0, device=dev, dtype=torch.bfloat16)
    xq1, sx1 = _quant_ops.quantize_1x32_packed(x1, True)
    wq1, sw1 = _quant_ops.quantize_1x32_packed(w1, True)
    xq2, sx2 = _quant_ops.quantize_1x32_packed(x2, True)
    wq2, sw2 = _quant_ops.quantize_1x32_packed(w2, True)

    s_cap = torch.cuda.Stream()
    with torch.cuda.stream(s_cap):
        _ = _dense_ops.linear_mxfp8_raw(xq1, wq1, sx1, sw1)
    torch.cuda.synchronize()
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=s_cap):
        y1 = _dense_ops.linear_mxfp8_raw(xq1, wq1, sx1, sw1)
    torch.cuda.synchronize()

    s_other = torch.cuda.Stream()
    corrupt1 = corrupt2 = 0
    for burst in range(25):
        ys2 = []
        for _ in range(8):
            with torch.cuda.stream(s_other):
                g1.replay()
            with torch.cuda.stream(s_cap):
                ys2.append(_dense_ops.linear_mxfp8_raw(xq2, wq2, sx2, sw2))
        torch.cuda.synchronize()
        e1 = float((y1.float() - float(K1)).abs().max().item())
        e2 = max(float((yy.float() + float(2 * K2)).abs().max().item()) for yy in ys2)
        if e1 > 0.0:
            corrupt1 += 1
            if corrupt1 <= 3:
                print(f"  [burst {burst}] CORRUPT y1: max_err={e1}", flush=True)
        if e2 > 0.0:
            corrupt2 += 1
            if corrupt2 <= 3:
                print(f"  [burst {burst}] CORRUPT y2: max_err={e2}", flush=True)
    print(f"  RESULT: corrupt1={corrupt1}/25 corrupt2={corrupt2}/25", flush=True)


def subproc_sk_backtoback_pdl():
    """Direct first-call capture (no warmup!) + back-to-back SK/non-SK + OOD mutation (PDL=0/1, SK=0/1)."""
    dev = torch.device("cuda:0")
    torch.manual_seed(99)
    M, N, K = 512, 6144, 2048
    x1 = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
    w1 = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.5
    x2 = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
    w2 = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.5
    xq1, sx1 = _quant_ops.quantize_1x32_packed(x1, True)
    wq1, sw1 = _quant_ops.quantize_1x32_packed(w1, True)
    xq2, sx2 = _quant_ops.quantize_1x32_packed(x2, True)
    wq2, sw2 = _quant_ops.quantize_1x32_packed(w2, True)

    # Also a non-SK shape (M=128, N=2048, K=2048 -> 16 tiles, 128x64 or 64x64, rel_pdl=1!)
    x0 = torch.randn(128, 2048, device=dev, dtype=torch.bfloat16) * 0.5
    w0 = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16) * 0.5
    xq0, sx0 = _quant_ops.quantize_1x32_packed(x0, True)
    wq0, sw0 = _quant_ops.quantize_1x32_packed(w0, True)

    ref0 = ref_dense_fp64(xq0, sx0, wq0, sw0)
    ref1 = ref_dense_fp64(xq1, sx1, wq1, sw1)
    ref2 = ref_dense_fp64(xq2, sx2, wq2, sw2)
    ref3 = ref_dense_fp64(xq1, sx1, wq2, sw2)

    # Direct first-call graph capture WITHOUT eager warmup on fresh stream!
    s_fresh = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s_fresh):
        y0 = _dense_ops.linear_mxfp8_raw(xq0, wq0, sx0, sw0)  # non-SK (rel_pdl=1)
        y1 = _dense_ops.linear_mxfp8_raw(xq1, wq1, sx1, sw1)  # SK
        y2 = _dense_ops.linear_mxfp8_raw(xq2, wq2, sx2, sw2)  # SK (reuses partials workspace!)
        y3 = _dense_ops.linear_mxfp8_raw(xq1, wq2, sx1, sw2)  # SK
    torch.cuda.synchronize()

    bad = 0
    for _ in range(30):
        g.replay()
    torch.cuda.synchronize()
    for lbl, y, ref in [("y0_nonSK", y0, ref0), ("y1_SK", y1, ref1), ("y2_SK", y2, ref2), ("y3_SK", y3, ref3)]:
        c, r, mx, fin = metrics(y, ref)
        if not fin or c < 0.9999 or r > 5e-3:
            bad += 1
        print(f"  direct_first_cap {lbl:8s}: cos={c:.6f} rel_l2={r:.5e} max_abs={mx:.4f} fin={fin}", flush=True)

    # In-place OOD mutation of inputs after capture!
    x1_ood = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 15.0
    w1_ood = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 15.0
    xq1_n, sx1_n = _quant_ops.quantize_1x32_packed(x1_ood, True)
    wq1_n, sw1_n = _quant_ops.quantize_1x32_packed(w1_ood, True)
    xq1.copy_(xq1_n); sx1.copy_(sx1_n); wq1.copy_(wq1_n); sw1.copy_(sw1_n)
    ref1_ood = ref_dense_fp64(xq1, sx1, wq1, sw1)
    ref3_ood = ref_dense_fp64(xq1, sx1, wq2, sw2)
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    for lbl, y, ref in [("y1_ood", y1, ref1_ood), ("y2_same", y2, ref2), ("y3_ood", y3, ref3_ood)]:
        c, r, mx, fin = metrics(y, ref)
        if not fin or c < 0.9999 or r > 5e-3:
            bad += 1
        print(f"  post_ood_mut     {lbl:8s}: cos={c:.6f} rel_l2={r:.5e} max_abs={mx:.4f} fin={fin}", flush=True)
    print(f"  RESULT: bad={bad} PDL_DIS={os.environ.get('FSO_DISABLE_PDL', '0')} SK_DIS={os.environ.get('FSO_DISABLE_STREAMK', '0')}", flush=True)


def run_main():
    dev = torch.device("cuda:0")
    print("=" * 72)
    print("ROUND-4 AUDIT PROBE 1: DENSE PERSISTENT HYBRID STREAM-K & WIDE-N SMALL-M")
    print("=" * 72)

    print("\n[1] 256x128 SMEM cstate_p WAR Race Stress (subprocess, 45s timeout)")
    rc, out = run_subproc("256x128_war_race", timeout_s=45)
    print(f"  rc={rc}\n{out}", flush=True)

    print("\n[2] _SK_FLAGS_CACHE Cross-Stream CUDA Graph Aliasing (subprocess, 15s timeout)")
    rc1, out1 = run_subproc("sk_flags_cross_stream", timeout_s=15)
    print(f"  two_graphs_from_same_cap_stream: rc={rc1}\n{out1}", flush=True)
    rc2, out2 = run_subproc("sk_flags_graph_vs_eager", timeout_s=15)
    print(f"  graph_vs_eager_same_flags: rc={rc2}\n{out2}", flush=True)

    print("\n[3] Direct First-Call Graph Capture + Back-to-Back SK + OOD Mutation (PDL=0/1, SK=0/1)")
    for env_tag, env_d in [
        ("default(PDL=1,SK=1)", {"FSO_DISABLE_PDL": "0", "FSO_DISABLE_STREAMK": "0"}),
        ("PDL=0,SK=1",          {"FSO_DISABLE_PDL": "1", "FSO_DISABLE_STREAMK": "0"}),
        ("PDL=1,SK=0",          {"FSO_DISABLE_PDL": "0", "FSO_DISABLE_STREAMK": "1"}),
    ]:
        rc, out = run_subproc("sk_backtoback_pdl", extra_env=env_d, timeout_s=25)
        print(f"  [{env_tag}] rc={rc}\n{out}", flush=True)

    print("\n[4] Boundary Shapes, Odd M/N/K, ALL 8 Fused Epilogues on Stream-K Split Tiles vs Pure FP64")
    torch.manual_seed(2026)
    shapes_basic = [
        (1, 128, 128), (7, 256, 256), (15, 384, 384), (17, 128, 512),
        (127, 256, 256), (129, 128, 384), (255, 256, 128), (257, 384, 512),
        (383, 4608, 2048), (513, 4608, 2048), (1025, 6144, 2048),
        (513, 6144, 512), (2049, 4608, 2048), (2049, 6144, 512), (4097, 4608, 128),
    ]
    fail_basic = 0
    for M, N, K in shapes_basic:
        route = _dense_ops.mxfp8_dense_route_sm120(M, N, K)
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
        w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.5
        xq, sx = _quant_ops.quantize_1x32_packed(x, True)
        wq, sw = _quant_ops.quantize_1x32_packed(w, True)
        y = _dense_ops.linear_mxfp8_raw(xq, wq, sx, sw)
        if M <= 1025:
            ref = ref_dense_fp64(xq, sx, wq, sw)
            c, r, mx, fin = metrics(y, ref)
        else:
            sel = torch.cat([
                torch.arange(0, 64, device=dev),
                torch.arange(M // 2 - 32, M // 2 + 32, device=dev),
                torch.arange(M - 64, M, device=dev),
            ])
            xf = dequant_mxfp8_fp64(xq, sx, M, K)[sel]
            wf = dequant_mxfp8_fp64(wq, sw, N, K)
            ref_s = (xf @ wf.t()).to(torch.bfloat16)
            c, r, mx, fin = metrics(y[sel], ref_s)
            fin = fin and bool(torch.isfinite(y).all().item())
        ok = fin and c > 0.9999 and r < 5e-3
        if not ok:
            fail_basic += 1
        print(f"  ({M:4d},{N:4d},{K:4d}) tm={route[0]:3d}x{route[1]:3d} sk_ws={route[7]:8d} | cos={c:.6f} rel_l2={r:.5e} max_abs={mx:.4f} fin={fin} {'PASS' if ok else 'FAIL'}", flush=True)

    print("\n  -- 8 Epilogue Combos on Stream-K Split Tiles (128x128 SK & 256x128 SK) + 2B-aligned bias/res --")
    for M, N, K in [(513, 4608, 2048), (1025, 6144, 2048), (2049, 6144, 2048), (4097, 4608, 2048)]:
        route = _dense_ops.mxfp8_dense_route_sm120(M, N, K)
        assert route[7] > 0, f"Expected SK active for {(M,N,K)}, got {route}"
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
        w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.5
        xq, sx = _quant_ops.quantize_1x32_packed(x, True)
        wq, sw = _quant_ops.quantize_1x32_packed(w, True)
        b_big = torch.randn(N + 3, device=dev, dtype=torch.bfloat16) * 0.5
        r_big = torch.randn(M * N + 3, device=dev, dtype=torch.bfloat16) * 0.5
        b_odd = b_big[1:1 + N]
        r_odd = r_big[1:1 + M * N].view(M, N)
        sel = torch.cat([torch.arange(0, 32, device=dev), torch.arange(M - 32, M, device=dev)])
        xf = dequant_mxfp8_fp64(xq, sx, M, K)[sel]
        wf = dequant_mxfp8_fp64(wq, sw, N, K)
        dot_s = xf @ wf.t()
        fail_epi = 0
        for hb in (0, 1):
            for hr in (0, 1):
                for ac in (0, 1):
                    bi = b_odd if hb else None
                    ri = r_odd if hr else None
                    y = _dense_ops.linear_mxfp8_raw(xq, wq, sx, sw, bi, ri, ac)
                    acc = dot_s.clone()
                    if hb:
                        acc = acc + b_odd.to(torch.float64).unsqueeze(0)
                    if ac:
                        acc = acc * 0.5 * (1.0 + torch.erf(acc * (1.0 / math.sqrt(2.0))))
                    if hr:
                        acc = acc + r_odd[sel].to(torch.float64)
                    ref_s = acc.to(torch.bfloat16)
                    c, r, mx, fin = metrics(y[sel], ref_s)
                    ok = fin and c > 0.9999 and r < 5e-3
                    if not ok:
                        fail_epi += 1
                        print(f"    FAIL ({M},{N},{K}) b={hb} r={hr} a={ac}: cos={c:.6f} rel_l2={r:.5e} max_abs={mx:.4f} fin={fin}", flush=True)
        y_ref_det = _dense_ops.linear_mxfp8_raw(xq, wq, sx, sw, b_odd, r_odd, 1)
        det_mismatch = 0
        for _ in range(19):
            y_cur = _dense_ops.linear_mxfp8_raw(xq, wq, sx, sw, b_odd, r_odd, 1)
            if not torch.equal(y_cur, y_ref_det):
                det_mismatch += 1
        flags_nz = sum(int((v != 0).sum().item()) for v in _dense_ops._SK_FLAGS_CACHE.values())
        print(f"  SK ({M},{N},{K}) tm={route[0]}x{route[1]} ws={route[7]}: 8_epi_fails={fail_epi}/8 det_mismatch={det_mismatch}/19 flags_nz={flags_nz}", flush=True)

    print("\n  -- OOD Spikes, NaN, Inf, -0.0 on Stream-K Split Tiles (513x4608x2048) --")
    M, N, K = 513, 4608, 2048
    x_sp = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.1
    x_sp[:, :32] *= 1024.0
    x_sp[:, 32:64] *= 1e-3
    w_sp = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.1
    w_sp[:, :32] *= 512.0
    xq, sx = _quant_ops.quantize_1x32_packed(x_sp, True)
    wq, sw = _quant_ops.quantize_1x32_packed(w_sp, True)
    y_sp = _dense_ops.linear_mxfp8_raw(xq, wq, sx, sw)
    sel = torch.arange(0, 64, device=dev)
    ref_sp = (dequant_mxfp8_fp64(xq, sx, M, K)[sel] @ dequant_mxfp8_fp64(wq, sw, N, K).t()).to(torch.bfloat16)
    c, r, mx, fin = metrics(y_sp[sel], ref_sp)
    print(f"  OOD_spikes_SK: cos={c:.6f} rel_l2={r:.5e} max_abs={mx:.4f} fin={fin}", flush=True)

    x_edge = torch.zeros(M, K, device=dev, dtype=torch.bfloat16)
    x_edge[0, 0] = float("nan")
    x_edge[1, 0] = float("inf")
    x_edge[2, :] = -0.0
    x_edge[3:, :] = 1.0
    w_edge = torch.ones(N, K, device=dev, dtype=torch.bfloat16)
    xq, sx = _quant_ops.quantize_1x32_packed(x_edge, True)
    wq, sw = _quant_ops.quantize_1x32_packed(w_edge, True)
    y_edge = _dense_ops.linear_mxfp8_raw(xq, wq, sx, sw)
    row0_nan = bool(torch.isnan(y_edge[0]).all().item())
    row1_nonfin = bool((~torch.isfinite(y_edge[1])).all().item())
    row2_zero = bool((y_edge[2] == 0.0).all().item())
    row3_exact = float((y_edge[3:].float() - float(K)).abs().max().item())
    print(f"  NaN/Inf/-0.0_isolation_SK: row0_all_nan={row0_nan} row1_nonfin={row1_nonfin} row2_zero={row2_zero} row3+_max_err={row3_exact}", flush=True)

    # Check N % 128 != 0 refusal & misaligned x/w/y refusal
    for bad_tag, fn in [
        ("N=192_non128", lambda: _dense_ops.linear_mxfp8_raw(
            torch.zeros(128, 128, device=dev, dtype=torch.float8_e4m3fn),
            torch.zeros(192, 128, device=dev, dtype=torch.float8_e4m3fn),
            torch.zeros(128, 1, device=dev, dtype=torch.int32),
            torch.zeros(192, 1, device=dev, dtype=torch.int32),
        )),
        ("bf16x_unaligned_x", lambda: _dense_ops.linear_mxfp8_bf16x(
            torch.zeros(4 * 2048 + 2, device=dev, dtype=torch.bfloat16)[1:1 + 4 * 2048].view(4, 2048),
            torch.zeros(4608, 2048, device=dev, dtype=torch.float8_e4m3fn),
            torch.zeros(4608, 16, device=dev, dtype=torch.int32),
        )),
    ]:
        try:
            _ = fn()
            torch.cuda.synchronize()
            print(f"  {bad_tag}: NO_ERROR (CHECK!)", flush=True)
        except Exception as exc:
            print(f"  {bad_tag}: raised {type(exc).__name__}: {str(exc)[:100]}", flush=True)

    print("\n[5] Wide-N Small-M RT=1 Routing (M<=8, K>1024) + Route Query Check vs FP64")
    fail_sm = 0
    for M in (1, 2, 4, 7, 8):
        for N in (128, 2048, 4608, 6144, 8192):
            for K in (1024, 2048, 4096):
                x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
                w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.5
                xq, sx = _quant_ops.quantize_1x32_packed(x, True)
                wq, sw = _quant_ops.quantize_1x32_packed(w, True)
                bias = torch.randn(N, device=dev, dtype=torch.bfloat16) * 0.25
                res = torch.randn(M, N, device=dev, dtype=torch.bfloat16) * 0.25
                y_pre = _dense_ops.linear_mxfp8_raw(xq, wq, sx, sw, bias, res, 1)
                y_bfx = _dense_ops.linear_mxfp8_bf16x(x, wq, sw, bias, res, 1)
                ref = ref_dense_fp64(xq, sx, wq, sw, bias, res, 1)
                c1, r1, mx1, f1 = metrics(y_pre, ref)
                c2, r2, mx2, f2 = metrics(y_bfx, ref)
                if not (f1 and f2 and c1 > 0.9999 and c2 > 0.999 and r1 < 5e-3 and r2 < 2e-2):
                    fail_sm += 1
                    print(f"  FAIL smallm ({M},{N},{K}): pre=({c1:.6f},{r1:.4e}) bfx=({c2:.6f},{r2:.4e})", flush=True)
    r_q_4608 = _dense_ops.mxfp8_dense_smallm_route_sm120(4, 4608, 2048, True)
    r_q_6144 = _dense_ops.mxfp8_dense_smallm_route_sm120(4, 6144, 2048, True)
    print(f"  Wide-N Small-M 75 shapes (prequant+bf16x, bias+res+gelu): fails={fail_sm}/75", flush=True)
    print(f"  Route query check (M=4,K=2048): N=4608->rt={r_q_4608[2]} grid={r_q_4608[7]} | N=6144->rt={r_q_6144[2]} grid={r_q_6144[7]} (actual launch uses RT=1!)", flush=True)

    print("\n[6] 1,000-Call Varying-Shape TMA Descriptor & Memory Leak Test (128x128 + 256x128 SK & non-SK)")
    ms_pool = [128, 256, 512, 513, 1024, 1025, 2048, 2049, 2560, 4096]
    ns_pool = [2048, 4608, 6144]
    ks_pool = [512, 1024, 2048]
    x_max = torch.randn(max(ms_pool), max(ks_pool), device=dev, dtype=torch.bfloat16) * 0.2
    w_max = torch.randn(max(ns_pool), max(ks_pool), device=dev, dtype=torch.bfloat16) * 0.2
    xq_cache = {}
    wq_cache = {}
    for M in ms_pool:
        for K in ks_pool:
            xq_cache[(M, K)] = _quant_ops.quantize_1x32_packed(x_max[:M, :K].contiguous(), True)
    for N in ns_pool:
        for K in ks_pool:
            wq_cache[(N, K)] = _quant_ops.quantize_1x32_packed(w_max[:N, :K].contiguous(), True)
    for M in ms_pool:
        for N in ns_pool:
            for K in ks_pool:
                xq_, sx_ = xq_cache[(M, K)]
                wq_, sw_ = wq_cache[(N, K)]
                _ = _dense_ops.linear_mxfp8_raw(xq_, wq_, sx_, sw_)
    torch.cuda.synchronize()
    free0, _ = torch.cuda.mem_get_info(dev)
    alloc0 = torch.cuda.memory_allocated(dev)
    for i in range(1000):
        M = ms_pool[i % len(ms_pool)]
        N = ns_pool[(i // len(ms_pool)) % len(ns_pool)]
        K = ks_pool[(i // (len(ms_pool) * len(ns_pool))) % len(ks_pool)]
        xq_, sx_ = xq_cache[(M, K)]
        wq_, sw_ = wq_cache[(N, K)]
        y = _dense_ops.linear_mxfp8_raw(xq_, wq_, sx_, sw_)
        del y
    torch.cuda.synchronize()
    free1, _ = torch.cuda.mem_get_info(dev)
    alloc1 = torch.cuda.memory_allocated(dev)
    drv_delta_mb = (free0 - free1) / (1024.0 * 1024.0)
    torch_delta_mb = (alloc1 - alloc0) / (1024.0 * 1024.0)
    print(f"  1000 varying-shape TMA/SK calls: driver_free_delta_MB={drv_delta_mb:+.2f} torch_alloc_delta_MB={torch_delta_mb:+.2f}", flush=True)


def subproc_war_race_single():
    """Minimal single launch of 256x128 persistent DP+SK & 128x128 SK for compute-sanitizer --tool racecheck."""
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    # Case A: 256x128 persistent DP+SK (M=2049, N=6144, K=512 -> 432 tiles = 3 waves, SK active)
    # Case B: 256x128 persistent pure DP (M=2049, N=4608, K=128 -> 324 tiles = 2 waves, SK inactive)
    # Case C: 128x128 persistent SK (M=512, N=6144, K=1024 -> 192 tiles, SK active)
    for tag, (M, N, K) in [
        ("256x128_DP", (2049, 4608, 128)),
        ("256x128_SK", (2049, 6144, 512)),
        ("128x128_SK", (512, 6144, 1024)),
    ]:
        r = _dense_ops.mxfp8_dense_route_sm120(M, N, K)
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.25
        w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.25
        xq, sx = _quant_ops.quantize_1x32_packed(x, True)
        wq, sw = _quant_ops.quantize_1x32_packed(w, True)
        torch.cuda.synchronize()
        print(f"LAUNCH {tag} shape=({M},{N},{K}) route={r}", flush=True)
        y = _dense_ops.linear_mxfp8_raw(xq, wq, sx, sw)
        torch.cuda.synchronize()
        print(f"DONE   {tag} y[0,0]={y[0,0].item():.4f}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--subproc":
        mode = sys.argv[2]
        if mode == "256x128_war_race":
            subproc_256x128_war_race()
        elif mode == "sk_flags_cross_stream":
            subproc_sk_flags_cross_stream()
        elif mode == "sk_flags_graph_vs_eager":
            subproc_sk_flags_graph_vs_eager()
        elif mode == "sk_backtoback_pdl":
            subproc_sk_backtoback_pdl()
        elif mode == "war_race_single":
            subproc_war_race_single()
        else:
            raise SystemExit(f"unknown subproc mode {mode}")
    else:
        run_main()
