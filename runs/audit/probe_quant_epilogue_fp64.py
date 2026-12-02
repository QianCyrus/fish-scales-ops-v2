#!/usr/bin/env python3
"""Adversarial FP64 & OOD audit probe for Shared Primitives, Quant, and Dense Epilogue.

Covers:
1. Quantization extreme values (0.0, -0.0, subnormals 1e-40..1e-10, bf16 max 3.3895e38,
   +-inf, single-NaN, all-NaN, single outlier 1e4+1e-3, all-negative, all-equal,
   UE8M0 rounding boundary 448*2^k) across v2, 0.3.0, and pure FP64.
2. Uninitialized pad-row leak in quantize_1x128(M%4!=0, K%512!=0) -> crash in
   repack_fp8_act_scales(sx, check=True).
3. Silent UE8M0 mantissa truncation in linear_fp8 / linear_qx when passed default
   non-UE8M0 FP32 scales from quantize_1x128 / quantize_128x128 (v2 vs 0.3.0).
4. Dense gelu_erf (prefill, smallm bf16x, smallm 2b, split-K, quantized) on extreme
   negative tails [-12..-2], 0, -0, +100, 1e10, +-inf, nan vs FP64 and 0.3.0.
5. silu_chunk_mul_quantize_1x32 (tanh.approx.bf16x2) on extreme values vs FP64 and 0.3.0.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F


def _fp64_ue8m0_quant_1x32(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure FP64 reference for UE8M0 1x32 quantization (with 1e-10 floor)."""
    M, K = x_bf16.shape
    x64 = x_bf16.double().reshape(M, K // 32, 32)
    # Match IEEE maxNum behavior on NaN: replace NaN with 0 for amax if any finite exists
    abs64 = x64.abs()
    finite_abs = torch.where(torch.isnan(abs64), torch.zeros_like(abs64), abs64)
    amax = finite_abs.amax(dim=-1)
    # Match kernel: if all NaN -> amax stays 0 -> clamped to 1e-10
    amax_clamped = torch.clamp(amax, min=1e-10)
    # Exact ceil(log2(amax / 448.0)) in FP64 (clamped to [-127, 127])
    # Note: for +inf -> log2=+inf -> clamped to 127 (2^127)
    raw_s = amax_clamped / 448.0
    exp = torch.ceil(torch.log2(raw_s))
    exp = torch.where(torch.isinf(raw_s), torch.full_like(exp, 127.0), exp)
    exp = exp.clamp(-127.0, 127.0)
    scale = torch.pow(2.0, exp)
    q = (x64 / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float32).to(torch.float8_e4m3fn)
    return q.reshape(M, K), scale.to(torch.float32)


def _build_quant_edge_matrix(dev: torch.device) -> tuple[torch.Tensor, list[str]]:
    """Build [16, 128] bf16 matrix with 4 labeled 32-elem blocks per row covering every OOD case."""
    rows = []
    labels = []

    def add_row(name: str, b0, b1, b2, b3):
        t = torch.zeros(128, dtype=torch.bfloat16, device=dev)
        for i, blk in enumerate((b0, b1, b2, b3)):
            t[i * 32 : (i + 1) * 32] = blk
        rows.append(t)
        labels.append(name)

    def const_b(v: float) -> torch.Tensor:
        return torch.full((32,), v, dtype=torch.bfloat16, device=dev)

    # Row 0: zeros & signed zeros
    neg0 = torch.tensor(-0.0, dtype=torch.bfloat16, device=dev).expand(32)
    add_row("zeros_pos_neg", const_b(0.0), neg0, const_b(0.0), neg0)

    # Row 1: subnormals & around 1e-10 floor
    add_row("subnormals_floor", const_b(1e-40), const_b(1e-38), const_b(1e-11), const_b(1e-10))

    # Row 2: just above floor, normal, bf16 max (3.38953139e38), -bf16 max
    bf16_max = torch.tensor(3.3895313892515355e38, dtype=torch.bfloat16, device=dev).expand(32)
    add_row("floor_to_bf16max", const_b(1e-9), const_b(1.0), bf16_max, -bf16_max)

    # Row 3: +inf, -inf, single NaN + finite, all NaN
    s_nan = const_b(1.5).clone()
    s_nan[7] = float("nan")
    add_row("inf_and_nan", const_b(float("inf")), const_b(float("-inf")), s_nan, const_b(float("nan")))

    # Row 4: single outlier spike (1e4 + 1e-3), negative outlier (-1e4 + 1e-3), all-negative, all-equal
    out1 = const_b(1e-3).clone()
    out1[0] = 1e4
    out2 = const_b(1e-3).clone()
    out2[15] = -1e4
    add_row("outliers_neg_eq", out1, out2, const_b(-3.75), const_b(2.25))

    # Row 5: Exact UE8M0 boundary 448 * 2^k (mantissa = 1.75) vs 450 (just above 448) vs 446 (just below)
    add_row("ue8m0_448_edges", const_b(448.0), const_b(450.0), const_b(446.0), const_b(224.0))

    # Row 6: Exact 1.75 * 2^k in small/large exponents (1.75*2^-10, 1.75*2^20, 1.76*2^20, 1.74*2^20)
    add_row(
        "ue8m0_exp_edges",
        const_b(1.75 * (2.0 ** -10)),
        const_b(1.75 * (2.0 ** 20)),
        const_b(1.765625 * (2.0 ** 20)),
        const_b(1.734375 * (2.0 ** 20)),
    )

    # Row 7: Mixed signs with exact cancelation / tiny + huge
    mix = torch.linspace(-100.0, 100.0, 32, device=dev, dtype=torch.bfloat16)
    add_row("mixed_lin", mix, -mix, mix * 1e-6, mix * 1e6)

    return torch.stack(rows, dim=0).contiguous(), labels


def _run_worker(out_path: str, tag: str) -> None:
    import fish_scales_ops as fso

    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    res = {}

    # 1. Quantization OOD matrix
    x_ood, labels = _build_quant_edge_matrix(dev)
    res["x_ood"] = x_ood.cpu()
    res["labels"] = labels

    q32_u, s32_u = ops.quantize_1x32(x_ood, True)
    q32_f, s32_f = ops.quantize_1x32(x_ood, False)
    q32_p, s32_p = fso.compat.quantize_1x32_fp8(x_ood)
    res["q32_u_q"] = q32_u.view(torch.uint8).cpu()
    res["q32_u_s"] = s32_u.cpu()
    res["q32_f_q"] = q32_f.view(torch.uint8).cpu()
    res["q32_f_s"] = s32_f.cpu()
    res["q32_p_q"] = q32_p.view(torch.uint8).cpu()
    res["q32_p_s"] = s32_p.t().contiguous().cpu()

    q128_u, s128_u = ops.quantize_1x128(x_ood, True)
    q128_p, s128_p = fso.compat.quantize_1x128_fp8_packed(x_ood)
    res["q128_u_q"] = q128_u.view(torch.uint8).cpu()
    res["q128_u_s"] = s128_u.cpu()
    res["q128_p_q"] = q128_p.view(torch.uint8).cpu()
    res["q128_p_s"] = s128_p.t().contiguous().cpu()

    # 128x128 OOD (tile rows 0..7 repeated to 128x128)
    w_ood = x_ood.repeat(16, 1).contiguous()
    qw_u, sw_u = ops.quantize_128x128(w_ood, True)
    res["qw_u_q"] = qw_u.view(torch.uint8).cpu()
    res["qw_u_s"] = sw_u.cpu()

    # 2. Uninitialized pad-row leak probe for quantize_1x128(M=5, K=256, ue8m0=True)
    # Poison caching allocator with non-UE8M0 float32 values (e.g. 1.234567 -> mantissa != 0!)
    poison_bufs = []
    for sz in (32, 64, 128, 256, 512, 1024):
        b = torch.full((sz,), 1.234567, dtype=torch.float32, device=dev)
        poison_bufs.append(b)
    del poison_bufs  # return poisoned blocks to PyTorch caching allocator!

    x_pad_test = torch.ones((5, 256), dtype=torch.bfloat16, device=dev) * 2.0
    q_pad, s_pad = ops.quantize_1x128(x_pad_test, True)
    res["pad_test_s"] = s_pad.cpu()
    pad_repack_err = ""
    try:
        _ = fso.compat.repack_fp8_act_scales(s_pad)
    except Exception as exc:
        pad_repack_err = f"{type(exc).__name__}: {exc}"
    res["pad_repack_err"] = pad_repack_err

    # 3. Silent UE8M0 truncation probe in linear_fp8 with default (non-UE8M0) quantize scales
    g = torch.Generator(device=dev).manual_seed(2026)
    # Use constant 1.5 so amax = 1.5 -> exact scale = 1.5/448 (mantissa != 0, UE8M0 floor = 1/512 vs exact ~1/298 -> ~1.5x drop!)
    x_tr = torch.full((16, 256), 1.5, dtype=torch.bfloat16, device=dev)
    w_tr = torch.full((256, 256), 1.5, dtype=torch.bfloat16, device=dev)
    xq_non, sx_non = fso.compat.quantize_1x128_fp8(x_tr, use_ue8m0=False)
    wq_non, sw_non = fso.compat.quantize_128x128_fp8(w_tr, use_ue8m0=False)
    trunc_err = ""
    y_trunc = None
    try:
        y_trunc = fso.compat.linear_fp8(xq_non, wq_non, sx_non, sw_non).cpu()
    except Exception as exc:
        trunc_err = f"{type(exc).__name__}: {exc}"
    res["trunc_err"] = trunc_err
    res["trunc_y"] = y_trunc
    res["trunc_ref64"] = (x_tr.double() @ w_tr.double().t()).cpu()

    # 4. Dense gelu_erf extreme-value probe via exact-accumulator bias injection!
    # Set x = 0, w = 1 -> GEMM acc = 0.0 -> bias drives exact input to gelu_erf!
    # Also test split-K path (M=128, N=128, K=4096) and small-M bf16x/2b (M=1, N=128, K=128) and prefill (M=128, N=128, K=128)!
    gelu_vals = [
        -12.0, -10.0, -8.0, -6.0, -5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.0,
        -1.0, -0.5, -0.1, -1e-4, -0.0, 0.0, 1e-4, 0.1, 0.5, 1.0, 2.0, 4.0,
        10.0, 100.0, 1e4, 1e10, 1e38, float("inf"), float("-inf"), float("nan"),
    ]
    # Pad to 128 cols (N must be multiple of 128)
    bias_list = gelu_vals + [0.0] * (128 - len(gelu_vals))
    bias_gelu = torch.tensor(bias_list, dtype=torch.bfloat16, device=dev)
    res["gelu_in"] = bias_gelu[: len(gelu_vals)].cpu()

    for case_name, M_g, K_g in (
        ("smallm_m1_k128", 1, 128),
        ("smallm_m16_k128", 16, 128),
        ("prefill_m128_k128", 128, 128),
        ("splitk_m128_k4096", 128, 4096),
    ):
        xg = torch.zeros((M_g, K_g), dtype=torch.bfloat16, device=dev)
        wg = torch.ones((128, K_g), dtype=torch.bfloat16, device=dev)
        dwg = fso.dense.prepare_weight(wg, format="mxfp8")
        xqg, sxg = fso.dense.quantize_activation(xg)
        y_bf16x = fso.dense.linear(xg, dwg, bias=bias_gelu, activation="gelu_erf")[0, : len(gelu_vals)].cpu()
        y_2b = fso.dense.linear(xqg, dwg, x_scale=sxg, bias=bias_gelu, activation="gelu_erf")[0, : len(gelu_vals)].cpu()
        res[f"gelu_{case_name}_bf16x"] = y_bf16x
        res[f"gelu_{case_name}_2b"] = y_2b

    # Also test linear_mxfp8_quantized with gelu_erf on negative tails
    xg_q = torch.zeros((128, 128), dtype=torch.bfloat16, device=dev)
    wg_q = torch.ones((128, 128), dtype=torch.bfloat16, device=dev)
    dwg_q = fso.dense.prepare_weight(wg_q, format="mxfp8")
    xqg_q, sxg_q = fso.dense.quantize_activation(xg_q)
    # Use finite negative tails [-12..-2] in cols 0..31 so block scale stays well-defined
    tails = torch.linspace(-12.0, -2.0, 32, device=dev, dtype=torch.bfloat16)
    bias_tails = torch.zeros(128, dtype=torch.bfloat16, device=dev)
    bias_tails[:32] = tails
    y_t_bf16 = fso.dense.linear(xqg_q, dwg_q, x_scale=sxg_q, bias=bias_tails, activation="gelu_erf")
    yq_t, sq_t = fso.dense.linear_quantized(xqg_q, dwg_q, x_scale=sxg_q, bias=bias_tails, activation="gelu_erf")
    res["gelu_tails_in"] = tails.cpu()
    res["gelu_tails_bf16"] = y_t_bf16[0, :32].cpu()
    res["gelu_tails_q"] = yq_t[0, :32].view(torch.uint8).cpu()
    res["gelu_tails_s"] = sq_t.t().contiguous().cpu()

    # 5. silu_chunk_mul_quantize_1x32 extreme values (tanh.approx.bf16x2)
    silu_g_vals = [
        -100.0, -20.0, -12.0, -8.0, -4.0, -2.0, -1.0, -0.5,
        -0.1, -1e-4, -0.0, 0.0, 1e-4, 0.1, 0.5, 1.0,
        2.0, 4.0, 8.0, 12.0, 20.0, 100.0, 1e4, 1e10,
        -1e10, 3.38e38, -3.38e38, float("inf"), float("-inf"), float("nan"), 1.0, -1.0,
    ]
    # Pack 4 rows: finite negative/small, finite large, extreme/inf/nan, normal random
    gu = torch.zeros((4, 256), dtype=torch.bfloat16, device=dev)
    # Row 0: gate = [-12..+12] linspace, up = 1.0 (all finite, 128 elements)
    gu[0, :128] = torch.linspace(-12.0, 12.0, 128, device=dev, dtype=torch.bfloat16)
    gu[0, 128:] = 1.0
    # Row 1: gate = silu_g_vals[:24] (all finite up to 1e10), up = 1.0
    gu[1, :32] = torch.tensor(silu_g_vals[:24] + [0.0] * 8, dtype=torch.bfloat16, device=dev)
    gu[1, 128 : 128 + 32] = 1.0
    # Row 2: extreme inf/nan in separate 32-elem blocks
    gu[2, :32] = torch.tensor(silu_g_vals, dtype=torch.bfloat16, device=dev)
    gu[2, 128 : 128 + 32] = 1.0
    # Row 3: gate = [-12..-2] negative tails, up = 1.0
    gu[3, :32] = torch.linspace(-12.0, -2.0, 32, device=dev, dtype=torch.bfloat16)
    gu[3, 128 : 128 + 32] = 1.0

    sq_u, ss_u = ops.silu_chunk_mul_quantize_1x32(gu, False)
    res["silu_gu"] = gu.cpu()
    res["silu_q"] = sq_u.view(torch.uint8).cpu()
    res["silu_s"] = ss_u.cpu()

    torch.save(res, out_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-out", default="")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--ref-python", default="/home/aniya/fso-030-kit/python")
    args = ap.parse_args()

    if args.worker_out:
        _run_worker(args.worker_out, args.tag)
        return 0

    with tempfile.TemporaryDirectory() as td:
        v2_pt = os.path.join(td, "v2.pt")
        r030_pt = os.path.join(td, "r030.pt")

        r_v2 = subprocess.run(
            [sys.executable, __file__, "--worker-out", v2_pt, "--tag", "v2"],
            env=dict(os.environ), capture_output=True, text=True,
        )
        if r_v2.returncode != 0:
            print("V2 WORKER FAILED:", r_v2.stdout, r_v2.stderr)
            return 1

        env_ref = dict(os.environ)
        env_ref["PYTHONPATH"] = args.ref_python
        r_030 = subprocess.run(
            [sys.executable, __file__, "--worker-out", r030_pt, "--tag", "030"],
            env=env_ref, capture_output=True, text=True,
        )
        if r_030.returncode != 0:
            print("0.3.0 WORKER FAILED:", r_030.stdout, r_030.stderr)
            return 1

        dv2 = torch.load(v2_pt, weights_only=False)
        d030 = torch.load(r030_pt, weights_only=False)

        print("================ 1. QUANTIZATION EXTREME VALUES (v2 vs 0.3.0 vs FP64) ================")
        x_ood = dv2["x_ood"]
        labels = dv2["labels"]
        q64, s64 = _fp64_ue8m0_quant_1x32(x_ood)

        for k in ("q32_u_q", "q32_u_s", "q32_f_q", "q32_f_s", "q32_p_q", "q32_p_s",
                  "q128_u_q", "q128_u_s", "q128_p_q", "q128_p_s", "qw_u_q", "qw_u_s"):
            a, b = dv2[k], d030[k]
            if a.dtype == torch.float32:
                eq = torch.equal(a.view(torch.int32), b.view(torch.int32))
                diff_cnt = int((a.view(torch.int32) != b.view(torch.int32)).sum().item())
            else:
                eq = torch.equal(a, b)
                diff_cnt = int((a != b).sum().item())
            print(f"  v2 vs 0.3.0  {k:12s}: bit_exact={eq} (diff_elems={diff_cnt}/{a.numel()})")
            if not eq and k.endswith("_s") and a.ndim == 2:
                for ri in range(min(a.shape[0], len(labels))):
                    if not torch.equal(a[ri].view(torch.int32), b[ri].view(torch.int32)):
                        print(f"    row {ri} ({labels[ri]}): v2={a[ri].tolist()} vs 030={b[ri].tolist()}")

        print("\n  --- v2 quantize_1x32(ue8m0=True) per-row scale & code check vs FP64 ---")
        s_v2 = dv2["q32_u_s"]
        q_v2 = dv2["q32_u_q"].view(torch.float8_e4m3fn)
        for ri, name in enumerate(labels):
            s_eq = torch.equal(s_v2[ri].view(torch.int32), s64[ri].view(torch.int32))
            q_eq = torch.equal(dv2["q32_u_q"][ri], q64[ri].view(torch.uint8))
            q_diff = int((dv2["q32_u_q"][ri] != q64[ri].view(torch.uint8)).sum().item())
            print(f"    row {ri} ({name:18s}): s_eq_fp64={str(s_eq):5s} q_eq_fp64={str(q_eq):5s} (q_diff={q_diff:3d}) | v2_s={[f'{x:.3e}' for x in s_v2[ri].tolist()]} | fp64_s={[f'{x:.3e}' for x in s64[ri].tolist()]}")

        print("\n================ 2. quantize_1x128(M=5, K=256) UNINITIALIZED PAD-ROW LEAK ================")
        for who, d in (("v2", dv2), ("0.3.0", d030)):
            sp = d["pad_test_s"]
            print(f"  [{who:5s}] scales shape={list(sp.shape)}:")
            print(f"    valid rows [0:5]: {sp[:5].tolist()}")
            print(f"    pad   rows [5:8]: {sp[5:].tolist()}  (raw hex: {[hex(x) for x in sp[5:].view(torch.uint32).flatten().tolist()]})")
            print(f"    repack_fp8_act_scales(s_pad) error: {d['pad_repack_err'] or 'NONE (succeeded)'}")

        print("\n================ 3. linear_fp8 SILENT UE8M0 MANTISSA TRUNCATION ================")
        ref_val = float(dv2["trunc_ref64"][0, 0].item())
        for who, d in (("v2", dv2), ("0.3.0", d030)):
            if d["trunc_err"]:
                print(f"  [{who:5s}] RAISED ERROR: {d['trunc_err']}")
            else:
                got = float(d["trunc_y"][0, 0].float().item())
                ratio = got / ref_val
                print(f"  [{who:5s}] NO ERROR! got={got:.4f} vs FP64_ref={ref_val:.4f} (ratio={ratio:.4f}x, rel_err={abs(got-ref_val)/ref_val:.2%})")

        print("\n================ 4. DENSE gelu_erf EXTREME VALUES (v2 vs 0.3.0 vs FP64) ================")
        g_in = dv2["gelu_in"]
        g_ref64 = F.gelu(g_in.double(), approximate="none")
        g_ref_bf16 = g_ref64.bfloat16()
        for cname in ("smallm_m1_k128", "smallm_m16_k128", "prefill_m128_k128", "splitk_m128_k4096"):
            for mode in ("bf16x", "2b"):
                k = f"gelu_{cname}_{mode}"
                v2_y = dv2[k]
                r030_y = d030[k]
                eq_030 = torch.equal(v2_y.view(torch.int16), r030_y.view(torch.int16))
                # Compare finite entries vs FP64
                fin_mask = torch.isfinite(g_in.float())
                max_ulp = 0
                diffs = []
                for idx in range(len(g_in)):
                    x_val = float(g_in[idx].float().item())
                    a_u = int(v2_y[idx].view(torch.uint16).item())
                    b_u = int(r030_y[idx].view(torch.uint16).item())
                    r_u = int(g_ref_bf16[idx].view(torch.uint16).item())
                    a_f = float(v2_y[idx].float().item())
                    r_f = float(g_ref64[idx].item())
                    if a_u != r_u or a_u != b_u:
                        diffs.append((x_val, a_f, float(r030_y[idx].float().item()), r_f, hex(a_u), hex(b_u), hex(r_u)))
                print(f"  {cname:18s} ({mode:5s}): bit_exact_vs_030={eq_030}, diffs_vs_fp64_bf16={len(diffs)}/{len(g_in)}")
                if cname == "prefill_m128_k128" and mode == "2b":
                    for item in diffs:
                        print(f"    x={item[0]:12.4g}: v2={item[1]:12.5g} ({item[4]}) | 030={item[2]:12.5g} ({item[5]}) | fp64={item[3]:12.5g} ({item[6]})")

        # Negative tails [-12..-2] detailed error vs FP64
        t_in = dv2["gelu_tails_in"]
        t_ref64 = F.gelu(t_in.double(), approximate="none")
        t_v2 = dv2["gelu_tails_bf16"]
        t_030 = d030["gelu_tails_bf16"]
        print(f"\n  gelu_erf negative tails [-12..-2]: bit_exact_vs_030={torch.equal(t_v2.view(torch.int16), t_030.view(torch.int16))}")
        print(f"  gelu_erf tails quantize: q_eq_030={torch.equal(dv2['gelu_tails_q'], d030['gelu_tails_q'])} s_eq_030={torch.equal(dv2['gelu_tails_s'], d030['gelu_tails_s'])}")
        for i in (0, 5, 10, 15, 20, 25, 28, 30, 31):
            xv = float(t_in[i].float().item())
            yv = float(t_v2[i].float().item())
            rf = float(t_ref64[i].item())
            rel = abs(yv - rf) / (abs(rf) + 1e-30)
            print(f"    x={xv:8.4f}: v2_bf16={yv:13.5e} | fp64={rf:13.5e} | abs={abs(yv-rf):.3e} | rel={rel:.3e}")

        print("\n================ 5. silu_chunk_mul_quantize_1x32 (tanh.approx.bf16x2 vs FP64) ================")
        gu = dv2["silu_gu"]
        g_part = gu[:, :128].double()
        u_part = gu[:, 128:].double()
        silu_ref64 = F.silu(g_part) * u_part
        # Dequantize v2 and 030 outputs
        for tag_i, row_desc in enumerate(("linspace[-12,12]", "finite_up_to_1e10", "extreme_inf_nan", "neg_tails[-12,-2]")):
            eq_q = torch.equal(dv2["silu_q"][tag_i], d030["silu_q"][tag_i])
            eq_s = torch.equal(dv2["silu_s"][tag_i].view(torch.int32), d030["silu_s"][tag_i].view(torch.int32))
            q_deq = dv2["silu_q"][tag_i].view(torch.float8_e4m3fn).double().reshape(4, 32) * dv2["silu_s"][tag_i].double().unsqueeze(-1)
            q_deq = q_deq.reshape(128)
            r = silu_ref64[tag_i]
            if tag_i != 2:
                sl = slice(0, 128) if tag_i == 0 else (slice(0, 24) if tag_i == 1 else slice(0, 32))
                diff = (q_deq[sl] - r[sl]).abs()
                max_abs = float(diff.max().item())
                rel_l2 = float(diff.norm().item()) / (float(r[sl].norm().item()) + 1e-30)
                print(f"  row {tag_i} ({row_desc:18s}): bit_exact_vs_030(q={eq_q}, s={eq_s}) | vs_fp64: rel_l2={rel_l2:.4e} max_abs={max_abs:.4e}")
                if tag_i == 3:
                    for j in (0, 8, 16, 24, 31):
                        print(f"    g={float(g_part[3, j]):8.4f}: deq={float(q_deq[j]):12.5e} | fp64={float(r[j]):12.5e}")
            else:
                print(f"  row {tag_i} ({row_desc:18s}): bit_exact_vs_030(q={eq_q}, s={eq_s}) | v2_s={dv2['silu_s'][2].tolist()}")
                for j in (25, 26, 27, 28, 29):
                    print(f"    g={float(g_part[2, j]):12.4g}: q_u8={hex(int(dv2['silu_q'][2, j]))} deq={float(q_deq[j]):12.4g} | fp64={float(r[j]):12.4g}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
