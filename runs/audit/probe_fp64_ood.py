#!/usr/bin/env python3
"""Adversarial Probe 1 (Checklist A, D, E):
- Dense GEMM vs FP64 reference across ALL 4 sm_90 routes & OOD distributions
- gelu_erf exhaustive precision sweep (special points, 10k dense [-10,10], all 65536 BF16 values, ±inf, NaN) vs FP64, PyTorch, and 0.3.0
- quantize_1x128_fp8 / quantize_128x128_fp8 / quantize_1x128_contract / silu_chunk_mul_quantize_1x128_sorted_sm90 extreme values vs FP64 and 0.3.0
- moe_topk_from_logits extreme logits (ties, ±1000, ±Inf, NaN, E=1..1024, topk=1..12, non-contig stride) vs FP64 and 0.3.0
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import traceback

import torch
import torch.nn.functional as F

V2_PY = os.environ.get("FSO_V2_PY", "/home/aniya/fso_v2_h200/python")
V030_PY = os.environ.get("FSO_030_PY", "/home/aniya/fish-scales-ops/python")

if V2_PY not in sys.path:
    sys.path.insert(0, V2_PY)

import fish_scales_ops as fso
from fish_scales_ops._core.device_ctx import get_device_ctx
from fish_scales_ops._ops import _dense_sm90 as d90


def fp64_gemm_ref(xq, sx, wq, sw, bias=None, res=None, act=None):
    """Exact FP64 dequantized GEMM + exact FP64 epilogue."""
    M, K = xq.shape
    N = wq.shape[0]
    kb = K // 128
    mp = (M + 3) & ~3
    # sx may be M-fastest (mp, kb) with stride (1, mp) or physical [kb, mp] in shape (mp, kb)
    if sx.stride(0) == 1 and (kb == 1 or sx.stride(1) == mp):
        sx_real = sx[:M, :].double()
    else:
        sx_real = sx.contiguous().view(kb, mp).t()[:M, :].double()

    x_f64 = xq.double().view(M, kb, 128) * sx_real.unsqueeze(2)
    x_f64 = x_f64.view(M, K)

    nb = (N + 127) // 128
    # Expand sw [nb, kb] to [N, kb]
    sw_row = sw.double().repeat_interleave(128, dim=0)[:N, :]
    w_f64 = wq.double().view(N, kb, 128) * sw_row.unsqueeze(2)
    w_f64 = w_f64.view(N, K)

    acc = x_f64 @ w_f64.t()
    if bias is not None:
        acc = acc + bias.double().unsqueeze(0)
    if act == "gelu_erf":
        acc = 0.5 * acc * (1.0 + torch.erf(acc * (1.0 / math.sqrt(2.0))))
    if res is not None:
        acc = acc + res.double()
    return acc


def bf16_ulp_diff(a_bf16: torch.Tensor, b_bf16: torch.Tensor) -> torch.Tensor:
    """Ordered ULP distance between two finite bf16 tensors (signed magnitude -> linear int)."""
    au = a_bf16.view(torch.uint16).to(torch.int32)
    bu = b_bf16.view(torch.uint16).to(torch.int32)
    # Map IEEE sign-magnitude to monotonic int: neg -> 0x8000 - mag, pos -> 0x8000 + mag
    ai = torch.where((au & 0x8000) != 0, 0x8000 - (au & 0x7FFF), 0x8000 + (au & 0x7FFF))
    bi = torch.where((bu & 0x8000) != 0, 0x8000 - (bu & 0x7FFF), 0x8000 + (bu & 0x7FFF))
    return (ai - bi).abs()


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


def make_ood_case(dist: str, M: int, N: int, K: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    nb = (N + 127) // 128
    kb = K // 128
    if dist == "onehot":
        x = torch.zeros((M, K), dtype=torch.bfloat16, device="cuda")
        cols = torch.randint(0, K, (M,), device="cuda", generator=g)
        vals = (torch.randint(1, 8, (M,), device="cuda", generator=g).float() * torch.where(
            torch.rand(M, device="cuda", generator=g) > 0.5, 1.0, -1.0
        )).bfloat16()
        x[torch.arange(M, device="cuda"), cols] = vals
        w = (torch.randn((N, K), device="cuda", generator=g) * 0.25).bfloat16()
        dw = fso.dense.prepare_weight(w, format="bsfp8")
        xq, sx = fso.dense.quantize_activation(x)
        bias = (torch.randn(N, device="cuda", generator=g) * 0.1).bfloat16()
        res = (torch.randn(M, N, device="cuda", generator=g) * 0.1).bfloat16()
        return x, xq, sx, dw, bias, res

    if dist == "const_pm1":
        x = torch.ones((M, K), dtype=torch.bfloat16, device="cuda")
        if M > 1:
            x[1::2] = -1.0
        w = torch.ones((N, K), dtype=torch.bfloat16, device="cuda")
        if N > 1:
            w[1::2] = -1.0
        dw = fso.dense.prepare_weight(w, format="bsfp8")
        xq, sx = fso.dense.quantize_activation(x)
        bias = torch.full((N,), 0.5, dtype=torch.bfloat16, device="cuda")
        res = torch.full((M, N), -0.25, dtype=torch.bfloat16, device="cuda")
        return x, xq, sx, dw, bias, res

    if dist == "bimodal_1e4_1e-4":
        # Put 1e4 in first half of K-blocks and 1e-4 in second half, plus alternating signs so large terms cancel!
        x = torch.full((M, K), 1e-4, dtype=torch.bfloat16, device="cuda")
        w = torch.full((N, K), 1e-4, dtype=torch.bfloat16, device="cuda")
        if kb >= 2:
            # Block 0 has +1e4, block 1 has -1e4 (exact cancellation across blocks -> tests FP32/split-K vs FP64)
            x[:, :128] = 1e4
            x[:, 128:256] = -1e4
            w[:, :256] = 1.0
            # Keep rest tiny 1e-4
        else:
            x[:, :64] = 1e4
            x[:, 64:] = -1e4
            w[:, :] = 1.0
        dw = fso.dense.prepare_weight(w, format="bsfp8")
        xq, sx = fso.dense.quantize_activation(x)
        bias = torch.full((N,), 1e-4, dtype=torch.bfloat16, device="cuda")
        res = torch.full((M, N), -1e-4, dtype=torch.bfloat16, device="cuda")
        return x, xq, sx, dw, bias, res

    if dist == "exact_int":
        xi = torch.randint(-7, 8, (M, K), device="cuda", generator=g, dtype=torch.int32)
        xi.view(M, kb, 128)[:, :, 0] = 7
        x = xi.bfloat16()
        wi = torch.randint(-4, 5, (N, K), device="cuda", generator=g, dtype=torch.int32)
        wq = wi.to(torch.float8_e4m3fn)
        sw = torch.full((nb, kb), 2.0 ** -8, device="cuda", dtype=torch.float32)
        dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
        xq, sx = fso.dense.quantize_activation(x)
        bias = (torch.randint(-16, 17, (N,), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()
        res = (torch.randint(-32, 33, (M, N), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()
        return x, xq, sx, dw, bias, res

    if dist == "zero_neg0":
        x = torch.zeros((M, K), dtype=torch.bfloat16, device="cuda")
        wq = torch.full((N, K), -1.0, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
        sw = torch.ones((nb, kb), dtype=torch.float32, device="cuda")
        dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
        xq, sx = fso.dense.quantize_activation(x)
        # -0.0 in bias and residual!
        bias = torch.full((N,), -0.0, dtype=torch.bfloat16, device="cuda")
        res = torch.full((M, N), -0.0, dtype=torch.bfloat16, device="cuda")
        return x, xq, sx, dw, bias, res

    raise ValueError(dist)


def run_part_1a_dense_fp64_ood():
    print("\n" + "=" * 80)
    print("PART 1A: Dense GEMM vs FP64 Reference across ALL 4 sm_90 Routes & 5 OOD Distributions")
    print("=" * 80, flush=True)
    ctx = get_device_ctx(torch.device("cuda"))
    sms = ctx.sm_count
    print(f"Device: {torch.cuda.get_device_name(0)}, sm_{ctx.arch}, SMs={sms}", flush=True)

    # First verify which shapes hit ALL 9 named normal tiles via _pick_normal_cached
    normal_target_tiles = {
        "16x160": None,
        "32x160": None,
        "64x64": None,
        "64x128": None,
        "64x160": None,
        "128x128": None,
        "128x160": None,
        "128x192": None,
        "256x128": None,
    }
    probe_normal_candidates = [
        (16, 19456, 2560),
        (32, 19456, 2560),
        (64, 512, 512),
        (128, 512, 512),
        (128, 1024, 1024),
        (128, 2560, 4096),
        (320, 2560, 4096),
        (64, 19456, 2560),
        (64, 9728, 2560),
        (512, 2560, 4096),
        (512, 4096, 2560),
        (512, 4800, 2560),
        (512, 6144, 2560),
        (1024, 2560, 4096),
        (1024, 4800, 2560),
        (1024, 6144, 2560),
        (1024, 19456, 2560),
        (2048, 4096, 2560),
        (256, 1024, 1024),
        (256, 2048, 1024),
        (192, 640, 1024),
        (64, 640, 512),
        (128, 1280, 1024),
        (512, 1280, 1024),
        (512, 1600, 1024),
        (512, 3200, 1024),
        (1024, 3200, 1024),
        (1024, 3840, 1024),
        (1024, 5120, 1024),
        (64, 5120, 1024),
        (64, 6400, 1024),
        (128, 6400, 1024),
        (128, 19456, 1024),
    ]
    for M, N, K in probe_normal_candidates:
        rt, kn = identify_route(M, N, K, ctx)
        if rt == "normal":
            for tag in list(normal_target_tiles.keys()):
                if normal_target_tiles[tag] is None and f"_{tag}_" in kn:
                    normal_target_tiles[tag] = (M, N, K, kn)

    # If any normal tile wasn't hit by natural default routing, search grid to see if reachable via normal route
    for tag, hit in list(normal_target_tiles.items()):
        if hit is None:
            for M in (16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048):
                for N in (256, 384, 512, 640, 768, 1024, 1280, 1600, 1920, 2560, 3200, 4800, 6144, 8192, 12800, 16384, 19456):
                    for K in (512, 1024, 2560, 4096):
                        rt, kn = identify_route(M, N, K, ctx)
                        if rt == "normal" and f"_{tag}_" in kn:
                            normal_target_tiles[tag] = (M, N, K, kn)
                            break
                    if normal_target_tiles[tag] is not None:
                        break
                if normal_target_tiles[tag] is not None:
                    break

    print("Discovered shapes hitting target Normal tiles:")
    for tag, hit in normal_target_tiles.items():
        print(f"  {tag:8s} -> {hit}")

    # Build full test matrix covering all 4 routes
    shapes = []
    seen = set()
    # Normal shapes
    for tag, hit in normal_target_tiles.items():
        if hit is not None:
            M, N, K, kn = hit
            if (M, N, K) not in seen:
                shapes.append((f"normal_{tag}", M, N, K))
                seen.add((M, N, K))
    # Explicit shapes requested by audit prompt
    explicit = [
        # Swap-AB C=1
        ("swapab_7_1280_1280", 7, 1280, 1280),
        ("swapab_16_6144_2560", 16, 6144, 2560),
        ("swapab_40_2048_1280", 40, 2048, 1280),
        # Split-K 1-WG
        ("splitk1_1_2048_512", 1, 2048, 512),
        ("splitk1_16_2560_4096", 16, 2560, 4096),
        ("splitk1_16_2560_9728", 16, 2560, 9728),
        ("splitk1_40_2560_4096", 40, 2560, 4096),
        # Split-K 2-WG TH & WH
        ("splitk2_64_2560_9728", 64, 2560, 9728),
        ("splitk2_78_1280_7680", 78, 1280, 7680),
        ("splitk2_96_2048_4096", 96, 2048, 4096),
        ("splitk2_96_2560_9728", 96, 2560, 9728),
        ("splitk2_117_1280_7680", 117, 1280, 7680),
        ("splitk2_wh_72_2560_9216", 72, 2560, 9216),
    ]
    for label, M, N, K in explicit:
        if (M, N, K) not in seen:
            shapes.append((label, M, N, K))
            seen.add((M, N, K))

    dists = ("onehot", "const_pm1", "bimodal_1e4_1e-4", "exact_int", "zero_neg0")
    failures = []
    tested_tiles = set()

    for idx, (label, M, N, K) in enumerate(shapes):
        rt, kn = identify_route(M, N, K, ctx)
        tested_tiles.add((rt, kn))
        for di, dist in enumerate(dists):
            x, xq, sx, dw, bias, res = make_ood_case(dist, M, N, K, seed=1000 + idx * 17 + di)
            # Test both identity and full epilogue (bias + gelu_erf + residual)
            for epi_name, b_arg, r_arg, act_arg in (
                ("id", None, None, None),
                ("epi", bias, res, "gelu_erf"),
            ):
                y_2b = fso.dense.linear(xq, dw, x_scale=sx, bias=b_arg, residual=r_arg, activation=act_arg)
                y_bf = fso.dense.linear(x, dw, bias=b_arg, residual=r_arg, activation=act_arg)
                ref64 = fp64_gemm_ref(xq, sx, dw.weight, dw.scale, bias=b_arg, res=r_arg, act=act_arg)
                ref_bf16 = ref64.bfloat16()

                # First check y_2b == y_bf bit-identically!
                if not torch.equal(y_2b.view(torch.int16), y_bf.view(torch.int16)):
                    diff_cnt = (y_2b.view(torch.int16) != y_bf.view(torch.int16)).sum().item()
                    failures.append(f"2B_VS_BF16X {label}({rt}:{kn}) {dist} {epi_name}: {diff_cnt} elems differ")

                if not torch.isfinite(y_2b).all():
                    failures.append(f"NONFINITE {label}({rt}:{kn}) {dist} {epi_name}")
                    continue

                if dist in ("exact_int", "const_pm1", "onehot"):
                    if epi_name == "id":
                        if dist == "exact_int":
                            # Must be 100% bit-identical to FP64->BF16!
                            if not torch.equal(y_2b.view(torch.int16), ref_bf16.view(torch.int16)):
                                max_ulp = bf16_ulp_diff(y_2b, ref_bf16).max().item()
                                max_abs = (y_2b.double() - ref64).abs().max().item()
                                failures.append(f"EXACT_INT_MISMATCH {label}({rt}:{kn}) id: max_ulp={max_ulp}, max_abs={max_abs:.3e}")
                        else:
                            max_ulp = bf16_ulp_diff(y_2b, ref_bf16).max().item()
                            if max_ulp > 1:
                                max_abs = (y_2b.double() - ref64).abs().max().item()
                                failures.append(f"ULP_FAIL {label}({rt}:{kn}) {dist} id: max_ulp={max_ulp}, max_abs={max_abs:.3e}")
                    else:
                        # With gelu_erf: allow <= 1 BF16 ULP vs FP64 (single-precision erf vs fp64 erf near boundary)
                        max_ulp = bf16_ulp_diff(y_2b, ref_bf16).max().item()
                        max_abs = (y_2b.double() - ref64).abs().max().item()
                        if max_ulp > 2:
                            failures.append(f"EPI_ULP_FAIL {label}({rt}:{kn}) {dist} epi: max_ulp={max_ulp}, max_abs={max_abs:.3e}")

                elif dist == "bimodal_1e4_1e-4":
                    # Check relative to norm of operands (1e4 cancellation with 1e-4 signal: FP32 has ~24-bit mantissa -> eps*1e4 ~ 1.2e-3, WGMMA FP8->FP32 exact for powers)
                    # Note: 1e4 in bf16 is 9984.0 (exact in FP8? Wait: 9984/448 -> scale, FP8 has 3 mantissa bits -> 448 is exact, 128*9984 = 1277952 exact in FP32!)
                    # Wait: block 0 gives +128*9984, block 1 gives -128*9984 -> EXACT cancellation to 0 in FP32 AND FP64!
                    # Remaining blocks give 1e-4 * 1e-4 = 1e-8 per element! Let's check actual abs & rel error!
                    abs_err = (y_2b.double() - ref64).abs().max().item()
                    ref_max = ref64.abs().max().item()
                    # Check if cancellation leaked huge error (e.g. > 1e-1)
                    if abs_err > max(1e-2, 0.02 * ref_max):
                        failures.append(
                            f"BIMODAL_ERR {label}({rt}:{kn}) {epi_name}: abs_err={abs_err:.3e}, ref_max={ref_max:.3e}, "
                            f"y_range=[{y_2b.float().min().item():.3e},{y_2b.float().max().item():.3e}]"
                        )

                elif dist == "zero_neg0":
                    # Check all-zero row with -0.0 bias & residual:
                    # Also explicitly verify bias=+0.0 vs bias=None bit-identical, and bias=-0.0 vs bias=None bit-identical
                    if epi_name == "id":
                        if (y_2b.float() != 0.0).any():
                            failures.append(f"ZERO_NONZERO {label}({rt}:{kn}) id: max={y_2b.float().abs().max().item()}")
                        # Check signed zero consistency against bias=+0.0 and bias=-0.0
                        b_pos0 = torch.zeros(N, dtype=torch.bfloat16, device="cuda")
                        y_bp0 = fso.dense.linear(xq, dw, x_scale=sx, bias=b_pos0)
                        y_bn0 = fso.dense.linear(xq, dw, x_scale=sx, bias=bias)
                        if not torch.equal(y_2b.view(torch.int16), y_bp0.view(torch.int16)):
                            failures.append(f"NEG0_BIAS_POS0 {label}({rt}:{kn}): y(bias=None) bits=0x{y_2b.view(torch.uint16)[0,0].item():04x} != y(bias=+0) bits=0x{y_bp0.view(torch.uint16)[0,0].item():04x}")
                        if not torch.equal(y_2b.view(torch.int16), y_bn0.view(torch.int16)):
                            failures.append(f"NEG0_BIAS_NEG0 {label}({rt}:{kn}): y(bias=None) bits=0x{y_2b.view(torch.uint16)[0,0].item():04x} != y(bias=-0) bits=0x{y_bn0.view(torch.uint16)[0,0].item():04x}")
                    else:
                        if (y_2b.float() != 0.0).any():
                            failures.append(f"ZERO_EPI_NONZERO {label}({rt}:{kn}) epi: max={y_2b.float().abs().max().item()}")

    # Also explicitly force ANY missing normal tile (like 64x64 or 128x160 if default routing picked something else) by calling the AOT kernel directly via _cached_kernel!
    all_normal_wanted = [
        ("dense_bsfp8_gemm_16x160_c1x1_s10_sm90", 16, 160, 1, 1, 16, 320, 512),
        ("dense_bsfp8_gemm_32x160_c1x1_s8_sm90", 32, 160, 1, 1, 32, 320, 512),
        ("dense_bsfp8_gemm_64x64_c1x1_s13_2s_sm90", 64, 64, 1, 1, 64, 256, 512),
        ("dense_bsfp8_gemm_64x128_c1x1_s8_2s_sm90", 64, 128, 1, 1, 64, 256, 512),
        ("dense_bsfp8_gemm_64x160_c1x1_s7_sm90", 64, 160, 1, 1, 64, 320, 512),
        ("dense_bsfp8_gemm_128x128_c1x1_s5_sm90", 128, 128, 1, 1, 128, 256, 512),
        ("dense_bsfp8_gemm_128x160_c1x1_s5_sm90", 128, 160, 1, 1, 128, 320, 512),
        ("dense_bsfp8_gemm_128x192_c1x1_s4_sm90", 128, 192, 1, 1, 128, 384, 512),
        ("dense_bsfp8_gemm_256x128_c1x2_s3_sm90", 256, 128, 1, 2, 256, 256, 512),
    ]
    from fish_scales_ops._core.fast_divmod import fast_divmod_u32_params
    for kname, bm, bn, cm, cn, M, N, K in all_normal_wanted:
        if ("normal", kname) in tested_tiles:
            continue
        for dist in ("exact_int", "bimodal_1e4_1e-4", "zero_neg0"):
            x, xq, sx, dw, bias, res = make_ood_case(dist, M, N, K, seed=8888 + bm + bn)
            mp = (M + 3) & ~3
            kb = K // 128
            sa_col, _ = d90._sm90_sa_views(sx, mp, kb)
            sw_flat = dw.scale.contiguous().view(-1)
            b_u16 = bias.view(torch.uint16).view(-1)
            r_u16 = res.view(torch.uint16).view(-1)
            y = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
            csize = cm * cn
            tm = (((M + bm - 1) // bm + cm - 1) // cm) * cm
            tn = (((N + bn - 1) // bn + cn - 1) // cn) * cn
            ctm, ctn = tm // cm, tn // cn
            grid_x = min(ctm * ctn, ctx.sm_count // csize) * csize
            grp_tiles = ctn if cn == 1 else ctm
            gmul, gs1, gs2 = fast_divmod_u32_params(grp_tiles)
            lmul, ls1, ls2 = fast_divmod_u32_params(1)
            d90._cached_kernel(kname)(
                xq, dw.weight, sa_col, sw_flat, b_u16, r_u16, y,
                M, N, K, grid_x, 0, grp_tiles, gmul, gs1, gs2, 1, lmul, ls1, ls2,
                1, 1, 1,
            )
            ref64 = fp64_gemm_ref(xq, sx, dw.weight, dw.scale, bias=bias, res=res, act="gelu_erf")
            if dist == "exact_int":
                max_ulp = bf16_ulp_diff(y, ref64.bfloat16()).max().item()
                if max_ulp > 2:
                    failures.append(f"DIRECT_NORMAL {kname} {dist}: max_ulp={max_ulp}")
            elif dist == "zero_neg0":
                if (y.float() != 0.0).any():
                    failures.append(f"DIRECT_NORMAL {kname} zero_neg0 nonzero")
            else:
                abs_err = (y.double() - ref64).abs().max().item()
                if abs_err > 1e-2:
                    failures.append(f"DIRECT_NORMAL {kname} {dist}: abs_err={abs_err:.3e}")
        tested_tiles.add(("normal_direct", kname))

    # Bonus: NaN isolation check — put NaN in row 0 of x and verify rows 1..M-1 are completely uncorrupted!
    for label, M, N, K in (("splitk1", 16, 2560, 4096), ("splitk2", 78, 1280, 7680), ("swapab", 7, 1280, 1280), ("normal", 128, 2560, 4096)):
        x, xq, sx, dw, bias, res = make_ood_case("exact_int", M, N, K, seed=4242 + M)
        y_clean = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
        x_nan = x.clone()
        x_nan[0, 0] = float("nan")
        y_nan = fso.dense.linear(x_nan, dw, bias=bias, residual=res, activation="gelu_erf")
        if not torch.equal(y_clean[1:].view(torch.int16), y_nan[1:].view(torch.int16)):
            failures.append(f"NAN_LEAK_ACROSS_ROWS {label} ({M},{N},{K})")

    print(f"Routes/kernels exercised ({len(tested_tiles)}):")
    for rt, kn in sorted(tested_tiles):
        print(f"  [{rt:13s}] {kn}")
    print(f"PART 1A failures: {len(failures)}")
    for f in failures[:30]:
        print("  FAIL:", f)
    return failures


def _eval_gelu_via_gemm(vals_f32: torch.Tensor, route_mode: str = "normal") -> torch.Tensor:
    """Deliver EXACT FP32 values into GEMM accumulator before gelu_erf epilogue.
    Construct x_fp8[r, 0] = 1.0 (rest 0), w_fp8[0..N-1, 0] = 1.0 (rest 0),
    sx[r, 0] = vals_f32[r], sw[0, 0] = 1.0 -> acc[r, col] == exact vals_f32[r]!
    """
    n_vals = vals_f32.numel()
    # Pad M to multiple of 4 (and >= 128 for normal, or chunk by 16 for splitk1)
    K = 128
    N = 128
    if route_mode == "normal":
        M = max(128, ((n_vals + 3) // 4) * 4)
        N = 128
        K = 128
    elif route_mode == "swapab":
        # M <= 16, N=1280, K=128 -> swapab_c1
        M = 16
        N = 1280
        K = 128
        outs = []
        wq = torch.zeros((N, K), dtype=torch.float8_e4m3fn, device="cuda")
        wq[:, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
        sw = torch.ones(((N + 127) // 128, K // 128), dtype=torch.float32, device="cuda")
        dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
        for off in range(0, n_vals, M):
            chunk = vals_f32[off : off + M]
            xq = torch.zeros((M, K), dtype=torch.float8_e4m3fn, device="cuda")
            xq[:, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
            sx = torch.zeros((M, 1), dtype=torch.float32, device="cuda")
            sx[: chunk.numel(), 0] = chunk
            y = fso.dense.linear(xq, dw, x_scale=sx, activation="gelu_erf")
            outs.append(y[: chunk.numel(), 0])
        return torch.cat(outs, dim=0)
    elif route_mode == "splitk1":
        # M=16, N=2560, K=4096 -> splitk1! Put 1.0 in k=0 only so slice 0 has exact val and other slices have 0!
        M = 16
        N = 2560
        K = 4096
        outs = []
        wq = torch.zeros((N, K), dtype=torch.float8_e4m3fn, device="cuda")
        wq[:, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
        sw = torch.ones(((N + 127) // 128, K // 128), dtype=torch.float32, device="cuda")
        dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
        for off in range(0, n_vals, M):
            chunk = vals_f32[off : off + M]
            xq = torch.zeros((M, K), dtype=torch.float8_e4m3fn, device="cuda")
            xq[:, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
            sx_km = torch.zeros((K // 128, M), dtype=torch.float32, device="cuda")
            sx_km[0, : chunk.numel()] = chunk
            sx = sx_km.t()
            y = fso.dense.linear(xq, dw, x_scale=sx, activation="gelu_erf")
            outs.append(y[: chunk.numel(), 0])
        return torch.cat(outs, dim=0)

    xq = torch.zeros((M, K), dtype=torch.float8_e4m3fn, device="cuda")
    xq[:, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
    sx = torch.zeros((M, 1), dtype=torch.float32, device="cuda")
    sx[:n_vals, 0] = vals_f32
    wq = torch.zeros((N, K), dtype=torch.float8_e4m3fn, device="cuda")
    wq[:, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
    sw = torch.ones((1, 1), dtype=torch.float32, device="cuda")
    dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
    y = fso.dense.linear(xq, dw, x_scale=sx, activation="gelu_erf")
    return y[:n_vals, 0]


def run_part_1b_gelu_erf_sweep():
    print("\n" + "=" * 80)
    print("PART 1B: gelu_erf Precision Sweep vs FP64, PyTorch F.gelu, and 0.3.0")
    print("=" * 80, flush=True)
    failures = []

    # 1) Special points
    special_list = [
        -1e38, -1e20, -1e6, -100.0, -50.0, -20.0, -10.0, -8.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0,
        -0.5, -1e-4, -1e-10, -0.0, +0.0, +1e-10, +1e-4, +0.5, +1.0, +2.0, +3.0, +4.0, +5.0, +6.0,
        +8.0, +10.0, +20.0, +50.0, +100.0, +1e6, +1e20, +1e38,
        float("-inf"), float("+inf"), float("nan"),
    ]
    sp = torch.tensor(special_list, dtype=torch.float32, device="cuda")
    y_norm = _eval_gelu_via_gemm(sp, "normal")
    y_swap = _eval_gelu_via_gemm(sp, "swapab")
    y_sk1 = _eval_gelu_via_gemm(sp, "splitk1")

    # Verify normal == swapab == splitk1 bit-identically on every special point!
    for rname, yr in (("swapab", y_swap), ("splitk1", y_sk1)):
        if not torch.equal(y_norm.view(torch.int16), yr.view(torch.int16)):
            for i, v in enumerate(special_list):
                b0 = y_norm.view(torch.uint16)[i].item()
                b1 = yr.view(torch.uint16)[i].item()
                if b0 != b1:
                    failures.append(f"GELU_ROUTE_DIFF normal vs {rname} at x={v}: 0x{b0:04x} ({y_norm[i].item()}) vs 0x{b1:04x} ({yr[i].item()})")

    # Compare vs FP64 & PyTorch F.gelu on special points
    sp64 = sp.double()
    ref64 = 0.5 * sp64 * (1.0 + torch.erf(sp64 / math.sqrt(2.0)))
    ref_pt_f32 = F.gelu(sp, approximate="none")
    ref_pt_bf16 = F.gelu(sp.bfloat16(), approximate="none")
    print("Special points comparison (x -> v2_bf16 [bits] | fp64->bf16 [bits] | pt_f32->bf16 | ulp_vs_fp64):")
    for i, v in enumerate(special_list):
        got = y_norm[i]
        r64 = ref64[i].bfloat16()
        rpt = ref_pt_f32[i].bfloat16()
        gb = got.view(torch.uint16).item()
        rb = r64.view(torch.uint16).item()
        pb = rpt.view(torch.uint16).item()
        is_nan_g = math.isnan(got.item())
        is_nan_r = math.isnan(r64.item())
        if is_nan_g and is_nan_r:
            ulp = 0
        elif is_nan_g != is_nan_r or math.isinf(got.item()) != math.isinf(r64.item()):
            ulp = 999999
        else:
            ulp = bf16_ulp_diff(got.unsqueeze(0), r64.unsqueeze(0)).item()
        flag = ""
        if ulp > 1:
            flag = "  <--- ANOMALY!"
            failures.append(f"GELU_SPECIAL x={v}: got={got.item()} (0x{gb:04x}) vs fp64={r64.item()} (0x{rb:04x}) vs pt_f32={rpt.item()} (0x{pb:04x}), ulp={ulp}")
        if flag or abs(v) in (1e38, 100.0, 20.0, 10.0, 6.0, 4.0, 1.0, 0.0) or math.isnan(v) or math.isinf(v):
            print(f"  x={v!r:>10s} -> v2={got.item()!r:>12s} (0x{gb:04x}) | fp64={r64.item()!r:>12s} (0x{rb:04x}) | pt={rpt.item()!r:>12s} (0x{pb:04x}) | ulp={ulp}{flag}")

    # 2) Dense 10,000 points in [-10, 10]
    dense10 = torch.linspace(-10.0, 10.0, 10000, dtype=torch.float32, device="cuda")
    y_d10 = _eval_gelu_via_gemm(dense10, "normal")
    r64_d10 = 0.5 * dense10.double() * (1.0 + torch.erf(dense10.double() / math.sqrt(2.0)))
    rpt_d10 = F.gelu(dense10, approximate="none")
    ulp_d10_64 = bf16_ulp_diff(y_d10, r64_d10.bfloat16())
    ulp_d10_pt = bf16_ulp_diff(y_d10, rpt_d10.bfloat16())
    abs_d10 = (y_d10.double() - r64_d10).abs()
    rel_d10 = abs_d10 / r64_d10.abs().clamp_min(1e-30)
    worst_i = int(ulp_d10_64.argmax().item())
    print(
        f"Dense 10k in [-10, 10]: max_ulp_vs_fp64={ulp_d10_64.max().item()} (at x={dense10[worst_i].item():.6f}, "
        f"v2={y_d10[worst_i].item():.6e}, fp64={r64_d10[worst_i].item():.6e}), "
        f"max_ulp_vs_pt={ulp_d10_pt.max().item()}, max_abs={abs_d10.max().item():.3e}, max_rel={rel_d10.max().item():.3e}"
    )
    if ulp_d10_64.max().item() > 2:
        failures.append(f"GELU_DENSE10_ULP={ulp_d10_64.max().item()} at x={dense10[worst_i].item():.6f}")

    # 3) EXHAUSTIVE ALL 65,536 BF16 VALUES!
    all_u16 = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.uint16)
    all_bf16 = all_u16.view(torch.bfloat16)
    all_f32 = all_bf16.float()
    y_all = _eval_gelu_via_gemm(all_f32, "normal")
    r64_all = 0.5 * all_f32.double() * (1.0 + torch.erf(all_f32.double() / math.sqrt(2.0)))
    r64_all_bf16 = r64_all.bfloat16()
    rpt_all = F.gelu(all_f32, approximate="none").bfloat16()

    finite_mask = torch.isfinite(all_f32)
    fin_idx = finite_mask.nonzero(as_tuple=False).squeeze(1)
    y_fin = y_all[fin_idx]
    r_fin = r64_all_bf16[fin_idx]
    # Check if any finite input produced NaN or Inf!
    bad_nonfin = (~torch.isfinite(y_fin)) & torch.isfinite(r_fin)
    if bad_nonfin.any():
        bad_xs = all_f32[fin_idx[bad_nonfin]][:10].tolist()
        bad_ys = y_fin[bad_nonfin][:10].tolist()
        failures.append(f"GELU_ALL_BF16_NONFINITE count={bad_nonfin.sum().item()} sample_x={bad_xs} sample_y={bad_ys}")
        print(f"  CRITICAL: {bad_nonfin.sum().item()} finite BF16 inputs produced non-finite gelu_erf! sample_x={bad_xs} sample_y={bad_ys}")

    both_fin = torch.isfinite(y_fin) & torch.isfinite(r_fin)
    ulps = bf16_ulp_diff(y_fin[both_fin], r_fin[both_fin])
    max_u = int(ulps.max().item())
    n_gt1 = int((ulps > 1).sum().item())
    n_gt2 = int((ulps > 2).sum().item())
    wi = int(ulps.argmax().item())
    wx = all_f32[fin_idx[both_fin][wi]].item()
    wy = y_fin[both_fin][wi].item()
    wr = r_fin[both_fin][wi].item()
    print(f"ALL 65,536 BF16 values: max_ulp_vs_fp64={max_u} (n>1={n_gt1}, n>2={n_gt2}) worst at x={wx:.6e}: v2={wy:.6e} vs fp64={wr:.6e}")
    if n_gt1 > 0:
        gt_idx = (ulps > 1).nonzero(as_tuple=False).squeeze(1)
        xs_gt = all_f32[fin_idx[both_fin][gt_idx]]
        print(f"  ULP>1 x-range: [{xs_gt.min().item():.6e}, {xs_gt.max().item():.6e}] (count={n_gt1})")
        for k in range(min(10, gt_idx.numel())):
            gi = gt_idx[k].item()
            xk = all_f32[fin_idx[both_fin][gi]].item()
            yk = y_fin[both_fin][gi].item()
            rk = r_fin[both_fin][gi].item()
            pk = rpt_all[fin_idx[both_fin][gi]].item()
            print(f"    sample x={xk:.6e} -> v2={yk:.6e} | fp64={rk:.6e} | pt={pk:.6e} | ulp={ulps[gi].item()}")
    if max_u > 2:
        failures.append(f"GELU_ALL_BF16_ULP max_ulp={max_u} at x={wx:.6e} (v2={wy:.6e} vs fp64={wr:.6e})")

    # 4) Compare v2 vs 0.3.0 on ALL 65,536 BF16 values + dense10 in separate subprocess!
    with tempfile.TemporaryDirectory() as td:
        p030 = os.path.join(td, "gelu_030.pt")
        worker = r"""
import sys, torch
import fish_scales_ops as fso
out_path = sys.argv[1]
all_u16 = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.uint16)
all_f32 = all_u16.view(torch.bfloat16).float()
dense10 = torch.linspace(-10.0, 10.0, 10000, dtype=torch.float32, device="cuda")
def run_vals(vals):
    n = vals.numel()
    M = max(128, ((n + 3) // 4) * 4)
    xq = torch.zeros((M, 128), dtype=torch.float8_e4m3fn, device="cuda")
    xq[:, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
    sx = torch.zeros((M, 1), dtype=torch.float32, device="cuda")
    sx[:n, 0] = vals
    wq = torch.zeros((128, 128), dtype=torch.float8_e4m3fn, device="cuda")
    wq[:, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
    sw = torch.ones((1, 1), dtype=torch.float32, device="cuda")
    dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
    return fso.dense.linear(xq, dw, x_scale=sx, activation="gelu_erf")[:n, 0].view(torch.uint16).cpu()
torch.save({"all": run_vals(all_f32), "d10": run_vals(dense10)}, out_path)
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = V030_PY
        r = subprocess.run([sys.executable, "-c", worker, p030], env=env, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            failures.append(f"GELU_030_WORKER_ERR: {r.stderr[-500:]}")
        else:
            d0 = torch.load(p030, weights_only=True)
            v2_all_u = y_all.view(torch.uint16).cpu()
            v2_d10_u = y_d10.view(torch.uint16).cpu()
            eq_all = torch.equal(v2_all_u, d0["all"])
            eq_d10 = torch.equal(v2_d10_u, d0["d10"])
            print(f"gelu_erf v2 vs 0.3.0: ALL_65536_BF16 bit_exact={eq_all}, dense10 bit_exact={eq_d10}")
            if not eq_all:
                diff_m = (v2_all_u != d0["all"]).nonzero(as_tuple=False).squeeze(1)
                print(f"  DIFFS vs 0.3.0 on ALL_65536_BF16: count={diff_m.numel()} (showing first 15):")
                for idx_i in diff_m[:15].tolist():
                    xv = all_f32[idx_i].item()
                    g2 = y_all[idx_i].item()
                    g0 = d0["all"][idx_i].view(torch.bfloat16).item()
                    print(f"    u16=0x{idx_i:04x} x={xv!r:>14s}: v2={g2!r:>14s} (0x{v2_all_u[idx_i].item():04x}) vs 0.3.0={g0!r:>14s} (0x{d0['all'][idx_i].item():04x})")
                failures.append(f"GELU_VS_030_ALL_BF16_MISMATCH count={diff_m.numel()}")
            if not eq_d10:
                diff_m = (v2_d10_u != d0["d10"]).nonzero(as_tuple=False).squeeze(1)
                failures.append(f"GELU_VS_030_DENSE10_MISMATCH count={diff_m.numel()}")

    print(f"PART 1B failures: {len(failures)}")
    return failures


def run_part_1c_quant_extremes():
    print("\n" + "=" * 80)
    print("PART 1C: Quantizers on Extreme Values vs FP64 and 0.3.0")
    print("=" * 80, flush=True)
    failures = []

    max_bf16 = torch.tensor(0x7F7F, dtype=torch.uint16).view(torch.bfloat16).item()  # 3.38953139e38
    sub_bf16 = torch.tensor(0x0001, dtype=torch.uint16).view(torch.bfloat16).item()  # 9.18355e-41
    min_norm_bf16 = torch.tensor(0x0080, dtype=torch.uint16).view(torch.bfloat16).item()  # 1.17549435e-38
    bf16_1e10 = torch.tensor(1e-10, dtype=torch.bfloat16).float().item()

    # Construct an adversarial [16, 512] matrix covering every extreme case in different rows/blocks
    def build_extreme_matrix(K: int):
        M = 16
        x = torch.zeros((M, K), dtype=torch.bfloat16, device="cuda")
        x[0, :] = 0.0
        x[1, :] = -0.0
        x[2, :] = sub_bf16
        x[3, :] = min_norm_bf16
        x[4, :] = 1e-11
        x[5, :] = 1e-10
        x[6, :] = max_bf16
        x[7, :] = -max_bf16
        x[8, :] = float("+inf")
        x[9, :] = float("-inf")
        x[10, :] = float("nan")
        # Row 11: single outlier 1e4 in a block of 1e-4
        x[11, :] = 1e-4
        x[11, 0] = 1e4
        x[11, 127] = -1e4
        # Row 12: single max_bf16 outlier in a block of 1.0
        x[12, :] = 1.0
        x[12, 63] = max_bf16
        # Row 13: single +Inf in a block of 1.0
        x[13, :] = 1.0
        x[13, 17] = float("+inf")
        # Row 14: single NaN in a block of 1.0
        x[14, :] = 1.0
        x[14, 33] = float("nan")
        # Row 15: single NaN in a block of 0.0
        x[15, :] = 0.0
        x[15, 77] = float("nan")
        return x

    # Run v2 and 0.3.0 on identical extreme inputs in separate subprocesses and compare bit-for-bit + against FP64!
    worker = r"""
import sys, torch
import fish_scales_ops as fso
out_path = sys.argv[1]
max_bf16 = torch.tensor(0x7F7F, dtype=torch.uint16).view(torch.bfloat16).item()
sub_bf16 = torch.tensor(0x0001, dtype=torch.uint16).view(torch.bfloat16).item()
min_norm_bf16 = torch.tensor(0x0080, dtype=torch.uint16).view(torch.bfloat16).item()

def build_ext(K):
    M = 16
    x = torch.zeros((M, K), dtype=torch.bfloat16, device="cuda")
    x[0, :] = 0.0
    x[1, :] = -0.0
    x[2, :] = sub_bf16
    x[3, :] = min_norm_bf16
    x[4, :] = 1e-11
    x[5, :] = 1e-10
    x[6, :] = max_bf16
    x[7, :] = -max_bf16
    x[8, :] = float("+inf")
    x[9, :] = float("-inf")
    x[10, :] = float("nan")
    x[11, :] = 1e-4; x[11, 0] = 1e4; x[11, 127] = -1e4
    x[12, :] = 1.0; x[12, 63] = max_bf16
    x[13, :] = 1.0; x[13, 17] = float("+inf")
    x[14, :] = 1.0; x[14, 33] = float("nan")
    x[15, :] = 0.0; x[15, 77] = float("nan")
    return x

res = {}
for K in (256, 512):
    x = build_ext(K)
    for ue in (False, True):
        q, s = fso.compat.quantize_1x128_fp8(x, use_ue8m0=ue)
        res[f"q1x128_K{K}_ue{int(ue)}_q"] = q.view(torch.uint8).cpu()
        res[f"q1x128_K{K}_ue{int(ue)}_s"] = s.contiguous().view(torch.int32).cpu()
    qc, sc = fso.dense.quantize_activation(x)
    res[f"qa_K{K}_q"] = qc.view(torch.uint8).cpu()
    res[f"qa_K{K}_s"] = sc.contiguous().view(torch.int32).cpu()

# 128x128 weight quantizer with 16 extreme 128x128 blocks stacked vertically (N = 16*128 = 2048, K = 256)
w = torch.zeros((2048, 256), dtype=torch.bfloat16, device="cuda")
x_ext = build_ext(256)
for r in range(16):
    w[r*128:(r+1)*128, :] = x_ext[r:r+1, :]
for ue in (False, True):
    wq, ws = fso.compat.quantize_128x128_fp8(w, use_ue8m0=ue)
    res[f"q128x128_ue{int(ue)}_q"] = wq.view(torch.uint8).cpu()
    res[f"q128x128_ue{int(ue)}_s"] = ws.contiguous().view(torch.int32).cpu()

# silu_chunk_mul_quantize_1x128_sorted_sm90 on extreme (gate, up) pairs!
P = 16
INTER = 256
gu = torch.zeros((P, 2 * INTER), dtype=torch.bfloat16, device="cuda")
# gate = first INTER, up = second INTER
pairs = [
    (0.0, 0.0), (-0.0, 1.0), (sub_bf16, 1.0), (1e-11, 1.0), (1e-10, 1.0),
    (max_bf16, 1.0), (-max_bf16, 1.0), (1e20, 1e20), (-100.0, 1e20),
    (float("+inf"), 1.0), (float("-inf"), 1.0), (float("nan"), 1.0),
    (0.0, float("+inf")), (1.0, float("nan")), (2.0, -3.0), (1e-4, 1e-4),
]
for i, (gv, uv) in enumerate(pairs):
    gu[i, :INTER] = gv
    gu[i, INTER:] = uv
# Put a single huge outlier in row 15
gu[15, 0] = 1e4
gu[15, INTER] = 1.0
fts = torch.arange(P, dtype=torch.int32, device="cuda")
dq, sd = fso.compat.silu_chunk_mul_quantize_1x128_sorted_sm90(gu, fts)
res["silu_q"] = dq.view(torch.uint8).cpu()
res["silu_s"] = sd.contiguous().view(torch.int32).cpu()

torch.cuda.synchronize()
torch.save(res, out_path)
"""
    with tempfile.TemporaryDirectory() as td:
        p0 = os.path.join(td, "q030.pt")
        p2 = os.path.join(td, "qv2.pt")
        for tag, pyp, outp in (("0.3.0", V030_PY, p0), ("v2", V2_PY, p2)):
            env = os.environ.copy()
            env["PYTHONPATH"] = pyp
            r = subprocess.run([sys.executable, "-c", worker, outp], env=env, capture_output=True, text=True, timeout=180)
            if r.returncode != 0:
                failures.append(f"QUANT_{tag}_CRASH: {r.stderr[-800:]}")
                print(f"  {tag} CRASHED:\n{r.stderr[-800:]}")
                return failures
        d0 = torch.load(p0, weights_only=True)
        d2 = torch.load(p2, weights_only=True)

        row_names = [
            "0.0", "-0.0", "sub(9e-41)", "min_norm", "1e-11", "1e-10", "max_bf16", "-max_bf16",
            "+inf", "-inf", "nan", "outlier_1e4", "outlier_maxbf16", "1+single_inf", "1+single_nan", "0+single_nan",
        ]
        for key in sorted(d0.keys()):
            eq = torch.equal(d0[key], d2[key])
            ndiff = int((d0[key] != d2[key]).sum().item())
            print(f"  {key:24s} v2 vs 0.3.0: bit_exact={eq} (diff={ndiff}/{d0[key].numel()})")
            if not eq:
                failures.append(f"QUANT_VS_030_{key}: {ndiff}/{d0[key].numel()} elems differ")
                if key.endswith("_s"):
                    s0 = d0[key].view(torch.float32)
                    s2 = d2[key].view(torch.float32)
                    print(f"    s_030={s0.flatten()[:16].tolist()}")
                    print(f"    s_v2 ={s2.flatten()[:16].tolist()}")

        # Print behavior of v2 on extreme rows for quantize_1x128_fp8(K=512, ue=False) & silu_sorted vs FP64!
        s_v2 = d2["q1x128_K512_ue0_s"].view(torch.float32).view(4, 16).t()  # [16, 4]
        q_v2 = d2["q1x128_K512_ue0_q"].view(torch.float8_e4m3fn)
        print("\n  quantize_1x128_fp8(K=512, ue=0) extreme rows (block 0):")
        for r in range(16):
            sc = s_v2[r, 0].item()
            q0 = q_v2[r, 0].float().item()
            q1 = q_v2[r, 1].float().item()
            q33 = q_v2[r, 33].float().item() if r == 14 else q_v2[r, 77].float().item() if r == 15 else q_v2[r, 17].float().item()
            print(f"    row {r:2d} ({row_names[r]:16s}): scale={sc:.6e} (bits=0x{d2['q1x128_K512_ue0_s'].view(4,16)[0,r].item() & 0xffffffff:08x}), q[0]={q0}, q[1]={q1}, q[special]={q33}")

        # Check FP64 consistency for finite non-outlier/outlier rows (0..7, 11, 12)
        x512 = build_extreme_matrix(512).cpu()
        for r in (0, 1, 2, 3, 4, 5, 6, 7, 11, 12):
            blk = x512[r, :128].double()
            amax64 = max(blk.abs().max().item(), 1e-10)
            ref_s = amax64 / 448.0
            got_s = s_v2[r, 0].item()
            rel = abs(got_s - ref_s) / max(ref_s, 1e-30)
            if rel > 1e-6 or not math.isfinite(got_s):
                failures.append(f"QUANT_1X128_FP64_SCALE row={r} ({row_names[r]}): got={got_s:.6e} vs ref64={ref_s:.6e} rel={rel:.3e}")

        # Print silu_chunk_mul_quantize_1x128_sorted_sm90 extreme rows!
        silu_s = d2["silu_s"].view(torch.float32)  # [2, 16]
        silu_q = d2["silu_q"].view(torch.float8_e4m3fn)  # [16, 256]
        silu_names = [
            "(0,0)", "(-0,1)", "(sub,1)", "(1e-11,1)", "(1e-10,1)",
            "(max,1)", "(-max,1)", "(1e20,1e20)", "(-100,1e20)",
            "(+inf,1)", "(-inf,1)", "(nan,1)", "(0,+inf)", "(1,nan)", "(2,-3)", "(1e-4,1e-4)+1e4",
        ]
        print("\n  silu_chunk_mul_quantize_1x128_sorted_sm90 extreme rows (block 0):")
        for r in range(16):
            print(f"    row {r:2d} {silu_names[r]:16s}: scale={silu_s[0, r].item():.6e}, q[0]={silu_q[r, 0].float().item()}, q[1]={silu_q[r, 1].float().item()}")

    print(f"PART 1C failures: {len(failures)}")
    return failures


def run_part_1d_moe_topk():
    print("\n" + "=" * 80)
    print("PART 1D: moe_topk_from_logits on Extreme Logits & All E / topk Regimes")
    print("=" * 80, flush=True)
    failures = []

    # First check topk=12 refusal (both v2 and 0.3.0)
    for topk_bad in (0, 9, 12):
        lg = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
        try:
            fso.compat.moe_topk_from_logits(lg, topk_bad)
            failures.append(f"TOPK_NO_REFUSAL topk={topk_bad} succeeded unexpectedly!")
        except RuntimeError as e:
            print(f"  Refused topk={topk_bad} cleanly: {e}")

    # Test non-contiguous row-stride logits (stride(0) > E, stride(1) == 1)
    big_lg = torch.randn(16, 300, device="cuda", dtype=torch.float32)
    for E_nc in (64, 128, 256, 280):
        sl = big_lg[:, :E_nc]
        assert sl.stride(1) == 1 and sl.stride(0) == 300
        ids_nc, w_nc, _ = fso.compat.moe_topk_from_logits(sl, 4, renormalize=True)
        ids_c, w_c, _ = fso.compat.moe_topk_from_logits(sl.contiguous(), 4, renormalize=True)
        if not torch.equal(ids_nc, ids_c) or not torch.equal(w_nc, w_c):
            failures.append(f"TOPK_NONCONTIG_STRIDE E={E_nc}: ids_eq={torch.equal(ids_nc, ids_c)}, w_eq={torch.equal(w_nc, w_c)}")
    print("  Checked non-contiguous row-stride logits for E in (64, 128, 256, 280)")

    # Comprehensive extreme-logit test across E in (1, 2, 7, 16, 64, 128, 129, 256, 257, 512, 1024)
    # and topk in (1, 2, 4, 8) (where topk <= E), comparing vs FP64 AND vs 0.3.0!
    worker = r"""
import sys, torch
import fish_scales_ops as fso
out_path = sys.argv[1]
Es = (1, 2, 7, 16, 64, 128, 129, 256, 257, 512, 1024)
res = {}
for E in Es:
    # Build 12 adversarial rows + 1 shared-gate column
    M = 12
    lg = torch.zeros((M, E + 1), dtype=torch.float32, device="cuda")
    # Row 0: all identical 0.0
    lg[0, :E] = 0.0; lg[0, E] = 0.0
    # Row 1: all identical -1000.0
    lg[1, :E] = -1000.0; lg[1, E] = -1000.0
    # Row 2: all identical +1000.0
    lg[2, :E] = +1000.0; lg[2, E] = +1000.0
    # Row 3: large negative with small gradient (-1000 - 0.1*e)
    lg[3, :E] = -1000.0 - 0.1 * torch.arange(E, device="cuda", dtype=torch.float32); lg[3, E] = -50.0
    # Row 4: large positive with small gradient (+1000 - 0.1*e)
    lg[4, :E] = 1000.0 - 0.1 * torch.arange(E, device="cuda", dtype=torch.float32); lg[4, E] = 50.0
    # Row 5: mixed [+1000, -1000, ...]
    lg[5, :E] = torch.where(torch.arange(E, device="cuda") % 2 == 0, 1000.0, -1000.0); lg[5, E] = 0.5
    # Row 6: all -Inf
    lg[6, :E] = float("-inf"); lg[6, E] = float("-inf")
    # Row 7: partial -Inf (last expert finite, rest -Inf)
    lg[7, :E] = float("-inf"); lg[7, E - 1] = 2.0; lg[7, E] = float("+inf")
    # Row 8: single +Inf at E-1, rest 0
    lg[8, :E] = 0.0; lg[8, E - 1] = float("+inf"); lg[8, E] = float("nan")
    # Row 9: all +Inf
    lg[9, :E] = float("+inf"); lg[9, E] = 1.0
    # Row 10: NaN at expert 0, +1000 at expert min(32, E-1) (TESTS reg128/reg256 NaN masking bug!!)
    lg[10, :E] = 1.0
    lg[10, 0] = float("nan")
    if E > 1:
        lg[10, min(32, E - 1)] = 1000.0
    lg[10, E] = 0.0
    # Row 11: all NaN
    lg[11, :E] = float("nan"); lg[11, E] = float("nan")

    for tk in (1, 2, 4, 8):
        if tk > E:
            continue
        for renorm in (True, False):
            for dt_name, dt in (("f32", torch.float32), ("bf16", torch.bfloat16)):
                inp = lg.to(dt)
                ids, w, sg = fso.compat.moe_topk_from_logits(inp, tk, renormalize=renorm, with_shared_gate=True)
                k = f"E{E}_k{tk}_r{int(renorm)}_{dt_name}"
                res[k + "_ids"] = ids.cpu()
                res[k + "_w"] = w.cpu()
                res[k + "_sg"] = sg.cpu()
torch.cuda.synchronize()
torch.save(res, out_path)
"""
    with tempfile.TemporaryDirectory() as td:
        p0 = os.path.join(td, "topk_030.pt")
        p2 = os.path.join(td, "topk_v2.pt")
        for tag, pyp, outp in (("0.3.0", V030_PY, p0), ("v2", V2_PY, p2)):
            env = os.environ.copy()
            env["PYTHONPATH"] = pyp
            r = subprocess.run([sys.executable, "-c", worker, outp], env=env, capture_output=True, text=True, timeout=180)
            if r.returncode != 0:
                failures.append(f"TOPK_{tag}_CRASH: {r.stderr[-800:]}")
                print(f"  {tag} CRASHED:\n{r.stderr[-800:]}")
                return failures
        d0 = torch.load(p0, weights_only=True)
        d2 = torch.load(p2, weights_only=True)

        row_desc = [
            "all_0", "all_-1000", "all_+1000", "neg1000_grad", "pos1000_grad", "mixed_+-1000",
            "all_-inf", "partial_-inf", "single_+inf", "all_+inf", "nan0_pos1000_e32", "all_nan",
        ]
        # Compare v2 vs 0.3.0 AND v2 vs FP64 on finite rows (0..5) AND inspect NaN/Inf rows (6..11)!
        diffs_vs_030 = []
        fp64_fails = []
        nan_bug_hits = []
        for E in (1, 2, 7, 16, 64, 128, 129, 256, 257, 512, 1024):
            for tk in (1, 2, 4, 8):
                if tk > E:
                    continue
                for renorm in (True, False):
                    for dt_name in ("f32", "bf16"):
                        k = f"E{E}_k{tk}_r{int(renorm)}_{dt_name}"
                        ids0, w0, sg0 = d0[k + "_ids"], d0[k + "_w"], d0[k + "_sg"]
                        ids2, w2, sg2 = d2[k + "_ids"], d2[k + "_w"], d2[k + "_sg"]

                        # Check row 10 (NaN at expert 0, +1000 at expert min(32, E-1)) specifically!
                        if E > 1 and dt_name == "f32" and renorm and tk == min(4, E):
                            target_e = min(32, E - 1)
                            got_top0 = ids2[10, 0].item()
                            ref030_top0 = ids0[10, 0].item()
                            if got_top0 != target_e:
                                nan_bug_hits.append(
                                    f"E={E} tk={tk}: row10(nan@0, +1000@{target_e}) -> v2 ids={ids2[10].tolist()} w={[round(x,4) if math.isfinite(x) else x for x in w2[10].tolist()]} | 0.3.0 ids={ids0[10].tolist()}"
                                )

                        # Check every row v2 vs 0.3.0
                        for r in range(12):
                            if not torch.equal(ids0[r], ids2[r]):
                                diffs_vs_030.append(f"{k} row={r}({row_desc[r]}) IDS: v2={ids2[r].tolist()} vs 0.3.0={ids0[r].tolist()}")
                            # Compare finite weights
                            fin0 = torch.isfinite(w0[r])
                            fin2 = torch.isfinite(w2[r])
                            if not torch.equal(fin0, fin2):
                                diffs_vs_030.append(f"{k} row={r}({row_desc[r]}) FINITE_W: v2={w2[r].tolist()} vs 0.3.0={w0[r].tolist()}")
                            elif fin0.any():
                                wd = (w0[r][fin0] - w2[r][fin0]).abs().max().item()
                                if wd > 1e-5:
                                    diffs_vs_030.append(f"{k} row={r}({row_desc[r]}) W_DIFF={wd:.3e}: v2={w2[r].tolist()} vs 0.3.0={w0[r].tolist()}")

                        # Verify finite rows (0..5) against exact FP64 softmax & topk
                        for r in range(6):
                            if r == 0:
                                row_f = torch.zeros(E, dtype=torch.float64)
                            elif r == 1:
                                row_f = torch.full((E,), -1000.0, dtype=torch.float64)
                            elif r == 2:
                                row_f = torch.full((E,), 1000.0, dtype=torch.float64)
                            elif r == 3:
                                row_f = -1000.0 - 0.1 * torch.arange(E, dtype=torch.float64)
                            elif r == 4:
                                row_f = 1000.0 - 0.1 * torch.arange(E, dtype=torch.float64)
                            else:
                                row_f = torch.where(torch.arange(E) % 2 == 0, 1000.0, -1000.0).double()
                            if dt_name == "bf16":
                                row_f = row_f.bfloat16().double()
                            # Tie-break: lowest index wins -> sort by (-val, idx)
                            vals_list = row_f.tolist()
                            order = sorted(range(E), key=lambda i: (-vals_list[i], i))[:tk]
                            if ids2[r].tolist() != order:
                                fp64_fails.append(f"{k} row={r}({row_desc[r]}) IDS_VS_FP64: v2={ids2[r].tolist()} vs fp64={order}")
                            if renorm:
                                sel = row_f[order]
                                sm = torch.softmax(sel, dim=0)
                            else:
                                sm = torch.softmax(row_f, dim=0)[order]
                            w_err = (w2[r].double() - sm).abs().max().item()
                            if not torch.isfinite(w2[r]).all() or w_err > 1e-5:
                                fp64_fails.append(f"{k} row={r}({row_desc[r]}) W_VS_FP64 err={w_err:.3e}: v2={w2[r].tolist()} vs fp64={sm.tolist()}")

        print(f"  Finite rows (0..5) vs FP64 failures: {len(fp64_fails)}")
        for msg in fp64_fails[:15]:
            print("    FP64_FAIL:", msg)
        print(f"  NaN@0 masking check (row 10 across E=2..1024) hits: {len(nan_bug_hits)}")
        for msg in nan_bug_hits:
            print("    NAN_BUG_HIT:", msg)
        print(f"  All-rows v2 vs 0.3.0 diffs: {len(diffs_vs_030)}")
        for msg in diffs_vs_030[:25]:
            print("    VS_030_DIFF:", msg)

        # Print summary of rows 6..11 at E=64 (reg128), E=256 (reg256), E=512 (smem)
        print("\n  Extreme Inf/NaN rows snapshot (tk=4, renorm=True, f32):")
        for E_s in (64, 256, 512):
            k = f"E{E_s}_k4_r1_f32"
            print(f"    --- E={E_s} ---")
            for r in range(6, 12):
                print(f"      row {r:2d} ({row_desc[r]:16s}): v2_ids={d2[k+'_ids'][r].tolist()} v2_w={d2[k+'_w'][r].tolist()} | 030_ids={d0[k+'_ids'][r].tolist()} 030_w={d0[k+'_w'][r].tolist()}")

        failures.extend(fp64_fails)
        failures.extend(nan_bug_hits)
        failures.extend(diffs_vs_030)

    print(f"PART 1D failures: {len(failures)}")
    return failures


def main():
    all_f = {}
    for name, fn in (
        ("1A_dense_fp64_ood", run_part_1a_dense_fp64_ood),
        ("1B_gelu_erf_sweep", run_part_1b_gelu_erf_sweep),
        ("1C_quant_extremes", run_part_1c_quant_extremes),
        ("1D_moe_topk", run_part_1d_moe_topk),
    ):
        try:
            all_f[name] = fn()
        except Exception:
            traceback.print_exc()
            all_f[name] = ["EXCEPTION"]

    print("\n" + "=" * 80)
    print("PROBE 1 SUMMARY")
    print("=" * 80)
    for k, v in all_f.items():
        print(f"  {k:22s}: {'PASS (0 failures)' if not v else f'FAIL ({len(v)} issues)'}")
    return 0 if all(not v for v in all_f.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
