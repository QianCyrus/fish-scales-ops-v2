#!/usr/bin/env python3
"""Targeted follow-up to Probe 1:
1. Verify Part 1A exact_int/onehot/const_pm1/bimodal epi against BOTH FP64 (abs tol for erf tail)
   AND FP32-exact reference (F.gelu fp32) across ALL 21 routes/kernels so zero real bugs hide behind
   the known FP32 erff(-5..-8) cancellation!
2. Characterize full blast radius of moe_topk_from_logits reg128/reg256 NaN bug across lanes 0..31 & 32+.
3. Verify gelu_erf(-0.0) sign bit directly when acc == -0.0.
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn.functional as F

V2_PY = os.environ.get("FSO_V2_PY", "/home/aniya/fso_v2_h200/python")
if V2_PY not in sys.path:
    sys.path.insert(0, V2_PY)

import fish_scales_ops as fso
from fish_scales_ops._core.device_ctx import get_device_ctx
from probe_fp64_ood import bf16_ulp_diff, fp64_gemm_ref, identify_route, make_ood_case


def main():
    ctx = get_device_ctx(torch.device("cuda"))
    failures = []

    # 1. Verify ALL 21 shapes x 5 OOD dists against FP32 F.gelu reference AND FP64 abs-err reference
    shapes = [
        ("normal_16x160", 16, 19456, 2560),
        ("normal_32x160", 32, 19456, 2560),
        ("normal_64x64", 256, 2048, 1024),
        ("normal_64x128", 320, 2560, 4096),
        ("normal_64x160", 64, 19456, 2560),
        ("normal_128x128", 512, 4096, 2560),
        ("normal_128x160", 512, 4800, 2560),
        ("normal_128x192", 512, 6144, 2560),
        ("normal_256x128", 1024, 19456, 2560),
        ("swapab_7_1280_1280", 7, 1280, 1280),
        ("swapab_16_6144_2560", 16, 6144, 2560),
        ("swapab_40_2048_1280", 40, 2048, 1280),
        ("splitk1_1_2048_512", 1, 2048, 512),
        ("splitk1_16_2560_4096", 16, 2560, 4096),
        ("splitk1_16_2560_9728", 16, 2560, 9728),
        ("splitk1_40_2560_4096", 40, 2560, 4096),
        ("splitk2_64_2560_9728", 64, 2560, 9728),
        ("splitk2_78_1280_7680", 78, 1280, 7680),
        ("splitk2_96_2048_4096", 96, 2048, 4096),
        ("splitk2_96_2560_9728", 96, 2560, 9728),
        ("splitk2_117_1280_7680", 117, 1280, 7680),
        ("splitk2_wh_72_2560_9216", 72, 2560, 9216),
    ]
    print("=== 1A-Followup: FP32-epilogue bit-exactness + FP64 abs/rel check across ALL 22 shapes ===")
    max_bimodal_rel_to_peak = 0.0
    for idx, (label, M, N, K) in enumerate(shapes):
        rt, kn = identify_route(M, N, K, ctx)
        for di, dist in enumerate(("onehot", "const_pm1", "bimodal_1e4_1e-4", "exact_int", "zero_neg0")):
            x, xq, sx, dw, bias, res = make_ood_case(dist, M, N, K, seed=1000 + idx * 17 + di)
            y_id = fso.dense.linear(xq, dw, x_scale=sx)
            y_ep = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, residual=res, activation="gelu_erf")
            acc64 = fp64_gemm_ref(xq, sx, dw.weight, dw.scale)
            ref_id_bf = acc64.bfloat16()
            # FP32 epilogue on exact FP64 GEMM acc:
            b32 = bias.float()
            b32 = torch.where(b32 == 0.0, torch.full_like(b32, -0.0), b32)
            v32 = F.gelu(acc64.float() + b32.unsqueeze(0), approximate="none") + res.float()
            ref_ep_f32_bf = v32.bfloat16()
            # FP64 epilogue:
            v64 = 0.5 * (acc64 + bias.double().unsqueeze(0)) * (
                1.0 + torch.erf((acc64 + bias.double().unsqueeze(0)) / math.sqrt(2.0))
            ) + res.double()

            if dist == "exact_int":
                if not torch.equal(y_id.view(torch.int16), ref_id_bf.view(torch.int16)):
                    failures.append(f"EXACT_INT_ID {label}({rt}:{kn})")
                ulp_f32 = bf16_ulp_diff(y_ep, ref_ep_f32_bf).max().item()
                if ulp_f32 > 1:
                    failures.append(f"EXACT_INT_EPI_VS_PT32 {label}({rt}:{kn}): max_ulp={ulp_f32}")
            elif dist in ("onehot", "const_pm1"):
                u_id = bf16_ulp_diff(y_id, ref_id_bf).max().item()
                u_ep = bf16_ulp_diff(y_ep, ref_ep_f32_bf).max().item()
                if u_id > 1 or u_ep > 1:
                    failures.append(f"{dist.upper()} {label}({rt}:{kn}): u_id={u_id}, u_ep={u_ep}")
            elif dist == "bimodal_1e4_1e-4":
                # Peak intermediate sum is 128 * 9984 = 1,277,952; FP32 ULP at 1.28e6 is 0.125!
                peak = 128.0 * 9984.0
                err_id = (y_id.double() - acc64).abs().max().item()
                err_ep = (y_ep.double() - v64).abs().max().item()
                max_bimodal_rel_to_peak = max(max_bimodal_rel_to_peak, err_id / peak, err_ep / peak)
                if err_id > 0.125 or err_ep > 0.125:
                    failures.append(f"BIMODAL_EXCEEDS_FP32_ULP {label}({rt}:{kn}): err_id={err_id:.3e}, err_ep={err_ep:.3e}")
            elif dist == "zero_neg0":
                if (y_id.float() != 0.0).any() or (y_ep.float() != 0.0).any():
                    failures.append(f"ZERO_NEG0 {label}({rt}:{kn})")
    print(f"  All 22 shapes x 5 OOD dists vs exact FP32-epilogue & FP64: failures={len(failures)}, max_bimodal_err/peak={max_bimodal_rel_to_peak:.3e}")

    # 2. Check gelu_erf(-0.0) when acc == -0.0 (via x=0, w=-1 -> acc=-0.0 -> gelu_erf(-0.0) should be -0.0 = 0x8000)
    print("\n=== 1B-Followup: gelu_erf(-0.0) sign bit check across routes ===")
    for label, M, N, K in (("normal", 128, 128, 128), ("swapab", 16, 1280, 128), ("splitk1", 16, 2560, 4096), ("splitk2", 78, 1280, 7680)):
        x0 = torch.zeros((M, K), dtype=torch.bfloat16, device="cuda")
        wq = torch.full((N, K), -1.0, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
        sw = torch.ones(((N + 127) // 128, K // 128), dtype=torch.float32, device="cuda")
        dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
        y_id = fso.dense.linear(x0, dw)
        y_gelu = fso.dense.linear(x0, dw, activation="gelu_erf")
        b_id = y_id.view(torch.uint16)[0, 0].item()
        b_ge = y_gelu.view(torch.uint16)[0, 0].item()
        print(f"  {label:8s}: y(id) bits=0x{b_id:04x}, y(gelu_erf) bits=0x{b_ge:04x}")

    # 3. Full blast radius of moe_topk_from_logits reg128/reg256 NaN bug!
    print("\n=== 1D-Followup: moe_topk_from_logits NaN blast radius (E=64, 128, 256, 512) ===")
    for E in (64, 128, 256, 512):
        print(f"  --- E={E} (kernel={'reg128' if E<=128 else ('reg256' if E<=256 else 'smem')}) ---")
        for nan_e, hi_e in ((0, 32), (1, 33), (15, 47), (31, 63), (32, 0), (33, 1)):
            if nan_e >= E or hi_e >= E:
                continue
            lg = torch.ones((1, E), dtype=torch.float32, device="cuda")
            lg[0, nan_e] = float("nan")
            lg[0, hi_e] = 1000.0
            ids, w, _ = fso.compat.moe_topk_from_logits(lg, 4, renormalize=True)
            ok = (ids[0, 0].item() == hi_e) and (abs(w[0, 0].item() - 1.0) < 1e-5)
            status = "OK" if ok else "CORRUPTED!"
            print(f"    NaN@{nan_e:3d}, +1000@{hi_e:3d} -> ids={ids[0].tolist()}, w={[round(v,3) if math.isfinite(v) else v for v in w[0].tolist()]} [{status}]")

    print(f"\nFollowup 1A failures: {len(failures)}")
    for f in failures[:20]:
        print("  FAIL:", f)


if __name__ == "__main__":
    main()
