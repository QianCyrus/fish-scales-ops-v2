#!/usr/bin/env python3
"""Single-call driver for compute-sanitizer --tool synccheck / racecheck on H200.
Usage: probe_sanitizer_case.py <case>
Cases:
  16x160   -> (16, 19456, 2560)  [dense_bsfp8_gemm_16x160_c1x1_s10_sm90]
  splitk1  -> (16, 2560, 4096)   [dense_bsfp8_gemm_swapab_splitk_t16_c3_s8_sm90]
  splitk2  -> (78, 1280, 7680)   [dense_bsfp8_gemm_swapab_splitk2_th_t80_c5_s8_sm90]
  64x48    -> (64, 48, 2048)     [dense_bsfp8_gemm_64x48_c1x1_s15_2s_sm90] (with FSO_SM90_DENSE_SPLITK=off)
  64x48_hi -> (64, 384, 2048)    [tests non-uniform sb & 2s K_CHUNK_2S=4 on 64x48]
"""
from __future__ import annotations

import os
import sys

import torch

V2_PY = os.environ.get("FSO_V2_PY", "/home/aniya/fso_v2_h200/python")
if V2_PY not in sys.path:
    sys.path.insert(0, V2_PY)

import fish_scales_ops as fso
from fish_scales_ops._core.device_ctx import get_device_ctx
from fish_scales_ops._ops import _dense_sm90 as d90


def identify(M: int, N: int, K: int):
    ctx = get_device_ctx(torch.device("cuda"))
    sms = max(1, ctx.sm_count)
    cap1, cap2 = ctx.sm90_cluster_caps()
    mode = d90._sm90_splitk_mode()
    fs = d90._sm90_splitk_s_override()
    p2 = d90._pick_splitk2(M, N, K, sms, cap1, mode, fs, False)
    if p2:
        return "splitk2", p2[0]
    p1 = d90._pick_splitk1(M, N, K, sms, cap1, cap2, mode, fs, False)
    if p1:
        return "splitk1", p1[0]
    ps = d90._pick_swapab_c1(M, N, K, sms, 0, 0)
    if ps:
        return "swapab_c1", ps[0]
    return "normal", d90._pick_normal_cached(M, N, K, sms)[0]


def main():
    case = sys.argv[1]
    specs = {
        "16x160": (16, 19456, 2560),
        "splitk1": (16, 2560, 4096),
        "splitk2": (78, 1280, 7680),
        "64x48": (64, 192, 2048),  # N=192, M=64 -> check route!
    }
    M, N, K = specs[case]
    kb, nb, mp = K // 128, (N + 127) // 128, (M + 3) & ~3
    xq = torch.ones((M, K), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    wq = torch.ones((N, K), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    sx = torch.ones((kb, mp), dtype=torch.float32, device="cuda").t()
    sw = torch.ones((nb, kb), dtype=torch.float32, device="cuda")
    dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
    if case == "64x48":
        # Invoke 64x48_c1x1_s15_2s directly via _run_normal if dispatcher chooses another tile,
        # OR check what tile is selected with FSO_SM90_DENSE_SPLITK=off!
        rt, kn = identify(M, N, K)
        print(f"CASE={case} shape=({M},{N},{K}) default_route={rt}:{kn}", flush=True)
        # Try to find a shape that naturally routes to 64x48_c1x1_s15_2s
        ctx = get_device_ctx(torch.device("cuda"))
        picked_shape = None
        for m_try in (64, 128, 192, 256, 512):
            for n_try in (48, 96, 144, 192, 240, 288, 336, 384, 432, 480, 576, 768, 960, 1440):
                kn_try = d90._pick_normal_cached(m_try, n_try, 2048, ctx.sm_count)[0]
                if "64x48" in kn_try:
                    picked_shape = (m_try, n_try, 2048)
                    break
            if picked_shape:
                break
        if picked_shape is not None:
            M, N, K = picked_shape
            kb, nb, mp = K // 128, (N + 127) // 128, (M + 3) & ~3
            xq = torch.ones((M, K), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
            wq = torch.ones((N, K), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
            sx = torch.ones((kb, mp), dtype=torch.float32, device="cuda").t()
            sw = torch.ones((nb, kb), dtype=torch.float32, device="cuda")
            dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
            print(f"CASE={case} natural_64x48_shape=({M},{N},{K})", flush=True)
    else:
        rt, kn = identify(M, N, K)
        print(f"CASE={case} shape=({M},{N},{K}) route={rt}:{kn}", flush=True)

    y = fso.dense.linear(xq, dw, x_scale=sx)
    torch.cuda.synchronize()
    print(f"DONE {case} y[0,0]={y[0,0].float().item()} expected={float(K)}", flush=True)


if __name__ == "__main__":
    main()
