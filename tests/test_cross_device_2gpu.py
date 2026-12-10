#!/usr/bin/env python3
"""2-GPU cross-device isolation test (verifies Reviewer [C2] device_guard).

Keeps torch.cuda.current_device() == 0 while invoking Quant, Dense, MoE, and
Attention ops (both eager and CUDA Graph capture) on tensors residing on cuda:1.
"""
from __future__ import annotations

import sys

import pytest
import torch

import fish_scales_ops as fso
from fish_scales_ops.attention.backends.sm120_mxfp8_decode import (
    plan_decode_paged,
    quantize_kv_to_paged,
    quantize_q_grouped,
)
from tests.utils.arch import current_sm_major, is_exclusive_process_gpu


def main() -> int:
    if torch.cuda.device_count() < 2:
        print("SKIP: requires >= 2 CUDA devices")
        return 0

    assert "cutlass" not in sys.modules, "cutlass leaked into runtime"
    torch.cuda.set_device(0)
    dev1 = torch.device("cuda:1")

    # 1. Quantization on cuda:1 with current_device == 0
    x = (torch.randn(16, 1024, device=dev1) * 0.1).bfloat16()
    xq, sx = fso.dense.quantize_activation(x)
    assert xq.device.index == 1 and sx.device.index == 1
    assert torch.cuda.current_device() == 0

    # 2. Dense MXFP8 (small-M + general) on cuda:1 with current_device == 0
    w = (torch.randn(1024, 1024, device=dev1) / 32.0).bfloat16()
    dw = fso.dense.prepare_weight(w, format="mxfp8")
    y_d = fso.dense.linear(x, dw)
    y_d2 = fso.dense.linear(xq, dw, x_scale=sx)
    assert y_d.device.index == 1 and torch.equal(y_d, y_d2) and torch.isfinite(y_d).all()

    # 3. MoE layer on cuda:1 with current_device == 0
    w13 = (torch.randn(8, 256, 256, device=dev1) * 0.05).bfloat16()
    w2 = (torch.randn(8, 256, 128, device=dev1) * 0.05).bfloat16()
    exp = fso.moe.prepare_experts(w13, w2, format="mxfp8")
    hm = (torch.randn(16, 256, device=dev1) * 0.1).bfloat16()
    ids = torch.randint(0, 8, (16, 2), device=dev1, dtype=torch.int32)
    wts = torch.full((16, 2), 0.5, device=dev1, dtype=torch.float32)
    y_m = fso.moe.layer(hm, exp, ids, wts)
    assert y_m.device.index == 1 and torch.isfinite(y_m).all()

    # 4. Attention decode (split-KV) on cuda:1 with current_device == 0
    q_bf = torch.randn(2, 8, 64, device=dev1, dtype=torch.bfloat16) * 0.1
    k_bf = torch.randn(2, 128, 2, 64, device=dev1, dtype=torch.bfloat16) * 0.1
    v_bf = torch.randn(2, 128, 2, 64, device=dev1, dtype=torch.bfloat16) * 0.1
    qf, qs = quantize_q_grouped(q_bf, 2)
    kc, ks, vc, vs = quantize_kv_to_paged(k_bf, v_bf, page_size=32)
    kc_p = kc.reshape(-1, 32, 2, 64).contiguous()
    vc_p = vc.reshape(-1, 64, 2, 32).contiguous()
    bt = torch.arange(8, device=dev1, dtype=torch.int32).reshape(2, 4)
    sl = torch.tensor([128, 96], device=dev1, dtype=torch.int32)
    plan = plan_decode_paged(B=2, H_q=8, H_kv=2, D=64, max_blocks=4, kv_split_k=4, device=dev1)
    assert torch.cuda.current_device() == 0
    o_a = plan.run(qf, qs, kc_p, ks, vc_p, vs, bt, sl)
    assert o_a.device.index == 1 and torch.isfinite(o_a).all()
    assert torch.cuda.current_device() == 0

    # 5. CUDA Graph capture on cuda:1 while active device stays cuda:0 before/after
    with torch.cuda.device(1):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(device=dev1)
        s.wait_stream(torch.cuda.current_stream(dev1))
        with torch.cuda.stream(s):
            with torch.cuda.graph(g):
                y_dg = fso.dense.linear(x, dw)
                y_mg = fso.moe.layer(hm, exp, ids, wts)
                o_ag = plan.run(qf, qs, kc_p, ks, vc_p, vs, bt, sl)
        torch.cuda.current_stream(dev1).wait_stream(s)
        y_dg.fill_(float("nan"))
        y_mg.fill_(float("nan"))
        o_ag.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize(dev1)

    assert torch.cuda.current_device() == 0
    assert torch.equal(y_d, y_dg), "cuda:1 graph dense mismatch"
    assert torch.equal(y_m, y_mg), "cuda:1 graph moe mismatch"
    assert torch.equal(o_a, o_ag), "cuda:1 graph attn mismatch"
    assert "cutlass" not in sys.modules, "cutlass leaked during cross-device execution"
    print("CROSS_DEVICE_2GPU_ALL4_EAGER_AND_GRAPH_OK")
    return 0


@pytest.mark.sm120
@pytest.mark.multi_gpu
def test_cross_device_2gpu_eager_and_cudagraph() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("Requires >= 2 CUDA GPUs")
    if current_sm_major() != 12:
        pytest.skip("Cross-device MXFP8 + SM120 decode test targets sm_120/sm_121")
    for idx in (0, 1):
        p = torch.cuda.get_device_properties(idx)
        if p.major != 12:
            pytest.skip(f"cuda:{idx} is sm_{p.major}{p.minor}, expected sm_120/sm_121")
    if is_exclusive_process_gpu():
        pytest.skip("Cross-device test skipped on Exclusive_Process GPUs")
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
