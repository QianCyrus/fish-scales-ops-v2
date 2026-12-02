#!/usr/bin/env python3
"""Phase 3 verification: Dense GEMM parity vs 0.3.0, exact epilogue & quantized
output bit-identity, small-M G2==quantize+G1, BSFP8/QX/BF16 correctness,
direct first-call CUDA-graph capture, 2-GPU isolation, and TFLOPS / GB/s benchmark.

Usage:
  PYTHONPATH=python python tests/test_dense_parity.py \
      --ref-python /home/aniya/fso-030-kit/python
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0))


def _bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape) or a.stride() != b.stride():
        return False
    it = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[a.element_size()]
    return bool(torch.equal(a.view(it), b.view(it)))


def _exact_mxfp8_inputs(M: int, N: int, K: int, device: torch.device, seed: int):
    """Exact-accumulator integer construction (charter section 10).

    Every 32-element block of x has values in [-4, 4] with a +-4 so UE8M0 scale is
    exact power-of-two and FP32 dot product is exact in any accumulation order.
    """
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    x_i = torch.randint(-4, 5, (M, K), generator=g, device=device, dtype=torch.int32)
    x_i.view(M, K // 32, 32)[:, :, 0] = 4
    x = x_i.bfloat16()

    w_i = torch.randint(-2, 3, (N, K), generator=g, device=device, dtype=torch.int32)
    w_i.view(N, K // 32, 32)[:, :, 0] = 2
    w = w_i.bfloat16()

    # Exact fp64 product -> exact fp32 accumulator (values well below 2^24)
    acc_ref = (x.double() @ w.double().t()).float()
    b = (torch.randint(-8, 9, (N,), generator=g, device=device, dtype=torch.int32).float() * 0.125).bfloat16()
    r = (torch.randint(-8, 9, (M, N), generator=g, device=device, dtype=torch.int32).float() * 0.125).bfloat16()
    return x, w, acc_ref, b, r


def _run_suite_and_save(out_path: str, bench: bool = False, is_ref: bool = False) -> None:
    import fish_scales_ops as fso

    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    D = fso.dense
    C = fso.compat

    res: dict[str, torch.Tensor] = {}

    # 1. Dense MXFP8 across decode (M <= 64), prefill (M > 64), and split-K shapes
    shapes = (
        (1, 2560, 4096),
        (4, 6144, 2560),
        (7, 1280, 5120),
        (8, 2560, 9728),
        (16, 2048, 2048),
        (32, 5120, 2048),
        (48, 2560, 4096),
        (64, 2560, 4096),
        (78, 1280, 5120),
        (129, 5120, 1280),
        (512, 2560, 4096),
        (1079, 1280, 1280),
    )
    for M, N, K in shapes:
        g = torch.Generator(device=dev)
        g.manual_seed(M * 1009 + N * 17 + K)
        x = (torch.randn((M, K), generator=g, device=dev) * 0.1).bfloat16()
        w = (torch.randn((N, K), generator=g, device=dev) / (K ** 0.5)).bfloat16()
        dw = D.prepare_weight(w, format="mxfp8")
        xq, sx = D.quantize_activation(x)

        y_bf16x = D.linear(x, dw)
        y_2b = D.linear(xq, dw, x_scale=sx)
        assert torch.isfinite(y_bf16x).all(), f"non-finite M={M} N={N} K={K}"
        # G2 == quantize_activation + G1 bit for bit (and general route identical too)
        assert _bytes_equal(y_bf16x, y_2b), f"2b != bf16x at M={M} N={N} K={K}"

        ref = F.linear(x, w)
        c = _cos(y_bf16x, ref)
        assert c >= 0.9985, f"MXFP8 cos={c:.6f} at M={M} N={N} K={K}"
        res[f"mxfp8_{M}_{N}_{K}"] = y_bf16x.cpu()

    # 2. Exact epilogue verification (bias, residual, gelu_erf, combinations, -0.0 corner)
    for M, N, K in ((1, 1280, 1280), (7, 2560, 4096), (32, 2048, 2048), (78, 1280, 5120), (129, 5120, 1280)):
        x, w, acc_ref, bias, residual = _exact_mxfp8_inputs(M, N, K, dev, seed=M * 31 + N + K)
        dw = D.prepare_weight(w, format="mxfp8")
        xq, sx = D.quantize_activation(x)

        # Exact non-contracted 0.3.0 dense_gelu_erf in fp32 (matches common/epilogue_device.cuh)
        _sqrt1_2 = torch.tensor(0x3F3504F3, dtype=torch.int32).view(torch.float32).item()

        def _gelu_erf_exact(v: torch.Tensor) -> torch.Tensor:
            return (0.5 * v) * (1.0 + torch.erf(v * _sqrt1_2))

        for tag, kw, exp_f32 in (
            ("id", {}, acc_ref),
            ("bias", {"bias": bias}, acc_ref + bias.float()),
            ("res", {"residual": residual}, acc_ref + residual.float()),
            ("bias_res", {"bias": bias, "residual": residual}, acc_ref + bias.float() + residual.float()),
            ("gelu", {"activation": "gelu_erf"}, _gelu_erf_exact(acc_ref)),
            ("bias_gelu", {"bias": bias, "activation": "gelu_erf"}, _gelu_erf_exact(acc_ref + bias.float())),
            (
                "bias_gelu_res",
                {"bias": bias, "residual": residual, "activation": "gelu_erf"},
                _gelu_erf_exact(acc_ref + bias.float()) + residual.float(),
            ),
        ):
            y1 = D.linear(x, dw, **kw)
            y2 = D.linear(xq, dw, x_scale=sx, **kw)
            assert _bytes_equal(y1, y2), f"epi 2b != bf16x ({tag}) M={M} N={N} K={K}"
            exp_bf16 = exp_f32.bfloat16()
            assert _bytes_equal(y1, exp_bf16), (
                f"epi mismatch ({tag}) M={M} N={N} K={K}: "
                f"max_diff={(y1.float() - exp_bf16.float()).abs().max().item()}"
            )
            res[f"epi_{tag}_{M}_{N}_{K}"] = y1.cpu()

        # -0.0 bias corner: zero x row x all-negative w row -> -0.0; bias=0 MUST equal bias=None bit-for-bit!
        x_neg0 = x.clone()
        x_neg0[0].zero_()
        w_neg = -w.abs().clamp(min=1.0)
        dw_neg = D.prepare_weight(w_neg, format="mxfp8")
        zero_b = torch.zeros(N, dtype=torch.bfloat16, device=dev)
        y_none = D.linear(x_neg0, dw_neg)
        y_zero_b = D.linear(x_neg0, dw_neg, bias=zero_b)
        assert _bytes_equal(y_none, y_zero_b), f"-0.0 bias corner failed M={M} N={N} K={K}"

        # 2-byte aligned (odd element offset) bias and residual views
        b_buf = torch.empty(N + 4, dtype=torch.bfloat16, device=dev)
        b_odd = b_buf[1 : 1 + N]
        b_odd.copy_(bias)
        r_buf = torch.empty(M * N + 4, dtype=torch.bfloat16, device=dev)
        r_odd = r_buf[1 : 1 + M * N].view(M, N)
        r_odd.copy_(residual)
        y_aligned = D.linear(x, dw, bias=bias, residual=residual, activation="gelu_erf")
        y_odd = D.linear(x, dw, bias=b_odd, residual=r_odd, activation="gelu_erf")
        assert _bytes_equal(y_aligned, y_odd), f"odd-offset bias/residual mismatch M={M} N={N} K={K}"

    # 3. linear_mxfp8_quantized_raw & fso.dense.linear_quantized (bit-exact vs quantize_activation(linear))
    for M, N, K in ((1, 1280, 1280), (7, 1280, 5120), (78, 5120, 1280), (129, 2048, 1280), (533, 1280, 5120)):
        g = torch.Generator(device=dev)
        g.manual_seed(M * 101 + N * 7 + K)
        x = (torch.randn((M, K), generator=g, device=dev) * 0.1).bfloat16()
        w = (torch.randn((N, K), generator=g, device=dev) / (K ** 0.5)).bfloat16()
        b = (torch.randn((N,), generator=g, device=dev) * 0.5).bfloat16()
        dw = D.prepare_weight(w, format="mxfp8")
        xq, sx = D.quantize_activation(x)

        for tag, bias_arg, act_arg in (
            ("id", None, None),
            ("bias", b, None),
            ("gelu", None, "gelu_erf"),
            ("bias_gelu", b, "gelu_erf"),
        ):
            act_code = 1 if act_arg == "gelu_erf" else 0
            # Compare on the exact same general MXFP8 route (linear_mxfp8_quantized_raw never uses smallm)
            # When M > 64, linear_mxfp8_raw and linear_mxfp8_quantized_raw take identical route (single or split-K).
            gq, gs = D.linear_quantized(xq, dw, x_scale=sx, bias=bias_arg, activation=act_arg)
            gq_x, gs_x = D.linear_quantized(x, dw, bias=bias_arg, activation=act_arg)
            assert _bytes_equal(gq, gq_x) and _bytes_equal(gs, gs_x), f"lq bf16x != 2b {tag} M={M} N={N} K={K}"
            # Verify padded scale rows are zero
            m_pad = (M + 3) & ~3
            if m_pad > M:
                assert bool((gs[M:, :] == 0).all()), f"lq padded rows non-zero M={M}"
            if M > 64:
                y_raw = ops.linear_mxfp8_raw(xq, dw.weight, sx, dw.scale, bias_arg, None, act_code)
                wq_ref, ws_ref = D.quantize_activation(y_raw)
                assert _bytes_equal(gq, wq_ref), f"lq codes != quantize(linear) {tag} M={M} N={N} K={K}"
                assert _bytes_equal(gs, ws_ref), f"lq scales != quantize(linear) {tag} M={M} N={N} K={K}"
            res[f"lq_{tag}_{M}_{N}_{K}_q"] = gq.view(torch.uint8).cpu()
            res[f"lq_{tag}_{M}_{N}_{K}_s"] = gs.t().contiguous().cpu()

    # 4. Block-FP8 1x128 (linear_fp8 + linear_qx), including K % 512 != 0
    for M, N, K in ((8, 256, 384), (64, 2048, 768), (128, 384, 1280), (256, 2048, 2048)):
        g = torch.Generator(device=dev)
        g.manual_seed(M * 17 + N * 3 + K)
        x = (torch.randn((M, K), generator=g, device=dev) * 0.1).bfloat16()
        w = (torch.randn((N, K), generator=g, device=dev) / (K ** 0.5)).bfloat16()

        xq, sx = C.quantize_1x128_fp8(x, use_ue8m0=True)
        wq, sw = C.quantize_128x128_fp8(w, use_ue8m0=True)
        y_f32 = C.linear_fp8(xq, wq, sx, sw)

        sx_p = C.repack_fp8_act_scales(sx)
        sw_p = C.repack_fp8_wgt_scales(sw)
        y_packed = C.linear_fp8(xq, wq, sx_p, sw_p)
        assert _bytes_equal(y_f32, y_packed), f"linear_fp8 f32 vs packed mismatch M={M} N={N} K={K}"

        y_qx = C.linear_qx(x, wq, sw)
        assert _bytes_equal(y_f32, y_qx), f"linear_qx != quantize + linear_fp8 M={M} N={N} K={K}"

        c = _cos(y_f32, F.linear(x, w))
        assert c >= 0.985, f"linear_fp8 cos={c:.6f} M={M} N={N} K={K}"
        res[f"bsfp8_{M}_{N}_{K}"] = y_f32.cpu()

    # Verify sm_120 block-FP8 epilogue refusal (NotImplementedError)
    x_e = torch.randn(16, 256, device=dev, dtype=torch.bfloat16)
    w_e = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    xq_e, sx_e = C.quantize_1x128_fp8_packed(x_e)
    wq_e, sw_e = C.quantize_128x128_fp8(w_e, use_ue8m0=True)
    sw_ep = C.repack_fp8_wgt_scales(sw_e)
    b_e = torch.zeros(256, device=dev, dtype=torch.bfloat16)
    for fn in (
        lambda: ops.linear_fp8(xq_e, wq_e, sx_e, sw_ep, b_e, None, 0),
        lambda: ops.linear_qx(x_e, wq_e, sw_e, b_e, None, 0),
        lambda: ops.linear_fp8(xq_e, wq_e, sx_e, sw_ep, None, None, 1),
        lambda: ops.linear_qx(x_e, wq_e, sw_e, None, None, 1),
    ):
        raised = False
        try:
            fn()
        except NotImplementedError as exc:
            assert "sm_120" in str(exc), str(exc)
            raised = True
        assert raised, "sm_120 block-FP8 epilogue must raise NotImplementedError"

    # 5. BF16 dense GEMM (linear_bf16), including non-128-multiple K (16B row-aligned for 0.3.0 TMA)
    for M, N, K in ((16, 256, 384), (64, 320, 784), (128, 2048, 2048), (512, 4096, 4096)):
        g = torch.Generator(device=dev)
        g.manual_seed(M * 13 + N * 5 + K)
        x = (torch.randn((M, K), generator=g, device=dev) * 0.1).bfloat16()
        w = (torch.randn((N, K), generator=g, device=dev) / (K ** 0.5)).bfloat16()
        y_bf = C.linear_bf16(x, w)
        ref_bf = F.linear(x, w)
        c = _cos(y_bf, ref_bf)
        assert c >= 0.999, f"linear_bf16 cos={c:.6f} M={M} N={N} K={K}"
        res[f"bf16_{M}_{N}_{K}"] = y_bf.cpu()

    # v2 also handles 4-byte-aligned non-16B K (0.3.0 TMA asserts K*2 % 16 == 0)
    if not is_ref:
        x_odd = (torch.randn((64, 778), device=dev) * 0.1).bfloat16()
        w_odd = (torch.randn((320, 778), device=dev) / (778 ** 0.5)).bfloat16()
        assert _cos(C.linear_bf16(x_odd, w_odd), F.linear(x_odd, w_odd)) >= 0.9999

    # Check M == 0 across all 6 raw ops (v2 guards M == 0 cleanly before kernel launch)
    if not is_ref:
        dw0 = D.prepare_weight(torch.randn(256, 256, device=dev, dtype=torch.bfloat16), format="mxfp8")
        x0 = torch.empty((0, 256), dtype=torch.bfloat16, device=dev)
        xq0, sx0 = D.quantize_activation(x0)
        assert tuple(ops.linear_mxfp8_raw(xq0, dw0.weight, sx0, dw0.scale).shape) == (0, 256)
        assert tuple(ops.linear_mxfp8_bf16x(x0, dw0.weight, dw0.scale).shape) == (0, 256)
        q0, s0 = ops.linear_mxfp8_quantized_raw(xq0, dw0.weight, sx0, dw0.scale)
        assert tuple(q0.shape) == (0, 256) and tuple(s0.shape) == (0, 2)
        assert tuple(ops.linear_bf16(x0, torch.empty((256, 256), dtype=torch.bfloat16, device=dev)).shape) == (0, 256)

    timings: dict[str, dict[str, float]] = {}
    if bench:
        def _bench_graph(name: str, fn, flops: float, nbytes: float, reps: int = 20):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(reps):
                    fn()
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(10):
                g.replay()
            e_ev.record()
            torch.cuda.synchronize()
            us = s_ev.elapsed_time(e_ev) * 1000.0 / (10.0 * reps)
            timings[name] = {
                "graph_us": round(us, 2),
                "tflops": round(flops / (us * 1e6), 1),
                "gbps": round(nbytes / (us * 1e6), 1),
            }

        # Decode small-M bandwidth benchmarks (G2 bf16x and G1 prequant)
        for M, N, K in ((1, 2560, 4096), (1, 6144, 2560), (4, 2560, 9728), (16, 2560, 4096)):
            x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
            w = torch.randn((N, K), device=dev, dtype=torch.bfloat16)
            dw = D.prepare_weight(w, format="mxfp8")
            xq, sx = D.quantize_activation(x)
            flops = 2.0 * M * N * K
            nbytes = float(N * K + N * (K // 32) + M * K * 2 + M * N * 2)
            _bench_graph(f"decode_bf16x_{M}x{N}x{K}", lambda: D.linear(x, dw), flops, nbytes)
            _bench_graph(f"decode_2b_{M}x{N}x{K}", lambda: D.linear(xq, dw, x_scale=sx), flops, nbytes)

        # Prefill compute benchmarks
        for M, N, K in ((1024, 4096, 4096), (2048, 6144, 2560), (4096, 4096, 4096)):
            x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
            w = torch.randn((N, K), device=dev, dtype=torch.bfloat16)
            dw = D.prepare_weight(w, format="mxfp8")
            xq, sx = D.quantize_activation(x)
            flops = 2.0 * M * N * K
            nbytes = float(M * K + N * K + M * N * 2)
            _bench_graph(f"prefill_mxfp8_{M}x{N}x{K}", lambda: D.linear(xq, dw, x_scale=sx), flops, nbytes)
            _bench_graph(f"prefill_quant_{M}x{N}x{K}", lambda: D.linear_quantized(xq, dw, x_scale=sx), flops, nbytes)

    torch.save({"tensors": res, "timings": timings}, out_path)


def _check_direct_cudagraph_and_multigpu() -> None:
    """Fresh child process: capture EVERY dense op on the VERY FIRST call (zero eager warmup),
    plus verify 2-GPU isolation if >= 2 GPUs are visible."""
    code = r"""
import sys, torch
import fish_scales_ops as fso
assert 'cutlass' not in sys.modules, 'cutlass leaked into runtime'

dev = torch.device('cuda:0')
x = (torch.randn(16, 2048, device=dev) * 0.1).bfloat16()
x_big = (torch.randn(128, 2048, device=dev) * 0.1).bfloat16()
w = (torch.randn(2560, 2048, device=dev) / (2048 ** 0.5)).bfloat16()
bias = torch.randn(2560, device=dev, dtype=torch.bfloat16)
res = torch.randn(16, 2560, device=dev, dtype=torch.bfloat16)
res_big = torch.randn(128, 2560, device=dev, dtype=torch.bfloat16)
dw = fso.dense.prepare_weight(w, format='mxfp8')
xq, sx = fso.dense.quantize_activation(x)
xq_big, sx_big = fso.dense.quantize_activation(x_big)
xq_b, sx_b = fso.compat.quantize_1x128_fp8_packed(x)
wq_b, sw_b = fso.compat.quantize_128x128_fp8(w, use_ue8m0=True)
sw_bp = fso.compat.repack_fp8_wgt_scales(sw_b)

# Direct FIRST-CALL CUDA Graph capture with ZERO prior dense GEMM warmup!
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(device=dev)
s.wait_stream(torch.cuda.current_stream(dev))
with torch.cuda.stream(s):
    with torch.cuda.graph(g):
        y_bf16x = fso.dense.linear(x, dw, bias=bias, residual=res, activation='gelu_erf')
        y_2b = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, activation='gelu_erf')
        y_big = fso.dense.linear(xq_big, dw, x_scale=sx_big, bias=bias, residual=res_big, activation='gelu_erf')
        lq_q, lq_s = fso.dense.linear_quantized(xq_big, dw, x_scale=sx_big, bias=bias, activation='gelu_erf')
        y_fp8 = fso.compat.linear_fp8(xq_b, wq_b, sx_b, sw_bp)
        y_qx = fso.compat.linear_qx(x, wq_b, sw_b)
        y_bf16 = fso.compat.linear_bf16(x, w)
torch.cuda.current_stream(dev).wait_stream(s)
for t in (y_bf16x, y_2b, y_big, y_fp8, y_qx, y_bf16):
    t.fill_(float('nan'))
g.replay()
torch.cuda.synchronize()

assert torch.equal(y_bf16x, fso.dense.linear(x, dw, bias=bias, residual=res, activation='gelu_erf'))
assert torch.equal(y_2b, fso.dense.linear(xq, dw, x_scale=sx, bias=bias, activation='gelu_erf'))
assert torch.equal(y_big, fso.dense.linear(xq_big, dw, x_scale=sx_big, bias=bias, residual=res_big, activation='gelu_erf'))
rq, rs = fso.dense.linear_quantized(xq_big, dw, x_scale=sx_big, bias=bias, activation='gelu_erf')
assert torch.equal(lq_q.view(torch.uint8), rq.view(torch.uint8)) and torch.equal(lq_s, rs)
assert torch.equal(y_fp8, fso.compat.linear_fp8(xq_b, wq_b, sx_b, sw_bp))
assert torch.equal(y_qx, fso.compat.linear_qx(x, wq_b, sw_b))
assert torch.equal(y_bf16, fso.compat.linear_bf16(x, w))
assert 'cutlass' not in sys.modules, 'cutlass leaked during capture!'
print('DIRECT_CUDAGRAPH_ALL_6_DENSE_OPS_OK')

if torch.cuda.device_count() >= 2:
    # Keep active device == cuda:0 while running eager AND CUDA-Graph capture on cuda:1
    # (exercises Reviewer [C2] device_guard around every TVM-FFI kernel launch).
    torch.cuda.set_device(0)
    x0 = (torch.randn(16, 1024, device='cuda:0') * 0.1).bfloat16()
    w0 = (torch.randn(1024, 1024, device='cuda:0') / 32.0).bfloat16()
    x1, w1 = x0.to('cuda:1'), w0.to('cuda:1')
    dw0 = fso.dense.prepare_weight(w0, format='mxfp8')
    dw1 = fso.dense.prepare_weight(w1, format='mxfp8')
    y0 = fso.dense.linear(x0, dw0)
    y1 = fso.dense.linear(x1, dw1)
    assert y0.device.index == 0 and y1.device.index == 1
    assert torch.equal(y0.cpu(), y1.cpu())
    # Also capture a CUDA graph on cuda:1 (after eager warmup populated cuda:1's allocator pool)
    with torch.cuda.device(1):
        g1 = torch.cuda.CUDAGraph()
        s1 = torch.cuda.Stream(device='cuda:1')
        s1.wait_stream(torch.cuda.current_stream('cuda:1'))
        with torch.cuda.stream(s1):
            _ = fso.dense.linear(x1, dw1)
        torch.cuda.current_stream('cuda:1').wait_stream(s1)
        torch.cuda.synchronize('cuda:1')
        with torch.cuda.graph(g1, stream=s1):
            y1_g = fso.dense.linear(x1, dw1)
        y1_g.fill_(float('nan'))
        g1.replay()
        torch.cuda.synchronize('cuda:1')
    assert torch.equal(y0.cpu(), y1_g.cpu())
    print('MULTIGPU_2CARDS_DENSE_OK')
else:
    print('MULTIGPU_SKIP_1CARD')
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"direct cudagraph / multigpu child failed:\n{r.stdout}\n{r.stderr}"
    print(r.stdout.strip())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-out", default="")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--is-ref", action="store_true")
    ap.add_argument("--ref-python", default="/home/aniya/fso-030-kit/python")
    args = ap.parse_args()

    if args.worker_out:
        _run_suite_and_save(args.worker_out, bench=args.bench, is_ref=args.is_ref)
        return 0

    with tempfile.TemporaryDirectory() as td:
        v2_pt = os.path.join(td, "v2.pt")
        ref_pt = os.path.join(td, "ref.pt")

        r_v2 = subprocess.run(
            [sys.executable, __file__, "--worker-out", v2_pt, "--bench"],
            env=dict(os.environ), capture_output=True, text=True,
        )
        if r_v2.returncode != 0:
            print("V2 WORKER FAILED:\n", r_v2.stdout, r_v2.stderr)
            return 1

        d_v2 = torch.load(v2_pt, weights_only=False)
        t_v2 = d_v2["tensors"]

        if args.ref_python and os.path.exists(args.ref_python):
            env_ref = dict(os.environ)
            env_ref["PYTHONPATH"] = args.ref_python
            r_ref = subprocess.run(
                [sys.executable, __file__, "--worker-out", ref_pt, "--bench", "--is-ref"],
                env=env_ref, capture_output=True, text=True,
            )
            if r_ref.returncode != 0:
                print("REF 0.3.0 WORKER FAILED:\n", r_ref.stdout, r_ref.stderr)
                return 1
            d_ref = torch.load(ref_pt, weights_only=False)
            t_ref = d_ref["tensors"]

            failures = []
            for k in sorted(t_v2.keys()):
                a, b = t_v2[k], t_ref[k]
                if k.startswith("epi_"):
                    # Exact integer construction must be bit-for-bit identical between v2 and 0.3.0!
                    ok = torch.equal(a.view(torch.int16), b.view(torch.int16))
                    if not ok:
                        failures.append(f"{k}: exact epilogue differs from 0.3.0")
                    else:
                        print(f"  BIT-EXACT OK  {k:36s}")
                elif k.startswith("mxfp8_") or k.startswith("bsfp8_") or k.startswith("bf16_"):
                    c = _cos(a, b)
                    if c < 0.999:
                        failures.append(f"{k}: cos vs 0.3.0 = {c:.6f} < 0.999")
                    else:
                        print(f"  PARITY OK     {k:36s} cos={c:.6f}")

            print("\n== Performance comparison (v2 vs 0.3.0 on RTX 5090, CUDA Graph) ==")
            for name in sorted(d_v2["timings"]):
                tv = d_v2["timings"][name]
                tr = d_ref["timings"].get(name, {})
                ratio = tr.get("graph_us", 0.0) / tv["graph_us"] if tv["graph_us"] > 0 else 0.0
                print(
                    f"  {name:34s}  v2={tv['graph_us']:7.2f}us ({tv['tflops']:6.1f} TF, {tv['gbps']:6.1f} GB/s)  "
                    f"0.3.0={tr.get('graph_us', 0.0):7.2f}us ({tr.get('tflops', 0.0):6.1f} TF)  [{ratio:.2f}x]"
                )
            if failures:
                print("\nFAILURES:")
                for f in failures:
                    print("  -", f)
                return 1
        else:
            print(f"V2 standalone suite passed ({len(t_v2)} tensors verified; no --ref-python found).")

        print("\n== Direct first-call CUDA Graph & 2-GPU isolation ==")
        _check_direct_cudagraph_and_multigpu()
        print("\nPHASE 3 DENSE PARITY: ALL PASS")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
