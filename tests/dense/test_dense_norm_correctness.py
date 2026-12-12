"""S1-D: split-K projection + fused [residual +=] RMSNorm [+ BF16] + 1x32 MXFP8 (sm_120), the keel norm epilogue.

Spec: ~/fso-work/opt/specs/S1-fused-norm-epilogue.md (sections 3, 3.4, 4, 6.2). The fused route must be bit-identical
to the unfused composite fso.dense.linear (V2 GEMM, bf16 y) -> keel's rmsnorm_quantize_kernel, emulated here by
tests.utils.refs.ref_rmsnorm_keel_tree, and the 1x32 quantizer applied to the bf16 normalized row
(fso.dense.quantize_activation, the same bits as keel's quantizer).
"""
from __future__ import annotations

import pytest
import torch

import fish_scales_ops as fso
from fish_scales_ops._core.routing import select_dense_family
from fish_scales_ops._ops import dense as dense_ops
from fish_scales_ops._ops.dense import DenseBase
from fish_scales_ops._ops.dense.sm120 import select_dense_norm_route_sm120
from tests.utils.refs import ref_rmsnorm_keel_tree

EPS = 1e-6
SHAPES = [(2560, 4096), (2560, 9216), (2048, 4096)]
MS = [1, 8, 16, 17, 18, 19, 20, 30, 32, 33, 34, 63, 64, 65, 66, 128, 255, 256, 257]  # 18 30 34 66: M = 2 (mod 4)


def _ctx():
    return DenseBase.for_device(torch.device("cuda:0"), "test").ctx


def _span(t: torch.Tensor) -> torch.Tensor:
    if t.numel() == 0:
        return t.reshape(0)
    n = 1 + sum((int(s) - 1) * int(st) for s, st in zip(t.shape, t.stride()))
    return t.as_strided((n,), (1,))


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8).reshape(-1)


def _same_bits_or_both_nan(a: torch.Tensor, b: torch.Tensor) -> bool:
    """bf16 tensors: identical bits, except that a NaN may carry another payload than the reference's NaN."""
    if a.shape != b.shape:
        return False
    nan = torch.isnan(a.float()) & torch.isnan(b.float())
    same = a.view(torch.int16) == b.view(torch.int16)
    return bool((same | nan).all())


def _run(x, dw, N, K, M, res, nw, is_offset, write_bf16, bf16x=False):
    dev = x.device
    m_pad = (M + 3) & ~3
    out_bf16 = torch.empty((M, N), dtype=torch.bfloat16, device=dev) if write_bf16 else None
    out_xq = torch.empty((M, N), dtype=torch.uint8, device=dev)
    out_sx = torch.full(((N // 128) * m_pad,), -1, dtype=torch.int32, device=dev)
    if bf16x:
        fused = dense_ops.linear_mxfp8_bf16x_rmsnorm(x, dw.weight, dw.scale, res, nw, EPS, is_offset, out_bf16, out_xq,
                                                    out_sx)
    else:
        xq, sx = fso.dense.quantize_activation(x)
        fused = dense_ops.linear_mxfp8_rmsnorm_raw(xq, dw.weight, sx, dw.scale, res, nw, EPS, is_offset, out_bf16,
                                                  out_xq, out_sx)
    return fused, out_bf16, out_xq, out_sx


def _reference(x, dw, res0, nw, is_offset, M, N):
    xq, sx = fso.dense.quantize_activation(x)
    y = fso.dense.linear(xq, dw, x_scale=sx)
    s, out = ref_rmsnorm_keel_tree(y, res0, nw, EPS, bool(is_offset))
    rq, rsx = fso.dense.quantize_activation(out)
    return y, s, out, rq, rsx


def _check(case, M, N, res, out_bf16, out_xq, out_sx, s, out, rq, rsx, write_bf16):
    m_pad = (M + 3) & ~3
    assert _same_bits_or_both_nan(res, s), f"{case}: residual differs from RN_bf16(y + r)"
    if write_bf16:
        assert _same_bits_or_both_nan(out_bf16, out), f"{case}: normalized bf16 row differs from the keel tree"
    assert torch.equal(_bits(out_xq), _bits(rq.view(torch.uint8))), f"{case}: xq differs"
    ref_words = _span(rsx).reshape(-1)
    assert ref_words.numel() == (N // 128) * m_pad, f"{case}: unexpected reference scale span {ref_words.numel()}"
    assert torch.equal(out_sx[: ref_words.numel()], ref_words.view(torch.int32)), f"{case}: sx words differ"


@pytest.mark.sm120
@pytest.mark.parametrize("N,K", SHAPES)
@pytest.mark.parametrize("M", MS)
@pytest.mark.parametrize("is_offset", [1, 0])
@pytest.mark.parametrize("write_bf16", [0, 1])
@pytest.mark.parametrize("bf16x", [False, True])
def test_linear_rmsnorm_bit_exact_vs_keel_tree(N, K, M, is_offset, write_bf16, bf16x) -> None:
    torch.manual_seed(1000 + 7 * M + N + K + is_offset)
    dev = torch.device("cuda:0")
    w = (torch.randn((N, K), device=dev) * 0.05).to(torch.bfloat16)
    dw = fso.dense.prepare_weight(w, format="mxfp8")
    x = torch.randn((M, K), device=dev).to(torch.bfloat16)
    res0 = (torch.randn((M, N), device=dev) * 2.0).to(torch.bfloat16)
    nw = (torch.randn((N,), device=dev) * 0.1 + (0.0 if is_offset else 1.0)).to(torch.bfloat16)
    res = res0.clone()
    fused, out_bf16, out_xq, out_sx = _run(x, dw, N, K, M, res, nw, is_offset, write_bf16, bf16x)
    expect = select_dense_norm_route_sm120(M, N, K, True, True, _ctx())
    if bf16x and select_dense_family(M, N, K, bf16x=True, quantized=False, ctx=_ctx()) == "sm120.smallm":
        expect = False
    assert fused == expect, f"route: fused={fused} expected={expect}"
    if not fused:
        assert torch.equal(res, res0), "an untaken route must not touch the residual"
        return
    torch.cuda.synchronize()
    _, s, out, rq, rsx = _reference(x, dw, res0, nw, is_offset, M, N)
    _check(f"N={N} K={K} M={M} off={is_offset} bf16={write_bf16} bf16x={bf16x}", M, N, res, out_bf16, out_xq, out_sx,
           s, out, rq, rsx, write_bf16)


@pytest.mark.sm120
@pytest.mark.parametrize("M", [17, 32, 64, 256])
def test_linear_rmsnorm_error_bound_fp64(M) -> None:
    """Spec 6.2 item 3 (r3 bounds): the normalized outputs against a float64 RMSNorm of the same y and r."""
    N, K = 2560, 9216
    torch.manual_seed(77 + M)
    dev = torch.device("cuda:0")
    dw = fso.dense.prepare_weight((torch.randn((N, K), device=dev) * 0.05).to(torch.bfloat16), format="mxfp8")
    x = torch.randn((M, K), device=dev).to(torch.bfloat16)
    res0 = (torch.randn((M, N), device=dev) * 2.0).to(torch.bfloat16)
    nw = (torch.randn((N,), device=dev) * 0.1).to(torch.bfloat16)
    res = res0.clone()
    fused, out_bf16, out_xq, out_sx = _run(x, dw, N, K, M, res, nw, 1, 1)
    assert fused
    xq, sx = fso.dense.quantize_activation(x)
    y = fso.dense.linear(xq, dw, x_scale=sx)
    s64 = y.double() + res0.double()
    out64 = s64 / torch.sqrt((s64 * s64).mean(dim=1, keepdim=True) + EPS) * (1.0 + nw.double())
    err = (out_bf16.double() - out64).abs()
    # bf16 keeps 8 significant bits (unit roundoff 2^-8): s rounding + its effect on the mean + output rounding.
    bound = 3.0 * 2.0 ** -8 * out64.abs() + 2.0 ** -133
    assert bool((err <= bound).all()), f"bf16 bound violated: max excess {float((err - bound).max())}"
    # FP8: dequantize with the UE8M0 scales (M-fastest words [N/128][m_pad], byte j = 32-col block 4*kp + j).
    m_pad = (M + 3) & ~3
    words = out_sx[: (N // 128) * m_pad].reshape(N // 128, m_pad)[:, :M].t().contiguous()  # [M, N/128]
    sb = words.view(torch.uint8).reshape(M, N // 32).to(torch.int64)
    scale = torch.ldexp(torch.ones_like(sb, dtype=torch.float64), sb - 127)
    deq = (out_xq.view(torch.float8_e4m3fn).double().reshape(M, N // 32, 32) * scale.unsqueeze(-1)).reshape(M, N)
    qerr = (deq - out64).abs()
    qbound = (2.0 ** -4 + 3.0 * 2.0 ** -8) * out64.abs() + 2.0 ** -10 * scale.repeat_interleave(32, dim=1)
    assert bool((qerr <= qbound).all()), f"fp8 bound violated: max excess {float((qerr - qbound).max())}"


@pytest.mark.sm120
def test_linear_rmsnorm_special_values() -> None:
    """NaN / +-Inf / all-zero / tiny (subnormal squares) rows: W = 0 makes y = +0, so s = r exactly."""
    # K=9216 takes the split-K norm route at M=32 (matching the sibling fp64/CUDA-graph tests; K=4096 M<=64 uses single-launch 32x64).
    N, K, M = 2560, 9216, 32
    dev = torch.device("cuda:0")
    dw = fso.dense.prepare_weight(torch.zeros((N, K), dtype=torch.bfloat16, device=dev), format="mxfp8")
    x = torch.randn((M, K), device=dev).to(torch.bfloat16)
    torch.manual_seed(5)
    res0 = torch.randn((M, N), device=dev).to(torch.bfloat16)
    res0[0, 7] = float("nan")
    res0[1, 100] = float("inf")
    res0[2, 2559] = float("-inf")
    res0[3].zero_()
    for i, mag in enumerate((1e-30, 1e-25, 1e-21, 1e-19, 1e-17)):
        res0[4 + i] = (torch.randn((N,), device=dev) * mag).to(torch.bfloat16)
    res0[9, 0:32] = 448.0 * 64
    nw = (torch.randn((N,), device=dev) * 0.1).to(torch.bfloat16)
    for is_offset in (1, 0):
        res = res0.clone()
        fused, out_bf16, out_xq, out_sx = _run(x, dw, N, K, M, res, nw, is_offset, 1)
        assert fused
        _, s, out, rq, rsx = _reference(x, dw, res0, nw, is_offset, M, N)
        _check(f"special off={is_offset}", M, N, res, out_bf16, out_xq, out_sx, s, out, rq, rsx, 1)


@pytest.mark.sm120
def test_linear_rmsnorm_cuda_graph_replay() -> None:
    """Captured fused route: three replays give the same bits (residual restored before each replay)."""
    N, K, M = 2560, 9216, 32
    dev = torch.device("cuda:0")
    torch.manual_seed(9)
    dw = fso.dense.prepare_weight((torch.randn((N, K), device=dev) * 0.05).to(torch.bfloat16), format="mxfp8")
    x = torch.randn((M, K), device=dev).to(torch.bfloat16)
    xq, sx = fso.dense.quantize_activation(x)
    res0 = torch.randn((M, N), device=dev).to(torch.bfloat16)
    nw = (torch.randn((N,), device=dev) * 0.1).to(torch.bfloat16)
    res = res0.clone()
    m_pad = (M + 3) & ~3
    out_bf16 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    out_xq = torch.empty((M, N), dtype=torch.uint8, device=dev)
    out_sx = torch.empty(((N // 128) * m_pad,), dtype=torch.int32, device=dev)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        assert dense_ops.linear_mxfp8_rmsnorm_raw(xq, dw.weight, sx, dw.scale, res, nw, EPS, 1, out_bf16, out_xq, out_sx)
        res.copy_(res0)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            dense_ops.linear_mxfp8_rmsnorm_raw(xq, dw.weight, sx, dw.scale, res, nw, EPS, 1, out_bf16, out_xq, out_sx)
    outs = []
    for _ in range(3):
        res.copy_(res0)
        g.replay()
        torch.cuda.synchronize()
        outs.append((res.clone(), out_bf16.clone(), out_xq.clone(), out_sx.clone()))
    for o in outs[1:]:
        for a, b in zip(outs[0], o):
            assert torch.equal(_bits(a), _bits(b))
    _, s_ref, out_ref, rq, rsx = _reference(x, dw, res0, nw, 1, M, N)
    _check("graph", M, N, outs[0][0], outs[0][1], outs[0][2], outs[0][3], s_ref, out_ref, rq, rsx, 1)
