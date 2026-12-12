"""Exact Hopper BSFP8 split-K checks for tile tails and recycled pipeline stages."""
from __future__ import annotations

import pytest
import torch

import fish_scales_ops as fso


@pytest.mark.sm90
@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 2048, 512),       # one row and two K blocks per split
        (2, 2048, 512),
        (4, 2056, 512),
        (8, 2048, 512),
        (16, 2048, 512),
        (11, 2568, 384),      # a one-block rank when forcing split-K
        (13, 2056, 512),      # half a 16-column output strip at the boundary
        (24, 2560, 512),
        (29, 2568, 512),
        (40, 2560, 512),
        (47, 2568, 512),
        (56, 2560, 512),
        (64, 2560, 512),
        (29, 2568, 4096),
        (40, 2568, 4096),
        (47, 2568, 4096),
        (56, 2568, 4096),
        (64, 3976, 9728),
        (32, 2560, 9728),     # long K, many ring wraps
        (17, 2056, 640),      # unequal K slices
        (24, 2248, 2048),     # stage ring filled exactly once
        (22, 2568, 2176),     # only one rank wraps
        (48, 3976, 4352),     # multiple complete turns and a partial turn
        (64, 2048, 4096),     # two token halves
        (57, 2048, 4096),     # partial second warp-group
        (73, 2048, 4096),     # 40-row strips
        (96, 2048, 4096),     # activation scales staged by TMA
        (91, 2440, 6656),     # uneven rank split and TMA ring reuse
        (103, 2184, 4096),    # 56-row strips
    ],
)
def test_splitk_strips_and_reuse(m: int, n: int, k: int) -> None:
    """Small integers and dyadic scales make the exact sum independent of grouping."""
    rng = torch.Generator(device="cuda").manual_seed(m * 97 + n + k)

    def integers(*shape):
        return torch.randint(-3, 4, shape, generator=rng, device="cuda").float()

    def scales(*shape):
        return torch.exp2(torch.randint(-2, 2, shape, generator=rng, device="cuda").float())

    kb, pad = k // 128, (m + 3) & ~3
    x = integers(m, k)
    w = integers(n, k)
    xq = x.to(torch.float8_e4m3fn)
    wq = w.to(torch.float8_e4m3fn)
    sx = scales(kb, pad)
    sw = scales((n + 127) // 128, kb)
    bias = integers(n).bfloat16()
    residual = integers(m, n).bfloat16()
    # Every product is a multiple of 1/16, including the bias and residual.
    # The worst possible scaled absolute sum is below 2**24 in these units.
    a = x.reshape(m, kb, 128) * sx[:, :m].t().unsqueeze(-1)
    b = w.reshape(n, kb, 128) * sw.repeat_interleave(128, 0)[:n].unsqueeze(-1)
    reference = a.reshape(m, k).double() @ b.reshape(n, k).double().t()
    plain = fso.compat.linear_fp8(xq, wq, sx.view(pad, kb), sw)
    torch.testing.assert_close(plain, reference.bfloat16(), rtol=0, atol=0)

    def fused():
        return fso.compat.linear_fp8(xq, wq, sx.t(), sw, bias=bias, residual=residual)

    expected = (reference + bias + residual).bfloat16()
    torch.testing.assert_close(fused(), expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused()
    graph.replay()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    xq.copy_(-x)
    graph.replay()
    torch.testing.assert_close(out, (-reference + bias + residual).bfloat16(), rtol=0, atol=0)


@pytest.mark.sm90
def test_splitk_pair_rounding_and_scale_updates() -> None:
    """Two independently rounded FP32 partial sums must survive graph replay."""
    from fish_scales_ops._core.device_ctx import get_device_ctx
    from fish_scales_ops._ops.dense.sm90 import plan_sm90_dense

    m, n, k = 21, 2056, 512
    x = torch.ones((m, k), device="cuda").to(torch.float8_e4m3fn)
    plan = plan_sm90_dense(m, n, k, ctx=get_device_ctx(x.device))
    if plan.split_k != 2:
        pytest.skip("This device or configuration does not use two K splits")
    w = torch.ones((n, k), device="cuda")
    w[:, 256:384].neg_()
    w = w.to(torch.float8_e4m3fn)
    # The tiny second and fourth terms round away inside the two partials.
    # Serial accumulation would leave a nonzero result after cancellation.
    a = torch.tensor([2**24, 0.1, 2**24, 0.3], device="cuda")[:, None].repeat(1, 24)
    b = torch.ones(((n + 127) // 128, 4), device="cuda")
    sx, sw = a.clone(), b.clone()
    fso.compat.linear_fp8(x, w, sx.t(), sw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sx.copy_(a)
        sw.copy_(b)
        out = fso.compat.linear_fp8(x, w, sx.t(), sw)
    graph.replay()
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)
    a[1].fill_(2.5)
    b[:, 3].fill_(10.0)
    graph.replay()
    # At +2**24 the increment rounds to 2, at -2**24 it rounds to 3.
    torch.testing.assert_close(out, torch.full_like(out, 128 * 5), rtol=0, atol=0)
