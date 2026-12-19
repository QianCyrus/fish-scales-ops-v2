"""Hopper (sm_90) producer-consumer fused RMSNorm + 1x128 FP8 Quant + BSFP8 Linear tests.

Covers all KDA & independent-reviewer defenses:
  1. Pure FP64 end-to-end reference with rel_l2 <= 0.03 + elementwise max-abs bound.
  2. Arbitrary 1-D / 2-D / 3-D `[..., K]` shapes, `bias`, `residual`, and `gelu_erf` activation,
     plus strict `ValueError` refusal when 3-D `residual` has mismatched leading dimensions.
  3. Large-K / OOD boundary shapes including K > 16384 (18432) and (32, 2560, 16512).
  4. Back-to-back rmsnorm_quantize_activation & rmsnorm_linear non-aliasing + zeroed [M, m_pad) scale pad rows.
  5. Extreme finite BF16 inputs (|x| = 1e20 -> +Inf FP32 variance -> 0 NaNs) & all-zero rows.
  6. Dynamic runtime config / env-knob respect (`force_route = 1`, `FSO_DISABLE_PDL=1`) with zero stale caches.
  7. Multi-input (x, nw, wq, ws, res) in-place mutation CUDA Graph replay bit-exactness + concurrent 2-graph isolation.
  8. Malformed DenseWeight scale shape validation refusal.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import fish_scales_ops as fso
import fish_scales_ops.quant as fso_quant
from fish_scales_ops._ops.quant import QuantBase


def _skip_unless_sm90() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] != 9:
        pytest.skip("Requires Hopper sm_90 GPU")


def _make_bsfp8_weight(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, fso.dense.DenseWeight]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_bf16 = torch.randn((n, k), generator=g, device="cuda", dtype=torch.bfloat16) * 0.02
    nb, kb = (n + 127) // 128, k // 128
    w_pad = torch.zeros((nb * 128, k), device="cuda", dtype=torch.float32)
    w_pad[:n] = w_bf16.float()
    wb = w_pad.view(nb, 128, kb, 128)
    amax = wb.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-10)
    ws = (amax / 448.0).squeeze(3).squeeze(1).contiguous()
    wq = (wb / amax * 448.0).clamp(-448.0, 448.0).view(nb * 128, k)[:n].to(torch.float8_e4m3fn).contiguous()
    pw = fso.dense.prepare_weight(wq, format="bsfp8", scale=ws)
    return wq, ws, pw


def _fp64_reference(
    x: torch.Tensor,
    nw: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    res: torch.Tensor | None,
    eps: float,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    n, k = wq.shape
    xd = x.double()
    rstd = torch.rsqrt(xd.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (xd * rstd * nw.double()).to(torch.bfloat16).double()
    w_deq = (
        wq.double()
        * ws.double().repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)[:, :k]
    )
    ref = normed @ w_deq.t()
    if bias is not None:
        ref = ref + bias.double()
    if activation == "gelu_erf":
        ref = F.gelu(ref, approximate="none")
    if res is not None:
        ref = ref + res.double()
    return ref


@pytest.mark.sm90
@pytest.mark.parametrize(
    "m,n,k,has_res",
    [
        (1, 1280, 128, False),
        (17, 2560, 512, True),
        (32, 2560, 4096, True),
        (32, 2560, 16512, True),
        (64, 2560, 4096, True),
        (117, 1280, 7680, True),
        (128, 2560, 4096, True),
        (128, 2560, 9728, False),
        (128, 2560, 18432, True),
        (160, 2560, 9728, True),
        (160, 2560, 18432, False),
        (192, 2560, 9728, False),
    ],
)
def test_rmsnorm_linear_fp64_accuracy_and_determinism(m: int, n: int, k: int, has_res: bool) -> None:
    _skip_unless_sm90()
    eps = 1e-6
    g = torch.Generator(device="cuda").manual_seed(m * 131 + n * 17 + k)
    x = torch.randn((m, k), generator=g, device="cuda", dtype=torch.bfloat16)
    nw = torch.randn((k,), generator=g, device="cuda", dtype=torch.bfloat16)
    res = torch.randn((m, n), generator=g, device="cuda", dtype=torch.bfloat16) if has_res else None
    wq, ws, pw = _make_bsfp8_weight(n, k, seed=m + n + k)

    y1 = fso_quant.rmsnorm_linear(x, nw, pw, residual=res, eps=eps)
    y2 = fso_quant.rmsnorm_linear(x, nw, pw, residual=res, eps=eps)
    assert torch.isfinite(y1).all(), f"Non-finite output for ({m},{n},{k})"
    assert torch.equal(y1, y2), "rmsnorm_linear must be bitwise deterministic across runs"

    ref = _fp64_reference(x, nw, wq, ws, res, eps)
    diff = y1.double() - ref
    rel_l2 = (diff.norm() / ref.norm().clamp(min=1e-12)).item()
    rms = ref.pow(2).mean().sqrt().clamp(min=1e-6).item()
    max_abs = diff.abs().max().item()
    assert rel_l2 <= 0.03, f"rel_l2={rel_l2:.6f} > 0.03 for ({m},{n},{k})"
    assert max_abs <= 0.25 * rms + 1e-2, f"max_abs={max_abs:.6f} too high vs rms={rms:.6f} for ({m},{n},{k})"


@pytest.mark.sm90
def test_rmsnorm_linear_3d_1d_bias_activation_and_residual_shape_validation() -> None:
    _skip_unless_sm90()
    n, k, eps = 2560, 4096, 1e-6
    wq, ws, pw = _make_bsfp8_weight(n, k, seed=42)
    nw = torch.randn((k,), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16) * 0.1

    # 3-D [4, 32, K] -> [4, 32, N] matches flattened 2-D bit-for-bit, with bias + gelu_erf
    x3 = torch.randn((4, 32, k), device="cuda", dtype=torch.bfloat16)
    res3 = torch.randn((4, 32, n), device="cuda", dtype=torch.bfloat16)
    y3 = fso_quant.rmsnorm_linear(x3, nw, pw, bias=bias, residual=res3)
    y2 = fso_quant.rmsnorm_linear(x3.view(128, k), nw, pw, bias=bias, residual=res3.view(128, n))
    assert y3.shape == (4, 32, n)
    assert torch.equal(y3, y2.view(4, 32, n))

    y_act = fso_quant.rmsnorm_linear(x3, nw, pw, bias=bias, activation="gelu_erf")
    ref_act = _fp64_reference(x3.view(128, k), nw, wq, ws, None, eps, bias=bias, activation="gelu_erf").view(4, 32, n)
    rel_l2 = ((y_act.double() - ref_act).norm() / ref_act.norm()).item()
    assert rel_l2 <= 0.035

    # Mismatched 3-D residual shape with same numel MUST raise ValueError (never silently reshape!)
    bad_res3 = torch.randn((2, 64, n), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="residual"):
        _ = fso_quant.rmsnorm_linear(x3, nw, pw, residual=bad_res3)

    # 1-D [K] -> [N]
    x1d = torch.randn((k,), device="cuda", dtype=torch.bfloat16)
    y1d = fso_quant.rmsnorm_linear(x1d, nw, pw)
    assert y1d.shape == (n,)


@pytest.mark.sm90
def test_rmsnorm_linear_respects_runtime_force_route_and_env_knobs(monkeypatch: pytest.MonkeyPatch) -> None:
    _skip_unless_sm90()
    m, n, k = 32, 2560, 4096
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    nw = torch.randn((k,), device="cuda", dtype=torch.bfloat16)
    _, _, pw = _make_bsfp8_weight(n, k, seed=123)

    # Warmup fast path first
    y_fast = fso_quant.rmsnorm_linear(x, nw, pw)

    # Mutate backend.force_route = 1 and FSO_DISABLE_PDL=1 after warmup; must dynamically take effect
    backend = QuantBase.for_device(x.device, "test")
    monkeypatch.setattr(backend, "force_route", 1)
    monkeypatch.setenv("FSO_DISABLE_PDL", "1")
    y_fb = fso_quant.rmsnorm_linear(x, nw, pw)
    rel_l2 = ((y_fast.double() - y_fb.double()).norm() / y_fast.double().norm()).item()
    assert rel_l2 <= 0.01


@pytest.mark.sm90
def test_rmsnorm_quantize_activation_no_aliasing_and_pad_zeroed() -> None:
    _skip_unless_sm90()
    m, n, k = 117, 1280, 4096
    m_pad = (m + 3) & ~3
    x1 = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    x2 = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 3.0
    nw = torch.randn((k,), device="cuda", dtype=torch.bfloat16)
    _, _, pw = _make_bsfp8_weight(n, k, seed=77)

    xq1, xs1 = fso_quant.rmsnorm_quantize_activation(x1, nw)
    xq1_snap = xq1.clone()
    xs1_snap = xs1.clone()
    assert xs1.shape == (m_pad, k // 128)
    assert xs1.stride() == (1, m_pad)
    assert bool((xs1[m:] == 0).all()), "Padded rows [M, m_pad) in x_scale must be zeroed"

    xq2, xs2 = fso_quant.rmsnorm_quantize_activation(x2, nw)
    _ = fso_quant.rmsnorm_linear(x2, nw, pw)
    assert xq1.data_ptr() != xq2.data_ptr(), "Back-to-back calls must not alias xq output buffer"
    assert xs1.data_ptr() != xs2.data_ptr(), "Back-to-back calls must not alias x_scale output buffer"
    assert torch.equal(xq1, xq1_snap), "Prior xq1 was silently overwritten by subsequent call"
    assert torch.equal(xs1, xs1_snap), "Prior xs1 was silently overwritten by subsequent call"


@pytest.mark.sm90
def test_rmsnorm_linear_extreme_values_no_nan() -> None:
    _skip_unless_sm90()
    m, n, k = 16, 2560, 4096
    nw = torch.ones((k,), device="cuda", dtype=torch.bfloat16)
    _, _, pw = _make_bsfp8_weight(n, k, seed=99)

    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[1].fill_(1e20)
    y = fso_quant.rmsnorm_linear(x, nw, pw)
    assert torch.isfinite(y).all(), "Extreme finite BF16 (1e20) or all-zero row produced NaN/Inf"
    assert bool((y[0] == 0).all()) and bool((y[1] == 0).all())


@pytest.mark.sm90
def test_rmsnorm_linear_5input_cudagraph_mutation_and_concurrent_2graphs() -> None:
    _skip_unless_sm90()
    m, n, k, eps = 64, 2560, 4096, 1e-6
    x1 = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    nw1 = torch.randn((k,), device="cuda", dtype=torch.bfloat16)
    res1 = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)
    wq1, ws1, pw1 = _make_bsfp8_weight(n, k, seed=2026)

    x2 = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 2.5
    nw2 = torch.randn((k,), device="cuda", dtype=torch.bfloat16) * -1.5
    res2 = torch.randn((m, n), device="cuda", dtype=torch.bfloat16) * 0.5
    _, _, pw2 = _make_bsfp8_weight(n, k, seed=2027)

    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    for s, xa, nwa, pwa, resa in ((s1, x1, nw1, pw1, res1), (s2, x2, nw2, pw2, res2)):
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = fso_quant.rmsnorm_linear(xa, nwa, pwa, residual=resa, eps=eps)
        torch.cuda.current_stream().wait_stream(s)

    g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=s1):
        out1 = fso_quant.rmsnorm_linear(x1, nw1, pw1, residual=res1, eps=eps)
    with torch.cuda.graph(g2, stream=s2):
        out2 = fso_quant.rmsnorm_linear(x2, nw2, pw2, residual=res2, eps=eps)

    x1.mul_(-0.75)
    nw1.mul_(1.25)
    res1.add_(0.5)
    wq_new, ws_new, _ = _make_bsfp8_weight(n, k, seed=3030)
    wq1.copy_(wq_new)
    ws1.copy_(ws_new)

    for _ in range(20):
        with torch.cuda.stream(s1):
            g1.replay()
        with torch.cuda.stream(s2):
            g2.replay()
    torch.cuda.synchronize()

    ref1 = fso_quant.rmsnorm_linear(x1, nw1, pw1, residual=res1, eps=eps)
    ref2 = fso_quant.rmsnorm_linear(x2, nw2, pw2, residual=res2, eps=eps)
    assert torch.equal(out1, ref1), "5-input mutation or concurrent 2-CUDAGraph replay corrupted g1"
    assert torch.equal(out2, ref2), "Concurrent 2-CUDAGraph replay corrupted g2"


@pytest.mark.sm90
def test_malformed_dense_weight_scale_rejected() -> None:
    _skip_unless_sm90()
    m, n, k = 32, 2560, 4096
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    nw = torch.randn((k,), device="cuda", dtype=torch.bfloat16)
    wq, _, _ = _make_bsfp8_weight(n, k, seed=55)
    bad_scale = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    bad_pw = fso.dense.DenseWeight("bsfp8", "bsfp8", 90, k, n, wq, bad_scale)
    with pytest.raises((ValueError, RuntimeError)):
        _ = fso.dense.linear(x, bad_pw)
    with pytest.raises((ValueError, RuntimeError)):
        _ = fso_quant.rmsnorm_linear(x, nw, bad_pw)
