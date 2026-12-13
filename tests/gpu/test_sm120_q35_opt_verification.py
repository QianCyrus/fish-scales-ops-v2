"""Hardened KDA-compliant FP64-referenced GPU verification tests for SM120 Qwen3.5-35B-A3B optimizations.

Implements all 6 NVlabs/kda verifier defenses (V-1..V-6) and regression tests for K-1..K-4:
- V-1: FSO_AUDIT_SEED salted deterministic RNG + randomized holdout shape/distribution suite
- V-2: Full legal input space (M=0/E=1 K-1, M=65536 grid-stride, topk<8, odd K/N, chunked K,
       alignment/stride traps, direct AOT canary OOB guard bands, illegal-input rejections,
       and K-3 host-query parity between sm120_smallm_rules/route and _plan_smallm_launch)
- V-3: Explicit-stream CUDA Graph capture & replay with ALL inputs mutated in-place,
       validated strictly against zero-FSO pure-PyTorch FP64 references (never self-compared)
- V-4: Extreme numerics & OOD probes (K-2 -inf/NaN zero-OOB & NaN-propagation on both reg256
       and legacy SMEM; Dense 0-ULP power-of-2 one-hot, subnormals, 3.39e38, +/-Inf, sparse NaN
       row isolation, extreme UE8M0 scales {0,1,127,254,255}, bias +0.0, and SMEM poisoning)
- V-5: Strict elementwise tolerances (isfinite + rel_l2 + max_row_rel_l2 + KDA worst_ratio)
       plus bit-exact bf16x == prequant parity
- V-6: Zero-FSO pure-PyTorch Activation Contract v1 FP64 reference, heavy-tailed 40x outlier
       channels, and driver-level mem_get_info 1000-call zero-leak check
"""
from __future__ import annotations

import os
import random

import pytest
import torch
import torch.nn.functional as F

import fish_scales_ops as fso
from fish_scales_ops._core import config as _cfg_mod
from fish_scales_ops._core.device_ctx import get_device_ctx
from fish_scales_ops._core.loader import get_kernel
from fish_scales_ops._core.routing import select_dense_family
from fish_scales_ops._ops.dense.base import (
    _plan_smallm_launch,
    mxfp8_dense_smallm_route_sm120,
    sm120_smallm_rules_impl,
)
from fish_scales_ops._ops.dense.sm120 import _SMALLM_BF16X_KERNELS, _SMALLM_PREQUANT_KERNELS

pytestmark = [pytest.mark.sm120]

_AUDIT_SEED = int(os.environ.get("FSO_AUDIT_SEED", "20261204"))


def _make_gen(dev: torch.device, salt: int) -> torch.Generator:
    return torch.Generator(device=dev).manual_seed((_AUDIT_SEED ^ (salt * 0x9E3779B1)) & 0x7FFFFFFF)


# =============================================================================
# V-6: Zero-FSO Pure-PyTorch FP64 References (Activation Contract v1 & Router)
# =============================================================================

def _pure_pytorch_quantize_1x32_f64(x_bf16: torch.Tensor) -> torch.Tensor:
    """Zero-FSO pure-PyTorch Activation Contract v1 1x32 MXFP8 quantize -> FP64 dequantize.

    Mirrors exact UE8M0 RCEIL math (e8m0_from_amax_ue8m0) and IEEE maxNum block amax without
    calling any fish_scales_ops kernel.
    """
    M, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    if M == 0 or K == 0:
        return torch.empty((M, K), dtype=torch.float64, device=x_bf16.device)
    xf = x_bf16.to(torch.float32).reshape(M, K // 32, 32)
    # IEEE maxNum ignores NaN when finite values exist; all-NaN block clamps to 1e-10.
    abs_clean = torch.where(torch.isnan(xf), torch.zeros_like(xf), xf.abs())
    amax = abs_clean.amax(dim=-1).clamp_min(1e-10)

    bits = amax.view(torch.int32)
    exp_u = (bits >> 23) & 0xFF
    frac_u = bits & 0x7FFFFF
    sub_v = torch.where(frac_u <= 0x600000, 8, 7)
    b = (exp_u - sub_v).clamp(0, 254)
    b = torch.where(exp_u == 255, torch.full_like(b, 254), b)

    inv_e = 254 - b
    q_u = inv_e << 23
    q_u = torch.where(b == 0, torch.full_like(q_u, 0x3F800000), q_u)
    q_u = torch.where(b == 254, torch.full_like(q_u, 0x00400000), q_u)
    qs = q_u.to(torch.int32).view(torch.float32)

    scaled = xf * qs.unsqueeze(-1)
    # satfinite: saturate +/-Inf and out-of-range finite values to +/-448.0, preserving NaN.
    scaled_sat = torch.where(torch.isnan(scaled), scaled, scaled.clamp(-448.0, 448.0))
    xq_fp8 = scaled_sat.to(torch.float8_e4m3fn)

    d_scale = torch.pow(2.0, (b.to(torch.int64) - 127).to(torch.float64))
    return (xq_fp8.to(torch.float64) * d_scale.unsqueeze(-1)).reshape(M, K)


def _pure_pytorch_raw_flat_i32(t: torch.Tensor) -> torch.Tensor:
    if t.is_contiguous():
        return t.view(-1)
    if t.dim() == 2 and t.t().is_contiguous():
        return t.t().view(-1)
    return t.contiguous().view(-1)


def _pure_pytorch_dequant_weight_f64(dw: fso.dense.DenseWeight) -> torch.Tensor:
    N = int(dw.out_features)
    K = int(dw.in_features)
    kp = K // 128
    wb = (
        _pure_pytorch_raw_flat_i32(dw.scale)
        .view(kp, N)
        .transpose(0, 1)
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .reshape(N, K // 32)
    )
    # UE8M0 255 encodes NaN in MXFP8 hardware (QMMA.SF).
    w_scale = torch.where(
        wb == 255,
        torch.full((N, K // 32), float("nan"), dtype=torch.float64, device=dw.weight.device),
        torch.pow(2.0, (wb.to(torch.int64) - 127).to(torch.float64)),
    )
    return (dw.weight.to(torch.float64).view(N, K // 32, 32) * w_scale.unsqueeze(-1)).reshape(N, K)


def _ref_mxfp8_dense_f64(
    x_bf16: torch.Tensor,
    dw: fso.dense.DenseWeight,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    xa = _pure_pytorch_quantize_1x32_f64(x_bf16)
    wa = _pure_pytorch_dequant_weight_f64(dw)
    y = xa @ wa.T
    if bias is not None:
        y = y + bias.to(torch.float64)
    if activation == "gelu_erf":
        y = F.gelu(y, approximate="none")
    if residual is not None:
        y = y + residual.to(torch.float64)
    return y.to(torch.bfloat16)


def _ref_moe_topk_f64(
    logits: torch.Tensor,
    E: int,
    topk: int,
    renormalize: bool,
    with_shared_gate: bool = False,
    n_valid: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M = int(logits.shape[0])
    dev = logits.device
    if M == 0:
        return (
            torch.empty((0, topk), dtype=torch.int32, device=dev),
            torch.empty((0, topk), dtype=torch.float32, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
        )
    lf = logits[:, :E].to(torch.float64)
    order = torch.argsort(lf, dim=-1, descending=True, stable=True)
    topi = order[:, :topk]
    topv = torch.gather(lf, 1, topi)
    if renormalize:
        ref_w = F.softmax(topv, dim=-1).float()
    else:
        ref_w = torch.gather(F.softmax(lf, dim=-1), 1, topi).float()
    ref_i = topi.to(torch.int32)
    if expert_map is not None:
        ref_i = expert_map[ref_i.long()]
    if n_valid is not None:
        nv = max(0, min(M, int(n_valid.item())))
        ref_i[nv:] = expert_map[E] if expert_map is not None else E
        ref_w[nv:] = 0.0
    if with_shared_gate:
        ref_g = torch.sigmoid(logits[:, E].to(torch.float64)).float()
    else:
        ref_g = torch.empty((0,), dtype=torch.float32, device=dev)
    return ref_i, ref_w, ref_g


# =============================================================================
# V-5: Strict Elementwise + Per-Row + Bit-Exact Assertions
# =============================================================================

def _assert_dense_strict(y: torch.Tensor, ref: torch.Tensor, tag: str, *, tol_rel_l2: float = 3e-3) -> None:
    assert y.shape == ref.shape and y.dtype == torch.bfloat16, f"{tag}: shape/dtype mismatch (seed={_AUDIT_SEED})"
    if y.numel() == 0:
        return
    assert torch.isfinite(y).all(), f"{tag}: non-finite output elements (seed={_AUDIT_SEED})"
    assert torch.isfinite(ref).all(), f"{tag}: non-finite ref elements (seed={_AUDIT_SEED})"
    yf = y.float()
    rf = ref.float()
    diff = (yf - rf).abs()
    global_rel = diff.norm().item() / max(1e-6, rf.norm().item())
    row_norms = rf.norm(dim=-1).clamp_min(1e-4)
    max_row_rel = (diff.norm(dim=-1) / row_norms).max().item()
    rms = float(rf.pow(2).mean().sqrt().item())
    denom = torch.maximum(0.015 * rf.abs(), torch.full_like(rf, max(0.015 * rms, 1e-4)))
    worst_ratio = (diff / denom).max().item()
    max_abs = diff.max().item()
    assert global_rel <= tol_rel_l2, (
        f"{tag}: rel_l2={global_rel:.4e} > {tol_rel_l2:.1e}, max_row_rel={max_row_rel:.4e}, "
        f"worst_ratio={worst_ratio:.4f}, max_abs={max_abs:.4e} (seed={_AUDIT_SEED})"
    )
    assert max_row_rel <= max(5e-3, tol_rel_l2 * 2.0), (
        f"{tag}: max_row_rel={max_row_rel:.4e}, rel_l2={global_rel:.4e}, worst_ratio={worst_ratio:.4f} "
        f"(seed={_AUDIT_SEED})"
    )
    assert worst_ratio <= 1.0, (
        f"{tag}: elementwise worst_ratio={worst_ratio:.4f} > 1.0, max_abs={max_abs:.4e}, "
        f"rel_l2={global_rel:.4e} (seed={_AUDIT_SEED})"
    )


def _assert_bf16x_prequant_bit_exact(
    y_bf16: torch.Tensor, y_pq: torch.Tensor, M: int, N: int, K: int, tag: str
) -> None:
    ctx = get_device_ctx(y_bf16.device)
    r_bf16 = select_dense_family(M, N, K, bf16x=True, quantized=False, ctx=ctx)
    r_pq = select_dense_family(M, N, K, bf16x=False, quantized=False, ctx=ctx)
    if r_bf16 == "sm120.smallm" and r_pq == "sm120.smallm":
        assert torch.equal(y_bf16.view(torch.uint16), y_pq.view(torch.uint16)), (
            f"{tag}: bf16x != prequant bit-exactness violated on smallm ({M},{N},{K}) (seed={_AUDIT_SEED})"
        )


# =============================================================================
# 1. Dense Shapes, Epilogues, Chunked-K, Outlier Channels, & Holdout Suite
# =============================================================================

_DENSE_SHAPES = [
    (0, 2048, 256),
    (1, 128, 128),
    (1, 2048, 256),
    (7, 512, 128),
    (8, 2048, 256),
    (8, 2048, 384),
    (8, 2048, 512),
    (8, 2048, 1024),
    (9, 512, 2048),
    (15, 2048, 2048),
    (16, 2048, 256),
    (16, 4608, 2048),
    (16, 5120, 512),
    (16, 6144, 2048),
    (17, 512, 2048),
    (31, 2048, 256),
    (32, 512, 2048),
    (32, 1024, 2048),
    (32, 2048, 2048),
    (33, 2048, 256),
    (63, 512, 2048),
    (64, 512, 2048),
    (64, 2048, 256),
    (64, 2048, 2048),
    (65, 512, 2048),
    (129, 2048, 256),
]


@pytest.mark.parametrize("M,N,K", _DENSE_SHAPES)
def test_dense_sm120_shapes_and_epilogues_vs_pure_fp64(M: int, N: int, K: int):
    dev = torch.device("cuda")
    g = _make_gen(dev, M * 31 + N * 7 + K)
    x = torch.randn((M, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
    w = torch.randn((N, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.05
    dw = fso.dense.prepare_weight(w, format="mxfp8")
    xq, sx = fso.dense.quantize_activation(x)

    for has_b, has_r, act in [(False, False, None), (True, True, "gelu_erf")]:
        bias = torch.randn((N,), dtype=torch.bfloat16, device=dev, generator=g) * 0.1 if has_b else None
        res = torch.randn((M, N), dtype=torch.bfloat16, device=dev, generator=g) * 0.1 if has_r else None
        ref = _ref_mxfp8_dense_f64(x, dw, bias=bias, residual=res, activation=act)

        y_bf16 = fso.dense.linear(x, dw, bias=bias, residual=res, activation=act)
        y_pq = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, residual=res, activation=act)

        _assert_dense_strict(y_bf16, ref, f"bf16x ({M},{N},{K}) epi=({has_b},{has_r},{act})")
        _assert_dense_strict(y_pq, ref, f"prequant ({M},{N},{K}) epi=({has_b},{has_r},{act})")
        if M > 0:
            _assert_bf16x_prequant_bit_exact(y_bf16, y_pq, M, N, K, f"({M},{N},{K}) epi=({has_b},{has_r},{act})")


def test_dense_sm120_forced_smallm_chunked_k(monkeypatch: pytest.MonkeyPatch):
    """V-2: Force FSO_SMALLM_ROUTE=on across chunked K in {2176, 2304, 3072, 4096} and wide N."""
    monkeypatch.setenv("FSO_SMALLM_ROUTE", "on")
    monkeypatch.setattr(_cfg_mod, "_CFG", None)
    dev = torch.device("cuda")
    for idx, (M, N, K) in enumerate([
        (1, 512, 2176),
        (8, 512, 2304),
        (16, 1024, 3072),
        (17, 512, 2176),
        (32, 512, 2304),
        (32, 1024, 4096),
        (64, 512, 3072),
        (64, 4608, 2048),
    ]):
        g = _make_gen(dev, 700 + idx)
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
        w = torch.randn((N, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.05
        dw = fso.dense.prepare_weight(w, format="mxfp8")
        xq, sx = fso.dense.quantize_activation(x)
        bias = torch.randn((N,), dtype=torch.bfloat16, device=dev, generator=g) * 0.1
        res = torch.randn((M, N), dtype=torch.bfloat16, device=dev, generator=g) * 0.1
        ref = _ref_mxfp8_dense_f64(x, dw, bias=bias, residual=res, activation="gelu_erf")

        y_bf16 = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
        y_pq = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, residual=res, activation="gelu_erf")
        _assert_dense_strict(y_bf16, ref, f"chunked_bf16x ({M},{N},{K})")
        _assert_dense_strict(y_pq, ref, f"chunked_prequant ({M},{N},{K})")
        assert torch.equal(y_bf16.view(torch.uint16), y_pq.view(torch.uint16))


def test_dense_sm120_heavy_tailed_outlier_channels():
    """V-6: 40x channel-skew outlier activations against zero-FSO pure-PyTorch FP64 reference."""
    dev = torch.device("cuda")
    for idx, (M, N, K) in enumerate([
        (1, 2048, 256),
        (8, 2048, 512),
        (16, 4608, 2048),
        (32, 2048, 2048),
        (64, 512, 2048),
    ]):
        g = _make_gen(dev, 900 + idx)
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
        # Inject 40x channel-skew outliers across 4% of channels (LLM activation outlier regime).
        outlier_cols = torch.arange(0, K, 25, device=dev)
        x[:, outlier_cols] = (x[:, outlier_cols].float() * 40.0).to(torch.bfloat16)
        w = torch.randn((N, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.04
        dw = fso.dense.prepare_weight(w, format="mxfp8")
        xq, sx = fso.dense.quantize_activation(x)
        bias = torch.randn((N,), dtype=torch.bfloat16, device=dev, generator=g) * 0.1
        res = torch.randn((M, N), dtype=torch.bfloat16, device=dev, generator=g) * 0.1

        ref = _ref_mxfp8_dense_f64(x, dw, bias=bias, residual=res, activation="gelu_erf")
        y_bf16 = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
        y_pq = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, residual=res, activation="gelu_erf")

        _assert_dense_strict(y_bf16, ref, f"outlier_bf16x ({M},{N},{K})")
        _assert_dense_strict(y_pq, ref, f"outlier_prequant ({M},{N},{K})")
        _assert_bf16x_prequant_bit_exact(y_bf16, y_pq, M, N, K, f"outlier ({M},{N},{K})")


# =============================================================================
# 2. V-2 & K-3: Host Query Parity, Alignment Traps, Guard Canaries, Rejections
# =============================================================================

def test_dense_sm120_host_query_parity_k3_regression():
    """K-3 regression: sm120_smallm_rules_impl & mxfp8_dense_smallm_route_sm120 match _plan_smallm_launch."""
    ctx = get_device_ctx(0)
    sm = max(1, ctx.sm_count)
    shapes = [
        (1, 2048, 256),
        (8, 2048, 512),
        (8, 2048, 1024),
        (8, 6144, 2048),
        (9, 512, 2048),
        (16, 2048, 256),   # K-3 reproducer 1: previously reported deleted m16_rt2 (rt=2, smem=25216)!
        (16, 2048, 512),
        (16, 2048, 1024),
        (16, 2048, 2048),
        (16, 4608, 2048),  # K-3 reproducer 3: previously reported smem=44544 instead of m64 89088!
        (16, 6144, 2048),
        (17, 512, 2048),
        (32, 2048, 256),
        (32, 2048, 2048),
        (64, 512, 2048),
        (64, 2048, 256),   # K-3 reproducer 2: previously ignored grid_y=4 (reported 128 instead of 256)!
        (64, 2048, 2048),
    ]
    for M, N, K in shapes:
        plan = _plan_smallm_launch(M, N, K, sm)
        rules = sm120_smallm_rules_impl(M, N, K, sm)
        assert rules[4:9] == [plan.nc, plan.rt, plan.wk, plan.cj, plan.smem], (
            f"K-3 rules desync on ({M},{N},{K}): rules={rules[4:9]} vs plan={plan}"
        )
        for bf16x in (False, True):
            rq = mxfp8_dense_smallm_route_sm120(M, N, K, bf16x)
            assert rq[0] == rules[1 if bf16x else 0]
            assert rq[1:6] == [plan.nc, plan.rt, plan.wk, plan.cj, plan.smem]
            assert rq[6] == plan.smem
            assert rq[7] == plan.grid_x * plan.grid_y, (
                f"K-3 grid desync on ({M},{N},{K}): route grid={rq[7]} vs {plan.grid_x}*{plan.grid_y}"
            )
    # Out-of-range shapes report zeros cleanly.
    assert sm120_smallm_rules_impl(0, 2048, 256, sm) == [0] * 9
    assert sm120_smallm_rules_impl(65, 2048, 256, sm) == [0] * 9
    assert mxfp8_dense_smallm_route_sm120(0, 2048, 256, True) == [0] * 10


def test_dense_sm120_alignment_traps_and_illegal_rejections():
    """V-2: 2B/4B/8B alignment traps, non-contiguous views, and illegal-input rejections."""
    dev = torch.device("cuda")
    g = _make_gen(dev, 1101)
    M, N, K = 32, 512, 256
    w = torch.randn((N, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.05
    dw = fso.dense.prepare_weight(w, format="mxfp8")

    # 2B, 4B, 8B misaligned x, bias, residual + non-contiguous x[::2]
    backing_x = torch.randn((M * 2, K + 8), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
    backing_b = torch.randn((N + 8,), dtype=torch.bfloat16, device=dev, generator=g) * 0.1
    backing_r = torch.randn((M, N + 8), dtype=torch.bfloat16, device=dev, generator=g) * 0.1

    for elem_off in (1, 2, 4):  # 2B, 4B, 8B offsets in bf16
        x_flat = backing_x.view(-1)[elem_off : elem_off + M * K].view(M, K)
        b_off = backing_b[elem_off : elem_off + N]
        r_off = backing_r.view(-1)[elem_off : elem_off + M * N].view(M, N)
        ref = _ref_mxfp8_dense_f64(x_flat, dw, bias=b_off, residual=r_off, activation="gelu_erf")
        y = fso.dense.linear(x_flat, dw, bias=b_off, residual=r_off, activation="gelu_erf")
        _assert_dense_strict(y, ref, f"align_off={elem_off}")

        # Raw linear_mxfp8_bf16x rejects <8B alignment and accepts 8B alignment cleanly.
        if elem_off < 4:
            with pytest.raises((RuntimeError, ValueError)):
                torch.ops.fish_scales_ops.linear_mxfp8_bf16x(x_flat, dw.weight, dw.scale, None, None, 0)
        else:
            y_raw = torch.ops.fish_scales_ops.linear_mxfp8_bf16x(x_flat, dw.weight, dw.scale, b_off, r_off, 1)
            _assert_dense_strict(y_raw, ref, "raw_8B_align")

    # Non-contiguous x[::2]
    x_strided = backing_x[::2, :K]
    assert not x_strided.is_contiguous()
    ref_s = _ref_mxfp8_dense_f64(x_strided.contiguous(), dw)
    y_s = fso.dense.linear(x_strided, dw)
    _assert_dense_strict(y_s, ref_s, "x_strided")

    # Illegal inputs must raise cleanly.
    with pytest.raises((RuntimeError, ValueError)):
        fso.dense.prepare_weight(torch.randn((100, 256), dtype=torch.bfloat16, device=dev), format="mxfp8")
    with pytest.raises((RuntimeError, ValueError)):
        fso.dense.prepare_weight(torch.randn((128, 192), dtype=torch.bfloat16, device=dev), format="mxfp8")
    x_ok = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
    with pytest.raises((RuntimeError, ValueError)):
        fso.dense.linear(x_ok, dw, activation="unknown_act")
    with pytest.raises((RuntimeError, ValueError)):
        fso.dense.linear(x_ok, dw, bias=torch.randn((N - 1,), dtype=torch.bfloat16, device=dev))
    with pytest.raises((RuntimeError, ValueError)):
        fso.dense.linear(x_ok, dw, residual=torch.randn((M + 1, N), dtype=torch.bfloat16, device=dev))


def test_dense_sm120_canary_guard_bands_oob():
    """V-2: Direct AOT small-M canary OOB guard bands (0xDEAD before/after + 0x7FC0 NaN interior)."""
    dev = torch.device("cuda")
    ctx = get_device_ctx(dev)
    sm = max(1, ctx.sm_count)
    guard = 2048
    dummy = torch.zeros((1,), dtype=torch.uint16, device=dev)

    cases = [
        (1, 256, 128),    # m8_rt2
        (7, 512, 512),    # m8_rt2
        (8, 512, 2048),   # m8_rt1
        (9, 512, 256),    # m16_rt1
        (15, 512, 512),   # m16_rt1
        (17, 512, 256),   # m16_rt1 (grid_y=2, partial 2nd tile)
        (31, 512, 2048),  # m16_rt1
        (33, 512, 256),   # m16_rt1 (grid_y=3, partial 3rd tile)
        (47, 512, 2048),  # m16_rt1
        (63, 512, 256),   # m16_rt1 (grid_y=4)
        (16, 1024, 2176), # m64 chunked
        (33, 512, 2304),  # m64 chunked (grid_y=2)
    ]
    for idx, (M, N, K) in enumerate(cases):
        g = _make_gen(dev, 1300 + idx)
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
        w = torch.randn((N, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.05
        dw = fso.dense.prepare_weight(w, format="mxfp8")
        xq, sx = fso.dense.quantize_activation(x)
        plan = _plan_smallm_launch(M, N, K, sm)
        m_pad = (M + 3) & ~3

        for mode in ("bf16x", "prequant"):
            buf = torch.full((guard + M * N + guard,), 0xDEAD, dtype=torch.uint16, device=dev)
            buf[guard : guard + M * N] = 0x7FC0  # NaN poison interior
            out_view = buf[guard : guard + M * N]
            if mode == "bf16x":
                kname = _SMALLM_BF16X_KERNELS[plan.variant]
                args = (
                    x.view(-1).view(torch.int64),
                    dw.weight.view(torch.uint8).view(-1),
                    _pure_pytorch_raw_flat_i32(dw.scale),
                    dummy,
                    dummy,
                    out_view,
                    M, N, K, 0, 0, 0,
                )
            else:
                kname = _SMALLM_PREQUANT_KERNELS[plan.variant]
                args = (
                    # The prequantized TVM-FFI wrapper receives the physical
                    # FP8 matrices and packed scales. Keep the guard allocation.
                    xq,
                    sx,
                    dw.weight,
                    dw.scale,
                    dummy,
                    dummy,
                    out_view.view(torch.bfloat16).view(M, N),
                    M, N, K, m_pad, 0, 0, 0,
                )
            if plan.variant.startswith("m8"):
                get_kernel(kname, 12)(*args, plan.grid_x, 0)
            else:
                get_kernel(kname, 12)(*args, plan.grid_x, plan.grid_y, 0)
            torch.cuda.synchronize()
            assert bool((buf[:guard] == 0xDEAD).all()), f"Pre-canary OOB on {kname} ({M},{N},{K})"
            assert bool((buf[guard + M * N :] == 0xDEAD).all()), f"Post-canary OOB on {kname} ({M},{N},{K})"
            y_out = out_view.view(torch.bfloat16).view(M, N)
            assert torch.isfinite(y_out).all(), f"Stale NaN interior left by {kname} ({M},{N},{K})"


# =============================================================================
# 3. V-3 & V-4: Dense CUDA Graph All-Input Mutation + Extreme OOD + Poisoning
# =============================================================================

def test_dense_sm120_cuda_graph_all_input_mutation():
    """V-3: Explicit-stream CUDA Graph capture & replay mutating ALL 7 inputs in-place (bf16x & prequant)."""
    dev = torch.device("cuda")
    s = torch.cuda.Stream(device=dev)
    shapes = [
        (8, 2048, 512),   # m8_rt2
        (8, 2048, 2048),  # m8_rt1
        (32, 2048, 256),  # m16_rt1
        (32, 2048, 2048), # m16_rt1
        (16, 4608, 2048), # m64
        (64, 512, 2048),  # m16_rt1
    ]
    for idx, (M, N, K) in enumerate(shapes):
        g = _make_gen(dev, 1500 + idx)
        w0 = torch.randn((N, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.05
        dw = fso.dense.prepare_weight(w0, format="mxfp8")
        x_buf = torch.randn((M, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
        xq_buf, sx_buf = fso.dense.quantize_activation(x_buf)
        b_buf = torch.randn((N,), dtype=torch.bfloat16, device=dev, generator=g) * 0.1
        r_buf = torch.randn((M, N), dtype=torch.bfloat16, device=dev, generator=g) * 0.1

        # Warmup on explicit stream
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = fso.dense.linear(x_buf, dw, bias=b_buf, residual=r_buf, activation="gelu_erf")
            _ = fso.dense.linear(xq_buf, dw, x_scale=sx_buf, bias=b_buf, residual=r_buf, activation="gelu_erf")
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            y_bf16 = fso.dense.linear(x_buf, dw, bias=b_buf, residual=r_buf, activation="gelu_erf")
            y_pq = fso.dense.linear(xq_buf, dw, x_scale=sx_buf, bias=b_buf, residual=r_buf, activation="gelu_erf")
        with torch.cuda.stream(s):
            graph.replay()
        s.synchronize()
        prev_y = y_bf16.clone()

        # Mutate ALL 7 inputs in-place across 2 rounds (including OOD spikes & weight/scale replacement)
        for rnd in range(2):
            g_r = _make_gen(dev, 1600 + idx * 10 + rnd)
            x_new = torch.randn((M, K), dtype=torch.bfloat16, device=dev, generator=g_r) * 0.5
            x_new[0, 0] = 128.0 if rnd == 0 else -64.0
            x_new[-1, -1] = -0.0
            w_new = torch.randn((N, K), dtype=torch.bfloat16, device=dev, generator=g_r) * 0.06
            dw_new = fso.dense.prepare_weight(w_new, format="mxfp8")
            xq_new, sx_new = fso.dense.quantize_activation(x_new)
            b_new = torch.randn((N,), dtype=torch.bfloat16, device=dev, generator=g_r) * 0.2
            r_new = torch.randn((M, N), dtype=torch.bfloat16, device=dev, generator=g_r) * 0.2

            x_buf.copy_(x_new)
            xq_buf.copy_(xq_new)
            sx_buf.copy_(sx_new)
            dw.weight.copy_(dw_new.weight)
            dw.scale.copy_(dw_new.scale)
            b_buf.copy_(b_new)
            r_buf.copy_(r_new)

            with torch.cuda.stream(s):
                graph.replay()
            s.synchronize()

            ref = _ref_mxfp8_dense_f64(x_buf, dw, bias=b_buf, residual=r_buf, activation="gelu_erf")
            _assert_dense_strict(y_bf16, ref, f"graph_bf16x ({M},{N},{K}) r={rnd}")
            _assert_dense_strict(y_pq, ref, f"graph_pq ({M},{N},{K}) r={rnd}")
            assert not torch.equal(y_bf16, prev_y), f"Graph failed to update on ({M},{N},{K}) r={rnd}"
            _assert_bf16x_prequant_bit_exact(y_bf16, y_pq, M, N, K, f"graph ({M},{N},{K}) r={rnd}")
            prev_y = y_bf16.clone()


def test_dense_sm120_extreme_ood_and_smem_poisoning():
    """V-4: 0-ULP power-of-2 one-hot, subnormals, 3.39e38, +/-Inf, sparse NaN isolation,
    extreme UE8M0 scales {0,1,127,254,255}, bias +0.0 bit-identity, and SMEM poisoning.
    """
    dev = torch.device("cuda")

    # 1. Exact 0-ULP power-of-2 one-hot inputs across all 4 small-M variants.
    for M, N, K in [(4, 512, 256), (4, 512, 2048), (17, 512, 256), (16, 4608, 2048)]:
        x_oh = torch.zeros((M, K), dtype=torch.bfloat16, device=dev)
        w_oh = torch.zeros((N, K), dtype=torch.bfloat16, device=dev)
        for r in range(M):
            x_oh[r, (r * 37) % K] = float(2 ** ((r % 5) - 2))
        for c in range(N):
            w_oh[c, (c * 13) % K] = float(2 ** ((c % 4) - 2))
        dw_oh = fso.dense.prepare_weight(w_oh, format="mxfp8")
        xq_oh, sx_oh = fso.dense.quantize_activation(x_oh)
        ref_oh = _ref_mxfp8_dense_f64(x_oh, dw_oh)
        y_b = fso.dense.linear(x_oh, dw_oh)
        y_p = fso.dense.linear(xq_oh, dw_oh, x_scale=sx_oh)
        assert torch.equal(y_b, ref_oh), f"0-ULP one-hot bf16x failed on ({M},{N},{K})"
        assert torch.equal(y_p, ref_oh), f"0-ULP one-hot prequant failed on ({M},{N},{K})"
        assert torch.equal(y_b.view(torch.uint16), y_p.view(torch.uint16))

    # 2. Subnormals, 3.39e38, +/-Inf, sparse NaN isolation (rows 1..M-1 remain clean finite!), bias +0.0.
    M, N, K = 32, 512, 256
    g = _make_gen(dev, 1701)
    w = torch.randn((N, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.05
    dw = fso.dense.prepare_weight(w, format="mxfp8")

    # Subnormals 0x0001..0x007F
    x_sub = (torch.arange(M * K, device=dev, dtype=torch.int32) % 0x7F + 1).to(torch.uint16).view(torch.bfloat16).view(M, K)
    y_sub_b = fso.dense.linear(x_sub, dw)
    xq_sub, sx_sub = fso.dense.quantize_activation(x_sub)
    y_sub_p = fso.dense.linear(xq_sub, dw, x_scale=sx_sub)
    assert torch.isfinite(y_sub_b).all()
    assert torch.equal(y_sub_b.view(torch.uint16), y_sub_p.view(torch.uint16))

    # Max BF16 3.39e38 & +/-Inf
    for val in (3.3895313892515355e38, float("inf"), float("-inf")):
        x_ext = torch.zeros((M, K), dtype=torch.bfloat16, device=dev)
        x_ext[0, 0] = val
        y_eb = fso.dense.linear(x_ext, dw)
        xq_e, sx_e = fso.dense.quantize_activation(x_ext)
        y_ep = fso.dense.linear(xq_e, dw, x_scale=sx_e)
        assert torch.equal(y_eb.view(torch.uint16), y_ep.view(torch.uint16))
        assert bool((y_eb[1:] == 0).all())

    # Sparse NaN in row 0 only -> row 0 has NaN, rows 1..M-1 match clean FP64!
    x_nan = torch.randn((M, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
    x_nan[0, 0] = float("nan")
    y_nan_b = fso.dense.linear(x_nan, dw)
    xq_n, sx_n = fso.dense.quantize_activation(x_nan)
    y_nan_p = fso.dense.linear(xq_n, dw, x_scale=sx_n)
    assert torch.isnan(y_nan_b[0]).any() and torch.isnan(y_nan_p[0]).any()
    ref_clean = _ref_mxfp8_dense_f64(x_nan[1:], dw)
    _assert_dense_strict(y_nan_b[1:], ref_clean, "sparse_nan_rows_1..M-1_bf16x")
    _assert_dense_strict(y_nan_p[1:], ref_clean, "sparse_nan_rows_1..M-1_prequant")

    # Bias +0.0 bit-identical to bias=None even when GEMM produces -0.0
    x_neg0 = torch.full((M, K), -0.0, dtype=torch.bfloat16, device=dev)
    b_pos0 = torch.zeros((N,), dtype=torch.bfloat16, device=dev)
    y_none = fso.dense.linear(x_neg0, dw, bias=None)
    y_b0 = fso.dense.linear(x_neg0, dw, bias=b_pos0)
    assert torch.equal(y_none.view(torch.uint16), y_b0.view(torch.uint16)), "bias=+0.0 must match bias=None bit-exactly"

    # Extreme UE8M0 weight scales {0, 1, 127, 254, 255}
    x_u = torch.ones((16, K), dtype=torch.bfloat16, device=dev)
    for sc_byte in (0, 1, 127, 254, 255):
        dw_e = fso.dense.prepare_weight(torch.ones((N, K), dtype=torch.bfloat16, device=dev), format="mxfp8")
        word = sc_byte | (sc_byte << 8) | (sc_byte << 16) | (sc_byte << 24)
        dw_e.scale.fill_(int.from_bytes(word.to_bytes(4, "little"), "little", signed=True))
        y_eb = fso.dense.linear(x_u, dw_e)
        xq_u, sx_u = fso.dense.quantize_activation(x_u)
        y_ep = fso.dense.linear(xq_u, dw_e, x_scale=sx_u)
        if sc_byte == 255:
            assert torch.isnan(y_eb).all() and torch.isnan(y_ep).all()
        else:
            assert torch.equal(y_eb.view(torch.uint16), y_ep.view(torch.uint16))

    # 3. SMEM poisoning: alternate all-NaN M=32 (0xFF scales) with clean M=17 and M=1.
    dw_poison = fso.dense.prepare_weight(torch.ones((N, K), dtype=torch.bfloat16, device=dev), format="mxfp8")
    dw_poison.scale.fill_(-1)  # 0xFFFFFFFF -> all UE8M0=255 (NaN)
    x_poison = torch.full((32, K), float("nan"), dtype=torch.bfloat16, device=dev)
    x_c17 = torch.randn((17, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
    x_c1 = torch.randn((1, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
    ref17 = _ref_mxfp8_dense_f64(x_c17, dw)
    ref1 = _ref_mxfp8_dense_f64(x_c1, dw)
    for _ in range(10):
        _ = fso.dense.linear(x_poison, dw_poison)
        y17 = fso.dense.linear(x_c17, dw)
        _assert_dense_strict(y17, ref17, "smem_poison_M17")
        _ = fso.dense.linear(x_poison, dw_poison)
        y1 = fso.dense.linear(x_c1, dw)
        _assert_dense_strict(y1, ref1, "smem_poison_M1")


# =============================================================================
# 4. MoE Top-K (reg256 & Legacy SMEM): K-1, K-2, V-2, V-3, V-4
# =============================================================================

_TOPK_DTYPES = [torch.bfloat16, torch.float16, torch.float32]
_TOPK_ES = [1, 7, 16, 64, 128, 255, 256, 320]


@pytest.mark.parametrize("dtype", _TOPK_DTYPES)
@pytest.mark.parametrize("E", _TOPK_ES)
def test_moe_topk_reg256_and_general_vs_fp64(dtype: torch.dtype, E: int):
    dev = torch.device("cuda")
    g = _make_gen(dev, 2000 + E * 13 + (0 if dtype == torch.bfloat16 else (1 if dtype == torch.float16 else 2)))
    for M in (1, 7, 32, 64, 129):
        topks = sorted({1, min(3, E), min(7, E), min(8, E)})
        for tk in topks:
            for renorm in (True, False):
                for sg in (False, True):
                    for use_emap in (False, True):
                        width = E + (1 if sg else 0)
                        logits = torch.randn((M, width), dtype=dtype, device=dev, generator=g) * 2.0
                        emap = None
                        if use_emap:
                            emap = torch.full((E + 1,), -1, dtype=torch.int32, device=dev)
                            half = max(1, E // 2)
                            emap[:half] = torch.arange(half, dtype=torch.int32, device=dev)
                        n_val = torch.tensor([max(1, M - 3)], dtype=torch.int32, device=dev) if M > 4 else None

                        ids, wts, gate = fso.compat.moe_topk_from_logits(
                            logits, tk, renormalize=renorm, with_shared_gate=sg,
                            num_token_non_padded=n_val, expert_map=emap,
                        )
                        ref_i, ref_w, ref_g = _ref_moe_topk_f64(logits, E, tk, renorm, sg, n_val, emap)
                        assert torch.equal(ids, ref_i), (
                            f"ID mismatch dtype={dtype} E={E} M={M} k={tk} renorm={renorm} sg={sg} (seed={_AUDIT_SEED})"
                        )
                        assert (wts - ref_w).abs().max().item() < 1e-5
                        if sg:
                            assert gate.shape == (M,) and (gate - ref_g).abs().max().item() < 1e-5
                        else:
                            assert gate.numel() == 0, "gate must be empty when with_shared_gate=False"


def test_moe_topk_k1_empty_gridstride_alignment_and_rejections():
    """K-1 regression + V-2: M=0/E=1, M=65536 grid-stride, alignment/stride traps, n_valid<=0, rejections."""
    dev = torch.device("cuda")

    # 1. K-1 regression: M=0, E=1 (PyTorch assigns stride=(1, 0)!) and M=0, E=256.
    for dt in _TOPK_DTYPES:
        for E, sg in ((1, False), (1, True), (256, False), (256, True)):
            x0 = torch.randn((0, E + (1 if sg else 0)), dtype=dt, device=dev)
            for renorm in (True, False):
                ids, wts, gate = fso.compat.moe_topk_from_logits(
                    x0, 1, renormalize=renorm, with_shared_gate=sg
                )
                assert ids.shape == (0, 1) and ids.dtype == torch.int32
                assert wts.shape == (0, 1) and wts.dtype == torch.float32
                assert gate.shape == (0,) and gate.dtype == torch.float32

    # 2. M=65536 grid-stride (> 4x grid_cap*4 = 16320)
    for dt in (torch.bfloat16, torch.float32):
        g = _make_gen(dev, 2201 if dt == torch.bfloat16 else 2202)
        logits_big = torch.randn((65536, 256), dtype=dt, device=dev, generator=g) * 2.0
        ids, wts, gate = fso.compat.moe_topk_from_logits(logits_big, 8, renormalize=True)
        assert gate.numel() == 0
        # Spot-check start, grid-cap boundary (16318..16324), and tail (65530..65536) against FP64.
        for sl in (slice(0, 16), slice(16316, 16332), slice(65520, 65536)):
            ref_i, ref_w, _ = _ref_moe_topk_f64(logits_big[sl], 256, 8, True)
            assert torch.equal(ids[sl], ref_i), f"M=65536 grid-stride ID mismatch at {sl} ({dt})"
            assert (wts[sl] - ref_w).abs().max().item() < 1e-5

    # 3. Alignment & stride traps: 2B/4B/8B offsets, odd row strides 257..263, logits[::2],
    #    stride(0)==0 broadcast, with_shared_gate=True + ld=264 (vec_ok=1), n_valid <= 0.
    for dt in _TOPK_DTYPES:
        g = _make_gen(dev, 2300 + (0 if dt == torch.bfloat16 else 1))
        M, E, tk = 16, 256, 8
        backing = torch.randn((M * 2, E + 16), dtype=dt, device=dev, generator=g) * 2.0
        traps = [
            ("off1", backing[:M, 1 : 1 + E], False),
            ("off2", backing[:M, 2 : 2 + E], False),
            ("off4", backing[:M, 4 : 4 + E], False),
            ("ld257", backing[:M, :257][:, :E], False),
            ("ld259", backing[:M, :259][:, :E], False),
            ("ld263", backing[:M, :263][:, :E], False),
            ("slice_row2", backing[::2, :E], False),
            ("broadcast_r0", backing[:1, :E].expand(M, E), False),
            ("sg_ld264_vecok", backing[:M, :264][:, : E + 1], True),
        ]
        for label, view, sg in traps:
            for renorm in (True, False):
                ids, wts, gate = fso.compat.moe_topk_from_logits(view, tk, renormalize=renorm, with_shared_gate=sg)
                ref_i, ref_w, ref_g = _ref_moe_topk_f64(view, E, tk, renorm, sg)
                assert torch.equal(ids, ref_i), f"Trap {label} ({dt}, renorm={renorm}) ID mismatch"
                assert (wts - ref_w).abs().max().item() < 1e-5
                if sg:
                    assert (gate - ref_g).abs().max().item() < 1e-5
                else:
                    assert gate.numel() == 0

        # n_valid <= 0 (all rows masked)
        for nv_val in (0, -3):
            nv = torch.tensor([nv_val], dtype=torch.int32, device=dev)
            ids, wts, _ = fso.compat.moe_topk_from_logits(backing[:M, :E], tk, num_token_non_padded=nv)
            assert bool((ids == E).all()) and bool((wts == 0.0).all())

    # 4. Illegal-input rejections
    x_ok = torch.randn((4, 16), dtype=torch.bfloat16, device=dev)
    with pytest.raises(RuntimeError):
        fso.compat.moe_topk_from_logits(x_ok[:, ::2], 4)  # stride(1) == 2
    with pytest.raises(RuntimeError):
        fso.compat.moe_topk_from_logits(torch.randn((4, 0), dtype=torch.bfloat16, device=dev), 1)
    with pytest.raises(RuntimeError):
        fso.compat.moe_topk_from_logits(torch.randn((4, 1025), dtype=torch.bfloat16, device=dev), 1)
    with pytest.raises(RuntimeError):
        fso.compat.moe_topk_from_logits(x_ok, 0)
    with pytest.raises(RuntimeError):
        fso.compat.moe_topk_from_logits(x_ok, 9)
    with pytest.raises(RuntimeError):
        fso.compat.moe_topk_from_logits(torch.randn((4, 4), dtype=torch.bfloat16, device=dev), 5)
    with pytest.raises(RuntimeError):
        fso.compat.moe_topk_from_logits(torch.zeros((4, 16), dtype=torch.int32, device=dev), 4)
    with pytest.raises(RuntimeError):
        fso.compat.moe_topk_from_logits(x_ok, 4, expert_map=torch.zeros((16,), dtype=torch.int32, device=dev))
    with pytest.raises(RuntimeError):
        fso.compat.moe_topk_from_logits(x_ok, 4, num_token_non_padded=torch.tensor([4], dtype=torch.int64, device=dev))


@pytest.mark.parametrize("E", [256, 320])
@pytest.mark.parametrize("dtype", _TOPK_DTYPES)
def test_moe_topk_extreme_ood_k2_regression(E: int, dtype: torch.dtype):
    """K-2 regression + V-4: Exact -inf, NaN, +Inf, ties, subnormals, extreme values on BOTH reg256 & SMEM."""
    dev = torch.device("cuda")
    tk = 8

    # 1. Exact ties (including -0.0 vs +0.0) -> strictly [0..7], uniform 0.125
    ties = torch.full((4, E), 1.5, dtype=dtype, device=dev)
    ties[1, :] = 0.0
    ties[2, ::2] = -0.0
    ties[2, 1::2] = +0.0
    ids_t, wts_t, _ = fso.compat.moe_topk_from_logits(ties, tk, renormalize=True)
    expected_t = torch.arange(tk, dtype=torch.int32, device=dev).unsqueeze(0).expand(4, tk)
    assert torch.equal(ids_t, expected_t)
    assert (wts_t - 0.125).abs().max().item() < 1e-5

    for renorm in (True, False):
        # 2. K-2a (i): 7 finite [3,17,64,128,200,250,255] + rest -inf -> slot 7 MUST be 0 (never 0x7FFFFFFF!)
        t1 = torch.full((1, E), float("-inf"), dtype=dtype, device=dev)
        fin_idx = [3, 17, 64, 128, 200, 250, 255]
        t1[0, fin_idx] = torch.arange(1, 8, dtype=dtype, device=dev)
        ids1, wts1, _ = fso.compat.moe_topk_from_logits(t1, tk, renormalize=renorm)
        assert bool((ids1 >= 0).all()) and bool((ids1 < E).all()), f"OOB ID in K-2a(i): {ids1}"
        assert ids1[0].tolist() == [255, 250, 200, 128, 64, 17, 3, 0]
        assert torch.isfinite(wts1).all() and wts1[0, 7].item() == 0.0
        _, ref_w1, _ = _ref_moe_topk_f64(t1, E, tk, renorm)
        assert (wts1 - ref_w1).abs().max().item() < 1e-5

        # 3. K-2a (i-b): 7 finite [0..6] + rest -inf -> slot 7 MUST be 7!
        t1b = torch.full((1, E), float("-inf"), dtype=dtype, device=dev)
        t1b[0, :7] = torch.arange(1, 8, dtype=dtype, device=dev)
        ids1b, wts1b, _ = fso.compat.moe_topk_from_logits(t1b, tk, renormalize=renorm)
        assert ids1b[0].tolist() == [6, 5, 4, 3, 2, 1, 0, 7]
        assert torch.isfinite(wts1b).all() and wts1b[0, 7].item() == 0.0

        # 4. K-2a (ii): all -inf -> ids == [0..7], zero OOB, weights NaN
        t2 = torch.full((2, E), float("-inf"), dtype=dtype, device=dev)
        ids2, wts2, _ = fso.compat.moe_topk_from_logits(t2, tk, renormalize=renorm)
        assert ids2[0].tolist() == list(range(tk))
        assert torch.isnan(wts2).all()

        # 5. K-2b (iii): single NaN at index 5 -> valid IDs in [0, E-1], index 5 selected, weights ALL NaN!
        t3 = (torch.arange(E, dtype=torch.float32, device=dev).unsqueeze(0) * 0.01).to(dtype)
        t3[0, 5] = float("nan")
        ids3, wts3, _ = fso.compat.moe_topk_from_logits(t3, tk, renormalize=renorm)
        assert bool((ids3 >= 0).all()) and bool((ids3 < E).all()), f"OOB ID in K-2b(iii): {ids3}"
        assert ids3[0, 0].item() == 5, f"NaN index 5 not prioritized: {ids3[0].tolist()}"
        assert torch.isnan(wts3).all(), f"NaN was silently dropped (renorm={renorm}): wts={wts3}"

        # 6. K-2b (iv): all NaN -> ids == [0..7], weights ALL NaN!
        t4 = torch.full((2, E), float("nan"), dtype=dtype, device=dev)
        ids4, wts4, _ = fso.compat.moe_topk_from_logits(t4, tk, renormalize=renorm)
        assert ids4[0].tolist() == list(range(tk))
        assert torch.isnan(wts4).all()

        # 7. Extreme finite range + near-FTZ + +Inf + shared_gate extremes
        max_v = 65504.0 if dtype == torch.float16 else (1e38 if dtype == torch.float32 else 3.3e38)
        t5 = torch.zeros((4, E + 1), dtype=dtype, device=dev)
        t5[0, :] = -max_v
        t5[0, [2, 10, 99]] = max_v
        t5[1, :] = -88.0
        t5[1, 11] = 0.0
        t5[2, :] = 1e-4 if dtype == torch.float16 else 1e-40
        t5[2, 7] = 1e-3 if dtype == torch.float16 else 1e-39
        t5[3, 4] = float("inf")
        t5[:, E] = torch.tensor([-50.0, 0.0, 50.0, float("inf")], dtype=dtype, device=dev)
        ids5, wts5, gate5 = fso.compat.moe_topk_from_logits(t5, tk, renormalize=renorm, with_shared_gate=True)
        assert bool((ids5 >= 0).all()) and bool((ids5 < E).all())
        assert ids5[0, :3].tolist() == [2, 10, 99] and torch.isfinite(wts5[0]).all()
        assert ids5[1, 0].item() == 11 and torch.isfinite(wts5[1]).all()
        assert ids5[2, 0].item() == 7 and torch.isfinite(wts5[2]).all()
        assert ids5[3, 0].item() == 4 and torch.isnan(wts5[3]).all()
        ref_g5 = torch.sigmoid(t5[:, E].to(torch.float64)).float()
        assert (gate5 - ref_g5).abs().max().item() < 1e-5


def test_moe_topk_cuda_graph_all_input_mutation_vs_fp64():
    """V-3: Explicit-stream MoE CUDA Graph capture + in-place mutation of logits, n_valid, expert_map vs pure FP64."""
    dev = torch.device("cuda")
    s = torch.cuda.Stream(device=dev)
    configs = [
        (32, 256, 8, torch.bfloat16, True, True, 0),    # aligned vec_ok=1 + shared_gate
        (32, 256, 8, torch.bfloat16, False, False, 1),  # unaligned vec_ok=0 + renorm=False
        (32, 256, 8, torch.float16, False, True, 0),    # fp16 + shared_gate
        (32, 256, 8, torch.float32, True, True, 0),     # fp32 + shared_gate
        (32, 320, 8, torch.bfloat16, True, True, 0),    # legacy SMEM E=320
    ]
    for idx, (M, E, tk, dt, renorm, sg, col_off) in enumerate(configs):
        width = E + (1 if sg else 0)
        g = _make_gen(dev, 3000 + idx)
        backing = torch.randn((M, width + col_off + 7), dtype=dt, device=dev, generator=g) * 2.0
        l_buf = backing[:, col_off : col_off + width]
        nv_buf = torch.tensor([M], dtype=torch.int32, device=dev)
        emap_buf = torch.full((E + 1,), -1, dtype=torch.int32, device=dev)
        emap_buf[: E // 2] = torch.arange(E // 2, dtype=torch.int32, device=dev)
        emap_buf[E] = E // 2

        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = fso.compat.moe_topk_from_logits(
                l_buf, tk, renormalize=renorm, with_shared_gate=sg,
                num_token_non_padded=nv_buf, expert_map=emap_buf,
            )
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            g_ids, g_wts, g_gate = fso.compat.moe_topk_from_logits(
                l_buf, tk, renormalize=renorm, with_shared_gate=sg,
                num_token_non_padded=nv_buf, expert_map=emap_buf,
            )
        with torch.cuda.stream(s):
            graph.replay()
        s.synchronize()
        prev_ids = g_ids.clone()

        for rnd in range(2):
            g_r = _make_gen(dev, 3100 + idx * 10 + rnd)
            l_new = torch.randn((M, width), dtype=dt, device=dev, generator=g_r) * 3.0
            l_buf.copy_(l_new)
            nv_buf.fill_(19 if rnd == 0 else 11)
            # Mutate expert_map in-place to own upper half vs strided subset!
            emap_new = torch.full((E + 1,), -1, dtype=torch.int32, device=dev)
            if rnd == 0:
                emap_new[E // 2 : E] = torch.arange(E - E // 2, dtype=torch.int32, device=dev)
                emap_new[E] = E - E // 2
            else:
                emap_new[:E:2] = torch.arange((E + 1) // 2, dtype=torch.int32, device=dev)
                emap_new[E] = (E + 1) // 2
            emap_buf.copy_(emap_new)

            with torch.cuda.stream(s):
                graph.replay()
            s.synchronize()

            ref_i, ref_w, ref_g = _ref_moe_topk_f64(l_buf, E, tk, renorm, sg, nv_buf, emap_buf)
            assert torch.equal(g_ids, ref_i), f"MoE graph ID mismatch cfg={idx} r={rnd} (seed={_AUDIT_SEED})"
            assert (g_wts - ref_w).abs().max().item() < 1e-5
            if sg:
                assert (g_gate - ref_g).abs().max().item() < 1e-5
            else:
                assert g_gate.numel() == 0
            assert not torch.equal(g_ids, prev_ids), f"MoE graph failed to update cfg={idx} r={rnd}"
            prev_ids = g_ids.clone()


# =============================================================================
# 5. V-1: Randomized Holdout Suite + V-6: 1000-Call Driver Memory Leak Check
# =============================================================================

def test_holdout_random_shapes_and_distributions():
    """V-1: Randomized holdout shapes & distributions driven by FSO_AUDIT_SEED."""
    dev = torch.device("cuda")
    rng = random.Random(_AUDIT_SEED)

    # Dense holdout draws
    for i in range(6):
        M = rng.choice([1, 3, 7, 11, 16, 19, 31, 45, 64])
        N = rng.choice([128, 256, 512, 1024, 2048, 4608])
        K = rng.choice([128, 256, 384, 512, 1024, 2048])
        g = _make_gen(dev, 4000 + i)
        if i % 2 == 0:
            x = (torch.rand((M, K), device=dev, generator=g) * 2.0 - 1.0).to(torch.bfloat16)
        else:
            # Heavy-tailed Student-t-like ratio
            x = (torch.randn((M, K), device=dev, generator=g) / (torch.rand((M, 1), device=dev, generator=g) + 0.2)).clamp(-32, 32).to(torch.bfloat16)
        w = torch.randn((N, K), dtype=torch.bfloat16, device=dev, generator=g) * 0.05
        dw = fso.dense.prepare_weight(w, format="mxfp8")
        xq, sx = fso.dense.quantize_activation(x)
        ref = _ref_mxfp8_dense_f64(x, dw)
        yb = fso.dense.linear(x, dw)
        yp = fso.dense.linear(xq, dw, x_scale=sx)
        _assert_dense_strict(yb, ref, f"holdout_dense_bf16x ({M},{N},{K})")
        _assert_dense_strict(yp, ref, f"holdout_dense_pq ({M},{N},{K})")
        _assert_bf16x_prequant_bit_exact(yb, yp, M, N, K, f"holdout_dense ({M},{N},{K})")

    # MoE holdout draws
    for i in range(6):
        M = rng.randint(1, 200)
        E = rng.choice([1, 5, 19, 63, 129, 255, 256, 311])
        tk = rng.randint(1, min(8, E))
        dt = rng.choice(_TOPK_DTYPES)
        renorm = rng.choice([True, False])
        sg = rng.choice([True, False])
        g = _make_gen(dev, 4100 + i)
        logits = torch.randn((M, E + (1 if sg else 0)), dtype=dt, device=dev, generator=g) * 2.5
        ids, wts, gate = fso.compat.moe_topk_from_logits(logits, tk, renormalize=renorm, with_shared_gate=sg)
        ref_i, ref_w, ref_g = _ref_moe_topk_f64(logits, E, tk, renorm, sg)
        assert torch.equal(ids, ref_i), f"holdout_moe ID mismatch ({M},{E},{tk},{dt}) (seed={_AUDIT_SEED})"
        assert (wts - ref_w).abs().max().item() < 1e-5
        if sg:
            assert (gate - ref_g).abs().max().item() < 1e-5
        else:
            assert gate.numel() == 0


def test_1000_call_zero_memory_leak():
    """V-6: 1000-call zero-leak check across both PyTorch allocator AND driver mem_get_info."""
    dev = torch.device("cuda")
    g = _make_gen(dev, 5000)
    w = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev, generator=g) * 0.05
    dw = fso.dense.prepare_weight(w, format="mxfp8")
    x = torch.randn((32, 2048), dtype=torch.bfloat16, device=dev, generator=g)
    logits = torch.randn((32, 256), dtype=torch.bfloat16, device=dev, generator=g)
    emap = torch.full((257,), -1, dtype=torch.int32, device=dev)
    emap[:128] = torch.arange(128, dtype=torch.int32, device=dev)

    # Warmup allocations & caching allocator steady state
    for _ in range(10):
        y = fso.dense.linear(x, dw)
        ids, wts, sg = fso.compat.moe_topk_from_logits(logits, 8, renormalize=True, expert_map=emap)
        del y, ids, wts, sg
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated(dev)
    free_before, _ = torch.cuda.mem_get_info(dev)

    for _ in range(1000):
        y = fso.dense.linear(x, dw)
        ids, wts, sg = fso.compat.moe_topk_from_logits(logits, 8, renormalize=True, expert_map=emap)
        del y, ids, wts, sg
    torch.cuda.synchronize()
    alloc_after = torch.cuda.memory_allocated(dev)
    free_after, _ = torch.cuda.mem_get_info(dev)
    assert alloc_after <= alloc_before, f"PyTorch allocator leak: before={alloc_before}, after={alloc_after}"
    assert free_before - free_after <= 0, (
        f"Driver VRAM leak over 1000 calls: free_before={free_before}, free_after={free_after} "
        f"(delta={(free_before - free_after) / (1 << 20):.2f} MiB)"
    )
