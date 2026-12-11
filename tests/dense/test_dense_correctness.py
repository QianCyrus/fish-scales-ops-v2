"""Correctness, epilogue bit-identity, OOD, CUDA-Graph, and 0.3.0 parity tests for dense GEMMs."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import re

import pytest
import torch

import fish_scales_ops as fso
from tests.utils import arch as arch_utils
from tests.utils.check import assert_bit_exact, assert_close, assert_dequant_fp64_close
from tests.utils.inputs import make_dense_inputs
from tests.utils.refs import _unpack_sm100_scales_u8, gelu_erf, ref_dense_linear
from tests.utils.subproc_030 import Fso030Session

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _dequant_mxfp8_fp64(
    q_fp8: torch.Tensor,
    s_i32: torch.Tensor,
    m: int,
    k: int,
    sm_major: int,
) -> torch.Tensor:
    """Dequantize Blackwell MXFP8 ``(q_fp8 [m, k], packed_i32)`` into exact float64."""
    dev = q_fp8.device
    if sm_major == 12:
        buf = torch.empty((m, k // 128), dtype=torch.int32, device=dev)
        buf.copy_(s_i32[:m, :])
        s_u8 = buf.reshape(-1).view(torch.uint8).reshape(m, k // 32)
    else:
        s_u8 = _unpack_sm100_scales_u8(s_i32, 1, m, k).squeeze(0).to(dev)
    exps = s_u8.to(torch.int64) - 127
    sf = torch.ldexp(torch.ones((m, k // 32), dtype=torch.float64, device=dev), exps)
    sf = torch.where(s_u8 == 255, torch.full_like(sf, float("nan")), sf)
    return (q_fp8.to(torch.float64).reshape(m, k // 32, 32) * sf.unsqueeze(-1)).reshape(m, k)


@pytest.mark.sm100
@pytest.mark.sm120
def test_dense_mxfp8_smallm_and_prefill_blackwell() -> None:
    """Verify fso.dense.linear (bf16x and 2b) across decode small-M, K%256!=0, and prefill shapes."""
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()
    shapes = (
        (0, 256, 256),
        (1, 1280, 128),
        (1, 2560, 4096),
        (4, 6144, 2560),
        (7, 1280, 384),
        (7, 1280, 5120),
        (16, 2048, 640),
        (16, 2048, 2048),
        (33, 2560, 1408),
        (48, 2560, 4096),
        (64, 5120, 384),
        (64, 2560, 4096),
        (78, 1280, 5120),
        (129, 2048, 640),
        (129, 5120, 1280),
        (512, 2560, 4096),
    )
    for m, n, k in shapes:
        inp = make_dense_inputs(m, n, k, device=dev, seed=m * 1009 + n * 17 + k, mode="normal")
        dw = fso.dense.prepare_weight(inp.w, format="mxfp8")
        xq, sx = fso.dense.quantize_activation(inp.x)

        y_bf16x = fso.dense.linear(inp.x, dw)
        y_2b = fso.dense.linear(xq, dw, x_scale=sx)
        assert y_bf16x.shape == (m, n) and y_bf16x.dtype == torch.bfloat16
        if sm == 12:
            assert_bit_exact(y_bf16x, y_2b, msg=f"bf16x!=2b m={m} n={n} k={k}")
        else:
            assert_close(y_bf16x, y_2b, dtype="bf16", min_cos=0.9999, msg=f"bf16x!=2b m={m} n={n} k={k}")

        if m > 0:
            ref = ref_dense_linear(inp.x, inp.w)
            assert_close(y_bf16x, ref, dtype="mxfp8", min_cos=0.9985, max_rel_l2=0.06, msg=f"mxfp8 m={m} n={n} k={k}")
            ref_dq64 = _dequant_mxfp8_fp64(xq, sx, m, k, sm) @ _dequant_mxfp8_fp64(dw.weight, dw.scale, n, k, sm).t()
            assert_dequant_fp64_close(y_bf16x, ref_dq64, msg=f"mxfp8 deq-fp64 m={m} n={n} k={k}")


@pytest.mark.sm100
@pytest.mark.sm120
def test_dense_epilogues_exact_and_ood_blackwell() -> None:
    """Verify bias/residual/gelu_erf exact epilogues, -0.0 corner, odd-aligned views, and OOD inputs."""
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()
    for m, n, k in ((1, 1280, 1280), (7, 2560, 4096), (32, 2048, 2048), (78, 1280, 5120), (129, 5120, 1280)):
        inp = make_dense_inputs(m, n, k, device=dev, seed=m * 31 + n + k, mode="exact", with_epilogue=True)
        dw = fso.dense.prepare_weight(inp.w, format="mxfp8")
        xq, sx = fso.dense.quantize_activation(inp.x)

        for tag, kw in (
            ("id", {}),
            ("bias", {"bias": inp.bias}),
            ("res", {"residual": inp.residual}),
            ("bias_res", {"bias": inp.bias, "residual": inp.residual}),
            ("gelu", {"activation": "gelu_erf"}),
            ("bias_gelu", {"bias": inp.bias, "activation": "gelu_erf"}),
            ("bias_gelu_res", {"bias": inp.bias, "residual": inp.residual, "activation": "gelu_erf"}),
        ):
            y1 = fso.dense.linear(inp.x, dw, **kw)
            y2 = fso.dense.linear(xq, dw, x_scale=sx, **kw)
            exp = ref_dense_linear(inp.x, inp.w, dtype=torch.float32, **kw)
            assert_bit_exact(y1, y2, msg=f"epi 2b!=bf16x {tag} m={m}")
            assert_bit_exact(y1, exp, msg=f"epi exact {tag} m={m}")

        # -0.0 bias corner: bias=0 must match bias=None bit-for-bit on SM120 (and exact value on SM100).
        x_neg0 = inp.x.clone()
        x_neg0[0].zero_()
        w_neg = -inp.w.abs().clamp(min=1.0)
        dw_neg = fso.dense.prepare_weight(w_neg, format="mxfp8")
        y_none = fso.dense.linear(x_neg0, dw_neg)
        y_zero_b = fso.dense.linear(x_neg0, dw_neg, bias=torch.zeros(n, dtype=torch.bfloat16, device=dev))
        assert_bit_exact(y_none, y_zero_b, msg=f"-0.0 bias corner m={m}")

        # 2-byte odd-element aligned bias & residual views (SM120 supports scalar unaligned; SM100 TMA requires 16B).
        b_buf = torch.empty(n + 4, dtype=torch.bfloat16, device=dev)
        b_odd = b_buf[1 : 1 + n]
        b_odd.copy_(inp.bias)
        r_buf = torch.empty(m * n + 4, dtype=torch.bfloat16, device=dev)
        r_odd = r_buf[1 : 1 + m * n].view(m, n)
        r_odd.copy_(inp.residual)
        y_al = fso.dense.linear(inp.x, dw, bias=inp.bias, residual=inp.residual, activation="gelu_erf")
        if sm == 12:
            y_od = fso.dense.linear(inp.x, dw, bias=b_odd, residual=r_odd, activation="gelu_erf")
            assert_bit_exact(y_al, y_od, msg=f"odd-offset epilogue m={m}")
        else:
            with pytest.raises(NotImplementedError, match="16-byte aligned"):
                fso.dense.linear(inp.x, dw, bias=inp.bias, residual=r_odd, activation="gelu_erf")

    # OOD / saturated gelu_erf & cancellation.
    ood_inp = make_dense_inputs(17, 1280, 1280, device=dev, seed=4242, mode="ood", with_epilogue=True)
    dw_ood = fso.dense.prepare_weight(ood_inp.w, format="mxfp8")
    y_ood = fso.dense.linear(ood_inp.x, dw_ood, bias=ood_inp.bias, residual=ood_inp.residual, activation="gelu_erf")
    ref_ood = ref_dense_linear(
        ood_inp.x, ood_inp.w, bias=ood_inp.bias, residual=ood_inp.residual, activation="gelu_erf"
    )
    assert_close(y_ood, ref_ood, dtype="mxfp8", min_cos=0.99, max_rel_l2=0.15, msg="dense OOD")


@pytest.mark.sm100
@pytest.mark.sm120
def test_dense_linear_quantized_blackwell() -> None:
    """Verify fso.dense.linear_quantized pad-row zero scales and numerical parity on BOTH SM100 and SM120 across ALL M."""
    import fish_scales_ops._core.config as fso_cfg

    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()

    shapes = (
        (1, 1280, 384),
        (7, 1280, 5120),
        (64, 5120, 384),
        (78, 5120, 1280),
        (129, 2048, 1280),
        (533, 5120, 1280),
    )
    for m, n, k in shapes:
        inp = make_dense_inputs(m, n, k, device=dev, seed=m * 101 + n * 7 + k, mode="normal", with_epilogue=True)
        dw = fso.dense.prepare_weight(inp.w, format="mxfp8")
        xq, sx = fso.dense.quantize_activation(inp.x)
        acc_dq64 = _dequant_mxfp8_fp64(xq, sx, m, k, sm) @ _dequant_mxfp8_fp64(dw.weight, dw.scale, n, k, sm).t()

        for tag, bias_arg, act_arg in (
            ("id", None, None),
            ("bias", inp.bias, None),
            ("gelu", None, "gelu_erf"),
            ("bias_gelu", inp.bias, "gelu_erf"),
        ):
            # Poison allocator pool with non-zero bytes first to catch un-zeroed scale padding rows.
            m_pad = ((m + 3) & ~3) if sm == 12 else (((m + 127) // 128) * 128)
            poison = torch.full((m_pad * (n // 128),), 0x5A5A5A5A, dtype=torch.int32, device=dev)
            del poison

            gq, gs = fso.dense.linear_quantized(xq, dw, x_scale=sx, bias=bias_arg, activation=act_arg)
            gq_x, gs_x = fso.dense.linear_quantized(inp.x, dw, bias=bias_arg, activation=act_arg)
            assert_bit_exact(gq.view(torch.uint8), gq_x.view(torch.uint8), msg=f"lq q {tag} m={m}")
            assert_bit_exact(gs, gs_x, msg=f"lq s {tag} m={m}")

            # Mandatory pad-row zero-scale verification on BOTH SM120 (m_pad4) and SM100 (m_pad128).
            if m_pad > m:
                if sm == 12:
                    assert bool((gs[m:, :] == 0).all().item()), f"sm120 lq pad rows non-zero m={m} {tag}"
                else:
                    all_sf = _unpack_sm100_scales_u8(gs, 1, m_pad, n).squeeze(0)
                    assert bool((all_sf[m:, :] == 0).all().item()), f"sm100 lq pad rows non-zero m={m} {tag}"

            # Mandatory numerical parity against quantize_activation(linear) AND exact dequantized FP64 across ALL M.
            act_code = 1 if act_arg == "gelu_erf" else 0
            y_raw = ops.linear_mxfp8_raw(xq, dw.weight, sx, dw.scale, bias_arg, None, act_code)
            wq_ref, ws_ref = fso.dense.quantize_activation(y_raw)
            dq_got = _dequant_mxfp8_fp64(gq, gs, m, n, sm)
            dq_ref = _dequant_mxfp8_fp64(wq_ref, ws_ref, m, n, sm)
            assert_dequant_fp64_close(
                dq_got,
                dq_ref,
                max_rel_l2=5e-3,
                max_row_rel_l2=1.5e-2,
                min_cosine=0.9995,
                msg=f"lq deq vs q(lin) sm{sm} {tag} ({m},{n},{k})",
            )

            ref_math64 = acc_dq64
            if bias_arg is not None:
                ref_math64 = ref_math64 + bias_arg.to(torch.float64)
            if act_arg == "gelu_erf":
                ref_math64 = gelu_erf(ref_math64)
            assert_close(
                dq_got,
                ref_math64,
                dtype="mxfp8",
                min_cos=0.995,
                max_rel_l2=0.08,
                msg=f"lq deq vs exact fp64 sm{sm} {tag} ({m},{n},{k})",
            )

            # On SM120 for m > 64: bit-exact vs DP linear (accounting for Hybrid Stream-K when tiles > sm_count).
            if sm == 12 and m > 64:
                exact_default = bool(
                    torch.equal(gq.view(torch.uint8), wq_ref.view(torch.uint8)) and torch.equal(gs, ws_ref)
                )
                if not exact_default:
                    prev_sk = os.environ.get("FSO_DISABLE_STREAMK")
                    os.environ["FSO_DISABLE_STREAMK"] = "1"
                    fso_cfg._CFG = None
                    try:
                        y_dp = ops.linear_mxfp8_raw(xq, dw.weight, sx, dw.scale, bias_arg, None, act_code)
                        wq_dp, ws_dp = fso.dense.quantize_activation(y_dp)
                    finally:
                        if prev_sk is None:
                            os.environ.pop("FSO_DISABLE_STREAMK", None)
                        else:
                            os.environ["FSO_DISABLE_STREAMK"] = prev_sk
                        fso_cfg._CFG = None
                    assert_bit_exact(
                        gq.view(torch.uint8),
                        wq_dp.view(torch.uint8),
                        msg=f"sm120 lq!=q(dp_lin) {tag} ({m},{n},{k})",
                    )
                    assert_bit_exact(gs, ws_dp, msg=f"sm120 lq_s!=q(dp_lin) {tag} ({m},{n},{k})")


@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_dense_bsfp8_and_linear_bf16_multi_arch() -> None:
    """Verify BSFP8 (prepare_weight format='bsfp8', linear_fp8, linear_qx) & linear_bf16 across arches."""
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()

    # High-level BSFP8 prepare_weight + linear across sm90/sm100/sm120.
    for m, n, k in ((1, 256, 384), (16, 1280, 1024), (78, 2048, 1280), (256, 2048, 2048)):
        inp = make_dense_inputs(m, n, k, device=dev, seed=m * 17 + n * 3 + k, with_epilogue=True)
        dw = fso.dense.prepare_weight(inp.w, format="bsfp8")
        xq, sx = fso.dense.quantize_activation(inp.x)
        y1 = fso.dense.linear(inp.x, dw)
        y2 = fso.dense.linear(xq, dw, x_scale=sx)
        ref = ref_dense_linear(inp.x, inp.w)
        assert_close(y1, ref, dtype="fp8", min_cos=0.985, msg=f"bsfp8 high-level m={m} n={n} k={k}")
        assert_close(y1, y2, dtype="bf16", min_cos=0.999, msg=f"bsfp8 2b vs bf16x m={m}")

        if sm == 9:
            y_epi = fso.dense.linear(inp.x, dw, bias=inp.bias, residual=inp.residual, activation="gelu_erf")
            ref_epi = ref_dense_linear(
                inp.x, inp.w, bias=inp.bias, residual=inp.residual, activation="gelu_erf"
            )
            assert_close(y_epi, ref_epi, dtype="fp8", min_cos=0.985, msg=f"sm90 bsfp8 epi m={m}")

    if sm == 9:
        with pytest.raises(NotImplementedError):
            fso.dense.prepare_weight(torch.randn(128, 128, device=dev, dtype=torch.bfloat16), format="mxfp8")

    if sm == 12:
        # Low-level linear_fp8 / linear_qx / linear_bf16 + epilogue refusal on sm120 block-FP8.
        x = (torch.randn((64, 768), device=dev) * 0.1).bfloat16()
        w = (torch.randn((256, 768), device=dev) / (768 ** 0.5)).bfloat16()
        xq, sx = fso.compat.quantize_1x128_fp8(x, use_ue8m0=True)
        wq, sw = fso.compat.quantize_128x128_fp8(w, use_ue8m0=True)
        y_f32 = fso.compat.linear_fp8(xq, wq, sx, sw)
        y_qx = fso.compat.linear_qx(x, wq, sw)
        assert_bit_exact(y_f32, y_qx, msg="sm120 linear_qx != linear_fp8")
        assert_close(y_f32, ref_dense_linear(x, w), dtype="fp8", min_cos=0.985)

        b_e = torch.zeros(256, device=dev, dtype=torch.bfloat16)
        with pytest.raises(NotImplementedError, match="sm_120"):
            fso.compat.linear_fp8(xq, wq, sx, sw, bias=b_e)

        x_bf = (torch.randn((64, 778), device=dev) * 0.1).bfloat16()
        w_bf = (torch.randn((320, 778), device=dev) / (778 ** 0.5)).bfloat16()
        y_bf = fso.compat.linear_bf16(x_bf, w_bf)
        assert_close(y_bf, ref_dense_linear(x_bf, w_bf), dtype="bf16", min_cos=0.9999)


@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_dense_cudagraph_capture_and_mutation_replay() -> None:
    """Verify first-call CUDA Graph capture across small-M & prefill + linear_quantized with OOD mutation replay."""
    sm = arch_utils.current_sm_major()
    fmt = "bsfp8" if sm == 9 else "mxfp8"
    code = f"""
import math, sys, torch
import fish_scales_ops as fso
assert "cutlass" not in sys.modules
dev = torch.device("cuda:0")
sm = {sm}
fmt = {fmt!r}

for m, n, k in ((16, 1024, 1024), (182, 2048, 1280), (533, 5120, 1280)):
    torch.manual_seed(m * 1009 + n * 17 + k)
    x = (torch.randn(m, k, device=dev) * 0.1).bfloat16()
    w = (torch.randn(n, k, device=dev) / math.sqrt(k)).bfloat16()
    bias = (torch.randn(n, device=dev) * 0.25).bfloat16()
    res = (torch.randn(m, n, device=dev) * 0.25).bfloat16()
    dw = fso.dense.prepare_weight(w, format=fmt)
    xq, sx = fso.dense.quantize_activation(x)

    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            y1 = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
            y2 = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, activation="gelu_erf")
            if sm in (10, 12):
                gq, gs = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")
        y1.fill_(float("nan"))
        y2.fill_(float("nan"))
        if sm in (10, 12):
            gq.view(torch.uint8).fill_(0x7F)
            gs.fill_(0x5A5A5A5A)
        g.replay()
        s.synchronize()
    torch.cuda.current_stream(dev).wait_stream(s)

    r1 = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
    r2 = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, activation="gelu_erf")
    assert torch.equal(y1.view(torch.uint16), r1.view(torch.uint16)), f"cap y1 mismatch ({{m}},{{n}},{{k}})"
    assert torch.equal(y2.view(torch.uint16), r2.view(torch.uint16)), f"cap y2 mismatch ({{m}},{{n}},{{k}})"
    if sm in (10, 12):
        rq, rs = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")
        assert torch.equal(gq.view(torch.uint8), rq.view(torch.uint8)), f"cap gq mismatch ({{m}},{{n}},{{k}})"
        assert torch.equal(gs, rs), f"cap gs mismatch ({{m}},{{n}},{{k}})"

    # Snapshot pre-mutation outputs, then mutate x, bias, AND residual in-place to OOD values.
    pre_y1 = y1.clone()
    pre_y2 = y2.clone()
    pre_gq = gq.clone() if sm in (10, 12) else None

    x.copy_((torch.randn_like(x) * 37.5 - 12.25).bfloat16())
    bias.copy_((torch.randn_like(bias) * 19.0 + 3.0).bfloat16())
    res.copy_((torch.randn_like(res) * 23.0 - 7.0).bfloat16())
    xq_n, sx_n = fso.dense.quantize_activation(x)
    xq.copy_(xq_n)
    sx.copy_(sx_n)

    with torch.cuda.stream(s):
        g.replay()
        s.synchronize()
    torch.cuda.current_stream(dev).wait_stream(s)

    r1_new = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
    r2_new = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, activation="gelu_erf")
    assert not torch.equal(pre_y1.view(torch.uint16), y1.view(torch.uint16)), f"stale y1 ({{m}},{{n}},{{k}})"
    assert not torch.equal(pre_y2.view(torch.uint16), y2.view(torch.uint16)), f"stale y2 ({{m}},{{n}},{{k}})"
    assert torch.isfinite(y1.float()).all() and torch.isfinite(y2.float()).all()
    assert torch.equal(y1.view(torch.uint16), r1_new.view(torch.uint16)), f"ood replay y1 mismatch ({{m}},{{n}},{{k}})"
    assert torch.equal(y2.view(torch.uint16), r2_new.view(torch.uint16)), f"ood replay y2 mismatch ({{m}},{{n}},{{k}})"
    if sm in (10, 12):
        rq_new, rs_new = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")
        assert not torch.equal(pre_gq.view(torch.uint8), gq.view(torch.uint8)), f"stale gq ({{m}},{{n}},{{k}})"
        assert torch.isfinite(gq.float()).all()
        assert torch.equal(gq.view(torch.uint8), rq_new.view(torch.uint8)), f"ood replay gq mismatch ({{m}},{{n}},{{k}})"
        assert torch.equal(gs, rs_new), f"ood replay gs mismatch ({{m}},{{n}},{{k}})"

    del g, dw, x, w, bias, res, xq, sx, y1, y2, pre_y1, pre_y2, r1, r2, r1_new, r2_new
    if sm in (10, 12):
        del gq, gs, pre_gq, rq, rs, rq_new, rs_new
    torch.cuda.empty_cache()

assert "cutlass" not in sys.modules
print("DENSE_CUDAGRAPH_OK")
"""
    env = dict(os.environ)
    pp = env.get("PYTHONPATH", "")
    py_dir = str(_REPO_ROOT / "python")
    if py_dir not in pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{py_dir}{os.pathsep}{pp}" if pp else py_dir
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, f"Dense CUDA graph child failed:\n{proc.stdout}\n{proc.stderr}"
    assert "DENSE_CUDAGRAPH_OK" in proc.stdout


@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_dense_k0_and_sm100_linear_fp8_misaligned_residual() -> None:
    """Regression tests for K==0 across dense entrypoints and SM100 linear_fp8 misaligned residual guard."""
    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()
    m, n = 8, 128

    def _poison_allocator() -> None:
        p_bf = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
        p_u8 = torch.full((m, n), 0x7F, dtype=torch.uint8, device=dev)
        p_i32 = torch.full((((m + 127) // 128) * 128 * (n // 128),), 0x5A5A5A5A, dtype=torch.int32, device=dev)
        del p_bf, p_u8, p_i32

    # 1. linear_bf16(K=0) must return exact zeros across every architecture.
    _poison_allocator()
    y_bf0 = ops.linear_bf16(
        torch.empty((m, 0), dtype=torch.bfloat16, device=dev),
        torch.empty((n, 0), dtype=torch.bfloat16, device=dev),
    )
    assert y_bf0.shape == (m, n) and y_bf0.dtype == torch.bfloat16
    assert_bit_exact(y_bf0, torch.zeros((m, n), dtype=torch.bfloat16, device=dev), msg="linear_bf16 K=0")

    # 2. K == 0 on linear_fp8 & Blackwell MXFP8 entrypoints must either return exact zeros
    #    or raise an explicit RuntimeError (NEVER crash with TVM-FFI ValueError or uninitialized NaNs).
    k0_cases: list[tuple[str, object, tuple[int, int]]] = [
        (
            "linear_fp8(K=0)",
            lambda: ops.linear_fp8(
                torch.empty((m, 0), dtype=torch.float8_e4m3fn, device=dev),
                torch.empty((n, 0), dtype=torch.float8_e4m3fn, device=dev),
                torch.empty((m, 0), dtype=torch.float32, device=dev),
                torch.empty((1, 0), dtype=torch.float32, device=dev),
            ),
            (m, n),
        ),
    ]
    if sm in (10, 12):
        s_rows = ((m + 3) & ~3) if sm == 12 else (((m + 127) // 128) * 128)
        k0_cases.extend(
            [
                (
                    "linear_mxfp8_raw(K=0)",
                    lambda: ops.linear_mxfp8_raw(
                        torch.empty((m, 0), dtype=torch.float8_e4m3fn, device=dev),
                        torch.empty((n, 0), dtype=torch.float8_e4m3fn, device=dev),
                        torch.empty((s_rows, 0), dtype=torch.int32, device=dev),
                        torch.empty((n, 0), dtype=torch.int32, device=dev),
                    ),
                    (m, n),
                ),
                (
                    "linear_mxfp8_quantized_raw(K=0)",
                    lambda: ops.linear_mxfp8_quantized_raw(
                        torch.empty((m, 0), dtype=torch.float8_e4m3fn, device=dev),
                        torch.empty((n, 0), dtype=torch.float8_e4m3fn, device=dev),
                        torch.empty((s_rows, 0), dtype=torch.int32, device=dev),
                        torch.empty((n, 0), dtype=torch.int32, device=dev),
                    ),
                    (m, n),
                ),
            ]
        )
    if sm == 12:
        # linear_mxfp8_bf16x is the sm_120 bf16-x entry. On sm_100/sm_103 it refuses every call with "the
        # current device is not sm_120/sm_121" (contracts/0.3.0/arch_matrix_sm100.json records this), so
        # there is no K == 0 path to test there.
        k0_cases.append(
            (
                "linear_mxfp8_bf16x(K=0)",
                lambda: ops.linear_mxfp8_bf16x(
                    torch.empty((m, 0), dtype=torch.bfloat16, device=dev),
                    torch.empty((n, 0), dtype=torch.float8_e4m3fn, device=dev),
                    torch.empty((n, 0), dtype=torch.int32, device=dev),
                ),
                (m, n),
            )
        )

    for label, fn, exp_shape in k0_cases:
        _poison_allocator()
        try:
            res = fn()
            torch.cuda.synchronize(dev)
        except RuntimeError as exc:
            assert re.search(
                r"\bK\b|k\s*==?\s*0|multiple of 128|empty",
                str(exc),
                flags=re.IGNORECASE,
            ), f"{label}: unexpected RuntimeError message: {exc}"
            continue
        except ValueError as exc:
            raise AssertionError(f"{label} crashed with TVM-FFI/stride ValueError instead of clean K=0 handling: {exc}") from exc

        if isinstance(res, tuple):
            q_out, s_out = res
            assert tuple(q_out.shape) == exp_shape and q_out.dtype == torch.float8_e4m3fn, f"{label}: bad q shape/dtype"
            q_exp, s_exp = fso.dense.quantize_activation(torch.zeros(exp_shape, dtype=torch.bfloat16, device=dev))
            assert_bit_exact(q_out.view(torch.uint8), q_exp.view(torch.uint8), msg=f"{label} q_out")
            assert_bit_exact(s_out, s_exp, check_stride=True, msg=f"{label} s_out")
        else:
            assert tuple(res.shape) == exp_shape and res.dtype == torch.bfloat16, f"{label}: bad shape/dtype"
            assert_bit_exact(res, torch.zeros(exp_shape, dtype=torch.bfloat16, device=dev), msg=label)

    # 3. SM100 linear_fp8 misaligned residual (ptr % 16 != 0) must raise NotImplementedError, NOT cudaErrorMisalignedAddress.
    if sm == 10:
        m_a, n_a, k_a = 256, 256, 256
        inp = make_dense_inputs(m_a, n_a, k_a, device=dev, seed=8123, mode="normal", with_epilogue=True)
        xq, sx = ops.quantize_1x128(inp.x, True)
        wq, sw = ops.quantize_128x128(inp.w, True)
        r_buf = torch.empty(m_a * n_a + 4, dtype=torch.bfloat16, device=dev)
        r_odd = r_buf[1 : 1 + m_a * n_a].view(m_a, n_a)
        r_odd.copy_(inp.residual)
        assert r_odd.is_contiguous() and (r_odd.data_ptr() % 16) != 0

        with pytest.raises(NotImplementedError, match="16-byte aligned"):
            ops.linear_fp8(xq, wq, sx, sw, inp.bias, r_odd, 1)

        # Verify CUDA context remains clean and unpoisoned after refusal.
        y_ok = ops.linear_fp8(xq, wq, sx, sw, inp.bias, inp.residual, 1)
        torch.cuda.synchronize(dev)
        ref_ok = ref_dense_linear(inp.x, inp.w, bias=inp.bias, residual=inp.residual, activation="gelu_erf")
        assert_close(y_ok, ref_ok, dtype="fp8", min_cos=0.985, msg="sm100 linear_fp8 after misaligned refusal")


@pytest.mark.ref_030
@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_dense_parity_vs_030(fso_030_session: Fso030Session) -> None:
    """Compare V2 dense GEMM & exact epilogues against fish-scales-ops 0.3.0."""
    use_excl = fso_030_session.exclusive_mode
    dev = torch.device("cpu") if use_excl else torch.device("cuda:0")
    sm = arch_utils.current_sm_major()
    fmt = "bsfp8" if sm == 9 else "mxfp8"

    def _run_030_dense(fso_030, payload):
        out = {}
        sm_030 = int(payload["sm"])
        fmt_030 = "bsfp8" if sm_030 == 9 else "mxfp8"
        for key, item in payload["cases"].items():
            dw = fso_030.dense.prepare_weight(item["w"], format=fmt_030)
            y = fso_030.dense.linear(
                item["x"],
                dw,
                bias=item.get("bias"),
                residual=item.get("residual"),
                activation=item.get("activation"),
            )
            out[key] = y
        return out

    cases = {}
    for m, n, k in ((1, 1280, 1280), (7, 2560, 4096), (32, 2048, 2048), (129, 5120, 1280)):
        inp = make_dense_inputs(m, n, k, device=dev, seed=m * 31 + n + k, mode="normal", with_epilogue=True)
        cases[f"norm_{m}_{n}_{k}"] = {"x": inp.x, "w": inp.w, "bias": inp.bias, "residual": inp.residual, "activation": "gelu_erf"}

    if sm in (10, 12):
        exact = make_dense_inputs(7, 2560, 4096, device=dev, seed=991, mode="exact", with_epilogue=True)
        cases["exact_7_2560_4096"] = {
            "x": exact.x,
            "w": exact.w,
            "bias": exact.bias,
            "residual": exact.residual,
            "activation": "gelu_erf",
        }

    ref = fso_030_session.run(_run_030_dense, {"sm": sm, "cases": cases}, auto_cuda=use_excl)
    if use_excl:
        v2_outs = fso_030_session.run_v2(_run_030_dense, {"sm": sm, "cases": cases}, auto_cuda=True)
    else:
        v2_outs = {}
        for key, item in cases.items():
            dw = fso.dense.prepare_weight(item["w"], format=fmt)
            v2_outs[key] = fso.dense.linear(
                item["x"],
                dw,
                bias=item.get("bias"),
                residual=item.get("residual"),
                activation=item.get("activation"),
            )

    for key, y in v2_outs.items():
        if key.startswith("exact_"):
            assert_bit_exact(y, ref[key], msg=key)
        else:
            assert_close(y, ref[key], dtype="bf16", min_cos=0.999, max_rel_l2=0.05, msg=key)
