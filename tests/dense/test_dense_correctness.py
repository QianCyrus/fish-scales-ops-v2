"""Correctness, epilogue bit-identity, OOD, CUDA-Graph, and 0.3.0 parity tests for dense GEMMs."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import fish_scales_ops as fso
from tests.utils import arch as arch_utils
from tests.utils.check import assert_bit_exact, assert_close
from tests.utils.inputs import make_dense_inputs
from tests.utils.refs import ref_dense_linear
from tests.utils.subproc_030 import Fso030Session

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.sm100
@pytest.mark.sm120
def test_dense_mxfp8_smallm_and_prefill_blackwell() -> None:
    """Verify fso.dense.linear (bf16x and 2b) across decode small-M and prefill shapes."""
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()
    shapes = (
        (0, 256, 256),
        (1, 2560, 4096),
        (4, 6144, 2560),
        (7, 1280, 5120),
        (16, 2048, 2048),
        (48, 2560, 4096),
        (64, 2560, 4096),
        (78, 1280, 5120),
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
    """Verify fso.dense.linear_quantized matches quantize_activation(linear) and zeros pad rows."""
    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()

    for m, n, k in ((1, 1280, 1280), (7, 1280, 5120), (78, 5120, 1280), (129, 2048, 1280)):
        inp = make_dense_inputs(m, n, k, device=dev, seed=m * 101 + n * 7 + k, mode="normal", with_epilogue=True)
        dw = fso.dense.prepare_weight(inp.w, format="mxfp8")
        xq, sx = fso.dense.quantize_activation(inp.x)

        for tag, bias_arg, act_arg in (
            ("id", None, None),
            ("bias", inp.bias, None),
            ("gelu", None, "gelu_erf"),
            ("bias_gelu", inp.bias, "gelu_erf"),
        ):
            gq, gs = fso.dense.linear_quantized(xq, dw, x_scale=sx, bias=bias_arg, activation=act_arg)
            gq_x, gs_x = fso.dense.linear_quantized(inp.x, dw, bias=bias_arg, activation=act_arg)
            assert_bit_exact(gq.view(torch.uint8), gq_x.view(torch.uint8), msg=f"lq q {tag} m={m}")
            assert_bit_exact(gs, gs_x, msg=f"lq s {tag} m={m}")
            if sm == 12:
                m_pad = (m + 3) & ~3
                if m_pad > m:
                    assert bool((gs[m:, :] == 0).all()), f"lq padded rows non-zero m={m}"
                if m > 64:
                    y_raw = ops.linear_mxfp8_raw(
                        xq, dw.weight, sx, dw.scale, bias_arg, None, 1 if act_arg == "gelu_erf" else 0
                    )
                    wq_ref, ws_ref = fso.dense.quantize_activation(y_raw)
                    assert_bit_exact(gq.view(torch.uint8), wq_ref.view(torch.uint8), msg=f"lq!=q(lin) {tag} m={m}")
                    assert_bit_exact(gs, ws_ref, msg=f"lq_s!=q(lin) {tag} m={m}")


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
    """Verify first-call CUDA Graph capture in fresh subprocess and in-place mutation replay."""
    sm = arch_utils.current_sm_major()
    fmt = "bsfp8" if sm == 9 else "mxfp8"
    code = f"""
import sys, torch
import fish_scales_ops as fso
assert "cutlass" not in sys.modules
dev = torch.device("cuda:0")
x = (torch.randn(16, 1024, device=dev) * 0.1).bfloat16()
w = (torch.randn(1024, 1024, device=dev) / 32.0).bfloat16()
bias = torch.randn(1024, device=dev, dtype=torch.bfloat16)
res = torch.randn(16, 1024, device=dev, dtype=torch.bfloat16)
dw = fso.dense.prepare_weight(w, format={fmt!r})
xq, sx = fso.dense.quantize_activation(x)

g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(device=dev)
s.wait_stream(torch.cuda.current_stream(dev))
with torch.cuda.stream(s):
    with torch.cuda.graph(g):
        y1 = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
        y2 = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, activation="gelu_erf")
    y1.fill_(float("nan"))
    y2.fill_(float("nan"))
    g.replay()
    s.synchronize()
torch.cuda.current_stream(dev).wait_stream(s)

r1 = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
r2 = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, activation="gelu_erf")
assert torch.equal(y1, r1) and torch.equal(y2, r2)

# Mutate inputs in-place and replay.
x.copy_(torch.randn_like(x) * 0.5 + 0.1)
xq_n, sx_n = fso.dense.quantize_activation(x)
xq.copy_(xq_n)
sx.copy_(sx_n)
with torch.cuda.stream(s):
    g.replay()
    s.synchronize()
r1_new = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
r2_new = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, activation="gelu_erf")
assert torch.equal(y1, r1_new) and torch.equal(y2, r2_new)
assert "cutlass" not in sys.modules
print("DENSE_CUDAGRAPH_OK")
"""
    env = dict(os.environ)
    pp = env.get("PYTHONPATH", "")
    py_dir = str(_REPO_ROOT / "python")
    if py_dir not in pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{py_dir}{os.pathsep}{pp}" if pp else py_dir
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"Dense CUDA graph child failed:\n{proc.stdout}\n{proc.stderr}"
    assert "DENSE_CUDAGRAPH_OK" in proc.stdout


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
