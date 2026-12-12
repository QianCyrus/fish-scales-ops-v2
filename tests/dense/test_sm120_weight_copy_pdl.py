"""SM120 small-M dense: no pre-wait weight read when the op copies W / SW for the call.

The sm120 small-M kernels (kernels/sm120/dense_smallm.py) preload W / SW before griddepcontrol.wait. That is only
safe if W / SW were not written by the immediately preceding kernel. The raw entries make a copy themselves in two
cases: W is non-contiguous (``w_fp8.contiguous()``), or SW is a 2-D view that is neither contiguous nor
N-fastest (``sw.t().contiguous().t()``). In both cases the copy kernel is the immediate predecessor, so the op must
launch the small-M kernel with pdl = 0. Entry points covered:
  * ``torch.ops.fish_scales_ops.linear_mxfp8_raw`` and ``linear_mxfp8_bf16x`` (bf16x small-M kernel);
  * the bf16x -> raw fallback (x 8-byte but not 16-byte aligned: x is quantized, then the raw small-M kernel runs; the
    "copied" fact has to be carried into the raw call);
  * the 0.3.0-compatible Python API ``fish_scales_ops.compat.linear_mxfp8`` (must not copy W itself, or the op
    cannot see the copy).

Each case is checked with PDL enabled, eager and CUDA-graph replay:
  * the output is bit-exact against the copy-free call (canonical W / SW);
  * the pdl argument recorded at the small-M launch is 0 for the copy cases and the default flag otherwise.
A non-canonical SW is rejected by the public ops before any copy (``raw_flat_i32``), so that case calls the backend
methods directly; the public-op rejection is asserted as well.
"""
from __future__ import annotations

import pytest
import torch

import fish_scales_ops as fso
import fish_scales_ops.compat as compat
from fish_scales_ops._ops.dense import sm120 as sm120_mod
from fish_scales_ops._ops.dense.base import DenseBase, dense_pdl_flag, raw_flat_i32

SHAPES = ((1, 2048, 4096), (4, 2560, 4096), (16, 2048, 2048))  # (M, N, K); each must route to sm120.smallm


def _tuning():
    return sm120_mod.get_tuning_table(12)


class _PdlSpy:
    """Wraps sm120_mod.get_kernel; records the trailing pdl argument of every dense_smallm_* launch."""

    def __init__(self, real):
        self.real = real
        self.calls: list[tuple[str, int]] = []

    def __call__(self, name, arch):
        k = self.real(name, arch)
        if not name.startswith("dense_smallm"):
            return k

        def launch(*args):
            self.calls.append((name, int(args[-1])))
            return k(*args)

        return launch


def _noncontig_w(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    buf = torch.zeros((n, 2 * k), dtype=torch.uint8, device=w.device)
    buf[:, :k].copy_(w.view(torch.uint8))
    out = buf.view(torch.float8_e4m3fn)[:, :k]
    assert not out.is_contiguous()
    return out


def _noncanonical_sw(sw: torch.Tensor, n: int, kb: int) -> torch.Tensor:
    flat = raw_flat_i32(sw)[: n * kb].view(kb, n)  # memory order [K/128][N]
    buf = torch.zeros((kb, 2 * n), dtype=torch.int32, device=sw.device)
    buf[:, :n].copy_(flat)
    out = buf[:, :n].t()  # [N, K/128], strides (1, 2N): neither contiguous nor transpose-contiguous
    assert not out.is_contiguous() and not out.t().is_contiguous()
    return out


def _run_eager_and_graph(fn):
    y = fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        gy = fn()
    outs = []
    for _ in range(3):
        gy.zero_()
        g.replay()
        torch.cuda.synchronize()
        outs.append(gy.clone())
    return y, outs


@pytest.mark.sm120
@pytest.mark.parametrize("m,n,k", SHAPES)
def test_sm120_smallm_no_prewait_read_of_copied_weights(monkeypatch, m: int, n: int, k: int) -> None:
    dev = torch.device("cuda:0")
    ops = torch.ops.fish_scales_ops
    backend = DenseBase.for_device(dev, "fish_scales_ops::linear_mxfp8_raw")
    assert sm120_mod.select_dense_family(m, n, k, bf16x=False, quantized=False, ctx=backend.ctx) == "sm120.smallm"
    assert sm120_mod.select_dense_family(m, n, k, bf16x=True, quantized=False, ctx=backend.ctx) == "sm120.smallm"
    default_pdl = dense_pdl_flag(_tuning()["families"]["dense_smallm"])

    g = torch.Generator(device="cpu").manual_seed(m * 131 + n + k)
    w = (torch.randn((n, k), generator=g) / k ** 0.5).to(torch.bfloat16).to(dev)
    x = (torch.randn((m, k), generator=g) * 0.5).to(torch.bfloat16).to(dev)
    dw = fso.dense.prepare_weight(w, format="mxfp8")
    xq, sx = fso.dense.quantize_activation(x)
    xbuf = torch.empty(m * k + 8, dtype=torch.bfloat16, device=dev)
    x8 = xbuf[4:4 + m * k].view(m, k)  # 8-byte but not 16-byte aligned -> bf16x falls back to quantize + raw
    x8.copy_(x)
    assert x8.is_contiguous() and x8.data_ptr() % 16 == 8
    kb = k // 128
    w_nc = _noncontig_w(dw.weight)
    sw_nc = _noncanonical_sw(dw.scale, n, kb)

    spy = _PdlSpy(sm120_mod.get_kernel)
    monkeypatch.setattr(sm120_mod, "get_kernel", spy)

    pq, pb = "dense_smallm_prequant", "dense_smallm_bf16x"
    cases = {
        # name: (callable, expected pdl at the small-M launch, expected small-M kernel family)
        "raw_ref": (lambda: ops.linear_mxfp8_raw(xq, dw.weight, sx, dw.scale), default_pdl, pq),
        "raw_w_noncontig": (lambda: ops.linear_mxfp8_raw(xq, w_nc, sx, dw.scale), 0, pq),
        "raw_sw_noncanonical": (
            lambda: backend.linear_mxfp8_raw(xq, dw.weight, sx, sw_nc, None, None, 0, 0, 0, m, n, k), 0, pq),
        "compat_ref": (lambda: compat.linear_mxfp8(xq, dw.weight, sx, dw.scale), default_pdl, pq),
        "compat_w_noncontig": (lambda: compat.linear_mxfp8(xq, w_nc, sx, dw.scale), 0, pq),
        "bf16x_ref": (lambda: ops.linear_mxfp8_bf16x(x, dw.weight, dw.scale), default_pdl, pb),
        "bf16x_w_noncontig": (lambda: ops.linear_mxfp8_bf16x(x, w_nc, dw.scale), 0, pb),
        "bf16x_sw_noncanonical": (lambda: backend.linear_mxfp8_bf16x(x, dw.weight, sw_nc, None, None, 0), 0, pb),
        "fallback_ref": (lambda: ops.linear_mxfp8_bf16x(x8, dw.weight, dw.scale), default_pdl, pq),
        "fallback_w_noncontig": (lambda: ops.linear_mxfp8_bf16x(x8, w_nc, dw.scale), 0, pq),
        "fallback_sw_noncanonical": (lambda: backend.linear_mxfp8_bf16x(x8, dw.weight, sw_nc, None, None, 0), 0, pq),
    }
    res = {}
    for name, (fn, want, fam) in cases.items():
        spy.calls.clear()
        y, gys = _run_eager_and_graph(fn)
        assert spy.calls, f"{name}: no dense_smallm launch recorded"
        assert all(nm.startswith(fam) for nm, _ in spy.calls), f"{name}: small-M kernels {spy.calls}, expected {fam}*"
        assert {p for _, p in spy.calls} == {want}, f"{name}: smallm pdl {spy.calls} != {want}"
        for i, gy in enumerate(gys):
            assert torch.equal(gy.view(torch.uint16), y.view(torch.uint16)), f"{name}: graph replay {i} != eager"
        res[name] = y
    for fam, copies in (("raw", ("w_noncontig", "sw_noncanonical")), ("compat", ("w_noncontig",)),
                        ("bf16x", ("w_noncontig", "sw_noncanonical")), ("fallback", ("w_noncontig", "sw_noncanonical"))):
        ref = res[f"{fam}_ref"]
        for case in copies:
            got = res[f"{fam}_{case}"]
            assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16)), f"{fam}_{case} != copy-free result"
    assert torch.equal(res["compat_ref"].view(torch.uint16), res["raw_ref"].view(torch.uint16)), "compat != raw op"

    # The public ops reject a non-canonical SW before any copy (so only direct backend calls reach that copy).
    with pytest.raises(ValueError):
        ops.linear_mxfp8_raw(xq, dw.weight, sx, sw_nc)
    with pytest.raises(ValueError):
        ops.linear_mxfp8_bf16x(x, dw.weight, sw_nc)
