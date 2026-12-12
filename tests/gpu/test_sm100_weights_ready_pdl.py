"""SM100 (B300) dense PDL weights-ready hazard tests (eager + CUDA Graph replay + stress).

On sm_100 / sm_103, the dense GEMM kernels prefetch W / SW via TMA before ``griddepcontrol.wait`` when:
  * ``kind in ("sk", "sp")`` (``kernels/sm100/smallm_gemm.py``): ``wf_stages > 0`` (set when ``weights_ready=True``);
  * ``kind == "peak"`` or ``qout`` (``kernels/sm100/bs_gemm.py``): ``pdl >= 2`` (set when ``weights_ready=True``
    and ``K >= 512``).

If an entrypoint enqueues an async D2D ``.contiguous()`` copy of ``w_fp8`` or ``sw_int32`` on the current CUDA
stream right before the GEMM, launching with ``weights_ready=True`` lets the GEMM's pre-wait TMA prefetch race with
the copy kernel under PDL.

This test verifies on B300 (PDL=ON, eager + CUDA Graph replay + stress loop) across all 4 SM100 dense kernel
families (``sk``, ``sp``, ``peak``, ``qout``) and all SM100 dense entrypoints (``linear_mxfp8_raw``,
``compat.linear_mxfp8``, ``linear_mxfp8_quantized_raw``, ``dense_linear_quantized``, ``ops.linear_fp8``,
``compat.linear_fp8``, ``compat.linear_bf16``):
  * Contiguous ``w_fp8`` + contiguous (or 2-D N-fastest) ``sw_int32`` keep ``weights_ready=True`` and full
    pre-wait prefetch (``wf_stages > 0`` or ``pdl == 2``) -- zero hot-path overhead.
  * Non-contiguous ``w_fp8`` and 1-D strided ``sw_int32`` route with ``weights_ready=False`` and zero pre-wait
    prefetch (``wf_stages == 0`` for ``sk``/``sp``, ``pdl == 1`` for ``peak``/``qout``), matching the contiguous
    reference bit-for-bit in eager mode, CUDA Graph replay, and a multi-iteration overwrite stress loop.
  * Non-canonical 2-D ``sw_int32`` is still rejected with ``ValueError`` (transpose-corruption guard preserved).
  * Negative control: verifies that contiguous calls DO exercise ``wf_stages > 0`` / ``pdl == 2`` (and fails on
    unpatched ``5fcc850`` where copied W/SW still launch with ``wf_stages > 0`` / ``pdl == 2``).
"""
from __future__ import annotations

import os
import pytest
import torch

import fish_scales_ops as fso
import fish_scales_ops._core.config as cfg_mod
import fish_scales_ops.compat as compat
from fish_scales_ops._ops.dense import sm100 as sm100_mod
from fish_scales_ops._ops.dense.base import DenseBase, dense_pdl_flag

pytestmark = pytest.mark.sm100

# Shapes covering all 3 _launch_dense_mxfp8 kernel kinds (sk, sp 1-SM, sp 2-SM, peak) with N % 128 == 0 and K >= 512.
DENSE_SHAPES = (
    (4, 2048, 4096, "sk"),
    (16, 2048, 1024, "sp"),
    (64, 4096, 2048, "sp"),
    (512, 2048, 1024, "peak"),
)


class _Sm100LaunchSpy:
    """Records both ``weights_ready`` passed to _launch_dense_mxfp8(_qout) and low-level kernel (kname, wf, pdl)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.ready_calls: list[tuple[str, bool]] = []
        self.kernel_calls: list[tuple[str, str, int, int]] = []  # (kname, kind, wf_stages_or_-1, pdl_arg)

        real_get_kernel = sm100_mod.get_kernel

        def spy_get_kernel(name: str, arch: int):
            fn = real_get_kernel(name, arch)
            if not name.startswith(("sm100_sk_", "sm100_sp_", "sm100_peak_", "sm100_qout_")):
                return fn

            def wrapped(*args):
                if name.startswith("sm100_sk_"):
                    self.kernel_calls.append((name, "sk", int(args[-2]), int(args[-1])))
                elif name.startswith("sm100_sp_"):
                    self.kernel_calls.append((name, "sp", int(args[-3]), int(args[-1])))
                elif name.startswith("sm100_peak_"):
                    self.kernel_calls.append((name, "peak", -1, int(args[-1])))
                else:
                    self.kernel_calls.append((name, "qout", -1, int(args[-1])))
                return fn(*args)

            return wrapped

        monkeypatch.setattr(sm100_mod, "get_kernel", spy_get_kernel)

        real_launch = sm100_mod.DenseSM100._launch_dense_mxfp8
        real_qout = sm100_mod.DenseSM100._launch_dense_mxfp8_qout

        def spy_launch(self_obj, *args, weights_ready: bool = True, **kwargs):
            self.ready_calls.append(("dense", bool(weights_ready)))
            return real_launch(self_obj, *args, weights_ready=weights_ready, **kwargs)

        def spy_qout(self_obj, *args, **kwargs):
            self.ready_calls.append(("qout", bool(kwargs.get("weights_ready", True))))
            return real_qout(self_obj, *args, **kwargs)

        monkeypatch.setattr(sm100_mod.DenseSM100, "_launch_dense_mxfp8", spy_launch)
        monkeypatch.setattr(sm100_mod.DenseSM100, "_launch_dense_mxfp8_qout", spy_qout)

    def clear(self) -> None:
        self.ready_calls.clear()
        self.kernel_calls.clear()


def _noncontig_w(w: torch.Tensor, col_offset: int = 0) -> torch.Tensor:
    n, k = w.shape
    buf = torch.zeros((n, 2 * k + col_offset), dtype=torch.uint8, device=w.device)
    buf[:, col_offset : col_offset + k].copy_(w.view(torch.uint8))
    out = buf.view(torch.float8_e4m3fn)[:, col_offset : col_offset + k]
    assert not out.is_contiguous()
    return out


def _strided_1d_sw(sw: torch.Tensor, elem_offset: int = 0) -> torch.Tensor:
    flat = sw.reshape(-1)
    buf = torch.zeros((flat.numel() * 2 + elem_offset,), dtype=torch.int32, device=sw.device)
    buf[elem_offset : elem_offset + flat.numel() * 2 : 2].copy_(flat)
    out = buf[elem_offset : elem_offset + flat.numel() * 2 : 2]
    assert out.dim() == 1 and not out.is_contiguous()
    return out


def _noncanonical_2d_sw(sw: torch.Tensor, n: int, kb: int) -> torch.Tensor:
    flat = sw.reshape(kb, n)
    buf = torch.zeros((kb, 2 * n), dtype=torch.int32, device=sw.device)
    buf[:, :n].copy_(flat)
    out = buf[:, :n].t()
    assert not out.is_contiguous() and not out.t().is_contiguous()
    return out


def _assert_bit_exact(actual: torch.Tensor, ref: torch.Tensor, msg: str) -> None:
    assert actual.shape == ref.shape and actual.dtype == ref.dtype, f"{msg}: meta mismatch"
    if actual.element_size() == 2:
        assert torch.equal(actual.view(torch.uint16), ref.view(torch.uint16)), msg
    elif actual.element_size() == 1:
        assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8)), msg
    else:
        assert torch.equal(actual.view(torch.int32), ref.view(torch.int32)), msg


def _run_eager_and_graph(fn, replays: int = 4):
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
    for _ in range(replays):
        if isinstance(gy, tuple):
            for t in gy:
                t.zero_()
            g.replay()
            torch.cuda.synchronize()
            outs.append(tuple(t.clone() for t in gy))
        else:
            gy.zero_()
            g.replay()
            torch.cuda.synchronize()
            outs.append(gy.clone())
    return y, outs


def _assert_spy_state(
    spy: _Sm100LaunchSpy,
    *,
    label: str,
    want_kind: str,
    want_ready: bool,
    pdl_on: bool,
) -> None:
    assert spy.ready_calls, f"{label}: no SM100 dense launch recorded"
    assert {r for _, r in spy.ready_calls} == {want_ready}, (
        f"{label}: weights_ready={spy.ready_calls}, expected {want_ready}"
    )
    assert spy.kernel_calls, f"{label}: no SM100 kernel launch recorded"
    kinds = {k for _, k, _, _ in spy.kernel_calls}
    assert kinds == {want_kind}, f"{label}: kernel kinds={spy.kernel_calls}, expected {want_kind}"
    for kname, kind, wf, pdl_arg in spy.kernel_calls:
        if not pdl_on:
            assert pdl_arg == 0, f"{label} ({kname}): expected pdl=0 with PDL off, got {pdl_arg}"
            if kind in ("sk", "sp"):
                assert wf == 0, f"{label} ({kname}): expected wf=0 with PDL off, got {wf}"
            continue
        if kind in ("sk", "sp"):
            assert pdl_arg == 1, f"{label} ({kname}): expected pdl=1, got {pdl_arg}"
            if want_ready:
                assert wf > 0, f"{label} ({kname}): negative control failed; expected wf > 0 when weights_ready=True"
            else:
                assert wf == 0, f"{label} ({kname}): pre-wait weight prefetch stayed enabled (wf={wf})!"
        else:
            want_pdl = 2 if want_ready else 1
            assert pdl_arg == want_pdl, (
                f"{label} ({kname}): expected pdl={want_pdl} (weights_ready={want_ready}), got {pdl_arg}"
            )


def _ensure_pdl_on(monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.delenv("FSO_DISABLE_PDL", raising=False)
    monkeypatch.setattr(cfg_mod, "_CFG", None)
    tuning = sm100_mod.get_tuning_table(10)
    assert dense_pdl_flag(tuning["families"]["dense_smallm"]) == 1
    assert dense_pdl_flag(tuning["families"]["dense_mxfp8"]) == 1
    return True


@pytest.mark.parametrize("m,n,k,want_kind", DENSE_SHAPES)
def test_sm100_mxfp8_and_fp8_weights_ready_pdl(
    monkeypatch: pytest.MonkeyPatch, m: int, n: int, k: int, want_kind: str
) -> None:
    pdl_on = _ensure_pdl_on(monkeypatch)
    dev = torch.device("cuda:0")
    ops = torch.ops.fish_scales_ops

    g = torch.Generator(device="cpu").manual_seed(m * 131 + n * 7 + k)
    w_bf16 = (torch.randn((n, k), generator=g) / (k**0.5)).to(torch.bfloat16).to(dev)
    x_bf16 = (torch.randn((m, k), generator=g) * 0.5).to(torch.bfloat16).to(dev)

    # MXFP8 tensors
    dw = fso.dense.prepare_weight(w_bf16, format="mxfp8")
    xq_mx, sx_mx = fso.dense.quantize_activation(x_bf16)
    kb = k // 128
    w_mx_nc = _noncontig_w(dw.weight, col_offset=0)
    w_mx_nc_unaligned = _noncontig_w(dw.weight, col_offset=1)
    sw_mx_1d_nc = _strided_1d_sw(dw.scale, elem_offset=0)
    sw_mx_1d_nc_unaligned = _strided_1d_sw(dw.scale, elem_offset=1)
    sw_mx_2d_t = dw.scale.view(kb, n).t()
    sw_mx_2d_bad = _noncanonical_2d_sw(dw.scale, n, kb)

    # Block-FP8 (1x128 / 128x128) tensors
    wq_fp8, sw_fp8_f32 = compat.quantize_128x128_fp8(w_bf16, use_ue8m0=True)
    sw_fp8_i32 = compat.repack_fp8_wgt_scales(sw_fp8_f32)
    xq_fp8, sx_fp8_i32 = compat.quantize_1x128_fp8_packed(x_bf16)
    w_fp8_nc = _noncontig_w(wq_fp8, col_offset=0)
    w_fp8_nc_unaligned = _noncontig_w(wq_fp8, col_offset=1)
    sw_fp8_1d_nc = _strided_1d_sw(sw_fp8_i32, elem_offset=0)
    sw_fp8_1d_nc_unaligned = _strided_1d_sw(sw_fp8_i32, elem_offset=1)
    sw_fp8_2d_t = sw_fp8_i32.view(kb, n).t()
    sw_fp8_2d_bad = _noncanonical_2d_sw(sw_fp8_i32, n, kb)

    spy = _Sm100LaunchSpy(monkeypatch)

    mx_cases = (
        ("raw_contig", lambda: ops.linear_mxfp8_raw(xq_mx, dw.weight, sx_mx, dw.scale), True),
        ("raw_sw_2d_t_zerocopy", lambda: ops.linear_mxfp8_raw(xq_mx, dw.weight, sx_mx, sw_mx_2d_t), True),
        ("raw_w_nc", lambda: ops.linear_mxfp8_raw(xq_mx, w_mx_nc, sx_mx, dw.scale), False),
        ("raw_w_nc_unaligned", lambda: ops.linear_mxfp8_raw(xq_mx, w_mx_nc_unaligned, sx_mx, dw.scale), False),
        ("raw_sw_1d_nc", lambda: ops.linear_mxfp8_raw(xq_mx, dw.weight, sx_mx, sw_mx_1d_nc), False),
        ("raw_sw_1d_nc_unaligned", lambda: ops.linear_mxfp8_raw(xq_mx, dw.weight, sx_mx, sw_mx_1d_nc_unaligned), False),
        ("compat_mx_contig", lambda: compat.linear_mxfp8(xq_mx, dw.weight, sx_mx, dw.scale), True),
        ("compat_mx_w_nc", lambda: compat.linear_mxfp8(xq_mx, w_mx_nc, sx_mx, dw.scale), False),
        ("compat_mx_sw_1d_nc", lambda: compat.linear_mxfp8(xq_mx, dw.weight, sx_mx, sw_mx_1d_nc), False),
    )

    mx_ref = None
    for label, fn, want_ready in mx_cases:
        spy.clear()
        y, gys = _run_eager_and_graph(fn)
        _assert_spy_state(spy, label=f"{label}({m},{n},{k})", want_kind=want_kind, want_ready=want_ready, pdl_on=pdl_on)
        for i, gy in enumerate(gys):
            _assert_bit_exact(gy, y, f"{label} graph replay {i} != eager")
        if mx_ref is None:
            mx_ref = y
        else:
            _assert_bit_exact(y, mx_ref, f"{label} != contiguous reference")

    fp8_cases = (
        ("ops_fp8_contig", lambda: ops.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_i32), True),
        ("ops_fp8_sw_2d_t_zerocopy", lambda: ops.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_2d_t), True),
        ("ops_fp8_w_nc", lambda: ops.linear_fp8(xq_fp8, w_fp8_nc, sx_fp8_i32, sw_fp8_i32), False),
        ("ops_fp8_w_nc_unaligned", lambda: ops.linear_fp8(xq_fp8, w_fp8_nc_unaligned, sx_fp8_i32, sw_fp8_i32), False),
        ("ops_fp8_sw_1d_nc", lambda: ops.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_1d_nc), False),
        ("ops_fp8_sw_1d_nc_unaligned", lambda: ops.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_1d_nc_unaligned), False),
        ("ops_fp8_sw_fp32", lambda: ops.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_f32), False),
        ("compat_fp8_contig", lambda: compat.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_i32), True),
        ("compat_fp8_sw_2d_t_zerocopy", lambda: compat.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_2d_t), True),
        ("compat_fp8_w_nc", lambda: compat.linear_fp8(xq_fp8, w_fp8_nc, sx_fp8_i32, sw_fp8_i32), False),
        ("compat_fp8_w_nc_unaligned", lambda: compat.linear_fp8(xq_fp8, w_fp8_nc_unaligned, sx_fp8_i32, sw_fp8_i32), False),
        ("compat_fp8_sw_1d_nc", lambda: compat.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_1d_nc), False),
        ("compat_fp8_sw_1d_nc_unaligned", lambda: compat.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_1d_nc_unaligned), False),
        ("compat_fp8_sw_fp32", lambda: compat.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_f32), False),
        ("compat_bf16", lambda: compat.linear_bf16(x_bf16, w_bf16), False),
    )

    fp8_ref = None
    for label, fn, want_ready in fp8_cases:
        spy.clear()
        y, gys = _run_eager_and_graph(fn)
        _assert_spy_state(spy, label=f"{label}({m},{n},{k})", want_kind=want_kind, want_ready=want_ready, pdl_on=pdl_on)
        for i, gy in enumerate(gys):
            _assert_bit_exact(gy, y, f"{label} graph replay {i} != eager")
        if fp8_ref is None:
            fp8_ref = y
        elif label != "compat_bf16":
            _assert_bit_exact(y, fp8_ref, f"{label} != contiguous fp8 reference")

    # Non-canonical 2-D scale views must still be rejected with ValueError (transpose-corruption guard).
    with pytest.raises(ValueError, match="scale tensor"):
        ops.linear_mxfp8_raw(xq_mx, dw.weight, sx_mx, sw_mx_2d_bad)
    with pytest.raises(ValueError, match="scale tensor"):
        ops.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_2d_bad)
    with pytest.raises(ValueError, match="scale tensor"):
        compat.linear_fp8(xq_fp8, wq_fp8, sx_fp8_i32, sw_fp8_2d_bad)


def test_sm100_qout_and_non128_n_fp8_weights_ready_pdl(monkeypatch: pytest.MonkeyPatch) -> None:
    pdl_on = _ensure_pdl_on(monkeypatch)
    dev = torch.device("cuda:0")
    ops = torch.ops.fish_scales_ops
    spy = _Sm100LaunchSpy(monkeypatch)

    # 1. Quantized-out (qout) across 1-SM and 2-SM shapes
    for m, n, k in ((16, 2048, 2048), (512, 2048, 1024)):
        g = torch.Generator(device="cpu").manual_seed(m * 97 + n + k)
        w = (torch.randn((n, k), generator=g) / (k**0.5)).to(torch.bfloat16).to(dev)
        x = (torch.randn((m, k), generator=g) * 0.5).to(torch.bfloat16).to(dev)
        dw = fso.dense.prepare_weight(w, format="mxfp8")
        xq, sx = fso.dense.quantize_activation(x)
        w_nc = _noncontig_w(dw.weight)
        sw_nc = _strided_1d_sw(dw.scale)

        qout_cases = (
            ("qout_raw_contig", lambda: ops.linear_mxfp8_quantized_raw(xq, dw.weight, sx, dw.scale), True),
            ("qout_raw_w_nc", lambda: ops.linear_mxfp8_quantized_raw(xq, w_nc, sx, dw.scale), False),
            ("qout_raw_sw_nc", lambda: ops.linear_mxfp8_quantized_raw(xq, dw.weight, sx, sw_nc), False),
            ("qout_dense_op_contig", lambda: ops.dense_linear_quantized(xq, dw.weight, dw.scale, "mxfp8", None, sx), True),
            ("qout_dense_op_w_nc", lambda: ops.dense_linear_quantized(xq, w_nc, dw.scale, "mxfp8", None, sx), False),
        )
        ref = None
        for label, fn, want_ready in qout_cases:
            spy.clear()
            (yq, sq), gys = _run_eager_and_graph(fn)
            _assert_spy_state(spy, label=f"{label}({m},{n},{k})", want_kind="qout", want_ready=want_ready, pdl_on=pdl_on)
            for i, (gyq, gsq) in enumerate(gys):
                _assert_bit_exact(gyq, yq, f"{label} yq graph replay {i} != eager")
                _assert_bit_exact(gsq, sq, f"{label} sq graph replay {i} != eager")
            if ref is None:
                ref = (yq, sq)
            else:
                _assert_bit_exact(yq, ref[0], f"{label} yq != contig ref")
                _assert_bit_exact(sq, ref[1], f"{label} sq != contig ref")

    # 2. linear_fp8 with N % 128 != 0 (hits sm100_peak_128x64_c1x1_id)
    m, n, k = 16, 192, 1024
    g = torch.Generator(device="cpu").manual_seed(777)
    w = (torch.randn((n, k), generator=g) / (k**0.5)).to(torch.bfloat16).to(dev)
    x = (torch.randn((m, k), generator=g) * 0.5).to(torch.bfloat16).to(dev)
    wq, sw_f32 = compat.quantize_128x128_fp8(w, use_ue8m0=True)
    sw_i32 = compat.repack_fp8_wgt_scales(sw_f32)
    xq, sx = compat.quantize_1x128_fp8_packed(x)
    w_nc = _noncontig_w(wq)
    sw_nc = _strided_1d_sw(sw_i32)

    ref = None
    for label, fn, want_ready in (
        ("n192_contig", lambda: compat.linear_fp8(xq, wq, sx, sw_i32), True),
        ("n192_w_nc", lambda: compat.linear_fp8(xq, w_nc, sx, sw_i32), False),
        ("n192_sw_nc", lambda: compat.linear_fp8(xq, wq, sx, sw_nc), False),
    ):
        spy.clear()
        y, gys = _run_eager_and_graph(fn)
        _assert_spy_state(spy, label=label, want_kind="peak", want_ready=want_ready, pdl_on=pdl_on)
        for i, gy in enumerate(gys):
            _assert_bit_exact(gy, y, f"{label} graph replay {i} != eager")
        if ref is None:
            ref = y
        else:
            _assert_bit_exact(y, ref, f"{label} != contig ref")


@pytest.mark.parametrize("m,n,k", ((4, 2048, 4096), (512, 2048, 1024)))
def test_sm100_pdl_weight_copy_stress_loop(monkeypatch: pytest.MonkeyPatch, m: int, n: int, k: int) -> None:
    """Adversarial PDL=ON stress loop: back-to-back in-stream non-contiguous W/SW copies (eager + CUDA Graph).

    Alternates between two distinct weight/scale payloads inside the non-contiguous source buffers across
    both small-M Swap-AB Split-K (4x2048x4096) and Peak-MFU + QOUT (512x2048x1024) so any pre-wait TMA read
    racing with the .contiguous() copy would observe torn/stale values.
    """
    _ensure_pdl_on(monkeypatch)
    dev = torch.device("cuda:0")
    ops = torch.ops.fish_scales_ops
    iters = int(os.environ.get("FSO_SM100_WR_STRESS_ITERS", "128"))
    g = torch.Generator(device="cpu").manual_seed(20261211)
    x = (torch.randn((m, k), generator=g) * 0.5).to(torch.bfloat16).to(dev)
    w0 = (torch.randn((n, k), generator=g) / (k**0.5)).to(torch.bfloat16).to(dev)
    w1 = (torch.randn((n, k), generator=g) / (k**0.5)).to(torch.bfloat16).to(dev)

    dw0 = fso.dense.prepare_weight(w0, format="mxfp8")
    dw1 = fso.dense.prepare_weight(w1, format="mxfp8")
    xq_mx, sx_mx = fso.dense.quantize_activation(x)

    wq0, sw0_f = compat.quantize_128x128_fp8(w0, use_ue8m0=True)
    wq1, sw1_f = compat.quantize_128x128_fp8(w1, use_ue8m0=True)
    sw0_i = compat.repack_fp8_wgt_scales(sw0_f)
    sw1_i = compat.repack_fp8_wgt_scales(sw1_f)
    xq_fp8, sx_fp8 = compat.quantize_1x128_fp8_packed(x)

    # Golden references on static contiguous weights
    refs_mx = [ops.linear_mxfp8_raw(xq_mx, dw.weight, sx_mx, dw.scale) for dw in (dw0, dw1)]
    refs_fp8 = [compat.linear_fp8(xq_fp8, wq, sx_fp8, swi) for wq, swi in ((wq0, sw0_i), (wq1, sw1_i))]
    refs_qout = [ops.linear_mxfp8_quantized_raw(xq_mx, dw.weight, sx_mx, dw.scale) for dw in (dw0, dw1)]
    torch.cuda.synchronize()

    # Reusable non-contiguous views backed by mutable buffers
    w_mx_buf = torch.zeros((n, 2 * k), dtype=torch.uint8, device=dev)
    w_mx_nc = w_mx_buf.view(torch.float8_e4m3fn)[:, :k]
    sw_mx_buf = torch.zeros((dw0.scale.numel() * 2,), dtype=torch.int32, device=dev)
    sw_mx_nc = sw_mx_buf[::2]

    w_fp8_buf = torch.zeros((n, 2 * k), dtype=torch.uint8, device=dev)
    w_fp8_nc = w_fp8_buf.view(torch.float8_e4m3fn)[:, :k]
    sw_fp8_buf = torch.zeros((sw0_i.numel() * 2,), dtype=torch.int32, device=dev)
    sw_fp8_nc = sw_fp8_buf[::2]

    # 1. Eager stress loop (no sync between source overwrite, .contiguous() copy, and GEMM)
    for i in range(iters):
        p = i & 1
        dw = dw0 if p == 0 else dw1
        wq, swi = (wq0, sw0_i) if p == 0 else (wq1, sw1_i)
        w_mx_nc.view(torch.uint8).copy_(dw.weight.view(torch.uint8))
        sw_mx_nc.copy_(dw.scale)
        y_mx = compat.linear_mxfp8(xq_mx, w_mx_nc, sx_mx, sw_mx_nc)
        yq, sq = ops.linear_mxfp8_quantized_raw(xq_mx, w_mx_nc, sx_mx, sw_mx_nc)

        w_fp8_nc.view(torch.uint8).copy_(wq.view(torch.uint8))
        sw_fp8_nc.copy_(swi)
        y_fp8 = compat.linear_fp8(xq_fp8, w_fp8_nc, sx_fp8, sw_fp8_nc)

        _assert_bit_exact(y_mx, refs_mx[p], f"eager stress iter {i} compat.linear_mxfp8 mismatch")
        _assert_bit_exact(yq, refs_qout[p][0], f"eager stress iter {i} qout yq mismatch")
        _assert_bit_exact(sq, refs_qout[p][1], f"eager stress iter {i} qout sq mismatch")
        _assert_bit_exact(y_fp8, refs_fp8[p], f"eager stress iter {i} compat.linear_fp8 mismatch")

    # 2. CUDA Graph replay stress loop with in-place non-contiguous buffer updates between replays
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        compat.linear_mxfp8(xq_mx, w_mx_nc, sx_mx, sw_mx_nc)
        ops.linear_mxfp8_quantized_raw(xq_mx, w_mx_nc, sx_mx, sw_mx_nc)
        compat.linear_fp8(xq_fp8, w_fp8_nc, sx_fp8, sw_fp8_nc)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        gy_mx = compat.linear_mxfp8(xq_mx, w_mx_nc, sx_mx, sw_mx_nc)
        gyq, gsq = ops.linear_mxfp8_quantized_raw(xq_mx, w_mx_nc, sx_mx, sw_mx_nc)
        gy_fp8 = compat.linear_fp8(xq_fp8, w_fp8_nc, sx_fp8, sw_fp8_nc)

    for i in range(iters):
        p = i & 1
        dw = dw0 if p == 0 else dw1
        wq, swi = (wq0, sw0_i) if p == 0 else (wq1, sw1_i)
        w_mx_nc.view(torch.uint8).copy_(dw.weight.view(torch.uint8))
        sw_mx_nc.copy_(dw.scale)
        w_fp8_nc.view(torch.uint8).copy_(wq.view(torch.uint8))
        sw_fp8_nc.copy_(swi)
        gy_mx.zero_()
        gyq.zero_()
        gsq.zero_()
        gy_fp8.zero_()
        graph.replay()
        torch.cuda.synchronize()
        _assert_bit_exact(gy_mx, refs_mx[p], f"graph stress iter {i} compat.linear_mxfp8 mismatch")
        _assert_bit_exact(gyq, refs_qout[p][0], f"graph stress iter {i} qout yq mismatch")
        _assert_bit_exact(gsq, refs_qout[p][1], f"graph stress iter {i} qout sq mismatch")
        _assert_bit_exact(gy_fp8, refs_fp8[p], f"graph stress iter {i} compat.linear_fp8 mismatch")
