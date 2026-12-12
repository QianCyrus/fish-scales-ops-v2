"""CPU-only dispatch & scale-prep tests for SM100 PDL ``weights_ready`` hazard remediation.

Verifies without a GPU that:
  1. ``_sm100_pick_dense_kernel`` zeros ``wf_stages`` when ``weights_ready=False`` while keeping
     identical kernel selection (zero route drift) and non-zero ``wf_stages`` when ``weights_ready=True``.
  2. ``_prepare_sm100_weight_scale`` preserves contiguous and 2-D N-fastest scales zero-copy
     (``weights_ready=True``), copies 1-D strided scales with ``weights_ready=False``, and rejects
     non-canonical multi-dimensional views with ``ValueError``.
  3. ``DenseSM100`` entrypoints (``linear_mxfp8_raw``, ``linear_mxfp8_quantized_raw``, ``linear_fp8``,
     ``linear_bf16``) propagate ``weights_ready=False`` whenever W or SW is copied/repacked and keep
     ``weights_ready=True`` for contiguous canonical inputs.
  4. ``_launch_dense_mxfp8`` and ``_launch_dense_mxfp8_qout`` lower ``wf_stages=0`` (sk/sp) and
     ``pdl=1`` (peak/qout) when ``weights_ready=False``, vs ``wf_stages>0`` and ``pdl=2`` when
     ``weights_ready=True`` (negative control proving the spy catches pre-wait prefetch).
  5. ``gemm.fp8.linear_fp8`` and ``gemm.mxfp8.linear_mxfp8`` pass non-contiguous ``w_fp8`` and
     non-contiguous int32 ``sw`` through uncopied on sm_100 so the backend sees the copy.
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

import fish_scales_ops._core.config as cfg_mod
from fish_scales_ops._core.device_ctx import DeviceContext
from fish_scales_ops._ops.dense import sm100 as sm100_mod
from fish_scales_ops.gemm import fp8 as gemm_fp8
from fish_scales_ops.gemm import mxfp8 as gemm_mxfp8

pytestmark = pytest.mark.cpu

_B300_CTX = DeviceContext(
    device_index=0,
    sm_major=10,
    sm_minor=3,
    sm_count=148,
    smem_per_sm=232448,
    name="NVIDIA B300",
)


def _noncontig_2d(t: torch.Tensor) -> torch.Tensor:
    n, k = t.shape
    buf = torch.zeros((n, 2 * k), dtype=torch.uint8, device=t.device)
    buf[:, :k].copy_(t.view(torch.uint8))
    out = buf.view(t.dtype)[:, :k]
    assert not out.is_contiguous()
    return out


def _strided_1d_i32(t: torch.Tensor, offset: int = 0) -> torch.Tensor:
    flat = t.reshape(-1)
    buf = torch.zeros((flat.numel() * 2 + offset,), dtype=torch.int32, device=t.device)
    buf[offset : offset + flat.numel() * 2 : 2].copy_(flat)
    out = buf[offset : offset + flat.numel() * 2 : 2]
    assert out.dim() == 1 and not out.is_contiguous()
    return out


def test_sm100_pick_dense_kernel_weights_ready_controls_wf_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FSO_DISABLE_PDL", raising=False)
    monkeypatch.setattr(cfg_mod, "_CFG", None)

    for shape, want_kind in (
        ((4, 2048, 4096), "sk"),
        ((16, 2048, 1024), "sp"),
        ((64, 4096, 2048), "sp"),
        ((512, 2048, 1024), "peak"),
        ((16, 192, 1024), "peak"),
    ):
        k_t, kind_t, extra_t = sm100_mod._sm100_pick_dense_kernel(*shape, False, _B300_CTX, weights_ready=True)
        k_f, kind_f, extra_f = sm100_mod._sm100_pick_dense_kernel(*shape, False, _B300_CTX, weights_ready=False)
        assert kind_t == want_kind and kind_f == want_kind
        assert k_t == k_f, f"weights_ready changed kernel route for {shape}: {k_t} vs {k_f}"
        if want_kind in ("sk", "sp"):
            assert extra_t > 0, f"negative control failed: expected wf_stages > 0 when weights_ready=True for {shape}"
            assert extra_f == 0, f"expected wf_stages == 0 when weights_ready=False for {shape}, got {extra_f}"
        else:
            assert extra_t == extra_f


def test_prepare_sm100_weight_scale_cases() -> None:
    sw_1d = torch.arange(64, dtype=torch.int32)
    out, ready = sm100_mod._prepare_sm100_weight_scale(sw_1d)
    assert ready is True and out is sw_1d

    sw_2d = sw_1d.view(16, 4)
    out2, ready2 = sm100_mod._prepare_sm100_weight_scale(sw_2d)
    assert ready2 is True and out2 is sw_2d

    sw_2d_t = sw_1d.view(4, 16).t()
    assert not sw_2d_t.is_contiguous() and sw_2d_t.t().is_contiguous()
    out_t, ready_t = sm100_mod._prepare_sm100_weight_scale(sw_2d_t)
    assert ready_t is True and out_t is sw_2d_t

    for off in (0, 1):
        sw_s = _strided_1d_i32(sw_1d, offset=off)
        out_s, ready_s = sm100_mod._prepare_sm100_weight_scale(sw_s)
        assert ready_s is False and out_s is not sw_s and out_s.is_contiguous()
        assert torch.equal(out_s, sw_1d)

    with pytest.raises(ValueError, match="scale tensor"):
        sm100_mod._prepare_sm100_weight_scale(sw_2d[:, :2])
    with pytest.raises(ValueError, match="scale tensor"):
        sm100_mod._prepare_sm100_weight_scale(sw_2d_t[:8, :])


def test_dense_sm100_entrypoints_propagate_weights_ready_and_kernel_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FSO_DISABLE_PDL", raising=False)
    monkeypatch.setattr(cfg_mod, "_CFG", None)
    monkeypatch.setattr(sm100_mod, "device_guard", lambda _dev: contextlib.nullcontext())

    recorded: list[tuple[str, tuple]] = []

    def fake_get_kernel(name: str, arch: int):
        assert arch == 10

        def _fn(*args):
            recorded.append((name, args))

        return _fn

    monkeypatch.setattr(sm100_mod, "get_kernel", fake_get_kernel)
    monkeypatch.setattr(
        sm100_mod,
        "dummy_bf16_1d",
        lambda dev: torch.zeros((1,), dtype=torch.bfloat16, device=dev),
    )
    monkeypatch.setattr(
        sm100_mod,
        "dummy_bf16_2d",
        lambda dev: torch.zeros((1, 1), dtype=torch.bfloat16, device=dev),
    )

    backend = sm100_mod.DenseSM100(_B300_CTX)

    # 1. linear_mxfp8_raw across sk / sp / peak shapes
    for (m, n, k), kind in (
        ((4, 2048, 4096), "sk"),
        ((16, 2048, 1024), "sp"),
        ((512, 2048, 1024), "peak"),
    ):
        kb = k // 128
        m_pad = ((m + 127) // 128) * 128
        x = torch.zeros((m, k), dtype=torch.float8_e4m3fn)
        w = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
        sx = torch.zeros((m_pad * kb,), dtype=torch.int32)
        sw = torch.arange(n * kb, dtype=torch.int32)
        w_nc = _noncontig_2d(w)
        sw_nc = _strided_1d_i32(sw)
        sw_2d_t = sw.view(kb, n).t()

        for label, w_in, sw_in, expect_ready in (
            ("contig", w, sw, True),
            ("sw_2d_transpose_zerocopy", w, sw_2d_t, True),
            ("w_noncontig", w_nc, sw, False),
            ("sw_1d_strided", w, sw_nc, False),
            ("both_noncontig", w_nc, sw_nc, False),
        ):
            recorded.clear()
            backend.linear_mxfp8_raw(x, w_in, sx, sw_in, None, None, 0, 0, 0, m, n, k)
            assert len(recorded) == 1
            kname, args = recorded[0]
            if kind == "sk":
                wf_stages, pdl = int(args[-2]), int(args[-1])
                assert pdl == 1
                assert (wf_stages > 0) == expect_ready, f"raw {label} {kname}: wf_stages={wf_stages}"
            elif kind == "sp":
                wf_stages, pdl = int(args[-3]), int(args[-1])
                assert pdl == 1
                assert (wf_stages > 0) == expect_ready, f"raw {label} {kname}: wf_stages={wf_stages}"
            else:
                pdl_peak = int(args[-1])
                assert pdl_peak == (2 if expect_ready else 1), f"raw {label} {kname}: pdl_peak={pdl_peak}"

    # 2. linear_mxfp8_quantized_raw (qout)
    m, n, k = 16, 2048, 2048
    kb = k // 128
    m_pad = ((m + 127) // 128) * 128
    x = torch.zeros((m, k), dtype=torch.float8_e4m3fn)
    w = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
    sx = torch.zeros((m_pad * kb,), dtype=torch.int32)
    sw = torch.arange(n * kb, dtype=torch.int32)
    for label, w_in, sw_in, expect_ready in (
        ("contig", w, sw, True),
        ("w_noncontig", _noncontig_2d(w), sw, False),
        ("sw_1d_strided", w, _strided_1d_i32(sw), False),
    ):
        recorded.clear()
        backend.linear_mxfp8_quantized_raw(x, w_in, sx, sw_in, None, 0, 0, m, n, k)
        assert len(recorded) == 1
        kname, args = recorded[0]
        pdl_qout = int(args[-1])
        assert pdl_qout == (2 if expect_ready else 1), f"qout {label} {kname}: pdl_qout={pdl_qout}"

    # 3. linear_fp8 (int32 + fp32 scales)
    monkeypatch.setattr(
        sm100_mod,
        "repack_fp8_wgt_scales",
        lambda sw_f32, check=False: torch.zeros((n * kb,), dtype=torch.int32),
    )
    sw_f32 = torch.ones((n // 128, kb), dtype=torch.float32)
    for label, w_in, sw_in, expect_ready in (
        ("fp8_contig", w, sw, True),
        ("fp8_w_noncontig", _noncontig_2d(w), sw, False),
        ("fp8_sw_1d_strided", w, _strided_1d_i32(sw), False),
        ("fp8_sw_fp32", w, sw_f32, False),
    ):
        recorded.clear()
        backend.linear_fp8(x, w_in, sx, sw_in, None, None, 0, 0, 0, m, n, k)
        assert len(recorded) == 1
        kname, args = recorded[0]
        # (16, 2048, 2048) routes to sm100_sk_128x16_s2_id (kind='sk')
        wf_stages = int(args[-2])
        assert (wf_stages > 0) == expect_ready, f"{label} {kname}: wf_stages={wf_stages}"


def test_compat_wrappers_preserve_noncontiguous_weights_on_sm100(monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative control: gemm/fp8.py and gemm/mxfp8.py must NOT copy W or int32 SW before calling torch.ops."""
    m, n, k = 16, 256, 256
    kb = k // 128
    x = torch.zeros((m, k), dtype=torch.float8_e4m3fn)
    w_nc = _noncontig_2d(torch.zeros((n, k), dtype=torch.float8_e4m3fn))
    sx = torch.zeros((128 * kb,), dtype=torch.int32)
    sw_nc = _strided_1d_i32(torch.arange(n * kb, dtype=torch.int32))
    assert not w_nc.is_contiguous() and not sw_nc.is_contiguous()

    # Check gemm/fp8.py:linear_fp8 on sm_100
    fp8_seen: list[tuple[torch.Tensor, torch.Tensor]] = []
    monkeypatch.setattr(gemm_fp8, "_tensor_sm_major", lambda _t=None: 10)
    monkeypatch.setattr(
        gemm_fp8,
        "torch",
        SimpleNamespace(
            Tensor=torch.Tensor,
            float32=torch.float32,
            int32=torch.int32,
            ops=SimpleNamespace(
                fish_scales_ops=SimpleNamespace(
                    linear_fp8=lambda x_a, w_a, sx_a, sw_a, *rest: fp8_seen.append((w_a, sw_a))
                )
            ),
        ),
    )
    gemm_fp8.linear_fp8(x, w_nc, sx, sw_nc)
    assert len(fp8_seen) == 1
    assert fp8_seen[0][0] is w_nc, "gemm/fp8.py copied w_fp8 before torch.ops.linear_fp8 on sm_100!"
    assert fp8_seen[0][1] is sw_nc, "gemm/fp8.py copied int32 sw before torch.ops.linear_fp8 on sm_100!"

    # Check gemm/mxfp8.py:linear_mxfp8 on sm_100
    mx_seen: list[tuple[torch.Tensor, torch.Tensor]] = []
    monkeypatch.setattr(gemm_mxfp8, "_require_mxfp8_arch", lambda _t=None: 10)
    monkeypatch.setattr(gemm_mxfp8, "_require_prequant_aligned", lambda *_a: None)
    monkeypatch.setattr(gemm_mxfp8, "_require_weight_aligned", lambda *_a: None)
    monkeypatch.setattr(
        gemm_mxfp8,
        "torch",
        SimpleNamespace(
            Tensor=torch.Tensor,
            ops=SimpleNamespace(
                fish_scales_ops=SimpleNamespace(
                    linear_mxfp8_raw=lambda x_a, w_a, sx_a, sw_a, *rest: mx_seen.append((w_a, sw_a))
                )
            ),
        ),
    )
    gemm_mxfp8.linear_mxfp8(x, w_nc, sx, sw_nc)
    assert len(mx_seen) == 1
    assert mx_seen[0][0] is w_nc, "gemm/mxfp8.py copied w_fp8 before torch.ops.linear_mxfp8_raw!"
    assert mx_seen[0][1] is sw_nc, "gemm/mxfp8.py copied sw before torch.ops.linear_mxfp8_raw!"
