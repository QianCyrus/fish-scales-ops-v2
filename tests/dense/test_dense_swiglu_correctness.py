"""S2 (H200 dense SwiGLU; spec ~/fso-work/opt/specs/S2-h200-fused-swiglu.md r3, section 6.2): fused dual-box gate_up +
SiLU * up + 1x128 FP8 kernel and the standalone SiLU * up quantize of fish_scales_ops._dense_swiglu, sm_90 only.

Judged bit for bit against the unfused V2 path ("fused = plain GEMM + standalone SiLU", run unconditionally on sm_90):
  - pair debug variant (bf16 gate | up) == linear_fp8 (the V2 dense GEMM; non-split-K routes for these shapes);
  - fused hq / hs == silu_mul_quantize_1x128(linear_fp8(...)) for every M of the spec's list, both BLOCK_N, both SiLU
    forms, the three PDL trigger modes, PDL on and FSO_DISABLE_PDL=1, special rows (NaN, +-Inf, zero, subnormal,
    large-magnitude), CUDA graph capture + 3 replays, and a fused -> dense down chain (PDL edge) vs a synchronized one;
  - float64 error bounds are a sanity check only (section 6.2 item 3).
The standalone kernel's bit equality with keel's own sm_90 SiLU kernels is checked in keel (cross-backend script and
fso_v2_check --ops silu_quant); the division fast path is verified exhaustively by divfast_exhaustive.cu (S2-A runs).
"""
from __future__ import annotations

import math
import os

import pytest
import torch

import fish_scales_ops as fso
from tests.utils import arch as arch_utils
from tests.utils.refs import dequant_1x128_fp64, ref_gate_up_swiglu_quant_sm90, ref_silu_mul_fp64

pytestmark = pytest.mark.sm90

# (N = 2I, K): Qwen3.5-4B and Qwen3-4B gate_up (linear_fp8 takes non-split-K routes here, so the GEMM part is
# bit-comparable; the fused route takes M <= 32).
SHAPES = ((18432, 2560), (19456, 2560))
MS = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 20, 24, 31, 32, 33, 40, 48, 56, 63, 64, 65)


def _sm90():
    if arch_utils.current_sm_major() != 9:
        pytest.skip("sm_90 only")
    from fish_scales_ops import _dense_swiglu as dsw
    from fish_scales_ops._ops.dense import sm90 as dsm90
    return dsw, dsm90


_WCACHE: dict = {}


def _weight(n: int, k: int):
    key = (n, k)
    if key not in _WCACHE:
        g = torch.Generator(device="cuda")
        g.manual_seed(n * 31 + k)
        w = (torch.randn((n, k), generator=g, device="cuda") * (1.0 / math.sqrt(k)) * 1.5).to(torch.bfloat16)
        dw = fso.dense.prepare_weight(w, format="bsfp8")
        _WCACHE[key] = (dw.weight, dw.scale)
    return _WCACHE[key]


def _x(m: int, k: int, seed: int, special: bool = True) -> torch.Tensor:
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    x = torch.randn((m, k), generator=g, device="cuda")
    if special and m >= 3:
        x[1].zero_()                 # zero row: g = u = 0 (exact division fallback)
        x[2] *= 300.0                # huge gates: g outside the division fast-path range
    if special and m >= 5:
        x[4] *= 1e-30                # tiny: subnormal-range products / the amax floor
    return x.to(torch.bfloat16)


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _hs_tail_zero(hs: torch.Tensor, m: int) -> bool:
    m_pad = (m + 3) // 4 * 4
    s = hs.reshape(-1).view(-1, m_pad)
    return m_pad == m or bool((s[:, m:] == 0).all())


def test_route_selection_pure() -> None:
    """select_dense_swiglu_route: fused iff single wave and >= swiglu_min_tiles_pct of the SMs (spec section 6.1)."""
    _, dsm90 = _sm90()
    t = {"swiglu_min_tiles_pct": 50}
    for m in range(1, 33):
        fused, bn, form = dsm90.select_dense_swiglu_route(132, m, 9216, 2560, t)
        assert fused and bn == (16 if m <= 16 else 32) and form == (0 if m < 32 else 1), m
    for m in (33, 48, 64, 65, 128, 512):
        fused, bn, form = dsm90.select_dense_swiglu_route(132, m, 9216, 2560, t)
        assert not fused and form == 1, m
    assert dsm90.select_dense_swiglu_route(132, 8, 9728, 2560, t)[0]
    assert not dsm90.select_dense_swiglu_route(132, 8, 512, 2048, t)[0]       # 4 tiles < 66
    assert not dsm90.select_dense_swiglu_route(132, 8, 9216 + 64, 2560, t)[0]  # I % 128 != 0
    assert not dsm90.select_dense_swiglu_route(132, 8, 9216, 2560 + 64, t)[0]  # K % 128 != 0


@pytest.mark.parametrize("n,k", SHAPES)
def test_pair_bitwise_vs_linear_fp8(n: int, k: int) -> None:
    """Invariant 1: the fused kernel's mainloop gives exactly linear_fp8's bf16 gate | up (pair debug variant)."""
    dsw, _ = _sm90()
    from fish_scales_ops._ops.dense import linear_fp8
    w, sw = _weight(n, k)
    for m in MS:
        xq, sx = fso.dense.quantize_activation(_x(m, k, 1000 + m))
        ref = linear_fp8(xq, w, sx, sw)
        for bn in (16, 32):
            got = dsw._gate_up_pair_debug(xq, sx, w, sw, bn)
            assert _bits_equal(got, ref), f"pair N={n} M={m} BN={bn}"


@pytest.mark.parametrize("n,k", SHAPES)
def test_fused_bitwise_all_variants(n: int, k: int) -> None:
    """Invariants 2-4: fused hq / hs == unfused (linear_fp8 + standalone SiLU), every M, BLOCK_N, SiLU form, trigger;
    hs rows [M, align4(M)) are 0; the routed entry equals the reference with keel's SiLU form."""
    dsw, dsm90 = _sm90()
    w, sw = _weight(n, k)
    inter = n // 2
    for m in MS:
        xq, sx = fso.dense.quantize_activation(_x(m, k, 2000 + m))
        for form in (0, 1):
            hq_ref, hs_ref, _ = ref_gate_up_swiglu_quant_sm90(xq, sx, w, sw, form)
            for bn in (16, 32):
                for trig in (0, 1, 2):
                    hq, hs = dsw._gate_up_swiglu_debug(xq, sx, w, sw, bn, form, trig)
                    assert _bits_equal(hq, hq_ref), f"hq N={n} M={m} BN={bn} form={form} trig={trig}"
                    assert _bits_equal(hs, hs_ref), f"hs N={n} M={m} BN={bn} form={form} trig={trig}"
                    assert _hs_tail_zero(hs, m)
        hq, hs = dsw.gate_up_swiglu_quant(xq, sx, w, sw)
        hq_ref, hs_ref, _ = ref_gate_up_swiglu_quant_sm90(xq, sx, w, sw)
        assert _bits_equal(hq, hq_ref) and _bits_equal(hs, hs_ref), f"routed N={n} M={m}"
        fused = dsm90.select_dense_swiglu_route(torch.cuda.get_device_properties(0).multi_processor_count, m, inter,
                                                k, {"swiglu_min_tiles_pct": 50})[0]
        assert fused == (m <= 32), m


def test_fused_pdl_off_equal_and_special_values() -> None:
    """FSO_DISABLE_PDL=1 gives the same bits (the trigger only changes scheduling); NaN / Inf in x."""
    dsw, _ = _sm90()
    n, k = SHAPES[0]
    w, sw = _weight(n, k)
    for m in (1, 7, 16, 17, 31, 32):
        x = _x(m, k, 3000 + m)
        if m >= 7:
            x[5, 3] = float("nan")
            x[6, 11] = float("inf")
            x[6, 12] = float("-inf")
        xq, sx = fso.dense.quantize_activation(x)
        outs = []
        for env in (None, "1"):
            if env is None:
                os.environ.pop("FSO_DISABLE_PDL", None)
            else:
                os.environ["FSO_DISABLE_PDL"] = env
            try:
                for trig in (0, 1, 2):
                    outs.append(dsw._gate_up_swiglu_debug(xq, sx, w, sw, 16 if m <= 16 else 32, 0 if m < 32 else 1,
                                                          trig))
                outs.append(ref_gate_up_swiglu_quant_sm90(xq, sx, w, sw)[:2])
            finally:
                os.environ.pop("FSO_DISABLE_PDL", None)
        for hq, hs in outs[1:]:
            assert _bits_equal(hq, outs[0][0]) and _bits_equal(hs, outs[0][1]), f"M={m}"


def test_fused_cuda_graph_replay_and_down_chain() -> None:
    """Graph capture + 3 replays reproduce the eager bits; fused -> dense down (PDL edge, eager and graph) equals the
    synchronized reference (down never reads HQ / HS before the fused kernel completed), for every trigger mode."""
    dsw, _ = _sm90()
    n, k = SHAPES[0]
    inter = n // 2
    w, sw = _weight(n, k)
    dwd = _weight(k, inter)
    from fish_scales_ops._ops.dense import linear_fp8
    for m in (1, 8, 16, 24, 32):
        x = _x(m, k, 4000 + m)
        xq, sx = fso.dense.quantize_activation(x)
        bn, form = (16 if m <= 16 else 32), (0 if m < 32 else 1)
        for trig in (0, 1, 2):
            hq_e, hs_e = dsw._gate_up_swiglu_debug(xq, sx, w, sw, bn, form, trig)
            torch.cuda.synchronize()
            y_ref = linear_fp8(hq_e, dwd[0], hs_e, dwd[1])
            torch.cuda.synchronize()
            # eager chain without a host sync in between
            hq_c, hs_c = dsw._gate_up_swiglu_debug(xq, sx, w, sw, bn, form, trig)
            y_c = linear_fp8(hq_c, dwd[0], hs_c, dwd[1])
            torch.cuda.synchronize()
            assert _bits_equal(y_c, y_ref), f"chain eager M={m} trig={trig}"
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(s):
                with torch.cuda.graph(g, stream=s):
                    hq_g, hs_g = dsw._gate_up_swiglu_debug(xq, sx, w, sw, bn, form, trig)
                    y_g = linear_fp8(hq_g, dwd[0], hs_g, dwd[1])
                for _ in range(3):
                    hq_g.view(torch.uint8).fill_(0x7F)
                    hs_g.fill_(float("nan"))
                    y_g.fill_(float("nan"))
                    g.replay()
                    s.synchronize()
                    assert _bits_equal(hq_g, hq_e) and _bits_equal(hs_g, hs_e), f"graph M={m} trig={trig}"
                    assert _bits_equal(y_g, y_ref), f"graph chain M={m} trig={trig}"
            torch.cuda.current_stream().wait_stream(s)
            del g


@pytest.mark.parametrize("n,k", SHAPES[:1])
def test_fused_error_bounds_vs_fp64(n: int, k: int) -> None:
    """Sanity: |h_bf16 - h64| <= 2^-8 |h64| + 2^-133 via the fused hq * hs dequant within the 1x128 FP8 bound
    (relative 2^-4 + 2^-8 of the group amax for the e4m3 step), on normal rows."""
    dsw, _ = _sm90()
    w, sw = _weight(n, k)
    for m in (1, 8, 16, 17, 32):
        xq, sx = fso.dense.quantize_activation(_x(m, k, 5000 + m, special=False))
        hq, hs, gu = ref_gate_up_swiglu_quant_sm90(xq, sx, w, sw)
        hq_f, hs_f = dsw.gate_up_swiglu_quant(xq, sx, w, sw)
        assert _bits_equal(hq_f, hq) and _bits_equal(hs_f, hs)
        h64 = ref_silu_mul_fp64(gu)
        d64 = dequant_1x128_fp64(hq_f, hs_f)
        amax = h64.abs().reshape(m, -1, 128).amax(dim=-1, keepdim=True).expand(-1, -1, 128).reshape(m, -1)
        err = (d64 - h64).abs()
        assert bool((err <= (2.0 ** -4 + 2.0 ** -8) * h64.abs() + 2.0 ** -8 * amax + 1e-30).all()), f"M={m}"


def test_standalone_silu_forms_padding_and_bounds() -> None:
    """Standalone silu_mul_quantize_1x128: hs padding rows 0, explicit silu_form honoured, both thread mappings
    (M < 32 warp / >= 32 half-warp, streaming loads from 512), fp64 sanity bound; I = 9216 and the shared-expert 512."""
    dsw, _ = _sm90()
    for inter in (9216, 512):
        for m in (1, 2, 3, 5, 31, 32, 33, 96, 513):
            g = torch.Generator(device="cuda")
            g.manual_seed(inter + m)
            gu = (torch.randn((m, 2 * inter), generator=g, device="cuda") * 2.0).to(torch.bfloat16)
            if m >= 3:
                gu[1].zero_()
                gu[2, 0] = float("nan")
                gu[2, inter + 1] = float("inf")
            hq0, hs0 = dsw.silu_mul_quantize_1x128(gu, 0)
            hq1, hs1 = dsw.silu_mul_quantize_1x128(gu, 1)
            hqd, hsd = dsw.silu_mul_quantize_1x128(gu)
            assert _hs_tail_zero(hs0, m) and _hs_tail_zero(hs1, m)
            want = (hq0, hs0) if m < 32 else (hq1, hs1)
            assert _bits_equal(hqd, want[0]) and _bits_equal(hsd, want[1]), f"default form I={inter} M={m}"
            rows = [r for r in range(m) if r not in (1, 2)]
            if rows:
                idx = torch.tensor(rows, device="cuda")
                h64 = ref_silu_mul_fp64(gu.index_select(0, idx))
                for hq, hs in ((hq0, hs0), (hq1, hs1)):
                    d64 = dequant_1x128_fp64(hq, hs).index_select(0, idx)
                    amax = h64.abs().reshape(len(rows), -1, 128).amax(dim=-1, keepdim=True)
                    amax = amax.expand(-1, -1, 128).reshape(len(rows), -1)
                    err = (d64 - h64).abs()
                    assert bool((err <= (2.0 ** -4 + 2.0 ** -8) * h64.abs() + 2.0 ** -8 * amax + 1e-30).all())
