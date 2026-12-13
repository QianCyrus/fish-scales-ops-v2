"""Native MXFP4A8 regression coverage for SM120 dense and routed MoE."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F

import fish_scales_ops as fso
import fish_scales_ops._core.config as _fso_cfg
import fish_scales_ops._core.loader as _fso_loader
from fish_scales_ops.gemm.mxfp8 import _quantize_mxfp4_1x32
from tests.utils.arch import current_sm_major

E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

_SEED_SALT = int(os.environ.get("FSO_TEST_SEED", "0"))


pytestmark = pytest.mark.skipif(current_sm_major() != 12, reason="SM120 MXFP4A8 suite requires sm_120/sm_121 (RTX 5090)")


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed + _SEED_SALT)


@contextmanager
def _env_override(**overrides):
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        _fso_cfg._CFG = None
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        _fso_cfg._CFG = None


@contextmanager
def _spy_kernels(seen: set[str]):
    orig_loader = _fso_loader.get_kernel
    import fish_scales_ops._ops.dense.sm120 as _d120
    import fish_scales_ops._ops.moe.base as _mbase

    orig_d120 = _d120.get_kernel
    orig_mbase = _mbase.get_kernel

    def _wrapped(name: str, arch_major=None):
        seen.add(name)
        return orig_loader(name, arch_major)

    _fso_loader.get_kernel = _wrapped
    _d120.get_kernel = _wrapped
    _mbase.get_kernel = _wrapped
    try:
        yield seen
    finally:
        _fso_loader.get_kernel = orig_loader
        _d120.get_kernel = orig_d120
        _mbase.get_kernel = orig_mbase


# =============================================================================
# Zero-FSO Pure-PyTorch FP64 Reference Functions
# =============================================================================

def _dequant_mxfp4_2d_f64(packed_u8: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    dev = packed_u8.device
    lut = torch.tensor(E2M1_LUT, dtype=torch.float64, device=dev)
    N, K2 = packed_u8.shape
    K = K2 * 2
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).view(N, K // 32, 32)
    scales = torch.pow(2.0, (sf_u8.to(torch.int32) - 127).to(torch.float64)).unsqueeze(-1)
    return (vals * scales).view(N, K)


def _dequant_mxfp4_3d_f64(packed_u8: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    dev = packed_u8.device
    lut = torch.tensor(E2M1_LUT, dtype=torch.float64, device=dev)
    E, N, K2 = packed_u8.shape
    K = K2 * 2
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).view(E, N, K // 32, 32)
    scales = torch.pow(2.0, (sf_u8.to(torch.int32) - 127).to(torch.float64)).unsqueeze(-1)
    return (vals * scales).view(E, N, K)


def _quant_mxfp8_rceil_f64(x_f64: torch.Tensor, *, amax_floor: float = 1e-10) -> torch.Tensor:
    orig_shape = x_f64.shape
    K = orig_shape[-1]
    xf = x_f64.float().reshape(-1, K // 32, 32)
    amax = xf.abs().amax(dim=-1)
    if amax_floor > 0.0:
        amax = amax.clamp(min=amax_floor)
    raw = amax / 448.0
    exp = torch.where(raw > 0, torch.ceil(torch.log2(raw.clamp(min=2.0**-127))), torch.full_like(raw, -127.0))
    exp = exp.clamp(-127.0, 127.0)
    scale = torch.pow(2.0, exp).unsqueeze(-1)
    q_fp8 = torch.where(amax.unsqueeze(-1) > 0, xf / scale, torch.zeros_like(xf)).to(torch.float8_e4m3fn)
    return (q_fp8.to(torch.float64) * scale.to(torch.float64)).view(orig_shape)


def _dequant_sm120_mxfp8_act_f64(xq_fp8: torch.Tensor, sx_i32: torch.Tensor) -> torch.Tensor:
    """Zero-FSO FP64 dequant of SM120 activation contract v1: xq [M, K], sx int32 [align(M,4), K/128] stride (1, m_pad)."""
    M, K = xq_fp8.shape
    kb = K // 128
    sw_u32 = sx_i32[:M].contiguous().to(torch.int64) & 0xFFFFFFFF
    b0 = (sw_u32 & 0xFF).to(torch.int32)
    b1 = ((sw_u32 >> 8) & 0xFF).to(torch.int32)
    b2 = ((sw_u32 >> 16) & 0xFF).to(torch.int32)
    b3 = ((sw_u32 >> 24) & 0xFF).to(torch.int32)
    sf_u8 = torch.stack([b0, b1, b2, b3], dim=-1).view(M, kb * 4)
    scales = torch.pow(2.0, (sf_u8 - 127).to(torch.float64)).unsqueeze(-1)
    return (xq_fp8.to(torch.float64).view(M, K // 32, 32) * scales).view(M, K)


def _dense_fp64_reference(
    x_bf16: torch.Tensor,
    w_u8: torch.Tensor,
    sw_u8: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    activation: str | None = None,
    exact_act_quant: bool = True,
) -> torch.Tensor:
    x_f64 = _quant_mxfp8_rceil_f64(x_bf16.to(torch.float64), amax_floor=1e-10) if exact_act_quant else x_bf16.to(torch.float64)
    w_f64 = _dequant_mxfp4_2d_f64(w_u8, sw_u8)
    y = x_f64 @ w_f64.T
    if bias is not None:
        y = y + bias.to(torch.float64)
    if activation == "gelu_erf":
        y = F.gelu(y, approximate="none")
    if residual is not None:
        y = y + residual.to(torch.float64)
    return y


def _moe_fp64_reference(
    hidden_bf16: torch.Tensor,
    w13_u8: torch.Tensor,
    sw13_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    sw2_u8: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
    exact_act_quant: bool = True,
    swiglu_amax_floor: float = 0.0,
) -> torch.Tensor:
    M, H = hidden_bf16.shape
    E, two_I, _ = w13_u8.shape
    I = two_I // 2
    dev = hidden_bf16.device

    w13_f64 = _dequant_mxfp4_3d_f64(w13_u8, sw13_u8)
    w2_f64 = _dequant_mxfp4_3d_f64(w2_u8, sw2_u8)
    x_f64 = (
        _quant_mxfp8_rceil_f64(hidden_bf16.to(torch.float64), amax_floor=1e-10)
        if exact_act_quant
        else hidden_bf16.to(torch.float64)
    )
    out = torch.zeros((M, H), dtype=torch.float64, device=dev)
    ids_cpu = topk_ids.cpu().tolist()
    wts_f64 = topk_w.to(torch.float64)
    for t in range(M):
        for k_idx, e_id in enumerate(ids_cpu[t]):
            if 0 <= e_id < E:
                gu = x_f64[t] @ w13_f64[e_id].T
                gate, up = gu[:I].float(), gu[I:].float()
                mid = F.silu(gate) * up
                if exact_act_quant:
                    mid = _quant_mxfp8_rceil_f64(mid.unsqueeze(0), amax_floor=swiglu_amax_floor).squeeze(0)
                y_e = mid.double() @ w2_f64[e_id].T
                out[t] += y_e.to(torch.bfloat16).to(torch.float64) * wts_f64[t, k_idx]

    if bias is not None:
        b = bias.to(torch.float64)
        if bias_scale is not None:
            b = b * bias_scale.to(torch.float64).unsqueeze(1)
        out = out + b
    return out


def _bf16_ulp_dist(a_bf16: torch.Tensor, ref_f64: torch.Tensor) -> torch.Tensor:
    ref_bf16 = ref_f64.to(torch.bfloat16)
    a_u = a_bf16.view(torch.uint16).to(torch.int32)
    r_u = ref_bf16.view(torch.uint16).to(torch.int32)

    def _ord(u: torch.Tensor) -> torch.Tensor:
        return torch.where((u & 0x8000) != 0, 0x8000 - (u & 0x7FFF), u + 0x8000)

    d = (_ord(a_u) - _ord(r_u)).abs()
    return torch.where((a_bf16 == 0) & (ref_bf16 == 0), torch.zeros_like(d), d)


def _assert_strict_fp64_parity(
    y: torch.Tensor,
    ref: torch.Tensor,
    *,
    ctx: str,
    max_rel_l2: float = 3e-3,
    max_elem_rel: float = 0.05,
    max_elem_rms_frac: float = 0.03,
) -> None:
    assert torch.isfinite(y).all(), f"{ctx}: non-finite values in output"
    yf = y.to(torch.float64)
    err = (yf - ref).abs()
    ref_norm = ref.norm().clamp(min=1e-12)
    rel_l2 = (err.norm() / ref_norm).item()
    exact_bf16_rel = ((ref.to(torch.bfloat16).to(torch.float64) - ref).norm() / ref_norm).item()
    rel_limit = max(max_rel_l2, exact_bf16_rel + 1e-3) if y.numel() <= 64 else max_rel_l2
    assert rel_l2 < rel_limit, f"{ctx}: rel_l2={rel_l2:.3e} >= {rel_limit:.3e} (bf16_floor={exact_bf16_rel:.3e})"

    rms = ref.pow(2).mean().sqrt().clamp(min=1e-12)
    elem_tol = torch.maximum(max_elem_rel * ref.abs(), max_elem_rms_frac * rms) + 1e-6
    worst_ratio = (err / elem_tol).max().item()
    assert worst_ratio <= 1.0, f"{ctx}: 100% elementwise worst_ratio={worst_ratio:.3f} > 1.0 (max_abs={err.max().item():.3e})"


def _make_mxfp4_weight(N: int, K: int, seed: int = 0, scale_lo: int = 123, scale_hi: int = 131):
    g = _gen(seed)
    w_u8 = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda", generator=g)
    sw_u8 = torch.randint(scale_lo, scale_hi, (N, K // 32), dtype=torch.uint8, device="cuda", generator=g)
    return w_u8, sw_u8


def _make_mxfp4_experts(E: int, H: int, I: int, seed: int = 0, scale_lo: int = 122, scale_hi: int = 130):
    g = _gen(seed)
    w13_u8 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device="cuda", generator=g)
    w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device="cuda", generator=g)
    sw13_u8 = torch.randint(scale_lo, scale_hi, (E, 2 * I, H // 32), dtype=torch.uint8, device="cuda", generator=g)
    sw2_u8 = torch.randint(scale_lo, scale_hi, (E, H, I // 32), dtype=torch.uint8, device="cuda", generator=g)
    return w13_u8, sw13_u8, w2_u8, sw2_u8


def _make_heavy_tail_and_boundary_x(M: int, K: int, seed: int) -> torch.Tensor:
    """Realistic LLM activation with heavy tails, 40x channel outliers, and exact 448 * 2^e boundaries."""
    g = _gen(seed)
    x = torch.randn((M, K), dtype=torch.float32, device="cuda", generator=g) * 0.4
    # Heavy-tailed Student-t-like spike rows
    if M >= 2:
        u = torch.randn((M, K), dtype=torch.float32, device="cuda", generator=_gen(seed + 1))
        x = x / (0.25 + u.abs().clamp(max=4.0))
    # 40x channel outliers on select columns
    outlier_cols = torch.arange(0, K, 64, device="cuda")
    x[:, outlier_cols] *= 40.0
    # Exact 448 * 2^e boundary blocks on row 0
    for blk_i, exp in enumerate((-4, -2, 0, 2)):
        c0 = (blk_i * 32) % K
        if c0 + 32 <= K:
            x[0, c0 : c0 + 32] = 0.0
            x[0, c0] = 448.0 * (2.0 ** exp)
            x[0, c0 + 1] = -448.0 * (2.0 ** exp)
            x[0, c0 + 2] = 448.0 * (2.0 ** (exp - 3))
    return x.to(torch.bfloat16)


def test_dense_supported_describe_and_rejections():
    assert "mxfp4" in fso.dense.FORMATS
    assert fso.dense.supported("mxfp4", "sm_120") is True
    assert fso.dense.supported("mxfp4", "sm_121") is True
    assert fso.dense.supported("mxfp4", "sm_100") is True
    assert fso.dense.supported("mxfp4", "sm_90") is False
    desc = fso.dense.describe()
    assert "mxfp4" in desc and "QMMA.SF.16832" in desc

    w_u8, sw_u8 = _make_mxfp4_weight(256, 256, seed=101)
    # Reject scale == 255 at first, mid, last, and non-contiguous views
    for idx in ((0, 0), (127, 4), (-1, -1)):
        bad = sw_u8.clone()
        bad[idx] = 255
        with pytest.raises(ValueError, match="255"):
            fso.dense.prepare_weight(w_u8, format="mxfp4", scale=bad)
    bad_nc = torch.full((256, 16), 127, dtype=torch.uint8, device="cuda")[:, ::2]
    bad_nc[100, 3] = 255
    with pytest.raises(ValueError, match="255"):
        fso.dense.prepare_weight(w_u8, format="mxfp4", scale=bad_nc)

    # Reject BF16 NaN; saturate ±Inf
    w_nan = torch.zeros((128, 128), dtype=torch.bfloat16, device="cuda")
    w_nan[17, 63] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        fso.dense.prepare_weight(w_nan, format="mxfp4")

    w_inf = torch.tensor([[float("inf")] * 32 + [float("-inf")] * 32 + [0.0] * 64] * 128, dtype=torch.bfloat16, device="cuda")
    wq_inf, sq_inf = _quantize_mxfp4_1x32(w_inf)
    assert (sq_inf[:, 0] == 254).all() and (sq_inf[:, 1] == 254).all()
    assert (wq_inf[:, :16] == 0x77).all() and (wq_inf[:, 16:32] == 0xFF).all()

    # Missing scale, extra scale with bf16, wrong dtype/shape, misaligned K, CPU tensor
    with pytest.raises(ValueError):
        fso.dense.prepare_weight(w_u8, format="mxfp4")
    with pytest.raises(ValueError):
        fso.dense.prepare_weight(torch.zeros((128, 256), dtype=torch.bfloat16, device="cuda"), format="mxfp4", scale=sw_u8[:128])
    with pytest.raises(ValueError):
        fso.dense.prepare_weight(w_u8.to(torch.float8_e4m3fn), format="mxfp4", scale=sw_u8)
    with pytest.raises(ValueError):
        fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8[:, :-1].contiguous())
    with pytest.raises(ValueError, match="128"):
        fso.dense.prepare_weight(torch.zeros((128, 192), dtype=torch.bfloat16, device="cuda"), format="mxfp4")
    with pytest.raises(ValueError):
        fso.dense.prepare_weight(w_u8.cpu(), format="mxfp4", scale=sw_u8.cpu())

    dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
    assert dw.kind == "mxfp4" and dw.weight.data_ptr() == w_u8.data_ptr()  # zero-copy!
    x = torch.randn((4, 256), dtype=torch.bfloat16, device="cuda", generator=_gen(102))
    with pytest.raises(NotImplementedError):
        fso.dense.linear(x, dw, activation="silu")

    # linear_quantized rejects N % 128 != 0
    for bad_n in (192, 12352):
        wb, swb = _make_mxfp4_weight(bad_n, 256, seed=103 + bad_n)
        dwb = fso.dense.prepare_weight(wb, format="mxfp4", scale=swb)
        with pytest.raises(ValueError, match="128"):
            fso.dense.linear_quantized(x, dwb)

    # 1B-misaligned DenseWeight handle rejected (never silently copied per call!)
    raw_w = torch.empty(w_u8.numel() + 16, dtype=torch.uint8, device="cuda")
    w_mis = raw_w[1 : 1 + w_u8.numel()].view(w_u8.shape)
    w_mis.copy_(w_u8)
    assert w_mis.data_ptr() % 16 == 1
    dw_mis = dataclasses.replace(dw, weight=w_mis)
    with pytest.raises(ValueError, match="16-byte"):
        fso.dense.linear(x, dw_mis)

    # Non-contiguous w_u8 / sw_u8 / x handled cleanly via prepare_weight + linear
    w_nc = torch.randint(0, 256, (256, 256), dtype=torch.uint8, device="cuda", generator=_gen(105))[:, ::2]
    sw_nc = torch.randint(124, 130, (256, 16), dtype=torch.uint8, device="cuda", generator=_gen(106))[:, ::2]
    x_nc = (torch.randn((8, 512), dtype=torch.bfloat16, device="cuda", generator=_gen(107)) * 0.5)[:, ::2]
    assert not w_nc.is_contiguous() and not sw_nc.is_contiguous() and not x_nc.is_contiguous()
    dw_nc = fso.dense.prepare_weight(w_nc, format="mxfp4", scale=sw_nc)
    y_nc = fso.dense.linear(x_nc, dw_nc)
    ref_nc = _dense_fp64_reference(x_nc.contiguous(), w_nc.contiguous(), sw_nc.contiguous())
    _assert_strict_fp64_parity(y_nc, ref_nc, ctx="dense_noncontig_w_sw_x")


def test_dense_all_16_e2m1_codes_and_extreme_scales_0ulp():
    """Non-canceling 0-ULP verification of ALL 16 E2M1 codes (lo & hi) & ALL 8 extreme UE8M0 scales (±6.0) across ALL 15 Dense `_fp4` cubins."""
    import build.manifest  # noqa: F401
    from build.manifest_dense import DENSE_SPECS

    expected_fp4 = {s.name for s in DENSE_SPECS if s.name.endswith("_fp4")}
    assert len(expected_fp4) == 15

    # 1. All 16 E2M1 codes (lo=even, hi=odd) + 8 non-canceling extreme UE8M0 scales (±6.0)
    #    on every Dense `_fp4` route covering ALL 15 cubins!
    extreme_bs = [0, 1, 10, 126, 127, 128, 244, 254]
    # Shapes engineered to hit all 15 Dense _fp4 cubins:
    #   smallm (8 cubins): m8_rt2, m8_rt1, m16_rt1, m64 x (bf16x, prequant)
    #   TMA    (7 cubins): 32x64, 64x64, 128x64, 128x128, 256x128, splitk, quant
    seen: set[str] = set()
    with _spy_kernels(seen):
        # Small-M (8 cubins) + 32x64 + splitk + quant on N=256
        for M, N, K, mode, env, do_pq, do_quant in [
            (4, 256, 512, "on", {}, True, False),                          # m8_rt2 bf16x + prequant
            (4, 256, 2048, "on", {}, True, False),                         # m8_rt1 bf16x + prequant
            (16, 256, 512, "on", {}, True, False),                         # m16_rt1 bf16x + prequant
            (32, 256, 4096, "on", {}, True, False),                        # m64 bf16x + prequant
            (16, 256, 512, "off", {}, False, False),                       # 32x64
            (16, 256, 2048, "off", {"FSO_FORCE_KSPLIT": "4"}, False, False),  # splitk
            (128, 256, 256, "off", {}, False, True),                       # quant
            (64, 12800, 256, "off", {}, False, False),                     # 64x64
            (256, 5120, 256, "off", {}, False, False),                     # 128x64
            (512, 6144, 256, "off", {}, False, False),                     # 128x128
            (2048, 16384, 256, "off", {}, False, False),                   # 256x128
        ]:
            # Build weight with ALL 16 E2M1 codes (lo & hi nibbles) in rows 0..31,
            # plus rows 64..79 carrying ±6.0 (codes 7 and 15) with all 8 extreme UE8M0 scales!
            w_nib = torch.zeros((N, K), dtype=torch.uint8, device="cuda")
            for c in range(16):
                w_nib[c, 2 * c] = c
                w_nib[16 + c, 2 * c + 1] = c
                w_nib[32 + c, 128 + 2 * c] = c
                w_nib[48 + c, 128 + 2 * c + 1] = c
            sw_u8 = torch.full((N, K // 32), 127, dtype=torch.uint8, device="cuda")
            for idx, b in enumerate(extreme_bs):
                w_nib[64 + 2 * idx, 0] = 7       # +6.0 (lo nibble, col 0)
                w_nib[64 + 2 * idx + 1, 1] = 15  # -6.0 (hi nibble, col 1)
                sw_u8[64 + 2 * idx, 0] = b
                sw_u8[64 + 2 * idx + 1, 0] = b
            w_u8 = (w_nib[:, 0::2] | (w_nib[:, 1::2] << 4)).contiguous()
            dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)

            # (a) All 16 codes + mid-range non-canceling extreme scales (b in {10, 126, 127, 128, 244} with x=1.0 -> ±6*2^(b-127))
            x = torch.ones((M, K), dtype=torch.bfloat16, device="cuda")
            ref = _dense_fp64_reference(x, w_u8, sw_u8)
            mid_cols = list(range(64)) + [64 + 2 * i + p for i in (2, 3, 4, 5, 6) for p in (0, 1)]
            with _env_override(FSO_SMALLM_ROUTE=mode, **env):
                if do_quant:
                    yq, sy = fso.dense.linear_quantized(x, dw)
                    yd = _dequant_sm120_mxfp8_act_f64(yq, sy)
                    assert _bf16_ulp_dist(yd[:, :64].to(torch.bfloat16), ref[:, :64]).max().item() == 0, "quant 16-code 0-ULP fail"
                else:
                    y = fso.dense.linear(x, dw)
                    assert _bf16_ulp_dist(y[:, mid_cols], ref[:, mid_cols]).max().item() == 0, (
                        f"16-code/non-canceling extreme scale 0-ULP fail M={M} N={N} K={K} mode={mode}"
                    )
                    if do_pq:
                        xq, sx = fso.dense.quantize_activation(x)
                        y_pq = fso.dense.linear(xq, dw, x_scale=sx)
                        assert _bf16_ulp_dist(y_pq[:, mid_cols], ref[:, mid_cols]).max().item() == 0, (
                            f"prequant 16-code/scale 0-ULP fail M={M} N={N} K={K}"
                        )

            # (b) Extreme boundary scales b in {0, 1, 254} with non-canceling x = 2^±112 -> output = ±6 * 2^±15 (exact BF16!)
            if not do_quant:
                for b_idx, x_exp in ((0, 112), (1, 112), (7, -112)):
                    xb = torch.zeros((M, K), dtype=torch.bfloat16, device="cuda")
                    xb[:, 0] = float(2.0 ** x_exp)
                    xb[:, 1] = float(2.0 ** x_exp)
                    ref_b = _dense_fp64_reference(xb, w_u8, sw_u8)
                    cols = [64 + 2 * b_idx, 64 + 2 * b_idx + 1]
                    with _env_override(FSO_SMALLM_ROUTE=mode, **env):
                        yb = fso.dense.linear(xb, dw)
                        assert _bf16_ulp_dist(yb[:, cols], ref_b[:, cols]).max().item() == 0, (
                            f"non-canceling extreme b={extreme_bs[b_idx]} (±6*2^±15) fail M={M} N={N} K={K}"
                        )

    missing = expected_fp4 - seen
    assert not missing, f"16-code/extreme-scale test missed Dense _fp4 cubins: {sorted(missing)}"


def test_dense_programmatic_all_15_fp4_cubins():
    """Programmatically verify ALL 15 new SM120 Dense `_fp4` cubins on random + heavy-tail/40x-outlier/448*2^e inputs."""
    import build.manifest  # noqa: F401
    from build.manifest_dense import DENSE_SPECS

    expected_fp4 = {s.name for s in DENSE_SPECS if s.name.endswith("_fp4")}
    assert len(expected_fp4) == 15, f"Expected 15 SM120 Dense _fp4 specs, got {len(expected_fp4)}"

    seen: set[str] = set()
    with _spy_kernels(seen):
        # 1. Small-M all 8 variants (m8_rt2, m8_rt1, m16_rt1, m64) x (bf16x, prequant)
        smallm_cases = [
            (4, 256, 512),     # m8_rt2 (M<=8, K<=1024)
            (4, 256, 2048),    # m8_rt1 (M<=8, K>1024)
            (16, 256, 512),    # m16_rt1 (M>8, K<=512)
            (32, 256, 4096),   # m64 (M>16, K>2048)
        ]
        for M, N, K in smallm_cases:
            w_u8, sw_u8 = _make_mxfp4_weight(N, K, seed=200 + M + K)
            dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
            x = _make_heavy_tail_and_boundary_x(M, K, seed=210 + M + K)
            ref = _dense_fp64_reference(x, w_u8, sw_u8)
            with _env_override(FSO_SMALLM_ROUTE="on"):
                y_bf = fso.dense.linear(x, dw)
                _assert_strict_fp64_parity(y_bf, ref, ctx=f"smallm_bf16x M={M} N={N} K={K}")
                xq, sx = fso.dense.quantize_activation(x)
                y_pq = fso.dense.linear(xq, dw, x_scale=sx)
                _assert_strict_fp64_parity(y_pq, ref, ctx=f"smallm_prequant M={M} N={N} K={K}")

        # 2. All 7 TMA GEMM variants (32x64, 64x64, 128x64, 128x128, 256x128, splitk, quant)
        tma_cases = [
            (16, 2048, 512, {}),                          # 32x64 (BK=128, STAGES=4)
            (16, 2048, 768, {}),                          # 32x64 (non-multiple-of-4 total_kp=6 tail!)
            (64, 12800, 512, {}),                         # 64x64 (BK=128, STAGES=3)
            (64, 2048, 4096, {}),                         # auto splitk (BK=128, STAGES=3, narrow-N M=64!)
            (256, 5120, 512, {}),                         # 128x64 (BK=128, STAGES=3)
            (512, 6144, 512, {}),                         # 128x128
            (2048, 16384, 256, {}),                       # 256x128
            (16, 256, 2048, {"FSO_FORCE_KSPLIT": "4"}),   # explicit splitk
        ]
        for M, N, K, env in tma_cases:
            w_u8, sw_u8 = _make_mxfp4_weight(N, K, seed=300 + M + N)
            dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
            x = _make_heavy_tail_and_boundary_x(M, K, seed=310 + M + N) if M <= 256 else (
                torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=_gen(310 + M + N)) * 0.5
            )
            ref = _dense_fp64_reference(x, w_u8, sw_u8)
            with _env_override(FSO_SMALLM_ROUTE="off", **env):
                y = fso.dense.linear(x, dw)
                _assert_strict_fp64_parity(y, ref, ctx=f"tma M={M} N={N} K={K} env={env}")

        # 3. Quantized-out (dense_mxfp8_quant_sm120_fp4) + splitk quantized-out (also exercises F-7(1) fp4_weights=True!)
        w_q, sw_q = _make_mxfp4_weight(512, 512, seed=390)
        dw_q = fso.dense.prepare_weight(w_q, format="mxfp4", scale=sw_q)
        x_q = _make_heavy_tail_and_boundary_x(128, 512, seed=391)
        b_q = torch.randn((512,), dtype=torch.bfloat16, device="cuda", generator=_gen(392)) * 0.1
        ref_q = _dense_fp64_reference(x_q, w_q, sw_q, bias=b_q, activation="gelu_erf")
        for force_ks in (None, "2"):
            with _env_override(FSO_FORCE_KSPLIT=force_ks):
                yq, sy = fso.dense.linear_quantized(x_q, dw_q, bias=b_q, activation="gelu_erf")
                yd = _dequant_sm120_mxfp8_act_f64(yq, sy)
                _assert_strict_fp64_parity(
                    yd.to(torch.bfloat16), ref_q, ctx=f"quant_out ks={force_ks}",
                    max_rel_l2=0.05, max_elem_rel=0.15, max_elem_rms_frac=0.08,
                )

    missing = expected_fp4 - seen
    assert not missing, f"Uncovered SM120 Dense _fp4 cubins: {sorted(missing)}"


_ISSUE15_PROJECTIONS = (
    (12288, 2048), (2048, 6144), (12352, 2048), (5120, 2048),
    (2048, 4096), (1024, 2048), (2048, 512),
)


@pytest.mark.parametrize("N,K", [
    *_ISSUE15_PROJECTIONS,
    (6160, 2048), (6144, 6144), (6144, 2048), (4096, 2048), (2048, 2048),
    (1, 256), (16, 256), (17, 256), (48, 512), (64, 512), (144, 512), (192, 512),
])
def test_dense_issue15_and_odd_n_shapes(N: int, K: int):
    w_u8, sw_u8 = _make_mxfp4_weight(N, K, seed=400 + N + K)
    dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
    assert dw.out_features == N and dw.in_features == K
    if N % 16 == 0:
        assert dw.weight.data_ptr() == w_u8.data_ptr()
    sizes = (1, 8, 16, 64, 130, 256, 2048) if (N, K) in _ISSUE15_PROJECTIONS else (1, 8, 16, 64, 130)
    for M in sizes:
        x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=_gen(410 + M + N)) * 0.5
        bias = torch.randn((N,), dtype=torch.bfloat16, device="cuda", generator=_gen(420 + N)) * 0.1
        res = torch.randn((M, N), dtype=torch.bfloat16, device="cuda", generator=_gen(430 + M + N)) * 0.1
        if (N, K) in _ISSUE15_PROJECTIONS:
            plain = fso.dense.linear(x, dw)
            reference = _dense_fp64_reference(x, w_u8, sw_u8)
            within_one = (_bf16_ulp_dist(plain, reference) <= 1).double().mean().item()
            assert within_one >= .999, (M, N, K, within_one)
        ref = _dense_fp64_reference(x, w_u8, sw_u8, bias=bias, residual=res, activation="gelu_erf")
        y = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
        assert tuple(y.shape) == (M, N)
        _assert_strict_fp64_parity(y, ref, ctx=f"dense shape M={M} N={N} K={K}")


def test_dense_oob_canary_poisoning():
    """Poison backing buffers outside [N, K/2], [N, K/32], bias[N:], and residual[:, N:] across N%16!=0 and ALL TMA/smallm tiles."""
    # 1. Odd N (including N%16!=0) + bias & residual NaN tail canaries across smallm, 32x64, splitk
    for N in (1, 16, 17, 33, 48, 127, 144, 255, 12352):
        K = 256
        pad_rows = 256
        w_buf = torch.full((N + pad_rows, K // 2), 0x77, dtype=torch.uint8, device="cuda")
        sw_buf = torch.full((N + pad_rows, K // 32), 255, dtype=torch.uint8, device="cuda")
        b_buf = torch.full((N + pad_rows,), float("nan"), dtype=torch.bfloat16, device="cuda")
        w_clean, sw_clean = _make_mxfp4_weight(N, K, seed=500 + N)
        b_clean = torch.randn((N,), dtype=torch.bfloat16, device="cuda", generator=_gen(505 + N)) * 0.1
        w_buf[:N].copy_(w_clean)
        sw_buf[:N].copy_(sw_clean)
        b_buf[:N].copy_(b_clean)

        dw = fso.dense.prepare_weight(w_buf[:N], format="mxfp4", scale=sw_buf[:N])
        for M in (1, 17, 130):
            x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=_gen(510 + M + N)) * 0.5
            r_buf = torch.full((M, N + 64), float("nan"), dtype=torch.bfloat16, device="cuda")
            r_clean = torch.randn((M, N), dtype=torch.bfloat16, device="cuda", generator=_gen(520 + M + N)) * 0.1
            r_buf[:, :N].copy_(r_clean)
            res_view = r_buf[:, :N].contiguous()
            # Keep oversized tail right after res_view storage too
            r_flat = torch.full((M * N + 256,), float("nan"), dtype=torch.bfloat16, device="cuda")
            r_flat[: M * N].copy_(r_clean.view(-1))
            res_tail_poisoned = r_flat[: M * N].view(M, N)
            ref = _dense_fp64_reference(x, w_clean, sw_clean, bias=b_clean, residual=res_view, activation="gelu_erf")
            for mode, env in (("auto", {}), ("off", {}), ("off", {"FSO_FORCE_KSPLIT": "2"})):
                with _env_override(FSO_SMALLM_ROUTE=mode, **env):
                    y = fso.dense.linear(x, dw, bias=b_buf[:N], residual=res_tail_poisoned, activation="gelu_erf")
                    _assert_strict_fp64_parity(y, ref, ctx=f"canary N={N} M={M} mode={mode} env={env}")
            assert torch.isnan(r_flat[M * N :]).all()
        assert (w_buf[N:] == 0x77).all()
        assert (sw_buf[N:] == 255).all()
        assert torch.isnan(b_buf[N:]).all()

    # 2. Persistent large-tile N%128!=0 tail canary (64x64, 128x64, 128x128, 256x128)
    for M, N, K in ((64, 12352, 256), (256, 5136, 256), (512, 6208, 256), (2048, 16400, 256)):
        pad_rows = 128
        w_buf = torch.full((N + pad_rows, K // 2), 0x77, dtype=torch.uint8, device="cuda")
        sw_buf = torch.full((N + pad_rows, K // 32), 255, dtype=torch.uint8, device="cuda")
        w_clean, sw_clean = _make_mxfp4_weight(N, K, seed=550 + M + N)
        w_buf[:N].copy_(w_clean)
        sw_buf[:N].copy_(sw_clean)
        dw = fso.dense.prepare_weight(w_buf[:N], format="mxfp4", scale=sw_buf[:N])
        x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=_gen(560 + M + N)) * 0.5
        ref = _dense_fp64_reference(x[:16], w_clean, sw_clean)
        with _env_override(FSO_SMALLM_ROUTE="off"):
            y = fso.dense.linear(x, dw)
            assert torch.isfinite(y).all(), f"persistent tail canary non-finite M={M} N={N}"
            _assert_strict_fp64_parity(y[:16], ref, ctx=f"persistent_canary M={M} N={N}")
        assert (w_buf[N:] == 0x77).all() and (sw_buf[N:] == 255).all()


def test_dense_edge_cases_bf16_aliasing_and_snapshots():
    # BF16 convenience path + M=0 + K=0 + x is residual aliasing (including K>4096 chunking!) + caller snapshot immutability
    N, K = 256, 256
    w_bf = torch.randn((N, K), dtype=torch.bfloat16, device="cuda", generator=_gen(600)) * 0.5
    w_snap = w_bf.clone()
    dw = fso.dense.prepare_weight(w_bf, format="mxfp4")
    assert torch.equal(w_bf, w_snap)

    # M == 0
    x0 = torch.empty((0, K), dtype=torch.bfloat16, device="cuda")
    y0 = fso.dense.linear(x0, dw)
    assert tuple(y0.shape) == (0, N) and y0.dtype == torch.bfloat16
    yq0, sy0 = fso.dense.linear_quantized(x0, dw)
    assert tuple(yq0.shape) == (0, N) and tuple(sy0.shape) == (0, N // 128)

    # K == 0 with bias + gelu_erf + residual
    x_k0 = torch.empty((4, 0), dtype=torch.bfloat16, device="cuda")
    w_k0 = torch.empty((N, 0), dtype=torch.uint8, device="cuda")
    s_k0 = torch.empty((N, 0), dtype=torch.int32, device="cuda")
    b_k0 = torch.randn((N,), dtype=torch.bfloat16, device="cuda", generator=_gen(601))
    r_k0 = torch.randn((4, N), dtype=torch.bfloat16, device="cuda", generator=_gen(602))
    y_k0 = torch.ops.fish_scales_ops.dense_linear(x_k0, w_k0, s_k0, "mxfp4", b_k0, None, r_k0, "gelu_erf")
    ref_k0 = (F.gelu(b_k0.float().unsqueeze(0).expand(4, -1), approximate="none") + r_k0.float()).to(torch.bfloat16)
    assert _bf16_ulp_dist(y_k0, ref_k0.double()).max().item() <= 1

    # x is residual aliasing (square 256x256 AND K > 4096 chunking 6144x6144 with bias + gelu_erf!)
    x_sq = torch.randn((16, 256), dtype=torch.bfloat16, device="cuda", generator=_gen(603)) * 0.5
    x_snap = x_sq.clone()
    w_u8, sw_u8 = _quantize_mxfp4_1x32(w_bf)
    y_alias = fso.dense.linear(x_sq, dw, residual=x_sq)
    assert torch.equal(x_sq, x_snap)
    _assert_strict_fp64_parity(y_alias, _dense_fp64_reference(x_sq, w_u8, sw_u8, residual=x_sq), ctx="x_is_residual_256")

    w_big, sw_big = _make_mxfp4_weight(6144, 6144, seed=610)
    dw_big = fso.dense.prepare_weight(w_big, format="mxfp4", scale=sw_big)
    b_big = torch.randn((6144,), dtype=torch.bfloat16, device="cuda", generator=_gen(611)) * 0.1
    for M_big in (4, 16):
        x_big = torch.randn((M_big, 6144), dtype=torch.bfloat16, device="cuda", generator=_gen(612 + M_big)) * 0.25
        x_big_snap = x_big.clone()
        y_big = fso.dense.linear(x_big, dw_big, bias=b_big, residual=x_big, activation="gelu_erf")
        assert torch.equal(x_big, x_big_snap), f"K>4096 x_is_residual mutated caller x at M={M_big}"
        ref_big = _dense_fp64_reference(x_big, w_big, sw_big, bias=b_big, residual=x_big, activation="gelu_erf")
        _assert_strict_fp64_parity(y_big, ref_big, ctx=f"x_is_residual_K6144 M={M_big}")


def test_dense_cuda_graph_1000_replay_mutation_dual_stream_and_fresh_proc():
    # 1. Fresh-process zero-warmup first-call CUDA Graph capture (seeded via FSO_TEST_SEED + NaN-poisoned replay)
    code = (
        f"import torch, fish_scales_ops as fso\n"
        f"g_rng = torch.Generator(device='cuda').manual_seed({690 + _SEED_SALT})\n"
        "w = torch.randint(0, 256, (12352, 1024), dtype=torch.uint8, device='cuda', generator=g_rng)\n"
        "sw = torch.full((12352, 64), 127, dtype=torch.uint8, device='cuda')\n"
        "dw = fso.dense.prepare_weight(w, format='mxfp4', scale=sw)\n"
        "x = torch.randn((8, 2048), dtype=torch.bfloat16, device='cuda', generator=g_rng)\n"
        "g = torch.cuda.CUDAGraph()\n"
        "s = torch.cuda.Stream()\n"
        "s.wait_stream(torch.cuda.current_stream())\n"
        "with torch.cuda.stream(s):\n"
        "    with torch.cuda.graph(g, stream=s):\n"
        "        y = fso.dense.linear(x, dw)\n"
        "torch.cuda.current_stream().wait_stream(s)\n"
        "y.fill_(float('nan'))\n"
        "g.replay()\n"
        "torch.cuda.synchronize()\n"
        "assert tuple(y.shape) == (8, 12352) and torch.isfinite(y).all()\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"Fresh-process Dense CUDA Graph failed:\n{r.stderr}"

    # 2. 1000-replay bitwise determinism + NaN-poisoned output + ALL-input (including zero-copy w_u8 & dw.scale!) mutation
    for M, N, K in ((4, 2048, 2048), (128, 12352, 512)):
        w_u8, sw_u8 = _make_mxfp4_weight(N, K, seed=700 + M + N)
        dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
        assert dw.weight.data_ptr() == w_u8.data_ptr()
        x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=_gen(710 + M)) * 0.5
        b = torch.randn((N,), dtype=torch.bfloat16, device="cuda", generator=_gen(711 + N)) * 0.1
        res = torch.randn((M, N), dtype=torch.bfloat16, device="cuda", generator=_gen(712 + M)) * 0.1

        y_eager = fso.dense.linear(x, dw, bias=b, residual=res, activation="gelu_erf")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_g = fso.dense.linear(x, dw, bias=b, residual=res, activation="gelu_erf")
        y_g.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        y_first = y_g.clone()
        assert torch.equal(y_first, y_eager)
        for _ in range(999):
            g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_g, y_first), "1000-replay bitwise non-determinism!"

        # Mutate ALL inputs in-place (x, b, res, zero-copy w_u8, AND dw.scale!) + NaN-poison y_g -> replay -> FP64!
        w_new, sw_new = _make_mxfp4_weight(N, K, seed=720 + M + N)
        dw_new = fso.dense.prepare_weight(w_new, format="mxfp4", scale=sw_new)
        w_u8.copy_(w_new)
        dw.scale.copy_(dw_new.scale)
        x.copy_(torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=_gen(730 + M)) * 0.5)
        b.copy_(torch.randn((N,), dtype=torch.bfloat16, device="cuda", generator=_gen(731 + N)) * 0.1)
        res.copy_(torch.randn((M, N), dtype=torch.bfloat16, device="cuda", generator=_gen(732 + M)) * 0.1)
        y_g.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ref_mut = _dense_fp64_reference(x, w_new, sw_new, bias=b, residual=res, activation="gelu_erf")
        _assert_strict_fp64_parity(y_g, ref_mut, ctx=f"dense_graph_mut_all M={M} N={N}")

    # 3. Dual-stream concurrent eager & graph replay
    w1, sw1 = _make_mxfp4_weight(512, 512, seed=750)
    w2, sw2 = _make_mxfp4_weight(12352, 512, seed=751)
    dw1 = fso.dense.prepare_weight(w1, format="mxfp4", scale=sw1)
    dw2 = fso.dense.prepare_weight(w2, format="mxfp4", scale=sw2)
    x1 = torch.randn((8, 512), dtype=torch.bfloat16, device="cuda", generator=_gen(752)) * 0.5
    x2 = torch.randn((64, 512), dtype=torch.bfloat16, device="cuda", generator=_gen(753)) * 0.5
    ref1 = _dense_fp64_reference(x1, w1, sw1)
    ref2 = _dense_fp64_reference(x2, w2, sw2)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    s1.wait_stream(torch.cuda.current_stream())
    s2.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s1):
        y1 = fso.dense.linear(x1, dw1)
    with torch.cuda.stream(s2):
        y2 = fso.dense.linear(x2, dw2)
    torch.cuda.synchronize()
    _assert_strict_fp64_parity(y1, ref1, ctx="dual_stream_s1")
    _assert_strict_fp64_parity(y2, ref2, ctx="dual_stream_s2")


# =============================================================================
# PART B.2 — SM120 Native MoE MXFP4A8 Verification (F-1, F-3, F-5, F-6)
# =============================================================================

def test_moe_supported_describe_and_rejections():
    assert "mxfp4" in fso.moe.FORMATS
    assert fso.moe.supported("mxfp4", "sm_120") is True
    assert fso.moe.supported("mxfp4", "sm_121") is True
    assert fso.moe.supported("mxfp4", "sm_100") is True
    assert fso.moe.supported("mxfp4", "sm_90") is False
    desc = fso.moe.describe()
    assert "mxfp4" in desc and "ordered FC2 reduction" in desc

    E, H, I = 4, 256, 128
    w13, sw13, w2, sw2 = _make_mxfp4_experts(E, H, I, seed=800)

    bad13 = sw13.clone()
    bad13[0, 0, 0] = 255
    with pytest.raises(ValueError, match="255"):
        fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=bad13, sw2=sw2)
    bad2 = sw2.clone()
    bad2[-1, -1, -1] = 255
    with pytest.raises(ValueError, match="255"):
        fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=bad2)

    with pytest.raises(ValueError):
        fso.moe.prepare_experts(w13, w2, format="mxfp4")

    # The MoE API consumes packed checkpoint bytes only.
    with pytest.raises(ValueError):
        fso.moe.prepare_experts(w13.to(torch.bfloat16), w2.to(torch.bfloat16), format="mxfp4")

    experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    assert experts.kind == "mxfp4" and experts.w2.data_ptr() == w2.data_ptr()
    assert fso.moe.transient_bytes(experts, 0, 2) == 0
    assert fso.moe.transient_bytes(experts, 64, 2) > 0


def test_moe_exact_nibble_order_and_tiny_scales():
    """All 16 E2M1 codes (lo & hi) across all 13 MoE `_fp4` cubins + F-1 tiny-scale sweep b1 in {64..127} (fused == unfused)."""
    import build.manifest  # noqa: F401
    from build.manifest_moe import MOE_SPECS

    expected_fp4 = {s.name for s in MOE_SPECS if s.name.endswith("_fp4")}
    assert len(expected_fp4) == 13

    # 1. All 16 E2M1 codes (lo=even, hi=odd) tested on all 13 MoE `_fp4` cubins (bitwise FP4==FP8)!
    E, H, I = 4, 256, 128
    w13_nib = torch.zeros((E, 2 * I, H), dtype=torch.uint8, device="cuda")
    w2_nib = torch.zeros((E, H, I), dtype=torch.uint8, device="cuda")
    for c in range(16):
        # Put code c in gate (even col -> lo nibble) and up (odd col -> hi nibble) across rows 0..31
        w13_nib[1, c, 2 * c] = c
        w13_nib[1, I + c, 2 * c] = 2           # up = +1.0
        w13_nib[1, 16 + c, 2 * c + 1] = c      # odd col -> hi nibble
        w13_nib[1, I + 16 + c, 2 * c + 1] = 2  # up = +1.0
        w2_nib[1, c, 2 * c] = c
        w2_nib[1, 16 + c, 2 * c + 1] = c
    w13_u8 = (w13_nib[..., 0::2] | (w13_nib[..., 1::2] << 4)).contiguous()
    w2_u8 = (w2_nib[..., 0::2] | (w2_nib[..., 1::2] << 4)).contiguous()
    sw13_u8 = torch.full((E, 2 * I, H // 32), 127, dtype=torch.uint8, device="cuda")
    sw2_u8 = torch.full((E, H, I // 32), 127, dtype=torch.uint8, device="cuda")
    experts = fso.moe.prepare_experts(w13_u8, w2_u8, format="mxfp4", sw13=sw13_u8, sw2=sw2_u8)
    ex_fp8 = fso.moe.prepare_experts(
        _dequant_mxfp4_3d_f64(w13_u8, sw13_u8).to(torch.bfloat16),
        _dequant_mxfp4_3d_f64(w2_u8, sw2_u8).to(torch.bfloat16),
        format="mxfp8",
    )
    hidden = torch.ones((4, H), dtype=torch.bfloat16, device="cuda")
    ids = torch.full((4, 1), 1, dtype=torch.int32, device="cuda")
    wts = torch.ones((4, 1), dtype=torch.float32, device="cuda")
    # Fused FC1 keeps the accumulators in FP32. Only unfused FC1 materializes
    # BF16 gate and up rows, as in the existing SM120 MXFP8 backend.
    y_fp8_ref = fso.moe.layer(hidden, ex_fp8, ids, wts)
    y_fp32_ref = _moe_fp64_reference(hidden, w13_u8, sw13_u8, w2_u8, sw2_u8, ids, wts).bfloat16()

    seen_16: set[str] = set()
    with _spy_kernels(seen_16):
        for ft in ("16,64", "16,128,2", "16,128,4", "64,128", "64,256"):
            for fused in ("1", "0"):
                with _env_override(FSO_FORCE_TILE=ft, FSO_FC1_FUSED=fused, FSO_MOE_COMPACT="1"):
                    y = fso.moe.layer(hidden, experts, ids, wts)
                    assert torch.equal(y, y_fp32_ref if fused == "1" else y_fp8_ref), (ft, fused)
        for compact in ("0", "1"):
            for fused in ("1", "0"):
                with _env_override(FSO_FORCE_TILE="128,128", FSO_FC1_FUSED=fused, FSO_MOE_COMPACT=compact):
                    y = fso.moe.layer(hidden, experts, ids, wts)
                    assert torch.equal(y, y_fp32_ref if fused == "1" else y_fp8_ref), (compact, fused)

    missing_16 = expected_fp4 - seen_16
    assert not missing_16, f"16-code MoE test missed cubins: {sorted(missing_16)}"

    # 2. F-1 REGRESSION: exact tiny-scale sweep b1 in {64, 66, 67, 68, 69, 70, 80, 90, 92, 94, 110, 127}
    #    on BOTH FSO_FC1_FUSED=1 (all 3 epilogue families: BN=64, BN=128, BN=256) AND FSO_FC1_FUSED=0 (compact & masked)!
    w13_s = torch.zeros((2, 2 * 128, 128 // 2), dtype=torch.uint8, device="cuda")
    w13_s[0, 0, 0] = 0x02      # gate[0] col 0 = +1.0
    w13_s[0, 128, 0] = 0x02    # up[0]   col 0 = +1.0
    w2_s = torch.zeros((2, 128, 128 // 2), dtype=torch.uint8, device="cuda")
    w2_s[0, 0, 0] = 0x02       # w2[0, 0] = +1.0
    h_s = torch.zeros((2, 128), dtype=torch.bfloat16, device="cuda")
    h_s[:, 0] = 1.0
    ids_s = torch.zeros((2, 1), dtype=torch.int32, device="cuda")
    wts_s = torch.ones((2, 1), dtype=torch.float32, device="cuda")

    for b1 in (64, 66, 67, 68, 69, 70, 80, 90, 92, 94, 110, 127):
        b2 = max(127, min(254, 130 - 2 * (b1 - 127)))
        sw13_s = torch.full((2, 256, 4), 127, dtype=torch.uint8, device="cuda")
        sw13_s[0, 0, 0] = b1
        sw13_s[0, 128, 0] = b1
        sw2_s = torch.full((2, 128, 4), 127, dtype=torch.uint8, device="cuda")
        sw2_s[0, 0, 0] = b2
        ex_s = fso.moe.prepare_experts(w13_s, w2_s, format="mxfp4", sw13=sw13_s, sw2=sw2_s)
        ref_s = _moe_fp64_reference(h_s, w13_s, sw13_s, w2_s, sw2_s, ids_s, wts_s, swiglu_amax_floor=0.0)
        expected_v = ref_s[0, 0].item()
        assert expected_v >= 0.99, f"Bad tiny-scale test construction at b1={b1}"
        # Test fused decode (16,64), fused dec16x128 (16,128), fused pf64x256 (64,256), fused prefill (128,128),
        # AND unfused compact & masked (FSO_FC1_FUSED=0)!
        results = {}
        for label, env in [
            ("fused_dec64", {"FSO_FC1_FUSED": "1", "FSO_FORCE_TILE": "16,64", "FSO_MOE_COMPACT": "1"}),
            ("fused_bn128", {"FSO_FC1_FUSED": "1", "FSO_FORCE_TILE": "16,128,2", "FSO_MOE_COMPACT": "1"}),
            ("fused_bn256", {"FSO_FC1_FUSED": "1", "FSO_FORCE_TILE": "64,256", "FSO_MOE_COMPACT": "1"}),
            ("fused_pf128", {"FSO_FC1_FUSED": "1", "FSO_FORCE_TILE": "128,128", "FSO_MOE_COMPACT": "1"}),
            ("unfused_compact", {"FSO_FC1_FUSED": "0", "FSO_FORCE_TILE": "16,64", "FSO_MOE_COMPACT": "1"}),
            ("unfused_masked", {"FSO_FC1_FUSED": "0", "FSO_FORCE_TILE": "16,64", "FSO_MOE_COMPACT": "0"}),
        ]:
            with _env_override(**env):
                y_s = fso.moe.layer(h_s, ex_s, ids_s, wts_s)
                results[label] = y_s
                assert _bf16_ulp_dist(y_s, ref_s).max().item() <= 1, (
                    f"F-1 tiny-scale fail b1={b1} b2={b2} {label}: got {y_s[0, 0].item()} vs ref {expected_v}"
                )
        # Fused and unfused MUST match bitwise!
        assert torch.equal(results["fused_dec64"], results["unfused_compact"]), (
            f"F-1 fused vs unfused_compact mismatch at b1={b1}: "
            f"{results['fused_dec64'][0,0].item()} vs {results['unfused_compact'][0,0].item()}"
        )
        assert torch.equal(results["fused_dec64"], results["unfused_masked"]), (
            f"F-1 fused vs unfused_masked mismatch at b1={b1}"
        )

    # 3. Random tiny UE8M0 scales b in {80, 90, 92, 94} on BOTH FSO_FC1_FUSED=1 and FSO_FC1_FUSED=0
    for b_tiny in (80, 90, 92, 94):
        b_comp = min(254, 127 + 2 * (127 - b_tiny) - 4)
        w13_t, sw13_t, w2_t, sw2_t = _make_mxfp4_experts(4, 256, 128, seed=850 + b_tiny)
        sw13_t.fill_(b_tiny)
        sw2_t.fill_(b_comp)
        ex_t = fso.moe.prepare_experts(w13_t, w2_t, format="mxfp4", sw13=sw13_t, sw2=sw2_t)
        h_t = torch.randn((8, 256), dtype=torch.bfloat16, device="cuda", generator=_gen(851 + b_tiny)) * 0.5
        ids_t = torch.randint(0, 4, (8, 2), dtype=torch.int32, device="cuda", generator=_gen(852 + b_tiny))
        wts_t = torch.full((8, 2), 0.5, dtype=torch.float32, device="cuda")
        ref_t = _moe_fp64_reference(h_t, w13_t, sw13_t, w2_t, sw2_t, ids_t, wts_t, swiglu_amax_floor=0.0)
        y_by_fused = {}
        for fused in ("1", "0"):
            with _env_override(FSO_FC1_FUSED=fused):
                y_t = fso.moe.layer(h_t, ex_t, ids_t, wts_t)
                y_by_fused[fused] = y_t
                assert y_t.abs().max().item() > 0.0, f"Tiny-scale MoE collapsed to zero at b={b_tiny} fused={fused}!"
                _assert_strict_fp64_parity(
                    y_t, ref_t, ctx=f"moe_tiny_scales b={b_tiny} fused={fused}",
                    max_rel_l2=0.04, max_elem_rel=0.35, max_elem_rms_frac=0.30,
                )
        _assert_strict_fp64_parity(y_by_fused["1"], ref_t, ctx=f"tiny fused FP32 b={b_tiny}")
        assert (y_by_fused["1"].double() - ref_t).norm() <= (y_by_fused["0"].double() - ref_t).norm()


def test_moe_programmatic_all_13_fp4_cubins():
    """Programmatically verify all 13 SM120 MoE `_fp4` cubins on random + heavy-tail/40x-outlier/448*2^e inputs."""
    import build.manifest  # noqa: F401
    from build.manifest_moe import MOE_SPECS

    expected_fp4 = {s.name for s in MOE_SPECS if s.name.endswith("_fp4")}
    assert len(expected_fp4) == 13, f"Expected 13 SM120 MoE _fp4 specs, got {len(expected_fp4)}"

    E, H, I = 8, 256, 128
    w13, sw13, w2, sw2 = _make_mxfp4_experts(E, H, I, seed=900)
    experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    ex_fp8 = fso.moe.prepare_experts(
        _dequant_mxfp4_3d_f64(w13, sw13).to(torch.bfloat16),
        _dequant_mxfp4_3d_f64(w2, sw2).to(torch.bfloat16),
        format="mxfp8",
    )
    h = _make_heavy_tail_and_boundary_x(8, H, seed=901)
    ids = torch.randint(0, E, (8, 2), dtype=torch.int32, device="cuda", generator=_gen(902))
    wts = torch.softmax(torch.randn((8, 2), dtype=torch.float32, device="cuda", generator=_gen(903)), dim=-1)
    ref = _moe_fp64_reference(h, w13, sw13, w2, sw2, ids, wts)
    y_fp8_ref = fso.moe.layer(h, ex_fp8, ids, wts)

    seen: set[str] = set()
    with _spy_kernels(seen):
        for ft in ("16,64", "16,128,2", "16,128,4", "64,128", "64,256"):
            for fused in ("1", "0"):
                with _env_override(FSO_FORCE_TILE=ft, FSO_FC1_FUSED=fused, FSO_MOE_COMPACT="1"):
                    y = fso.moe.layer(h, experts, ids, wts)
                    if fused == "1":
                        assert (y.double() - ref).norm() <= (y_fp8_ref.double() - ref).norm(), ft
                    _assert_strict_fp64_parity(y, ref, ctx=f"moe_3d ft={ft} fused={fused}", max_rel_l2=.003 if fused == "1" else .025, max_elem_rel=0.30, max_elem_rms_frac=0.25)

        for compact in ("0", "1"):
            for fused in ("1", "0"):
                with _env_override(FSO_FORCE_TILE="128,128", FSO_FC1_FUSED=fused, FSO_MOE_COMPACT=compact):
                    y = fso.moe.layer(h, experts, ids, wts)
                    if fused == "1":
                        assert (y.double() - ref).norm() <= (y_fp8_ref.double() - ref).norm(), compact
                    _assert_strict_fp64_parity(y, ref, ctx=f"moe_prefill compact={compact} fused={fused}", max_rel_l2=.003 if fused == "1" else .025, max_elem_rel=0.30, max_elem_rms_frac=0.25)

    missing = expected_fp4 - seen
    assert not missing, f"Uncovered SM120 MoE _fp4 cubins: {sorted(missing)}"


@pytest.mark.parametrize("E,M", [(128, 1), (128, 8), (128, 64), (128, 256), (256, 8)])
def test_moe_qwen35_shapes_and_edge_cases(E: int, M: int):
    H, I, topk = 2048, 512, 8
    w13, sw13, w2, sw2 = _make_mxfp4_experts(E, H, I, seed=1000 + E + M, scale_lo=121, scale_hi=127)
    experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    h = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=_gen(1010 + M)) * 0.25
    ids = torch.topk(torch.randn((M, E), device="cuda", generator=_gen(1020 + M)), topk, dim=-1).indices.to(torch.int32)
    wts = torch.softmax(torch.randn((M, topk), dtype=torch.float32, device="cuda", generator=_gen(1030 + M)), dim=-1)
    bias = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=_gen(1040 + M)) * 0.1
    bscale = torch.randn((M,), dtype=torch.float32, device="cuda", generator=_gen(1050 + M)) * 0.5

    y = fso.moe.layer(h, experts, ids, wts, bias=bias, bias_scale=bscale)
    ref = _moe_fp64_reference(h, w13, sw13, w2, sw2, ids, wts, bias=bias, bias_scale=bscale)
    _assert_strict_fp64_parity(y, ref, ctx=f"qwen35 E={E} M={M}", max_rel_l2=0.025, max_elem_rel=0.35, max_elem_rms_frac=0.35)

    # FSO_MOE_FUSED_COMBINE=1 parity at M=256!
    if E == 128 and M == 256:
        with _env_override(FSO_MOE_FUSED_COMBINE="1"):
            y_fc = fso.moe.layer(h, experts, ids, wts, bias=bias, bias_scale=bscale)
        _assert_strict_fp64_parity(y_fc, ref, ctx="qwen35_M256_fused_combine", max_rel_l2=0.025, max_elem_rel=0.35, max_elem_rms_frac=0.35)

    # Edge cases on E=128, M=8: all-skip, single-hot, padded 256/1, M=0, [logits]+shared_gate, F-3 duplicate-ID masked!
    if E == 128 and M == 8:
        ids_skip = torch.full((M, topk), -1, dtype=torch.int32, device="cuda")
        ids_skip[0, 0] = E + 5
        y_skip = fso.moe.layer(h, experts, ids_skip, wts)
        assert (y_skip == 0).all()

        ids_hot = torch.full((M, topk), 3, dtype=torch.int32, device="cuda")
        y_hot = fso.moe.layer(h, experts, ids_hot, wts)
        ref_hot = _moe_fp64_reference(h, w13, sw13, w2, sw2, ids_hot, wts)
        _assert_strict_fp64_parity(y_hot, ref_hot, ctx="qwen35_single_hot", max_rel_l2=0.025, max_elem_rel=0.35, max_elem_rms_frac=0.35)

        # Padded 256/1 (only row 0 live, rows 1..255 skipped with -1)
        h_pad = torch.randn((256, H), dtype=torch.bfloat16, device="cuda", generator=_gen(1060)) * 0.25
        ids_pad = torch.full((256, topk), -1, dtype=torch.int32, device="cuda")
        ids_pad[0] = torch.arange(topk, dtype=torch.int32, device="cuda")
        wts_pad = torch.full((256, topk), 1.0 / topk, dtype=torch.float32, device="cuda")
        y_pad = fso.moe.layer(h_pad, experts, ids_pad, wts_pad)
        assert (y_pad[1:] == 0).all()
        ref_pad0 = _moe_fp64_reference(h_pad[:1], w13, sw13, w2, sw2, ids_pad[:1], wts_pad[:1])
        _assert_strict_fp64_parity(y_pad[:1], ref_pad0, ctx="qwen35_padded_256_1", max_rel_l2=0.025, max_elem_rel=0.35, max_elem_rms_frac=0.35)

        # M == 0
        y0 = fso.moe.layer(h[:0], experts, ids[:0], wts[:0])
        assert tuple(y0.shape) == (0, H)

        # [logits] routing (moe_topk_from_logits + with_shared_gate)
        logits_r = torch.randn((M, E + 1), dtype=torch.bfloat16, device="cuda", generator=_gen(1065))
        ids_l, wts_l, sg_l = torch.ops.fish_scales_ops.moe_topk_from_logits(logits_r, topk, True, True)
        y_l = fso.moe.layer(h, experts, ids_l, wts_l, bias=bias, bias_scale=sg_l)
        ref_l = _moe_fp64_reference(h, w13, sw13, w2, sw2, ids_l, wts_l, bias=bias, bias_scale=sg_l)
        _assert_strict_fp64_parity(y_l, ref_l, ctx="qwen35_logits_shared_gate", max_rel_l2=0.025, max_elem_rel=0.35, max_elem_rms_frac=0.35)

        # F-3 REGRESSION: duplicate expert IDs (M=17, topk=4, 68 slots all -> expert 3) in BOTH compact & masked modes!
        E_d, H_d, I_d, M_d, tk_d = 8, 256, 128, 17, 4
        w13_d, sw13_d, w2_d, sw2_d = _make_mxfp4_experts(E_d, H_d, I_d, seed=1070)
        ex_d4 = fso.moe.prepare_experts(w13_d, w2_d, format="mxfp4", sw13=sw13_d, sw2=sw2_d)
        ex_d8 = fso.moe.prepare_experts(
            _dequant_mxfp4_3d_f64(w13_d, sw13_d).to(torch.bfloat16),
            _dequant_mxfp4_3d_f64(w2_d, sw2_d).to(torch.bfloat16),
            format="mxfp8",
        )
        h_d = torch.randn((M_d, H_d), dtype=torch.bfloat16, device="cuda", generator=_gen(1071)) * 0.25
        ids_d = torch.full((M_d, tk_d), 3, dtype=torch.int32, device="cuda")
        wts_d = torch.full((M_d, tk_d), 0.25, dtype=torch.float32, device="cuda")
        ref_d = _moe_fp64_reference(h_d, w13_d, sw13_d, w2_d, sw2_d, ids_d, wts_d)
        for compact in ("1", "0"):
            with _env_override(FSO_MOE_COMPACT=compact):
                y_d4 = fso.moe.layer(h_d, ex_d4, ids_d, wts_d)
                with _env_override(FSO_MOE_COMPACT="1"):
                    y_d8 = fso.moe.layer(h_d, ex_d8, ids_d, wts_d)
                assert (y_d4.double() - ref_d).norm() <= (y_d8.double() - ref_d).norm(), compact
                _assert_strict_fp64_parity(
                    y_d4, ref_d, ctx=f"F-3_dup_ids compact={compact}",
                    max_rel_l2=0.003, max_elem_rel=0.35, max_elem_rms_frac=0.35,
                )


def test_moe_cuda_graph_fresh_proc_mutation_and_dual_stream():
    # 1. Fresh-process zero-warmup first-call CUDA Graph capture (seeded via FSO_TEST_SEED + NaN-poisoned replay)
    code = (
        f"import torch, fish_scales_ops as fso\n"
        f"g_rng = torch.Generator(device='cuda').manual_seed({1090 + _SEED_SALT})\n"
        "E, H, I = 16, 256, 128\n"
        "w13 = torch.randint(0, 256, (E, 2*I, H//2), dtype=torch.uint8, device='cuda', generator=g_rng)\n"
        "sw13 = torch.full((E, 2*I, H//32), 127, dtype=torch.uint8, device='cuda')\n"
        "w2 = torch.randint(0, 256, (E, H, I//2), dtype=torch.uint8, device='cuda', generator=g_rng)\n"
        "sw2 = torch.full((E, H, I//32), 127, dtype=torch.uint8, device='cuda')\n"
        "ex = fso.moe.prepare_experts(w13, w2, format='mxfp4', sw13=sw13, sw2=sw2)\n"
        "h = torch.randn((8, H), dtype=torch.bfloat16, device='cuda', generator=g_rng)\n"
        "ids = torch.randint(0, E, (8, 4), dtype=torch.int32, device='cuda', generator=g_rng)\n"
        "wts = torch.full((8, 4), 0.25, dtype=torch.float32, device='cuda')\n"
        "g = torch.cuda.CUDAGraph()\n"
        "s = torch.cuda.Stream()\n"
        "s.wait_stream(torch.cuda.current_stream())\n"
        "with torch.cuda.stream(s):\n"
        "    with torch.cuda.graph(g, stream=s):\n"
        "        y = fso.moe.layer(h, ex, ids, wts)\n"
        "torch.cuda.current_stream().wait_stream(s)\n"
        "y.fill_(float('nan'))\n"
        "g.replay()\n"
        "torch.cuda.synchronize()\n"
        "assert tuple(y.shape) == (8, H) and torch.isfinite(y).all()\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"Fresh-process MoE CUDA Graph failed:\n{r.stderr}"

    # 2. ALL-input in-place mutation (h, ids, wts, bias, bscale, AND zero-copy w2!) + NaN-poisoned replay vs FP64
    E, H, I, M, topk = 32, 512, 256, 16, 4
    w13, sw13, w2, sw2 = _make_mxfp4_experts(E, H, I, seed=1100)
    ex = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    assert ex.w2.data_ptr() == w2.data_ptr()
    h = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=_gen(1101)) * 0.25
    ids = torch.randint(0, E, (M, topk), dtype=torch.int32, device="cuda", generator=_gen(1102))
    wts = torch.softmax(torch.randn((M, topk), dtype=torch.float32, device="cuda", generator=_gen(1103)), dim=-1)
    bias = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=_gen(1104)) * 0.1
    bscale = torch.randn((M,), dtype=torch.float32, device="cuda", generator=_gen(1105)) * 0.5

    y_eager = fso.moe.layer(h, ex, ids, wts, bias=bias, bias_scale=bscale)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_g = fso.moe.layer(h, ex, ids, wts, bias=bias, bias_scale=bscale)
    y_g.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_g, y_eager)

    # Mutate ALL 6 inputs in-place (including zero-copy w2!) + NaN-poison y_g -> replay -> verify vs FP64!
    _, _, w2_new, _ = _make_mxfp4_experts(E, H, I, seed=1105)
    w2.copy_(w2_new)
    h.copy_(torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=_gen(1106)) * 0.25)
    ids.copy_(torch.randint(0, E, (M, topk), dtype=torch.int32, device="cuda", generator=_gen(1107)))
    wts.copy_(torch.softmax(torch.randn((M, topk), dtype=torch.float32, device="cuda", generator=_gen(1108)), dim=-1))
    bias.copy_(torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=_gen(1109)) * 0.1)
    bscale.copy_(torch.randn((M,), dtype=torch.float32, device="cuda", generator=_gen(1110)) * 0.5)
    y_g.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    ref_mut = _moe_fp64_reference(h, w13, sw13, w2_new, sw2, ids, wts, bias=bias, bias_scale=bscale)
    _assert_strict_fp64_parity(y_g, ref_mut, ctx="moe_graph_6input_mut", max_rel_l2=0.025, max_elem_rel=0.35, max_elem_rms_frac=0.35)

    # 3. Dual-stream concurrent MoE execution
    h2 = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=_gen(1111)) * 0.25
    ids2 = torch.topk(torch.randn((M, E), device="cuda", generator=_gen(1112)), topk, dim=-1).indices.to(torch.int32)
    wts2 = torch.softmax(torch.randn((M, topk), dtype=torch.float32, device="cuda", generator=_gen(1113)), dim=-1)
    ref2 = _moe_fp64_reference(h2, w13, sw13, w2_new, sw2, ids2, wts2)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    s1.wait_stream(torch.cuda.current_stream())
    s2.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s1):
        y1 = fso.moe.layer(h, ex, ids, wts, bias=bias, bias_scale=bscale)
    with torch.cuda.stream(s2):
        y2 = fso.moe.layer(h2, ex, ids2, wts2)
    torch.cuda.synchronize()
    _assert_strict_fp64_parity(y1, ref_mut, ctx="moe_dual_s1", max_rel_l2=0.025, max_elem_rel=0.35, max_elem_rms_frac=0.35)
    _assert_strict_fp64_parity(y2, ref2, ctx="moe_dual_s2", max_rel_l2=0.025, max_elem_rel=0.35, max_elem_rms_frac=0.35)


@pytest.mark.parametrize("pdl", [False, True])
def test_moe_replay_1000_padded_invalid_and_two_streams(pdl: bool):
    """Check each replay, with padded rows and invalid 64-bit IDs, on two concurrent graphs."""
    E, H, I, M, topk = 16, 2048, 512, 8, 8
    w13, sw13, w2, sw2 = _make_mxfp4_experts(E, H, I, seed=1441, scale_lo=121, scale_hi=127)
    ex = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    runs = []
    with _env_override(FSO_DISABLE_PDL="0" if pdl else "1", FSO_MOE_FUSED_COMBINE="1"):
        for i, stream in enumerate(streams):
            x = torch.randn((M, H), device="cuda", dtype=torch.bfloat16, generator=_gen(1442 + i))
            ids = torch.randint(E, (M, topk), device="cuda", dtype=torch.int64, generator=_gen(1444 + i))
            wts = torch.randn((M, topk), device="cuda", generator=_gen(1446 + i))
            ids[0].fill_(3)
            ids[1, :4] = torch.tensor([-1, E, 2**32 + 2, -(2**32) + 1], device="cuda")
            ids[5:].fill_(-1)
            ids32 = torch.where((ids >= 0) & (ids < E), ids, -1).int()
            ref = fso.moe.layer(x, ex, ids32, wts)
            assert not ref[5:].count_nonzero().item()
            assert torch.equal(ref, fso.moe.layer(x, ex, ids, wts))
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = fso.moe.layer(x, ex, ids, wts)
            with torch.cuda.stream(stream):
                failures = torch.zeros((), dtype=torch.int32, device="cuda")
            runs.append((x, ids, wts, ref, stream, graph, y, failures))

        for _ in range(1000):
            for _, _, _, ref, stream, graph, y, failures in runs:
                with torch.cuda.stream(stream):
                    y.fill_(float("nan"))
                    graph.replay()
                    failures.add_((y != ref).any())
        for _, _, _, _, stream, _, _, failures in runs:
            torch.cuda.current_stream().wait_stream(stream)
            assert failures.item() == 0


def test_green_context_native_dense_and_moe():
    """Run a narrow green stream and the default stream against the same models."""
    if not hasattr(torch.cuda, "GreenContext"):
        pytest.skip("PyTorch does not expose CUDA green contexts")
    E, H, I, M = 16, 2048, 512, 8
    w13, sw13, w2, sw2 = _make_mxfp4_experts(E, H, I, seed=1534, scale_lo=121, scale_hi=127)
    ex = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    w, sw = _make_mxfp4_weight(12352, H, seed=1535)
    dw = fso.dense.prepare_weight(w, format="mxfp4", scale=sw)
    x = torch.randn((M, H), device="cuda", dtype=torch.bfloat16, generator=_gen(1536))
    ids = torch.randint(E, (M, 8), device="cuda", dtype=torch.int32, generator=_gen(1537))
    wts = torch.randn(ids.shape, device="cuda", generator=_gen(1538))
    ids[5:].fill_(-1)
    ref1 = fso.dense.linear(x, dw)
    ref2 = fso.moe.layer(x, ex, ids, wts)
    ctx = torch.cuda.GreenContext.create(num_sms=32)
    green = ctx.Stream()
    green.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(green):
        first = fso.dense.linear(x, dw)
        second = fso.moe.layer(x, ex, ids, wts)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=green):
            y = fso.dense.linear(x, dw)
            z = fso.moe.layer(x, ex, ids, wts)
        graph.replay()
    torch.cuda.current_stream().wait_stream(green)
    assert torch.equal(first, ref1) and torch.equal(second, ref2)
    assert torch.equal(y, ref1) and torch.equal(z, ref2)
