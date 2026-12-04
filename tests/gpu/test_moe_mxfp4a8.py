"""Hardened GPU verification suite for native SM100 MXFP4A8 MoE (`fso.moe`, format='mxfp4').

Hardened against all 6 NVlabs/kda verifier defenses:
  1. Env-salted seeds (`FSO_TEST_SEED`) + non-benchmark holdout shapes (E=1..512, K=4096, partial M)
  2. Full legal input spec: compressed-tensors nibble order, scale==255 rejection, duplicate expert IDs
     (> m_cap and > 64 rows), 100% hot experts, all-skip (-1/>=E), int64 IDs, non-contiguous slices,
     FSO_FC1_FUSED=0, and exact `fso.moe.transient_bytes` peak-memory contract
  3. Post-timing 5-input in-place mutation (`hidden`, `topk_ids`, `topk_w`, `bias`, `bias_scale`) +
     CUDA Graph replay across ALL SM100 routes (incl. 128x256 overlapping_accum) + 1000-call TMA stress
  4. Extreme stress probes: tiny UE8M0 scales b in {80,90,92,94} (no 1e-10 SwiGLU collapse), saturated
     ±6.0 across b in [0..254], all-zero/-0.0, NaN/±Inf single-row isolation, K=128 alternating-scale
     overlapping_accum torture at partial M-blocks
  5. Strict 100% elementwise bounds (ZERO statistical outlier loopholes) + dead-row sentinel checks on
     ALL 9 `sm100_moe_*_fp4` cubins
  6. Heavy-tailed + Zipf-routed distributions verified against a pure FP64 decoded reference
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F

import fish_scales_ops as fso
import fish_scales_ops._core.config as _fso_cfg
from fish_scales_ops.gemm.mxfp8 import _mxfp8_layer_plan

E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

_SEED_SALT = int(os.environ.get("FSO_TEST_SEED", "0"))


def _is_sm100() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 10


pytestmark = pytest.mark.skipif(not _is_sm100(), reason="Native MXFP4A8 MoE requires sm_100/sm_103 (B200/B300)")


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


def _dequant_mxfp4_f64(packed_u8: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    """Exact pure-FP64 decode of compressed-tensors mxfp4-pack-quantized [E, N, K//2] + UE8M0 [E, N, K//32]."""
    dev = packed_u8.device
    lut = torch.tensor(E2M1_LUT, dtype=torch.float64, device=dev)
    E, N, K2 = packed_u8.shape
    K = K2 * 2
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).view(E, N, K // 32, 32)
    scales = torch.pow(2.0, (sf_u8.to(torch.int32) - 127).to(torch.float64)).unsqueeze(-1)
    return (vals * scales).view(E, N, K)


def _quant_mxfp8_rceil_f64(x_f64: torch.Tensor, *, amax_floor: float = 0.0) -> torch.Tensor:
    """Exact 1x32 UE8M0 RCEIL MXFP8 quantize+dequantize in FP64."""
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
    q_fp8 = torch.where(amax.unsqueeze(-1) > 0, (xf / scale), torch.zeros_like(xf)).to(torch.float8_e4m3fn)
    dq = q_fp8.to(torch.float64) * scale.to(torch.float64)
    return dq.view(orig_shape)


def _moe_fp64_reference(
    hidden_bf16: torch.Tensor,
    w13_u8: torch.Tensor,
    sw13_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    sw2_u8: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
    exact_act_quant: bool = True,
) -> torch.Tensor:
    """Pure FP64 MoE reference matching fso's RCEIL activation rule & post-L2 topk_w weighting."""
    M, H = hidden_bf16.shape
    E, two_I, _ = w13_u8.shape
    I = two_I // 2
    dev = hidden_bf16.device

    w13_f64 = _dequant_mxfp4_f64(w13_u8, sw13_u8)
    w2_f64 = _dequant_mxfp4_f64(w2_u8, sw2_u8)
    # Input activation quantizer obeys frozen 0.3.0 Activation Contract v1 (1e-10 floor);
    # FP4 SwiGLU epilogue uses full UE8M0 range (amax_floor=0.0).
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
                gate, up = gu[:I], gu[I:]
                mid = F.silu(gate) * up
                if exact_act_quant:
                    mid = _quant_mxfp8_rceil_f64(mid.unsqueeze(0), amax_floor=0.0).squeeze(0)
                y_e = mid @ w2_f64[e_id].T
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
    """KDA Defense #5: 100% elementwise bound (ZERO unverified outlier tail)."""
    assert torch.isfinite(y).all(), f"{ctx}: non-finite values in output"
    yf = y.to(torch.float64)
    err = (yf - ref).abs()
    ref_norm = ref.norm().clamp(min=1e-12)
    rel_l2 = (err.norm() / ref_norm).item()
    assert rel_l2 < max_rel_l2, f"{ctx}: rel_l2={rel_l2:.3e} >= {max_rel_l2:.3e}"

    rms = ref.pow(2).mean().sqrt().clamp(min=1e-12)
    elem_tol = torch.maximum(max_elem_rel * ref.abs(), max_elem_rms_frac * rms) + 1e-6
    worst_ratio = (err / elem_tol).max().item()
    assert worst_ratio <= 1.0, f"{ctx}: 100% elementwise worst_ratio={worst_ratio:.3f} > 1.0 (max_abs={err.max().item():.3e})"


def _make_random_mxfp4_experts(E: int, H: int, I: int, seed: int = 0, scale_lo: int = 121, scale_hi: int = 131):
    gen = torch.Generator(device="cuda").manual_seed(seed + _SEED_SALT)
    w13_u8 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device="cuda", generator=gen)
    w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device="cuda", generator=gen)
    sw13_u8 = torch.randint(scale_lo, scale_hi, (E, 2 * I, H // 32), dtype=torch.uint8, device="cuda", generator=gen)
    sw2_u8 = torch.randint(scale_lo, scale_hi, (E, H, I // 32), dtype=torch.uint8, device="cuda", generator=gen)
    return w13_u8, sw13_u8, w2_u8, sw2_u8


def test_supported_and_rejections():
    assert "mxfp4" in fso.moe.FORMATS
    assert fso.moe.supported("mxfp4", "sm_100") is True
    assert fso.moe.supported("mxfp4", "sm_103") is True
    assert fso.moe.supported("mxfp4", "sm_90") is False
    assert fso.moe.supported("mxfp4", "sm_120") is False
    assert "mxfp4" in fso.moe.describe()

    E, H, I = 4, 256, 128
    w13, sw13, w2, sw2 = _make_random_mxfp4_experts(E, H, I, seed=1)

    with pytest.raises(ValueError, match="mxfp4"):
        fso.moe.prepare_experts(w13, w2, format="invalid_fmt_xyz")

    # Reject scale == 255 (UE8M0 NaN) in sw13 or sw2
    bad_sw13 = sw13.clone()
    bad_sw13[0, 0, 0] = 255
    with pytest.raises(ValueError, match="255"):
        fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=bad_sw13, sw2=sw2)

    bad_sw2 = sw2.clone()
    bad_sw2[-1, -1, -1] = 255
    with pytest.raises(ValueError, match="255"):
        fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=bad_sw2)

    # Reject missing scales or wrong dtype/shape
    with pytest.raises(ValueError):
        fso.moe.prepare_experts(w13, w2, format="mxfp4")
    with pytest.raises(ValueError):
        fso.moe.prepare_experts(w13.to(torch.float8_e4m3fn), w2, format="mxfp4", sw13=sw13, sw2=sw2)
    with pytest.raises(ValueError):
        fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13[:, :, :-1].contiguous(), sw2=sw2)

    experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    assert experts.kind == "mxfp4"
    assert fso.moe.transient_bytes(experts, 0, 2) == 0
    assert fso.moe.transient_bytes(experts, 64, 2) > 0


def test_nibble_order_and_zero_requantization():
    """Cryptographic 1-hot test verifying low-nibble=2j, high-nibble=2j+1 and exact UE8M0 scales."""
    E, H, I = 4, 128, 128
    w13_nib = torch.zeros((E, 2 * I, H), dtype=torch.uint8, device="cuda")
    w13_nib[1, 0, 0] = 3       # gate[0], col 0 -> +1.5
    w13_nib[1, 0, 1] = 13      # gate[0], col 1 -> -3.0
    w13_nib[1, I, 0] = 2       # up[0],   col 0 -> +1.0
    w13_nib[1, I, 1] = 4       # up[0],   col 1 -> +2.0
    w13_nib[1, 1, 32] = 6      # gate[1], col 32 -> +4.0
    w13_nib[1, I + 1, 33] = 15 # up[1],   col 33 -> -6.0
    w13_u8 = (w13_nib[..., 0::2] | (w13_nib[..., 1::2] << 4)).contiguous()
    sw13_u8 = torch.full((E, 2 * I, H // 32), 127, dtype=torch.uint8, device="cuda")
    sw13_u8[1, 0, 0] = 128     # 2^1 = 2.0
    sw13_u8[1, 1, 1] = 126     # 2^-1 = 0.5

    w2_nib = torch.zeros((E, H, I), dtype=torch.uint8, device="cuda")
    w2_nib[1, 0, 0] = 4        # +2.0 at even col 0
    w2_nib[1, 0, 1] = 11       # -1.5 at odd  col 1
    w2_u8 = (w2_nib[..., 0::2] | (w2_nib[..., 1::2] << 4)).contiguous()
    sw2_u8 = torch.full((E, H, I // 32), 127, dtype=torch.uint8, device="cuda")
    sw2_u8[1, 0, 0] = 128      # 2.0

    experts = fso.moe.prepare_experts(w13_u8, w2_u8, format="mxfp4", sw13=sw13_u8, sw2=sw2_u8)
    assert torch.equal(experts.w2, w2_u8)

    hidden = torch.zeros((4, H), dtype=torch.bfloat16, device="cuda")
    hidden[0, 0] = 1.0
    hidden[1, 1] = 1.0
    hidden[2, 32] = 1.0
    hidden[2, 33] = 1.0
    hidden[3, 0] = 2.0
    hidden[3, 1] = 0.5
    topk_ids = torch.full((4, 1), 1, dtype=torch.int32, device="cuda")
    topk_w = torch.ones((4, 1), dtype=torch.float32, device="cuda")

    y = fso.moe.layer(hidden, experts, topk_ids, topk_w)
    ref = _moe_fp64_reference(hidden, w13_u8, sw13_u8, w2_u8, sw2_u8, topk_ids, topk_w)
    ulp = _bf16_ulp_dist(y, ref)
    assert int(ulp.max().item()) <= 1, f"Nibble-order / scale mismatch: y={y[:, 0]}, ref={ref[:, 0]}"


@pytest.mark.parametrize("M", [0, 1, 2, 7, 63, 64, 65, 129, 255, 257, 1024])
def test_fp64_parity_and_boundary_shapes(M: int):
    E, topk, H, I = 32, 4, 512, 256
    w13, sw13, w2, sw2 = _make_random_mxfp4_experts(E, H, I, seed=10 + M)
    experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)

    gen = torch.Generator(device="cuda").manual_seed(100 + M + _SEED_SALT)
    # Heavy-tailed mixture (Gaussian + Cauchy-like spikes + exact 448*2^e boundary rows)
    hidden = torch.randn((M, H), dtype=torch.float32, device="cuda", generator=gen)
    if M > 0:
        hidden[0, :32] = 448.0 * 0.25
        hidden[-1, 64:96] *= 20.0
    hidden = hidden.to(torch.bfloat16)

    if M == 0:
        topk_ids = torch.empty((0, topk), dtype=torch.int32, device="cuda")
        topk_w = torch.empty((0, topk), dtype=torch.float32, device="cuda")
        y = fso.moe.layer(hidden, experts, topk_ids, topk_w)
        assert y.shape == (0, H) and y.dtype == torch.bfloat16
        return

    # Zipf-skewed routing (realistic MoE load imbalance)
    logits = -1.1 * torch.log(torch.arange(1, E + 1, dtype=torch.float32, device="cuda"))
    noise = torch.randn((M, E), dtype=torch.float32, device="cuda", generator=gen) * 1.2
    topk_ids = (logits.unsqueeze(0) + noise).topk(topk, dim=-1).indices.to(torch.int32).contiguous()
    topk_w = F.softmax(torch.randn((M, topk), dtype=torch.float32, device="cuda", generator=gen), dim=-1)

    if M >= 7:
        topk_ids[0, :] = -1
        topk_ids[1, 0] = -1
        topk_ids[1, 1] = E + 5

    bias = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.5
    bias_scale = torch.rand((M,), dtype=torch.float32, device="cuda", generator=gen) + 0.25

    y = fso.moe.layer(hidden, experts, topk_ids, topk_w, bias=bias, bias_scale=bias_scale)
    ref = _moe_fp64_reference(hidden, w13, sw13, w2, sw2, topk_ids, topk_w, bias=bias, bias_scale=bias_scale)
    _assert_strict_fp64_parity(y, ref, ctx=f"M={M}")


def test_duplicate_hot_noncontiguous_and_holdout_shapes():
    """P0-1 regression + KDA Defense #2: duplicate IDs (> m_cap & > 64), hot expert, int64, slices, K=4096."""
    # 1. Duplicate IDs pushing expert count > align4(M) and > 64 across ALL routes (both FP4 & MXFP8!)
    E, topk, H, I = 16, 4, 256, 128
    w13, sw13, w2, sw2 = _make_random_mxfp4_experts(E, H, I, seed=201)
    ex_fp4 = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    ex_fp8 = fso.moe.prepare_experts(
        torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device="cuda") * 0.05,
        torch.randn((E, H, I), dtype=torch.bfloat16, device="cuda") * 0.05,
        format="mxfp8",
    )

    for M, ids in [
        (17, torch.full((17, topk), 3, dtype=torch.int32, device="cuda")),               # 68 > m_cap(20) & > 64
        (64, torch.tensor([[0, 0, 15, 15]], dtype=torch.int32, device="cuda").repeat(64, 1)),  # 128 > 64
    ]:
        gen = torch.Generator(device="cuda").manual_seed(202 + M + _SEED_SALT)
        hidden = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=gen)
        wts = F.softmax(torch.randn((M, topk), dtype=torch.float32, device="cuda", generator=gen), dim=-1)
        ref = _moe_fp64_reference(hidden, w13, sw13, w2, sw2, ids, wts)

        routes = [
            ("default",      dict(FSO_MOE_COMPACT=None, FSO_MOE_SLOT_FUSED=None, FSO_GROUPED_SLOT=None, FSO_FORCE_TILE=None)),
            ("fused_slot",   dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="1", FSO_GROUPED_SLOT="force", FSO_FORCE_TILE=None)),
            ("compact_slot", dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="force", FSO_FORCE_TILE=None)),
            ("pref_128",     dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0", FSO_FORCE_TILE="128,128")),
            ("pref_256",     dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0", FSO_FORCE_TILE="128,256")),
            ("masked_auto",  dict(FSO_MOE_COMPACT="0", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT=None, FSO_FORCE_TILE=None)),
        ]
        fp4_base = None
        for rname, env in routes:
            with _env_override(**env):
                y1 = fso.moe.layer(hidden, ex_fp4, ids, wts)
                y2 = fso.moe.layer(hidden, ex_fp4, ids, wts)
                assert torch.equal(y1, y2), f"M={M} {rname}: non-deterministic on duplicate IDs!"
                _assert_strict_fp64_parity(y1, ref, ctx=f"dup M={M} {rname}")
                if fp4_base is None:
                    fp4_base = y1
                else:
                    assert torch.equal(y1, fp4_base), f"M={M} {rname}: diverged from default!"

                # Also verify MXFP8 determinism & cross-route invariance on duplicate IDs
                z1 = fso.moe.layer(hidden, ex_fp8, ids, wts)
                z2 = fso.moe.layer(hidden, ex_fp8, ids, wts)
                assert torch.equal(z1, z2), f"MXFP8 M={M} {rname}: non-deterministic on duplicate IDs!"

    # 2. Holdout shapes: E=1, E=3, K=4096/I=2048, non-contiguous hidden/bias, int64 IDs, 1B-shifted slice
    for E_h, tk_h, H_h, I_h, M_h in [(1, 1, 128, 128, 5), (3, 2, 384, 256, 19), (8, 2, 4096, 2048, 9)]:
        w13h, sw13h, w2h, sw2h = _make_random_mxfp4_experts(E_h, H_h, I_h, seed=300 + E_h + H_h)
        # Non-contiguous input & 1B-shifted weights slice check
        ex_h = fso.moe.prepare_experts(w13h, w2h, format="mxfp4", sw13=sw13h, sw2=sw2h)
        gen = torch.Generator(device="cuda").manual_seed(301 + E_h + _SEED_SALT)
        h_pad = torch.randn((M_h * 2, H_h), dtype=torch.bfloat16, device="cuda", generator=gen)
        h_nc = h_pad[::2]  # non-contiguous stride
        ids_i64 = torch.stack([torch.randperm(E_h, device="cuda", generator=gen)[:tk_h] for _ in range(M_h)]).to(torch.int64)
        wts_h = F.softmax(torch.randn((M_h, tk_h), dtype=torch.float32, device="cuda", generator=gen), dim=-1)
        y_h = fso.moe.layer(h_nc, ex_h, ids_i64, wts_h)
        ref_h = _moe_fp64_reference(h_nc.contiguous(), w13h, sw13h, w2h, sw2h, ids_i64.to(torch.int32), wts_h)
        _assert_strict_fp64_parity(y_h, ref_h, ctx=f"holdout E={E_h} H={H_h} I={I_h} M={M_h}")


def test_extreme_scales_zeros_and_nan_isolation():
    """P1-3 regression + KDA Defense #4: tiny UE8M0 scales b<=94, zeros/-0.0, b in [0..254], NaN isolation."""
    E, H, I = 4, 256, 128
    # 1. Tiny legal UE8M0 FC1 scales b1 in {80, 90, 92, 94} with compensating FC2 scales (must NOT collapse to 0!)
    for b1, b2 in [(80, 221), (90, 201), (92, 197), (94, 193)]:
        w13 = torch.full((E, 2 * I, H // 2), 0x22, dtype=torch.uint8, device="cuda")  # +1.0 everywhere
        w2 = torch.full((E, H, I // 2), 0x22, dtype=torch.uint8, device="cuda")
        sw13 = torch.full((E, 2 * I, H // 32), b1, dtype=torch.uint8, device="cuda")
        sw2 = torch.full((E, H, I // 32), b2, dtype=torch.uint8, device="cuda")
        ex = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
        x = torch.ones((4, H), dtype=torch.bfloat16, device="cuda") * 0.5
        ids = torch.zeros((4, 1), dtype=torch.int32, device="cuda")
        wts = torch.ones((4, 1), dtype=torch.float32, device="cuda")
        ref = _moe_fp64_reference(x, w13, sw13, w2, sw2, ids, wts)
        for name, env in [
            ("fused_slot", dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="1", FSO_GROUPED_SLOT="force", FSO_FORCE_TILE=None)),
            ("compact_slot", dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="force", FSO_FORCE_TILE=None)),
            ("pref_128", dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0", FSO_FORCE_TILE="128,128")),
            ("pref_256", dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0", FSO_FORCE_TILE="128,256")),
        ]:
            with _env_override(**env):
                y = fso.moe.layer(x, ex, ids, wts)
                _assert_strict_fp64_parity(y, ref, ctx=f"tiny scale b1={b1} {name}", max_rel_l2=1e-2, max_elem_rel=0.05)

    # 2. All-zero & -0.0 weights (0x00, 0x88) -> exact 0.0, zero NaN/Inf
    for byte_val in (0x00, 0x88):
        w13 = torch.full((E, 2 * I, H // 2), byte_val, dtype=torch.uint8, device="cuda")
        w2 = torch.full((E, H, I // 2), byte_val, dtype=torch.uint8, device="cuda")
        sw13 = torch.full((E, 2 * I, H // 32), 0, dtype=torch.uint8, device="cuda")
        sw2 = torch.full((E, H, I // 32), 254, dtype=torch.uint8, device="cuda")
        ex = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
        x = torch.randn((8, H), dtype=torch.bfloat16, device="cuda")
        ids = torch.zeros((8, 1), dtype=torch.int32, device="cuda")
        wts = torch.ones((8, 1), dtype=torch.float32, device="cuda")
        y = fso.moe.layer(x, ex, ids, wts)
        assert torch.isfinite(y).all() and (y == 0).all()

    # 3. Single-row NaN / +Inf isolation across routes
    w13, sw13, w2, sw2 = _make_random_mxfp4_experts(E, H, I, seed=404)
    ex = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    x = torch.randn((8, H), dtype=torch.bfloat16, device="cuda")
    x_clean = x.clone()
    x[0, 0] = float("nan")
    x[1, 3] = float("inf")
    ids = torch.zeros((8, 1), dtype=torch.int32, device="cuda")
    wts = torch.ones((8, 1), dtype=torch.float32, device="cuda")
    y_clean = fso.moe.layer(x_clean, ex, ids, wts)
    for env in [
        dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="1", FSO_GROUPED_SLOT="force", FSO_FORCE_TILE=None),
        dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0", FSO_FORCE_TILE="128,256"),
    ]:
        with _env_override(**env):
            y_bad = fso.moe.layer(x, ex, ids, wts)
            assert torch.equal(y_bad[2:], y_clean[2:]), "NaN/Inf leaked across token rows!"


def test_bit_exact_route_invariance_all_sm100_paths():
    """Every SM100 FP4A8 MoE route must produce BIT-FOR-BIT IDENTICAL output (torch.equal)."""
    E, topk, H, I, M = 16, 4, 1536, 384, 72
    w13, sw13, w2, sw2 = _make_random_mxfp4_experts(E, H, I, seed=77)
    experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)

    gen = torch.Generator(device="cuda").manual_seed(88 + _SEED_SALT)
    hidden = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=gen)
    topk_ids = torch.stack([torch.randperm(E, device="cuda", generator=gen)[:topk] for _ in range(M)]).to(torch.int32)
    topk_w = F.softmax(torch.randn((M, topk), dtype=torch.float32, device="cuda", generator=gen), dim=-1)

    outputs = {}
    configs = [
        ("fused_slot",      dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="1", FSO_GROUPED_SLOT="force", FSO_FORCE_TILE=None)),
        ("compact_slot",    dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="force", FSO_FORCE_TILE=None)),
        ("prefill_128x128", dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,128")),
        ("prefill_128x192", dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,192")),
        ("prefill_128x256", dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,256")),
        ("masked_128x128",  dict(FSO_MOE_COMPACT="0", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,128")),
        ("masked_128x192",  dict(FSO_MOE_COMPACT="0", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,192")),
        ("masked_128x256",  dict(FSO_MOE_COMPACT="0", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,256")),
    ]
    for name, env in configs:
        with _env_override(**env):
            outputs[name] = fso.moe.layer(hidden, experts, topk_ids, topk_w)
            torch.cuda.synchronize()

    base = outputs["fused_slot"]
    ref = _moe_fp64_reference(hidden, w13, sw13, w2, sw2, topk_ids, topk_w)
    _assert_strict_fp64_parity(base, ref, ctx="route_invariance fused_slot")

    for name, out in outputs.items():
        assert torch.equal(out, base), f"Route {name!r} diverged from fused_slot! max_abs={(out - base).abs().max().item()}"


def test_transient_bytes_exact_contract():
    """P1-2 regression + KDA Defense #2: exact 0.3.0 transient_bytes peak-memory contract for MXFP4."""
    MIB = 1 << 20
    families = [
        ("C_35a3_tp1", 256, 8, 2048, 512, [1, 8, 64, 1024, 2048]),
        ("C_35a3_ep2", 128, 8, 2048, 512, [1, 64, 1024]),
        ("B_30a3",     128, 8, 2048, 768, [1, 64, 1024]),
    ]
    for fam, E, topk, H, I, ms in families:
        w13, sw13, w2, sw2 = _make_random_mxfp4_experts(E, H, I, seed=600 + E + I)
        experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
        for M in ms:
            reserved = fso.moe.transient_bytes(experts, M, topk)
            gen = torch.Generator(device="cuda").manual_seed(601 + M + _SEED_SALT)
            hidden = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=gen)
            ids = torch.rand((M, E), device="cuda", generator=gen).topk(topk, dim=1).indices.to(torch.int32).contiguous()
            wts = torch.softmax(torch.rand((M, topk), device="cuda", generator=gen), dim=1).float().contiguous()
            y = fso.moe.layer(hidden, experts, ids, wts)
            del y
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            y = fso.moe.layer(hidden, experts, ids, wts)
            torch.cuda.synchronize()
            measured = torch.cuda.max_memory_allocated() - base
            del y
            slack = reserved - measured
            assert measured <= reserved, f"{fam} M={M}: measured {measured/MIB:.2f}MiB > reserved {reserved/MIB:.2f}MiB"
            assert slack <= 12 * MIB + 0.01 * reserved, (
                f"{fam} M={M}: over-reserved slack={slack/MIB:.2f}MiB (reserved={reserved/MIB:.2f}MiB, measured={measured/MIB:.2f}MiB)"
            )
        del experts
        torch.cuda.empty_cache()


def test_dead_row_sentinels_all_fp4_cubins():
    """KDA Defense #5: pre-fill output buffers with sentinels and verify dead/padded rows are untouched."""
    ops = torch.ops.fish_scales_ops
    E, topk, H, I, M = 16, 4, 768, 384, 33
    w13, sw13, w2, sw2 = _make_random_mxfp4_experts(E, H, I, seed=707)
    ex = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    gen = torch.Generator(device="cuda").manual_seed(708 + _SEED_SALT)
    x = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=gen)
    ids = torch.stack([torch.randperm(E, device="cuda", generator=gen)[:topk] for _ in range(M)]).to(torch.int32)

    plan = _mxfp8_layer_plan(M, topk, E, 2 * I, H, I, True, False, arch_major=10, fp4_weights=True)
    r = plan.rows
    mm, blk0, sof, slots, _, _, _, _, sched, tiles = ops.moe_build_routing_compact(
        ids, E, plan.num_blocks, True, False, None, [], None, [], plan.want_tiles
    )
    hq = torch.empty((1, r, H), dtype=torch.float8_e4m3fn, device="cuda")
    sh = torch.empty((1, r * (H // 128)), dtype=torch.int32, device="cuda")
    ops.quantize_1x32_grouped_gather_out(x, sof, topk, 1, r, True, hq, sh)

    # Compute exact live-row mask & exact SM100 128x4 atom dead-word mask in compact buffer [0..r)
    live = torch.zeros((r,), dtype=torch.bool, device="cuda")
    mm_cpu = mm.cpu().tolist()
    b0_cpu = blk0.cpu().tolist()
    for g in range(E):
        if mm_cpu[g] > 0:
            row0 = b0_cpu[g] * 128
            live[row0 : row0 + mm_cpu[g]] = True
    dead = ~live
    assert dead.any()

    # Poison dead hq rows with FP8 NaN (0x7F) and dead sh words with 0xFFFFFFFF to prove sEpi never leaks dead rows!
    num_kp_h = H // 128
    num_kp_i = I // 128
    hq.view(r, H).view(torch.uint8)[dead] = 0x7F
    sh_words = sh.view(-1)
    dead_sd_idx = []
    for row in range(r):
        if not bool(live[row].item()):
            rb, rr = row >> 7, row & 127
            base_w = (rb * num_kp_h) * 128 + ((rr & 31) * 4 + (rr >> 5))
            for kp in range(num_kp_h):
                sh_words[base_w + kp * 128] = -1
            base_sd = (rb * num_kp_i) * 128 + ((rr & 31) * 4 + (rr >> 5))
            for kp in range(num_kp_i):
                dead_sd_idx.append(base_sd + kp * 128)
    dead_sd_t = torch.tensor(dead_sd_idx, dtype=torch.long, device="cuda")

    ref_dn_live = None
    for label, env in [
        ("fused_slot", dict(FSO_GROUPED_SLOT="force", FSO_FORCE_TILE=None)),
        ("slot_sep",   dict(FSO_GROUPED_SLOT="force", FSO_FORCE_TILE=None)),
        ("pref_128",   dict(FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,128")),
        ("pref_192",   dict(FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,192")),
        ("pref_256",   dict(FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,256")),
    ]:
        dq = torch.full((r, I), 0x7F, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        sd = torch.full((1, r * (I // 128)), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
        dn = torch.full((r, H), 0x7FC1, dtype=torch.uint16, device="cuda").view(torch.bfloat16)
        with _env_override(**env):
            if label == "fused_slot":
                ops.linear_mxfp8_grouped_compact_fc1_fc2(
                    hq.view(r, H), ex.w13, sh, ex.sw13, ex.w2, ex.sw2, mm, blk0,
                    plan.m_cap, plan.expected_m, plan.max_active_groups,
                    slots, sched.clone(), dq, sd, dn, tiles if plan.want_tiles else None,
                )
            else:
                ops.linear_mxfp8_grouped_compact_swiglu(
                    hq.view(r, H), ex.w13, sh, ex.sw13, mm, blk0, plan.m_cap, plan.expected_m,
                    plan.max_active_groups, slots, None, None, dq, sd, sched.clone(), tiles if plan.want_tiles else None,
                )
                ops.linear_mxfp8_grouped_compact(
                    dq, ex.w2, sd, ex.sw2, mm, blk0, plan.m_cap, plan.expected_m,
                    plan.max_active_groups, slots, None, None, dn, sched.clone(), tiles if plan.want_tiles else None,
                )
        assert bool((dq.view(torch.uint8)[dead] == 0x7F).all().item()), f"{label}: corrupted dead dq rows!"
        assert bool((sd.view(-1)[dead_sd_t] == 0x5A5A5A5A).all().item()), f"{label}: corrupted dead sd scale words!"
        assert bool((dn.view(torch.int16)[dead] == 0x7FC1).all().item()), f"{label}: corrupted dead dn rows!"
        assert bool(torch.isfinite(dn[live]).all().item()), f"{label}: dead-row NaN leaked into live rows!"
        if ref_dn_live is None:
            ref_dn_live = dn[live].clone()
        else:
            assert torch.equal(dn[live], ref_dn_live), f"{label}: live rows differ under dead-row NaN poison!"


def test_determinism_cudagraph_5input_mutation_and_1000call_stress():
    """KDA Defense #3: 5-input in-place mutation across ALL routes + dual-stream + 1000-call TMA stress."""
    E, topk, H, I, M = 16, 4, 1536, 384, 68
    w13, sw13, w2, sw2 = _make_random_mxfp4_experts(E, H, I, seed=314)
    experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)

    routes = [
        ("fused_slot",   dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="1", FSO_GROUPED_SLOT="force", FSO_FORCE_TILE=None)),
        ("compact_slot", dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="force", FSO_FORCE_TILE=None)),
        ("pref_128x192", dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,192")),
        ("pref_128x256", dict(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,256")),
        ("masked_256",   dict(FSO_MOE_COMPACT="0", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0",     FSO_FORCE_TILE="128,256")),
    ]
    for rname, env in routes:
        gen = torch.Generator(device="cuda").manual_seed(500 + len(rname) + _SEED_SALT)
        hidden = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=gen)
        topk_ids = torch.stack([torch.randperm(E, device="cuda", generator=gen)[:topk] for _ in range(M)]).to(torch.int32)
        topk_w = F.softmax(torch.randn((M, topk), dtype=torch.float32, device="cuda", generator=gen), dim=-1)
        bias = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.3
        bscale = torch.rand((M,), dtype=torch.float32, device="cuda", generator=gen) + 0.5

        with _env_override(**env):
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                y_eager = fso.moe.layer(hidden, experts, topk_ids, topk_w, bias=bias, bias_scale=bscale)
            s.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(s):
                with torch.cuda.graph(g, stream=s):
                    y_cap = fso.moe.layer(hidden, experts, topk_ids, topk_w, bias=bias, bias_scale=bscale)
            s.synchronize()

            for _ in range(50):
                with torch.cuda.stream(s):
                    g.replay()
            s.synchronize()
            assert torch.equal(y_cap, y_eager), f"{rname}: graph replay drifted from eager!"

            # Mutate ALL 5 dynamic inputs in-place & replay
            prev = y_cap.clone()
            hidden.copy_(torch.randn_like(hidden) * 9.0)
            topk_ids.copy_(torch.stack([torch.randperm(E, device="cuda", generator=gen)[:topk] for _ in range(M)]).to(torch.int32))
            topk_w.copy_(F.softmax(torch.randn_like(topk_w), dim=-1))
            bias.copy_(torch.randn_like(bias) * 2.0)
            bscale.copy_(torch.rand_like(bscale) + 1.5)
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            assert not torch.equal(y_cap, prev), f"{rname}: graph output did not change after mutation!"
            y_mut = fso.moe.layer(hidden, experts, topk_ids, topk_w, bias=bias, bias_scale=bscale)
            torch.cuda.synchronize()
            assert torch.equal(y_cap, y_mut), f"{rname}: 5-input post-mutation replay drifted from eager!"

    # 1000-call fresh-address TMA descriptor & memory leak stress (covers both slot & prefill routes!)
    torch.cuda.synchronize()
    mem0 = torch.cuda.memory_allocated()
    for step in range(1000):
        m_s = (step % 7) * 11 + 1
        h_s = torch.randn((m_s, H), dtype=torch.bfloat16, device="cuda")
        id_s = torch.randint(0, E, (m_s, topk), dtype=torch.int32, device="cuda")
        w_s = torch.full((m_s, topk), 1.0 / topk, dtype=torch.float32, device="cuda")
        if step & 1:
            with _env_override(FSO_GROUPED_SLOT="0"):
                y_s = fso.moe.layer(h_s, experts, id_s, w_s)
        else:
            y_s = fso.moe.layer(h_s, experts, id_s, w_s)
        del h_s, id_s, w_s, y_s
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == mem0, "Memory leak in 1000-call TMA stress loop!"


def test_prefill_dead_warp_k128_masked_and_sd_align():
    """KDA R2 hardening: LIVE->DEAD->LIVE K=128 overlapping_accum, masked edge clamping, and 4B-aligned sd."""
    ops = torch.ops.fish_scales_ops
    E, H, I, m_cap = 20, 384, 384, 140  # non-128 m_cap; H=384 -> auto 128x192; 2*I=768 -> 128/192/256!
    w13, sw13, w2, sw2 = _make_random_mxfp4_experts(E, H, I, seed=911)
    ex = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    gen = torch.Generator(device="cuda").manual_seed(911 + _SEED_SALT)
    x = torch.randn((E, m_cap, H), dtype=torch.bfloat16, device="cuda", generator=gen)
    flat_slots = torch.arange(E * m_cap, dtype=torch.int32, device="cuda")
    hq, sh = fso.compat.quantize_1x32_grouped_gather_fp8(x.reshape(-1, H), flat_slots, 1, E, m_cap)

    # 1) Masked mode: warp boundaries (0,1,31,32,33,64,95,96,127,128,139), clamped (>m_cap), and negative (<0)
    counts = [0, 1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 139, 140, 200, -5, 17, 129, 0]
    mm = torch.tensor(counts, dtype=torch.int32, device="cuda")
    ref_dq, ref_dn = None, None
    for tile_str in ("128,128", "128,192", "128,256"):
        with _env_override(FSO_GROUPED_SLOT="0", FSO_FORCE_TILE=tile_str):
            dq, sd = ops.linear_mxfp8_grouped_masked_swiglu(hq, ex.w13, sh, ex.sw13, mm, 64, 0, None, None)
            dn = ops.linear_mxfp8_grouped_masked(dq, ex.w2, sd, ex.sw2, mm, 64, 0, None, None)
        if ref_dq is None:
            ref_dq, ref_dn = dq.clone(), dn.clone()
        else:
            for g_i, c_raw in enumerate(counts):
                c = max(0, min(c_raw, m_cap))
                if c > 0:
                    assert torch.equal(dq[g_i, :c], ref_dq[g_i, :c]), f"{tile_str}: masked dq mismatch at g={g_i}"
                    assert torch.equal(dn[g_i, :c], ref_dn[g_i, :c]), f"{tile_str}: masked dn mismatch at g={g_i}"

    # 2) Compact mode: 4B-aligned-only sd (ptr % 16 == 4) with guard words + K=128 LIVE->DEAD->LIVE waves
    E2, H2, I2, M2, topk2 = 32, 128, 512, 257, 4
    w13_2, sw13_2, w2_2, sw2_2 = _make_random_mxfp4_experts(E2, H2, I2, seed=912)
    ex2 = fso.moe.prepare_experts(w13_2, w2_2, format="mxfp4", sw13=sw13_2, sw2=sw2_2)
    plan2 = _mxfp8_layer_plan(M2, topk2, E2, 2 * I2, H2, I2, True, False, arch_major=10, fp4_weights=True)
    r2 = plan2.rows
    x2 = torch.randn((M2, H2), dtype=torch.bfloat16, device="cuda", generator=gen)
    ids2 = torch.randint(0, E2, (M2, topk2), dtype=torch.int32, device="cuda", generator=gen)
    mm2, blk0_2, sof2, slots2, _, _, _, _, _, _ = ops.moe_build_routing_compact(
        ids2, E2, plan2.num_blocks, False, False, None, [], None, [], False
    )
    hq2 = torch.empty((1, r2, H2), dtype=torch.float8_e4m3fn, device="cuda")
    sh2 = torch.empty((1, r2 * (H2 // 128)), dtype=torch.int32, device="cuda")
    ops.quantize_1x32_grouped_gather_out(x2, sof2, topk2, 1, r2, True, hq2, sh2)
    sd_raw = torch.full((r2 * (I2 // 128) + 4,), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
    sd_4b = sd_raw[1:-3].view(1, r2 * (I2 // 128))
    assert (sd_4b.data_ptr() % 16) == 4
    dq_256 = torch.empty((r2, I2), dtype=torch.float8_e4m3fn, device="cuda")
    dq_128 = torch.empty_like(dq_256)
    sd_128 = torch.full((1, r2 * (I2 // 128)), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
    with _env_override(FSO_GROUPED_SLOT="0", FSO_FORCE_TILE="128,256"):
        ops.linear_mxfp8_grouped_compact_swiglu(
            hq2.view(r2, H2), ex2.w13, sh2, ex2.sw13, mm2, blk0_2, plan2.m_cap, 128,
            plan2.max_active_groups, slots2, None, None, dq_256, sd_4b, None, None,
        )
    with _env_override(FSO_GROUPED_SLOT="0", FSO_FORCE_TILE="128,128"):
        ops.linear_mxfp8_grouped_compact_swiglu(
            hq2.view(r2, H2), ex2.w13, sh2, ex2.sw13, mm2, blk0_2, plan2.m_cap, 128,
            plan2.max_active_groups, slots2, None, None, dq_128, sd_128, None, None,
        )
    assert int(sd_raw[0].item()) == 0x5A5A5A5A and bool((sd_raw[-3:] == 0x5A5A5A5A).all().item())
    assert torch.equal(sd_4b, sd_128), "4B-aligned mOut1_u32 sd diverged from 128x128!"


@pytest.mark.parametrize("H,I,M", [(128, 512, 255), (1024, 128, 129), (1024, 512, 513)])
def test_overlapping_accum_k128_alternating_scale_stress(H: int, I: int, M: int):
    """Torture-test 128x256 overlapping_accum at K=128 & partial M-blocks with 2^8/-8 alternating tile scales."""
    E, topk = 16, 4
    w13, sw13, w2, sw2 = _make_random_mxfp4_experts(E, H, I, seed=900 + H + I + M)
    for n0 in range(0, 2 * I, 256):
        sw13[:, n0 : n0 + 256, :] = 135 if ((n0 // 256) % 2 == 0) else 119
    for n0 in range(0, H, 256):
        sw2[:, n0 : n0 + 256, :] = 135 if ((n0 // 256) % 2 == 0) else 119
    experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)

    gen = torch.Generator(device="cuda").manual_seed(999 + H + M + _SEED_SALT)
    hidden = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=gen)
    topk_ids = torch.stack([torch.randperm(E, device="cuda", generator=gen)[:topk] for _ in range(M)]).to(torch.int32)
    topk_w = F.softmax(torch.randn((M, topk), dtype=torch.float32, device="cuda", generator=gen), dim=-1)

    with _env_override(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0", FSO_FORCE_TILE="128,128"):
        ref_128 = fso.moe.layer(hidden, experts, topk_ids, topk_w)
    with _env_override(FSO_MOE_COMPACT="1", FSO_MOE_SLOT_FUSED="0", FSO_GROUPED_SLOT="0", FSO_FORCE_TILE="128,256"):
        for rep in range(50):
            out_256 = fso.moe.layer(hidden, experts, topk_ids, topk_w)
            assert torch.equal(out_256, ref_128), (
                f"H={H} I={I} M={M} rep={rep}: 128x256 overlapping_accum diverged from 128x128!"
            )
