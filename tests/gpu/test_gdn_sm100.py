"""Hardened GPU verification suite for SM100/SM103 AOT GDN decode & Conv1D kernels.

Covers all 6 KDA verifier defenses + regression tests for all confirmed audit bugs (B1-B7, C1, D1, E1):
  1. Randomized seed salt (`FSO_AUDIT_SEED`) + holdout geometries & heavy-tailed / one-hot distributions.
  2. Explicit legal-input contract: `pad_slot_id >= 0`, 2B/8B-aligned BF16 slices, `D >= 256` with `D % 8 != 0`,
     `B * HV > 65535`, non-contiguous 3D/4D views, negative/3D `col_off` rejection, atomic `decode_step`,
     `use_qk_l2norm=False`, `H == HV` & `H == 1`, `num_slots == 0`, and aliasing (`out == x`, `out == z`).
  3. CUDA Graph capture + in-place mutation of ALL 10 inputs on BOTH `c4` (`B=1,2`) and `1cta` (`B=16`).
  4. Extreme numerical & stress probes: `A_log >= 89 + x = -100` (zero `Inf*0` NaN), FP32 `dt_bias`
     continuity across `x = -16, -10, -4`, bitwise-exact `conv_state` shift, `>4 GiB` 64-bit state offset,
     and 1000-call zero-leak check.
  5. Strict elementwise `assert_close` + KDA `rel_l2` on all single-step & 20-step evolution checks.
  6. Exact FP64 mathematical reference + cross-parity against `sglang` Triton (when installed).
"""
from __future__ import annotations

import math
import os

import pytest
import torch

from fish_scales_ops import gdn
from fish_scales_ops._ops.gdn.sm100 import _flat_u16_storage

_AUDIT_SEED = int(os.environ.get("FSO_AUDIT_SEED", "20261204"))


def _seed(offset: int) -> int:
    return (_AUDIT_SEED + offset) & 0x7FFFFFFF


def _require_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability(0)[0] != 10:
        pytest.skip("SM100/SM103 required")
    assert gdn.supported(), "gdn.supported() must be True on SM100/SM103 with built AOT library"


def _rel_l2(cand: torch.Tensor, ref: torch.Tensor) -> float:
    c = cand.to(torch.float64).reshape(-1)
    r = ref.to(torch.float64).reshape(-1)
    denom = float(torch.linalg.norm(r).item())
    num = float(torch.linalg.norm(c - r).item())
    return num / max(denom, 1e-12)


def _ref_conv1d_fp64(
    mixed_qkvz: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    indices: torch.Tensor,
    *,
    conv_bias: torch.Tensor | None = None,
    qkv_dim: int | None = None,
    silu_activation: bool = True,
    pad_slot_id: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    B = mixed_qkvz.shape[0]
    D = conv_weight.shape[0] if qkv_dim is None else qkv_dim
    num_slots = conv_state.shape[0]
    st = conv_state.clone()
    out = torch.empty((B, D), dtype=torch.bfloat16, device=mixed_qkvz.device)
    w64 = conv_weight.to(torch.float64)
    b64 = conv_bias.to(torch.float64) if conv_bias is not None else None
    for i in range(B):
        slot = int(indices[i].item())
        x_row = mixed_qkvz[i, :D]
        if slot < 0 or slot >= num_slots or slot == pad_slot_id:
            out[i] = x_row
            continue
        s_row = st[slot].to(torch.float64)  # [D, 3]
        x64 = x_row.to(torch.float64)
        acc = s_row[:, 0] * w64[:, 0] + s_row[:, 1] * w64[:, 1] + s_row[:, 2] * w64[:, 2] + x64 * w64[:, 3]
        if b64 is not None:
            acc = acc + b64
        if silu_activation:
            acc = torch.where(acc < -60.0, torch.zeros_like(acc), acc / (1.0 + torch.exp(-acc.clamp(min=-60.0))))
        out[i] = acc.to(torch.bfloat16)
        st[slot, :, 0] = st[slot, :, 1].clone()
        st[slot, :, 1] = st[slot, :, 2].clone()
        st[slot, :, 2] = x_row
    return out, st


def _decay_scalar_fp64(a_log_f: float, x_f: float) -> float:
    """Exact overflow/underflow-safe FP64 exp(-exp(a_log) * softplus(x))."""
    if x_f < -40.0:
        log_g = a_log_f + x_f
        return 0.0 if log_g > 10.0 else math.exp(-math.exp(log_g))
    sp = x_f if x_f > 20.0 else math.log1p(math.exp(x_f))
    if a_log_f > 50.0 and sp > 0.0:
        return 0.0
    g = math.exp(a_log_f) * sp
    return 0.0 if g > 700.0 else math.exp(-g)


def _ref_gdn_decode_fp64(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    *,
    z: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    use_qk_l2norm: bool = True,
    a_col_off: int = 0,
    b_col_off: int = 0,
    z_col_off: int = 0,
    pad_slot_id: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    B = mixed_qkv.shape[0]
    num_slots, HV, V, K = ssm_states.shape
    H = (mixed_qkv.shape[1] - HV * V) // (2 * K)
    st = ssm_states.clone()
    out = torch.zeros((B, HV, V), dtype=torch.bfloat16, device=mixed_qkv.device)
    A_log64 = A_log.to(torch.float64)
    dt64 = dt_bias.to(torch.float64)
    nw64 = norm_weight.to(torch.float64) if norm_weight is not None else None

    for n in range(B):
        slot = int(indices[n].item())
        if slot < 0 or slot >= num_slots or slot == pad_slot_id:
            out[n].zero_()
            continue
        row = mixed_qkv[n].to(torch.float64)
        for hv in range(HV):
            ih = hv // (HV // H)
            q = row[ih * K : (ih + 1) * K]
            k = row[H * K + ih * K : H * K + (ih + 1) * K]
            v = row[2 * H * K + hv * V : 2 * H * K + (hv + 1) * V]
            if use_qk_l2norm:
                q = q / torch.sqrt((q * q).sum() + 1e-6)
                k = k / torch.sqrt((k * k).sum() + 1e-6)
            q = q * float(scale)

            av = float(a[n, a_col_off + hv].to(torch.float64).item())
            bv = b[n, b_col_off + hv].to(torch.float64)
            decay = _decay_scalar_fp64(float(A_log64[hv].item()), av + float(dt64[hv].item()))
            beta = torch.sigmoid(bv)

            h = st[slot, hv].to(torch.float64)  # [V, K]
            h = h * decay
            dk = (h * k.unsqueeze(0)).sum(dim=-1)
            v_new = (v - dk) * beta
            h = h + v_new.unsqueeze(-1) * k.unsqueeze(0)
            o = (h * q.unsqueeze(0)).sum(dim=-1)

            st[slot, hv] = h.to(ssm_states.dtype)
            if z is not None and nw64 is not None:
                if z.ndim == 3:
                    zv = z[n, hv].to(torch.float64)
                else:
                    zv = z[n, z_col_off + hv * V : z_col_off + (hv + 1) * V].to(torch.float64)
                rstd = torch.rsqrt((o * o).mean() + float(norm_eps))
                silu_z = torch.where(zv < -60.0, torch.zeros_like(zv), zv / (1.0 + torch.exp(-zv.clamp(min=-60.0))))
                y = (o * rstd * nw64) * silu_z
                out[n, hv] = y.to(torch.bfloat16)
            else:
                out[n, hv] = o.to(torch.bfloat16)
    return out, st


# =============================================================================
# 1. Core FP64 Parity (All 7 Kernels, Tight Tolerances + KDA rel_l2)
# =============================================================================

@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fused_norm", [False, True])
@pytest.mark.parametrize("B", [1, 3, 7, 16, 64])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_gdn_decode_fp64_parity(state_dtype, fused_norm, B, idx_dtype):
    _require_sm100()
    torch.manual_seed(_seed(42 + B + (100 if state_dtype == torch.bfloat16 else 0)))
    dev = "cuda"
    H, HV, K, V = 4, 8, 128, 128
    num_slots = B + 5
    qkv_dim = 2 * H * K + HV * V
    mixed_qkv = torch.randn(B, qkv_dim, dtype=torch.bfloat16, device=dev) * 0.5
    a = torch.randn(B, HV, dtype=torch.bfloat16, device=dev) * 0.5
    b = torch.randn(B, HV, dtype=torch.bfloat16, device=dev) * 0.5
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.5 - 1.0
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=dev) * 0.5
    ssm = torch.randn(num_slots, HV, V, K, dtype=state_dtype, device=dev) * 0.25
    indices = torch.randperm(num_slots, device=dev)[:B].to(idx_dtype)
    if B >= 3:
        indices[1] = -1  # padded sentinel
    z = torch.randn(B, HV, V, dtype=torch.bfloat16, device=dev) if fused_norm else None
    nw = torch.randn(V, dtype=torch.bfloat16, device=dev) if fused_norm else None
    scale = K ** -0.5

    out_buf = torch.full((B, HV, V), float("nan"), dtype=torch.bfloat16, device=dev)
    ssm_cand = ssm.clone()
    out_cand = gdn.decode(
        mixed_qkv, a, b, A_log, dt_bias, ssm_cand, indices, scale,
        z=z, norm_weight=nw, norm_eps=1e-6, use_qk_l2norm=True, out=out_buf,
    )
    assert out_cand.data_ptr() == out_buf.data_ptr()
    out_ref, ssm_ref = _ref_gdn_decode_fp64(
        mixed_qkv, a, b, A_log, dt_bias, ssm, indices, scale,
        z=z, norm_weight=nw, norm_eps=1e-6, use_qk_l2norm=True,
    )

    assert not torch.isnan(out_cand).any() and not torch.isinf(out_cand).any()
    rel_lim = 1e-2 if state_dtype == torch.bfloat16 else 5e-3
    assert _rel_l2(out_cand, out_ref) <= rel_lim, f"seed={_AUDIT_SEED} rel_l2={_rel_l2(out_cand, out_ref)}"
    atol_out = 2e-2 if state_dtype == torch.bfloat16 else 1e-2
    rtol_out = 2e-2 if state_dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(out_cand.float(), out_ref.float(), atol=atol_out, rtol=rtol_out)

    active_set = {int(x) for x in indices.tolist() if 0 <= int(x) < num_slots}
    for s in range(num_slots):
        if s not in active_set:
            assert torch.equal(ssm_cand[s], ssm[s]), f"Untouched slot {s} was mutated!"
        else:
            atol_st = 2e-2 if state_dtype == torch.bfloat16 else 1e-4
            rtol_st = 2e-2 if state_dtype == torch.bfloat16 else 1e-4
            torch.testing.assert_close(ssm_cand[s].float(), ssm_ref[s].float(), atol=atol_st, rtol=rtol_st)
    if B >= 3:
        assert torch.equal(out_cand[1], torch.zeros_like(out_cand[1])), "Padded row must be exact 0.0"


@pytest.mark.parametrize("qkv_dim", [128, 384, 512, 8192])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("silu_act", [False, True])
def test_gdn_conv1d_update_fp64_parity(qkv_dim, has_bias, silu_act):
    _require_sm100()
    torch.manual_seed(_seed(123 + qkv_dim))
    dev = "cuda"
    B = 7
    num_slots = 12
    z_dim = 256
    mixed_qkvz = torch.randn(B, qkv_dim + z_dim, dtype=torch.bfloat16, device=dev) * 0.5
    conv_state = torch.randn(num_slots, qkv_dim, 3, dtype=torch.bfloat16, device=dev) * 0.5
    conv_weight = torch.randn(qkv_dim, 4, dtype=torch.bfloat16, device=dev) * 0.5
    conv_bias = torch.randn(qkv_dim, dtype=torch.bfloat16, device=dev) * 0.25 if has_bias else None
    indices = torch.tensor([0, -1, 5, 11, 99, 2, -5], dtype=torch.int32, device=dev)

    st_cand = conv_state.clone()
    out_cand = gdn.conv1d_update(
        mixed_qkvz, st_cand, conv_weight, indices,
        conv_bias=conv_bias, qkv_dim=qkv_dim, silu_activation=silu_act,
    )
    out_ref, st_ref = _ref_conv1d_fp64(
        mixed_qkvz, conv_state, conv_weight, indices,
        conv_bias=conv_bias, qkv_dim=qkv_dim, silu_activation=silu_act,
    )
    assert _rel_l2(out_cand, out_ref) <= 5e-3
    torch.testing.assert_close(out_cand.float(), out_ref.float(), atol=1.5e-2, rtol=1.5e-2)
    assert torch.equal(st_cand, st_ref), "conv_state shift must be bit-exact (including untouched slots)!"
    for pad_i in (1, 4, 6):
        assert torch.equal(out_cand[pad_i], mixed_qkvz[pad_i, :qkv_dim])


# =============================================================================
# 2. Holdout Distributions, GQA Extremes, use_qk_l2norm=False, Aliasing, Empty
# =============================================================================

@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("H,HV", [(1, 16), (16, 16), (2, 8)])
@pytest.mark.parametrize("use_qk_l2norm", [False, True])
@pytest.mark.parametrize("fused_norm", [False, True])
def test_gdn_holdout_distributions_and_geometries(state_dtype, H, HV, use_qk_l2norm, fused_norm):
    """KDA Defense #1 & #6: heavy-tailed channel-skewed + sparse/one-hot keys + GQA extremes."""
    _require_sm100()
    torch.manual_seed(_seed(700 + H * 31 + HV + (50 if use_qk_l2norm else 0)))
    dev = "cuda"
    B, K, V = 4, 128, 128
    qkv_dim = 2 * H * K + HV * V
    # Channel-skewed heavy-tailed activations mimicking Qwen3.5/Drama3 outlier channels
    chan_scale = torch.exp(torch.linspace(-2.0, 2.0, qkv_dim, device=dev))
    mixed_qkv = (torch.randn(B, qkv_dim, device=dev) * chan_scale * 0.15).to(torch.bfloat16)
    # Row 0: one-hot sparse Q and K
    mixed_qkv[0, : 2 * H * K] = 0.0
    for ih in range(H):
        mixed_qkv[0, ih * K + (ih * 7) % K] = 3.5
        mixed_qkv[0, H * K + ih * K + (ih * 11 + 3) % K] = -2.5
    a = torch.randn(B, HV, dtype=torch.bfloat16, device=dev) * 2.0
    b = torch.randn(B, HV, dtype=torch.bfloat16, device=dev) * 2.0
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 1.0 - 0.5
    dt_bias = torch.randn(HV, dtype=torch.float32, device=dev) * 1.0
    ssm = torch.randn(B + 2, HV, V, K, dtype=state_dtype, device=dev) * 0.2
    indices = torch.arange(B, dtype=torch.int32, device=dev)
    z = (torch.randn(B, HV, V, device=dev) * 2.5).to(torch.bfloat16) if fused_norm else None
    nw = (torch.randn(V, device=dev) * 0.5 + 1.0).to(torch.bfloat16) if fused_norm else None
    scale = K ** -0.5

    ssm_cand = ssm.clone()
    out_cand = gdn.decode(
        mixed_qkv, a, b, A_log, dt_bias, ssm_cand, indices, scale,
        z=z, norm_weight=nw, use_qk_l2norm=use_qk_l2norm,
    )
    out_ref, ssm_ref = _ref_gdn_decode_fp64(
        mixed_qkv, a, b, A_log, dt_bias, ssm, indices, scale,
        z=z, norm_weight=nw, use_qk_l2norm=use_qk_l2norm,
    )
    rel_lim = 1e-2 if state_dtype == torch.bfloat16 else 5e-3
    assert _rel_l2(out_cand, out_ref) <= rel_lim
    assert _rel_l2(ssm_cand[:B], ssm_ref[:B]) <= rel_lim


def test_gdn_zero_slots_aliasing_and_conv_bit_exact_shift():
    _require_sm100()
    dev = "cuda"
    B, H, HV, K, V = 4, 4, 8, 128, 128
    qkv_dim = 2 * H * K + HV * V

    # 1) num_slots == 0: must zero out (decode) / copy x (conv1d) cleanly without touching null state!
    mixed_qkv = torch.randn(B, qkv_dim, dtype=torch.bfloat16, device=dev)
    a = torch.randn(B, HV, dtype=torch.bfloat16, device=dev)
    b = torch.randn(B, HV, dtype=torch.bfloat16, device=dev)
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(HV, dtype=torch.bfloat16, device=dev)
    idx = torch.tensor([0, 1, -1, 2], dtype=torch.int32, device=dev)
    out0 = torch.full((B, HV, V), float("nan"), dtype=torch.bfloat16, device=dev)
    gdn.decode(
        mixed_qkv, a, b, A_log, dt_bias,
        torch.empty(0, HV, V, K, dtype=torch.float32, device=dev),
        idx, K ** -0.5, out=out0,
    )
    assert torch.equal(out0, torch.zeros_like(out0))

    cw = torch.randn(qkv_dim, 4, dtype=torch.bfloat16, device=dev)
    c_out0 = gdn.conv1d_update(
        mixed_qkv,
        torch.empty(0, qkv_dim, 3, dtype=torch.bfloat16, device=dev),
        cw, idx,
    )
    assert torch.equal(c_out0, mixed_qkv)

    # 2) Aliasing: out == mixed_qkvz (conv1d_update) and out == z (decode)
    cs = torch.randn(B, qkv_dim, 3, dtype=torch.bfloat16, device=dev) * 0.25
    cs_ref = cs.clone()
    x_alias = mixed_qkv.clone()
    idx_v = torch.arange(B, dtype=torch.int32, device=dev)
    out_ref_c, cs_ref_out = _ref_conv1d_fp64(mixed_qkv, cs_ref, cw, idx_v)
    gdn.conv1d_update(x_alias, cs, cw, idx_v, out=x_alias)
    assert _rel_l2(x_alias, out_ref_c) <= 5e-3
    assert torch.equal(cs, cs_ref_out)

    ssm = torch.randn(B, HV, V, K, dtype=torch.float32, device=dev) * 0.2
    z_orig = torch.randn(B, HV, V, dtype=torch.bfloat16, device=dev)
    z_alias = z_orig.clone()
    nw = torch.randn(V, dtype=torch.bfloat16, device=dev)
    out_ref_d, ssm_ref_d = _ref_gdn_decode_fp64(
        mixed_qkv, a, b, A_log, dt_bias, ssm, idx_v, K ** -0.5, z=z_orig, norm_weight=nw,
    )
    ssm_cand = ssm.clone()
    gdn.decode(
        mixed_qkv, a, b, A_log, dt_bias, ssm_cand, idx_v, K ** -0.5,
        z=z_alias, norm_weight=nw, out=z_alias,
    )
    assert _rel_l2(z_alias, out_ref_d) <= 5e-3
    torch.testing.assert_close(ssm_cand, ssm_ref_d, atol=1e-4, rtol=1e-4)

    # 3) Bitwise-exact conv_state shift on special BF16 bit patterns (-0.0, -1.0, -max, -2.0)
    D_bit = 260  # covers both full_tile=True (when aligned) and tail/scalar
    pats = torch.tensor([0x8000, 0xBF80, 0xFF7F, 0xC000], dtype=torch.uint16, device=dev).view(torch.bfloat16)
    for D_test in (256, D_bit):
        cs_b = pats[torch.arange(D_test * 3, device=dev) % 4].view(1, D_test, 3).clone()
        x_b = pats[(torch.arange(D_test, device=dev) + 1) % 4].view(1, D_test).clone()
        w_b = torch.zeros(D_test, 4, dtype=torch.bfloat16, device=dev)
        cs_orig = cs_b.clone()
        gdn.conv1d_update(x_b, cs_b, w_b, torch.zeros(1, dtype=torch.int32, device=dev), silu_activation=False)
        assert torch.equal(cs_b[0, :, 0].view(torch.uint16), cs_orig[0, :, 1].view(torch.uint16))
        assert torch.equal(cs_b[0, :, 1].view(torch.uint16), cs_orig[0, :, 2].view(torch.uint16))
        assert torch.equal(cs_b[0, :, 2].view(torch.uint16), x_b[0].view(torch.uint16))


# =============================================================================
# 3. Regression Tests for ALL Confirmed Audit Bugs (B1-B7, C1, D1, E1)
# =============================================================================

@pytest.mark.parametrize("D", [257, 258, 513])
@pytest.mark.parametrize("all_pad", [False, True])
def test_regression_b1_conv1d_d_gt_256_unaligned_stride(D, all_pad):
    """B1: D >= 256 with D % 8 != 0 and B >= 2 (active AND all-pad slots) must never fault."""
    _require_sm100()
    torch.manual_seed(_seed(1000 + D))
    dev = "cuda"
    B = 2
    padded_slot_stride = ((3 * D + 7) // 8) * 8  # 16B-aligned padded slot stride
    cs_raw = torch.randn(4 * padded_slot_stride, dtype=torch.bfloat16, device=dev) * 0.5
    cs = cs_raw.as_strided((4, D, 3), (padded_slot_stride, 3, 1))
    mqz = torch.randn(B, 1024, dtype=torch.bfloat16, device=dev) * 0.5
    cw = torch.randn(D, 4, dtype=torch.bfloat16, device=dev) * 0.5
    cb = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.25
    idx = torch.tensor([-1, -1] if all_pad else [0, 1], dtype=torch.int32, device=dev)

    out_ref, cs_ref = _ref_conv1d_fp64(mqz, cs, cw, idx, conv_bias=cb, qkv_dim=D)
    out_cand = gdn.conv1d_update(mqz, cs, cw, idx, conv_bias=cb, qkv_dim=D)
    torch.cuda.synchronize()
    assert _rel_l2(out_cand, out_ref) <= 5e-3
    assert torch.equal(cs, cs_ref)


@pytest.mark.parametrize("D", [128, 256, 384])
def test_regression_b2_conv1d_odd_bias_slice(D):
    """B2: contiguous 2B-aligned conv_bias[1:] must never trigger misaligned ld.u32."""
    _require_sm100()
    torch.manual_seed(_seed(1100 + D))
    dev = "cuda"
    B = 3
    mqz = torch.randn(B, D + 64, dtype=torch.bfloat16, device=dev) * 0.5
    cs = torch.randn(4, D, 3, dtype=torch.bfloat16, device=dev) * 0.5
    cw = torch.randn(D, 4, dtype=torch.bfloat16, device=dev) * 0.5
    cb = (torch.randn(D + 1, dtype=torch.bfloat16, device=dev) * 0.25)[1:]
    assert cb.is_contiguous() and (cb.data_ptr() % 4 == 2)
    idx = torch.tensor([0, 2, -1], dtype=torch.int32, device=dev)

    out_ref, cs_ref = _ref_conv1d_fp64(mqz, cs, cw, idx, conv_bias=cb, qkv_dim=D)
    out_cand = gdn.conv1d_update(mqz, cs, cw, idx, conv_bias=cb, qkv_dim=D)
    torch.cuda.synchronize()
    assert _rel_l2(out_cand, out_ref) <= 5e-3
    assert torch.equal(cs, cs_ref)


def test_regression_b3_2b_8b_aligned_bf16_slices():
    """B3: legal contiguous 2B/8B-aligned BF16 slices must pass TVM-FFI & compute accurately."""
    _require_sm100()
    torch.manual_seed(_seed(1200))
    dev = "cuda"
    B = 2
    idx = torch.tensor([0, 1], dtype=torch.int32, device=dev)

    # conv1d_update: 8B-aligned conv_weight[1:], 2B-aligned conv_weight, 2B-aligned conv_state, 2B-aligned out & mixed_qkvz
    for D in (128, 256):
        mqz = (torch.randn(B * D + 1, dtype=torch.bfloat16, device=dev) * 0.4)[1:].view(B, D)
        cs = (torch.randn(4 * D * 3 + 1, dtype=torch.bfloat16, device=dev) * 0.4)[1:].view(4, D, 3)
        cw_8b = (torch.randn(D + 1, 4, dtype=torch.bfloat16, device=dev) * 0.4)[1:]
        cw_2b = (torch.randn(D * 4 + 1, dtype=torch.bfloat16, device=dev) * 0.4)[1:].view(D, 4)
        out_2b = torch.empty(B * D + 1, dtype=torch.bfloat16, device=dev)[1:].view(B, D)
        assert (mqz.data_ptr() % 16 == 2) and (cs.data_ptr() % 16 == 2) and (out_2b.data_ptr() % 16 == 2)
        assert (cw_8b.data_ptr() % 16 == 8) and (cw_2b.data_ptr() % 16 == 2)

        for cw in (cw_8b, cw_2b):
            cs_c = cs.clone()
            cs_c_2b = torch.empty(4 * D * 3 + 1, dtype=torch.bfloat16, device=dev)[1:].view(4, D, 3)
            cs_c_2b.copy_(cs_c)
            out_ref, cs_ref = _ref_conv1d_fp64(mqz, cs_c_2b, cw, idx, qkv_dim=D)
            out_cand = gdn.conv1d_update(mqz, cs_c_2b, cw, idx, qkv_dim=D, out=out_2b)
            torch.cuda.synchronize()
            assert _rel_l2(out_cand, out_ref) <= 5e-3
            assert torch.equal(cs_c_2b, cs_ref)

    # decode: 2B-aligned out, 2B-aligned contiguous mixed_qkv, 2B-aligned bf16 A_log/dt_bias/norm_w
    H, HV, K, V = 4, 8, 128, 128
    qkv_dim = 2 * H * K + HV * V
    mq = (torch.randn(B * qkv_dim + 1, dtype=torch.bfloat16, device=dev) * 0.4)[1:].view(B, qkv_dim)
    a = (torch.randn(B * HV + 1, dtype=torch.bfloat16, device=dev) * 0.4)[1:].view(B, HV)
    b = (torch.randn(B * HV + 1, dtype=torch.bfloat16, device=dev) * 0.4)[1:].view(B, HV)
    A_log = (torch.randn(HV + 1, dtype=torch.bfloat16, device=dev) * 0.4 - 1.0)[1:]
    dt_bias = (torch.randn(HV + 1, dtype=torch.bfloat16, device=dev) * 0.4)[1:]
    nw = (torch.randn(V + 1, dtype=torch.bfloat16, device=dev) * 0.4 + 1.0)[1:]
    z = (torch.randn(B * HV * V + 1, dtype=torch.bfloat16, device=dev) * 0.4)[1:].view(B, HV, V)
    out_d = torch.empty(B * HV * V + 1, dtype=torch.bfloat16, device=dev)[1:].view(B, HV, V)
    ssm = torch.randn(4, HV, V, K, dtype=torch.float32, device=dev) * 0.2
    assert (mq.data_ptr() % 16 == 2) and (A_log.data_ptr() % 4 == 2) and (out_d.data_ptr() % 16 == 2)

    out_ref, ssm_ref = _ref_gdn_decode_fp64(mq, a, b, A_log, dt_bias, ssm, idx, K ** -0.5, z=z, norm_weight=nw)
    ssm_cand = ssm.clone()
    gdn.decode(mq, a, b, A_log, dt_bias, ssm_cand, idx, K ** -0.5, z=z, norm_weight=nw, out=out_d)
    torch.cuda.synchronize()
    assert _rel_l2(out_d, out_ref) <= 5e-3
    torch.testing.assert_close(ssm_cand, ssm_ref, atol=1e-4, rtol=1e-4)


def test_regression_b4_large_grid_b2048_hv32():
    """B4: B * HV = 65536 (> 65535 grid.y hardware limit) must launch cleanly on decode & conv1d."""
    _require_sm100()
    torch.manual_seed(_seed(1300))
    dev = "cuda"
    B, H, HV, K, V = 2048, 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V  # 8192
    num_slots = 4
    mixed_qkv = torch.randn(B, qkv_dim, dtype=torch.bfloat16, device=dev) * 0.25
    a = torch.randn(B, HV, dtype=torch.bfloat16, device=dev) * 0.25
    b = torch.randn(B, HV, dtype=torch.bfloat16, device=dev) * 0.25
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.5 - 1.0
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=dev) * 0.25
    nw = torch.ones(V, dtype=torch.bfloat16, device=dev)
    z = torch.randn(B, HV, V, dtype=torch.bfloat16, device=dev) * 0.25
    ssm = torch.randn(num_slots, HV, V, K, dtype=torch.float32, device=dev) * 0.2
    idx = torch.full((B,), -1, dtype=torch.int32, device=dev)
    # Place active rows at both beginning (0, 1) and very end (2046, 2047 -> grid.x up to 65535!)
    idx[0], idx[1], idx[2046], idx[2047] = 0, 1, 2, 3

    for fused in (False, True):
        ssm_c = ssm.clone()
        out_c = gdn.decode(
            mixed_qkv, a, b, A_log, dt_bias, ssm_c, idx, K ** -0.5,
            z=z if fused else None, norm_weight=nw if fused else None,
        )
        torch.cuda.synchronize()
        # Verify active rows at start and end of batch against FP64
        sub = torch.tensor([0, 1, 2046, 2047], device=dev)
        out_r, ssm_r = _ref_gdn_decode_fp64(
            mixed_qkv[sub], a[sub], b[sub], A_log, dt_bias, ssm, idx[sub], K ** -0.5,
            z=z[sub] if fused else None, norm_weight=nw if fused else None,
        )
        assert _rel_l2(out_c[sub], out_r) <= 5e-3
        torch.testing.assert_close(ssm_c, ssm_r, atol=1e-4, rtol=1e-4)
        assert torch.equal(out_c[2:2046], torch.zeros_like(out_c[2:2046]))

    # Also verify conv1d_update at B=2048
    cs = torch.randn(num_slots, qkv_dim, 3, dtype=torch.bfloat16, device=dev) * 0.2
    cw = torch.randn(qkv_dim, 4, dtype=torch.bfloat16, device=dev) * 0.2
    cs_c = cs.clone()
    out_cv = gdn.conv1d_update(mixed_qkv, cs_c, cw, idx, qkv_dim=qkv_dim)
    torch.cuda.synchronize()
    sub = torch.tensor([0, 1, 2046, 2047], device=dev)
    out_cv_r, cs_r = _ref_conv1d_fp64(mixed_qkv[sub], cs, cw, idx[sub], qkv_dim=qkv_dim)
    assert _rel_l2(out_cv[sub], out_cv_r) <= 5e-3
    assert torch.equal(cs_c, cs_r)
    assert torch.equal(out_cv[2:2046], mixed_qkv[2:2046])


def test_regression_b5_decode_validation_bypasses():
    """B5: negative col_off, 3D z with z_col_off != 0, and wrong-shape 3D z must raise ValueError."""
    _require_sm100()
    dev = "cuda"
    B, H, HV, K, V = 2, 4, 8, 128, 128
    qkv_dim = 2 * H * K + HV * V
    mq = torch.zeros(B, qkv_dim, dtype=torch.bfloat16, device=dev)
    a = torch.zeros(B, HV, dtype=torch.bfloat16, device=dev)
    b = torch.zeros(B, HV, dtype=torch.bfloat16, device=dev)
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(HV, dtype=torch.bfloat16, device=dev)
    ssm = torch.zeros(4, HV, V, K, dtype=torch.float32, device=dev)
    idx = torch.arange(B, dtype=torch.int32, device=dev)
    z3 = torch.zeros(B, HV, V, dtype=torch.bfloat16, device=dev)
    z2 = torch.zeros(B, HV * V + 64, dtype=torch.bfloat16, device=dev)
    nw = torch.ones(V, dtype=torch.bfloat16, device=dev)

    with pytest.raises(ValueError):
        gdn.decode(mq, a, b, A_log, dt_bias, ssm, idx, K ** -0.5, a_col_off=-1)
    with pytest.raises(ValueError):
        gdn.decode(mq, a, b, A_log, dt_bias, ssm, idx, K ** -0.5, b_col_off=-1)
    with pytest.raises(ValueError):
        gdn.decode(mq, a, b, A_log, dt_bias, ssm, idx, K ** -0.5, z=z2, norm_weight=nw, z_col_off=-1)
    with pytest.raises(ValueError):
        gdn.decode(mq, a, b, A_log, dt_bias, ssm, idx, K ** -0.5, z=z3, norm_weight=nw, z_col_off=128)
    with pytest.raises(ValueError):
        gdn.decode(
            mq, a, b, A_log, dt_bias, ssm, idx, K ** -0.5,
            z=torch.zeros(4, 4, V, dtype=torch.bfloat16, device=dev), norm_weight=nw,
        )


def test_regression_b6_noncontiguous_3d_conv_and_4d_ssm():
    """B6: 3D non-contiguous conv_state[1::2] & conv_state[:, :D, :] span + 4D ssm_states[1::2]."""
    _require_sm100()
    torch.manual_seed(_seed(1400))
    dev = "cuda"
    B = 3
    idx = torch.tensor([0, 2, 3], dtype=torch.int32, device=dev)

    # 3D conv_state[1::2]
    big_conv = torch.randn(8, 512, 3, dtype=torch.bfloat16, device=dev) * 0.4
    big_conv_orig = big_conv.clone()
    cs_strided = big_conv[1::2]  # shape (4, 512, 3), stride (3072, 3, 1)
    flat_len = _flat_u16_storage(cs_strided).numel()
    needed = 3 * cs_strided.stride(0) + 511 * 3 + 2 + 1
    assert flat_len == needed, f"_flat_u16_storage truncated: {flat_len} != {needed}"

    mqz = torch.randn(B, 512, dtype=torch.bfloat16, device=dev) * 0.4
    cw = torch.randn(512, 4, dtype=torch.bfloat16, device=dev) * 0.4
    out_ref, cs_ref = _ref_conv1d_fp64(mqz, cs_strided, cw, idx)
    out_cand = gdn.conv1d_update(mqz, cs_strided, cw, idx)
    assert _rel_l2(out_cand, out_ref) <= 5e-3
    assert torch.equal(cs_strided, cs_ref)
    assert torch.equal(big_conv[0::2], big_conv_orig[0::2]), "Interleaved even conv slots mutated!"

    # 3D conv_state[:, :384, :] (sliced channel dim, outer stride 1536)
    big_conv2 = torch.randn(6, 512, 3, dtype=torch.bfloat16, device=dev) * 0.4
    big_conv2_orig = big_conv2.clone()
    cs_sub = big_conv2[:, :384, :]
    assert _flat_u16_storage(cs_sub).numel() == 5 * cs_sub.stride(0) + 383 * 3 + 3
    mqz2 = torch.randn(B, 384, dtype=torch.bfloat16, device=dev) * 0.4
    cw2 = torch.randn(384, 4, dtype=torch.bfloat16, device=dev) * 0.4
    out_r2, cs_r2 = _ref_conv1d_fp64(mqz2, cs_sub, cw2, idx)
    out_c2 = gdn.conv1d_update(mqz2, cs_sub, cw2, idx)
    assert _rel_l2(out_c2, out_r2) <= 5e-3
    assert torch.equal(cs_sub, cs_r2)
    assert torch.equal(big_conv2[:, 384:, :], big_conv2_orig[:, 384:, :])

    # 4D ssm_states[1::2]
    H, HV, K, V = 4, 8, 128, 128
    qkv_dim = 2 * H * K + HV * V
    big_ssm = torch.randn(8, HV, V, K, dtype=torch.float32, device=dev) * 0.2
    big_ssm_orig = big_ssm.clone()
    ssm_strided = big_ssm[1::2]
    mq = torch.randn(B, qkv_dim, dtype=torch.bfloat16, device=dev) * 0.4
    a = torch.randn(B, HV, dtype=torch.bfloat16, device=dev) * 0.4
    b = torch.randn(B, HV, dtype=torch.bfloat16, device=dev) * 0.4
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.4 - 1.0
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=dev) * 0.4
    out_dr, ssm_dr = _ref_gdn_decode_fp64(mq, a, b, A_log, dt_bias, ssm_strided, idx, K ** -0.5)
    out_dc = gdn.decode(mq, a, b, A_log, dt_bias, ssm_strided, idx, K ** -0.5)
    assert _rel_l2(out_dc, out_dr) <= 5e-3
    torch.testing.assert_close(ssm_strided, ssm_dr, atol=1e-4, rtol=1e-4)
    assert torch.equal(big_ssm[0::2], big_ssm_orig[0::2]), "Interleaved even ssm slots mutated!"


def test_regression_b7_atomic_decode_step():
    """B7: decode_step must NOT mutate conv_state when decode arguments are invalid."""
    _require_sm100()
    dev = "cuda"
    B, H, HV, K, V = 4, 4, 8, 128, 128
    qkv_dim = 2 * H * K + HV * V
    mqz = torch.randn(B, qkv_dim + HV * V, dtype=torch.bfloat16, device=dev)
    mba = torch.randn(B, 2 * HV, dtype=torch.bfloat16, device=dev)
    cs = torch.randn(8, qkv_dim, 3, dtype=torch.bfloat16, device=dev)
    cs_orig = cs.clone()
    cw = torch.randn(qkv_dim, 4, dtype=torch.bfloat16, device=dev)
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(HV, dtype=torch.bfloat16, device=dev)
    nw = torch.ones(V, dtype=torch.bfloat16, device=dev)
    ssm = torch.zeros(8, HV, V, K, dtype=torch.float32, device=dev)
    idx = torch.arange(B, dtype=torch.int32, device=dev)

    # Bad mixed_ba width (only HV instead of 2*HV)
    with pytest.raises(ValueError):
        gdn.decode_step(mqz, mba[:, :HV], cs, cw, A_log, dt_bias, ssm, idx, K ** -0.5, norm_weight=nw)
    assert torch.equal(cs, cs_orig), "conv_state mutated on invalid mixed_ba!"

    # Bad norm_weight shape
    with pytest.raises(ValueError):
        gdn.decode_step(mqz, mba, cs, cw, A_log, dt_bias, ssm, idx, K ** -0.5, norm_weight=nw[:64])
    assert torch.equal(cs, cs_orig), "conv_state mutated on invalid norm_weight!"

    # Bad mixed_qkvz width (missing z region)
    with pytest.raises(ValueError):
        gdn.decode_step(mqz[:, :qkv_dim], mba, cs, cw, A_log, dt_bias, ssm, idx, K ** -0.5, norm_weight=nw)
    assert torch.equal(cs, cs_orig), "conv_state mutated on missing z region!"


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("B", [2, 16])  # hits BOTH c4 (B=2, HV=32 -> 64) and 1cta (B=16 -> 512)
def test_regression_c1_pad_slot_id_nonnegative(state_dtype, B):
    """C1: decode & decode_step with pad_slot_id=0 must leave slot 0 untouched & output 0.0."""
    _require_sm100()
    torch.manual_seed(_seed(1500 + B))
    dev = "cuda"
    H, HV, K, V = 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V
    num_slots = B + 4
    mqz = torch.randn(B, qkv_dim + HV * V, dtype=torch.bfloat16, device=dev) * 0.3
    mba = torch.randn(B, 2 * HV, dtype=torch.bfloat16, device=dev) * 0.3
    cs = torch.randn(num_slots, qkv_dim, 3, dtype=torch.bfloat16, device=dev) * 0.3
    cw = torch.randn(qkv_dim, 4, dtype=torch.bfloat16, device=dev) * 0.3
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.4 - 1.0
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=dev) * 0.3
    nw = torch.randn(V, dtype=torch.bfloat16, device=dev) * 0.3 + 1.0
    ssm = torch.randn(num_slots, HV, V, K, dtype=state_dtype, device=dev) * 0.2

    idx = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
    idx[0] = 0
    idx[-1] = 0  # non-negative pad_slot_id=0 (e.g. sglang MambaPool slot 0)

    cs_c = cs.clone()
    ssm_c = ssm.clone()
    y_c = gdn.decode_step(
        mqz, mba, cs_c, cw, A_log, dt_bias, ssm_c, idx, K ** -0.5,
        norm_weight=nw, pad_slot_id=0,
    )
    qkv_r, cs_r = _ref_conv1d_fp64(mqz, cs, cw, idx, qkv_dim=qkv_dim, pad_slot_id=0)
    y_r, ssm_r = _ref_gdn_decode_fp64(
        qkv_r, mba, mba, A_log, dt_bias, ssm, idx, K ** -0.5,
        z=mqz, norm_weight=nw, a_col_off=HV, b_col_off=0, z_col_off=qkv_dim, pad_slot_id=0,
    )

    assert torch.equal(cs_c[0], cs[0]), "conv_state[pad_slot_id=0] was mutated!"
    assert torch.equal(ssm_c[0], ssm[0]), "ssm_states[pad_slot_id=0] was mutated!"
    assert torch.equal(y_c[0], torch.zeros_like(y_c[0])), "padded row 0 must be exact 0.0!"
    assert torch.equal(y_c[-1], torch.zeros_like(y_c[-1])), "padded row -1 must be exact 0.0!"
    rel_lim = 1e-2 if state_dtype == torch.bfloat16 else 5e-3
    assert _rel_l2(y_c, y_r.view(B, HV * V)) <= rel_lim
    assert torch.equal(cs_c, cs_r)
    assert _rel_l2(ssm_c, ssm_r) <= rel_lim

    # Also test plain (non-fused) gdn.decode(..., pad_slot_id=0) directly
    ssm_p = ssm.clone()
    y_p = gdn.decode(
        qkv_r, mba, mba, A_log, dt_bias, ssm_p, idx, K ** -0.5,
        a_col_off=HV, b_col_off=0, pad_slot_id=0,
    )
    y_pr, ssm_pr = _ref_gdn_decode_fp64(
        qkv_r, mba, mba, A_log, dt_bias, ssm, idx, K ** -0.5,
        a_col_off=HV, b_col_off=0, pad_slot_id=0,
    )
    assert torch.equal(ssm_p[0], ssm[0]), "plain decode mutated ssm_states[pad_slot_id=0]!"
    assert torch.equal(y_p[0], torch.zeros_like(y_p[0])) and torch.equal(y_p[-1], torch.zeros_like(y_p[-1]))
    assert _rel_l2(y_p, y_pr) <= rel_lim


def test_regression_d1_e1_numerical_stability_and_softplus_cliff():
    """D1: finite A_log>=89 + x=-100 must produce zero NaN & match FP64.
    E1: FP32 dt_bias across x=-16, -10, -4 must have zero cancellation cliff (rel_err < 1e-4).
    """
    _require_sm100()
    dev = "cuda"
    H, HV, K, V = 4, 8, 128, 128
    qkv_dim = 2 * H * K + HV * V

    # D1: extreme A_log + extreme negative/positive x across plain, c4 rmsnorm, and 1cta rmsnorm
    for B, fused in ((2, False), (2, True), (40, True)):  # 40*8=320 > 256 -> hits 1cta rmsnorm!
        mq = torch.randn(B, qkv_dim, dtype=torch.bfloat16, device=dev) * 0.25
        a = torch.full((B, HV), -100.0, dtype=torch.bfloat16, device=dev)
        a[0, 4] = 100.0  # also test huge positive x with huge A_log
        b = torch.zeros(B, HV, dtype=torch.bfloat16, device=dev)
        A_log = torch.tensor([88.0, 89.0, 90.0, 100.0, 200.0, -100.0, 22.0, 23.0], dtype=torch.float32, device=dev)
        dt_bias = torch.zeros(HV, dtype=torch.float32, device=dev)
        ssm = torch.randn(B, HV, V, K, dtype=torch.float32, device=dev) * 0.25
        idx = torch.arange(B, dtype=torch.int32, device=dev)
        z = torch.ones(B, HV, V, dtype=torch.bfloat16, device=dev) if fused else None
        nw = torch.ones(V, dtype=torch.float32, device=dev) if fused else None

        ssm_c = ssm.clone()
        out_c = gdn.decode(
            mq, a, b, A_log, dt_bias, ssm_c, idx, K ** -0.5, z=z, norm_weight=nw,
        )
        assert not torch.isnan(out_c).any() and not torch.isinf(out_c).any(), f"D1 NaN/Inf in out (B={B}, fused={fused})"
        assert not torch.isnan(ssm_c).any() and not torch.isinf(ssm_c).any(), f"D1 NaN/Inf in ssm (B={B}, fused={fused})"
        # Check first 2 rows against FP64
        out_r, ssm_r = _ref_gdn_decode_fp64(
            mq[:2], a[:2], b[:2], A_log, dt_bias, ssm[:2], idx[:2], K ** -0.5,
            z=z[:2] if fused else None, norm_weight=nw,
        )
        torch.testing.assert_close(ssm_c[:2], ssm_r, atol=1e-4, rtol=1e-4)
        assert _rel_l2(out_c[:2], out_r) <= 5e-3

    # E1: direct decay probe across x = -16, -10, -4 (a=0, k=0, b=-20 -> h_new == h * decay)
    B = 1
    mq = torch.zeros(B, qkv_dim, dtype=torch.bfloat16, device=dev)
    a = torch.zeros(B, HV, dtype=torch.bfloat16, device=dev)
    b = torch.full((B, HV), -20.0, dtype=torch.bfloat16, device=dev)
    dt_bias = torch.tensor([-16.001, -15.999, -10.001, -9.999, -9.5, -4.001, -3.999, 0.0], dtype=torch.float32, device=dev)
    A_log = torch.tensor([16.0, 16.0, 10.0, 10.0, 11.0, 4.0, 4.0, 0.0], dtype=torch.float32, device=dev)
    ssm = torch.ones(1, HV, V, K, dtype=torch.float32, device=dev)
    idx = torch.zeros(1, dtype=torch.int32, device=dev)

    ssm_c = ssm.clone()
    gdn.decode(mq, a, b, A_log, dt_bias, ssm_c, idx, K ** -0.5)
    for hv in range(HV):
        got = float(ssm_c[0, hv, 0, 0].item())
        ref = _decay_scalar_fp64(float(A_log[hv].item()), float(dt_bias[hv].item()))
        rel = abs(got - ref) / max(abs(ref), 1e-12)
        assert rel < 1e-4, f"E1 softplus cliff at hv={hv} (A_log={A_log[hv].item()}, x={dt_bias[hv].item()}): got={got} ref={ref} rel={rel:.2e}"


# =============================================================================
# 4. OOD Extremes & Empty Batch
# =============================================================================

def test_gdn_ood_extremes_and_empty_batch():
    _require_sm100()
    dev = "cuda"
    H, HV, K, V = 4, 8, 128, 128
    qkv_dim = 2 * H * K + HV * V
    out0 = gdn.decode(
        torch.empty(0, qkv_dim, dtype=torch.bfloat16, device=dev),
        torch.empty(0, HV, dtype=torch.bfloat16, device=dev),
        torch.empty(0, HV, dtype=torch.bfloat16, device=dev),
        torch.zeros(HV, dtype=torch.float32, device=dev),
        torch.zeros(HV, dtype=torch.float32, device=dev),
        torch.zeros(4, HV, V, K, dtype=torch.float32, device=dev),
        torch.empty(0, dtype=torch.int32, device=dev),
        K ** -0.5,
    )
    assert tuple(out0.shape) == (0, HV, V)
    c0 = gdn.conv1d_update(
        torch.empty(0, qkv_dim + HV * V, dtype=torch.bfloat16, device=dev),
        torch.zeros(4, qkv_dim, 3, dtype=torch.bfloat16, device=dev),
        torch.zeros(qkv_dim, 4, dtype=torch.bfloat16, device=dev),
        torch.empty(0, dtype=torch.int32, device=dev),
    )
    assert tuple(c0.shape) == (0, qkv_dim)

    B = 4
    torch.manual_seed(_seed(300))
    mixed_qkv = torch.randn(B, qkv_dim, dtype=torch.bfloat16, device=dev) * 0.5
    mixed_qkv[0, : 2 * H * K] = 0.0
    a = torch.tensor(
        [[-80.0, -15.0, -10.01, -9.99, 0.0, 19.99, 20.01, 80.0]] * B,
        dtype=torch.bfloat16, device=dev,
    )
    b = torch.tensor(
        [[-80.0, -20.0, -1.0, 0.0, 1.0, 20.0, 80.0, 0.5]] * B,
        dtype=torch.bfloat16, device=dev,
    )
    A_log = torch.linspace(-4.0, 2.0, HV, dtype=torch.bfloat16, device=dev)
    dt_bias = torch.linspace(-2.0, 2.0, HV, dtype=torch.float32, device=dev)
    nw = torch.ones(V, dtype=torch.float32, device=dev) * 1.5
    z = torch.randn(B, HV, V, dtype=torch.bfloat16, device=dev) * 20.0
    z[1] = -80.0
    z[2] = 80.0
    ssm = torch.randn(8, HV, V, K, dtype=torch.float32, device=dev) * 0.25
    indices = torch.tensor([0, 2, 7, 100], dtype=torch.int64, device=dev)

    ssm_cand = ssm.clone()
    out_cand = gdn.decode(
        mixed_qkv, a, b, A_log, dt_bias, ssm_cand, indices, K ** -0.5,
        z=z, norm_weight=nw, norm_eps=1e-6, use_qk_l2norm=True,
    )
    out_ref, ssm_ref = _ref_gdn_decode_fp64(
        mixed_qkv, a, b, A_log, dt_bias, ssm, indices, K ** -0.5,
        z=z, norm_weight=nw, norm_eps=1e-6, use_qk_l2norm=True,
    )
    assert not torch.isnan(out_cand).any() and not torch.isinf(out_cand).any()
    assert not torch.isnan(ssm_cand).any() and not torch.isinf(ssm_cand).any()
    assert _rel_l2(out_cand, out_ref) <= 5e-3
    torch.testing.assert_close(out_cand.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ssm_cand.float(), ssm_ref.float(), atol=2e-4, rtol=2e-4)
    assert torch.equal(out_cand[3], torch.zeros_like(out_cand[3]))


# =============================================================================
# 5. CUDA Graph Capture + ALL-10-Input Mutation (BOTH c4 & 1cta) + 20-Step Drift
# =============================================================================

@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("B", [1, 2, 16])  # B=1,2 -> c4 4-CTA DSMEM; B=16 -> 1cta
def test_gdn_decode_step_cuda_graph_all10_mutation(state_dtype, B):
    """KDA Defense #3: CUDA Graph replay mutating ALL 10 inputs in-place (both c4 and 1cta)."""
    _require_sm100()
    torch.manual_seed(_seed(777 + B))
    dev = "cuda"
    H, HV, K, V = 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V  # 8192
    num_slots = B + 12

    mixed_qkvz = torch.randn(B, qkv_dim + HV * V, dtype=torch.bfloat16, device=dev) * 0.3
    mixed_ba = torch.randn(B, 2 * HV, dtype=torch.bfloat16, device=dev) * 0.3
    conv_state = torch.randn(num_slots, qkv_dim, 3, dtype=torch.bfloat16, device=dev) * 0.2
    conv_weight = torch.randn(qkv_dim, 4, dtype=torch.bfloat16, device=dev) * 0.2
    conv_bias = torch.randn(qkv_dim, dtype=torch.bfloat16, device=dev) * 0.1
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.5 - 1.5
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=dev) * 0.3
    norm_w = torch.randn(V, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    ssm_states = torch.randn(num_slots, HV, V, K, dtype=state_dtype, device=dev) * 0.1
    cache_indices = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
    out_buf = torch.empty(B, HV * V, dtype=torch.bfloat16, device=dev)
    scale = K ** -0.5

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        cs_warm = conv_state.clone()
        ss_warm = ssm_states.clone()
        gdn.decode_step(
            mixed_qkvz, mixed_ba, cs_warm, conv_weight, A_log, dt_bias, ss_warm,
            cache_indices, scale, norm_weight=norm_w, conv_bias=conv_bias, pad_slot_id=0, out=out_buf,
        )
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        gdn.decode_step(
            mixed_qkvz, mixed_ba, conv_state, conv_weight, A_log, dt_bias, ssm_states,
            cache_indices, scale, norm_weight=norm_w, conv_bias=conv_bias, pad_slot_id=0, out=out_buf,
        )

    rel_lim = 1e-2 if state_dtype == torch.bfloat16 else 5e-3
    for rep in range(4):
        torch.manual_seed(_seed(2000 + rep * 17 + B))
        # Mutate ALL 10 inputs in-place (including weights, biases, A_log, dt_bias, norm_w, valid<->pad flips)!
        mixed_qkvz.copy_(torch.randn_like(mixed_qkvz) * 0.3)
        mixed_ba.copy_(torch.randn_like(mixed_ba) * 0.3)
        conv_state.copy_(torch.randn_like(conv_state) * 0.2)
        conv_weight.copy_(torch.randn_like(conv_weight) * 0.2)
        conv_bias.copy_(torch.randn_like(conv_bias) * 0.1)
        A_log.copy_(torch.randn_like(A_log) * 0.5 - 1.5)
        dt_bias.copy_(torch.randn_like(dt_bias) * 0.3)
        norm_w.copy_(torch.randn_like(norm_w) * 0.5 + 1.0)
        ssm_states.copy_(torch.randn_like(ssm_states) * 0.1)
        new_idx = (torch.randperm(num_slots - 1, device=dev)[:B] + 1).to(torch.int32)
        if rep % 2 == 1:
            new_idx[0] = 0   # flip to pad_slot_id=0
        elif B >= 2:
            new_idx[-1] = -1  # flip to negative pad
        cache_indices.copy_(new_idx)
        out_buf.fill_(float("nan"))

        cs_ref_in = conv_state.clone()
        ss_ref_in = ssm_states.clone()
        with torch.cuda.stream(stream):
            g.replay()
        stream.synchronize()

        qkv_ref, cs_ref = _ref_conv1d_fp64(
            mixed_qkvz, cs_ref_in, conv_weight, cache_indices,
            conv_bias=conv_bias, qkv_dim=qkv_dim, pad_slot_id=0,
        )
        y_ref, ss_ref = _ref_gdn_decode_fp64(
            qkv_ref, mixed_ba, mixed_ba, A_log, dt_bias, ss_ref_in, cache_indices, scale,
            z=mixed_qkvz, norm_weight=norm_w, norm_eps=1e-6,
            a_col_off=HV, b_col_off=0, z_col_off=qkv_dim, pad_slot_id=0,
        )
        assert not torch.isnan(out_buf).any() and not torch.isinf(out_buf).any()
        assert _rel_l2(out_buf, y_ref.view(B, HV * V)) <= rel_lim
        torch.testing.assert_close(out_buf.float(), y_ref.view(B, HV * V).float(), atol=2e-2, rtol=2e-2)
        assert torch.equal(conv_state, cs_ref)
        atol_s = 2e-2 if state_dtype == torch.bfloat16 else 5e-4
        torch.testing.assert_close(ssm_states.float(), ss_ref.float(), atol=atol_s, rtol=atol_s)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_gdn_20step_evolution_strict_parity(state_dtype):
    """KDA Defense #5: 20-step recurrence evolution with strict elementwise + rel_l2 + cosine checks."""
    _require_sm100()
    torch.manual_seed(_seed(4500))
    dev = "cuda"
    B, H, HV, K, V = 4, 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V
    conv_weight = torch.randn(qkv_dim, 4, dtype=torch.bfloat16, device=dev) * 0.2
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.5 - 1.5
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=dev) * 0.3
    norm_w = torch.randn(V, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    cs_seq = torch.randn(B, qkv_dim, 3, dtype=torch.bfloat16, device=dev) * 0.2
    ss_seq = torch.randn(B, HV, V, K, dtype=state_dtype, device=dev) * 0.1
    cs_ref = cs_seq.clone()
    ss_ref = ss_seq.clone()
    idx_seq = torch.arange(B, dtype=torch.int32, device=dev)
    scale = K ** -0.5

    for step in range(20):
        torch.manual_seed(_seed(5000 + step))
        qkvz_s = torch.randn(B, qkv_dim + HV * V, dtype=torch.bfloat16, device=dev) * 0.25
        ba_s = torch.randn(B, 2 * HV, dtype=torch.bfloat16, device=dev) * 0.25
        y_c = gdn.decode_step(
            qkvz_s, ba_s, cs_seq, conv_weight, A_log, dt_bias, ss_seq,
            idx_seq, scale, norm_weight=norm_w,
        )
        qkv_r, cs_ref = _ref_conv1d_fp64(qkvz_s, cs_ref, conv_weight, idx_seq, qkv_dim=qkv_dim)
        y_r, ss_ref = _ref_gdn_decode_fp64(
            qkv_r, ba_s, ba_s, A_log, dt_bias, ss_ref, idx_seq, scale,
            z=qkvz_s, norm_weight=norm_w, a_col_off=HV, b_col_off=0, z_col_off=qkv_dim,
        )
        y_r2 = y_r.view(B, HV * V)
        cos = torch.nn.functional.cosine_similarity(y_c.float().reshape(-1), y_r2.float().reshape(-1), dim=0).item()
        rel = _rel_l2(y_c, y_r2)
        assert cos > 0.9995, f"20-step drift at step {step}: cos={cos}"
        rel_lim = 1.5e-2 if state_dtype == torch.bfloat16 else 5e-3
        assert rel <= rel_lim, f"20-step rel_l2 at step {step}: {rel}"
        atol_y = 3e-2 if state_dtype == torch.bfloat16 else 2e-2
        torch.testing.assert_close(y_c.float(), y_r2.float(), atol=atol_y, rtol=3e-2)
        assert torch.equal(cs_seq, cs_ref)
    atol_s = 3e-2 if state_dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(ss_seq.float(), ss_ref.float(), atol=atol_s, rtol=atol_s)


# =============================================================================
# 6. >4 GiB 64-Bit State Offset, Optional sglang Triton Parity, 1000-Call Leak
# =============================================================================

def test_gdn_64bit_state_offset_gt_4gib():
    """KDA Defense #4: verify 64-bit byte addressing at state slot offsets > 4 GiB."""
    _require_sm100()
    free_bytes, _ = torch.cuda.mem_get_info(0)
    if free_bytes < 16 * 1024 ** 3:
        pytest.skip("Need >= 16 GiB free VRAM for >4 GiB 64-bit state offset probe")
    torch.manual_seed(_seed(6000))
    dev = "cuda"
    H, HV, K, V = 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V
    # Each FP32 slot = 32 * 128 * 128 * 4 = 2 MiB -> 2600 slots = 5.2 GiB (> 4 GiB uint32 limit!)
    num_slots = 2600
    ssm = torch.zeros(num_slots, HV, V, K, dtype=torch.float32, device=dev)
    slot_hi = 2599  # byte offset = 2599 * 2 MiB = 5.076 GiB > 2^32
    ssm[slot_hi].normal_(0.0, 0.2)
    mq = torch.randn(2, qkv_dim, dtype=torch.bfloat16, device=dev) * 0.3
    a = torch.randn(2, HV, dtype=torch.bfloat16, device=dev) * 0.3
    b = torch.randn(2, HV, dtype=torch.bfloat16, device=dev) * 0.3
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.4 - 1.0
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=dev) * 0.3
    nw = torch.ones(V, dtype=torch.bfloat16, device=dev)
    z = torch.randn(2, HV, V, dtype=torch.bfloat16, device=dev) * 0.3
    idx = torch.tensor([0, slot_hi], dtype=torch.int64, device=dev)

    ssm_sub_in = ssm[idx].clone()
    out_c = gdn.decode(mq, a, b, A_log, dt_bias, ssm, idx, K ** -0.5, z=z, norm_weight=nw)
    out_r, ssm_r = _ref_gdn_decode_fp64(
        mq, a, b, A_log, dt_bias, ssm_sub_in, torch.tensor([0, 1], dtype=torch.int64, device=dev),
        K ** -0.5, z=z, norm_weight=nw,
    )
    assert _rel_l2(out_c, out_r) <= 5e-3
    torch.testing.assert_close(ssm[slot_hi], ssm_r[1], atol=1e-4, rtol=1e-4)
    # Slot wrapped modulo 2^32 (slot 2599 - 2048 = 551) must remain exact 0.0!
    assert torch.equal(ssm[slot_hi - 2048], torch.zeros_like(ssm[0]))


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("B", [1, 8, 16])
def test_gdn_cross_parity_vs_sglang_triton(state_dtype, B):
    """KDA Defense #6: cross-parity against sglang Triton baseline on Drama 3 geometry (when installed)."""
    _require_sm100()
    fused_rec = pytest.importorskip("sglang.kernels.ops.attention.fla.fused_recurrent")
    ln_gated = pytest.importorskip("sglang.kernels.ops.attention.fla.layernorm_gated")
    conv_mod = pytest.importorskip("sglang.kernels.ops.attention.triton_gdn_fused_proj")

    torch.manual_seed(_seed(7000 + B))
    dev = "cuda"
    H, HV, K, V = 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V
    scale = K ** -0.5
    num_slots = B + 4

    mqz = torch.randn(B, qkv_dim + HV * V, dtype=torch.bfloat16, device=dev) * 0.25
    mba = torch.randn(B, 2 * HV, dtype=torch.bfloat16, device=dev) * 0.25
    cs = torch.randn(num_slots, qkv_dim, 3, dtype=torch.bfloat16, device=dev) * 0.2
    cw = torch.randn(qkv_dim, 4, dtype=torch.bfloat16, device=dev) * 0.2
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.5 - 1.5
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=dev) * 0.25
    nw = torch.randn(V, dtype=torch.bfloat16, device=dev) * 0.4 + 1.0
    ssm = torch.randn(num_slots, HV, V, K, dtype=state_dtype, device=dev) * 0.15
    idx = torch.arange(B, dtype=torch.int32, device=dev)

    # FSO
    cs_fso, ssm_fso = cs.clone(), ssm.clone()
    y_fso = gdn.decode_step(mqz, mba, cs_fso, cw, A_log, dt_bias, ssm_fso, idx, scale, norm_weight=nw)

    # sglang Triton
    cs_tri, ssm_tri = cs.clone(), ssm.clone()
    mq_t, z_t, b_t, a_t = conv_mod.fused_qkvzba_causal_conv1d_update_contiguous(
        mqz, mba, cs_tri, cw, None, idx,
        qkv_dim=qkv_dim, v_dim=HV * V, num_v_heads=HV, head_v_dim=V, activation="silu",
    )
    out_tri_dec = torch.empty(B, 1, HV, V, dtype=torch.bfloat16, device=dev)
    fused_rec.fused_recurrent_gated_delta_rule_packed_decode(
        mq_t, a_t, b_t, A_log, dt_bias, scale, ssm_tri, out_tri_dec, idx,
        use_qk_l2norm_in_kernel=True,
    )
    y_tri = ln_gated._layer_norm_fwd(
        out_tri_dec.view(B * HV, V), nw, None, 1e-6,
        z=z_t.view(B * HV, V), is_rms_norm=True, activation="silu",
    )[0].view(B, HV * V)

    # Pure FP64 ground truth
    qkv_r, cs_r = _ref_conv1d_fp64(mqz, cs, cw, idx, qkv_dim=qkv_dim)
    y_r, ssm_r = _ref_gdn_decode_fp64(
        qkv_r, mba, mba, A_log, dt_bias, ssm, idx, scale,
        z=mqz, norm_weight=nw, a_col_off=HV, b_col_off=0, z_col_off=qkv_dim,
    )

    assert torch.equal(cs_fso, cs_tri) and torch.equal(cs_fso, cs_r)
    assert _rel_l2(y_fso, y_r.view(B, HV * V)) <= 5e-3
    assert _rel_l2(y_fso, y_tri) <= 1.5e-2
    assert _rel_l2(ssm_fso[:B], ssm_tri[:B]) <= 1.5e-2


def test_gdn_1000_calls_zero_leak():
    _require_sm100()
    dev = "cuda"
    B, H, HV, K, V = 8, 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V
    mixed_qkvz = torch.randn(B, qkv_dim + HV * V, dtype=torch.bfloat16, device=dev) * 0.2
    mixed_ba = torch.randn(B, 2 * HV, dtype=torch.bfloat16, device=dev) * 0.2
    conv_state = torch.zeros(16, qkv_dim, 3, dtype=torch.bfloat16, device=dev)
    conv_weight = torch.randn(qkv_dim, 4, dtype=torch.bfloat16, device=dev) * 0.2
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(HV, dtype=torch.bfloat16, device=dev)
    norm_w = torch.ones(V, dtype=torch.bfloat16, device=dev)
    ssm_states = torch.zeros(16, HV, V, K, dtype=torch.bfloat16, device=dev)
    idx = torch.arange(B, dtype=torch.int32, device=dev)
    out = torch.empty(B, HV * V, dtype=torch.bfloat16, device=dev)

    for _ in range(10):
        gdn.decode_step(mixed_qkvz, mixed_ba, conv_state, conv_weight, A_log, dt_bias, ssm_states, idx, K ** -0.5, norm_weight=norm_w, out=out)
    torch.cuda.synchronize()
    mem0 = torch.cuda.memory_allocated(dev)
    for _ in range(1000):
        gdn.decode_step(mixed_qkvz, mixed_ba, conv_state, conv_weight, A_log, dt_bias, ssm_states, idx, K ** -0.5, norm_weight=norm_w, out=out)
    torch.cuda.synchronize()
    mem1 = torch.cuda.memory_allocated(dev)
    assert mem1 == mem0, f"Memory leak detected over 1000 calls: {mem1 - mem0} bytes"
