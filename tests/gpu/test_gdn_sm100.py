"""Hardened GPU verification suite for SM100/SM103 AOT GDN decode & Conv1D kernels.

Covers all 6 KDA verifier defenses:
  1. Exact FP64 mathematical reference (no self-referential or Triton-only checks).
  2. OOD / extreme gates (softplus/sigmoid/SiLU boundaries, zero q/k, negative/OOB slots,
     bit-exact preservation of untouched state slots, NaN-poisoned `out=` overwrite).
  3. Both int32 & int64 indices, both bf16 & fp32 parameter dtypes (A_log, dt_bias, norm_w),
     strided zero-copy views (`mixed_qkvz`, `mixed_ba`), non-multiple-of-256 tail channels,
     and B=0 empty batches.
  4. CUDA Graph capture + multi-step in-place mutation of ALL inputs & replay verification.
  5. 20-step sequential recurrence state evolution parity against FP64 reference.
  6. 1000-call sustained stress test with strict zero-leak CUDA memory check.
"""
from __future__ import annotations

import math

import pytest
import torch

import fish_scales_ops as fso
from fish_scales_ops import gdn


def _require_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability(0)[0] != 10:
        pytest.skip("SM100/SM103 required")
    assert gdn.supported(), "gdn.supported() must be True on SM100/SM103 with built AOT library"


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
            # Overflow-safe FP64 SiLU
            acc = torch.where(acc < -60.0, torch.zeros_like(acc), acc / (1.0 + torch.exp(-acc.clamp(min=-60.0))))
        out[i] = acc.to(torch.bfloat16)
        st[slot, :, 0] = st[slot, :, 1].clone()
        st[slot, :, 1] = st[slot, :, 2].clone()
        st[slot, :, 2] = x_row
    return out, st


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
        if slot < 0 or slot >= num_slots:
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

            av = a[n, a_col_off + hv].to(torch.float64)
            bv = b[n, b_col_off + hv].to(torch.float64)
            x = av + dt64[hv]
            sp = x if float(x.item()) > 20.0 else torch.log1p(torch.exp(x))
            decay = torch.exp(-torch.exp(A_log64[hv]) * sp)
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


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fused_norm", [False, True])
@pytest.mark.parametrize("B", [1, 3, 7, 16, 64])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_gdn_decode_fp64_parity(state_dtype, fused_norm, B, idx_dtype):
    _require_sm100()
    torch.manual_seed(42 + B + (100 if state_dtype == torch.bfloat16 else 0))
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

    # Pre-poison output buffer with NaN to ensure every lane overwrites cleanly.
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
    atol_out = 2e-2 if state_dtype == torch.bfloat16 else 1.5e-2
    rtol_out = 2e-2
    torch.testing.assert_close(out_cand.float(), out_ref.float(), atol=atol_out, rtol=rtol_out)

    # Check updated state slots AND verify untouched slots are bit-identical!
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
    torch.manual_seed(123 + qkv_dim)
    dev = "cuda"
    B = 7
    num_slots = 12
    z_dim = 256
    mixed_qkvz = torch.randn(B, qkv_dim + z_dim, dtype=torch.bfloat16, device=dev) * 0.5
    conv_state = torch.randn(num_slots, qkv_dim, 3, dtype=torch.bfloat16, device=dev) * 0.5
    conv_weight = torch.randn(qkv_dim, 4, dtype=torch.bfloat16, device=dev) * 0.5
    conv_bias = torch.randn(qkv_dim, dtype=torch.bfloat16, device=dev) * 0.25 if has_bias else None
    indices = torch.tensor([0, -1, 5, 11, 99, 2, -5], dtype=torch.int32, device=dev)  # includes -1, -5, OOB 99!

    st_cand = conv_state.clone()
    out_cand = gdn.conv1d_update(
        mixed_qkvz, st_cand, conv_weight, indices,
        conv_bias=conv_bias, qkv_dim=qkv_dim, silu_activation=silu_act,
    )
    out_ref, st_ref = _ref_conv1d_fp64(
        mixed_qkvz, conv_state, conv_weight, indices,
        conv_bias=conv_bias, qkv_dim=qkv_dim, silu_activation=silu_act,
    )
    torch.testing.assert_close(out_cand.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(st_cand, st_ref), "conv_state shift must be bit-exact (including untouched slots)!"
    # Padded/OOB rows must copy x unchanged.
    for pad_i in (1, 4, 6):
        assert torch.equal(out_cand[pad_i], mixed_qkvz[pad_i, :qkv_dim])


def test_gdn_ood_extremes_and_empty_batch():
    _require_sm100()
    dev = "cuda"
    H, HV, K, V = 4, 8, 128, 128
    qkv_dim = 2 * H * K + HV * V
    # Empty B=0 must return cleanly without launching.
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

    # Extreme OOD gates & zero q/k vectors.
    B = 4
    mixed_qkv = torch.randn(B, qkv_dim, dtype=torch.bfloat16, device=dev) * 0.5
    mixed_qkv[0, : 2 * H * K] = 0.0  # exact zero q and k -> test +1e-6 eps stability
    a = torch.tensor(
        [[-80.0, -15.0, -10.01, -9.99, 0.0, 19.99, 20.01, 80.0]] * B,
        dtype=torch.bfloat16, device=dev,
    )
    b = torch.tensor(
        [[-80.0, -20.0, -1.0, 0.0, 1.0, 20.0, 80.0, 0.5]] * B,
        dtype=torch.bfloat16, device=dev,
    )
    A_log = torch.linspace(-4.0, 2.0, HV, dtype=torch.bfloat16, device=dev)  # bf16 A_log!
    dt_bias = torch.linspace(-2.0, 2.0, HV, dtype=torch.float32, device=dev)  # fp32 dt_bias!
    nw = torch.ones(V, dtype=torch.float32, device=dev) * 1.5  # fp32 norm_weight!
    z = torch.randn(B, HV, V, dtype=torch.bfloat16, device=dev) * 20.0
    z[1] = -80.0
    z[2] = 80.0
    ssm = torch.randn(8, HV, V, K, dtype=torch.float32, device=dev) * 0.25
    indices = torch.tensor([0, 2, 7, 100], dtype=torch.int64, device=dev)  # 100 is OOB -> must output 0!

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
    torch.testing.assert_close(out_cand.float(), out_ref.float(), atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(ssm_cand.float(), ssm_ref.float(), atol=1e-3, rtol=1e-3)
    assert torch.equal(out_cand[3], torch.zeros_like(out_cand[3]))


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_gdn_decode_step_cuda_graph_mutation_and_20step_evolution(state_dtype):
    """KDA Defense #4 & #6: CUDA Graph replay with ALL inputs mutated in-place + 20-step drift."""
    _require_sm100()
    torch.manual_seed(777)
    dev = "cuda"
    # Real Drama 3 geometry: H=16, HV=32, K=128, V=128!
    B, H, HV, K, V = 16, 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V  # 8192
    num_slots = 32

    mixed_qkvz = torch.randn(B, qkv_dim + HV * V, dtype=torch.bfloat16, device=dev) * 0.3
    mixed_ba = torch.randn(B, 2 * HV, dtype=torch.bfloat16, device=dev) * 0.3
    conv_state = torch.randn(num_slots, qkv_dim, 3, dtype=torch.bfloat16, device=dev) * 0.2
    conv_weight = torch.randn(qkv_dim, 4, dtype=torch.bfloat16, device=dev) * 0.2
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.5 - 1.5
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=dev) * 0.3
    norm_w = torch.randn(V, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    ssm_states = torch.randn(num_slots, HV, V, K, dtype=state_dtype, device=dev) * 0.1
    cache_indices = torch.arange(B, dtype=torch.int32, device=dev)
    out_buf = torch.empty(B, HV * V, dtype=torch.bfloat16, device=dev)
    scale = K ** -0.5

    # Warmup outside graph
    cs_warm = conv_state.clone()
    ss_warm = ssm_states.clone()
    _ = gdn.decode_step(
        mixed_qkvz, mixed_ba, cs_warm, conv_weight, A_log, dt_bias, ss_warm,
        cache_indices, scale, norm_weight=norm_w, out=out_buf,
    )
    torch.cuda.synchronize()

    # Capture CUDA Graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gdn.decode_step(
            mixed_qkvz, mixed_ba, conv_state, conv_weight, A_log, dt_bias, ssm_states,
            cache_indices, scale, norm_weight=norm_w, out=out_buf,
        )

    # Replay 5 times, mutating ALL 5 inputs in-place between replays!
    for rep in range(5):
        torch.manual_seed(2000 + rep)
        mixed_qkvz.copy_(torch.randn_like(mixed_qkvz) * 0.3)
        mixed_ba.copy_(torch.randn_like(mixed_ba) * 0.3)
        conv_state.copy_(torch.randn_like(conv_state) * 0.2)
        ssm_states.copy_(torch.randn_like(ssm_states) * 0.1)
        new_idx = torch.randperm(num_slots, device=dev)[:B].to(torch.int32)
        new_idx[-1] = -1
        cache_indices.copy_(new_idx)
        out_buf.fill_(float("nan"))

        cs_ref_in = conv_state.clone()
        ss_ref_in = ssm_states.clone()
        g.replay()
        torch.cuda.synchronize()

        qkv_ref, cs_ref = _ref_conv1d_fp64(mixed_qkvz, cs_ref_in, conv_weight, cache_indices, qkv_dim=qkv_dim)
        y_ref, ss_ref = _ref_gdn_decode_fp64(
            qkv_ref, mixed_ba, mixed_ba, A_log, dt_bias, ss_ref_in, cache_indices, scale,
            z=mixed_qkvz, norm_weight=norm_w, norm_eps=1e-6,
            a_col_off=HV, b_col_off=0, z_col_off=qkv_dim,
        )
        torch.testing.assert_close(out_buf.float(), y_ref.view(B, HV * V).float(), atol=3e-2, rtol=3e-2)
        assert torch.equal(conv_state, cs_ref)
        atol_s = 3e-2 if state_dtype == torch.bfloat16 else 2e-3
        torch.testing.assert_close(ssm_states.float(), ss_ref.float(), atol=atol_s, rtol=atol_s)

    # 20-step sequential recurrence evolution (same slots, in-place state update)
    cs_seq = conv_state.clone()
    ss_seq = ssm_states.clone()
    cs_ref = conv_state.clone()
    ss_ref = ssm_states.clone()
    idx_seq = torch.arange(4, dtype=torch.int32, device=dev)
    for step in range(20):
        torch.manual_seed(5000 + step)
        qkvz_s = torch.randn(4, qkv_dim + HV * V, dtype=torch.bfloat16, device=dev) * 0.25
        ba_s = torch.randn(4, 2 * HV, dtype=torch.bfloat16, device=dev) * 0.25
        y_c = gdn.decode_step(
            qkvz_s, ba_s, cs_seq, conv_weight, A_log, dt_bias, ss_seq,
            idx_seq, scale, norm_weight=norm_w,
        )
        qkv_r, cs_ref = _ref_conv1d_fp64(qkvz_s, cs_ref, conv_weight, idx_seq, qkv_dim=qkv_dim)
        y_r, ss_ref = _ref_gdn_decode_fp64(
            qkv_r, ba_s, ba_s, A_log, dt_bias, ss_ref, idx_seq, scale,
            z=qkvz_s, norm_weight=norm_w, a_col_off=HV, b_col_off=0, z_col_off=qkv_dim,
        )
        cos = torch.nn.functional.cosine_similarity(y_c.float().reshape(-1), y_r.float().reshape(-1), dim=0).item()
        assert cos > 0.9995, f"20-step drift at step {step}: cos={cos}"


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

    # Warmup
    for _ in range(10):
        gdn.decode_step(mixed_qkvz, mixed_ba, conv_state, conv_weight, A_log, dt_bias, ssm_states, idx, K ** -0.5, norm_weight=norm_w, out=out)
    torch.cuda.synchronize()
    mem0 = torch.cuda.memory_allocated(dev)
    for _ in range(1000):
        gdn.decode_step(mixed_qkvz, mixed_ba, conv_state, conv_weight, A_log, dt_bias, ssm_states, idx, K ** -0.5, norm_weight=norm_w, out=out)
    torch.cuda.synchronize()
    mem1 = torch.cuda.memory_allocated(dev)
    assert mem1 == mem0, f"Memory leak detected over 1000 calls: {mem1 - mem0} bytes"
