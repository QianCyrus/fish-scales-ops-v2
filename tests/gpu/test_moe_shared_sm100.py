"""Gate 3 strict correctness, boundary, padded, EP, OOD, CUDA Graph mutation replay,
and torch.compile suite for S7 Phase 1 SM100 Fused Shared Expert (`fso.moe_shared`).
"""
from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

import fish_scales_ops as fso

_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float64,
)


def _require_sm100() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    maj, _ = torch.cuda.get_device_capability()
    if maj != 10:
        pytest.skip(f"SM100/SM103 required, got sm_{maj}x")


def _seed() -> int:
    return int(os.environ.get("FSO_TEST_SEED", "20261211"))


def _cos_and_rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a = actual.to(torch.float64).reshape(-1)
    r = ref.to(torch.float64).reshape(-1)
    assert torch.isfinite(a).all(), "actual contains non-finite values"
    assert torch.isfinite(r).all(), "ref contains non-finite values"
    rn = torch.linalg.vector_norm(r).item()
    an = torch.linalg.vector_norm(a).item()
    if rn == 0.0 and an == 0.0:
        return 1.0, 0.0
    if rn == 0.0 or an == 0.0:
        return 0.0, float("inf") if rn > 0.0 else float(an)
    diff = torch.linalg.vector_norm(a - r).item()
    cos = float(torch.dot(a / an, r / rn).item())
    rel = float(diff / rn)
    return cos, rel


def _dequant_mxfp8_f64(w_fp8: torch.Tensor, sw_u8: torch.Tensor) -> torch.Tensor:
    wf = w_fp8.to(torch.float64)
    sc = torch.pow(2.0, sw_u8.to(torch.float64) - 127.0)
    return (wf.view(*wf.shape[:-1], -1, 32) * sc.unsqueeze(-1)).reshape(wf.shape)


def _dequant_mxfp4_f64(w_u8: torch.Tensor, sw_u8: torch.Tensor) -> torch.Tensor:
    lut = _FP4_LUT.to(w_u8.device)
    lo = lut[(w_u8 & 0x0F).to(torch.int64)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.int64)]
    w = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)
    sc = torch.pow(2.0, sw_u8.to(torch.float64) - 127.0)
    return (w.view(*w.shape[:-1], -1, 32) * sc.unsqueeze(-1)).reshape(w.shape)


def _moe_shared_ref_f64(
    x: torch.Tensor,
    w13_f64: torch.Tensor,
    w2_f64: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    se_w13_f64: torch.Tensor | None = None,
    se_w2_f64: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    num_token_non_padded: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    m, h = x.shape
    e = w13_f64.shape[0]
    inter = w13_f64.shape[1] // 2
    xf = x.to(torch.float64)
    out = torch.zeros((m, h), dtype=torch.float64, device=x.device)

    ids_i64 = topk_ids.to(torch.int64)
    wts_f64 = topk_w.to(torch.float64)
    flat_ids = ids_i64.reshape(-1)
    flat_tok = torch.arange(m, device=x.device).unsqueeze(1).expand_as(ids_i64).reshape(-1)
    flat_w = wts_f64.reshape(-1)
    valid = (flat_ids >= 0) & (flat_ids < e)
    v_ids = flat_ids[valid]
    v_tok = flat_tok[valid]
    v_w = flat_w[valid]
    for eid in v_ids.unique().tolist():
        mask = v_ids == eid
        toks = v_tok[mask]
        ws = v_w[mask].unsqueeze(1)
        x_e = xf[toks]
        gu = x_e @ w13_f64[eid].t()
        act = F.silu(gu[:, :inter]) * gu[:, inter:]
        y_e = (act @ w2_f64[eid].t()) * ws
        out.index_add_(0, toks, y_e)

    if se_w13_f64 is not None and se_w2_f64 is not None:
        n_se = m
        if num_token_non_padded is not None:
            nv = int(num_token_non_padded.reshape(-1)[0].item())
            n_se = max(0, min(m, nv))
        if n_se > 0:
            ise = se_w13_f64.shape[0] // 2
            x_se = xf[:n_se]
            gu_se = x_se @ se_w13_f64.t()
            act_se = F.silu(gu_se[:, :ise]) * gu_se[:, ise:]
            y_se = act_se @ se_w2_f64.t()
            if shared_gate is not None:
                sg = shared_gate.reshape(-1)[:n_se].to(torch.float64).unsqueeze(1)
                y_se = y_se * sg
            out[:n_se] = out[:n_se] + y_se

    if bias is not None:
        bf = bias.to(torch.float64)
        if bias_scale is not None:
            bf = bf * bias_scale.reshape(-1).to(torch.float64).unsqueeze(1)
        out = out + bf
    return out


def _make_mxfp8_inputs(e: int, h: int, inter: int, i_se: int, seed: int, prequant: bool = False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w13 = (torch.randn((e, 2 * inter, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05).contiguous()
    w2 = (torch.randn((e, h, inter), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05).contiguous()
    se_w13 = (torch.randn((2 * i_se, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05).contiguous()
    se_w2 = (torch.randn((h, i_se), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05).contiguous()
    if not prequant:
        return (
            w13, None, w2, None, se_w13, None, se_w2, None,
            w13.to(torch.float64), w2.to(torch.float64), se_w13.to(torch.float64), se_w2.to(torch.float64),
        )
    w13_q = (torch.randn((e, 2 * inter, h), dtype=torch.float32, device="cuda", generator=g) * 1.5).clamp(-400, 400).to(torch.float8_e4m3fn).contiguous()
    sw13 = torch.randint(120, 126, (e, 2 * inter, h // 32), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    w2_q = (torch.randn((e, h, inter), dtype=torch.float32, device="cuda", generator=g) * 1.5).clamp(-400, 400).to(torch.float8_e4m3fn).contiguous()
    sw2 = torch.randint(120, 126, (e, h, inter // 32), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    se_w13_q = (torch.randn((2 * i_se, h), dtype=torch.float32, device="cuda", generator=g) * 1.5).clamp(-400, 400).to(torch.float8_e4m3fn).contiguous()
    se_sw13 = torch.randint(120, 126, (2 * i_se, h // 32), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    se_w2_q = (torch.randn((h, i_se), dtype=torch.float32, device="cuda", generator=g) * 1.5).clamp(-400, 400).to(torch.float8_e4m3fn).contiguous()
    se_sw2 = torch.randint(120, 126, (h, i_se // 32), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    return (
        w13_q, sw13, w2_q, sw2, se_w13_q, se_sw13, se_w2_q, se_sw2,
        _dequant_mxfp8_f64(w13_q, sw13), _dequant_mxfp8_f64(w2_q, sw2),
        _dequant_mxfp8_f64(se_w13_q, se_sw13), _dequant_mxfp8_f64(se_w2_q, se_sw2),
    )


def _make_mxfp4_inputs(e: int, h: int, inter: int, i_se: int, seed: int, scale_byte: int = 122):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w13 = torch.randint(0, 256, (e, 2 * inter, h // 2), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    sw13 = torch.full((e, 2 * inter, h // 32), scale_byte, dtype=torch.uint8, device="cuda").contiguous()
    w2 = torch.randint(0, 256, (e, h, inter // 2), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    sw2 = torch.full((e, h, inter // 32), scale_byte, dtype=torch.uint8, device="cuda").contiguous()
    se_w13 = torch.randint(0, 256, (2 * i_se, h // 2), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    se_sw13 = torch.full((2 * i_se, h // 32), scale_byte, dtype=torch.uint8, device="cuda").contiguous()
    se_w2 = torch.randint(0, 256, (h, i_se // 2), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    se_sw2 = torch.full((h, i_se // 32), scale_byte, dtype=torch.uint8, device="cuda").contiguous()
    return (
        w13, sw13, w2, sw2, se_w13, se_sw13, se_w2, se_sw2,
        _dequant_mxfp4_f64(w13, sw13), _dequant_mxfp4_f64(w2, sw2),
        _dequant_mxfp4_f64(se_w13, se_sw13), _dequant_mxfp4_f64(se_w2, se_sw2),
    )


def _make_routing(m: int, e: int, topk: int, seed: int, live: int | None = None):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn((m, e), dtype=torch.float32, device="cuda", generator=g)
    vals, ids = torch.topk(logits, topk, dim=-1)
    wts = torch.softmax(vals, dim=-1).to(torch.float32).contiguous()
    ids = ids.to(torch.int32).contiguous()
    if live is not None and live < m:
        ids[live:].fill_(-1)
        wts[live:].zero_()
    return ids, wts


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("i_se", [512, 1024])
@pytest.mark.parametrize("gate_mode", ["none", "fp32", "bf16", "gate_plus_bias"])
def test_qwen35_fp64_parity_formats_splits_and_epilogues(fmt: str, i_se: int, gate_mode: str):
    """Qwen3.5-35B-A3B (E=256, topk=8, H=2048, I=512) with S=1/2, MXFP8/MXFP4, gate & orthogonal bias."""
    _require_sm100()
    seed = _seed()
    e, topk, h, inter = 256, 8, 2048, 512
    if fmt == "mxfp8":
        w13, sw13, w2, sw2, se13, sse13, se2, sse2, w13f, w2f, se13f, se2f = _make_mxfp8_inputs(
            e, h, inter, i_se, seed + i_se, prequant=(gate_mode == "bf16")
        )
    else:
        w13, sw13, w2, sw2, se13, sse13, se2, sse2, w13f, w2f, se13f, se2f = _make_mxfp4_inputs(
            e, h, inter, i_se, seed + i_se
        )

    exp = fso.moe_shared.prepare_experts(
        w13, w2, format=fmt, sw13=sw13, sw2=sw2,
        shared_w13=se13, shared_w2=se2, shared_sw13=sse13, shared_sw2=sse2,
    )
    assert exp.shared_splits == i_se // inter

    for m in (1, 17, 65, 256, 2048):
        g = torch.Generator(device="cuda").manual_seed(seed + m * 31)
        x = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25).contiguous()
        ids, wts = _make_routing(m, e, topk, seed + m * 97)
        sg = None
        bias = None
        bscale = None
        if gate_mode == "fp32":
            sg = torch.randn((m,), dtype=torch.float32, device="cuda", generator=g).contiguous()
        elif gate_mode == "bf16":
            sg = torch.sigmoid(torch.randn((m, 1), dtype=torch.bfloat16, device="cuda", generator=g)).contiguous()
        elif gate_mode == "gate_plus_bias":
            sg = torch.sigmoid(torch.randn((m,), dtype=torch.float32, device="cuda", generator=g)).contiguous()
            bias = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2).contiguous()
            bscale = torch.randn((m,), dtype=torch.float32, device="cuda", generator=g).contiguous()

        y = fso.moe_shared.layer(x, exp, ids, wts, shared_gate=sg, bias=bias, bias_scale=bscale)
        ref = _moe_shared_ref_f64(x, w13f, w2f, ids, wts, se13f, se2f, sg, None, bias, bscale)
        cos, rel = _cos_and_rel_l2(y, ref)
        if fmt == "mxfp8":
            assert cos >= 0.9965 and rel <= 0.085, f"{fmt} S={exp.shared_splits} {gate_mode} M={m}: cos={cos:.6f} rel={rel:.6f}"
        else:
            assert cos >= 0.9900 and rel <= 0.15, f"{fmt} S={exp.shared_splits} {gate_mode} M={m}: cos={cos:.6f} rel={rel:.6f}"


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4"])
def test_odd_boundary_m_and_all_routing_paths(fmt: str):
    """Cover M in {0,1,2,7,17,64,65,128,129,255,256,512,1024,2048,4096} across all 5 routing kernels."""
    _require_sm100()
    seed = _seed() + 101
    e, topk, h, inter, i_se = 256, 8, 2048, 512, 512
    if fmt == "mxfp8":
        w13, sw13, w2, sw2, se13, sse13, se2, sse2, w13f, w2f, se13f, se2f = _make_mxfp8_inputs(e, h, inter, i_se, seed)
    else:
        w13, sw13, w2, sw2, se13, sse13, se2, sse2, w13f, w2f, se13f, se2f = _make_mxfp4_inputs(e, h, inter, i_se, seed)
    exp = fso.moe_shared.prepare_experts(
        w13, w2, format=fmt, sw13=sw13, sw2=sw2,
        shared_w13=se13, shared_w2=se2, shared_sw13=sse13, shared_sw2=sse2,
    )
    exp_routed = fso.moe.prepare_experts(w13, w2, format=fmt, sw13=sw13, sw2=sw2)
    se_as_e1 = fso.moe.prepare_experts(
        se13.unsqueeze(0), se2.unsqueeze(0), format=fmt,
        sw13=(sse13.unsqueeze(0) if sse13 is not None else None),
        sw2=(sse2.unsqueeze(0) if sse2 is not None else None),
    )

    for m in (0, 1, 2, 7, 17, 64, 65, 128, 129, 255, 256, 512, 1024, 2048, 4096):
        g = torch.Generator(device="cuda").manual_seed(seed + m * 13)
        x = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2).contiguous()
        if m == 0:
            ids = torch.empty((0, topk), dtype=torch.int32, device="cuda")
            wts = torch.empty((0, topk), dtype=torch.float32, device="cuda")
            sg = torch.empty((0,), dtype=torch.float32, device="cuda")
            y = fso.moe_shared.layer(x, exp, ids, wts, shared_gate=sg)
            assert y.shape == (0, h) and y.dtype == torch.bfloat16
            continue
        ids, wts = _make_routing(m, e, topk, seed + m * 29)
        sg = torch.sigmoid(torch.randn((m,), dtype=torch.float32, device="cuda", generator=g)).contiguous()
        y = fso.moe_shared.layer(x, exp, ids, wts, shared_gate=sg)
        y_routed = fso.moe.layer(x, exp_routed, ids, wts)
        y_se = fso.moe.layer(
            x, se_as_e1,
            torch.zeros((m, 1), dtype=torch.int32, device="cuda"),
            sg.view(m, 1).contiguous(),
        )
        y_unfused = y_routed + y_se
        cos_u, rel_u = _cos_and_rel_l2(y, y_unfused)
        assert cos_u >= 0.9998 and rel_u <= 0.015, f"{fmt} M={m} vs unfused: cos={cos_u:.6f} rel={rel_u:.6f}"
        if m <= 512 or m in (1024, 4096):
            ref = _moe_shared_ref_f64(x, w13f, w2f, ids, wts, se13f, se2f, sg)
            cos_f, _ = _cos_and_rel_l2(y, ref)
            cos_ru, _ = _cos_and_rel_l2(y_unfused, ref)
            assert cos_f >= cos_ru - 1e-3, f"{fmt} M={m} degraded vs unfused: fused={cos_f:.6f} unfused={cos_ru:.6f}"


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4"])
def test_padded_256_and_ep_all_neg1_live_tokens(fmt: str):
    """Verify padded 256/1 skip (nv in {0,1,7,64,256}) AND EP>=2 all--1 routed live tokens!"""
    _require_sm100()
    seed = _seed() + 202
    e, topk, h, inter, i_se = 256, 8, 2048, 512, 512
    if fmt == "mxfp8":
        w13, sw13, w2, sw2, se13, sse13, se2, sse2, w13f, w2f, se13f, se2f = _make_mxfp8_inputs(e, h, inter, i_se, seed)
        cos_min, rel_max = 0.9965, 0.085
    else:
        w13, sw13, w2, sw2, se13, sse13, se2, sse2, w13f, w2f, se13f, se2f = _make_mxfp4_inputs(e, h, inter, i_se, seed)
        cos_min, rel_max = 0.9900, 0.15
    exp = fso.moe_shared.prepare_experts(
        w13, w2, format=fmt, sw13=sw13, sw2=sw2,
        shared_w13=se13, shared_w2=se2, shared_sw13=sse13, shared_sw2=sse2,
    )

    m = 256
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25).contiguous()
    sg = torch.sigmoid(torch.randn((m,), dtype=torch.float32, device="cuda", generator=g)).contiguous()

    for nv in (0, 1, 7, 64, 256):
        ids, wts = _make_routing(m, e, topk, seed + nv, live=nv)
        nv_t = torch.tensor([nv], dtype=torch.int32, device="cuda")
        y = fso.moe_shared.layer(x, exp, ids, wts, shared_gate=sg, num_token_non_padded=nv_t)
        if nv < m:
            assert (y[nv:] == 0).all(), f"{fmt} padded rows t>={nv} must be exact 0.0"
        if nv > 0:
            ref = _moe_shared_ref_f64(x, w13f, w2f, ids, wts, se13f, se2f, sg, nv_t)
            cos, rel = _cos_and_rel_l2(y[:nv], ref[:nv])
            assert cos >= cos_min and rel <= rel_max, f"{fmt} padded nv={nv}: cos={cos:.6f} rel={rel:.6f}"

    for m_ep in (1, 32, 256):
        x_ep = (torch.randn((m_ep, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25).contiguous()
        ids_ep, wts_ep = _make_routing(m_ep, e, topk, seed + m_ep)
        ids_ep[::2].fill_(-1)
        wts_ep[::2].zero_()
        sg_ep = torch.sigmoid(torch.randn((m_ep,), dtype=torch.float32, device="cuda", generator=g)).contiguous()
        y_ep = fso.moe_shared.layer(x_ep, exp, ids_ep, wts_ep, shared_gate=sg_ep, num_token_non_padded=None)
        ref_ep = _moe_shared_ref_f64(x_ep, w13f, w2f, ids_ep, wts_ep, se13f, se2f, sg_ep, None)
        assert y_ep[::2].abs().max().item() > 1e-3, f"{fmt} EP all--1 live tokens wrongly zeroed at M={m_ep}!"
        cos, rel = _cos_and_rel_l2(y_ep[::2], ref_ep[::2])
        assert cos >= cos_min and rel <= rel_max, f"{fmt} EP all--1 live tokens M={m_ep}: cos={cos:.6f} rel={rel:.6f}"
        cos_all, rel_all = _cos_and_rel_l2(y_ep, ref_ep)
        assert cos_all >= cos_min and rel_all <= rel_max


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("with_shared", [False, True])
def test_external_int64_ids_do_not_wrap_on_graph_replay(fmt: str, with_shared: bool):
    """Out-of-range IDs have the effect of -1, including E, the first virtual shared expert."""
    _require_sm100()
    e, h, inter = 256, 1024, 128
    make = _make_mxfp4_inputs if fmt == "mxfp4" else _make_mxfp8_inputs
    w13, sw13, w2, sw2, se13, sse13, se2, sse2 = make(e, h, inter, inter, _seed())[:8]
    shared = dict(shared_w13=se13, shared_sw13=sse13, shared_w2=se2, shared_sw2=sse2) if with_shared else {}
    experts = fso.moe_shared.prepare_experts(w13, w2, format=fmt, sw13=sw13, sw2=sw2, **shared)
    limits = torch.iinfo(torch.int64)
    pattern = torch.tensor([
        [2**32 + 2, -(2**32) + 3, limits.min, limits.max, e, e + 1, -1, -2],
        [0, e - 1, 2, e, -1, 2**32, -(2**32), 2],  # Expert 2 contributes twice.
        [e - i for i in range(1, 9)],
    ], device="cuda", dtype=torch.int64)
    gen = torch.Generator(device="cuda").manual_seed(_seed() + 1)
    x = torch.randn((3, h), device="cuda", dtype=torch.bfloat16, generator=gen) * .2
    weights = torch.full_like(pattern, .125, dtype=torch.float32)
    ids = pattern.clone()

    def run(indices):
        return fso.moe_shared.layer(x, experts, indices, weights)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(ids)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = run(ids)
        for shift in (0, 1, 0):
            current = pattern.roll(shift, dims=0)
            ids.copy_(current)
            expected_ids = torch.where((current >= 0) & (current < e), current, -1).int()
            expected = run(expected_ids)
            # The all-padding token retains only the independently scheduled shared contribution.
            assert bool(expected[shift].count_nonzero()) == with_shared
            assert torch.equal(run(ids), expected)
            result.fill_(float("nan"))
            graph.replay()
            assert torch.equal(result, expected)
            assert torch.equal(ids, current)


def test_diverse_e_topk_duplicates_hot_expert_and_zero_shared():
    """Test E in {1, 8, 512}, topk in {1, 2, 4, 8}, duplicate IDs, 100% hot expert, and num_se=0."""
    _require_sm100()
    seed = _seed() + 303
    h, inter = 2048, 512

    for e, topk, m in ((1, 1, 17), (8, 2, 65), (8, 4, 17), (512, 8, 33)):
        w13, sw13, w2, sw2, se13, sse13, se2, sse2, w13f, w2f, se13f, se2f = _make_mxfp8_inputs(e, h, inter, inter, seed + e)
        exp = fso.moe_shared.prepare_experts(w13, w2, format="mxfp8", shared_w13=se13, shared_w2=se2)
        g = torch.Generator(device="cuda").manual_seed(seed + e + m)
        x = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2).contiguous()
        ids, wts = _make_routing(m, e, topk, seed + e + topk)
        if e == 8 and topk == 4:
            ids = torch.full((m, 4), 3, dtype=torch.int32, device="cuda")
            wts = torch.full((m, 4), 0.25, dtype=torch.float32, device="cuda")
        y = fso.moe_shared.layer(x, exp, ids, wts)
        ref = _moe_shared_ref_f64(x, w13f, w2f, ids, wts, se13f, se2f)
        cos, rel = _cos_and_rel_l2(y, ref)
        assert cos >= 0.9965 and rel <= 0.085, f"E={e} topk={topk} M={m}: cos={cos:.6f} rel={rel:.6f}"

    w13, _, w2, _, _, _, _, _, _, _, _, _ = _make_mxfp8_inputs(16, h, inter, inter, seed + 9)
    exp0 = fso.moe_shared.prepare_experts(w13, w2, format="mxfp8")
    assert exp0.shared_splits == 0
    x0 = torch.randn((17, h), dtype=torch.bfloat16, device="cuda") * 0.2
    ids0, wts0 = _make_routing(17, 16, 8, seed + 10)
    y0 = fso.moe_shared.layer(x0, exp0, ids0, wts0)
    exp_plain = fso.moe.prepare_experts(w13, w2, format="mxfp8")
    y_plain = fso.moe.layer(x0, exp_plain, ids0, wts0)
    assert torch.equal(y0, y_plain), "shared_splits=0 must delegate bit-identically to fso.moe.layer"


def test_ood_distributions_and_row_nan_isolation():
    """OOD: zeros, -0.0, tiny FP4 UE8M0 scales b=80, heavy-tail spikes, single-row NaN containment."""
    _require_sm100()
    seed = _seed() + 404
    e, topk, h, inter, i_se = 16, 8, 2048, 512, 512
    # Extreme sub-underflow FP4 scale b=80 (2^-47 -> 2^-141 < BF16 min_subnormal): must stay finite, no NaN/Inf
    w13_u, sw13_u, w2_u, sw2_u, se13_u, sse13_u, se2_u, sse2_u, _, _, _, _ = _make_mxfp4_inputs(
        e, h, inter, i_se, seed, scale_byte=80
    )
    exp4_u = fso.moe_shared.prepare_experts(
        w13_u, w2_u, format="mxfp4", sw13=sw13_u, sw2=sw2_u,
        shared_w13=se13_u, shared_w2=se2_u, shared_sw13=sse13_u, shared_sw2=sse2_u,
    )
    m = 32
    ids, wts = _make_routing(m, e, topk, seed)

    x_zero = torch.full((m, h), -0.0, dtype=torch.bfloat16, device="cuda")
    y_zero = fso.moe_shared.layer(x_zero, exp4_u, ids, wts)
    assert torch.isfinite(y_zero).all() and (y_zero == 0).all()

    x_tiny = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 1.0).contiguous()
    y_under = fso.moe_shared.layer(x_tiny, exp4_u, ids, wts)
    assert torch.isfinite(y_under).all()

    # Tiny non-underflowing FP4 scale b=96 (2^-31 -> 2^-93 well above BF16 normal 2^-126): exact FP64 parity
    w13, sw13, w2, sw2, se13, sse13, se2, sse2, w13f, w2f, se13f, se2f = _make_mxfp4_inputs(
        e, h, inter, i_se, seed, scale_byte=96
    )
    exp4 = fso.moe_shared.prepare_experts(
        w13, w2, format="mxfp4", sw13=sw13, sw2=sw2,
        shared_w13=se13, shared_w2=se2, shared_sw13=sse13, shared_sw2=sse2,
    )
    y_tiny = fso.moe_shared.layer(x_tiny, exp4, ids, wts)
    ref_tiny = _moe_shared_ref_f64(x_tiny, w13f, w2f, ids, wts, se13f, se2f)
    cos_t, rel_t = _cos_and_rel_l2(y_tiny, ref_tiny)
    assert cos_t >= 0.99 and rel_t <= 0.15, f"Tiny FP4 scale b=96 collapsed: cos={cos_t} rel={rel_t}"

    # Compensating tiny FC1 scale b1=80 + FC2 scale b2=221 (tests amax_floor=0.0 in FP4 SwiGLU for routed + SE)
    sw2_comp = torch.full_like(sw2_u, 221)
    sse2_comp = torch.full_like(sse2_u, 221)
    exp4_c = fso.moe_shared.prepare_experts(
        w13_u, w2_u, format="mxfp4", sw13=sw13_u, sw2=sw2_comp,
        shared_w13=se13_u, shared_w2=se2_u, shared_sw13=sse13_u, shared_sw2=sse2_comp,
    )
    y_comp = fso.moe_shared.layer(x_tiny, exp4_c, ids, wts)
    ref_comp = _moe_shared_ref_f64(
        x_tiny, _dequant_mxfp4_f64(w13_u, sw13_u), _dequant_mxfp4_f64(w2_u, sw2_comp),
        ids, wts, _dequant_mxfp4_f64(se13_u, sse13_u), _dequant_mxfp4_f64(se2_u, sse2_comp),
    )
    cos_c, rel_c = _cos_and_rel_l2(y_comp, ref_comp)
    assert cos_c >= 0.99 and rel_c <= 0.15, f"Compensated tiny FP4 scale b1=80/b2=221 collapsed: cos={cos_c} rel={rel_c}"

    w13_8, _, w2_8, _, se13_8, _, se2_8, _, w13f8, w2f8, se13f8, se2f8 = _make_mxfp8_inputs(e, h, inter, i_se, seed + 1)
    exp8 = fso.moe_shared.prepare_experts(w13_8, w2_8, format="mxfp8", shared_w13=se13_8, shared_w2=se2_8)
    x_spike = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    x_spike[3, 17] = 500.0
    x_spike[7, 1024] = -500.0
    y_spike = fso.moe_shared.layer(x_spike, exp8, ids, wts)
    ref_spike = _moe_shared_ref_f64(x_spike, w13f8, w2f8, ids, wts, se13f8, se2f8)
    cos_s, rel_s = _cos_and_rel_l2(y_spike, ref_spike)
    assert cos_s >= 0.995 and rel_s <= 0.10

    x_nan = x_spike.clone()
    x_nan[5, 0] = float("nan")
    y_nan = fso.moe_shared.layer(x_nan, exp8, ids, wts)
    other_rows = [i for i in range(m) if i != 5]
    assert torch.isfinite(y_nan[other_rows]).all(), "NaN in row 5 leaked to another token!"


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4"])
def test_cuda_graph_inplace_mutation_replay_and_transient_bytes(fmt: str):
    """Capture CUDA Graph, poison output with NaN, mutate ALL 7 inputs in-place (incl. nv: 1->129->0->7), verify parity!"""
    _require_sm100()
    seed = _seed() + 505
    e, topk, h, inter, i_se = 256, 8, 2048, 512, 512
    if fmt == "mxfp8":
        w13, sw13, w2, sw2, se13, sse13, se2, sse2, _, _, _, _ = _make_mxfp8_inputs(e, h, inter, i_se, seed)
    else:
        w13, sw13, w2, sw2, se13, sse13, se2, sse2, _, _, _, _ = _make_mxfp4_inputs(e, h, inter, i_se, seed)
    exp = fso.moe_shared.prepare_experts(
        w13, w2, format=fmt, sw13=sw13, sw2=sw2,
        shared_w13=se13, shared_w2=se2, shared_sw13=sse13, shared_sw2=sse2,
    )

    for m_mem in (1, 64, 256, 2048):
        x = (torch.randn((m_mem, h), dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
        ids, wts = _make_routing(m_mem, e, topk, seed + m_mem)
        sg = torch.sigmoid(torch.randn((m_mem,), dtype=torch.float32, device="cuda")).contiguous()
        _ = fso.moe_shared.layer(x, exp, ids, wts, shared_gate=sg)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        y_m = fso.moe_shared.layer(x, exp, ids, wts, shared_gate=sg)
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - base
        bound = fso.moe_shared.transient_bytes(exp, m_mem, topk)
        del y_m
        assert peak_delta <= bound, f"{fmt} M={m_mem}: peak_delta={peak_delta} > transient_bytes={bound}"

    for m_g, nv_seq in ((1, [1, 0, 1]), (64, [64, 7, 0, 64]), (256, [1, 129, 0, 7]), (2048, [2048, 17, 0, 513])):
        g_rng = torch.Generator(device="cuda").manual_seed(seed + m_g)
        x = (torch.randn((m_g, h), dtype=torch.bfloat16, device="cuda", generator=g_rng) * 0.2).contiguous()
        ids, wts = _make_routing(m_g, e, topk, seed + m_g, live=nv_seq[0])
        sg = torch.sigmoid(torch.randn((m_g,), dtype=torch.float32, device="cuda", generator=g_rng)).contiguous()
        nv_t = torch.tensor([nv_seq[0]], dtype=torch.int32, device="cuda")
        bias = (torch.randn((m_g, h), dtype=torch.bfloat16, device="cuda", generator=g_rng) * 0.1).contiguous()
        bscale = torch.randn((m_g,), dtype=torch.float32, device="cuda", generator=g_rng).contiguous()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = fso.moe_shared.layer(
                x, exp, ids, wts, shared_gate=sg, num_token_non_padded=nv_t, bias=bias, bias_scale=bscale
            )
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s):
            y_graph = fso.moe_shared.layer(
                x, exp, ids, wts, shared_gate=sg, num_token_non_padded=nv_t, bias=bias, bias_scale=bscale
            )
        torch.cuda.synchronize()

        for step_i, nv in enumerate(nv_seq):
            g_step = torch.Generator(device="cuda").manual_seed(seed + m_g * 100 + step_i * 7 + 1)
            x.copy_(torch.randn((m_g, h), dtype=torch.bfloat16, device="cuda", generator=g_step) * 0.25)
            new_ids, new_wts = _make_routing(m_g, e, topk, seed + m_g * 200 + step_i, live=nv)
            ids.copy_(new_ids)
            wts.copy_(new_wts)
            sg.copy_(torch.sigmoid(torch.randn((m_g,), dtype=torch.float32, device="cuda", generator=g_step)))
            nv_t.fill_(nv)
            bias.copy_(torch.randn((m_g, h), dtype=torch.bfloat16, device="cuda", generator=g_step) * 0.15)
            bscale.copy_(torch.randn((m_g,), dtype=torch.float32, device="cuda", generator=g_step))
            y_graph.fill_(float("nan"))
            with torch.cuda.stream(s):
                cg.replay()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            y_eager = fso.moe_shared.layer(
                x, exp, ids, wts, shared_gate=sg, num_token_non_padded=nv_t, bias=bias, bias_scale=bscale
            )
            assert torch.isfinite(y_graph).all(), f"{fmt} M={m_g} nv={nv}: non-finite graph output"
            cos, rel = _cos_and_rel_l2(y_graph, y_eager)
            assert cos >= 0.99999 and rel <= 1e-3, f"{fmt} M={m_g} nv={nv} graph vs eager: cos={cos:.7f} rel={rel:.6f}"


def test_torch_compile_fullgraph_and_tma_leak():
    """Verify torch.compile(fullgraph=True) tracing and 1,000-call zero device memory leak."""
    _require_sm100()
    seed = _seed() + 606
    e, topk, h, inter, i_se = 16, 8, 2048, 512, 512
    w13, _, w2, _, se13, _, se2, _, _, _, _, _ = _make_mxfp8_inputs(e, h, inter, i_se, seed)
    exp = fso.moe_shared.prepare_experts(w13, w2, format="mxfp8", shared_w13=se13, shared_w2=se2)

    m = 32
    x = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    ids, wts = _make_routing(m, e, topk, seed)
    sg = torch.sigmoid(torch.randn((m,), dtype=torch.float32, device="cuda")).contiguous()
    nv_t = torch.tensor([17], dtype=torch.int32, device="cuda")

    def fn(h_in, ids_in, wts_in, sg_in, nv_in):
        return fso.moe_shared.layer(h_in, exp, ids_in, wts_in, shared_gate=sg_in, num_token_non_padded=nv_in)

    y_eager = fn(x, ids, wts, sg, nv_t)
    compiled = torch.compile(fn, fullgraph=True)
    y_comp = compiled(x, ids, wts, sg, nv_t)
    cos, rel = _cos_and_rel_l2(y_comp, y_eager)
    assert cos >= 0.99999 and rel <= 1e-4, f"torch.compile mismatch: cos={cos} rel={rel}"

    for _ in range(10):
        _ = fn(x, ids, wts, sg, nv_t)
    torch.cuda.synchronize()
    free0, _ = torch.cuda.mem_get_info()
    for _ in range(1000):
        _ = fn(x, ids, wts, sg, nv_t)
    torch.cuda.synchronize()
    free1, _ = torch.cuda.mem_get_info()
    delta_mb = (free0 - free1) / (1024 * 1024)
    assert delta_mb <= 1.0, f"1,000-call driver free memory drop: {delta_mb:.2f} MiB"


def test_all_10_kernels_narrow_gather_and_env_overrides(monkeypatch):
    """Explicitly exercise narrow gather (8B-aligned), small non-PDL, cta, cluster8, PDL=OFF, and non-fused slot."""
    _require_sm100()
    from fish_scales_ops._core import config as _cfg_mod
    from fish_scales_ops._ops.moe import get_moe_backend
    from fish_scales_ops._ops.quant.base import QuantBase

    seed = _seed() + 707
    e, topk, h, inter, i_se = 256, 8, 2048, 512, 512
    w13, _, w2, _, se13, _, se2, _, w13f, w2f, se13f, se2f = _make_mxfp8_inputs(e, h, inter, i_se, seed)
    exp = fso.moe_shared.prepare_experts(w13, w2, format="mxfp8", shared_w13=se13, shared_w2=se2)

    # 1) Narrow 8B-aligned quant_gather_sm100 vs wide 16B-aligned in BOTH pair (M=17) and scatter (M=256) modes
    qb = QuantBase.for_device(w13.device, "test_narrow_gather")
    mb = get_moe_backend(w13.device)
    for m_n, nv in ((17, None), (256, 7), (256, None)):
        g_rng = torch.Generator(device="cuda").manual_seed(seed + m_n + (nv or 0))
        buf = torch.randn((m_n * h + 4,), dtype=torch.bfloat16, device="cuda", generator=g_rng) * 0.25
        x_narrow = buf[4:].view(m_n, h)
        assert x_narrow.is_contiguous() and (x_narrow.data_ptr() & 15) == 8
        x_wide = x_narrow.clone()
        assert (x_wide.data_ptr() & 15) == 0
        ids, _ = _make_routing(m_n, e, topk, seed + m_n, live=nv)
        if nv is None and m_n == 17:
            ids[0].fill_(-1)  # EP live token with all--1 routed ids
        nv_t = torch.tensor([nv], dtype=torch.int32, device="cuda") if nv is not None else None
        nb = max(1, (m_n * topk + 127 * min(e, m_n * topk)) // 128) + ((m_n + 127) // 128)
        r = 128 * (nb + 1)
        mm, blk0, sof, *_ = mb.build_routing_compact(ids, e, nb, True, False, None, (), None, (), False, num_se=1, n_valid=nv_t)
        hq_w = torch.zeros((1, r, h), dtype=torch.float8_e4m3fn, device="cuda")
        sh_w = torch.zeros((1, r * (h // 128)), dtype=torch.int32, device="cuda")
        hq_n = torch.zeros_like(hq_w)
        sh_n = torch.zeros_like(sh_w)
        qb.run_grouped_gather(x_wide, sof, topk, 1, r, True, hq_w, sh_w, "wide", blk0=blk0, masked_m=mm, se_expert0=e, num_se=1)
        qb.run_grouped_gather(x_narrow, sof, topk, 1, r, True, hq_n, sh_n, "narrow", blk0=blk0, masked_m=mm, se_expert0=e, num_se=1)
        assert torch.equal(hq_n.view(torch.uint8), hq_w.view(torch.uint8)), f"narrow vs wide hq mismatch M={m_n} nv={nv}"
        assert torch.equal(sh_n, sh_w), f"narrow vs wide sh mismatch M={m_n} nv={nv}"

    # 2) Forced routing paths (small non-PDL, cta, cluster8), PDL=OFF, and non-fused slot (FSO_MOE_SLOT_FUSED=0)
    combos = [
        ({"FSO_ROUTING_COMPACT_PATH": "small"}, 8),
        ({"FSO_ROUTING_COMPACT_PATH": "cta"}, 32),
        ({"FSO_ROUTING_COMPACT_PATH": "cluster8"}, 64),
        ({"FSO_DISABLE_PDL": "1"}, 17),
        ({"FSO_MOE_SLOT_FUSED": "0"}, 32),
        ({"FSO_GATHER_QUANT_ONCE": "0"}, 32),
        ({"FSO_GATHER_QUANT_ONCE": "1"}, 32),
    ]
    for env_map, m_c in combos:
        with monkeypatch.context() as mp:
            for k_e, v_e in env_map.items():
                mp.setenv(k_e, v_e)
            _cfg_mod._CFG = None
            try:
                g_c = torch.Generator(device="cuda").manual_seed(seed + m_c * 31)
                x_c = (torch.randn((m_c, h), dtype=torch.bfloat16, device="cuda", generator=g_c) * 0.2).contiguous()
                ids_c, wts_c = _make_routing(m_c, e, topk, seed + m_c)
                sg_c = torch.sigmoid(torch.randn((m_c,), dtype=torch.float32, device="cuda", generator=g_c)).contiguous()
                y_c = fso.moe_shared.layer(x_c, exp, ids_c, wts_c, shared_gate=sg_c)
                ref_c = _moe_shared_ref_f64(x_c, w13f, w2f, ids_c, wts_c, se13f, se2f, sg_c)
                cos_c, rel_c = _cos_and_rel_l2(y_c, ref_c)
                assert cos_c >= 0.9977 and rel_c <= 0.068, f"{env_map} M={m_c}: cos={cos_c:.6f} rel={rel_c:.6f}"
            finally:
                mp.undo()
                _cfg_mod._CFG = None
