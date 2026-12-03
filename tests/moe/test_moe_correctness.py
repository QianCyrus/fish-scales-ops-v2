"""Correctness, routing invariants, bit-determinism, CUDA-Graph, and 0.3.0 parity tests for MoE."""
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
from tests.utils.inputs import make_moe_inputs, make_moe_routing
from tests.utils.refs import ref_moe_layer, ref_moe_layer_dequantized
from tests.utils.subproc_030 import Fso030Session

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SENT_U8 = 0x7F
_SENT_I16 = 0x7FC1
_SENT_I32 = 0x5A5A5A5A


def _b_max(m: int, topk: int, g: int) -> int:
    rows = m * topk
    return max(1, (rows + 127 * min(g, rows)) // 128)


def _quantize_bsfp8_experts(w13_bf16: torch.Tensor, w2_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g, two_i, h = w13_bf16.shape
    inter = two_i // 2
    w13_q = torch.empty((g, two_i, h), dtype=torch.float8_e4m3fn, device=w13_bf16.device)
    sw13 = torch.empty((g, two_i // 128, h // 128), dtype=torch.float32, device=w13_bf16.device)
    w2_q = torch.empty((g, h, inter), dtype=torch.float8_e4m3fn, device=w13_bf16.device)
    sw2 = torch.empty((g, h // 128, inter // 128), dtype=torch.float32, device=w13_bf16.device)
    for e in range(g):
        w13_q[e], sw13[e] = fso.gemm.fp8.quantize_128x128_fp8(w13_bf16[e], use_ue8m0=False)
        w2_q[e], sw2[e] = fso.gemm.fp8.quantize_128x128_fp8(w2_bf16[e], use_ue8m0=False)
    return w13_q, sw13, w2_q, sw2


@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_moe_layer_formats_routing_and_determinism() -> None:
    """Verify fso.moe.prepare_experts/layer across formats, routing regimes, OOD, determinism, and alias refusal."""
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()

    assert fso.moe.supported("bsfp8")
    if sm == 9:
        assert not fso.moe.supported("mxfp8")
        w13_cpu = torch.zeros((4, 256, 128), dtype=torch.bfloat16, device=dev)
        w2_cpu = torch.zeros((4, 128, 128), dtype=torch.bfloat16, device=dev)
        with pytest.raises(NotImplementedError):
            fso.moe.prepare_experts(w13_cpu, w2_cpu, format="mxfp8")
    else:
        assert fso.moe.supported("mxfp8")

    # 1. End-to-end bsfp8 & mxfp8 across M=0..128, uniform/zipf/hot/duplicate/padded/all_skip, bias, int64 ids.
    e, h, inter, topk = 16, 256, 128, 4
    inp_w = make_moe_inputs(1, e, topk, h, inter, device=dev, seed=5100)
    w13_bs, sw13_bs, w2_bs, sw2_bs = _quantize_bsfp8_experts(inp_w.w13, inp_w.w2)
    ex_bs = fso.moe.prepare_experts(w13_bs, w2_bs, format="bsfp8", sw13=sw13_bs, sw2=sw2_bs)
    experts_list = [("bsfp8", ex_bs)]
    if sm in (10, 12):
        experts_list.append(("mxfp8", fso.moe.prepare_experts(inp_w.w13, inp_w.w2, format="mxfp8")))

    cases = (
        (0, "uniform", False, False, torch.int32),
        (1, "uniform", False, True, torch.int32),
        (8, "duplicate", True, True, torch.int64),
        (17, "zipf", False, False, torch.int32),
        (32, "hot", True, True, torch.int32),
        (64, "padded", True, False, torch.int64),
        (64, "all_skip", False, False, torch.int32),
        (128, "padded", False, True, torch.int32),
    )

    for fmt, experts in experts_list:
        for m, routing, ood, with_bias, id_dt in cases:
            inp = make_moe_inputs(
                m, e, topk, h, inter,
                device=dev,
                seed=5200 + m * 13 + len(routing),
                routing=routing,
                ood=ood,
                with_bias=with_bias,
                id_dtype=id_dt,
            )
            tb = fso.moe.transient_bytes(experts, m, topk)
            assert (tb == 0) if m == 0 else (tb > 0)

            y = fso.moe.layer(
                inp.hidden, experts, inp.topk_ids, inp.topk_w,
                bias=inp.bias, bias_scale=inp.bias_scale,
            )
            assert y.shape == (m, h) and y.dtype == torch.bfloat16
            if m == 0:
                continue

            if routing == "all_skip" and not with_bias:
                assert bool((y == 0).all().item()), f"{fmt} all_skip produced non-zero at M={m}"

            ref_dq = ref_moe_layer_dequantized(
                inp.hidden, experts, inp.topk_ids, inp.topk_w,
                bias=inp.bias, bias_scale=inp.bias_scale,
            )
            assert_close(y, ref_dq, dtype="mxfp8" if fmt == "mxfp8" else "bsfp8", min_cos=0.985, max_rel_l2=0.18,
                         msg=f"{fmt} dq ref m={m} routing={routing}")
            if not ood and routing != "all_skip":
                ref_bf = ref_moe_layer(
                    inp.hidden, inp_w.w13, inp_w.w2, inp.topk_ids, inp.topk_w,
                    bias=inp.bias, bias_scale=inp.bias_scale,
                )
                assert_close(y, ref_bf, dtype="mxfp8", min_cos=0.975, max_rel_l2=0.22,
                             msg=f"{fmt} bf16 ref m={m} routing={routing}")

        # 20-run bit-determinism on padded OOD routing.
        inp_det = make_moe_inputs(32, e, topk, h, inter, device=dev, seed=5999, routing="padded", ood=True, with_bias=True)
        y0 = fso.moe.layer(inp_det.hidden, experts, inp_det.topk_ids, inp_det.topk_w,
                           bias=inp_det.bias, bias_scale=inp_det.bias_scale)
        for _ in range(19):
            yi = fso.moe.layer(inp_det.hidden, experts, inp_det.topk_ids, inp_det.topk_w,
                               bias=inp_det.bias, bias_scale=inp_det.bias_scale)
            assert_bit_exact(yi, y0, msg=f"{fmt} 20-run determinism")

    # 2. K=4096 chunked path parity (> CB=2048).
    if sm in (10, 12):
        inp_k4k = make_moe_inputs(8, 8, 2, 4096, 128, device=dev, seed=5888, routing="hot")
        ex_k4k = fso.moe.prepare_experts(inp_k4k.w13, inp_k4k.w2, format="mxfp8")
        y_k4k = fso.moe.layer(inp_k4k.hidden, ex_k4k, inp_k4k.topk_ids, inp_k4k.topk_w)
        ref_k4k = ref_moe_layer_dequantized(inp_k4k.hidden, ex_k4k, inp_k4k.topk_ids, inp_k4k.topk_w)
        assert_close(y_k4k, ref_k4k, dtype="mxfp8", min_cos=0.99, max_rel_l2=0.14, msg="K=4096 hot expert")

    # 3. moe_combine(..., out=...) must refuse overlapping dn/out storage.
    m_ov, g_ov, topk_ov, h_ov = 16, 4, 2, 128
    m_cap_ov = 16
    buf = torch.randn((g_ov * m_cap_ov, h_ov), dtype=torch.bfloat16, device=dev)
    dn_ov = buf.view(g_ov, m_cap_ov, h_ov)
    out_alias = buf[:m_ov]
    sof_ov = torch.arange(m_ov * topk_ov, dtype=torch.int32, device=dev)
    wts_ov = torch.full((m_ov, topk_ov), 0.5, dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError, match="out must not alias dn"):
        fso.compat.moe_combine(dn_ov, sof_ov, wts_ov, out=out_alias)


@pytest.mark.sm100
@pytest.mark.sm120
def test_moe_masked_vs_compact_and_swiglu_blackwell() -> None:
    """Verify masked==compact bit-exactness, sentinel preservation, SwiGLU parity, and single-entry fused combine."""
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()
    ops = torch.ops.fish_scales_ops

    def _alloc_compact_scales(r: int, k: int, fill_val: int) -> torch.Tensor:
        shape = (1, r * (k // 128)) if sm == 10 else (1, k // 128, r)
        return torch.full(shape, fill_val, dtype=torch.int32, device=dev)

    for g, m, topk, h, inter in ((16, 8, 4, 2048, 512), (16, 64, 4, 2048, 512)):
        inp = make_moe_inputs(m, g, topk, h, inter, device=dev, seed=6100 + m, routing="padded")
        w13i, sw13i = fso.compat.quantize_moe_weights_1x32_fp8(inp.w13, w13_interleave=True)
        w2f, sw2 = fso.compat.quantize_moe_weights_1x32_fp8(inp.w2)

        m_cap = ((m + 3) // 4) * 4
        em = max(1, (m * topk + g - 1) // g)
        mag = min(m * topk, g)
        bm = _b_max(m, topk, g)
        r = 128 * (bm + 1)

        # Build deterministic masked & compact slots in identical stable rank order.
        flat = inp.topk_ids.reshape(-1).long()
        valid = (flat >= 0) & (flat < g)
        e_ext = torch.where(valid, flat, torch.full_like(flat, g))
        cnt_ext = torch.zeros(g + 1, dtype=torch.long, device=dev).scatter_add_(0, e_ext, torch.ones_like(e_ext))
        order = torch.sort(e_ext, stable=True).indices
        pos = torch.empty_like(order).scatter_(0, order, torch.arange(m * topk, device=dev))
        rank = pos - (torch.cumsum(cnt_ext, 0) - cnt_ext)[e_ext]
        cnt = cnt_ext[:g]
        blk0 = torch.zeros(g + 1, dtype=torch.long, device=dev)
        blk0[1:] = torch.cumsum((cnt + 127) // 128, 0)
        ec = e_ext.clamp(max=g - 1)
        neg = torch.full_like(flat, -1)
        slot_m = torch.where(valid, ec * m_cap + rank, neg).to(torch.int32)
        slot_c = torch.where(valid, blk0[ec] * 128 + rank, neg).to(torch.int32)
        masked_m = cnt.to(torch.int32)
        blk0_i32 = blk0.to(torch.int32)
        live = valid.nonzero().squeeze(1)

        aq_m, sa_m = fso.compat.quantize_1x32_grouped_gather_fp8(inp.hidden, slot_m, topk, g, m_cap)
        aq_c = torch.empty((r, h), dtype=torch.float8_e4m3fn, device=dev)
        aq_c.view(torch.uint8).fill_(_SENT_U8)
        sa_c = _alloc_compact_scales(r, h, _SENT_I32)
        fso.compat.quantize_1x32_grouped_gather_out_fp8(inp.hidden, slot_c, topk, 1, r, aq_c, sa_c)

        # Plain FC1 masked vs compact.
        gu_m = fso.compat.linear_mxfp8_grouped_masked(aq_m, w13i, sa_m, sw13i, masked_m, em, max_active_groups=mag)
        gu_c = torch.empty((r, 2 * inter), dtype=torch.bfloat16, device=dev)
        gu_c.view(torch.int16).fill_(_SENT_I16)
        fso.compat.linear_mxfp8_grouped_compact(
            aq_c, w13i, sa_c, sw13i, masked_m, blk0_i32, m_cap, em, mag, d=gu_c
        )
        sm_l, sc_l = slot_m.long()[live], slot_c.long()[live]
        assert_bit_exact(gu_c[sc_l], gu_m.view(-1, 2 * inter)[sm_l], msg=f"compact!=masked FC1 m={m}")
        dead_mask = torch.ones(r, dtype=torch.bool, device=dev)
        dead_mask[sc_l] = False
        assert bool((gu_c.view(torch.int16)[dead_mask] == _SENT_I16).all().item())

        # Fused SwiGLU FC1 vs plain + silu_grouped(pairwise=True) AND masked == compact.
        dq_ref, sd_ref = fso.compat.silu_chunk_mul_quantize_1x32_grouped_fp8(gu_m, slot_m, pairwise=True)
        dq_m, sd_m = fso.compat.linear_mxfp8_grouped_masked_swiglu(
            aq_m, w13i, sa_m, sw13i, masked_m, em, max_active_groups=mag
        )
        dq_c = torch.empty((r, inter), dtype=torch.float8_e4m3fn, device=dev)
        dq_c.view(torch.uint8).fill_(_SENT_U8)
        sd_c = _alloc_compact_scales(r, inter, _SENT_I32)
        fso.compat.linear_mxfp8_grouped_compact_swiglu(
            aq_c, w13i, sa_c, sw13i, masked_m, blk0_i32, m_cap, em, mag, dq=dq_c, sd=sd_c
        )
        if sm == 12:
            assert_bit_exact(dq_m.view(-1, inter)[sm_l], dq_ref.view(-1, inter)[sm_l], msg=f"swiglu!=plain+silu m={m}")
        assert_bit_exact(dq_c[sc_l], dq_m.view(-1, inter)[sm_l], msg=f"compact!=masked swiglu m={m}")
        assert bool((dq_c.view(torch.uint8)[dead_mask] == _SENT_U8).all().item())
        if sm == 12:
            assert bool((sd_c[0, :, dead_mask] == _SENT_I32).all().item())

        # Plain FC2 + moe_combine compact == masked (and on SM100, verify FP32-fused SwiGLU matches plain+silu via FC2).
        dn_m = fso.compat.linear_mxfp8_grouped_masked(dq_m, w2f, sd_m, sw2, masked_m, em, max_active_groups=mag)
        if sm == 10:
            dn_ref = fso.compat.linear_mxfp8_grouped_masked(dq_ref, w2f, sd_ref, sw2, masked_m, em, max_active_groups=mag)
            assert_close(
                dn_m.view(-1, h)[sm_l], dn_ref.view(-1, h)[sm_l],
                dtype="bf16", min_cos=0.999, max_rel_l2=0.03, msg=f"sm100 swiglu!=plain+silu FC2 m={m}",
            )
        dn_c = torch.empty((r, h), dtype=torch.bfloat16, device=dev)
        dn_c.view(torch.int16).fill_(_SENT_I16)
        fso.compat.linear_mxfp8_grouped_compact(
            dq_c, w2f, sd_c, sw2, masked_m, blk0_i32, m_cap, em, mag, d=dn_c
        )
        y_m = fso.compat.moe_combine(dn_m, slot_m, inp.topk_w)
        y_c = fso.compat.moe_combine(dn_c.unsqueeze(0), slot_c, inp.topk_w)
        assert_bit_exact(y_c, y_m, msg=f"compact!=masked FC2+combine m={m}")

    # Single-live-entry fused combine MUST be bit-identical to deterministic chain!
    inp1 = make_moe_inputs(64, 16, 4, 2048, 512, device=dev, seed=6666, routing="uniform")
    ids1 = inp1.topk_ids.clone()
    ids1[:, 1:] = -1
    w13_1, sw13_1 = fso.compat.quantize_moe_weights_1x32_fp8(inp1.w13, w13_interleave=True)
    w2_1, sw2_1 = fso.compat.quantize_moe_weights_1x32_fp8(inp1.w2)
    m_cap1 = 64
    mm1, rm1, sof1, _s1, _p1, ws1 = ops.moe_build_routing(ids1, 16, m_cap1, False, [], inp1.topk_w)
    aq1, sa1 = fso.compat.quantize_1x32_grouped_gather_fp8(inp1.hidden, sof1, 4, 16, m_cap1)
    dq1, sd1 = fso.compat.linear_mxfp8_grouped_masked_swiglu(aq1, w13_1, sa1, sw13_1, mm1, 16)
    dn1 = fso.compat.linear_mxfp8_grouped_masked(dq1, w2_1, sd1, sw2_1, mm1, 16)
    y_det1 = fso.compat.moe_combine(dn1, sof1, inp1.topk_w)
    y_f1 = torch.zeros((64, 2048), dtype=torch.bfloat16, device=dev)
    if sm == 12:
        fso.compat.linear_mxfp8_grouped_masked_combine(dq1, w2_1, sd1, sw2_1, mm1, rm1, ws1, y_f1, 16)
        assert_bit_exact(y_f1, y_det1, msg="single-live-entry fused combine != deterministic chain")
    else:
        with pytest.raises(NotImplementedError, match="sm_120"):
            fso.compat.linear_mxfp8_grouped_masked_combine(dq1, w2_1, sd1, sw2_1, mm1, rm1, ws1, y_f1, 16)


@pytest.mark.sm120
def test_moe_block_overlap_sm120() -> None:
    """Verify moe_block_mxfp8_sm120 overlap_shared=False vs True parity with/without shared expert."""
    dev = torch.device("cuda:0")
    g_cnt, m, topk, h, inter = 16, 32, 4, 256, 128
    inp = make_moe_inputs(m, g_cnt, topk, h, inter, device=dev, seed=6701)
    ex = fso.moe.prepare_experts(inp.w13, inp.w2, format="mxfp8")
    gen = torch.Generator(device="cpu").manual_seed(6702)
    rw = (torch.randn((g_cnt + 1, h), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16).to(dev)
    sw13_raw = (torch.randn((2 * inter, h), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16).to(dev)
    sw2_raw = (torch.randn((h, inter), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16).to(dev)
    dw13 = fso.dense.prepare_weight(sw13_raw, format="mxfp8")
    dw2 = fso.dense.prepare_weight(sw2_raw, format="mxfp8")

    y_seq = fso.compat.moe_block_mxfp8_sm120(
        inp.hidden, rw, ex.w13, ex.sw13, ex.w2, ex.sw2,
        topk=topk,
        shared_w13_fp8=dw13.weight, shared_sw13=dw13.scale,
        shared_w2_fp8=dw2.weight, shared_sw2=dw2.scale,
        shared_gate_in_router=True,
        w13_interleaved=ex.w13_interleaved,
        overlap_shared=False,
    )
    y_ov = fso.compat.moe_block_mxfp8_sm120(
        inp.hidden, rw, ex.w13, ex.sw13, ex.w2, ex.sw2,
        topk=topk,
        shared_w13_fp8=dw13.weight, shared_sw13=dw13.scale,
        shared_w2_fp8=dw2.weight, shared_sw2=dw2.scale,
        shared_gate_in_router=True,
        w13_interleaved=ex.w13_interleaved,
        overlap_shared=True,
    )
    assert_bit_exact(y_seq, y_ov, msg="moe_block_mxfp8_sm120 overlap_shared=True != False")


@pytest.mark.sm100
def test_moe_slot_fc1_fc2_overlap_refusal_sm100() -> None:
    """Verify SM100 fused FC1+FC2 compact slot kernel refuses dn overlapping a or dq."""
    dev = torch.device("cuda:0")
    ops = torch.ops.fish_scales_ops
    g, m, topk, h, inter = 8, 8, 2, 256, 128
    inp = make_moe_inputs(m, g, topk, h, inter, device=dev, seed=6801)
    ex = fso.moe.prepare_experts(inp.w13, inp.w2, format="mxfp8")
    nb = _b_max(m, topk, g)
    r = 128 * (nb + 1)
    mm, blk0, sof, ste, _ps, _ptrs, _rm, _ws, sched, _tiles = ops.moe_build_routing_compact(
        inp.topk_ids, g, nb, True, False, None, [], None, [], False
    )
    aq, sa = fso.compat.quantize_1x32_grouped_gather_fp8(inp.hidden, sof, topk, 1, r)
    dq = torch.empty((r, inter), dtype=torch.float8_e4m3fn, device=dev)
    sd = torch.empty((1, r * (inter // 128)), dtype=torch.int32, device=dev)
    arena = torch.empty(r * h * 2, dtype=torch.uint8, device=dev)
    a_ov = arena[: r * h].view(torch.float8_e4m3fn).view(r, h)
    a_ov.copy_(aq.view(r, h))
    dn_ov = arena[: r * h * 2].view(torch.bfloat16).view(r, h)
    with pytest.raises(RuntimeError, match="overlap"):
        ops.linear_mxfp8_grouped_compact_fc1_fc2(
            a_ov, ex.w13, sa, ex.sw13, ex.w2, ex.sw2, mm, blk0,
            8, 2, min(m * topk, g), ste, sched, dq, sd, dn_ov,
        )


@pytest.mark.sm100
def test_moe_fused_fc1_fc2_sched_reuse_sm100() -> None:
    """SM100 regression (Confirmed Bug #4): repeated calls & in-process graph OOD replay reusing slot_sched."""
    dev = torch.device("cuda:0")
    ops = torch.ops.fish_scales_ops

    # Cover BOTH slot mode (m_cap <= 64, barriers in sched[2:2+G]) and list mode (m_cap > 64, sched[2+2*G:]).
    for mode_name, g_cnt, m, topk, h, inter, use_tiles in (
        ("slot", 64, 16, 8, 2048, 512, False),
        ("list", 16, 65, 4, 512, 256, True),
    ):
        gen = torch.Generator(device="cpu").manual_seed(88001 + m * 17 + g_cnt)
        w13 = (torch.randn((g_cnt, 2 * inter, h), generator=gen, dtype=torch.float32) * 0.03).to(torch.bfloat16).to(dev)
        w2 = (torch.randn((g_cnt, h, inter), generator=gen, dtype=torch.float32) * 0.03).to(torch.bfloat16).to(dev)
        ex = fso.moe.prepare_experts(w13, w2, format="mxfp8")
        del w13, w2

        hidden1 = (torch.randn((m, h), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(dev)
        hidden2 = (torch.randn((m, h), generator=gen, dtype=torch.float32) * 6.0 - 2.0).to(torch.bfloat16).to(dev)
        ids = torch.stack([torch.randperm(g_cnt, generator=gen)[:topk] for _ in range(m)]).to(torch.int32).to(dev)
        wts = torch.softmax(torch.randn((m, topk), generator=gen, dtype=torch.float32), dim=-1).to(dev)

        pairs = m * topk
        nb = _b_max(m, topk, g_cnt)
        r_rows = 128 * (nb + 1)
        m_cap = ((m + 3) // 4) * 4
        em = max(1, (pairs + g_cnt - 1) // g_cnt)
        mag = min(pairs, g_cnt)

        mm, blk0, sof, ste, _ps, _ptrs, _rm, _ws, sched, tiles = ops.moe_build_routing_compact(
            ids, g_cnt, nb, True, False, None, [], None, [], use_tiles
        )
        tiles_arg = tiles if use_tiles else None
        sched_fresh = sched.clone()

        a1_q, sa1 = fso.compat.quantize_1x32_grouped_gather_fp8(hidden1, sof, topk, 1, r_rows)
        a2_q, sa2 = fso.compat.quantize_1x32_grouped_gather_fp8(hidden2, sof, topk, 1, r_rows)
        a1_2d = a1_q.view(r_rows, h)
        a2_2d = a2_q.view(r_rows, h)

        dq = torch.empty((r_rows, inter), dtype=torch.float8_e4m3fn, device=dev)
        sd = torch.empty((1, r_rows * (inter // 128)), dtype=torch.int32, device=dev)
        dn1 = torch.empty((r_rows, h), dtype=torch.bfloat16, device=dev)
        dn2 = torch.empty((r_rows, h), dtype=torch.bfloat16, device=dev)

        # Exact reference for hidden2 using fresh zeroed slot_sched.
        dq_ref = torch.empty_like(dq)
        sd_ref = torch.empty_like(sd)
        dn_ref = torch.empty_like(dn2)
        ops.linear_mxfp8_grouped_compact_fc1_fc2(
            a2_2d, ex.w13, sa2, ex.sw13, ex.w2, ex.sw2,
            mm, blk0, m_cap, em, mag, ste, sched_fresh, dq_ref, sd_ref, dn_ref, tiles_arg,
        )
        torch.cuda.synchronize(dev)
        y_ref2 = ops.moe_combine(dn_ref.unsqueeze(0), sof, wts, None, None, None)

        # Call 1 on hidden1: verify counter head [0:2], FC1-done barrier counter bits reset to 0,
        # and read-only metadata in slot_sched preserved bit-for-bit against sched_fresh.
        sched_init_cpu = sched.cpu().clone()
        ops.linear_mxfp8_grouped_compact_fc1_fc2(
            a1_2d, ex.w13, sa1, ex.sw13, ex.w2, ex.sw2,
            mm, blk0, m_cap, em, mag, ste, sched, dq, sd, dn1, tiles_arg,
        )
        torch.cuda.synchronize(dev)
        sched_cpu = sched.cpu()
        num_active_blks = int(blk0[g_cnt].item())
        assert sched_cpu[:2].tolist() == [0, 0], f"{mode_name}: sched[0:2]={sched_cpu[:2].tolist()} != [0, 0]"
        if use_tiles:
            active_end = 2 + 2 * g_cnt + num_active_blks
            barrier_slice = sched_cpu[2 + 2 * g_cnt : active_end] & 0xFFFFF
        else:
            active_end = 2 + 2 * g_cnt
            barrier_slice = sched_cpu[2 : 2 + g_cnt]
        assert int((barrier_slice != 0).sum().item()) == 0, (
            f"{mode_name}: {int((barrier_slice != 0).sum().item())} un-reset FC1 barrier words in slot_sched"
        )
        assert_bit_exact(
            sched_cpu[:active_end],
            sched_init_cpu[:active_end],
            msg=f"{mode_name}: slot_sched not cleanly restored after call 1",
        )

        # 10 repeated alternating calls reusing the SAME slot_sched, dq, sd buffers.
        for trial in range(10):
            ops.linear_mxfp8_grouped_compact_fc1_fc2(
                a1_2d, ex.w13, sa1, ex.sw13, ex.w2, ex.sw2,
                mm, blk0, m_cap, em, mag, ste, sched, dq, sd, dn1, tiles_arg,
            )
            ops.linear_mxfp8_grouped_compact_fc1_fc2(
                a2_2d, ex.w13, sa2, ex.sw13, ex.w2, ex.sw2,
                mm, blk0, m_cap, em, mag, ste, sched, dq, sd, dn2, tiles_arg,
            )
            torch.cuda.synchronize(dev)
            y_reused = ops.moe_combine(dn2.unsqueeze(0), sof, wts, None, None, None)
            assert_bit_exact(y_reused, y_ref2, msg=f"{mode_name} reused-sched trial {trial}")

        # CUDA Graph capture & OOD in-place mutation replay reusing the SAME slot_sched.
        a_buf = a1_2d.clone()
        sa_buf = sa1.clone()
        dn_cg = torch.empty((r_rows, h), dtype=torch.bfloat16, device=dev)
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s):
                ops.linear_mxfp8_grouped_compact_fc1_fc2(
                    a_buf, ex.w13, sa_buf, ex.sw13, ex.w2, ex.sw2,
                    mm, blk0, m_cap, em, mag, ste, sched, dq, sd, dn_cg, tiles_arg,
                )
            cg.replay()
            s.synchronize()
            pre_y = ops.moe_combine(dn_cg.unsqueeze(0), sof, wts, None, None, None).clone()

            a_buf.copy_(a2_2d)
            sa_buf.copy_(sa2)
            for _ in range(3):
                cg.replay()
            s.synchronize()
            post_y = ops.moe_combine(dn_cg.unsqueeze(0), sof, wts, None, None, None)
        torch.cuda.current_stream(dev).wait_stream(s)

        assert not torch.equal(pre_y.view(torch.uint16), post_y.view(torch.uint16)), (
            f"{mode_name}: fused fc1_fc2 graph output stale after OOD mutation"
        )
        assert_bit_exact(post_y, y_ref2, msg=f"{mode_name} fused fc1_fc2 graph OOD replay != fresh ref")
        sched_post_cpu = sched.cpu()
        barrier_post = (
            (sched_post_cpu[2 + 2 * g_cnt : active_end] & 0xFFFFF)
            if use_tiles
            else sched_post_cpu[2 : 2 + g_cnt]
        )
        assert int((barrier_post != 0).sum().item()) == 0, f"{mode_name}: non-zero barriers after graph replay"
        assert_bit_exact(sched_post_cpu, sched_init_cpu, msg=f"{mode_name}: slot_sched not restored after graph replay")


@pytest.mark.sm90
def test_moe_sm90_sorted_and_contiguous() -> None:
    """Verify SM90 moe_build_sorted, moe_combine_sorted, linear_fp8_grouped_contiguous(_swapab), and MXFP8 refusal."""
    dev = torch.device("cuda:0")
    ops = torch.ops.fish_scales_ops
    g, m, topk, h, inter = 16, 32, 4, 256, 128
    inp = make_moe_inputs(m, g, topk, h, inter, device=dev, seed=6901, routing="padded")
    w13_q, sw13, w2_q, sw2 = _quantize_bsfp8_experts(inp.w13, inp.w2)

    se, fts, npad = ops.moe_build_sorted(inp.topk_ids, g, 64)
    p_max = int(se.numel())
    assert int(npad.item()) <= p_max and int(npad.item()) % 64 == 0

    hq, sh = fso.gemm.fp8.quantize_1x128_sorted_gather_sm90(inp.hidden, fts, p_max, topk)
    gu = fso.gemm.fp8.linear_fp8_grouped_contiguous(hq, w13_q, sh, sw13, se, 64, max(1, m * topk // g))
    dq, sd = fso.gemm.fp8.silu_chunk_mul_quantize_1x128_sorted_sm90(gu, fts)
    dn_std = fso.gemm.fp8.linear_fp8_grouped_contiguous(dq, w2_q, sd, sw2, se, 64, max(1, m * topk // g))
    y_std = ops.moe_combine_sorted(dn_std, fts, inp.topk_w)

    ex = fso.moe.prepare_experts(w13_q, w2_q, format="bsfp8", sw13=sw13, sw2=sw2)
    y_layer = fso.moe.layer(inp.hidden, ex, inp.topk_ids, inp.topk_w)
    assert_close(y_std, y_layer, dtype="bsfp8", min_cos=0.999, max_rel_l2=0.04, msg="SM90 sorted vs moe.layer")

    with pytest.raises(NotImplementedError):
        fso.compat.quantize_moe_weights_1x32_fp8(inp.w13)


@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_moe_direct_cudagraph_and_routing_mutation() -> None:
    """Capture fso.moe.layer on VERY FIRST call across decode (M=32) & prefill (M=257), OOD + all-(-1) replay, and 2-GPU isolation."""
    sm = arch_utils.current_sm_major()
    fmt = "bsfp8" if sm == 9 else "mxfp8"
    code = f"""
import sys, torch
import fish_scales_ops as fso
assert 'cutlass' not in sys.modules, 'cutlass leaked at import'
dev = torch.device('cuda:0')
g = torch.Generator(device=dev).manual_seed(42)
G, topk, H, I = 16, 4, 256, 128
w13 = (torch.randn(G, 2 * I, H, device=dev, generator=g) * 0.05).to(torch.bfloat16)
w2 = (torch.randn(G, H, I, device=dev, generator=g) * 0.05).to(torch.bfloat16)
if {fmt!r} == 'bsfp8':
    w13_q = torch.empty((G, 2 * I, H), dtype=torch.float8_e4m3fn, device=dev)
    sw13 = torch.empty((G, 2 * I // 128, H // 128), dtype=torch.float32, device=dev)
    w2_q = torch.empty((G, H, I), dtype=torch.float8_e4m3fn, device=dev)
    sw2 = torch.empty((G, H // 128, I // 128), dtype=torch.float32, device=dev)
    for e in range(G):
        w13_q[e], sw13[e] = fso.gemm.fp8.quantize_128x128_fp8(w13[e], use_ue8m0=False)
        w2_q[e], sw2[e] = fso.gemm.fp8.quantize_128x128_fp8(w2[e], use_ue8m0=False)
    experts = fso.moe.prepare_experts(w13_q, w2_q, format='bsfp8', sw13=sw13, sw2=sw2)
else:
    experts = fso.moe.prepare_experts(w13, w2, format='mxfp8')

last_hidden = None
last_ids = None
last_wts = None

for M in (32, 257):
    hidden = torch.randn(M, H, device=dev, dtype=torch.bfloat16, generator=g)
    ids = torch.rand(M, G, device=dev, generator=g).topk(topk, dim=1).indices.to(torch.int32)
    wts = torch.softmax(torch.rand(M, topk, device=dev, generator=g), dim=1).float().contiguous()

    cg = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        with torch.cuda.graph(cg, stream=s):
            y_cap = fso.moe.layer(hidden, experts, ids, wts)
    torch.cuda.current_stream(dev).wait_stream(s)

    cg.replay()
    torch.cuda.synchronize()
    assert 'cutlass' not in sys.modules, 'cutlass leaked during graph capture/replay'
    y_ref1 = fso.moe.layer(hidden, experts, ids, wts)
    assert torch.equal(y_cap, y_ref1), f'first-call capture moe.layer mismatch at M={{M}}'
    pre_y = y_cap.clone()

    # Mutation 1: OOD hidden + partial -1 routing rewrite + new weights.
    ids_new = torch.rand(M, G, device=dev, generator=g).topk(topk, dim=1).indices.to(torch.int32)
    ids_new[M // 2:] = -1
    ids.copy_(ids_new)
    hidden.copy_((torch.randn_like(hidden) * 15.0 + 4.0).to(torch.bfloat16))
    wts.copy_(torch.softmax(torch.rand(M, topk, device=dev, generator=g), dim=1).float())
    cg.replay()
    torch.cuda.synchronize()
    y_ref2 = fso.moe.layer(hidden, experts, ids_new, wts)
    assert not torch.equal(pre_y, y_cap), f'stale moe.layer replay at M={{M}}'
    assert torch.equal(y_cap, y_ref2), f'replayed moe.layer mismatch after OOD routing rewrite at M={{M}}'
    assert bool((y_cap[M // 2:] == 0).all().item()), f'replayed all-skip tail not zero at M={{M}}'

    last_hidden = hidden.clone()
    last_ids = ids_new.clone()
    last_wts = wts.clone()

    # Mutation 2: ALL -1 experts in-place replay must produce exact zeros everywhere!
    ids.fill_(-1)
    cg.replay()
    torch.cuda.synchronize()
    assert bool((y_cap == 0).all().item()), f'replayed all-(-1) experts not exact zero at M={{M}}'
    del cg, y_cap, pre_y, y_ref1, y_ref2

if torch.cuda.device_count() >= 2:
    if {fmt!r} == 'bsfp8':
        ex1 = fso.moe.prepare_experts(w13_q.to('cuda:1'), w2_q.to('cuda:1'), format='bsfp8', sw13=sw13.to('cuda:1'), sw2=sw2.to('cuda:1'))
    else:
        ex1 = fso.moe.prepare_experts(w13.to('cuda:1'), w2.to('cuda:1'), format='mxfp8')
    y0 = fso.moe.layer(last_hidden, experts, last_ids, last_wts)
    y1 = fso.moe.layer(last_hidden.to('cuda:1'), ex1, last_ids.to('cuda:1'), last_wts.to('cuda:1'))
    assert y0.device.index == 0 and y1.device.index == 1
    assert torch.equal(y0.cpu(), y1.cpu()), '2-GPU isolation mismatch'
print('DIRECT_MOE_CUDAGRAPH_OK')
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'python'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, f"Child failed:\n{proc.stdout}\n{proc.stderr}"
    assert "DIRECT_MOE_CUDAGRAPH_OK" in proc.stdout


def _ref030_moe_case(fso_030, payload):
    dev = torch.device("cuda:0")
    out: dict[str, object] = {}

    # 1. Topk router parity.
    logits = payload["logits"].to(dev)
    ids_t, w_t, sg_t = fso_030.compat.moe_topk_from_logits(logits, payload["topk"], renormalize=True)
    out["topk_ids"] = ids_t.cpu()
    out["topk_w"] = w_t.cpu()
    assert sg_t.numel() == 0

    wide = payload["wide"].to(dev)
    n_valid = payload["n_valid"].to(dev)
    emap = payload["emap"].to(dev)
    ids_f, w_f, sg_f = fso_030.compat.moe_topk_from_logits(
        wide, payload["topk"], renormalize=True, with_shared_gate=True,
        num_token_non_padded=n_valid, expert_map=emap,
    )
    out["topk_full_ids"] = ids_f.cpu()
    out["topk_full_w"] = w_f.cpu()
    out["topk_full_sg"] = sg_f.cpu()

    # 2. Routing masked & compact + combine.
    ids_r = payload["ids_r"].to(dev)
    wts_r = payload["wts_r"].to(dev)
    g_cnt = int(payload["g_cnt"])
    m_cap = int(payload["m_cap"])
    rout_m = torch.ops.fish_scales_ops.moe_build_routing(ids_r, g_cnt, m_cap, True, [], wts_r)
    out["rout_mm"] = rout_m[0].cpu()
    out["rout_ste"] = rout_m[3].cpu()

    if "nb_max" in payload:
        nb_max = int(payload["nb_max"])
        rout_c = fso_030.compat.moe_build_routing_compact(
            ids_r, g_cnt, nb_max, with_slots=True, with_row_map=True, topk_w=wts_r, with_tiles=True
        )
        out["rout_c_mm"] = rout_c[0].cpu()
        out["rout_c_blk0"] = rout_c[1].cpu()
        out["rout_c_tiles"] = rout_c[9].cpu()

    dn_c = payload["dn_c"].to(dev)
    slot_det = payload["slot_det"].to(dev)
    wts_c = payload["wts_c"].to(dev)
    bias_c = payload["bias_c"].to(dev)
    bscale_c = payload["bscale_c"].to(dev)
    out["comb_bias"] = fso_030.compat.moe_combine(dn_c, slot_det, wts_c, bias=bias_c, bias_scale=bscale_c).cpu()

    # 3. Full fso.moe.layer.
    fmt = payload["fmt"]
    if fmt == "bsfp8":
        ex = fso_030.moe.prepare_experts(
            payload["w13"].to(dev), payload["w2"].to(dev), format="bsfp8",
            sw13=payload["sw13"].to(dev), sw2=payload["sw2"].to(dev),
        )
    else:
        ex = fso_030.moe.prepare_experts(payload["w13"].to(dev), payload["w2"].to(dev), format="mxfp8")
    out["layer_y"] = fso_030.moe.layer(
        payload["hidden_l"].to(dev), ex, payload["ids_l"].to(dev), payload["wts_l"].to(dev),
        bias=payload["bias_l"].to(dev), bias_scale=payload["bscale_l"].to(dev),
    ).cpu()
    return out


@pytest.mark.ref_030
@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_moe_parity_030(fso_030_session: Fso030Session) -> None:
    """Compare MoE routing, combine, and full layer against 0.3.0 in an isolated worker."""
    use_excl = fso_030_session.exclusive_mode
    dev = torch.device("cpu") if use_excl else torch.device("cuda:0")
    sm = arch_utils.current_sm_major()
    g = torch.Generator(device="cpu").manual_seed(7777)

    m_t, e_t, topk = 33, 256, 8
    logits = (torch.randn((m_t, e_t), generator=g, dtype=torch.float32) * 2.5).to(torch.bfloat16)
    wide = torch.cat([
        (torch.randn((m_t, e_t), generator=g, dtype=torch.float32) * 2.5).to(torch.bfloat16),
        (torch.randn((m_t, 1), generator=g, dtype=torch.float32) * 2.0).to(torch.bfloat16),
    ], dim=1)
    n_valid = torch.tensor([16], dtype=torch.int32)
    emap = torch.full((e_t + 1,), -1, dtype=torch.int32)
    emap[: e_t // 2] = torch.arange(e_t // 2, dtype=torch.int32)
    emap[e_t] = e_t // 2

    m_r, g_cnt = 64, 128
    m_cap = 64
    ids_r, wts_r = make_moe_routing(m_r, g_cnt, topk, device="cpu", seed=7788, routing="padded")

    m_c, g_c, topk_c, h_c, mc_c = 32, 16, 4, 1024, 32
    ids_c, wts_c = make_moe_routing(m_c, g_c, topk_c, device="cpu", seed=7799, routing="padded")
    slot_det = torch.full((m_c * topk_c,), -1, dtype=torch.int32)
    cnts = [0] * g_c
    for fi, eid in enumerate(ids_c.reshape(-1).tolist()):
        if 0 <= eid < g_c and cnts[eid] < mc_c:
            slot_det[fi] = eid * mc_c + cnts[eid]
            cnts[eid] += 1
    dn_c = torch.randn((g_c, mc_c, h_c), generator=g, dtype=torch.float32).to(torch.bfloat16)
    bias_c = torch.randn((m_c, h_c), generator=g, dtype=torch.float32).to(torch.bfloat16)
    bscale_c = torch.sigmoid(torch.randn((m_c,), generator=g, dtype=torch.float32))

    # Full layer weights (bsfp8 on SM90, mxfp8 on SM100/SM120).
    inp_l = make_moe_inputs(64, 32, 8, 2048, 512, device="cpu", seed=7811, routing="padded", with_bias=True)
    payload: dict[str, object] = {
        "topk": topk,
        "logits": logits,
        "wide": wide,
        "n_valid": n_valid,
        "emap": emap,
        "ids_r": ids_r,
        "wts_r": wts_r,
        "g_cnt": g_cnt,
        "m_cap": m_cap,
        "dn_c": dn_c,
        "slot_det": slot_det,
        "wts_c": wts_c,
        "bias_c": bias_c,
        "bscale_c": bscale_c,
        "hidden_l": inp_l.hidden,
        "ids_l": inp_l.topk_ids,
        "wts_l": inp_l.topk_w,
        "bias_l": inp_l.bias,
        "bscale_l": inp_l.bias_scale,
    }
    if sm in (10, 12):
        payload["nb_max"] = _b_max(m_r, topk, g_cnt)
        payload["fmt"] = "mxfp8"
        payload["w13"] = inp_l.w13
        payload["w2"] = inp_l.w2
    else:
        w13_bs, sw13_bs, w2_bs, sw2_bs = _quantize_bsfp8_experts(inp_l.w13.to(dev), inp_l.w2.to(dev))
        payload["fmt"] = "bsfp8"
        payload["w13"] = w13_bs.cpu()
        payload["sw13"] = sw13_bs.cpu()
        payload["w2"] = w2_bs.cpu()
        payload["sw2"] = sw2_bs.cpu()

    ref = fso_030_session.run(_ref030_moe_case, payload)
    if use_excl:
        v2 = fso_030_session.run_v2(_ref030_moe_case, payload)
    else:
        v2 = _ref030_moe_case(fso, payload)

    assert_bit_exact(v2["topk_ids"], ref["topk_ids"], msg="topk ids vs 0.3.0")
    assert_close(v2["topk_w"], ref["topk_w"], dtype="fp32", rtol=1e-5, atol=1e-6, msg="topk w vs 0.3.0")
    assert_bit_exact(v2["topk_full_ids"], ref["topk_full_ids"], msg="topk full ids vs 0.3.0")
    assert_close(v2["topk_full_w"], ref["topk_full_w"], dtype="fp32", rtol=1e-5, atol=1e-6)
    assert_close(v2["topk_full_sg"], ref["topk_full_sg"], dtype="fp32", rtol=1e-5, atol=1e-6)
    assert_bit_exact(v2["rout_mm"], ref["rout_mm"], msg="routing masked_m vs 0.3.0")
    assert_bit_exact(v2["rout_ste"], ref["rout_ste"], msg="routing slot_to_expert vs 0.3.0")

    if sm in (10, 12):
        assert_bit_exact(v2["rout_c_mm"], ref["rout_c_mm"], msg="compact masked_m vs 0.3.0")
        assert_bit_exact(v2["rout_c_blk0"], ref["rout_c_blk0"], msg="compact blk0 vs 0.3.0")
        assert_bit_exact(v2["rout_c_tiles"], ref["rout_c_tiles"], msg="compact slot_tiles vs 0.3.0")

    assert_bit_exact(v2["comb_bias"], ref["comb_bias"], msg="moe_combine vs 0.3.0")
    assert_close(v2["layer_y"], ref["layer_y"], dtype="mxfp8", min_cos=0.9998, max_rel_l2=0.02, msg="moe.layer vs 0.3.0")
