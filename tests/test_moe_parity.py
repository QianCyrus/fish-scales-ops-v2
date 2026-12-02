#!/usr/bin/env python3
"""Phase 4 verification: MoE glue & grouped MXFP8 GEMM parity vs 0.3.0,
bit-exact invariants (compact==masked, fused SwiGLU==plain+silu, single-entry combine),
direct first-call CUDA-graph capture, determinism, 2-GPU isolation, and perf benchmark.

Usage:
  PYTHONPATH=python python tests/test_moe_parity.py \
      --ref-python /home/aniya/fso-030-kit/python
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import torch


SENT_U8 = 0x7F      # float8_e4m3fn NaN
SENT_I16 = 0x7FC1   # bf16 NaN
SENT_I32 = 0x5A5A5A5A


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float((af @ bf) / (af.norm() * bf.norm() + 1e-30))


def _max_rel(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    scale = max(float(bf.abs().max()), 1e-9)
    return float((af - bf).abs().max()) / scale


def _b_max(m: int, topk: int, g: int) -> int:
    rows = m * topk
    return max(1, (rows + 127 * min(g, rows)) // 128)


def _make_ids(kind: str, m: int, g: int, topk: int, gen: torch.Generator, dev: torch.device) -> torch.Tensor:
    if kind == "ep":
        ids = torch.rand(m, 2 * g, device=dev, generator=gen).topk(topk, dim=1).indices.to(torch.int32)
        return torch.where(ids >= g, torch.full_like(ids, -1), ids).contiguous()
    r = torch.rand(m, g, device=dev, generator=gen)
    if kind == "hot":
        r[:, g // 3] = 2.0
    ids = r.topk(topk, dim=1).indices.to(torch.int32)
    if kind == "padded":
        ids[::5, 0] = -1
        ids[::7, 1] = g
        if m >= 4:
            ids[3 * m // 4:] = g
    elif kind == "single_live":
        ids[:, 1:] = -1
    return ids.contiguous()


def _check_routing_masked(ids: torch.Tensor, g: int, m_cap: int, topk: int, out) -> None:
    masked_m, row_map, sof, ste, _ps, _wslot = out
    flat = ids.reshape(-1).long()
    keep = (flat >= 0) & (flat < g)
    cnt = torch.bincount(flat[keep], minlength=g).to(torch.int32)
    assert torch.equal(masked_m, cnt), "masked_m mismatch"
    s = sof.long()
    assert torch.equal(s < 0, ~keep), "slot_of_flat skip pattern mismatch"
    sv = s[keep]
    if sv.numel():
        assert torch.equal(sv // m_cap, flat[keep]), "slot expert mismatch"
        assert not bool((sv % m_cap >= cnt[flat[keep]].long()).any()), "slot rank out of bounds"
        assert torch.unique(sv).numel() == sv.numel(), "duplicate slot"
        src = torch.arange(ids.shape[0], device=ids.device, dtype=torch.int32).repeat_interleave(topk)[keep]
        assert torch.equal(row_map.long()[sv].to(torch.int32), src), "row_map mismatch"
    if ste.numel():
        active = torch.nonzero(cnt > 0).flatten().to(torch.int32)
        ref = torch.full((g,), -1, dtype=torch.int32, device=ids.device)
        ref[:active.numel()] = active
        assert torch.equal(ste, ref), "slot_to_expert mismatch"


def _check_routing_compact(ids: torch.Tensor, g: int, nb_max: int, out, topk_w, ps_pairs, bases, strides) -> None:
    masked_m, blk0, sof, ste, ps, ptrs, row_map, wslot, sched, tiles = out
    m, topk = ids.shape
    flat = ids.reshape(-1).long()
    keep = (flat >= 0) & (flat < g)
    cnt = torch.bincount(flat[keep], minlength=g)
    nb = (cnt + 127) // 128
    blk0_ref = torch.zeros(g + 1, dtype=torch.long, device=ids.device)
    blk0_ref[1:] = torch.cumsum(nb, 0)
    assert torch.equal(masked_m.long(), cnt), "compact masked_m mismatch"
    assert torch.equal(blk0.long(), blk0_ref), "compact blk0 mismatch"
    assert int(blk0_ref[g]) <= nb_max, f"blk0[G]={int(blk0_ref[g])} > nb_max={nb_max}"
    s = sof.long()
    assert torch.equal(s[~keep], torch.full_like(s[~keep], -1)), "compact skipped pairs not -1"
    rows = s[keep]
    e = flat[keep]
    lo = blk0_ref[e] * 128
    if rows.numel():
        assert bool(((rows >= lo) & (rows < lo + cnt[e])).all()), "compact row out of range"
        assert torch.unique(rows).numel() == rows.numel(), "compact duplicate row"
    pidx = torch.nonzero(keep).reshape(-1)
    if row_map.numel():
        assert row_map.numel() == nb_max * 128
        assert torch.equal(row_map.long()[rows], pidx // topk), "compact row_map mismatch"
    if wslot.numel():
        assert wslot.numel() == nb_max * 128
        assert torch.equal(wslot[rows], topk_w.reshape(-1)[pidx]), "compact weight_of_slot mismatch"
    if ste.numel():
        active = torch.nonzero(cnt > 0).reshape(-1)
        ref = torch.full((g,), -1, dtype=torch.long, device=ids.device)
        ref[:active.numel()] = active
        assert torch.equal(ste.long(), ref), "compact slot_to_expert mismatch"
        assert sched.dtype == torch.int32 and sched.numel() == 2 and bool((sched == 0).all()), "compact slot_sched mismatch"
    if ps.numel():
        ps_ref = torch.stack([torch.stack([cnt, torch.full_like(cnt, n), torch.full_like(cnt, k)], dim=1) for n, k in ps_pairs])
        assert torch.equal(ps.long(), ps_ref), "compact problem_shapes mismatch"
    if ptrs.numel():
        b = blk0_ref[:g]
        ptr_ref = []
        for p in range(len(ps_pairs)):
            ar, sb, dr = strides[3 * p: 3 * p + 3]
            ba, bs, bd = (bases[3 * p + j].data_ptr() for j in range(3))
            ptr_ref.append(torch.stack([ba + b * 128 * ar, bs + b * sb, bd + b * 128 * dr]))
        assert torch.equal(ptrs, torch.stack(ptr_ref)), "compact ptr_arrays mismatch"
    if tiles.numel():
        pairs = m * topk
        cap = max(1, (pairs + 63 * min(g, pairs)) // 64)
        ent = []
        for x, c in enumerate(cnt.tolist()):
            for k in range((c + 63) // 64):
                ent.append((2 * int(blk0_ref[x]) + k) | (x << 14) | ((min(64, c - 64 * k) - 1) << 24))
        ref_t = torch.full((cap + 1,), -1, dtype=torch.int32)
        ref_t[:len(ent)] = torch.tensor(ent, dtype=torch.int32)
        ref_t[cap] = len(ent)
        assert torch.equal(tiles.cpu(), ref_t), "compact slot_tiles mismatch"


def _run_suite_and_save(out_path: str, bench: bool = False) -> None:
    import fish_scales_ops as fso

    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    res: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------
    # 1. moe_topk_from_logits (bf16/fp16/fp32, renorm T/F, shared_gate,
    #    num_token_non_padded, expert_map, E up to 1024)
    # ------------------------------------------------------------------
    for m, e, topk in ((1, 256, 8), (17, 128, 4), (33, 1024, 8), (64, 256, 8)):
        g = torch.Generator(device=dev).manual_seed(1000 + m * 31 + e)
        for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)):
            logits = (torch.randn(m, e, device=dev, generator=g, dtype=torch.float32) * 2.5).to(dt)
            for renorm in (True, False):
                ids, w, sg = fso.compat.moe_topk_from_logits(logits, topk, renormalize=renorm)
                assert sg.numel() == 0
                res[f"topk_{m}_{e}_{topk}_{dt_name}_r{int(renorm)}_ids"] = ids.cpu()
                res[f"topk_{m}_{e}_{topk}_{dt_name}_r{int(renorm)}_w"] = w.cpu()
        extra = (torch.randn(m, 1, device=dev, generator=g) * 2.0).to(torch.bfloat16)
        wide = torch.cat([(torch.randn(m, e, device=dev, generator=g) * 2.5).to(torch.bfloat16), extra], dim=1)
        n_valid = torch.tensor([max(1, m // 2)], device=dev, dtype=torch.int32)
        emap = torch.full((e + 1,), -1, device=dev, dtype=torch.int32)
        emap[:e // 2] = torch.arange(e // 2, device=dev, dtype=torch.int32)
        emap[e] = e // 2
        ids_m, w_m, sg_m = fso.compat.moe_topk_from_logits(
            wide, topk, renormalize=True, with_shared_gate=True,
            num_token_non_padded=n_valid, expert_map=emap,
        )
        res[f"topk_full_{m}_{e}_ids"] = ids_m.cpu()
        res[f"topk_full_{m}_{e}_w"] = w_m.cpu()
        res[f"topk_full_{m}_{e}_sg"] = sg_m.cpu()

    # ------------------------------------------------------------------
    # 2. moe_build_routing (single + multi-CTA), moe_build_routing_compact
    #    (small + cta, all 10 outputs), moe_build_sorted, moe_combine(_sorted)
    # ------------------------------------------------------------------
    for m, g_cnt, topk, kind in (
        (1, 128, 8, "uniform"),
        (16, 256, 8, "padded"),
        (64, 128, 8, "ep"),
        (64, 128, 8, "hot"),
        (1024, 128, 8, "padded"),   # >= 4096 pairs -> multi-CTA
        (1024, 128, 8, "ep"),
    ):
        gen = torch.Generator(device=dev).manual_seed(2000 + m * 17 + g_cnt)
        ids = _make_ids(kind, m, g_cnt, topk, gen, dev)
        wts = torch.softmax(torch.rand(m, topk, device=dev, generator=gen), dim=1).float().contiguous()
        m_cap = ((m + 3) // 4) * 4

        out_r = ops.moe_build_routing(ids, g_cnt, m_cap, True, [], wts)
        _check_routing_masked(ids, g_cnt, m_cap, topk, out_r)
        res[f"rout_m_{m}_{g_cnt}_{kind}_mm"] = out_r[0].cpu()
        res[f"rout_m_{m}_{g_cnt}_{kind}_ste"] = out_r[3].cpu()

        nb_max = _b_max(m, topk, g_cnt)
        ps_pairs = [(1024, 2048), (2048, 512)]
        strides = [2048, 128 * 2048 // 32, 1024, 512, 128 * 512 // 32, 4096]
        bases = [torch.empty(16 + j, dtype=torch.uint8, device=dev) for j in range(6)]
        out_c = fso.compat.moe_build_routing_compact(
            ids, g_cnt, nb_max, with_slots=True, with_row_map=True, topk_w=wts,
            problem_shapes_for=ps_pairs, ptr_bases=bases, ptr_strides=strides, with_tiles=True,
        )
        _check_routing_compact(ids, g_cnt, nb_max, out_c, wts, ps_pairs, bases, strides)
        # Also exercise small decode compact kernel (no ptrs/tiles)
        if m * topk <= 128 and g_cnt <= 256:
            out_cs = fso.compat.moe_build_routing_compact(
                ids, g_cnt, nb_max, with_slots=True, with_row_map=True, topk_w=wts,
                problem_shapes_for=ps_pairs,
            )
            _check_routing_compact(ids, g_cnt, nb_max, out_cs, wts, ps_pairs, None, None)
        res[f"rout_c_{m}_{g_cnt}_{kind}_mm"] = out_c[0].cpu()
        res[f"rout_c_{m}_{g_cnt}_{kind}_blk0"] = out_c[1].cpu()
        res[f"rout_c_{m}_{g_cnt}_{kind}_tiles"] = out_c[9].cpu()

    # moe_build_sorted + moe_combine_sorted
    gen_s = torch.Generator(device=dev).manual_seed(3333)
    ids_s = _make_ids("padded", 64, 64, 4, gen_s, dev)
    wts_s = torch.softmax(torch.rand(64, 4, device=dev, generator=gen_s), dim=1).float().contiguous()
    seids, fts, npad = fso.compat.moe_build_sorted(ids_s, 64, 64)
    p_max = seids.numel()
    dn_s = torch.randn(p_max, 512, device=dev, dtype=torch.bfloat16, generator=gen_s)
    # Zero out rows so comparison against masked only checks slot placement
    y_comb_s = fso.compat.moe_combine_sorted(dn_s, fts, wts_s)
    assert y_comb_s.shape == (64, 512) and y_comb_s.dtype == torch.bfloat16
    assert int(npad.item()) <= p_max and int(npad.item()) % 64 == 0
    # Verify tokens whose every entry was skipped produce exact 0
    all_skip = ((ids_s < 0) | (ids_s >= 64)).all(dim=1)
    if bool(all_skip.any()):
        assert bool((y_comb_s[all_skip] == 0).all())

    # moe_combine (with & without bias, bias_scale, out=, 3D & 2D compact)
    gen_c = torch.Generator(device=dev).manual_seed(4444)
    M_c, G_c, topk_c, H_c = 32, 16, 4, 2048
    m_cap_c = 32
    ids_c = _make_ids("padded", M_c, G_c, topk_c, gen_c, dev)
    wts_c = torch.softmax(torch.rand(M_c, topk_c, device=dev, generator=gen_c), dim=1).float().contiguous()
    # Deterministic flat slot_of_flat (same slots on both v2 and ref!)
    slot_det = torch.full((M_c * topk_c,), -1, dtype=torch.int32, device=dev)
    cnts = [0] * G_c
    flat_ids = ids_c.reshape(-1).cpu().tolist()
    for fi, e in enumerate(flat_ids):
        if 0 <= e < G_c and cnts[e] < m_cap_c:
            slot_det[fi] = e * m_cap_c + cnts[e]
            cnts[e] += 1
    dn_c = torch.randn(G_c, m_cap_c, H_c, device=dev, dtype=torch.bfloat16, generator=gen_c)
    bias_c = torch.randn(M_c, H_c, device=dev, dtype=torch.bfloat16, generator=gen_c)
    bscale_c = torch.rand(M_c, device=dev, dtype=torch.float32, generator=gen_c)
    res["comb_plain"] = fso.compat.moe_combine(dn_c, slot_det, wts_c).cpu()
    res["comb_bias"] = fso.compat.moe_combine(dn_c, slot_det, wts_c, bias=bias_c).cpu()
    out_buf = torch.empty((M_c, H_c), dtype=torch.bfloat16, device=dev)
    res["comb_bscale"] = fso.compat.moe_combine(
        dn_c, slot_det, wts_c, bias=bias_c, bias_scale=bscale_c, out=out_buf
    ).cpu()
    assert torch.equal(out_buf.cpu(), res["comb_bscale"])

    # ------------------------------------------------------------------
    # 3. All 6 Grouped MXFP8 GEMMs (decode & prefill, masked & compact,
    #    plain / SwiGLU / combine, sentinel & bit-exact invariants)
    # ------------------------------------------------------------------
    for fam_name, G, M, topk, H, I in (
        ("dec_m1", 16, 1, 4, 2048, 512),
        ("dec_m8", 16, 8, 4, 2048, 512),
        ("pre_m64", 16, 64, 4, 2048, 512),
        ("pre_m128_i768", 16, 128, 4, 2048, 768),
    ):
        gen = torch.Generator(device=dev).manual_seed(5000 + M * 13 + I)
        hidden = torch.randn(M, H, device=dev, dtype=torch.bfloat16, generator=gen)
        ids = _make_ids("padded", M, G, topk, gen, dev)
        wts = torch.softmax(torch.rand(M, topk, device=dev, generator=gen), dim=1).float().contiguous()
        w13 = (torch.randn(G, 2 * I, H, device=dev, generator=gen) * 0.02).to(torch.bfloat16)
        w2 = (torch.randn(G, H, I, device=dev, generator=gen) * 0.02).to(torch.bfloat16)
        w13i, sw13i = fso.compat.quantize_moe_weights_1x32_fp8(w13, w13_interleave=True)
        w2f, sw2 = fso.compat.quantize_moe_weights_1x32_fp8(w2)

        m_cap = ((M + 3) // 4) * 4
        em = max(1, (M * topk + G - 1) // G)
        mag = min(M * topk, G)
        bm = _b_max(M, topk, G)
        R = 128 * (bm + 1)

        # Deterministic routing in torch so masked & compact share exact rank order
        flat = ids.reshape(-1).long()
        valid = (flat >= 0) & (flat < G)
        e_ext = torch.where(valid, flat, torch.full_like(flat, G))
        cnt_ext = torch.zeros(G + 1, dtype=torch.long, device=dev).scatter_add_(0, e_ext, torch.ones_like(e_ext))
        order = torch.sort(e_ext, stable=True).indices
        pos = torch.empty_like(order).scatter_(0, order, torch.arange(M * topk, device=dev))
        rank = pos - (torch.cumsum(cnt_ext, 0) - cnt_ext)[e_ext]
        cnt = cnt_ext[:G]
        blk0 = torch.zeros(G + 1, dtype=torch.long, device=dev)
        blk0[1:] = torch.cumsum((cnt + 127) // 128, 0)
        ec = e_ext.clamp(max=G - 1)
        neg = torch.full_like(flat, -1)
        slot_m = torch.where(valid, ec * m_cap + rank, neg).to(torch.int32)
        slot_c = torch.where(valid, blk0[ec] * 128 + rank, neg).to(torch.int32)
        masked_m = cnt.to(torch.int32)
        blk0_i32 = blk0.to(torch.int32)

        live = valid.nonzero().squeeze(1)
        tok_idx = (torch.arange(M * topk, device=dev) // topk).to(torch.int32)
        rm_m = torch.full((G * m_cap,), -1, dtype=torch.int32, device=dev)
        ws_m = torch.zeros((G * m_cap,), dtype=torch.float32, device=dev)
        rm_c = torch.full((bm * 128,), -1, dtype=torch.int32, device=dev)
        ws_c = torch.zeros((bm * 128,), dtype=torch.float32, device=dev)
        if live.numel():
            rm_m[slot_m.long()[live]] = tok_idx[live]
            ws_m[slot_m.long()[live]] = wts.reshape(-1)[live]
            rm_c[slot_c.long()[live]] = tok_idx[live]
            ws_c[slot_c.long()[live]] = wts.reshape(-1)[live]

        # Gather quantize masked + compact (compact padding filled with FP8 NaN!)
        aq_m, sa_m = fso.compat.quantize_1x32_grouped_gather_fp8(hidden, slot_m, topk, G, m_cap)
        aq_c = torch.empty((R, H), dtype=torch.float8_e4m3fn, device=dev)
        aq_c.view(torch.uint8).fill_(SENT_U8)
        sa_c = torch.full((1, H // 128, R), SENT_I32, dtype=torch.int32, device=dev)
        fso.compat.quantize_1x32_grouped_gather_out_fp8(hidden, slot_c, topk, 1, R, aq_c, sa_c)

        # (a) Plain FC1 masked vs compact (bit-exact on live rows, sentinel untouched)
        gu_m = fso.compat.linear_mxfp8_grouped_masked(aq_m, w13i, sa_m, sw13i, masked_m, em, max_active_groups=mag)
        gu_c = torch.empty((R, 2 * I), dtype=torch.bfloat16, device=dev)
        gu_c.view(torch.int16).fill_(SENT_I16)
        fso.compat.linear_mxfp8_grouped_compact(
            aq_c, w13i, sa_c, sw13i, masked_m, blk0_i32, m_cap, em, mag, d=gu_c
        )
        if live.numel():
            sm_l, sc_l = slot_m.long()[live], slot_c.long()[live]
            assert torch.equal(gu_c[sc_l], gu_m.view(-1, 2 * I)[sm_l]), f"{fam_name}: compact FC1 != masked FC1"
            dead_mask = torch.ones(R, dtype=torch.bool, device=dev)
            dead_mask[sc_l] = False
            assert bool((gu_c.view(torch.int16)[dead_mask] == SENT_I16).all()), f"{fam_name}: compact FC1 touched padding"

        # (b) Fused SwiGLU FC1: bit-exact vs plain + silu_grouped(pairwise=True) AND compact == masked!
        dq_ref, sd_ref = fso.compat.silu_chunk_mul_quantize_1x32_grouped_fp8(gu_m, slot_m, pairwise=True)
        dq_m, sd_m = fso.compat.linear_mxfp8_grouped_masked_swiglu(
            aq_m, w13i, sa_m, sw13i, masked_m, em, max_active_groups=mag
        )
        dq_c = torch.empty((R, I), dtype=torch.float8_e4m3fn, device=dev)
        dq_c.view(torch.uint8).fill_(SENT_U8)
        sd_c = torch.full((1, I // 128, R), SENT_I32, dtype=torch.int32, device=dev)
        fso.compat.linear_mxfp8_grouped_compact_swiglu(
            aq_c, w13i, sa_c, sw13i, masked_m, blk0_i32, m_cap, em, mag, dq=dq_c, sd=sd_c
        )
        if live.numel():
            sm_l, sc_l = slot_m.long()[live], slot_c.long()[live]
            assert torch.equal(dq_m.view(-1, I)[sm_l].view(torch.uint8), dq_ref.view(-1, I)[sm_l].view(torch.uint8)), \
                f"{fam_name}: masked SwiGLU fp8 != plain+silu"
            sd_m_rows = sd_m.permute(0, 2, 1).reshape(-1, I // 128)[sm_l]
            sd_ref_rows = sd_ref.permute(0, 2, 1).reshape(-1, I // 128)[sm_l]
            assert torch.equal(sd_m_rows, sd_ref_rows), f"{fam_name}: masked SwiGLU scales != plain+silu"
            assert torch.equal(dq_c[sc_l].view(torch.uint8), dq_m.view(-1, I)[sm_l].view(torch.uint8)), \
                f"{fam_name}: compact SwiGLU fp8 != masked SwiGLU"
            sd_c_rows = sd_c.permute(0, 2, 1).reshape(-1, I // 128)[sc_l]
            assert torch.equal(sd_c_rows, sd_m_rows), f"{fam_name}: compact SwiGLU scales != masked SwiGLU"
            dead_mask = torch.ones(R, dtype=torch.bool, device=dev)
            dead_mask[sc_l] = False
            assert bool((dq_c.view(torch.uint8)[dead_mask] == SENT_U8).all()), f"{fam_name}: compact SwiGLU dq touched padding"
            assert bool((sd_c[0, :, dead_mask] == SENT_I32).all()), f"{fam_name}: compact SwiGLU sd touched padding"

        # (c) Plain FC2 + moe_combine vs fused combine (masked & compact)
        dn_m = fso.compat.linear_mxfp8_grouped_masked(dq_m, w2f, sd_m, sw2, masked_m, em, max_active_groups=mag)
        dn_c = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
        dn_c.view(torch.int16).fill_(SENT_I16)
        fso.compat.linear_mxfp8_grouped_compact(
            dq_c, w2f, sd_c, sw2, masked_m, blk0_i32, m_cap, em, mag, d=dn_c
        )
        y_det_m = fso.compat.moe_combine(dn_m, slot_m, wts)
        y_det_c = fso.compat.moe_combine(dn_c.unsqueeze(0), slot_c, wts)
        assert torch.equal(y_det_m, y_det_c), f"{fam_name}: compact FC2+combine != masked FC2+combine"

        out_fm = torch.zeros((M, H), dtype=torch.bfloat16, device=dev)
        fso.compat.linear_mxfp8_grouped_masked_combine(
            dq_m, w2f, sd_m, sw2, masked_m, rm_m, ws_m, out_fm, em, max_active_groups=mag
        )
        out_fc = torch.zeros((M, H), dtype=torch.bfloat16, device=dev)
        fso.compat.linear_mxfp8_grouped_compact_combine(
            dq_c, w2f, sd_c, sw2, masked_m, blk0_i32, rm_c, ws_c, m_cap, em, mag, out=out_fc
        )
        assert _cos(out_fm, y_det_m) > 0.9998, f"{fam_name}: masked fused combine low cos"
        assert _cos(out_fc, y_det_m) > 0.9998, f"{fam_name}: compact fused combine low cos"

        res[f"gemm_{fam_name}_det"] = y_det_m.cpu()
        res[f"gemm_{fam_name}_fcomb"] = out_fc.cpu()

    # Single-live-entry fused combine MUST be bit-identical to deterministic chain!
    gen_1 = torch.Generator(device=dev).manual_seed(6666)
    G1, M1, topk1, H1, I1 = 16, 64, 4, 2048, 512
    hid1 = torch.randn(M1, H1, device=dev, dtype=torch.bfloat16, generator=gen_1)
    ids1 = _make_ids("single_live", M1, G1, topk1, gen_1, dev)
    wts1 = torch.rand(M1, topk1, device=dev, dtype=torch.float32, generator=gen_1).contiguous()
    w13_1 = (torch.randn(G1, 2 * I1, H1, device=dev, generator=gen_1) * 0.02).to(torch.bfloat16)
    w2_1 = (torch.randn(G1, H1, I1, device=dev, generator=gen_1) * 0.02).to(torch.bfloat16)
    w13i_1, sw13i_1 = fso.compat.quantize_moe_weights_1x32_fp8(w13_1, w13_interleave=True)
    w2f_1, sw2_1 = fso.compat.quantize_moe_weights_1x32_fp8(w2_1)
    m_cap1 = 64
    mm1, rm1, sof1, _s1, _p1, ws1 = ops.moe_build_routing(ids1, G1, m_cap1, False, [], wts1)
    aq1, sa1 = fso.compat.quantize_1x32_grouped_gather_fp8(hid1, sof1, topk1, G1, m_cap1)
    dq1, sd1 = fso.compat.linear_mxfp8_grouped_masked_swiglu(aq1, w13i_1, sa1, sw13i_1, mm1, 16)
    dn1 = fso.compat.linear_mxfp8_grouped_masked(dq1, w2f_1, sd1, sw2_1, mm1, 16)
    y_det1 = fso.compat.moe_combine(dn1, sof1, wts1)
    y_f1 = torch.zeros((M1, H1), dtype=torch.bfloat16, device=dev)
    fso.compat.linear_mxfp8_grouped_masked_combine(dq1, w2f_1, sd1, sw2_1, mm1, rm1, ws1, y_f1, 16)
    assert torch.equal(y_f1, y_det1), "single-live-entry fused combine != deterministic chain"

    # ------------------------------------------------------------------
    # 4. High-level fso.moe.prepare_experts + fso.moe.layer + compat
    # ------------------------------------------------------------------
    gen_l = torch.Generator(device=dev).manual_seed(7777)
    Gl, Ml, topkl, Hl, Il = 32, 64, 8, 2048, 512
    w13_l = (torch.randn(Gl, 2 * Il, Hl, device=dev, generator=gen_l) * 0.02).to(torch.bfloat16)
    w2_l = (torch.randn(Gl, Hl, Il, device=dev, generator=gen_l) * 0.02).to(torch.bfloat16)
    experts = fso.moe.prepare_experts(w13_l, w2_l, format="mxfp8")
    hid_l = torch.randn(Ml, Hl, device=dev, dtype=torch.bfloat16, generator=gen_l)
    ids_l = _make_ids("padded", Ml, Gl, topkl, gen_l, dev)
    wts_l = torch.softmax(torch.rand(Ml, topkl, device=dev, generator=gen_l), dim=1).float().contiguous()
    bias_l = torch.randn(Ml, Hl, device=dev, dtype=torch.bfloat16, generator=gen_l)
    bscale_l = torch.rand(Ml, device=dev, dtype=torch.float32, generator=gen_l)
    y_layer = fso.moe.layer(hid_l, experts, ids_l, wts_l, bias=bias_l, bias_scale=bscale_l)
    # 20-run determinism check
    for _ in range(19):
        y_rep = fso.moe.layer(hid_l, experts, ids_l, wts_l, bias=bias_l, bias_scale=bscale_l)
        assert torch.equal(y_rep, y_layer), "fso.moe.layer not bit-deterministic across 20 runs"
    res["moe_layer_y"] = y_layer.cpu()

    # moe_block_mxfp8_sm120 (routed-only works even before dense linear_mxfp8 is built; full block if available)
    rw_l = (torch.randn(Gl, Hl, device=dev, generator=gen_l) * 0.05).to(torch.bfloat16)
    y_blk = fso.compat.moe_block_mxfp8_sm120(
        hid_l, rw_l, experts.w13, experts.sw13, experts.w2, experts.sw2,
        topk=topkl, w13_interleaved=experts.w13_interleaved,
    )
    res["moe_block_routed"] = y_blk.cpu()

    # ------------------------------------------------------------------
    # 5. Optional performance benchmarks (Family B & Family C)
    # ------------------------------------------------------------------
    timings = {}
    if bench:
        def _measure_layer(name: str, G_b: int, M_b: int, topk_b: int, H_b: int, I_b: int):
            gb = torch.Generator(device=dev).manual_seed(9000 + M_b)
            w13b = (torch.randn(G_b, 2 * I_b, H_b, device=dev, generator=gb) * 0.02).to(torch.bfloat16)
            w2b = (torch.randn(G_b, H_b, I_b, device=dev, generator=gb) * 0.02).to(torch.bfloat16)
            ex = fso.moe.prepare_experts(w13b, w2b, format="mxfp8")
            del w13b, w2b
            hb = torch.randn(M_b, H_b, device=dev, dtype=torch.bfloat16, generator=gb)
            idb = torch.rand(M_b, G_b, device=dev, generator=gb).topk(topk_b, dim=1).indices.to(torch.int32)
            wb = torch.softmax(torch.rand(M_b, topk_b, device=dev, generator=gb), dim=1).float().contiguous()
            fn = lambda: fso.moe.layer(hb, ex, idb, wb)
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            iters = 40 if M_b <= 512 else 15
            s_ev.record()
            for _ in range(iters):
                fn()
            e_ev.record()
            torch.cuda.synchronize()
            eager_us = (s_ev.elapsed_time(e_ev) / iters) * 1000.0
            cg = torch.cuda.CUDAGraph()
            reps = 10 if M_b <= 512 else 5
            with torch.cuda.graph(cg):
                for _ in range(reps):
                    fn()
            for _ in range(3):
                cg.replay()
            torch.cuda.synchronize()
            s_ev.record()
            for _ in range(5):
                cg.replay()
            e_ev.record()
            torch.cuda.synchronize()
            graph_us = (s_ev.elapsed_time(e_ev) / (5 * reps)) * 1000.0
            flops = 2.0 * M_b * topk_b * (2 * I_b * H_b + H_b * I_b)
            tflops = flops / (graph_us * 1e6)
            timings[name] = {
                "eager_us": round(eager_us, 1),
                "graph_us": round(graph_us, 1),
                "tflops": round(tflops, 1),
            }
            del ex, hb, idb, wb
            torch.cuda.empty_cache()

        for M_b in (1, 8, 64, 512, 4096):
            _measure_layer(f"FamB_E128_H2048_I768_M{M_b}", 128, M_b, 8, 2048, 768)
        for M_b in (1, 16, 64, 512):
            _measure_layer(f"FamC_E256_H2048_I512_M{M_b}", 256, M_b, 8, 2048, 512)

    torch.save({"tensors": res, "timings": timings}, out_path)


def _check_direct_cudagraph_and_multigpu() -> None:
    """Fresh child process: capture full fso.moe.layer on the VERY FIRST call (zero warmup),
    replay with rewritten routing IDs in place, verify zero cutlass leak, and test 2-GPU isolation."""
    code = r"""
import sys, torch
import fish_scales_ops as fso
assert 'cutlass' not in sys.modules, 'cutlass leaked into runtime'

dev = torch.device('cuda:0')
g = torch.Generator(device=dev).manual_seed(42)
G, M, topk, H, I = 16, 32, 4, 2048, 512
w13 = (torch.randn(G, 2 * I, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
w2 = (torch.randn(G, H, I, device=dev, generator=g) * 0.02).to(torch.bfloat16)
experts = fso.moe.prepare_experts(w13, w2, format='mxfp8')
hidden = torch.randn(M, H, device=dev, dtype=torch.bfloat16, generator=g)
ids = torch.rand(M, G, device=dev, generator=g).topk(topk, dim=1).indices.to(torch.int32)
wts = torch.softmax(torch.rand(M, topk, device=dev, generator=g), dim=1).float().contiguous()

# Direct first-call CUDA Graph capture (ZERO prior eager moe.layer call!)
cg = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(device=dev)
s.wait_stream(torch.cuda.current_stream(dev))
with torch.cuda.stream(s):
    with torch.cuda.graph(cg):
        y_cap = fso.moe.layer(hidden, experts, ids, wts)
torch.cuda.current_stream(dev).wait_stream(s)
cg.replay()
torch.cuda.synchronize()
y_ref1 = fso.moe.layer(hidden, experts, ids, wts)
assert torch.equal(y_cap, y_ref1), 'first-call captured moe.layer mismatch'

# Rewrite routing IDs in-place (including padded sentinel tail) and replay
ids_new = torch.rand(M, G, device=dev, generator=g).topk(topk, dim=1).indices.to(torch.int32)
ids_new[M // 2:] = G
ids.copy_(ids_new)
cg.replay()
torch.cuda.synchronize()
y_ref2 = fso.moe.layer(hidden, experts, ids_new, wts)
assert torch.equal(y_cap, y_ref2), 'replayed moe.layer mismatch after routing rewrite'
assert bool((y_cap[M // 2:] == 0).all()), 'replayed padded rows not zero'
print('DIRECT_MOE_CUDAGRAPH_OK')

# 2-GPU isolation check if >= 2 GPUs visible
if torch.cuda.device_count() >= 2:
    ex1 = fso.moe.prepare_experts(w13.to('cuda:1'), w2.to('cuda:1'), format='mxfp8')
    y0 = fso.moe.layer(hidden, experts, ids_new, wts)
    y1 = fso.moe.layer(hidden.to('cuda:1'), ex1, ids_new.to('cuda:1'), wts.to('cuda:1'))
    assert y0.device.index == 0 and y1.device.index == 1
    assert torch.equal(y0.cpu(), y1.cpu()), '2-GPU isolation mismatch'
    print('MULTIGPU_MOE_2CARDS_OK')
else:
    print('MULTIGPU_MOE_SKIP_1CARD')
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"direct cudagraph / multigpu child failed:\n{r.stdout}\n{r.stderr}"
    print(r.stdout.strip())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-out", default="")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--ref-python", default="/home/aniya/fso-030-kit/python")
    args = ap.parse_args()

    if args.worker_out:
        _run_suite_and_save(args.worker_out, bench=args.bench)
        return 0

    with tempfile.TemporaryDirectory() as td:
        v2_pt = os.path.join(td, "v2.pt")
        ref_pt = os.path.join(td, "ref.pt")

        env_v2 = dict(os.environ)
        r_v2 = subprocess.run(
            [sys.executable, __file__, "--worker-out", v2_pt, "--bench"],
            env=env_v2, capture_output=True, text=True,
        )
        if r_v2.returncode != 0:
            print("V2 WORKER FAILED:\n", r_v2.stdout, r_v2.stderr)
            return 1

        env_ref = dict(os.environ)
        env_ref["PYTHONPATH"] = args.ref_python
        r_ref = subprocess.run(
            [sys.executable, __file__, "--worker-out", ref_pt, "--bench"],
            env=env_ref, capture_output=True, text=True,
        )
        if r_ref.returncode != 0:
            print("REF 0.3.0 WORKER FAILED:\n", r_ref.stdout, r_ref.stderr)
            return 1

        d_v2 = torch.load(v2_pt, weights_only=False)
        d_ref = torch.load(ref_pt, weights_only=False)
        t_v2, t_ref = d_v2["tensors"], d_ref["tensors"]
        assert set(t_v2.keys()) == set(t_ref.keys()), f"key mismatch: {set(t_v2) ^ set(t_ref)}"

        failures = []
        for k in sorted(t_v2.keys()):
            a, b = t_v2[k], t_ref[k]
            if a.shape != b.shape or a.dtype != b.dtype:
                failures.append(f"{k}: meta mismatch v2={a.shape}/{a.dtype} vs ref={b.shape}/{b.dtype}")
                continue
            if k.startswith(("rout_", "comb_")) or k.endswith("_ids"):
                ok = torch.equal(a, b)
                if not ok:
                    diff = int((a != b).sum())
                    failures.append(f"{k}: NOT BIT-EXACT (diff={diff}/{a.numel()})")
                else:
                    print(f"  BIT-EXACT OK  {k:38s} shape={list(a.shape)}")
            elif k.endswith(("_w", "_sg")):
                rel = _max_rel(a, b)
                ok = rel <= 1e-5
                if not ok:
                    failures.append(f"{k}: max_rel={rel:.3e} > 1e-5")
                else:
                    print(f"  FP32-PARITY   {k:38s} max_rel={rel:.2e} OK")
            else:
                c = _cos(a, b)
                rel = _max_rel(a, b)
                exact = torch.equal(a, b)
                ok = c >= 0.9998
                if not ok:
                    failures.append(f"{k}: cos={c:.6f} max_rel={rel:.2e}")
                else:
                    tag = "BIT-EXACT" if exact else f"cos={c:.6f} rel={rel:.2e}"
                    print(f"  GEMM-PARITY   {k:38s} {tag} OK")

        print("\n== MoE Layer Performance (v2 vs 0.3.0 on RTX 5090) ==")
        for name in sorted(d_v2["timings"]):
            tv = d_v2["timings"][name]
            tr = d_ref["timings"][name]
            ratio = tr["graph_us"] / tv["graph_us"] if tv["graph_us"] > 0 else 0.0
            print(
                f"  {name:30s}  "
                f"graph: v2={tv['graph_us']:7.1f}us ({tv['tflops']:5.1f} TF) vs "
                f"0.3.0={tr['graph_us']:7.1f}us ({tr['tflops']:5.1f} TF) [{ratio:.2f}x]  "
                f"eager: v2={tv['eager_us']:7.1f}us vs 0.3.0={tr['eager_us']:7.1f}us"
            )

        print("\n== Direct first-call CUDA Graph & 2-GPU isolation ==")
        _check_direct_cudagraph_and_multigpu()

        if failures:
            print("\nFAILURES:")
            for f in failures:
                print("  -", f)
            return 1
        print(f"\nPHASE 4 MOE PARITY: ALL {len(t_v2)} CHECKS PASS")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
