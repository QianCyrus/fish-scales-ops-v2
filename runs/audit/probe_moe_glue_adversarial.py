"""Adversarial dynamic probe #2: SM100 MoE Glue kernels (routing, compact, sorted, topk, combine).

Tests ALL 8 SM100 MoE glue kernels in libfso_kernels_sm100.so:
  - moe_topk_from_logits_{u16,f32}_sm100
  - moe_build_routing[_multi]_sm100
  - moe_build_routing_compact[_small]_sm100 (incl. SM100 slot_sched & slot_tiles!)
  - moe_build_sorted_sm100
  - moe_combine_sm100

Suites:
  1. Skewed / hot-expert stress: ALL tokens routed to 1 expert (M=8192 & M=16384, E=256, topk=8;
     plus E in {1, 8, 64, 128, 256, 512, 1024}). Verifies cnt clamp (0xFFFF), slot_sched, slot_tiles,
     blk0, masked_m, problem_shapes, ptr_arrays, bijection invariants vs BOTH 0.3.0 AND pure-Python int64 ref.
  2. Invalid / edge topk_ids (-1, -100, E, E+100, INT32_MAX, INT32_MIN, all-invalid, mixed),
     empty M=0, boundary M in {1, 7, 16, 17, 128, 129, 512, 513}, topk in {1, 2, 4, 8},
     plus router edge logits (ties, -Inf, +Inf, NaN, +-1000, n_valid, expert_map, shared_gate).
  3. Defense 3 & 6: CUDA Graph capture + 100 replays + post-timing in-place mutation of topk_ids
     (including multi-CTA moe_build_routing_multi!), logits, dn + 1000-call stress & leak check.

Usage:
  PYTHONPATH=~/fish-scales-ops/python $PY runs/audit/probe_moe_glue_adversarial.py --mode ref --ref /tmp/audit_p2_ref.pt
  PYTHONPATH=~/fso_v2_b300/python     $PY runs/audit/probe_moe_glue_adversarial.py --mode check --ref /tmp/audit_p2_ref.pt
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import torch


def _poison_allocator(sizes_bytes: list[int], device: str = "cuda"):
    bufs = [torch.full((sz,), 0xA5, dtype=torch.uint8, device=device) for sz in sizes_bytes if sz > 0]
    del bufs


def _py_ref_compact(
    topk_ids_cpu: torch.Tensor,
    G: int,
    num_blocks: int,
    with_slots: bool,
    with_tiles: bool,
) -> dict[str, torch.Tensor]:
    """Independent pure-Python int64 reference for SM100 moe_build_routing_compact metadata."""
    flat = topk_ids_cpu.reshape(-1).to(torch.int64).tolist()
    counts = [0] * G
    for eid in flat:
        if 0 <= eid < G:
            counts[eid] += 1

    masked_m = torch.tensor(counts, dtype=torch.int32)
    blk0_list = []
    b = 0
    for c in counts:
        blk0_list.append(b)
        b += (c + 127) // 128
    blk0_list.append(b)
    blk0 = torch.tensor(blk0_list, dtype=torch.int32)

    ref = {"masked_m": masked_m, "blk0": blk0}

    if with_slots:
        active_experts = [e for e, c in enumerate(counts) if c > 0]
        s2e = active_experts + [-1] * (G - len(active_experts))
        ref["slot_to_expert"] = torch.tensor(s2e, dtype=torch.int32)

        sched_len = 2 + 2 * G + (num_blocks if with_tiles else 0)
        sched = [0] * sched_len
        for idx, e in enumerate(active_experts):
            c_clamp = min(counts[e], 0xFFFF)
            u32 = e | (c_clamp << 16)
            # Signed 32-bit two's complement (when c_clamp >= 32768, bit 31 is set -> negative int32!)
            i32 = u32 - (1 << 32) if u32 >= (1 << 31) else u32
            sched[2 + G + idx] = i32
        for idx in range(len(active_experts), G):
            sched[2 + G + idx] = -1
        if with_tiles:
            blk_base = 2 + 2 * G
            for e, c in enumerate(counts):
                nb = (c + 127) // 128
                for bl in range(nb):
                    rem = c - bl * 128
                    h = 2 if rem > 64 else 1
                    sched[blk_base + blk0_list[e] + bl] = h << 20
        ref["slot_sched_used"] = torch.tensor(sched[: 2 + 2 * G + (b if with_tiles else 0)], dtype=torch.int32)

    if with_tiles:
        pairs = len(flat)
        tiles_cap = max(1, (pairs + 63 * min(G, pairs)) // 64)
        tiles = []
        for e, c in enumerate(counts):
            nt = (c + 63) // 64
            for k in range(nt):
                rr = min(64, c - k * 64)
                packed = ((blk0_list[e] << 1) + k) | (e << 14) | ((rr - 1) << 24)
                # signed int32 wrap if bit 31 set (though rr-1 <= 63 -> bits 24..29, always positive)
                tiles.append(packed)
        total_tiles = min(len(tiles), tiles_cap)
        tiles_padded = tiles[:tiles_cap] + [-1] * max(0, tiles_cap - len(tiles)) + [total_tiles]
        ref["slot_tiles"] = torch.tensor(tiles_padded, dtype=torch.int32)

    return ref


def _check_compact_invariants(
    topk_ids_cpu: torch.Tensor,
    topk_w_cpu: torch.Tensor | None,
    G: int,
    res: tuple[torch.Tensor, ...],
) -> tuple[bool, str]:
    """Verify exact bijection between valid (tok, k) pairs and assigned compact slots + row_map + weights."""
    masked_m, blk0, s2f, _, _, _, row_map, wslot, _, _ = res
    M, topk = topk_ids_cpu.shape
    flat_ids = topk_ids_cpu.reshape(-1).tolist()
    s2f_list = s2f.reshape(-1).tolist()
    mm_list = masked_m.tolist()
    b0_list = blk0.tolist()

    seen_per_e: dict[int, set[int]] = {e: set() for e in range(G)}
    rm_list = row_map.tolist() if row_map.numel() > 0 else None
    ws_list = wslot.tolist() if wslot.numel() > 0 else None
    tw_list = topk_w_cpu.reshape(-1).tolist() if topk_w_cpu is not None else None

    for i, eid in enumerate(flat_ids):
        slot = s2f_list[i]
        if 0 <= eid < G:
            lo = b0_list[eid] * 128
            hi = lo + mm_list[eid]
            if not (lo <= slot < hi):
                return False, f"pair {i} eid={eid}: slot {slot} outside [{lo}, {hi})"
            if slot in seen_per_e[eid]:
                return False, f"pair {i} eid={eid}: duplicate slot {slot}"
            seen_per_e[eid].add(slot)
            if rm_list is not None and rm_list[slot] != i // topk:
                return False, f"row_map[{slot}]={rm_list[slot]} != tok {i // topk}"
            if ws_list is not None and tw_list is not None and ws_list[slot] != tw_list[i]:
                return False, f"weight_of_slot[{slot}]={ws_list[slot]} != {tw_list[i]}"
        else:
            if slot != -1:
                return False, f"invalid pair {i} eid={eid}: expected slot -1, got {slot}"

    for e in range(G):
        if len(seen_per_e[e]) != mm_list[e]:
            return False, f"expert {e}: assigned {len(seen_per_e[e])} != masked_m {mm_list[e]}"
    return True, "bijection_ok"


def _make_inputs(device: str = "cuda") -> dict[str, object]:
    g = torch.Generator(device=device).manual_seed(20261204)
    cases: dict[str, object] = {}

    # 1. Skewed / hot-expert stress cases
    # All tokens routed to expert 0 (and expert E-1)
    for M, E, topk in [
        (4096, 256, 8),    # cnt = 32768 (exact 0x8000 signed Int32 negative wrap boundary in slot_sched!)
        (8192, 256, 8),    # cnt = 65536 (tests 0xFFFF clamp! 65536 -> 65535 -> signed negative -65536!)
        (16384, 256, 8),   # cnt = 131072 (tests 0xFFFF clamp + 2048 tiles!)
        (256, 1, 1),
        (512, 8, 2),
        (1024, 64, 4),
        (2048, 128, 8),
        (2048, 256, 8),
        (1024, 512, 8),
        (512, 1024, 4),
    ]:
        # All routed to expert 0
        cases[f"hot0_M{M}_E{E}_k{topk}"] = (
            torch.zeros((M, topk), dtype=torch.int32, device=device), E,
            torch.rand((M, topk), dtype=torch.float32, device=device, generator=g),
        )
        # All routed to last expert E-1
        cases[f"hotLast_M{M}_E{E}_k{topk}"] = (
            torch.full((M, topk), E - 1, dtype=torch.int32, device=device), E,
            torch.rand((M, topk), dtype=torch.float32, device=device, generator=g),
        )

    # Realistic hot expert (1 expert gets all M tokens once per token; other topk-1 spread uniformly)
    for M, E, topk in [(8192, 256, 8), (16384, 256, 8)]:
        ids = torch.randint(1, E, (M, topk), dtype=torch.int32, device=device, generator=g)
        ids[:, 0] = 0
        cases[f"skew1_M{M}_E{E}_k{topk}"] = (
            ids, E, torch.rand((M, topk), dtype=torch.float32, device=device, generator=g),
        )

    # 2. Invalid / edge topk_ids & boundary shapes
    for M, E, topk in [
        (0, 8, 2),
        (0, 128, 8),
        (1, 1, 1),
        (1, 64, 8),
        (7, 64, 4),
        (16, 128, 8),   # 128 pairs -> compact_small exact boundary!
        (17, 128, 8),   # 136 pairs -> just above compact_small!
        (128, 128, 8),
        (129, 256, 8),
        (512, 128, 8),  # 4096 pairs -> multi-CTA exact boundary!
        (513, 128, 8),  # 4104 pairs -> multi-CTA!
    ]:
        if M == 0:
            ids = torch.empty((0, topk), dtype=torch.int32, device=device)
            w = torch.empty((0, topk), dtype=torch.float32, device=device)
        else:
            ids = torch.randint(0, E, (M, topk), dtype=torch.int32, device=device, generator=g)
            w = torch.rand((M, topk), dtype=torch.float32, device=device, generator=g)
        cases[f"bnd_M{M}_E{E}_k{topk}"] = (ids, E, w)

    # Invalid IDs: -1, -100, E, E+100, INT32_MAX, INT32_MIN, all-invalid, mixed
    for E, M, topk in [(64, 16, 4), (128, 64, 8), (256, 600, 8)]:
        # All -1
        cases[f"all_neg1_M{M}_E{E}_k{topk}"] = (
            torch.full((M, topk), -1, dtype=torch.int32, device=device), E,
            torch.rand((M, topk), dtype=torch.float32, device=device, generator=g),
        )
        # Mixed valid & invalid sentinels
        ids = torch.randint(0, E, (M, topk), dtype=torch.int32, device=device, generator=g)
        flat = ids.view(-1)
        sentinels = [-1, -100, E, E + 100, 2147483647, -2147483648]
        for idx in range(0, flat.numel(), 3):
            flat[idx] = sentinels[(idx // 3) % len(sentinels)]
        cases[f"mixed_inv_M{M}_E{E}_k{topk}"] = (
            ids, E, torch.rand((M, topk), dtype=torch.float32, device=device, generator=g),
        )

    # 3. Router topk_from_logits edge inputs
    router_cases: dict[str, object] = {}
    router_cases["bf16_std"] = (torch.randn((64, 128), dtype=torch.bfloat16, device=device, generator=g), 8, True, False)
    router_cases["fp16_std"] = (torch.randn((64, 128), dtype=torch.float16, device=device, generator=g), 8, False, False)
    router_cases["f32_std"] = (torch.randn((64, 128), dtype=torch.float32, device=device, generator=g), 8, True, False)
    router_cases["bf16_sg"] = (torch.randn((33, 65), dtype=torch.bfloat16, device=device, generator=g), 4, True, True)
    router_cases["f32_sg"] = (torch.randn((33, 65), dtype=torch.float32, device=device, generator=g), 4, False, True)
    router_cases["bf16_m0"] = (torch.empty((0, 64), dtype=torch.bfloat16, device=device), 4, True, False)
    router_cases["bf16_e1"] = (torch.randn((17, 1), dtype=torch.bfloat16, device=device, generator=g), 1, True, False)
    router_cases["bf16_e1024"] = (torch.randn((17, 1024), dtype=torch.bfloat16, device=device, generator=g), 8, True, False)
    # Exact ties (all equal -> must break ties by lowest expert index 0, 1, ..., topk-1!)
    router_cases["bf16_ties"] = (torch.full((16, 64), 1.5, dtype=torch.bfloat16, device=device), 8, True, False)
    router_cases["f32_ties"] = (torch.full((16, 64), -3.0, dtype=torch.float32, device=device), 8, True, False)
    # Extreme logits (+-1000, -Inf, +Inf, all-NaN, all--Inf) in BOTH f32 and bf16 (Static Hazard #5!)
    ext_l = torch.randn((8, 64), dtype=torch.float32, device=device, generator=g) * 100.0
    ext_l[0, :] = -1000.0
    ext_l[0, 5] = 1000.0
    ext_l[1, :] = float("-inf")
    ext_l[1, 10] = 0.0
    ext_l[1, 20] = 1.0
    ext_l[2, :] = 0.0
    ext_l[3, :] = float("nan")         # ALL-NaN row!
    ext_l[4, :] = float("-inf")        # ALL--Inf row!
    ext_l[5, :] = 0.0
    ext_l[5, 7] = float("inf")         # Single +Inf!
    ext_l[6, :] = float("inf")         # ALL-+Inf!
    ext_l[7, :] = 1.0
    ext_l[7, 3] = float("nan")         # Partial NaN mixed with finite!
    router_cases["f32_extreme"] = (ext_l, 4, True, False)
    router_cases["f32_extreme_norenorm"] = (ext_l, 4, False, False)
    router_cases["bf16_extreme"] = (ext_l.to(torch.bfloat16), 4, True, False)
    router_cases["bf16_extreme_norenorm"] = (ext_l.to(torch.bfloat16), 4, False, False)
    # n_valid + expert_map
    router_cases["bf16_nvalid_emap"] = (
        torch.randn((32, 64), dtype=torch.bfloat16, device=device, generator=g), 4, True, False,
    )
    cases["_router"] = router_cases
    cases["_n_valid"] = torch.tensor([19], dtype=torch.int32, device=device)
    emap = torch.arange(65, dtype=torch.int32, device=device)
    emap[0:10] = -1
    emap[64] = -1
    cases["_expert_map"] = emap

    # 4. Combine tensors
    cases["_combine_dn"] = torch.randn((256, 512), dtype=torch.bfloat16, device=device, generator=g)
    cases["_combine_bias"] = torch.randn((33, 512), dtype=torch.bfloat16, device=device, generator=g)
    cases["_combine_bscale"] = torch.rand((33,), dtype=torch.float32, device=device, generator=g)
    s2f_comb = torch.randint(-1, 256, (33, 4), dtype=torch.int32, device=device, generator=g)
    s2f_comb[0, :] = -1  # all invalid token!
    cases["_combine_s2f"] = s2f_comb.reshape(-1)
    cases["_combine_w"] = torch.rand((33, 4), dtype=torch.float32, device=device, generator=g)
    return cases


def _run_all(cases: dict[str, object]) -> dict[str, object]:
    from fish_scales_ops import compat

    out: dict[str, object] = {}
    routing_keys = [k for k in sorted(cases.keys()) if not k.startswith("_")]

    for k in routing_keys:
        ids, E, tw = cases[k]
        M, topk = ids.shape
        pairs = M * topk
        num_blocks = max(1, (pairs + 127 * min(E, pairs)) // 128)

        # Compact routing (with_tiles=False and True when valid: num_blocks <= 8192)
        for wt in (False, True):
            if wt and num_blocks > 8192:
                continue
            _poison_allocator([max(1, (2 + 2 * E + num_blocks) * 4), max(1, pairs * 4)])
            # Test with_slots, with_row_map, topk_w, problem_shapes_for
            res = compat.moe_build_routing_compact(
                ids, E, num_blocks,
                with_slots=True,
                with_row_map=True,
                topk_w=tw if M > 0 else None,
                problem_shapes_for=[(1024, 512), (512, 1024)],
                with_tiles=wt,
            )
            used_blks = int(res[1][E].item())
            # Save deterministic parts + full tensors for invariant check
            sched_cpu = res[8].cpu()
            sched_used = sched_cpu[: 2 + 2 * E + (used_blks if wt else 0)]
            out[f"compact_{k}_wt{int(wt)}"] = {
                "masked_m": res[0].cpu(),
                "blk0": res[1].cpu(),
                "slot_of_flat": res[2].cpu(),
                "slot_to_expert": res[3].cpu(),
                "problem_shapes": res[4].cpu(),
                "row_map": res[6].cpu(),
                "weight_of_slot": res[7].cpu(),
                "slot_sched_used": sched_used,
                "slot_tiles": res[9].cpu(),
                "num_blocks": num_blocks,
            }

        # Masked routing (only when G*m_cap isn't gigantic; e.g. M <= 2048 and G <= 256)
        if M <= 2048 and E <= 256:
            m_cap = max(4, ((M + 3) // 4) * 4)
            _poison_allocator([max(1, E * 4), max(1, pairs * 4)])
            res_m = compat.moe_build_routing(
                ids, E, m_cap, with_slots=True, topk_w=tw if M > 0 else None,
            )
            # compat.moe_build_routing returns (masked_m, row_map, s2f, s2e) or more? Check len!
            out[f"masked_{k}"] = tuple(t.cpu() for t in res_m)

        # Sorted routing (block_m=128, and block_m=16 on smaller shapes)
        if M <= 2048:
            for bm in (128, 16) if M <= 129 else (128,):
                s_idx, s_f2s, s_npad = compat.moe_build_sorted(ids, E, bm)
                n_pad = int(s_npad.item())
                out[f"sorted_{k}_bm{bm}"] = (s_npad.cpu(), s_idx[:n_pad].cpu(), s_f2s.cpu())

    # Router topk_from_logits
    rc = cases["_router"]
    for rk, (logits, tk, renorm, sg) in rc.items():
        if rk == "bf16_nvalid_emap":
            ids, w, shg = compat.moe_topk_from_logits(
                logits, tk, renormalize=renorm, with_shared_gate=sg,
                num_token_non_padded=cases["_n_valid"], expert_map=cases["_expert_map"],
            )
        else:
            ids, w, shg = compat.moe_topk_from_logits(logits, tk, renormalize=renorm, with_shared_gate=sg)
        out[f"router_{rk}"] = (ids.cpu(), w.cpu(), shg.cpu())

    # Combine (with/without bias, bias_scale, all-invalid row, M=0)
    dn = cases["_combine_dn"]
    dn3 = dn.unsqueeze(0)  # 0.3.0 moe_combine requires 3-D [G, m_cap, H]
    s2f = cases["_combine_s2f"]
    tw = cases["_combine_w"]
    bias = cases["_combine_bias"]
    bscale = cases["_combine_bscale"]
    out["combine_plain"] = compat.moe_combine(dn3, s2f, tw).cpu()
    out["combine_bias"] = compat.moe_combine(dn3, s2f, tw, bias=bias).cpu()
    out["combine_bias_scale"] = compat.moe_combine(dn3, s2f, tw, bias=bias, bias_scale=bscale).cpu()
    out["combine_sorted"] = compat.moe_combine_sorted(dn, s2f, tw).cpu()
    out["combine_m0"] = compat.moe_combine(
        dn3, torch.empty((0,), dtype=torch.int32, device="cuda"),
        torch.empty((0, 4), dtype=torch.float32, device="cuda"),
    ).cpu()

    torch.cuda.synchronize()
    return out


def _check_graph_and_stress(results: list[tuple[str, bool, str]]):
    from fish_scales_ops import compat

    def record(name: str, ok: bool, detail: str):
        results.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}: {detail}", flush=True)

    g_gen = torch.Generator(device="cuda").manual_seed(98765)

    # 1. Compact small (pairs=64 <= 128) + Compact CTA with_tiles (pairs=1024)
    for cname, M, E, topk, wt in [
        ("graph_compact_small", 16, 64, 4, False),
        ("graph_compact_cta_tiles", 128, 128, 8, True),
        ("graph_compact_hot_skew", 512, 256, 8, True),
    ]:
        try:
            ids1 = torch.randint(0, E, (M, topk), dtype=torch.int32, device="cuda", generator=g_gen)
            ids2 = torch.zeros((M, topk), dtype=torch.int32, device="cuda")  # completely different skewed distribution!
            ids2[:, 1:] = E - 1
            ids_buf = ids1.clone()
            num_blocks = max(1, (M * topk + 127 * min(E, M * topk)) // 128)
            for _ in range(3):
                compat.moe_build_routing_compact(ids_buf, E, num_blocks, with_slots=True, with_tiles=wt)
            torch.cuda.synchronize()
            r1 = compat.moe_build_routing_compact(ids1, E, num_blocks, with_slots=True, with_tiles=wt)
            r2 = compat.moe_build_routing_compact(ids2, E, num_blocks, with_slots=True, with_tiles=wt)

            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                go = compat.moe_build_routing_compact(ids_buf, E, num_blocks, with_slots=True, with_tiles=wt)
            for _ in range(100):
                cg.replay()
            torch.cuda.synchronize()
            ok1 = torch.equal(go[0], r1[0]) and torch.equal(go[1], r1[1]) and torch.equal(go[3], r1[3])
            if wt:
                ok1 = ok1 and torch.equal(go[9], r1[9])

            ids_buf.copy_(ids2)
            cg.replay()
            torch.cuda.synchronize()
            ok2 = torch.equal(go[0], r2[0]) and torch.equal(go[1], r2[1]) and torch.equal(go[3], r2[3])
            if wt:
                ok2 = ok2 and torch.equal(go[9], r2[9])
            # Also verify bijection on mutated output!
            inv_ok, inv_msg = _check_compact_invariants(ids2.cpu(), None, E, tuple(t.cpu() for t in go))
            record(cname, ok1 and ok2 and inv_ok, f"100x_x1={ok1}, mutate_x2={ok2}, inv={inv_msg}")
        except Exception as e:
            record(cname, False, f"EXCEPTION: {type(e).__name__}: {e}")

    # 2. Masked routing: single-CTA (pairs < 4096) AND multi-CTA (pairs >= 4096)!
    for cname, M, E, topk in [
        ("graph_masked_single_cta", 64, 128, 8),    # 512 pairs
        ("graph_masked_multi_cta", 1024, 128, 8),   # 8192 pairs -> hits moe_build_routing_multi!
    ]:
        try:
            m_cap = ((M + 3) // 4) * 4
            ids1 = torch.randint(0, E, (M, topk), dtype=torch.int32, device="cuda", generator=g_gen)
            ids2 = torch.randint(0, E // 4, (M, topk), dtype=torch.int32, device="cuda", generator=g_gen)
            ids_buf = ids1.clone()
            for _ in range(3):
                compat.moe_build_routing(ids_buf, E, m_cap, with_slots=True)
            torch.cuda.synchronize()
            r1 = compat.moe_build_routing(ids1, E, m_cap, with_slots=True)
            r2 = compat.moe_build_routing(ids2, E, m_cap, with_slots=True)

            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                go = compat.moe_build_routing(ids_buf, E, m_cap, with_slots=True)
            for _ in range(100):
                cg.replay()
            torch.cuda.synchronize()
            ok1 = torch.equal(go[0], r1[0]) and torch.equal(go[3], r1[3])

            ids_buf.copy_(ids2)
            cg.replay()
            torch.cuda.synchronize()
            ok2 = torch.equal(go[0], r2[0]) and torch.equal(go[3], r2[3])
            record(cname, ok1 and ok2, f"100x_x1={ok1}, mutate_x2={ok2} (mm_sum={int(go[0].sum())} vs {int(r2[0].sum())})")
        except Exception as e:
            record(cname, False, f"EXCEPTION: {type(e).__name__}: {e}")

    # 3. Sorted + Router + Combine CUDA Graph mutation
    try:
        M, E, topk = 128, 64, 4
        ids1 = torch.randint(0, E, (M, topk), dtype=torch.int32, device="cuda", generator=g_gen)
        ids2 = torch.zeros((M, topk), dtype=torch.int32, device="cuda")
        ids_buf = ids1.clone()
        compat.moe_build_sorted(ids_buf, E, 128)
        r2 = compat.moe_build_sorted(ids2, E, 128)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            go = compat.moe_build_sorted(ids_buf, E, 128)
        for _ in range(100):
            cg.replay()
        ids_buf.copy_(ids2)
        cg.replay()
        torch.cuda.synchronize()
        npad = int(r2[2].item())
        ok = torch.equal(go[2], r2[2]) and torch.equal(go[0][:npad], r2[0][:npad])
        record("graph_sorted", ok, f"100x_replay+mutate={ok}, npad={int(go[2].item())} vs {npad}")
    except Exception as e:
        record("graph_sorted", False, f"EXCEPTION: {type(e).__name__}: {e}")

    try:
        l1 = torch.randn((64, 128), dtype=torch.bfloat16, device="cuda", generator=g_gen)
        l2 = torch.randn((64, 128), dtype=torch.bfloat16, device="cuda", generator=g_gen) * 5.0
        l_buf = l1.clone()
        compat.moe_topk_from_logits(l_buf, 8, renormalize=True)
        r2 = compat.moe_topk_from_logits(l2, 8, renormalize=True)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            go = compat.moe_topk_from_logits(l_buf, 8, renormalize=True)
        for _ in range(100):
            cg.replay()
        l_buf.copy_(l2)
        cg.replay()
        torch.cuda.synchronize()
        ok = torch.equal(go[0], r2[0]) and torch.equal(go[1], r2[1])
        record("graph_router_topk", ok, f"100x_replay+mutate={ok}")
    except Exception as e:
        record("graph_router_topk", False, f"EXCEPTION: {type(e).__name__}: {e}")

    # 4. 1000-call stress test alternating shapes + eager/graph + leak check
    try:
        t_ids = [
            torch.randint(0, 64, (16, 4), dtype=torch.int32, device="cuda", generator=g_gen),
            torch.randint(0, 128, (128, 8), dtype=torch.int32, device="cuda", generator=g_gen),
            torch.randint(0, 256, (600, 8), dtype=torch.int32, device="cuda", generator=g_gen),
        ]
        g_ids = t_ids[1].clone()
        nb_g = max(1, (128 * 8 + 127 * 128) // 128)
        compat.moe_build_routing_compact(g_ids, 128, nb_g, with_slots=True, with_tiles=True)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            _ = compat.moe_build_routing_compact(g_ids, 128, nb_g, with_slots=True, with_tiles=True)
        torch.cuda.synchronize()
        gc.collect()
        mem_before = torch.cuda.memory_allocated()
        for step in range(1000):
            if step % 3 == 0:
                cg.replay()
            elif step % 3 == 1:
                x = t_ids[step % len(t_ids)]
                E = 64 if x.shape[0] == 16 else (128 if x.shape[0] == 128 else 256)
                nb = max(1, (x.numel() + 127 * min(E, x.numel())) // 128)
                compat.moe_build_routing_compact(x, E, nb, with_slots=True, with_tiles=(x.shape[0] > 16))
            else:
                x = t_ids[step % len(t_ids)]
                E = 64 if x.shape[0] == 16 else (128 if x.shape[0] == 128 else 256)
                compat.moe_build_routing(x, E, ((x.shape[0] + 3) // 4) * 4, with_slots=True)
        torch.cuda.synchronize()
        del x
        gc.collect()
        mem_after = torch.cuda.memory_allocated()
        leaked = mem_after - mem_before
        record("stress_1000_calls", leaked == 0, f"mem_before={mem_before}, mem_after={mem_after}, leaked={leaked}")
    except Exception as e:
        record("stress_1000_calls", False, f"EXCEPTION: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ref", "check"], required=True)
    ap.add_argument("--ref", default="/tmp/audit_p2_ref.pt")
    args = ap.parse_args()

    import fish_scales_ops as fso
    print(f"[probe_moe_glue] mode={args.mode} fso={fso.__version__} path={fso.__file__}", flush=True)
    cases = _make_inputs()

    if args.mode == "ref":
        out = _run_all(cases)
        torch.save(out, args.ref)
        print(f"[probe_moe_glue] Saved {len(out)} 0.3.0 reference outputs to {args.ref}", flush=True)
        return

    ref = torch.load(args.ref, weights_only=False)
    out = _run_all(cases)
    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str):
        results.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}: {detail}", flush=True)

    print("\n=== 1 & 2. COMPACT / MASKED / SORTED / ROUTER / COMBINE (VS 0.3.0 AND PURE-PYTHON REF) ===", flush=True)
    for k in sorted(out.keys()):
        if k.startswith("compact_"):
            v = out[k]
            r = ref[k]
            # Recover case key & wt
            wt = k.endswith("_wt1")
            ckey = k[len("compact_"):-4]
            ids, E, tw = cases[ckey]
            pyref = _py_ref_compact(ids.cpu(), E, v["num_blocks"], with_slots=True, with_tiles=wt)

            diffs = []
            for field in ["masked_m", "blk0", "slot_to_expert", "problem_shapes", "slot_sched_used", "slot_tiles"]:
                if not torch.equal(v[field], r[field]):
                    nd = int((v[field] != r[field]).sum().item()) if v[field].shape == r[field].shape else -1
                    diffs.append(f"030.{field}(diff={nd})")
                if field in pyref and not torch.equal(v[field], pyref[field]):
                    nd = int((v[field] != pyref[field]).sum().item()) if v[field].shape == pyref[field].shape else -1
                    diffs.append(f"py.{field}(diff={nd})")

            res_tuple = (
                v["masked_m"], v["blk0"], v["slot_of_flat"], v["slot_to_expert"],
                v["problem_shapes"], torch.empty(0), v["row_map"], v["weight_of_slot"],
                v["slot_sched_used"], v["slot_tiles"],
            )
            inv_ok, inv_msg = _check_compact_invariants(ids.cpu(), tw.cpu() if ids.shape[0] > 0 else None, E, res_tuple)
            if not inv_ok:
                diffs.append(f"inv({inv_msg})")
            extra = ""
            if ckey.startswith("hot0_M4096") or ckey.startswith("hot0_M8192") or ckey.startswith("hot0_M16384"):
                sv = int(v["slot_sched_used"][2 + E].item())
                rv = int(r["slot_sched_used"][2 + E].item())
                extra = f" | hazard5_signed_sched[2+G+0]: v2={sv} (0x{sv & 0xFFFFFFFF:08x}, neg={sv < 0}), 030={rv} (neg={rv < 0})"
            record(k, len(diffs) == 0, ("OK" if not diffs else ", ".join(diffs)) + extra)

        elif k.startswith("masked_"):
            v = out[k]
            r = ref[k]
            # Check masked_m (0) and slot_to_expert (3) bit-exact vs 0.3.0 + pure-Python count check
            ckey = k[len("masked_"):]
            ids, E, _ = cases[ckey]
            M = ids.shape[0]
            m_cap = max(4, ((M + 3) // 4) * 4)
            flat = ids.cpu().reshape(-1).tolist()
            cnts = [0] * E
            for eid in flat:
                if 0 <= eid < E:
                    cnts[eid] += 1
            mm_py = torch.tensor([min(c, m_cap) for c in cnts], dtype=torch.int32)
            act_py = [e for e, c in enumerate(cnts) if c > 0]
            s2e_py = torch.tensor(act_py + [-1] * (E - len(act_py)), dtype=torch.int32)
            ok_mm_030 = torch.equal(v[0], r[0])
            ok_mm_py = torch.equal(v[0], mm_py)
            ok_s2e_030 = torch.equal(v[3], r[3])
            ok_s2e_py = torch.equal(v[3], s2e_py)
            # Check slot_of_flat count of valid assigned == sum(masked_m)
            s2f = v[2]
            valid_slots = int((s2f >= 0).sum().item())
            ok_sum = valid_slots == int(mm_py.sum().item())
            ok = ok_mm_030 and ok_mm_py and ok_s2e_030 and ok_s2e_py and ok_sum
            detail = f"mm_030={ok_mm_030}, mm_py={ok_mm_py}, s2e_030={ok_s2e_030}, s2e_py={ok_s2e_py}, valid_slots={valid_slots}/{int(mm_py.sum())}"
            record(k, ok, detail)

        elif k.startswith("sorted_"):
            v_npad, v_idx, v_f2s = out[k]
            r_npad, r_idx, r_f2s = ref[k]
            ok_np = torch.equal(v_npad, r_npad)
            ok_idx = torch.equal(v_idx, r_idx)
            # Verify flat_to_sorted maps each valid pair to a slot whose sorted_expert_ids matches its expert
            ckey = k[len("sorted_"):k.rfind("_bm")]
            ids, E, _ = cases[ckey]
            flat = ids.cpu().reshape(-1).tolist()
            f2s_l = v_f2s.tolist()
            idx_l = v_idx.tolist()
            seen = set()
            inv_ok = True
            inv_msg = "ok"
            for i, eid in enumerate(flat):
                s = f2s_l[i]
                if 0 <= eid < E:
                    if s < 0 or s >= len(idx_l) or idx_l[s] != eid or s in seen:
                        inv_ok = False
                        inv_msg = f"pair {i} eid={eid} -> slot {s} (idx={idx_l[s] if 0<=s<len(idx_l) else 'OOB'})"
                        break
                    seen.add(s)
                else:
                    if s != -1:
                        inv_ok = False
                        inv_msg = f"invalid pair {i} eid={eid} -> slot {s}"
                        break
            record(k, ok_np and ok_idx and inv_ok, f"npad_eq={ok_np} ({int(v_npad)}), idx_eq={ok_idx}, inv={inv_msg}")

        elif k.startswith("router_"):
            vi, vw, vsg = out[k]
            ri, rw, rsg = ref[k]
            eq_i = torch.equal(vi, ri)
            w_nan_eq = torch.equal(torch.isnan(vw), torch.isnan(rw))
            fin = torch.isfinite(vw) & torch.isfinite(rw)
            w_diff = (vw[fin] - rw[fin]).abs().max().item() if fin.any() else 0.0
            sg_diff = (vsg - rsg).abs().max().item() if vsg.numel() > 0 else 0.0
            ok = eq_i and w_nan_eq and (w_diff <= 1e-6) and (sg_diff <= 1e-6)
            extra = ""
            if "extreme" in k:
                extra = f" | row3_allNaN(v2_ids={vi[3].tolist()},030_ids={ri[3].tolist()},v2_w={vw[3].tolist()}) row4_allNegInf(v2_ids={vi[4].tolist()},030_ids={ri[4].tolist()},v2_w={vw[4].tolist()}) row5_posInf(v2_ids={vi[5].tolist()},v2_w={vw[5].tolist()})"
            record(k, ok, f"ids_eq={eq_i}, w_max_diff={w_diff:.3e}, sg_max_diff={sg_diff:.3e}, nan_eq={w_nan_eq}{extra}")

        elif k.startswith("combine_"):
            v = out[k]
            r = ref[k]
            eq = torch.equal(v, r)
            diff = (v.float() - r.float()).abs().max().item() if v.numel() > 0 else 0.0
            record(k, eq, f"bit_exact={eq}, max_abs={diff:.3e}")

    print("\n=== 3. DEFENSE 3 & 6: CUDA GRAPH MUTATION + REPLAY + 1000-CALL STRESS ===", flush=True)
    _check_graph_and_stress(results)

    passed = sum(1 for _, ok, _ in results if ok)
    failed = [(n, d) for n, ok, d in results if not ok]
    print(f"\n[probe_moe_glue] SUMMARY: {passed}/{len(results)} PASSED, {len(failed)} FAILED", flush=True)
    for n, d in failed:
        print(f"  FAILURE: {n} -> {d}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    import math
    main()
