"""Round-3 Adversarial Audit Probe — Group 2: SM120 MoE EP=2 Kernels.

Probes:
  1. Isolated subprocess crash repro: moe_topk_from_logits with expert_map on
     all-(-inf) / all-NaN rows (expert_map[0x7FFFFFFF] OOB illegal memory access!).
  2. 8-CTA Cluster DSMEM routing (moe_build_routing_compact_cluster_sm120) + cta256 +
     multi: P={0,1,128,129,1024,1025,8192,8193,65536}, G={1,2,128,256,257,512},
     all-(-1), single-hot-expert (65,536 pairs to 1 expert), duplicate/unsorted IDs,
     verified against exact CPU ground truth.
  3. WS 3D TMA Decode (BM=16, BN=64), Mid-32 (BM=32, BN=128), Prefill (BM=128, BN=128)
     via fso.moe.layer vs pure FP64 reference across tail M={1,3,4,15,16,17,31,32,33,128,256},
     odd K/N multiples of 128, Round-2 Bug #3 duplicate-expert regression, all-(-1), OOD.
  4. quantize_1x32_grouped_gather empty-token skip & 0x7F/0xFF NaN poison leak check
     into moe_grouped masked & compact kernels (bucket=512, live=1; topk=1,8,32,33).
  5. CUDA Graph in-place routing mutation (sparse -> all-hot -> all-(-1) -> OOD) +
     1,000-call varying-shape TMA descriptor / VRAM leak check.
"""
from __future__ import annotations

import gc
import subprocess
import sys

import torch
import fish_scales_ops as fso


def compare(out: torch.Tensor, ref64: torch.Tensor) -> dict:
    o64 = out.to(torch.float64)
    finite_out = bool(torch.isfinite(o64).all().item())
    if not finite_out:
        return {"finite": False, "cos": float("nan"), "rel_l2": float("nan"), "max_abs": float("nan")}
    diff = (o64 - ref64).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    rn = float(ref64.norm().item())
    on = float(o64.norm().item())
    if rn == 0.0 and on == 0.0:
        return {"finite": True, "cos": 1.0, "rel_l2": 0.0, "max_abs": 0.0}
    if rn == 0.0 or on == 0.0:
        return {"finite": True, "cos": 0.0, "rel_l2": float("inf"), "max_abs": max_abs}
    cos = float(torch.dot(o64.reshape(-1), ref64.reshape(-1)).item() / (on * rn))
    rel_l2 = float((o64 - ref64).norm().item() / rn)
    return {"finite": True, "cos": cos, "rel_l2": rel_l2, "max_abs": max_abs}


def ref_moe_layer_fp64(
    x: torch.Tensor,
    w13_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
) -> torch.Tensor:
    # Pure FP64 SwiGLU MoE reference on exact BF16 inputs/weights
    M, H = x.shape
    G, N2, _ = w13_bf16.shape
    I = N2 // 2
    x64 = x.to(torch.float64)
    w13_64 = w13_bf16.to(torch.float64)
    w2_64 = w2_bf16.to(torch.float64)
    ids = topk_ids.cpu().tolist()
    ws = topk_w.to(torch.float64).cpu().tolist()
    out = torch.zeros(M, H, dtype=torch.float64, device=x.device)
    for t in range(M):
        acc = torch.zeros(H, dtype=torch.float64, device=x.device)
        xt = x64[t]
        for k_i, eid in enumerate(ids[t]):
            if eid < 0 or eid >= G:
                continue
            gu = torch.mv(w13_64[eid], xt)  # [2*I]
            g = gu[:I]
            u = gu[I:]
            act = (g / (1.0 + torch.exp(-g))) * u
            dn = torch.mv(w2_64[eid], act)
            acc = acc + ws[t][k_i] * dn
        out[t] = acc
    return out


def test_topk_expert_map_oob_crash():
    print("=== [1] moe_topk_from_logits + expert_map OOB Crash Repro (Isolated Subprocesses) ===")
    cases = [
        ("all_neginf_NO_map", "torch.full((4, 128), float('-inf'), device='cuda', dtype=torch.float32)", False),
        ("all_nan_NO_map", "torch.full((4, 128), float('nan'), device='cuda', dtype=torch.float32)", False),
        ("all_neginf_WITH_expert_map", "torch.full((4, 128), float('-inf'), device='cuda', dtype=torch.float32)", True),
        ("all_nan_WITH_expert_map", "torch.full((4, 128), float('nan'), device='cuda', dtype=torch.float32)", True),
        ("partial_valid_lt_topk_WITH_map", "torch.cat([torch.zeros((4, 2), device='cuda'), torch.full((4, 126), float('-inf'), device='cuda')], dim=1)", True),
    ]
    for name, expr, use_map in cases:
        code = f"""
import torch, fish_scales_ops as fso
logits = {expr}
emap = torch.cat([torch.arange(128, dtype=torch.int32, device='cuda'), torch.tensor([-1], dtype=torch.int32, device='cuda')]) if {use_map} else None
w, ids, sg = torch.ops.fish_scales_ops.moe_topk_from_logits(logits, 8, True, False, None, emap)
torch.cuda.synchronize()
print("OK ids0=", ids[0].cpu().tolist(), "w0=", [round(float(v), 4) if v==v else 'nan' for v in w[0].cpu().tolist()])
"""
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        out_line = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
        err_line = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else ""
        print(f"  {name:34s}: rc={res.returncode} stdout={out_line!r} stderr_tail={err_line[-140:]!r}")
    print()


def verify_routing_compact_cpu(
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    G: int,
    num_blocks: int,
    with_slots: bool = True,
    with_row_map: bool = True,
    with_tiles: bool = True,
) -> tuple[bool, str]:
    res = torch.ops.fish_scales_ops.moe_build_routing_compact(
        topk_ids, G, num_blocks,
        with_slots, with_row_map, topk_w,
        [], None, [], with_tiles,
    )
    torch.cuda.synchronize()
    (
        masked_m,
        blk0,
        slot_of_flat,
        slot_to_expert,
        _problem_shapes,
        _ptr_arrays,
        row_map,
        weight_of_slot,
        slot_sched,
        slot_tiles,
    ) = res

    flat_ids = topk_ids.reshape(-1).cpu()
    flat_w = topk_w.reshape(-1).cpu()
    P = flat_ids.numel()

    # Exact CPU ground truth counts
    valid_mask = (flat_ids >= 0) & (flat_ids < G)
    expected_m = torch.zeros(G, dtype=torch.int32)
    if valid_mask.any():
        expected_m.scatter_add_(0, flat_ids[valid_mask].long(), torch.ones(int(valid_mask.sum()), dtype=torch.int32))

    mm_cpu = masked_m.cpu()
    if not torch.equal(mm_cpu, expected_m):
        return False, f"masked_m mismatch: max_diff={(mm_cpu - expected_m).abs().max().item()}"

    # Check blk0 prefix sum of blocks (128-row blocks)
    blk0_cpu = blk0.cpu()
    expected_blks = (expected_m + 127) // 128
    expected_blk0 = torch.zeros(G + 1, dtype=torch.int32)
    expected_blk0[1:] = torch.cumsum(expected_blks, dim=0)
    if blk0_cpu.numel() >= G and not torch.equal(blk0_cpu[:G], expected_blk0[:G]):
        return False, f"blk0[:G] mismatch"
    if blk0_cpu.numel() >= G + 1 and int(blk0_cpu[G].item()) != int(expected_blk0[G].item()):
        return False, f"blk0[G] total blocks mismatch: got {blk0_cpu[G].item()} exp {expected_blk0[G].item()}"

    # Check slot_of_flat bijection & bounds + row_map + weight_of_slot
    sof = slot_of_flat.cpu()
    rm = row_map.cpu()
    wos = weight_of_slot.cpu()
    # Invalid entries must map to -1
    if (~valid_mask).any():
        if not bool((sof[~valid_mask] == -1).all().item()):
            return False, "invalid topk_ids (-1) did not map to slot -1"
    if valid_mask.any():
        v_idx = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
        v_e = flat_ids[v_idx].long()
        v_s = sof[v_idx].long()
        lo = (expected_blk0[v_e] * 128).long()
        hi = lo + expected_m[v_e].long()
        if not bool(((v_s >= lo) & (v_s < hi)).all().item()):
            return False, "slot_of_flat out of expert's [blk0*128, blk0*128 + masked_m) range"
        # Check uniqueness of slots (bijection!)
        uniq = torch.unique(v_s)
        if uniq.numel() != v_s.numel():
            return False, f"duplicate slots detected: unique={uniq.numel()} vs valid={v_s.numel()}"
        # Check row_map[slot] == tok_idx (flat_idx // topk) and weight_of_slot[slot] == flat_w[flat_idx]
        if with_row_map:
            topk_val = int(topk_ids.shape[1])
            if not torch.equal(rm[v_s].long(), v_idx // topk_val):
                return False, "row_map[slot] != flat_idx // topk"
            if not torch.equal(wos[v_s], flat_w[v_idx]):
                return False, "weight_of_slot[slot] != topk_w[flat_idx]"

    # Check slot_to_expert + slot_sched == [0, 0] + packed 64-row slot_tiles
    if with_slots:
        active_expected = int((expected_m > 0).sum().item())
        s2e = slot_to_expert.cpu()
        sched_cpu = slot_sched.cpu()
        if sched_cpu.numel() >= 2 and (int(sched_cpu[0].item()) != 0 or int(sched_cpu[1].item()) != 0):
            return False, f"slot_sched not zeroed: got {sched_cpu.tolist()}"
        exp_active = torch.nonzero(expected_m > 0, as_tuple=False).reshape(-1).to(torch.int32)
        if not torch.equal(s2e[:active_expected], exp_active):
            return False, f"slot_to_expert[:active] mismatch"
        if active_expected < G and not bool((s2e[active_expected:G] == -1).all().item()):
            return False, f"slot_to_expert[active:G] not padded with -1"
        if with_tiles:
            st = slot_tiles.cpu()
            tiles_cap = st.numel() - 1
            exp_tiles = []
            for e in range(G):
                cnt = int(expected_m[e].item())
                b0_e = int(expected_blk0[e].item())
                nt = (cnt + 63) // 64
                for kt in range(nt):
                    rr = min(64, cnt - kt * 64)
                    packed = ((b0_e << 1) + kt) | (e << 14) | ((rr - 1) << 24)
                    exp_tiles.append(packed)
            exp_total = min(len(exp_tiles), tiles_cap)
            if int(st[tiles_cap].item()) != exp_total:
                return False, f"slot_tiles[cap] mismatch: got {st[tiles_cap].item()} exp {exp_total}"
            if exp_total > 0:
                exp_t = torch.tensor(exp_tiles[:exp_total], dtype=torch.int32)
                if not torch.equal(st[:exp_total], exp_t):
                    return False, f"slot_tiles[:{exp_total}] packed values mismatch"
            if exp_total < tiles_cap and not bool((st[exp_total:tiles_cap] == -1).all().item()):
                return False, f"slot_tiles[{exp_total}:{tiles_cap}] not padded with -1"

    return True, f"OK active={int((expected_m > 0).sum().item())} total_blks={int(expected_blk0[G].item())}"


def test_cluster_and_routing_sweep():
    print("=== [2] 8-CTA Cluster DSMEM Routing + cta256 + multi Exact CPU Verification ===")
    gen = torch.Generator(device="cuda").manual_seed(31415)
    # Test exact boundaries for P (cluster triggers at P > 8192 & G <= 256) and G (multi at G > 256)
    routing_cases = [
        ("P0_G128", 0, 8, 128, "uniform"),
        ("P1_G1", 1, 1, 1, "uniform"),
        ("P128_G2", 16, 8, 2, "uniform"),
        ("P129_G128_odd", 43, 3, 128, "uniform"),
        ("P1024_G128", 128, 8, 128, "uniform"),
        ("P1025_G128", 205, 5, 128, "uniform"),
        ("P8192_G128_cta256_edge", 1024, 8, 128, "uniform"),
        ("P8193_G128_cluster_edge", 2731, 3, 128, "uniform"),
        ("P8193_G256_cluster_edge", 2731, 3, 256, "uniform"),
        ("P8193_G257_multi_edge", 2731, 3, 257, "uniform"),
        ("P65536_G128_cluster_uniform", 8192, 8, 128, "uniform"),
        ("P65536_G256_cluster_uniform", 8192, 8, 256, "uniform"),
        ("P65536_G128_cluster_all_neg1", 8192, 8, 128, "all_neg1"),
        ("P65536_G128_cluster_HOT_E0", 8192, 8, 128, "hot_0"),
        ("P65536_G256_cluster_HOT_last", 8192, 8, 256, "hot_last"),
        ("P65536_G128_cluster_dup_unsort", 8192, 8, 128, "dup_unsorted"),
        ("P65536_G128_cluster_50pct_ep2", 8192, 8, 128, "ep2_half"),
        ("P65536_G512_multi_HOT_E0", 8192, 8, 512, "hot_0"),
        ("P1024_G256_cta256_all_neg1", 128, 8, 256, "all_neg1"),
        ("P1024_G128_cta256_dup_unsort", 128, 8, 128, "dup_unsorted"),
    ]
    fails = 0
    for name, M, topk, G, mode in routing_cases:
        P = M * topk
        if mode == "uniform":
            ids = torch.randint(0, G, (M, topk), dtype=torch.int32, device="cuda", generator=gen)
        elif mode == "all_neg1":
            ids = torch.full((M, topk), -1, dtype=torch.int32, device="cuda")
        elif mode == "hot_0":
            ids = torch.zeros((M, topk), dtype=torch.int32, device="cuda")
        elif mode == "hot_last":
            ids = torch.full((M, topk), G - 1, dtype=torch.int32, device="cuda")
        elif mode == "dup_unsorted":
            # Deliberately unsorted + duplicate expert IDs inside every row + some -1s
            base = torch.tensor([G - 1, 0, G - 1, 7 % G, -1, 0, 7 % G, 3 % G][:topk], dtype=torch.int32, device="cuda")
            ids = base.unsqueeze(0).expand(M, topk).contiguous()
        elif mode == "ep2_half":
            ids = torch.randint(-G, G, (M, topk), dtype=torch.int32, device="cuda", generator=gen)
            ids = torch.where(ids < 0, torch.full_like(ids, -1), ids)
        w = torch.rand((M, topk), dtype=torch.float32, device="cuda", generator=gen)
        num_blocks = ((P + 127) // 128) + G
        ok, msg = verify_routing_compact_cpu(ids, w, G, num_blocks)
        if not ok:
            fails += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:30s} P={P:5d} G={G:3d} -> {msg}")
    print(f"  Summary: {len(routing_cases) - fails}/{len(routing_cases)} passed\n")


def test_moe_layer_fp64_sweep():
    print("=== [3] WS 3D TMA Decode/Mid32/Prefill fso.moe.layer vs Pure FP64 Reference ===")
    gen = torch.Generator(device="cuda").manual_seed(2026)

    # 3a. Qwen3.5-35B-A3B EP=2 exact expert shape (G=128, H=2048, I=512, topk=8) across Decode/Mid32/Prefill tails
    G, H, I, topk = 128, 2048, 512, 8
    w13 = (torch.randn(G, 2 * I, H, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05).contiguous()
    w2 = (torch.randn(G, H, I, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05).contiguous()
    experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")

    # Small M shapes where FP64 reference is fast + covers BM=16, BM=32, BM=128 paths
    test_specs = [
        ("M1_decode", 1, "uniform"),
        ("M3_odd_tail", 3, "uniform"),
        ("M4_R2BUG3_dup_hot0", 4, "dup_hot0"),
        ("M15_bm16_minus1", 15, "uniform"),
        ("M16_bm16_exact", 16, "uniform"),
        ("M17_bm16_plus1", 17, "uniform"),
        ("M31_bm32_minus1", 31, "uniform"),
        ("M32_bm32_exact", 32, "uniform"),
        ("M33_bm32_plus1", 33, "uniform"),
        ("M64_mid_hot0", 64, "hot0"),
        ("M64_all_neg1_ep2", 64, "all_neg1"),
        ("M128_prefill_ood", 128, "ood"),
        ("M256_prefill_sparse", 256, "ep2_half"),
    ]
    fails = 0
    for name, M, mode in test_specs:
        x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda", generator=gen)
        if mode == "ood":
            ch = torch.pow(2.0, torch.linspace(-6.0, 6.0, H, device="cuda")).to(torch.bfloat16)
            x = x * ch
        if mode == "uniform" or mode == "ood":
            ids = torch.stack([torch.randperm(G, device="cuda", generator=gen)[:topk] for _ in range(M)]).to(torch.int32)
        elif mode == "dup_hot0":
            # Round-2 Bug #3 exact trigger: M=4, topk=8 -> 32 pairs ALL on Expert 0 (> M=4!)
            ids = torch.zeros((M, topk), dtype=torch.int32, device="cuda")
        elif mode == "hot0":
            ids = torch.zeros((M, topk), dtype=torch.int32, device="cuda")
        elif mode == "all_neg1":
            ids = torch.full((M, topk), -1, dtype=torch.int32, device="cuda")
        elif mode == "ep2_half":
            ids = torch.randint(-G, G, (M, topk), dtype=torch.int32, device="cuda", generator=gen)
            ids = torch.where(ids < 0, torch.full_like(ids, -1), ids)
        tw = torch.softmax(torch.randn(M, topk, dtype=torch.float32, device="cuda", generator=gen), dim=-1)
        out = fso.moe.layer(x, experts, ids, tw)
        torch.cuda.synchronize()
        ref = ref_moe_layer_fp64(x, w13, w2, ids, tw)
        m = compare(out, ref)
        # Note: MXFP8 quantization introduces ~1-3% rel_l2 vs BF16 FP64 ref; all-(-1) must be exact 0.
        ok = m["finite"] and (m["cos"] >= 0.995 if mode != "all_neg1" else m["max_abs"] == 0.0)
        if not ok:
            fails += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:24s} M={M:3d} cos={m['cos']:.6f} rel_l2={m['rel_l2']:.5f} max_abs={m['max_abs']:.5f}")

    # 3b. Odd K/N multiples of 128 (H=384, I=128 and H=640, I=256)
    for (G2, H2, I2) in [(16, 384, 128), (16, 640, 256)]:
        w13_s = (torch.randn(G2, 2 * I2, H2, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.1).contiguous()
        w2_s = (torch.randn(G2, H2, I2, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.1).contiguous()
        exp_s = fso.moe.prepare_experts(w13_s, w2_s, format="mxfp8")
        for M in (1, 17, 33, 131):
            x = torch.randn(M, H2, dtype=torch.bfloat16, device="cuda", generator=gen)
            ids = torch.randint(0, G2, (M, 4), dtype=torch.int32, device="cuda", generator=gen)
            tw = torch.rand(M, 4, dtype=torch.float32, device="cuda", generator=gen)
            out = fso.moe.layer(x, exp_s, ids, tw)
            torch.cuda.synchronize()
            ref = ref_moe_layer_fp64(x, w13_s, w2_s, ids, tw)
            m = compare(out, ref)
            ok = m["finite"] and m["cos"] >= 0.995
            if not ok:
                fails += 1
            print(f"  [{'PASS' if ok else 'FAIL'}] odd_KN G={G2} H={H2} I={I2} M={M:3d} cos={m['cos']:.6f} rel_l2={m['rel_l2']:.5f}")
    print(f"  Summary: failures={fails}\n")


def test_gather_quant_poison_skip():
    print("=== [4] quantize_1x32_grouped_gather Empty-Token Skip & 0x7F/0xFF Poison Leak Probe ===")
    gen = torch.Generator(device="cuda").manual_seed(4242)
    for topk in (1, 8, 32, 33):
        for K in (128, 384, 2048):
            M_bucket, live, G = 512, 1, 16
            x = torch.randn(M_bucket, K, dtype=torch.bfloat16, device="cuda", generator=gen)
            # Only token 0 is live; tokens 1..511 have all -1 slots!
            slot_of_flat = torch.full((M_bucket * topk,), -1, dtype=torch.int32, device="cuda")
            # Map token 0's topk slots to arbitrary valid slots inside m_cap=64
            m_cap = 64
            used_slots = []
            for k in range(topk):
                e = k % G
                row_in_e = k // G
                slot = e * m_cap + row_in_e
                slot_of_flat[k] = slot
                used_slots.append(slot)

            # Allocate & POISON output buffers with NaN FP8 (0x7F) and max UE8M0 (0xFF)!
            x_q = torch.full((G * m_cap, K), 0x7F, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
            # Packed scale layout size: G * ((m_cap+127)//128)*128 * (K//32) bytes -> int32 = /4
            # Get exact packed shape from non-_out op first:
            ref_q_tmp, ref_s_tmp = torch.ops.fish_scales_ops.quantize_1x32_grouped_gather(x, slot_of_flat, topk, G, m_cap, True)
            packed = torch.full(ref_s_tmp.shape, -1, dtype=torch.int32, device="cuda")  # 0xFFFFFFFF!

            torch.ops.fish_scales_ops.quantize_1x32_grouped_gather_out(x, slot_of_flat, topk, G, m_cap, True, x_q, packed)
            torch.cuda.synchronize()

            # Check live slots are exact vs standalone quantize_1x32(x[:1])
            q0_ref, s0_ref = torch.ops.fish_scales_ops.quantize_1x32(x[:1], True)
            q0_bytes = q0_ref.view(torch.uint8)[0]
            xq_bytes = x_q.view(torch.uint8)
            live_ok = all(torch.equal(xq_bytes[s], q0_bytes) for s in used_slots)
            # Check dead slots still hold poison (verifying skip, not zeroing)
            dead_slot = m_cap - 1  # unused in expert 0
            dead_still_poison = bool((xq_bytes[dead_slot] == 0x7F).all().item())

            # Now feed POISONED (x_q, packed) directly into linear_mxfp8_grouped_masked!
            N = 256
            w_bf16 = (torch.randn(G, N, K, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05).contiguous()
            w_q, sw = fso.gemm.mxfp8.quantize_moe_weights_1x32_fp8(w_bf16, w13_interleave=False)
            masked_m = torch.zeros(G, dtype=torch.int32, device="cuda")
            for k in range(topk):
                masked_m[k % G] += 1

            out_m = torch.ops.fish_scales_ops.linear_mxfp8_grouped_masked(
                x_q.view(G, m_cap, K), w_q, packed, sw, masked_m, 1, 0, None, None
            )
            torch.cuda.synchronize()
            # Check valid rows are finite & accurate vs FP64 (NO NaN leak from adjacent 0x7F/0xFF dead rows!)
            leak_bad = 0
            for e in range(G):
                cnt = int(masked_m[e].item())
                if cnt > 0:
                    y_e = out_m[e, :cnt]
                    ref_e = torch.mv(w_bf16[e].to(torch.float64), x[0].to(torch.float64)).unsqueeze(0).expand(cnt, N)
                    mm = compare(y_e, ref_e)
                    if not mm["finite"] or mm["cos"] < 0.995:
                        leak_bad += 1
            print(
                f"  topk={topk:2d} K={K:4d}: live_exact={live_ok} dead_untouched_poison={dead_still_poison} "
                f"grouped_gemm_poison_leak_bad={leak_bad}"
            )
    print()


def test_graph_routing_mutation_and_leak():
    print("=== [5] CUDA Graph In-Place Routing Mutation + 1,000-Call TMA Descriptor Leak ===")
    gen = torch.Generator(device="cuda").manual_seed(8080)
    G, H, I, topk, M = 128, 2048, 512, 8, 64
    w13 = (torch.randn(G, 2 * I, H, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05).contiguous()
    w2 = (torch.randn(G, H, I, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05).contiguous()
    experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")

    x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda", generator=gen)
    ids = torch.randint(0, G, (M, topk), dtype=torch.int32, device="cuda", generator=gen)
    tw = torch.softmax(torch.randn(M, topk, dtype=torch.float32, device="cuda", generator=gen), dim=-1)

    # Warmup & capture
    for _ in range(3):
        out_ref = fso.moe.layer(x, experts, ids, tw)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = fso.moe.layer(x, experts, ids, tw)
    torch.cuda.synchronize()

    mutations = [
        ("sparse_uniform", torch.randint(0, G, (M, topk), dtype=torch.int32, device="cuda", generator=gen), 1.0),
        ("ALL_HOT_EXPERT_0", torch.zeros((M, topk), dtype=torch.int32, device="cuda"), 1.0),
        ("ALL_NEG1_EP2", torch.full((M, topk), -1, dtype=torch.int32, device="cuda"), 1.0),
        ("ALL_HOT_LAST_127", torch.full((M, topk), G - 1, dtype=torch.int32, device="cuda"), 1.0),
        ("OOD_100x_mixed", torch.randint(-G, G, (M, topk), dtype=torch.int32, device="cuda", generator=gen).clamp_min(-1), 100.0),
    ]
    mut_bad = 0
    for mname, new_ids, scale_x in mutations:
        new_ids = torch.where(new_ids < 0, torch.full_like(new_ids, -1), new_ids)
        x.copy_(torch.randn(M, H, dtype=torch.bfloat16, device="cuda", generator=gen) * scale_x)
        ids.copy_(new_ids)
        tw.copy_(torch.softmax(torch.randn(M, topk, dtype=torch.float32, device="cuda", generator=gen), dim=-1))
        g.replay()
        torch.cuda.synchronize()
        ref = ref_moe_layer_fp64(x, w13, w2, ids, tw)
        m = compare(out_g, ref)
        ok = m["finite"] and (m["max_abs"] == 0.0 if mname == "ALL_NEG1_EP2" else m["cos"] >= 0.995)
        if not ok:
            mut_bad += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] graph_mutate {mname:20s}: cos={m['cos']:.6f} rel_l2={m['rel_l2']:.5f} max_abs={m['max_abs']:.5f}")

    # 1,000-call varying-M TMA descriptor leak test
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    free0, _ = torch.cuda.mem_get_info()
    alloc0 = torch.cuda.memory_allocated()
    ms = [1, 3, 15, 16, 17, 31, 32, 33, 64, 128]
    xs = {m_i: torch.randn(m_i, H, dtype=torch.bfloat16, device="cuda", generator=gen) for m_i in ms}
    idss = {m_i: torch.randint(0, G, (m_i, topk), dtype=torch.int32, device="cuda", generator=gen) for m_i in ms}
    tws = {m_i: torch.full((m_i, topk), 1.0 / topk, dtype=torch.float32, device="cuda") for m_i in ms}
    # Warmup all M shapes once so caches/pools settle before baseline
    for m_i in ms:
        _ = fso.moe.layer(xs[m_i], experts, idss[m_i], tws[m_i])
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    free1, _ = torch.cuda.mem_get_info()
    alloc1 = torch.cuda.memory_allocated()
    for it in range(1000):
        m_i = ms[it % len(ms)]
        _ = fso.moe.layer(xs[m_i], experts, idss[m_i], tws[m_i])
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    free2, _ = torch.cuda.mem_get_info()
    alloc2 = torch.cuda.memory_allocated()
    print(
        f"  1000-call varying-M TMA leak check: graph_mut_bad={mut_bad} "
        f"driver_free_delta_MB={(free1 - free2) / 1e6:+.2f} "
        f"torch_alloc_delta_MB={(alloc2 - alloc1) / 1e6:+.2f}\n"
    )


if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)}, CUDA={torch.version.cuda}, FSO={fso.__version__}")
    test_topk_expert_map_oob_crash()
    test_cluster_and_routing_sweep()
    test_moe_layer_fp64_sweep()
    test_gather_quant_poison_skip()
    test_graph_routing_mutation_and_leak()
