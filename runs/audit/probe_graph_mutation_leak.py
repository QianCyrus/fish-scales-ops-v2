#!/usr/bin/env python3
"""Adversarial Probe 3 (Checklist F, G):
- Post-timing in-place input mutation + CUDA Graph replay (50 replays -> mutate ALL buffers in-place -> replay -> bit-identical vs fresh eager, x3 rounds)
  across ALL 4 dense routes + quantize_1x128_fp8 + moe_topk_from_logits + moe_build_sorted + moe_build_routing + moe_combine
- Eager / Graph / Shape / Cluster (C=1,2,3,4,5,6) 100-step interleaving with bit-exact check on every step
- 1000-call varying-address & varying-shape TMA descriptor / GPU+host memory leak stress test
  + 200-iteration fresh CUDA Graph capture/replay/destroy stress test
"""
from __future__ import annotations

import gc
import math
import os
import sys
import time
import traceback

import torch

V2_PY = os.environ.get("FSO_V2_PY", "/home/aniya/fso_v2_h200/python")
if V2_PY not in sys.path:
    sys.path.insert(0, V2_PY)

import fish_scales_ops as fso
from fish_scales_ops._core.device_ctx import get_device_ctx
from fish_scales_ops._ops import _dense_sm90 as d90


def identify_route(M: int, N: int, K: int, ctx) -> tuple[str, str]:
    sms = max(1, ctx.sm_count)
    cap1, cap2 = ctx.sm90_cluster_caps()
    mode = d90._sm90_splitk_mode()
    forced_s = d90._sm90_splitk_s_override()
    p2 = d90._pick_splitk2(M, N, K, sms, cap1, mode, forced_s, False)
    if p2 is not None:
        return "splitk2", p2[0]
    p1 = d90._pick_splitk1(M, N, K, sms, cap1, cap2, mode, forced_s, False)
    if p1 is not None:
        return "splitk1", p1[0]
    ps = d90._pick_swapab_c1(M, N, K, sms, 0, 0)
    if ps is not None:
        return "swapab_c1", ps[0]
    pn = d90._pick_normal_cached(M, N, K, sms)
    return "normal", pn[0]


def get_rss_mb() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            rss_pages = int(f.read().split()[1])
        return rss_pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except Exception:
        return -1.0


def make_dense_inputs(M: int, N: int, K: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn((M, K), device="cuda", generator=g) * 0.15).bfloat16()
    w = (torch.randn((N, K), device="cuda", generator=g) / math.sqrt(K)).bfloat16()
    dw = fso.dense.prepare_weight(w, format="bsfp8")
    xq, sx = fso.dense.quantize_activation(x)
    bias = (torch.randn((N,), device="cuda", generator=g) * 0.1).bfloat16()
    res = (torch.randn((M, N), device="cuda", generator=g) * 0.1).bfloat16()
    return x, xq, sx, dw, bias, res


def run_part_3a_mutation_replay():
    print("\n" + "=" * 80)
    print("PART 3A: Post-Timing In-Place Mutation + CUDA Graph Replay (50 replays -> mutate ALL inputs -> bit-exact)")
    print("=" * 80, flush=True)
    ctx = get_device_ctx(torch.device("cuda"))
    failures = []

    dense_cases = [
        # Normal routes (C=1, C=2, narrow-M 16x160)
        ("normal_16x160", 16, 19456, 2560),
        ("normal_64x128", 128, 2560, 4096),
        ("normal_128", 512, 2560, 4096),
        ("normal_c2x1", 1024, 2560, 4096),
        ("normal_256x128_c1x2", 1024, 6144, 2560),
        # Swap-AB C=1
        ("swapab_7_1280_1280", 7, 1280, 1280),
        ("swapab_16_6144_2560", 16, 6144, 2560),
        ("swapab_40_2048_1280", 40, 2048, 1280),
        # Split-K 1-WG
        ("splitk1_1_2048_512", 1, 2048, 512),
        ("splitk1_16_2560_4096", 16, 2560, 4096),
        ("splitk1_16_2560_9728", 16, 2560, 9728),
        ("splitk1_40_2560_4096", 40, 2560, 4096),
        # Split-K 2-WG TH & WH
        ("splitk2_th_78_1280_7680", 78, 1280, 7680),
        ("splitk2_th_96_2048_4096", 96, 2048, 4096),
        ("splitk2_wh_72_2560_9216", 72, 2560, 9216),
        ("splitk2_th_117_1280_7680", 117, 1280, 7680),
    ]

    for idx, (label, M, N, K) in enumerate(dense_cases):
        rt, kn = identify_route(M, N, K, ctx)
        for path_mode in ("bf16x", "prequant_2b"):
            try:
                x, xq, sx, dw, bias, res = make_dense_inputs(M, N, K, seed=3000 + idx * 10)
                s = torch.cuda.Stream()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    if path_mode == "bf16x":
                        y_g = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
                    else:
                        y_g = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, residual=res, activation="gelu_erf")

                # Simulate 50 timing replays!
                for _ in range(50):
                    g.replay()
                torch.cuda.synchronize()
                y_pre = y_g.clone()

                # Verify pre-mutation matches eager
                ref_pre = (
                    fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
                    if path_mode == "bf16x"
                    else fso.dense.linear(xq, dw, x_scale=sx, bias=bias, residual=res, activation="gelu_erf")
                )
                if not torch.equal(y_pre.view(torch.int16), ref_pre.view(torch.int16)):
                    failures.append(f"PRE_MUT_MISMATCH {label}({rt}:{kn}) {path_mode}")

                # 3 rounds of FULL IN-PLACE MUTATION of EVERY input buffer (x/xq/sx, w, sw, bias, res)!
                for rnd in range(3):
                    x_n, xq_n, sx_n, dw_n, b_n, r_n = make_dense_inputs(M, N, K, seed=9000 + idx * 100 + rnd)
                    x.copy_(x_n)
                    xq.copy_(xq_n)
                    sx.copy_(sx_n)
                    dw.weight.copy_(dw_n.weight)
                    dw.scale.copy_(dw_n.scale)
                    bias.copy_(b_n)
                    res.copy_(r_n)
                    y_g.fill_(float("nan"))
                    torch.cuda.synchronize()

                    g.replay()
                    torch.cuda.synchronize()

                    ref_mut = (
                        fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
                        if path_mode == "bf16x"
                        else fso.dense.linear(xq, dw, x_scale=sx, bias=bias, residual=res, activation="gelu_erf")
                    )
                    torch.cuda.synchronize()

                    if not torch.equal(y_g.view(torch.int16), ref_mut.view(torch.int16)):
                        ndiff = (y_g.view(torch.int16) != ref_mut.view(torch.int16)).sum().item()
                        failures.append(f"MUT_REPLAY_MISMATCH {label}({rt}:{kn}) {path_mode} rnd={rnd}: {ndiff}/{y_g.numel()} differ")
                        break
                    if torch.equal(y_g.view(torch.int16), y_pre.view(torch.int16)):
                        failures.append(f"MUT_STALE_OUTPUT {label}({rt}:{kn}) {path_mode} rnd={rnd}: output unchanged after mutation!")
                        break
                    y_pre = y_g.clone()

                del g, y_g, x, xq, sx, dw, bias, res
            except Exception as e:
                failures.append(f"DENSE_MUT_CRASH {label}({rt}:{kn}) {path_mode}: {type(e).__name__}: {e}")
                traceback.print_exc()

    print(f"  Dense routes mutation replay ({len(dense_cases)} shapes x 2 paths x 3 mutation rounds): failures so far={len(failures)}", flush=True)

    # Non-GEMM ops: quantize_1x128_fp8, dense.quantize_activation, moe_topk_from_logits, moe_build_sorted, moe_build_routing, moe_combine
    T = torch.ops.fish_scales_ops

    # 1) quantize_1x128_fp8 (lanes K=512 and fallback K=640) + quantize_activation
    for tag, K_q in (("lanes_512", 512), ("fallback_640", 640)):
        x = (torch.randn(33, K_q, device="cuda") * 0.2).bfloat16()
        s = torch.cuda.Stream()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            q1, s1 = fso.compat.quantize_1x128_fp8(x, use_ue8m0=False)
            qa, sa = fso.dense.quantize_activation(x)
        for _ in range(50):
            g.replay()
        torch.cuda.synchronize()
        q1_pre = q1.clone()
        x_new = (torch.randn(33, K_q, device="cuda") * 0.3 + 0.5).bfloat16()
        x.copy_(x_new)
        q1.fill_(0)
        qa.fill_(0)
        s1.fill_(float("nan"))
        sa.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        rq1, rs1 = fso.compat.quantize_1x128_fp8(x, use_ue8m0=False)
        rqa, rsa = fso.dense.quantize_activation(x)
        if not torch.equal(q1.view(torch.uint8), rq1.view(torch.uint8)) or torch.equal(q1.view(torch.uint8), q1_pre.view(torch.uint8)):
            failures.append(f"MUT_QUANT_1X128_{tag}")
        if not torch.equal(qa.view(torch.uint8), rqa.view(torch.uint8)) or not torch.equal(sa.contiguous().view(torch.int32), rsa.contiguous().view(torch.int32)):
            failures.append(f"MUT_QUANT_ACT_{tag}")

    # 2) moe_topk_from_logits (E=64 reg128, E=256 reg256, E=512 smem)
    for E_t in (64, 256, 512):
        M_t = 64
        lg = torch.randn(M_t, E_t + 1, device="cuda", dtype=torch.bfloat16)
        nv = torch.tensor([M_t - 5], dtype=torch.int32, device="cuda")
        emap = torch.arange(E_t + 1, dtype=torch.int32, device="cuda")
        emap[E_t] = -1
        s = torch.cuda.Stream()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            ids_g, w_g, sg_g = fso.compat.moe_topk_from_logits(
                lg, 8, renormalize=True, with_shared_gate=True, num_token_non_padded=nv, expert_map=emap
            )
        for _ in range(50):
            g.replay()
        torch.cuda.synchronize()
        ids_pre = ids_g.clone()
        lg.copy_(torch.randn(M_t, E_t + 1, device="cuda", dtype=torch.bfloat16))
        nv.fill_(M_t - 17)
        emap[:E_t].copy_(torch.randperm(E_t, dtype=torch.int32, device="cuda"))
        ids_g.fill_(-99)
        w_g.fill_(float("nan"))
        sg_g.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        r_ids, r_w, r_sg = fso.compat.moe_topk_from_logits(
            lg, 8, renormalize=True, with_shared_gate=True, num_token_non_padded=nv, expert_map=emap
        )
        if not (torch.equal(ids_g, r_ids) and torch.equal(w_g.view(torch.int32), r_w.view(torch.int32)) and torch.equal(sg_g.view(torch.int32), r_sg.view(torch.int32))):
            failures.append(f"MUT_MOE_TOPK_E{E_t}")
        if torch.equal(ids_g, ids_pre):
            failures.append(f"MUT_MOE_TOPK_STALE_E{E_t}")

    # 3) moe_build_sorted (R<=2048 AND R>2048 private) + moe_combine_sorted
    for M_s, E_s in ((32, 128), (520, 128)):
        tk = 8
        H = 512
        ids = torch.randint(0, E_s, (M_s, tk), dtype=torch.int32, device="cuda")
        tw = torch.softmax(torch.randn(M_s, tk, device="cuda", dtype=torch.float32), dim=-1)
        # Pre-compute p_max
        R = M_s * tk
        p_max = ((R + min(R, E_s) * 63 + 63) // 64) * 64
        dn = (torch.randn(p_max, H, device="cuda") * 0.2).bfloat16()
        bias = (torch.randn(M_s, H, device="cuda") * 0.1).bfloat16()
        bscale = torch.rand(M_s, device="cuda", dtype=torch.float32) + 0.5
        s = torch.cuda.Stream()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            se_g, fts_g, np_g = fso.compat.moe_build_sorted(ids, E_s, 64)
            out_g = fso.compat.moe_combine(dn.view(1, p_max, H), fts_g, tw, bias=bias, bias_scale=bscale)
        for _ in range(50):
            g.replay()
        torch.cuda.synchronize()
        out_pre = out_g.clone()

        # Mutate ALL buffers in-place (including making some rows masked -1!)
        new_ids = torch.randint(0, E_s, (M_s, tk), dtype=torch.int32, device="cuda")
        new_ids[::4, :] = -1
        ids.copy_(new_ids)
        tw.copy_(torch.softmax(torch.randn(M_s, tk, device="cuda", dtype=torch.float32), dim=-1))
        dn.copy_((torch.randn(p_max, H, device="cuda") * 0.3).bfloat16())
        bias.copy_((torch.randn(M_s, H, device="cuda") * 0.2).bfloat16())
        bscale.copy_(torch.rand(M_s, device="cuda", dtype=torch.float32) + 0.1)
        out_g.fill_(float("nan"))
        np_g.fill_(-1)
        g.replay()
        torch.cuda.synchronize()

        # Verify padded_len + combine exactness (note flat_to_sorted ordering within an expert is atomic so compare via exact ref!)
        # For deterministic check of moe_combine, pass fts_g directly to eager moe_combine!
        ref_out = fso.compat.moe_combine(dn.view(1, p_max, H), fts_g, tw, bias=bias, bias_scale=bscale)
        torch.cuda.synchronize()
        if not torch.equal(out_g.view(torch.int16), ref_out.view(torch.int16)):
            failures.append(f"MUT_MOE_SORTED_COMBINE_M{M_s}")
        if torch.equal(out_g.view(torch.int16), out_pre.view(torch.int16)):
            failures.append(f"MUT_MOE_SORTED_STALE_M{M_s}")
        # Verify np_g matches exact padded count of new_ids!
        flat_new = new_ids.reshape(-1).cpu().tolist()
        cnt = [0] * E_s
        for e in flat_new:
            if 0 <= e < E_s:
                cnt[e] += 1
        want_pad = sum(((c + 63) // 64) * 64 for c in cnt if c > 0)
        if int(np_g.item()) != want_pad:
            failures.append(f"MUT_MOE_SORTED_PADLEN_M{M_s}: got={int(np_g.item())} != want={want_pad}")

    # 4) moe_build_routing (multi-CTA n_pairs >= 4096)
    M_r, E_r, tk_r = 600, 128, 8
    ids_r = torch.randint(0, E_r, (M_r, tk_r), dtype=torch.int32, device="cuda")
    s = torch.cuda.Stream()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        mm_g, rm_g, sof_g, ste_g, _, _ = T.moe_build_routing(ids_r, E_r, M_r, True, [], None)
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    new_ids_r = torch.randint(0, E_r, (M_r, tk_r), dtype=torch.int32, device="cuda")
    new_ids_r[:, 0] = -1
    ids_r.copy_(new_ids_r)
    mm_g.fill_(-1)
    g.replay()
    torch.cuda.synchronize()
    valid_r = new_ids_r[new_ids_r >= 0].long()
    want_mm = torch.bincount(valid_r, minlength=E_r).to(torch.int32).clamp_max(M_r)
    if not torch.equal(mm_g, want_mm):
        failures.append(f"MUT_MOE_ROUTING_MULTI_MISMATCH")

    print(f"PART 3A total failures: {len(failures)}")
    for f in failures[:20]:
        print("  FAIL:", f)
    return failures


def run_part_3b_interleaving():
    print("\n" + "=" * 80)
    print("PART 3B: Eager / Graph / Shape / Cluster (C=1,2,3,4,5,6) 100-Step Interleaving")
    print("=" * 80, flush=True)
    ctx = get_device_ctx(torch.device("cuda"))
    failures = []

    # Build a pool of workloads across C=1,2,3,4,5,6
    pool_specs = [
        ("C1_swapab", 16, 6144, 2560),
        ("C1_normal", 512, 2560, 4096),
        ("C2_normal_c1x2", 1024, 6144, 2560),
        ("C2_splitk1", 16, 4096, 4096),
        ("C3_splitk1", 16, 2560, 4096),
        ("C4_splitk1", 16, 1280, 4096),
        ("C5_splitk2_th", 78, 1280, 7680),
        ("C5_splitk2_wh", 72, 2560, 9216),
        ("C6_splitk2_th", 96, 1024, 4096),
    ]
    graphs = []
    eager_items = []
    for idx, (tag, M, N, K) in enumerate(pool_specs):
        rt, kn = identify_route(M, N, K, ctx)
        print(f"  Pool[{idx}] {tag:16s} ({M:4d},{N:4d},{K:4d}) -> [{rt:9s}] {kn}")
        x, xq, sx, dw, b, r = make_dense_inputs(M, N, K, seed=11000 + idx)
        ref = fso.dense.linear(x, dw, bias=b, residual=r, activation="gelu_erf").clone()
        s = torch.cuda.Stream()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out = fso.dense.linear(x, dw, bias=b, residual=r, activation="gelu_erf")
        graphs.append((tag, g, out, ref, x, dw, b, r))
        # Separate tensors for eager calls
        xe, _, _, dwe, be, re = make_dense_inputs(M, N, K, seed=12000 + idx)
        ref_e = fso.dense.linear(xe, dwe, bias=be, residual=re, activation="gelu_erf").clone()
        eager_items.append((tag, xe, dwe, be, re, ref_e))

    torch.cuda.synchronize()
    for step in range(100):
        idx_g = (step * 7 + 3) % len(graphs)
        idx_e = (step * 5 + 1) % len(eager_items)
        tag_g, g, out_g, ref_g, _, _, _, _ = graphs[idx_g]
        tag_e, xe, dwe, be, re, ref_e = eager_items[idx_e]

        if step % 2 == 0:
            out_g.fill_(float("nan"))
            g.replay()
            y_e = fso.dense.linear(xe, dwe, bias=be, residual=re, activation="gelu_erf")
        else:
            y_e = fso.dense.linear(xe, dwe, bias=be, residual=re, activation="gelu_erf")
            out_g.fill_(float("nan"))
            g.replay()
        torch.cuda.synchronize()

        if not torch.equal(out_g.view(torch.int16), ref_g.view(torch.int16)):
            failures.append(f"INTERLEAVE_GRAPH_FAIL step={step} {tag_g}")
            break
        if not torch.equal(y_e.view(torch.int16), ref_e.view(torch.int16)):
            failures.append(f"INTERLEAVE_EAGER_FAIL step={step} {tag_e}")
            break

    print(f"PART 3B (100 interleaved steps across C=1..6): failures={len(failures)}")
    return failures


def run_part_3c_1000_call_tma_leak():
    print("\n" + "=" * 80)
    print("PART 3C: 1000-Call Varying-Address & Varying-Shape TMA Descriptor / Memory Leak Stress Test")
    print("=" * 80, flush=True)
    ctx = get_device_ctx(torch.device("cuda"))
    failures = []

    rotating_shapes = [
        ("normal_c1", 128, 2560, 1024),
        ("normal_c2", 1024, 2560, 1024),
        ("swapab_c1", 16, 2048, 1024),
        ("splitk1_c3", 16, 2560, 4096),
        ("splitk2_th", 78, 1280, 4096),
        ("splitk2_wh", 72, 2560, 8192),
        ("normal_16x160", 16, 16384, 512),
    ]
    for tag, M, N, K in rotating_shapes:
        rt, kn = identify_route(M, N, K, ctx)
        print(f"  Rotating shape {tag:14s} ({M:4d},{N:5d},{K:4d}) -> [{rt:9s}] {kn}")

    # Baseline memory after warmup of 1 call per shape
    for tag, M, N, K in rotating_shapes:
        x, _, _, dw, b, r = make_dense_inputs(M, N, K, seed=42)
        _ = fso.dense.linear(x, dw, bias=b, residual=r, activation="gelu_erf")
        del x, dw, b, r
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    base_alloc = torch.cuda.memory_allocated()
    base_resv = torch.cuda.memory_reserved()
    base_rss = get_rss_mb()
    print(f"  Baseline: gpu_alloc={base_alloc/1e6:.2f} MB, gpu_reserved={base_resv/1e6:.2f} MB, host_rss={base_rss:.1f} MB", flush=True)

    # Keep a sliding window of 16 previous allocations + random-sized bump buffers to defeat caching-allocator address reuse!
    ring = []
    uniq_x_ptrs = set()
    uniq_w_ptrs = set()
    uniq_y_ptrs = set()
    call_times_ms = []
    check_calls = {1, 250, 500, 699, 700, 701, 750, 1000}
    mem_snapshots = []

    for i in range(1, 1001):
        tag, M, N, K = rotating_shapes[(i - 1) % len(rotating_shapes)]
        # Small random bump tensor forces allocator to shift pointer addresses!
        bump = torch.empty(((i * 997) % 8192) + 256, dtype=torch.int32, device="cuda")

        g = torch.Generator(device="cuda").manual_seed(50000 + i)
        if i in check_calls:
            # Use exact integer FP8 inputs on check calls so we can verify bit-identical vs FP64!
            kb, nb, mp = K // 128, (N + 127) // 128, (M + 3) & ~3
            xq = torch.randint(-2, 3, (M, K), device="cuda", generator=g, dtype=torch.int32).to(torch.float8_e4m3fn)
            wq = torch.randint(-2, 3, (N, K), device="cuda", generator=g, dtype=torch.int32).to(torch.float8_e4m3fn)
            sx_km = torch.pow(2.0, torch.randint(-2, 1, (kb, mp), device="cuda", generator=g, dtype=torch.int32).float())
            if mp > M:
                sx_km[:, M:] = 0.0
            sx = sx_km.t()
            sw = torch.pow(2.0, torch.randint(-2, 1, (nb, kb), device="cuda", generator=g, dtype=torch.int32).float())
            dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
            bias = (torch.randint(-8, 9, (N,), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()
            res = (torch.randint(-8, 9, (M, N), device="cuda", generator=g, dtype=torch.int32).float() / 4.0).bfloat16()

            t0 = time.perf_counter()
            y = fso.dense.linear(xq, dw, x_scale=sx, bias=bias, residual=res)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            call_times_ms.append((t1 - t0) * 1000.0)

            x64 = (xq.double().view(M, kb, 128) * sx[:M, :].double().unsqueeze(2)).view(M, K)
            w64 = (wq.double().view(N, kb, 128) * sw.double().repeat_interleave(128, dim=0)[:N, :].unsqueeze(2)).view(N, K)
            ref = (x64 @ w64.t() + bias.double().unsqueeze(0) + res.double()).bfloat16()
            ok = torch.equal(y.view(torch.int16), ref.view(torch.int16))
            print(f"  Check call #{i:4d} ({tag:14s}, ptr_x=0x{xq.data_ptr():x}): bit_exact_vs_fp64={ok}", flush=True)
            if not ok:
                failures.append(f"TMA_1000_CHECK_FAIL call={i} {tag}")
            uniq_x_ptrs.add(xq.data_ptr())
            uniq_w_ptrs.add(dw.weight.data_ptr())
            uniq_y_ptrs.add(y.data_ptr())
            ring.append((bump, xq, sx, dw, bias, res, y))
        else:
            x = torch.empty((M, K), dtype=torch.bfloat16, device="cuda").uniform_(-0.2, 0.2)
            wq = torch.randint(-2, 3, (N, K), device="cuda", generator=g, dtype=torch.int32).to(torch.float8_e4m3fn)
            sw = torch.ones(((N + 127) // 128, K // 128), dtype=torch.float32, device="cuda")
            dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
            bias = torch.zeros((N,), dtype=torch.bfloat16, device="cuda")
            res = torch.zeros((M, N), dtype=torch.bfloat16, device="cuda")

            t0 = time.perf_counter()
            y = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            call_times_ms.append((t1 - t0) * 1000.0)

            uniq_x_ptrs.add(x.data_ptr())
            uniq_w_ptrs.add(dw.weight.data_ptr())
            uniq_y_ptrs.add(y.data_ptr())
            ring.append((bump, x, dw, bias, res, y))

        if len(ring) > 16:
            ring.pop(0)

        if i % 250 == 0:
            ring.clear()
            gc.collect()
            alloc_now = torch.cuda.memory_allocated()
            resv_now = torch.cuda.memory_reserved()
            rss_now = get_rss_mb()
            mem_snapshots.append((i, alloc_now, resv_now, rss_now))
            print(f"  After {i:4d} calls (ring cleared): gpu_alloc={alloc_now/1e6:.2f} MB, gpu_reserved={resv_now/1e6:.2f} MB, host_rss={rss_now:.1f} MB", flush=True)

    ring.clear()
    gc.collect()
    torch.cuda.empty_cache()
    end_alloc = torch.cuda.memory_allocated()
    end_resv = torch.cuda.memory_reserved()
    end_rss = get_rss_mb()

    first100 = sorted(call_times_ms[:100])
    last100 = sorted(call_times_ms[-100:])
    med_first, p95_first = first100[50], first100[95]
    med_last, p95_last = last100[50], last100[95]
    print(f"  Unique data_ptrs across 1000 calls: x={len(uniq_x_ptrs)}, w={len(uniq_w_ptrs)}, y={len(uniq_y_ptrs)}")
    print(f"  Wall-time stability: first100 med={med_first:.3f}ms p95={p95_first:.3f}ms | last100 med={med_last:.3f}ms p95={p95_last:.3f}ms")
    print(f"  Final (after empty_cache): gpu_alloc={end_alloc/1e6:.2f} MB (delta={(end_alloc-base_alloc)/1e6:+.2f} MB), "
          f"gpu_reserved={end_resv/1e6:.2f} MB, host_rss={end_rss:.1f} MB (delta={end_rss-base_rss:+.1f} MB)")

    if end_alloc - base_alloc > 1024 * 1024:  # > 1 MB unfreed GPU tensor memory
        failures.append(f"GPU_ALLOC_LEAK delta={(end_alloc - base_alloc)/1e6:.2f} MB")
    if end_rss > 0 and base_rss > 0 and (end_rss - base_rss) > 100.0:  # > 100 MB host RSS growth
        failures.append(f"HOST_RSS_LEAK delta={end_rss - base_rss:.1f} MB")
    if med_last > med_first * 1.5 + 0.5:
        failures.append(f"PERF_DEGRADATION first100_med={med_first:.3f}ms -> last100_med={med_last:.3f}ms")

    # Bonus: 200-iteration fresh CUDA Graph capture + replay + destroy with fresh pointers!
    print("  Running 200 fresh CUDA Graph capture/replay/destroy cycles with fresh addresses...", flush=True)
    rss_g0 = get_rss_mb()
    alloc_g0 = torch.cuda.memory_allocated()
    g_ring = []
    for gi in range(200):
        tag, M, N, K = rotating_shapes[gi % len(rotating_shapes)]
        bump = torch.empty(((gi * 1009) % 4096) + 128, dtype=torch.int32, device="cuda")
        x = torch.empty((M, K), dtype=torch.bfloat16, device="cuda").uniform_(-0.2, 0.2)
        wq = torch.ones((N, K), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
        sw = torch.ones(((N + 127) // 128, K // 128), dtype=torch.float32, device="cuda")
        dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
        s = torch.cuda.Stream()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s):
            yg = fso.dense.linear(x, dw)
        gr.replay()
        torch.cuda.synchronize()
        if gi in (0, 99, 199):
            ref = fso.dense.linear(x, dw)
            torch.cuda.synchronize()
            if not torch.equal(yg.view(torch.int16), ref.view(torch.int16)):
                failures.append(f"GRAPH_CYCLE_MISMATCH gi={gi} {tag}")
        g_ring.append((bump, x, dw, yg, gr))
        if len(g_ring) > 8:
            g_ring.pop(0)
    g_ring.clear()
    gc.collect()
    torch.cuda.empty_cache()
    rss_g1 = get_rss_mb()
    alloc_g1 = torch.cuda.memory_allocated()
    print(f"  200-Graph-Cycle done: gpu_alloc delta={(alloc_g1-alloc_g0)/1e6:+.2f} MB, host_rss delta={rss_g1-rss_g0:+.1f} MB", flush=True)
    if alloc_g1 - alloc_g0 > 2 * 1024 * 1024:
        failures.append(f"GRAPH_CYCLE_GPU_LEAK delta={(alloc_g1-alloc_g0)/1e6:.2f} MB")

    print(f"PART 3C total failures: {len(failures)}")
    return failures


def main():
    all_f = {}
    for name, fn in (
        ("3A_mutation_replay", run_part_3a_mutation_replay),
        ("3B_interleaving", run_part_3b_interleaving),
        ("3C_1000_call_tma_leak", run_part_3c_1000_call_tma_leak),
    ):
        try:
            all_f[name] = fn()
        except Exception:
            traceback.print_exc()
            all_f[name] = ["EXCEPTION"]

    print("\n" + "=" * 80)
    print("PROBE 3 SUMMARY")
    print("=" * 80)
    for k, v in all_f.items():
        print(f"  {k:24s}: {'PASS (0 failures)' if not v else f'FAIL ({len(v)} issues)'}")
    return 0 if all(not v for v in all_f.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
