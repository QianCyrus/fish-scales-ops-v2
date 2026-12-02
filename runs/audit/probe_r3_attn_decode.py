"""Round-3 Adversarial Audit Probe — Group 1: SM120 MXFP8 Attention Decode.

Probes:
  1. Pure FP64 dequantized SDPA reference across D={32,64,128,256} (D=256 2-warp Split-D),
     seq_len={0,1,31,32,33,63,65,127,129,513}, odd GQA={1,3,5,7,17,33},
     non-pow2 kv_split_k={1,3,5,7,16,32,33,48,64}, page_size={32,64}.
  2. High-dynamic-range OOD Q/K/V, channel-varying scales, and SM120 STG.E.NA/LDG.E.NA
     multi-run determinism torture (50 back-to-back split-K launches on D=256).
  3. Round-2 Bug #1 regression check (exponent-folded softmax cancellation & scale=0 NaN)
     on both D=128 and D=256, kv_split_k=1 and kv_split_k=4, including natural UE8M0 high scales.
  4. Self-resetting sync_counter (has_sync==2) torture: alternating seq_len=0/1/33/512,
     non-pow2 kv_split_k=7, 1,000x CUDA Graph replay with in-place OOD & seq_len mutation,
     alternating eager/graph on same DecodePagedPlan, and VRAM leak check.
  5. Raw-op edge cases: unaligned o_partial (has_sync=0) silent-drop verification and
     unaligned q_scales (in isolated subprocess).
"""
from __future__ import annotations

import gc
import math
import os
import subprocess
import sys

import torch
import fish_scales_ops as fso
from fish_scales_ops.attention.backends.sm120_mxfp8_decode import (
    DecodePagedPlan,
    mxfp8_decode_paged_fwd,
    quantize_kv_to_paged,
    quantize_q_grouped,
)


def dequant_q_fp64(q_fp8: torch.Tensor, q_scales: torch.Tensor, H_kv: int) -> torch.Tensor:
    B, H_q, D = q_fp8.shape
    gqa = H_q // H_kv
    n_kblk = D // 32
    qf = q_fp8.to(torch.float64).reshape(B, H_kv, gqa, n_kblk, 32)
    exp = q_scales.to(torch.int32) - 127
    sf = torch.pow(2.0, exp.to(torch.float64)).unsqueeze(2).unsqueeze(-1)
    return (qf * sf).reshape(B, H_q, D)


def dequant_kv_fp64(
    k_cache: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_cache: torch.Tensor,
    v_chan_scale: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # k_cache: [num_pages, page_size, H_kv, D]
    # v_cache: [num_pages, D, H_kv, page_size]
    num_pages, page_size, H_kv, D = k_cache.shape
    B = block_table.shape[0]
    max_seq = int(seq_lens.max().item()) if B > 0 else 0
    if max_seq == 0:
        return (
            torch.zeros(B, 0, H_kv, D, dtype=torch.float64, device=k_cache.device),
            torch.zeros(B, 0, H_kv, D, dtype=torch.float64, device=k_cache.device),
        )
    max_blk = (max_seq + page_size - 1) // page_size
    exp_k = k_chan_scale.to(torch.int32) - 127
    sfk = torch.pow(2.0, exp_k.to(torch.float64))  # [H_kv, D//32]
    vsc = v_chan_scale.to(torch.float64)  # [H_kv, D]

    K_out = torch.zeros(B, max_blk * page_size, H_kv, D, dtype=torch.float64, device=k_cache.device)
    V_out = torch.zeros(B, max_blk * page_size, H_kv, D, dtype=torch.float64, device=k_cache.device)
    for b in range(B):
        sl = int(seq_lens[b].item())
        nb = (sl + page_size - 1) // page_size
        for bi in range(nb):
            pg = int(block_table[b, bi].item())
            kp = k_cache[pg].to(torch.float64).reshape(page_size, H_kv, D // 32, 32)
            kp = (kp * sfk.unsqueeze(0).unsqueeze(-1)).reshape(page_size, H_kv, D)
            K_out[b, bi * page_size : (bi + 1) * page_size] = kp
            # v_cache[pg]: [D, H_kv, page_size] -> [page_size, H_kv, D]
            vp = v_cache[pg].to(torch.float64).permute(2, 1, 0) * vsc.unsqueeze(0)
            V_out[b, bi * page_size : (bi + 1) * page_size] = vp
    return K_out[:, :max_seq], V_out[:, :max_seq]


def ref_decode_fp64(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_cache: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_cache: torch.Tensor,
    v_chan_scale: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    B, H_q, D = q_fp8.shape
    H_kv = k_cache.shape[2]
    gqa = H_q // H_kv
    Q = dequant_q_fp64(q_fp8, q_scales, H_kv)  # [B, H_q, D]
    K, V = dequant_kv_fp64(k_cache, k_chan_scale, v_cache, v_chan_scale, block_table, seq_lens)
    out = torch.zeros(B, H_q, D, dtype=torch.float64, device=q_fp8.device)
    for b in range(B):
        sl = int(seq_lens[b].item())
        if sl <= 0:
            continue
        for hq in range(H_q):
            hkv = hq // gqa
            q_vec = Q[b, hq]  # [D]
            k_mat = K[b, :sl, hkv]  # [sl, D]
            v_mat = V[b, :sl, hkv]  # [sl, D]
            scores = torch.mv(k_mat, q_vec) * float(softmax_scale)
            m = scores.max()
            p = torch.exp(scores - m)
            p = p / p.sum()
            out[b, hq] = torch.mv(v_mat.t(), p)
    return out


def compare(out: torch.Tensor, ref64: torch.Tensor) -> dict:
    o64 = out.to(torch.float64)
    finite_out = bool(torch.isfinite(o64).all().item())
    finite_ref = bool(torch.isfinite(ref64).all().item())
    if not finite_out or not finite_ref:
        return {
            "finite_out": finite_out,
            "finite_ref": finite_ref,
            "nan_frac": float(torch.isnan(o64).float().mean().item()),
            "cos": float("nan"),
            "rel_l2": float("nan"),
            "max_abs": float("nan"),
        }
    diff = (o64 - ref64).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    ref_norm = float(ref64.norm().item())
    out_norm = float(o64.norm().item())
    if ref_norm == 0.0 and out_norm == 0.0:
        cos = 1.0
        rel_l2 = 0.0
    elif ref_norm == 0.0 or out_norm == 0.0:
        cos = 0.0
        rel_l2 = float("inf")
    else:
        cos = float(torch.dot(o64.reshape(-1), ref64.reshape(-1)).item() / (out_norm * ref_norm))
        rel_l2 = float((o64 - ref64).norm().item() / ref_norm)
    return {
        "finite_out": True,
        "finite_ref": True,
        "nan_frac": 0.0,
        "cos": cos,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
    }


def make_paged_case(
    B: int,
    H_kv: int,
    gqa: int,
    D: int,
    page_size: int,
    seq_lens_list: list[int],
    seed: int = 1234,
    ood_mode: str = "normal",
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    H_q = H_kv * gqa
    max_seq = max(seq_lens_list) if seq_lens_list else 0
    max_pages_per_b = max(1, (max_seq + page_size - 1) // page_size)
    S_alloc = max_pages_per_b * page_size

    q_bf16 = torch.randn(B, H_q, D, device="cuda", dtype=torch.bfloat16, generator=gen)
    k_bf16 = torch.randn(B, S_alloc, H_kv, D, device="cuda", dtype=torch.bfloat16, generator=gen)
    v_bf16 = torch.randn(B, S_alloc, H_kv, D, device="cuda", dtype=torch.bfloat16, generator=gen)

    if ood_mode == "high_dyn_range":
        # Channel-varying scales spanning 1e-3 to 1e3 + spiky Q/K/V
        ch_scale = torch.pow(2.0, torch.linspace(-8.0, 8.0, D, device="cuda")).to(torch.bfloat16)
        q_bf16 = q_bf16 * ch_scale
        k_bf16 = k_bf16 * ch_scale.flip(0)
        v_bf16 = v_bf16 * ch_scale
        # Inject sharp logit spike at last valid token
        for b, sl in enumerate(seq_lens_list):
            if sl > 0:
                k_bf16[b, sl - 1] = q_bf16[b, ::gqa] * 3.0
    elif ood_mode == "huge_ue8m0":
        # Natural huge UE8M0 scales (still finite BF16) to test m*s_log2 cancellation
        q_bf16 = q_bf16 * 1e4
        k_bf16 = k_bf16 * 1e4

    q_fp8, q_scales = quantize_q_grouped(q_bf16, H_kv)
    K_paged, k_cs, V_paged, v_cs = quantize_kv_to_paged(k_bf16, v_bf16, page_size=page_size)
    # Flatten B*n_pages into shuffled physical page pool to catch any sequential-page assumption
    total_pages = B * max_pages_per_b
    perm = torch.randperm(total_pages, device="cuda", generator=gen)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(total_pages, device="cuda")

    K_pool = K_paged.reshape(total_pages, page_size, H_kv, D)[perm].contiguous()
    V_pool = V_paged.reshape(total_pages, D, H_kv, page_size)[perm].contiguous()
    block_table = inv_perm.reshape(B, max_pages_per_b).to(torch.int32).contiguous()
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device="cuda")
    return q_fp8, q_scales, K_pool, k_cs, V_pool, v_cs, block_table, seq_lens


def test_fp64_sweep():
    print("=== [1] Pure FP64 Reference Sweep (D=32/64/128/256, odd GQA, non-pow2 splits, edge seq_lens) ===")
    cases = [
        # (name, B, H_kv, gqa, D, ps, seq_lens, split_k, ood)
        ("d256_sl0", 2, 2, 4, 256, 32, [0, 0], 4, "normal"),
        ("d256_sl_mixed_edge", 4, 2, 8, 256, 32, [0, 1, 31, 32], 1, "normal"),
        ("d256_sl_33_63_65", 4, 2, 8, 256, 32, [33, 63, 65, 129], 7, "normal"),
        ("d256_ps64_split5", 2, 2, 8, 256, 64, [1, 130], 5, "normal"),
        ("d256_odd_gqa1", 2, 4, 1, 256, 32, [65, 127], 3, "normal"),
        ("d256_odd_gqa3", 2, 2, 3, 256, 32, [33, 257], 7, "normal"),
        ("d256_odd_gqa17_multiqgrp", 2, 2, 17, 256, 32, [31, 129], 5, "normal"),
        ("d256_odd_gqa33_multiqgrp", 1, 2, 33, 256, 32, [259], 16, "normal"),
        ("d256_split33_gt32", 1, 2, 8, 256, 32, [513], 33, "normal"),
        ("d256_split48_gt32", 1, 2, 8, 256, 32, [513], 48, "normal"),
        ("d256_split64_gt32", 1, 2, 4, 256, 32, [257], 64, "normal"),
        ("d256_high_dyn_split1", 2, 2, 8, 256, 32, [65, 257], 1, "high_dyn_range"),
        ("d256_high_dyn_split7", 2, 2, 8, 256, 32, [65, 257], 7, "high_dyn_range"),
        ("d128_odd_gqa7_split33", 2, 2, 7, 128, 32, [33, 513], 33, "high_dyn_range"),
        ("d64_odd_gqa5_split7", 2, 2, 5, 64, 32, [0, 65], 7, "high_dyn_range"),
        ("d32_odd_gqa3_split5", 2, 2, 3, 32, 32, [1, 63], 5, "high_dyn_range"),
    ]
    failures = 0
    for idx, (name, B, H_kv, gqa, D, ps, sls, sp, ood) in enumerate(cases):
        q, qs, K, kc, V, vc, bt, sl = make_paged_case(B, H_kv, gqa, D, ps, sls, seed=100 + idx, ood_mode=ood)
        scale = 1.0 / math.sqrt(D)
        out = mxfp8_decode_paged_fwd(q, qs, K, kc, V, vc, bt, sl, softmax_scale=scale, kv_split_k=sp)
        ref = ref_decode_fp64(q, qs, K, kc, V, vc, bt, sl, scale)
        m = compare(out, ref)
        ok = m["finite_out"] and m["cos"] >= 0.999 and m["rel_l2"] <= 0.02
        tag = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(
            f"  [{tag}] {name:28s} D={D:3d} gqa={gqa:2d} sp={sp:2d} "
            f"cos={m['cos']:.6f} rel_l2={m['rel_l2']:.5f} max_abs={m['max_abs']:.5f}"
        )
    print(f"  Summary: {len(cases) - failures}/{len(cases)} passed\n")


def test_d256_splitk_determinism():
    print("=== [2] D=256 Split-D STG.E.NA/LDG.E.NA Cross-CTA Visibility Determinism Torture (50 runs) ===")
    q, qs, K, kc, V, vc, bt, sl = make_paged_case(4, 4, 8, 256, 32, [513, 257, 1025, 65], seed=777, ood_mode="high_dyn_range")
    scale = 1.0 / math.sqrt(256)
    ref = ref_decode_fp64(q, qs, K, kc, V, vc, bt, sl, scale)
    for sp in (7, 32, 48):
        plan = DecodePagedPlan(B=4, H_q=32, H_kv=4, D=256, max_blocks=bt.shape[1], kv_split_k=sp)
        first = None
        mismatches = 0
        sync_nonzero = 0
        for r in range(50):
            # Poison partial buffers before each run via raw kernel path on even runs? No, test plan directly.
            out = plan.run(q, qs, K, kc, V, vc, bt, sl, softmax_scale=scale)
            torch.cuda.synchronize()
            if int(plan._sync_counter.abs().sum().item()) != 0:
                sync_nonzero += 1
            if first is None:
                first = out.clone()
                m = compare(out, ref)
            else:
                if not torch.equal(out, first):
                    mismatches += 1
        print(
            f"  D=256 split={sp:2d}: 50 runs bitwise_mismatches={mismatches} sync_nonzero={sync_nonzero} "
            f"vs_fp64 cos={m['cos']:.6f} rel_l2={m['rel_l2']:.5f}"
        )
    print()


def test_r2_bug1_regression():
    print("=== [3] Round-2 Bug #1 Regression Check (Exponent-Folded Softmax Cancellation & scale=0 NaN) ===")
    for D in (128, 256):
        q, qs, K, kc, V, vc, bt, sl = make_paged_case(2, 2, 4, D, 32, [65, 129], seed=999, ood_mode="normal")
        for sp in (1, 4):
            # 3a. softmax_scale = 0.0 -> uniform attention (valid in FP64!)
            out0 = mxfp8_decode_paged_fwd(q, qs, K, kc, V, vc, bt, sl, softmax_scale=0.0, kv_split_k=sp)
            ref0 = ref_decode_fp64(q, qs, K, kc, V, vc, bt, sl, 0.0)
            m0 = compare(out0, ref0)
            zero_frac0 = float((out0 == 0).float().mean().item())
            print(
                f"  D={D} sp={sp} scale=0.0: finite={m0['finite_out']} nan_frac={m0['nan_frac']:.4f} "
                f"zero_frac={zero_frac0:.4f} cos={m0['cos']:.6f} rel_l2={m0['rel_l2']:.5f}"
            )
            # 3b. Large softmax_scale causing m * scale_log2 >= 2^27
            for sc in (1e4, 1e6, 1e7):
                out_hi = mxfp8_decode_paged_fwd(q, qs, K, kc, V, vc, bt, sl, softmax_scale=sc, kv_split_k=sp)
                ref_hi = ref_decode_fp64(q, qs, K, kc, V, vc, bt, sl, sc)
                m_hi = compare(out_hi, ref_hi)
                zero_frac = float((out_hi == 0).float().mean().item())
                print(
                    f"  D={D} sp={sp} scale={sc:.0e}: finite={m_hi['finite_out']} nan_frac={m_hi['nan_frac']:.4f} "
                    f"zero_frac={zero_frac:.4f} cos={m_hi['cos']:.6f} rel_l2={m_hi['rel_l2']:.5f} max_abs={m_hi['max_abs']:.5f}"
                )

        # 3c. Natural huge UE8M0 scales with NORMAL softmax_scale = 1/sqrt(D)
        qh, qsh, Kh, kch, Vh, vch, bth, slh = make_paged_case(2, 2, 4, D, 32, [65, 129], seed=999, ood_mode="huge_ue8m0")
        sc_norm = 1.0 / math.sqrt(D)
        for sp in (1, 4):
            out_n = mxfp8_decode_paged_fwd(qh, qsh, Kh, kch, Vh, vch, bth, slh, softmax_scale=sc_norm, kv_split_k=sp)
            ref_n = ref_decode_fp64(qh, qsh, Kh, kch, Vh, vch, bth, slh, sc_norm)
            m_n = compare(out_n, ref_n)
            zero_frac = float((out_n == 0).float().mean().item())
            print(
                f"  D={D} sp={sp} natural_huge_UE8M0 (scale=1/sqrt(D)): finite={m_n['finite_out']} "
                f"zero_frac={zero_frac:.4f} cos={m_n['cos']:.6f} rel_l2={m_n['rel_l2']:.5f}"
            )
    print()


def test_sync_counter_and_graph_replay():
    print("=== [4] Self-Resetting sync_counter + 1,000x CUDA Graph Replay + Eager/Graph Interleave + Leak ===")
    B, H_kv, gqa, D, ps = 4, 4, 8, 256, 32
    H_q = H_kv * gqa
    max_seq = 512
    scale = 1.0 / math.sqrt(D)
    q, qs, K, kc, V, vc, bt, sl = make_paged_case(B, H_kv, gqa, D, ps, [512, 512, 512, 512], seed=2026)

    for sp in (7, 32):
        plan = DecodePagedPlan(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=bt.shape[1], kv_split_k=sp)
        # 4a. Alternating edge eager seq_lens
        seq_patterns = [
            [0, 0, 0, 0],
            [1, 0, 33, 65],
            [1, 1, 1, 1],
            [512, 0, 1, 512],
            [0, 32, 33, 511],
        ]
        eager_bad = 0
        for pat in seq_patterns:
            sl.copy_(torch.tensor(pat, dtype=torch.int32, device="cuda"))
            out = plan.run(q, qs, K, kc, V, vc, bt, sl, softmax_scale=scale)
            torch.cuda.synchronize()
            sc_sum = int(plan._sync_counter.abs().sum().item())
            ref = ref_decode_fp64(q, qs, K, kc, V, vc, bt, sl, scale)
            m = compare(out, ref)
            if sc_sum != 0 or not m["finite_out"] or m["cos"] < 0.999:
                eager_bad += 1
                print(f"  [FAIL] eager sp={sp} pat={pat}: sync_sum={sc_sum} {m}")
        print(f"  Eager alternating patterns (sp={sp}): bad={eager_bad}/{len(seq_patterns)}")

        # 4b. Capture CUDA graph with static output buffer
        out_buf = torch.empty(B, H_q, D, dtype=torch.bfloat16, device="cuda")
        sl.copy_(torch.tensor([512, 256, 65, 33], dtype=torch.int32, device="cuda"))
        # Warmup
        for _ in range(3):
            plan.run(q, qs, K, kc, V, vc, bt, sl, softmax_scale=scale, out=out_buf)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            plan.run(q, qs, K, kc, V, vc, bt, sl, softmax_scale=scale, out=out_buf)
        torch.cuda.synchronize()

        gc.collect()
        torch.cuda.empty_cache()
        free_before, _ = torch.cuda.mem_get_info()
        alloc_before = torch.cuda.memory_allocated()

        graph_bad = 0
        for it in range(1000):
            if it % 200 == 0:
                # Mutate inputs IN-PLACE with OOD values & edge seq_lens!
                pat = seq_patterns[(it // 200) % len(seq_patterns)]
                q2, qs2, K2, kc2, V2, vc2, bt2, sl2 = make_paged_case(
                    B, H_kv, gqa, D, ps, [512, 512, 512, 512], seed=5000 + it, ood_mode="high_dyn_range"
                )
                q.copy_(q2)
                qs.copy_(qs2)
                K.copy_(K2)
                kc.copy_(kc2)
                V.copy_(V2)
                vc.copy_(vc2)
                bt.copy_(bt2)
                sl.copy_(torch.tensor(pat, dtype=torch.int32, device="cuda"))
            g.replay()
            if it % 200 == 0 or it == 999:
                torch.cuda.synchronize()
                sc_sum = int(plan._sync_counter.abs().sum().item())
                ref = ref_decode_fp64(q, qs, K, kc, V, vc, bt, sl, scale)
                m = compare(out_buf, ref)
                if sc_sum != 0 or not m["finite_out"] or m["cos"] < 0.999:
                    graph_bad += 1
                    print(f"  [FAIL] graph sp={sp} it={it}: sync_sum={sc_sum} {m}")
                # Interleave an eager call on the SAME plan right after graph replay!
                out_e = plan.run(q, qs, K, kc, V, vc, bt, sl, softmax_scale=scale)
                torch.cuda.synchronize()
                if not torch.equal(out_e, out_buf) or int(plan._sync_counter.abs().sum().item()) != 0:
                    graph_bad += 1
                    print(f"  [FAIL] interleave eager!=graph sp={sp} it={it}")

        torch.cuda.synchronize()
        gc.collect()
        free_after, _ = torch.cuda.mem_get_info()
        alloc_after = torch.cuda.memory_allocated()
        print(
            f"  1000x Graph replay + OOD mutation + eager interleave (sp={sp}): bad={graph_bad} "
            f"driver_free_delta_MB={(free_before - free_after) / 1e6:+.2f} "
            f"torch_alloc_delta_MB={(alloc_after - alloc_before) / 1e6:+.2f}"
        )
    print()


def test_raw_op_edge_cases():
    print("=== [5] Raw-Op Edge Cases (unaligned o_partial silent drop & unaligned q_scales) ===")
    # 5a. Unaligned o_partial with has_sync=0
    B, H_kv, gqa, D, sp = 1, 2, 4, 128, 4
    H_q = H_kv * gqa
    q, qs, K, kc, V, vc, bt, sl = make_paged_case(B, H_kv, gqa, D, 32, [128], seed=42)
    m_p = torch.full((B, H_q, sp), -123.0, dtype=torch.float32, device="cuda")
    l_p = torch.full((B, H_q, sp), -456.0, dtype=torch.float32, device="cuda")
    # Allocate o_partial with 4-byte misalignment (data_ptr() % 16 == 4)
    raw_buf = torch.full((B * H_q * sp * D + 1,), -789.0, dtype=torch.float32, device="cuda")
    o_p_unaligned = raw_buf[1:].view(B, H_q, sp, D)
    assert o_p_unaligned.data_ptr() % 16 == 4
    empty_sync = torch.empty(0, dtype=torch.int32, device="cuda")
    _ = torch.ops.fish_scales_ops.mxfp8_decode_paged(
        q, qs, K, kc, V, vc, bt, sl,
        m_p, l_p, o_p_unaligned, empty_sync,
        sp, 0, 1.0 / math.sqrt(D),
    )
    torch.cuda.synchronize()
    unchanged = bool((o_p_unaligned == -789.0).all().item())
    m_updated = bool((m_p != -123.0).any().item())
    print(
        f"  Unaligned o_partial (ptr%16={o_p_unaligned.data_ptr()%16}, has_sync=0): "
        f"m_partial_updated={m_updated}, o_partial_COMPLETELY_UNTOUCHED(SILENT_DROP)={unchanged}"
    )

    # 5b. Unaligned q_scales (ptr % 4 != 0) in isolated subprocess in case ldg32_nc faults!
    sub_code = r"""
import math, torch, fish_scales_ops as fso
from fish_scales_ops.attention.backends.sm120_mxfp8_decode import (
    mxfp8_decode_paged_fwd, quantize_kv_to_paged, quantize_q_grouped
)
B, H_kv, gqa, D = 1, 2, 4, 128
q_b = torch.randn(B, H_kv*gqa, D, device="cuda", dtype=torch.bfloat16)
k_b = torch.randn(B, 64, H_kv, D, device="cuda", dtype=torch.bfloat16)
v_b = torch.randn(B, 64, H_kv, D, device="cuda", dtype=torch.bfloat16)
q, qs = quantize_q_grouped(q_b, H_kv)
Kp, kc, Vp, vc = quantize_kv_to_paged(k_b, v_b, 32)
K = Kp.reshape(2, 32, H_kv, D).contiguous()
V = Vp.reshape(2, D, H_kv, 32).contiguous()
bt = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
sl = torch.tensor([64], dtype=torch.int32, device="cuda")
qs_raw = torch.empty(qs.numel() + 1, dtype=torch.uint8, device="cuda")
qs_raw[1:].copy_(qs.reshape(-1))
qs_unaligned = qs_raw[1:].view_as(qs)
assert qs_unaligned.data_ptr() % 4 == 1
out = mxfp8_decode_paged_fwd(q, qs_unaligned, K, kc, V, vc, bt, sl, kv_split_k=1)
torch.cuda.synchronize()
print("SUBPROCESS_OK finite=", bool(torch.isfinite(out).all().item()))
"""
    res = subprocess.run([sys.executable, "-c", sub_code], capture_output=True, text=True)
    print(f"  Unaligned q_scales (ptr%4=1, D=128): rc={res.returncode} stdout={res.stdout.strip()!r} stderr_tail={res.stderr.strip()[-240:]!r}")
    print()


if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)}, CUDA={torch.version.cuda}, FSO={fso.__version__}")
    test_fp64_sweep()
    test_d256_splitk_determinism()
    test_r2_bug1_regression()
    test_sync_counter_and_graph_replay()
    test_raw_op_edge_cases()
