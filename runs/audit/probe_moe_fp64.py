#!/usr/bin/env python3
"""Adversarial FP64 & OOD audit probe for SM120 MoE family.

Covers:
1. All masked_m == 0 (all tokens skipped: topk_ids=-1 / >= G) + dead-row 0x7F sentinel preservation.
2. Single hot expert receiving ALL tokens (M=1, 8, 64, 128) vs pure FP64 reference.
3. K = 128 (minimum K) AND K = 4096 (> CB=2048 chunked path in m8!) vs pure FP64 reference.
4. Compact m8 truncation bug probe (moe_grouped.py:1625-1628 + _moe_ops.py:131):
   m_cap=4/8 while masked_m[0]=12 (valid compact layout with R=128) -> compare v2 vs 0.3.0 vs FP64!
5. m8 vs dec16x64 vs prefill exact-integer route equivalence vs FP64 reference.
6. Fused combine BF16 atomic cancellation (+100, -100, +0.01, +0.01) & non-determinism vs unfused FP32 combine vs FP64.
7. moe_topk_from_logits extreme logits (all -inf, +inf, ties, NaN) vs 0.3.0 and FP64.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

SENT_U8 = 0x7F
SENT_I16 = 0x7FC1
SENT_I32 = 0x5A5A5A5A


def _metrics(a: torch.Tensor, b: torch.Tensor) -> tuple[bool, float, float, float]:
    af, bf = a.double(), b.double()
    fin = bool(torch.isfinite(af).all())
    if not fin:
        return False, float("nan"), float("nan"), float("nan")
    diff = af - bf
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    bn = float(bf.norm().item())
    an = float(af.norm().item())
    rel_l2 = float(diff.norm().item()) / (bn + 1e-30)
    cos = float((af.flatten() @ bf.flatten()).item()) / (an * bn + 1e-30)
    if bn == 0.0 and an == 0.0:
        cos, rel_l2 = 1.0, 0.0
    return True, cos, rel_l2, max_abs


def _fp64_moe_ref(hidden: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor,
                  ids: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
    """Pure FP64 MoE layer reference (G experts, SwiGLU gate=w13[:,:I], up=w13[:,I:])."""
    M, H = hidden.shape
    G, two_I, _ = w13.shape
    I = two_I // 2
    topk = ids.shape[1]
    out = torch.zeros((M, H), dtype=torch.float64, device=hidden.device)
    x64 = hidden.double()
    w13_64 = w13.double()
    w2_64 = w2.double()
    ids_cpu = ids.cpu().tolist()
    wts_64 = wts.double()
    for m in range(M):
        for k in range(topk):
            e = ids_cpu[m][k]
            if 0 <= e < G:
                gu = x64[m] @ w13_64[e].t()  # [2*I]
                gate, up = gu[:I], gu[I:]
                act = F.silu(gate) * up
                down = act @ w2_64[e].t()
                out[m] += wts_64[m, k] * down
    return out


def _run_worker(out_path: str) -> None:
    import fish_scales_ops as fso

    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    res = {}

    # 1. Compact m8 truncation probe:
    # M=6, topk=4, G=8 -> suppose duplicate expert IDs route 12 rows to expert 0!
    # In compact layout, blk0 = [0, 1, 1, ..., 1], R = 128.
    # m_cap = align(M, 4) = 8 (or caller passes m_cap = 4/8 when M <= 8).
    # _moe_ops.py:131 routes m_cap <= 8 -> m8, which in moe_grouped.py:1625 clamps max_rows = min(m_cap, 8)!
    G_t, H_t, I_t = 8, 256, 128
    g = torch.Generator(device=dev).manual_seed(1111)
    # Exact integer inputs for crystal-clear detection!
    w13_t = torch.ones((G_t, 2 * I_t, H_t), dtype=torch.bfloat16, device=dev) * 0.25
    w13_q, sw13_q = fso.compat.quantize_moe_weights_1x32_fp8(w13_t, w13_interleave=True)
    R_t = 128
    # 12 live rows in expert 0 (rows 0..11), each row i has value (i + 1)
    a_bf = torch.zeros((R_t, H_t), dtype=torch.bfloat16, device=dev)
    for r in range(12):
        a_bf[r].fill_(float(r + 1))
    aq_flat, sa_flat = fso.compat.quantize_1x32_fp8(a_bf)  # sa_flat: [H//128, R_t] (transpose view)
    # Convert to compact sa shape [1, H//128, R_t]
    sa_c = sa_flat.t().contiguous().unsqueeze(0)  # [1, H//128, R_t]
    # Poison dead rows 12..127 with 0x7F NaN!
    aq_c = aq_flat.clone()
    aq_c.view(torch.uint8)[12:] = SENT_U8
    sa_c[:, :, 12:] = SENT_I32

    masked_m = torch.zeros((G_t,), dtype=torch.int32, device=dev)
    masked_m[0] = 12
    blk0 = torch.tensor([0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32, device=dev)

    for m_cap_test in (4, 8, 16):
        d_out = torch.empty((R_t, 2 * I_t), dtype=torch.bfloat16, device=dev)
        d_out.view(torch.int16).fill_(SENT_I16)
        fso.compat.linear_mxfp8_grouped_compact(
            aq_c, w13_q, sa_c, sw13_q, masked_m, blk0, m_cap_test, expected_m=m_cap_test, max_active_groups=1, d=d_out
        )
        res[f"trunc_plain_mcap{m_cap_test}"] = d_out[:16, 0].view(torch.int16).cpu()
        res[f"trunc_plain_mcap{m_cap_test}_f32"] = d_out[:16, 0].float().cpu()
        res[f"trunc_plain_mcap{m_cap_test}_dead_ok"] = bool((d_out.view(torch.int16)[12:] == SENT_I16).all().item())

        dq_out = torch.empty((R_t, I_t), dtype=torch.float8_e4m3fn, device=dev)
        dq_out.view(torch.uint8).fill_(SENT_U8)
        sd_out = torch.full((1, I_t // 128, R_t), SENT_I32, dtype=torch.int32, device=dev)
        fso.compat.linear_mxfp8_grouped_compact_swiglu(
            aq_c, w13_q, sa_c, sw13_q, masked_m, blk0, m_cap_test, expected_m=m_cap_test, max_active_groups=1,
            dq=dq_out, sd=sd_out
        )
        res[f"trunc_swiglu_mcap{m_cap_test}_u8"] = dq_out[:16, 0].view(torch.uint8).cpu()
        res[f"trunc_swiglu_mcap{m_cap_test}_sd"] = sd_out[0, 0, :16].cpu()

        # Also test via high-level fso.moe.layer with M=4, topk=4, ALL 16 pairs routed to expert 0 (duplicate IDs!)
    w13_dup = (torch.randn(G_t, 2 * I_t, H_t, device=dev, generator=g) * 0.05).to(torch.bfloat16)
    w2_dup = (torch.randn(G_t, H_t, I_t, device=dev, generator=g) * 0.05).to(torch.bfloat16)
    ex_dup = fso.moe.prepare_experts(w13_dup, w2_dup, format="mxfp8")
    hid_dup = torch.randn(4, H_t, device=dev, dtype=torch.bfloat16, generator=g)
    ids_dup = torch.zeros((4, 4), dtype=torch.int32, device=dev)  # 16 pairs all -> expert 0!
    wts_dup = torch.full((4, 4), 0.25, dtype=torch.float32, device=dev)
    res["dup_layer_y"] = fso.moe.layer(hid_dup, ex_dup, ids_dup, wts_dup).cpu()
    res["dup_layer_ref64"] = _fp64_moe_ref(hid_dup, w13_dup, w2_dup, ids_dup, wts_dup).cpu()

    # 2. All masked_m == 0 (all tokens skipped: -1 and >= G) across M=1, 8, 64, 128
    for M_z in (1, 8, 64, 128):
        hid_z = torch.randn(M_z, H_t, device=dev, dtype=torch.bfloat16, generator=g)
        ids_z = torch.full((M_z, 4), -1, dtype=torch.int32, device=dev)
        if M_z >= 2:
            ids_z[1::2] = G_t  # out-of-range >= G
        wts_z = torch.full((M_z, 4), 0.25, dtype=torch.float32, device=dev)
        y_z = fso.moe.layer(hid_z, ex_dup, ids_z, wts_z)
        res[f"all_skip_M{M_z}_all_zero"] = bool((y_z == 0).all().item())
        res[f"all_skip_M{M_z}_finite"] = bool(torch.isfinite(y_z).all().item())

    # 3. Single hot expert + K=128 (min K) AND K=4096 (> CB=2048 chunked path in m8!)
    for tag, G_k, M_k, topk_k, H_k, I_k, hot in (
        ("K128_M1_m8", 8, 1, 2, 128, 128, False),
        ("K128_M8_m8", 8, 8, 2, 128, 128, True),
        ("K128_M64_pre", 8, 64, 2, 128, 128, True),
        ("K4096_M1_m8_chunked", 8, 1, 2, 4096, 128, False),
        ("K4096_M8_m8_chunked", 8, 8, 2, 4096, 128, True),
        ("K4096_M64_dec_or_pre", 8, 64, 2, 4096, 128, True),
        ("H128_I4096_M8_m8_fc2_chunked", 8, 8, 2, 128, 4096, True),
    ):
        gk = torch.Generator(device=dev).manual_seed(2222 + M_k * 17 + H_k + I_k)
        w13k = (torch.randn(G_k, 2 * I_k, H_k, device=dev, generator=gk) * (0.5 / (H_k ** 0.5))).to(torch.bfloat16)
        w2k = (torch.randn(G_k, H_k, I_k, device=dev, generator=gk) * (0.5 / (I_k ** 0.5))).to(torch.bfloat16)
        exk = fso.moe.prepare_experts(w13k, w2k, format="mxfp8")
        hidk = torch.randn(M_k, H_k, device=dev, dtype=torch.bfloat16, generator=gk)
        if hot:
            # Single hot expert 0 gets all tokens (on slot 0), slot 1 skipped (-1)
            idsk = torch.full((M_k, topk_k), -1, dtype=torch.int32, device=dev)
            idsk[:, 0] = 0
        else:
            idsk = torch.rand(M_k, G_k, device=dev, generator=gk).topk(topk_k, dim=1).indices.to(torch.int32)
        wtsk = torch.full((M_k, topk_k), 0.5, dtype=torch.float32, device=dev)
        yk = fso.moe.layer(hidk, exk, idsk, wtsk)
        refk = _fp64_moe_ref(hidk, w13k, w2k, idsk, wtsk)
        res[f"shape_{tag}_y"] = yk.cpu()
        res[f"shape_{tag}_ref64"] = refk.cpu()

    # 4. Exact-integer route parity across m8 (m_cap=8), dec16x64 (m_cap=16, em=1), prefill (m_cap=64, em=64)!
    G_r, H_r, I_r = 4, 256, 128
    gr = torch.Generator(device=dev).manual_seed(3333)
    # Exact power-of-2 integer inputs so all 3 routes MUST match FP64 BIT-FOR-BIT!
    a_i = torch.randint(-4, 5, (8, H_r), generator=gr, device=dev, dtype=torch.int32)
    a_i.view(8, H_r // 32, 32)[:, :, 0] = 4
    w_i = torch.randint(-2, 3, (G_r, 2 * I_r, H_r), generator=gr, device=dev, dtype=torch.int32)
    w_i.view(G_r, 2 * I_r, H_r // 32, 32)[:, :, :, 0] = 2
    a_bf_r = a_i.bfloat16()
    w_bf_r = w_i.bfloat16()
    wq_r, sw_r = fso.compat.quantize_moe_weights_1x32_fp8(w_bf_r, w13_interleave=False)
    ref_r = (a_bf_r.double() @ w_bf_r[0].double().t()).bfloat16()

    for rname, mcap_r, em_r in (("m8", 8, 4), ("dec16x64", 16, 4), ("prefill", 64, 64)):
        aq_m = torch.zeros((G_r, mcap_r, H_r), dtype=torch.float8_e4m3fn, device=dev)
        sa_m = torch.zeros((G_r, H_r // 128, mcap_r), dtype=torch.int32, device=dev)
        aq8, sa8 = fso.compat.quantize_1x32_fp8(a_bf_r)  # sa8 is [8, H//128] (stride=(1, 8)) -> .t() is [H//128, 8]
        aq_m[0, :8] = aq8
        sa_m[0, :, :8] = sa8.t().contiguous()
        mm_r = torch.tensor([8, 0, 0, 0], dtype=torch.int32, device=dev)
        y_r = fso.compat.linear_mxfp8_grouped_masked(aq_m, wq_r, sa_m, sw_r, mm_r, em_r, max_active_groups=1)
        res[f"route_{rname}_bit_exact_fp64"] = bool(torch.equal(y_r[0, :8].view(torch.int16), ref_r.view(torch.int16)))
        res[f"route_{rname}_max_diff"] = float((y_r[0, :8].double() - ref_r.double()).abs().max().item())

    # 5. Fused combine BF16 atomic cancellation & non-determinism probe!
    # 4 experts per token -> expert 0 outputs +100.0, expert 1 outputs -100.0, experts 2&3 output +0.01
    # True sum = +0.02. If atomic BF16 order is (+100 + 0.01) -> 100.0 (0.01 SWALLOWED!), then -100 -> 0.0!
    G_c, M_c, H_c, I_c = 4, 64, 256, 128
    # Construct dq = 1.0 everywhere (scale=1/448? Even simpler: dq=1.0 via quantize_1x32(ones))
    x_one = torch.ones((M_c, I_c), dtype=torch.bfloat16, device=dev)
    q_one, s_one = fso.compat.quantize_1x32_fp8(x_one)
    dq_m = q_one.unsqueeze(0).expand(G_c, M_c, I_c).contiguous()
    sd_m = s_one.t().contiguous().unsqueeze(0).expand(G_c, I_c // 128, M_c).contiguous()
    # Set w2 so dot(1_vec(128), w2[e]) = [+100, -100, +0.01, +0.01] -> w2[e] = val / 128
    w2_cancel = torch.empty((G_c, H_c, I_c), dtype=torch.bfloat16, device=dev)
    w2_cancel[0].fill_(100.0 / I_c)
    w2_cancel[1].fill_(-100.0 / I_c)
    w2_cancel[2].fill_(0.01 / I_c)
    w2_cancel[3].fill_(0.01 / I_c)
    w2q_c, sw2_c = fso.compat.quantize_moe_weights_1x32_fp8(w2_cancel)
    ids_c = torch.arange(G_c, device=dev, dtype=torch.int32).unsqueeze(0).expand(M_c, G_c).contiguous()
    wts_c = torch.ones((M_c, G_c), dtype=torch.float32, device=dev)
    mm_c, rm_c, sof_c, _, _, ws_c = ops.moe_build_routing(ids_c, G_c, M_c, False, [], wts_c)

    dn_unfused = fso.compat.linear_mxfp8_grouped_masked(dq_m, w2q_c, sd_m, sw2_c, mm_c, M_c)
    y_unfused = fso.compat.moe_combine(dn_unfused, sof_c, wts_c)
    # Run fused combine 20 times to measure both cancellation error AND run-to-run non-determinism
    fused_runs = []
    for _ in range(20):
        out_f = torch.zeros((M_c, H_c), dtype=torch.bfloat16, device=dev)
        fso.compat.linear_mxfp8_grouped_masked_combine(dq_m, w2q_c, sd_m, sw2_c, mm_c, rm_c, ws_c, out_f, M_c)
        fused_runs.append(out_f.cpu())
    unique_runs = sum(1 for r in fused_runs[1:] if not torch.equal(r.view(torch.int16), fused_runs[0].view(torch.int16)))
    res["cancel_unfused_mean"] = float(y_unfused.float().mean().item())
    res["cancel_unfused_min_max"] = (float(y_unfused.float().min().item()), float(y_unfused.float().max().item()))
    res["cancel_fused_mean"] = float(fused_runs[0].float().mean().item())
    res["cancel_fused_min_max"] = (float(fused_runs[0].float().min().item()), float(fused_runs[0].float().max().item()))
    res["cancel_fused_zero_frac"] = float((fused_runs[0] == 0.0).float().mean().item())
    res["cancel_fused_nondet_runs"] = unique_runs
    # Expected value from dequantized dn_unfused summed in FP64
    res["cancel_fp64_true"] = float(dn_unfused.double().sum(dim=0).mean().item())

    # 6. moe_topk_from_logits extreme logits (all -inf, single +inf, multi +inf, all ties 0.0, NaN)
    E_l = 16
    logits_ext = torch.zeros((6, E_l), dtype=torch.float32, device=dev)
    logits_ext[0].fill_(float("-inf"))          # all -inf
    logits_ext[1].fill_(0.0)
    logits_ext[1, 5] = float("inf")             # single +inf
    logits_ext[2].fill_(0.0)
    logits_ext[2, 2] = float("inf")
    logits_ext[2, 9] = float("inf")             # two +inf
    logits_ext[3].fill_(0.0)                    # all equal ties
    logits_ext[4].fill_(1.0)
    logits_ext[4, 3] = float("nan")             # single NaN
    logits_ext[5].fill_(float("nan"))           # all NaN
    for renorm in (True, False):
        ids_e, w_e, _ = fso.compat.moe_topk_from_logits(logits_ext, 4, renormalize=renorm)
        res[f"topk_ext_r{int(renorm)}_ids"] = ids_e.cpu()
        res[f"topk_ext_r{int(renorm)}_w"] = w_e.cpu()

    torch.save(res, out_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-out", default="")
    ap.add_argument("--ref-python", default="/home/aniya/fso-030-kit/python")
    args = ap.parse_args()

    if args.worker_out:
        _run_worker(args.worker_out)
        return 0

    with tempfile.TemporaryDirectory() as td:
        v2_pt = os.path.join(td, "v2.pt")
        r030_pt = os.path.join(td, "r030.pt")

        r_v2 = subprocess.run(
            [sys.executable, __file__, "--worker-out", v2_pt],
            env=dict(os.environ), capture_output=True, text=True,
        )
        if r_v2.returncode != 0:
            print("V2 WORKER FAILED:", r_v2.stdout, r_v2.stderr)
            return 1

        env_ref = dict(os.environ)
        env_ref["PYTHONPATH"] = args.ref_python
        r_030 = subprocess.run(
            [sys.executable, __file__, "--worker-out", r030_pt],
            env=env_ref, capture_output=True, text=True,
        )
        if r_030.returncode != 0:
            print("0.3.0 WORKER FAILED:", r_030.stdout, r_030.stderr)
            return 1

        dv2 = torch.load(v2_pt, weights_only=False)
        d030 = torch.load(r030_pt, weights_only=False)

        print("================ 1. COMPACT m8 TRUNCATION BUG PROBE (masked_m[0]=12, m_cap=4/8/16) ================")
        # Expected: row r in 0..11 has a=r+1, w=0.25, H=256 -> dot = (r+1) * 64.0 -> [64, 128, ..., 768]; rows 12..15 = SENT_I16 (NaN)
        for mcap in (4, 8, 16):
            for who, d in (("v2", dv2), ("0.3.0", d030)):
                vals = d[f"trunc_plain_mcap{mcap}_f32"].tolist()
                raw = [hex(x & 0xFFFF) for x in d[f"trunc_plain_mcap{mcap}"].tolist()]
                dead_ok = d[f"trunc_plain_mcap{mcap}_dead_ok"]
                sw_u8 = [hex(x) for x in d[f"trunc_swiglu_mcap{mcap}_u8"].tolist()]
                print(f"  m_cap={mcap:2d} [{who:5s}] plain col0[0:12]={[round(v,1) if v==v else 'SENT_NaN' for v in vals[:12]]} dead_ok={dead_ok}")
                print(f"  m_cap={mcap:2d} [{who:5s}] swiglu col0[0:12]={sw_u8[:12]}")
        # Also high-level fso.moe.layer with duplicate expert IDs (M=4, topk=4, all -> expert 0 -> masked_m[0]=16 > m_cap=4!)
        for who, d in (("v2", dv2), ("0.3.0", d030)):
            fin, cos, rel, max_a = _metrics(d["dup_layer_y"], d["dup_layer_ref64"])
            print(f"  dup_ids moe.layer(M=4,topk=4,all->e0) [{who:5s}]: finite={fin} cos={cos:.6f} rel_l2={rel:.4e} max_abs={max_a:.4e}")

        print("\n================ 2. ALL masked_m == 0 (ALL TOKENS SKIPPED) ================")
        for M_z in (1, 8, 64, 128):
            print(f"  M={M_z:3d}: v2(all_zero={dv2[f'all_skip_M{M_z}_all_zero']}, fin={dv2[f'all_skip_M{M_z}_finite']}) | "
                  f"0.3.0(all_zero={d030[f'all_skip_M{M_z}_all_zero']}, fin={d030[f'all_skip_M{M_z}_finite']})")

        print("\n================ 3. HOT EXPERT + K=128 & K=4096 (>CB=2048 CHUNKED m8) vs FP64 ================")
        for tag in ("K128_M1_m8", "K128_M8_m8", "K128_M64_pre",
                    "K4096_M1_m8_chunked", "K4096_M8_m8_chunked", "K4096_M64_dec_or_pre", "H128_I4096_M8_m8_fc2_chunked"):
            fin2, cos2, rel2, ma2 = _metrics(dv2[f"shape_{tag}_y"], dv2[f"shape_{tag}_ref64"])
            fin0, cos0, rel0, ma0 = _metrics(d030[f"shape_{tag}_y"], d030[f"shape_{tag}_ref64"])
            _, cos_p, rel_p, ma_p = _metrics(dv2[f"shape_{tag}_y"], d030[f"shape_{tag}_y"])
            print(f"  {tag:30s} v2_vs_fp64(cos={cos2:.6f}, rel={rel2:.3e}) | 030_vs_fp64(cos={cos0:.6f}, rel={rel0:.3e}) | v2_vs_030(cos={cos_p:.6f}, max={ma_p:.3e})")

        print("\n================ 4. ROUTE EQUIVALENCE (m8 vs dec16x64 vs prefill vs FP64 EXACT INT) ================")
        for rname in ("m8", "dec16x64", "prefill"):
            print(f"  {rname:10s}: v2_bit_exact_fp64={dv2[f'route_{rname}_bit_exact_fp64']} (max_diff={dv2[f'route_{rname}_max_diff']}) | "
                  f"030_bit_exact_fp64={d030[f'route_{rname}_bit_exact_fp64']} (max_diff={d030[f'route_{rname}_max_diff']})")

        print("\n================ 5. FUSED COMBINE BF16 ATOMIC CANCELLATION & NON-DETERMINISM ================")
        for who, d in (("v2", dv2), ("0.3.0", d030)):
            print(
                f"  [{who:5s}] FP64_true={d['cancel_fp64_true']:.5f} | "
                f"unfused_FP32_combine: mean={d['cancel_unfused_mean']:.5f} range={d['cancel_unfused_min_max']} | "
                f"fused_BF16_atomic: mean={d['cancel_fused_mean']:.5f} range={d['cancel_fused_min_max']} "
                f"exact_zero_frac={d['cancel_fused_zero_frac']:.2%} nondet_runs={d['cancel_fused_nondet_runs']}/19"
            )

        print("\n================ 6. moe_topk_from_logits EXTREME LOGITS (v2 vs 0.3.0) ================")
        row_names = ["all_-inf", "single_+inf", "two_+inf", "all_ties_0", "single_NaN", "all_NaN"]
        for renorm in (True, False):
            print(f"  --- renormalize={renorm} ---")
            iv2, wv2 = dv2[f"topk_ext_r{int(renorm)}_ids"], dv2[f"topk_ext_r{int(renorm)}_w"]
            i030, w030 = d030[f"topk_ext_r{int(renorm)}_ids"], d030[f"topk_ext_r{int(renorm)}_w"]
            for ri, rdesc in enumerate(row_names):
                print(
                    f"    {rdesc:12s}: v2_ids={iv2[ri].tolist()} v2_w={[round(x,4) if x==x else 'NaN' for x in wv2[ri].tolist()]} | "
                    f"030_ids={i030[ri].tolist()} 030_w={[round(x,4) if x==x else 'NaN' for x in w030[ri].tolist()]}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
