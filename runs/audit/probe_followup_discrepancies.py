#!/usr/bin/env python3
"""Follow-up surgical probe dissecting every discrepancy from Probes 1 & 2:

1. Quantize 1x32 (ue8m0=True/False) exact diff vs 0.3.0 & FP64 (which exact rows/values
   differed on those 33/1024 and 97/1024 elements?), plus proper K-major scale check and
   proper packed-int32 scale decode for silu_chunk_mul_quantize_1x32 (tanh.approx.bf16x2).
2. Attention V_pool/K_pool tail-slot poisoning: separate (a) zero-filled tail,
   (b) finite stale garbage (+448.0), and (c) FP8 NaN (0x7F), across v2 AND 0.3.0
   for paged_prefill (edge seq_lens & q_gt_kv) and decode_paged (sp=1 & sp=8).
3. Attention exponent-folding `m_bias = 8.0 - new_max * scale_log2` failure sweep
   and `softmax_scale = 0.0` across v2 AND 0.3.0 vs FP64!
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

from probe_attn_fp64 import _build_paged_kv_ragged, _fp64_sdpa_dense, _fp64_sdpa_ragged, _metrics
from probe_quant_epilogue_fp64 import _build_quant_edge_matrix, _fp64_ue8m0_quant_1x32


def _decode_packed_ue8m0_scales(s_packed: torch.Tensor, M: int, K: int) -> torch.Tensor:
    """Decode K-major int32 packed scales [M_pad, K//128] (stride=(1, M_pad)) -> [M, K//32] fp64."""
    num_kp = K // 128
    m_pad = ((M + 3) // 4) * 4
    # s_packed has shape [M_pad, num_kp] with stride (1, M_pad), so .t().contiguous() is [num_kp, M_pad]
    words = s_packed.t().contiguous().view(num_kp, m_pad)[:, :M].t().to(torch.int64) & 0xFFFFFFFF  # [M, num_kp]
    out = torch.empty((M, num_kp * 4), dtype=torch.float64)
    for kp in range(num_kp):
        w = words[:, kp]
        for b in range(4):
            byte = (w >> (8 * b)) & 0xFF
            out[:, kp * 4 + b] = torch.pow(2.0, byte.double() - 127.0)
    return out


def _run_worker(out_path: str) -> None:
    import fish_scales_ops as fso
    from fish_scales_ops.attention.backends import (
        sm120_mxfp8 as pf_bk,
        sm120_mxfp8_decode as dec_bk,
        sm120_mxfp8_paged_prefill as pp_bk,
    )

    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    res = {}

    # --- 1. Quantize 1x32 OOD matrix & silu_chunk_mul_quantize_1x32 ---
    x_ood, labels = _build_quant_edge_matrix(dev)
    res["x_ood"] = x_ood.cpu()
    res["labels"] = labels
    q32_u, s32_u = ops.quantize_1x32(x_ood, True)
    q32_f, s32_f = ops.quantize_1x32(x_ood, False)
    res["q32_u_q"] = q32_u.view(torch.uint8).cpu()
    res["q32_u_s"] = s32_u.cpu()
    res["q32_f_q"] = q32_f.view(torch.uint8).cpu()
    res["q32_f_s"] = s32_f.cpu()

    # silu_chunk_mul_quantize_1x32 (clean finite rows + negative tails + extreme)
    gu = torch.zeros((4, 256), dtype=torch.bfloat16, device=dev)
    gu[0, :128] = torch.linspace(-12.0, 12.0, 128, device=dev, dtype=torch.bfloat16)
    gu[0, 128:] = 1.0
    gu[1, :32] = torch.linspace(-12.0, -2.0, 32, device=dev, dtype=torch.bfloat16)
    gu[1, 128 : 128 + 32] = 1.0
    gu[2, :32] = torch.linspace(-2.0, 2.0, 32, device=dev, dtype=torch.bfloat16)
    gu[2, 128 : 128 + 32] = 1.0
    gu[3, :32] = torch.tensor(
        [-100.0, -50.0, -20.0, -10.0, 10.0, 20.0, 50.0, 100.0] + [1.0] * 24,
        dtype=torch.bfloat16, device=dev,
    )
    gu[3, 128 : 128 + 32] = 1.0
    sq_p, ss_p = fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu)
    res["silu_gu"] = gu.cpu()
    res["silu_q"] = sq_p.view(torch.uint8).cpu()
    res["silu_s"] = ss_p.t().contiguous().cpu()  # [num_kp, m_pad]

    # --- 2. Attention tail-slot poisoning (zero vs +448.0 finite garbage vs 0x7F NaN) ---
    attn_tail = {}
    for tail_mode in ("zero", "finite448", "nan7f"):
        # 2a. Paged prefill: edge_seq [0,1,31,32,33] AND q_gt_kv [32,16]/[16,4]
        for cname, q_lens, kv_lens, ps, causal in (
            ("pp_edge_c0", [1, 1, 31, 32, 33], [0, 1, 31, 32, 33], 32, False),
            ("pp_edge_c1", [1, 1, 31, 32, 33], [0, 1, 31, 32, 33], 32, True),
            ("pp_q_gt_kv_c1", [32, 16], [16, 4], 32, True),
        ):
            gp = torch.Generator(device=dev).manual_seed(4321)
            q_p = torch.randn(sum(q_lens), 8, 128, device=dev, dtype=torch.bfloat16, generator=gp) * 0.5
            ks = [torch.randn(kl, 2, 128, device=dev, dtype=torch.bfloat16, generator=gp) * 0.5 for kl in kv_lens]
            vs = [torch.randn(kl, 2, 128, device=dev, dtype=torch.bfloat16, generator=gp) * 0.5 for kl in kv_lens]
            qf_p, qs_p = pp_bk.quantize_q_ragged(q_p, 8)
            k_pool, k_sc, v_pool, v_sc, kv_idx, kv_ind, kv_last = _build_paged_kv_ragged(
                dec_bk, ks, vs, ps, dev, shuffle_pages=True
            )
            if tail_mode != "zero":
                fill_b = 0x7E if tail_mode == "finite448" else 0x7F  # 0x7E = +448.0 in fp8_e4m3fn!
                ku, vu = k_pool.view(torch.uint8), v_pool.view(torch.uint8)
                for bi, kl in enumerate(kv_lens):
                    p_lo, p_hi = int(kv_ind[bi]), int(kv_ind[bi + 1])
                    if p_hi > p_lo:
                        last_pid = int(kv_idx[p_hi - 1])
                        last_len = int(kv_last[bi])
                        if last_len < ps:
                            ku[last_pid, last_len:, :, :] = fill_b
                            vu[last_pid, :, :, last_len:] = fill_b
            qo_ind = torch.zeros(len(q_lens) + 1, dtype=torch.int32, device=dev)
            qo_ind[1:] = torch.tensor(q_lens, dtype=torch.int32, device=dev).cumsum(0)
            o_p = pp_bk.mxfp8_paged_prefill_fwd(
                qf_p, qs_p, k_pool, k_sc, v_pool, v_sc,
                qo_ind, kv_idx, kv_ind, kv_last,
                softmax_scale=1.0 / math.sqrt(128), causal=causal,
            )
            ref64 = _fp64_sdpa_ragged(q_p, ks, vs, q_lens, causal=causal, scale=1.0 / math.sqrt(128))
            attn_tail[f"{cname}_{tail_mode}"] = _metrics(o_p, ref64)

        # 2b. Decode paged: seq_lens=[0,1,31,32,33] ps=32 AND non-pow2 ps=96 [1,95,96,97,193]
        for cname, sl_list, ps in (
            ("dec_edge_ps32", [0, 1, 31, 32, 33], 32),
            ("dec_ps96", [1, 95, 96, 97, 193], 96),
        ):
            gd = torch.Generator(device=dev).manual_seed(5555)
            Bd, Hqd, Hkvd, Dd = len(sl_list), 16, 2, 128
            S_alloc = ((max(max(sl_list), ps) + ps - 1) // ps) * ps
            q_d = torch.randn(Bd, Hqd, Dd, device=dev, dtype=torch.bfloat16, generator=gd) * 0.5
            k_d = torch.randn(Bd, S_alloc, Hkvd, Dd, device=dev, dtype=torch.bfloat16, generator=gd) * 0.5
            v_d = torch.randn(Bd, S_alloc, Hkvd, Dd, device=dev, dtype=torch.bfloat16, generator=gd) * 0.5
            qf, qs = dec_bk.quantize_q_grouped(q_d, Hkvd)
            kc, ksc, vc, vsc = dec_bk.quantize_kv_to_paged(k_d, v_d, page_size=ps)
            n_p = S_alloc // ps
            kc_pool = kc.reshape(Bd * n_p, ps, Hkvd, Dd).contiguous()
            vc_pool = vc.reshape(Bd * n_p, Dd, Hkvd, ps).contiguous()
            bt = torch.arange(Bd * n_p, device=dev, dtype=torch.int32).reshape(Bd, n_p)
            sl_t = torch.tensor(sl_list, device=dev, dtype=torch.int32)
            if tail_mode != "zero":
                fill_b = 0x7E if tail_mode == "finite448" else 0x7F
                ku, vu = kc_pool.view(torch.uint8), vc_pool.view(torch.uint8)
                for bi, sl_v in enumerate(sl_list):
                    for pl in range(n_p):
                        pid = bi * n_p + pl
                        t0 = pl * ps
                        if t0 >= sl_v:
                            ku[pid].fill_(fill_b); vu[pid].fill_(fill_b)
                        elif t0 + ps > sl_v:
                            rem = sl_v - t0
                            ku[pid, rem:].fill_(fill_b); vu[pid, :, :, rem:].fill_(fill_b)
            ref_list = []
            for bi, sl_v in enumerate(sl_list):
                if sl_v == 0:
                    ref_list.append(torch.zeros((1, Hqd, Dd), dtype=torch.float64, device=dev))
                else:
                    ref_list.append(_fp64_sdpa_dense(
                        q_d[bi : bi + 1].unsqueeze(1), k_d[bi : bi + 1, :sl_v], v_d[bi : bi + 1, :sl_v],
                        causal=False, scale=1.0 / math.sqrt(Dd),
                    )[:, 0])
            ref64_d = torch.cat(ref_list, dim=0)
            for sp in (1, 8):
                o_d = dec_bk.mxfp8_decode_paged_fwd(
                    qf, qs, kc_pool, ksc, vc_pool, vsc, bt, sl_t,
                    softmax_scale=1.0 / math.sqrt(Dd), kv_split_k=sp,
                )
                attn_tail[f"{cname}_sp{sp}_{tail_mode}"] = _metrics(o_d, ref64_d)

    res["attn_tail"] = attn_tail

    # --- 3. Exponent-folding huge_qk sweep & softmax_scale=0.0 across prefill / paged_prefill / decode ---
    exp_sweep = {}
    B, S, Hq, Hkv, D = 1, 128, 8, 2, 128
    g_e = torch.Generator(device=dev).manual_seed(8888)
    v_e = torch.randn(B, S, Hkv, D, device=dev, dtype=torch.bfloat16, generator=g_e) * 0.5
    sc = 1.0 / math.sqrt(D)
    for mag in (1000.0, 2000.0, 4000.0, 8000.0, 12000.0, 16384.0, 32768.0, 50000.0, 65536.0, 80000.0, 100000.0):
        # Use non-power-of-two ratio so s_max * scale_log2 hits ULP rounding right at ~2^22..2^28!
        q_h = torch.ones(B, S, Hq, D, device=dev, dtype=torch.bfloat16) * mag
        k_h = torch.ones(B, S, Hkv, D, device=dev, dtype=torch.bfloat16) * (mag * 0.75)
        k_h[:, S // 2 :, :, :] = mag * 0.5
        qf, qs = pf_bk.pre_quantize_q(q_h)
        kf, ks = pf_bk.pre_quantize_k(k_h)
        vf, vs = pf_bk.pre_quantize_v(v_e)
        o_pf = pf_bk.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=sc, causal=False)
        ref64 = _fp64_sdpa_dense(q_h, k_h, v_e, causal=False, scale=sc)
        m = _metrics(o_pf, ref64)
        s_log2 = float(D * mag * (mag * 0.75) * sc * math.log2(math.e))
        exp_sweep[f"pf_mag{int(mag)}"] = (s_log2, m)

    # Also test exact s_log2 = 2^23 .. 2^28 using softmax_scale=1.0 and small finite Q, K (no BF16/FP8 scale overflow!)
    # Q = 1.0, K = 1.0 -> raw dot = 128.0. Varying softmax_scale drives new_max * scale_log2 cleanly from 2^18 to 2^28!
    q_u = torch.ones(B, S, Hq, D, device=dev, dtype=torch.bfloat16)
    k_u = torch.ones(B, S, Hkv, D, device=dev, dtype=torch.bfloat16)
    k_u[:, S // 2 :, :, :] = 0.5
    qf_u, qs_u = pf_bk.pre_quantize_q(q_u)
    kf_u, ks_u = pf_bk.pre_quantize_k(k_u)
    vf_u, vs_u = pf_bk.pre_quantize_v(v_e)
    for exp_p in (18, 20, 21, 22, 23, 24, 25, 26, 27):
        # Pick softmax_scale so 128 * softmax_scale * log2(e) = 2^exp_p + 0.375 * ulp
        target_mlog2 = (2.0 ** exp_p) * 1.13
        sc_p = target_mlog2 / (128.0 * math.log2(math.e))
        o_pf = pf_bk.mxfp8_fwd(qf_u, qs_u, kf_u, ks_u, vf_u, vs_u, softmax_scale=sc_p, causal=False)
        ref64 = _fp64_sdpa_dense(q_u, k_u, v_e, causal=False, scale=sc_p)
        exp_sweep[f"scale_2p{exp_p}"] = (target_mlog2, _metrics(o_pf, ref64))

    # softmax_scale = 0.0 on prefill & decode(sp=1, sp=8) with zero-filled tail!
    o_z_pf = pf_bk.mxfp8_fwd(qf_u, qs_u, kf_u, ks_u, vf_u, vs_u, softmax_scale=0.0, causal=True)
    ref_z_pf = _fp64_sdpa_dense(q_u, k_u, v_e, causal=True, scale=0.0)
    exp_sweep["zero_scale_pf_c1"] = (0.0, _metrics(o_z_pf, ref_z_pf))

    qf_d, qs_d = dec_bk.quantize_q_grouped(q_u[:, 0], Hkv)
    kc_d, ksc_d, vc_d, vsc_d = dec_bk.quantize_kv_to_paged(k_u, v_e, page_size=32)
    kc_p = kc_d.reshape(-1, 32, Hkv, D).contiguous()
    vc_p = vc_d.reshape(-1, D, Hkv, 32).contiguous()
    bt_d = torch.arange(4, device=dev, dtype=torch.int32).reshape(1, 4)
    sl_d = torch.tensor([33], device=dev, dtype=torch.int32)
    ref_z_dec = _fp64_sdpa_dense(q_u[:, :1], k_u[:, :33], v_e[:, :33], causal=False, scale=0.0)[:, 0]
    for sp in (1, 8):
        o_zd = dec_bk.mxfp8_decode_paged_fwd(qf_d, qs_d, kc_p, ksc_d, vc_p, vsc_d, bt_d, sl_d, softmax_scale=0.0, kv_split_k=sp)
        exp_sweep[f"zero_scale_dec_sl33_sp{sp}"] = (0.0, _metrics(o_zd, ref_z_dec))

    res["exp_sweep"] = exp_sweep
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
            print("V2 FAILED:", r_v2.stdout, r_v2.stderr)
            return 1

        env_ref = dict(os.environ)
        env_ref["PYTHONPATH"] = args.ref_python
        r_030 = subprocess.run(
            [sys.executable, __file__, "--worker-out", r030_pt],
            env=env_ref, capture_output=True, text=True,
        )
        if r_030.returncode != 0:
            print("0.3.0 FAILED:", r_030.stdout, r_030.stderr)
            return 1

        dv2 = torch.load(v2_pt, weights_only=False)
        d030 = torch.load(r030_pt, weights_only=False)

        print("================ 1. QUANTIZE_1x32 EXACT DIFFS & PROPER K-MAJOR SCALE CHECK ================")
        x_ood = dv2["x_ood"]
        labels = dv2["labels"]
        q64, s64 = _fp64_ue8m0_quant_1x32(x_ood)
        # Properly decode K-major [kb, m_pad] -> [M, kb]
        s_v2_km = dv2["q32_u_s"].reshape(-1).view(4, 8).t()
        s_030_km = d030["q32_u_s"].reshape(-1).view(4, 8).t()
        print(f"  q32_u_s (K-major decoded) vs FP64 bit-exact: {torch.equal(s_v2_km.view(torch.int32), s64.view(torch.int32))}")
        print(f"  q32_u_s v2 vs 0.3.0 bit-exact:              {torch.equal(s_v2_km.view(torch.int32), s_030_km.view(torch.int32))}")

        for mode_k in ("q32_u_q", "q32_f_q"):
            a, b = dv2[mode_k], d030[mode_k]
            diff_pos = (a != b).nonzero()
            print(f"\n  --- {mode_k}: {diff_pos.shape[0]} differing elements (v2 vs 0.3.0) ---")
            by_row = {}
            for r_i, c_i in diff_pos.tolist():
                by_row.setdefault(r_i, []).append(c_i)
            for r_i, cols in sorted(by_row.items()):
                c0 = cols[0]
                xval = float(x_ood[r_i, c0].float().item())
                print(
                    f"    row {r_i} ({labels[r_i]:18s}): {len(cols):3d} elems (cols {cols[0]}..{cols[-1]}), "
                    f"sample col {c0}: x={xval} -> v2=0x{int(a[r_i,c0]):02x} ({float(a[r_i,c0].view(torch.float8_e4m3fn).float())}) | "
                    f"030=0x{int(b[r_i,c0]):02x} ({float(b[r_i,c0].view(torch.float8_e4m3fn).float())}) | "
                    f"fp64=0x{int(q64.view(torch.uint8)[r_i,c0]):02x}"
                )

        print("\n================ 1b. silu_chunk_mul_quantize_1x32 (PROPER PACKED SCALE DECODE vs FP64) ================")
        gu = dv2["silu_gu"]
        g64, u64 = gu[:, :128].double(), gu[:, 128:].double()
        silu_ref64 = F.silu(g64) * u64
        # silu_s was saved as .t().contiguous() = [num_kp, m_pad]; transpose back to [m_pad, num_kp] for helper
        sc_v2 = _decode_packed_ue8m0_scales(dv2["silu_s"].t(), 4, 128)
        q_deq = dv2["silu_q"].view(torch.float8_e4m3fn).double().reshape(4, 4, 32) * sc_v2.unsqueeze(-1)
        q_deq = q_deq.reshape(4, 128)
        for ri, desc in enumerate(("linspace[-12,12]", "neg_tails[-12,-2]", "mid[-2,2]", "large[+-100]")):
            eq_q = torch.equal(dv2["silu_q"][ri], d030["silu_q"][ri])
            eq_s = torch.equal(dv2["silu_s"][:, ri], d030["silu_s"][:, ri])
            sl = slice(0, 128) if ri == 0 else slice(0, 32)
            m = _metrics(q_deq[ri, sl], silu_ref64[ri, sl])
            print(f"  row {ri} ({desc:18s}): eq_030(q={eq_q},s={eq_s}) | vs_fp64: cos={m['cos']:.6f} rel_l2={m['rel_l2']:.4e} max_abs={m['max_abs']:.4e}")
            if ri == 1:
                for j in (0, 8, 16, 24, 31):
                    print(f"    g={float(g64[1, j]):8.4f}: deq={float(q_deq[1, j]):12.5e} | fp64={float(silu_ref64[1, j]):12.5e}")

        print("\n================ 2. ATTENTION TAIL-SLOT POISONING (zero vs +448.0 vs 0x7F NaN, v2 vs 0.3.0) ================")
        for k in sorted(dv2["attn_tail"].keys()):
            mv = dv2["attn_tail"][k]
            m0 = d030["attn_tail"][k]
            print(
                f"  {k:32s} | v2: fin={str(mv['finite_c']):5s} nan={mv['nan_c']:5d} cos={mv['cos']:.6f} max={mv['max_abs']:.3e} | "
                f"030: fin={str(m0['finite_c']):5s} nan={m0['nan_c']:5d} cos={m0['cos']:.6f} max={m0['max_abs']:.3e}"
            )

        print("\n================ 3. EXPONENT-FOLDING (8.0 - new_max*scale_log2) & scale=0.0 (v2 vs 0.3.0) ================")
        for k in dv2["exp_sweep"].keys():
            sl2, mv = dv2["exp_sweep"][k]
            _, m0 = d030["exp_sweep"][k]
            print(
                f"  {k:24s} (m*s_log2={sl2:10.3e}) | "
                f"v2: fin={str(mv['finite_c']):5s} nan={mv['nan_c']:6d} cos={mv['cos']:.6f} rel={mv['rel_l2']:.3e} | "
                f"030: fin={str(m0['finite_c']):5s} nan={m0['nan_c']:6d} cos={m0['cos']:.6f} rel={m0['rel_l2']:.3e}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
