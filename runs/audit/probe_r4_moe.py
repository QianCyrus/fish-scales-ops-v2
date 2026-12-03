#!/usr/bin/env python3
"""Round-4 Adversarial Audit Probe 3: MoE Persistent Prefill, Small-M, Flat Combine, PDL & L2 Hints.

Targets:
1. 1-Warp shfl_up prefix scan + O(1) direct active-expert LUT (s_tile_off[129..256]):
   - Boundary G in {1, 2, 31, 32, 33, 64, 127, 128, 129, 256} (TP=1 & EP=2)
   - All-zero masked_m (0 active tokens / all remote -1)
   - Single hot expert M=4096 (G=128 & G=256)
   - Adversarial LUT disable boundary: G=128 with ONLY expert 0 / 32 / 127 having BM+1 rows (>1 tile)
2. All Round-4 routes (decode, dec16x128, dec16x128s4, mid32, pf64, pf64x256, prefill) +
   zero-SMEM SwiGLU (pf64x256) + odd N (128, 384, 640, 1408, 3072) + odd K (128, 384, 640) +
   cross-route bitwise determinism + _pick_decode_wide vs force_route/batch_invariant +
   padded buckets + Zipf skew + OOD spikes / NaN / Inf / -0.0 vs pure FP64!
3. PDL RAW race & continuous cross-tile TMA ring (FSO_DISABLE_PDL=0 vs 1):
   - Full MoE layer (M=1..4096, extreme skew, 50x eager + CUDA Graph + 2 concurrent streams)
   - Adversarial raw-op PDL chain (moe_combine release_at_start=1 -> quantize_1x32_packed / dense)
4. Flattened moe_combine_sm120 & moe_combine_small_sm120 (STRIDED=0, _ldg128_cs/_stg128_cs):
   - total_items = 32767 / 32768 / 32769 boundary
   - non-pow2 H//8 (H=8, 24, 56, 384, 2056), topk={1,2,4,8,9,12}
   - all-(-1), mixed -1, duplicate slots, bias + bias_scale, out=bias aliasing, out=dn[:M] aliasing
   - non-contiguous/strided out/dn/bias refusal, 8B misaligned refusal, H%8!=0 refusal
5. CUDA Graph in-place OOD mutation + 1,000-call varying-shape TMA descriptor leak test.
6. --subproc moe_racecheck for NVIDIA compute-sanitizer --tool racecheck across all Round-4 MoE kernels.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import torch

import fish_scales_ops as fso
from fish_scales_ops._ops import _moe_ops, _quant_ops, _dense_ops


def dequant_grouped_fp64(q_fp8: torch.Tensor, s_i32: torch.Tensor, rows: int, K: int) -> torch.Tensor:
    """Exact FP64 dequant of [rows, K] fp8 with K-major scales [K//128, rows] int32."""
    kp = K // 128
    sb = s_i32.reshape(kp, rows).t().contiguous().view(torch.uint8)  # [rows, kp*4]
    sc = torch.pow(2.0, (sb.to(torch.int64) - 127).double())
    return (q_fp8.double().reshape(rows, K // 32, 32) * sc.unsqueeze(-1)).reshape(rows, K)


def dequant_3d_fp64(q_fp8: torch.Tensor, s_i32: torch.Tensor) -> torch.Tensor:
    """Exact FP64 dequant of [G, R, K] fp8 with [G, K//128, R] int32."""
    G, R, K = q_fp8.shape
    kp = K // 128
    # When kp == 1, transpose(1, 2) has size-1 last dim with stride R so .contiguous() is a no-op;
    # .clone(memory_format=torch.contiguous_format) guarantees stride(-1) == 1 for .view(torch.uint8).
    sb = s_i32.reshape(G, kp, R).transpose(1, 2).clone(memory_format=torch.contiguous_format).view(torch.uint8)
    sc = torch.pow(2.0, (sb.to(torch.int64) - 127).double())
    return (q_fp8.double().reshape(G, R, K // 32, 32) * sc.unsqueeze(-1)).reshape(G, R, K)


def quant_3d_bf16(x_3d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [G, R, K] bf16 -> (q [G, R, K] fp8, s [G, K//128, R] int32) using fso quantize_1x32_packed."""
    G, R, K = x_3d.shape
    kp = K // 128
    q_list, s_list = [], []
    for g in range(G):
        qg, sg = _quant_ops.quantize_1x32_packed(x_3d[g].contiguous(), True)
        # sg is [R, kp] with stride (1, R) -> transpose to [kp, R] contiguous!
        q_list.append(qg)
        s_list.append(sg.t().contiguous())
    return torch.stack(q_list, dim=0).contiguous(), torch.stack(s_list, dim=0).contiguous()


def metrics(cand: torch.Tensor, ref64: torch.Tensor) -> tuple[float, float, float, bool]:
    c = cand.double()
    r = ref64.double()
    fin = bool(torch.isfinite(c).all().item()) and bool(torch.isfinite(r).all().item())
    if not fin:
        return float("nan"), float("nan"), float("nan"), False
    diff = c - r
    mx = float(diff.abs().max().item()) if diff.numel() else 0.0
    rn = float(r.norm().item())
    cn = float(c.norm().item())
    if rn == 0.0 and cn == 0.0:
        return 1.0, 0.0, 0.0, True
    rel = float(diff.norm().item()) / (rn + 1e-30)
    cos = float((c.flatten() @ r.flatten()).item()) / (cn * rn + 1e-30)
    return cos, rel, mx, True


def fp64_moe_ref(x_bf16, w13_bf16, w2_bf16, topk_ids, topk_w):
    """Pure FP64 MoE reference on BF16 inputs."""
    M, H = x_bf16.shape
    E, two_I, _ = w13_bf16.shape
    I = two_I // 2
    xd = x_bf16.double()
    w13d = w13_bf16.double()
    w2d = w2_bf16.double()
    out = torch.zeros((M, H), dtype=torch.float64, device=x_bf16.device)
    ids_cpu = topk_ids.cpu().tolist()
    wts_d = topk_w.double()
    # Group by expert for speed
    by_e: dict[int, list[tuple[int, int]]] = {}
    for m, row in enumerate(ids_cpu):
        for k_i, e in enumerate(row):
            if 0 <= e < E:
                by_e.setdefault(e, []).append((m, k_i))
    for e, pairs in by_e.items():
        ms = torch.tensor([p[0] for p in pairs], device=x_bf16.device, dtype=torch.long)
        ks = torch.tensor([p[1] for p in pairs], device=x_bf16.device, dtype=torch.long)
        xe = xd[ms]  # [n, H]
        gu = xe @ w13d[e].t()  # [n, 2I]
        gate, up = gu[:, :I], gu[:, I:]
        h = (gate / (1.0 + torch.exp(-gate))) * up
        dn = h @ w2d[e].t()  # [n, H]
        w = wts_d[ms, ks].unsqueeze(-1)
        out.index_add_(0, ms, dn * w)
    return out


def fp64_grouped_bf16_masked(a_fp8, sa, w_fp8, sw, masked_m):
    G, m_cap, K = a_fp8.shape
    N = w_fp8.shape[1]
    ad = dequant_3d_fp64(a_fp8, sa)
    wd = dequant_3d_fp64(w_fp8, sw)
    out = torch.zeros((G, m_cap, N), dtype=torch.float64, device=a_fp8.device)
    mm = masked_m.cpu().tolist()
    for g in range(G):
        cnt = mm[g]
        if cnt > 0:
            out[g, :cnt] = ad[g, :cnt] @ wd[g].t()
    return out


def fp64_grouped_swiglu_masked(a_fp8, sa, w13_fp8, sw13, masked_m):
    G, m_cap, K = a_fp8.shape
    I = w13_fp8.shape[1] // 2
    ad = dequant_3d_fp64(a_fp8, sa)
    wd = dequant_3d_fp64(w13_fp8, sw13)
    out = torch.zeros((G, m_cap, I), dtype=torch.float64, device=a_fp8.device)
    mm = masked_m.cpu().tolist()
    for g in range(G):
        cnt = mm[g]
        if cnt > 0:
            gu = ad[g, :cnt] @ wd[g].t()
            # Fused SwiGLU expects w13_interleaved layout: even cols = gate, odd cols = up!
            gate, up = gu[:, 0::2], gu[:, 1::2]
            out[g, :cnt] = (gate / (1.0 + torch.exp(-gate))) * up
    return out


def run_subproc(mode: str, extra_env: dict[str, str] | None = None, timeout_s: int = 45) -> tuple[int, str]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(
            [sys.executable, __file__, "--subproc", mode],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired as exc:
        out = ((exc.stdout or b"").decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        return 124, f"TIMEOUT({timeout_s}s)! partial={out}"


def subproc_force_route_test():
    """Run all masked & compact BF16 + SwiGLU checks under the env's FSO_FORCE_TILE."""
    dev = torch.device("cuda:0")
    torch.manual_seed(1234)
    ft = os.environ.get("FSO_FORCE_TILE", "auto")
    # 1) LUT disable boundary: G=128, m_cap=128, K=256, N=512 (SwiGLU I=256)
    # Test 4 masked_m patterns:
    #   a) all_zero (0 active tokens!)
    #   b) all_1tile (every expert has <= 16 rows -> direct LUT active!)
    #   c) last_expert_2tile (experts 0..126 have 4 rows, ONLY expert 127 has 72 rows -> > BM=64 -> LUT disabled!)
    #   d) first_expert_2tile (ONLY expert 0 has 72 rows, experts 1..127 have 3 rows)
    G, m_cap, K, N = 128, 128, 256, 512
    a_bf = torch.randn(G, m_cap, K, device=dev, dtype=torch.bfloat16) * 0.25
    w_bf = torch.randn(G, N, K, device=dev, dtype=torch.bfloat16) * 0.25
    aq, sa = quant_3d_bf16(a_bf)
    wq, sw = quant_3d_bf16(w_bf)
    patterns = {
        "all_zero": [0] * G,
        "all_1tile": [(g % 15) + 1 for g in range(G)],
        "only_e127_big": [4] * (G - 1) + [72],
        "only_e0_big": [72] + [3] * (G - 1),
        "only_e32_big": [2] * 32 + [72] + [2] * (G - 33),
    }
    fails = 0
    for pname, counts in patterns.items():
        mm = torch.tensor(counts, dtype=torch.int32, device=dev)
        y = _moe_ops.linear_mxfp8_grouped_masked(aq, wq, sa, sw, mm, expected_m=max(1, max(counts)))
        hq, sh = _moe_ops.linear_mxfp8_grouped_masked_swiglu(aq, wq, sa, sw, mm, expected_m=max(1, max(counts)))
        ref_y = fp64_grouped_bf16_masked(aq, sa, wq, sw, mm)
        ref_h = fp64_grouped_swiglu_masked(aq, sa, wq, sw, mm)
        hd = dequant_3d_fp64(hq, sh)
        # Check ONLY active rows [g, :counts[g]] (inactive rows are intentionally untouched by masked GEMM)
        if sum(counts) == 0:
            ok_y = True
            ok_h = True
            cy = ch = 1.0
        else:
            ys, rys, hs, rhs = [], [], [], []
            for g, cnt in enumerate(counts):
                if cnt > 0:
                    ys.append(y[g, :cnt]); rys.append(ref_y[g, :cnt])
                    hs.append(hd[g, :cnt]); rhs.append(ref_h[g, :cnt])
            cy, ry, my, fy = metrics(torch.cat(ys), torch.cat(rys))
            ch, rh, mh, fh = metrics(torch.cat(hs), torch.cat(rhs))
            ok_y = fy and cy > 0.9999 and ry < 5e-3
            ok_h = fh and ch > 0.998 and rh < 8e-2
        if not (ok_y and ok_h):
            fails += 1
            print(f"  FAIL ft={ft} {pname}: y=({cy:.6f}) h=({ch:.6f})", flush=True)

    # 2) Odd N not divisible by 256 (128, 384, 640, 1408) & Odd K (128, 384, 640)
    odd_fails = 0
    for N_odd in (128, 384, 640, 1408):
        for K_odd in (128, 384, 640):
            a_o = torch.randn(33, 64, K_odd, device=dev, dtype=torch.bfloat16) * 0.25
            w_o = torch.randn(33, N_odd, K_odd, device=dev, dtype=torch.bfloat16) * 0.25
            aqo, sao = quant_3d_bf16(a_o)
            wqo, swo = quant_3d_bf16(w_o)
            mmo = torch.tensor([(g * 7) % 65 for g in range(33)], dtype=torch.int32, device=dev)
            yo = _moe_ops.linear_mxfp8_grouped_masked(aqo, wqo, sao, swo, mmo, expected_m=32)
            ryo = fp64_grouped_bf16_masked(aqo, sao, wqo, swo, mmo)
            ys, rys = [], []
            for g, cnt in enumerate(mmo.cpu().tolist()):
                if cnt > 0:
                    ys.append(yo[g, :cnt]); rys.append(ryo[g, :cnt])
            cy, ry, _, fy = metrics(torch.cat(ys), torch.cat(rys))
            if not (fy and cy > 0.9999 and ry < 5e-3):
                odd_fails += 1
                print(f"  FAIL odd_bf16 ft={ft} N={N_odd} K={K_odd}: cos={cy:.6f} rel={ry:.4e}", flush=True)
            if (N_odd // 2) % 128 == 0:
                hqo, sho = _moe_ops.linear_mxfp8_grouped_masked_swiglu(aqo, wqo, sao, swo, mmo, expected_m=32)
                rho = fp64_grouped_swiglu_masked(aqo, sao, wqo, swo, mmo)
                hdo = dequant_3d_fp64(hqo, sho)
                hs, rhs = [], []
                for g, cnt in enumerate(mmo.cpu().tolist()):
                    if cnt > 0:
                        hs.append(hdo[g, :cnt]); rhs.append(rho[g, :cnt])
                ch, rh, _, fh = metrics(torch.cat(hs), torch.cat(rhs))
                if not (fh and ch > 0.998 and rh < 8e-2):
                    odd_fails += 1
                    print(f"  FAIL odd_swiglu ft={ft} N={N_odd} K={K_odd}: cos={ch:.6f} rel={rh:.4e}", flush=True)

    # 3) Save bitwise fingerprint of deterministic (G=16, m_cap=64, K=512, N=512) for cross-route check!
    torch.manual_seed(777)
    a_d = torch.randn(16, 64, 512, device=dev, dtype=torch.bfloat16) * 0.25
    w_d = torch.randn(16, 512, 512, device=dev, dtype=torch.bfloat16) * 0.25
    aqd, sad = quant_3d_bf16(a_d)
    wqd, swd = quant_3d_bf16(w_d)
    mmd = torch.tensor([1, 7, 16, 17, 31, 32, 33, 63, 64, 0, 5, 19, 44, 64, 12, 61], dtype=torch.int32, device=dev)
    yd = _moe_ops.linear_mxfp8_grouped_masked(aqd, wqd, sad, swd, mmd, expected_m=32)
    hqd, shd = _moe_ops.linear_mxfp8_grouped_masked_swiglu(aqd, wqd, sad, swd, mmd, expected_m=32)
    # Hash only active rows!
    y_act = torch.cat([yd[g, :int(mmd[g].item())].view(torch.uint16).flatten() for g in range(16) if int(mmd[g].item()) > 0])
    h_act = torch.cat([hqd[g, :int(mmd[g].item())].view(torch.uint8).flatten() for g in range(16) if int(mmd[g].item()) > 0])
    s_act = torch.cat([shd[g, :, :int(mmd[g].item())].view(torch.uint32).flatten() for g in range(16) if int(mmd[g].item()) > 0])
    import hashlib
    hy = hashlib.sha256(y_act.cpu().numpy().tobytes()).hexdigest()[:12]
    hh = hashlib.sha256(h_act.cpu().numpy().tobytes()).hexdigest()[:12]
    hs = hashlib.sha256(s_act.cpu().numpy().tobytes()).hexdigest()[:12]
    print(f"RESULT ft={ft:10s} lut_fails={fails}/5 odd_fails={odd_fails} sha_bf16={hy} sha_sw_q={hh} sha_sw_s={hs}", flush=True)


def subproc_pdl_full_moe():
    """Full MoE layer stress under current FSO_DISABLE_PDL: M=1..4096, skew, eager + graph + 2 streams + raw PDL chain."""
    dev = torch.device("cuda:0")
    pdl_dis = os.environ.get("FSO_DISABLE_PDL", "0")
    torch.manual_seed(2026)
    E, H, I, topk = 128, 2048, 512, 8
    w13_bf = torch.randn(E, 2 * I, H, device=dev, dtype=torch.bfloat16) / math.sqrt(H)
    w2_bf = torch.randn(E, H, I, device=dev, dtype=torch.bfloat16) / math.sqrt(I)
    ex = fso.moe.prepare_experts(w13_bf, w2_bf, format="mxfp8")

    import hashlib
    hashes = {}
    fails = 0
    for tag, M, mode in [
        ("M1_unif", 1, "unif"),
        ("M4_unif", 4, "unif"),
        ("M8_skew", 8, "hot0"),
        ("M16_unif", 16, "unif"),
        ("M128_unif", 128, "unif"),
        ("M512_zipf", 512, "zipf"),
        ("M4096_hot0", 4096, "hot0"),
    ]:
        torch.manual_seed(100 + M)
        x = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.5
        if mode == "hot0":
            # Every token routes to experts 0..7 (extreme skew -> single hot experts with M=4096 rows!)
            ids = torch.arange(topk, device=dev, dtype=torch.int32).unsqueeze(0).expand(M, topk).contiguous()
            wts = torch.full((M, topk), 1.0 / topk, device=dev, dtype=torch.float32)
        elif mode == "zipf":
            probs = 1.0 / torch.arange(1, E + 1, dtype=torch.float32, device=dev) ** 1.3
            probs = probs / probs.sum()
            ids = torch.multinomial(probs.unsqueeze(0).expand(M, -1), topk, replacement=False).to(torch.int32)
            wts = torch.softmax(torch.randn(M, topk, device=dev, dtype=torch.float32), dim=-1)
        else:
            logits = torch.randn(M, E, device=dev, dtype=torch.float32)
            ids = torch.topk(logits, topk, dim=-1).indices.to(torch.int32).contiguous()
            wts = torch.softmax(torch.randn(M, topk, device=dev, dtype=torch.float32), dim=-1)

        # Warmup + 30x eager stability check
        y0 = fso.moe.layer(x, ex, ids, wts)
        torch.cuda.synchronize()
        det_bad = 0
        for _ in range(30):
            y_cur = fso.moe.layer(x, ex, ids, wts)
            if not torch.equal(y_cur, y0):
                det_bad += 1
        torch.cuda.synchronize()

        # CUDA Graph 30x back-to-back replay check
        g = torch.cuda.CUDAGraph()
        s_cap = torch.cuda.Stream()
        with torch.cuda.stream(s_cap):
            _ = fso.moe.layer(x, ex, ids, wts)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s_cap):
            yg = fso.moe.layer(x, ex, ids, wts)
        for _ in range(30):
            g.replay()
        torch.cuda.synchronize()
        graph_eq = bool(torch.equal(yg, y0))

        # FP64 reference check (full for M<=512, subset rows for M=4096)
        if M <= 512:
            ref = fp64_moe_ref(x, w13_bf, w2_bf, ids, wts)
            c, r, mx, fin = metrics(y0, ref)
        else:
            sel = torch.cat([torch.arange(0, 16, device=dev), torch.arange(M - 16, M, device=dev)])
            ref = fp64_moe_ref(x[sel], w13_bf, w2_bf, ids[sel], wts[sel])
            c, r, mx, fin = metrics(y0[sel], ref)
            fin = fin and bool(torch.isfinite(y0).all().item())
        ok = fin and c > 0.99 and r < 0.15 and det_bad == 0 and graph_eq
        if not ok:
            fails += 1
        h_hex = hashlib.sha256(y0.view(torch.uint16).cpu().numpy().tobytes()).hexdigest()[:12]
        hashes[tag] = h_hex
        print(f"  pdl_dis={pdl_dis} {tag:12s}: cos={c:.6f} rel={r:.4e} det_bad={det_bad}/30 graph_eq={graph_eq} sha={h_hex} {'PASS' if ok else 'FAIL'}", flush=True)

    # Adversarial Raw-Op PDL Chain: moe_combine (release_at_start=1!) -> quantize_1x32_packed & linear_mxfp8_bf16x!
    # Also test 2 concurrent streams running full MoE layer!
    M_c = 1024
    dn_c = torch.randn(M_c * topk, H, device=dev, dtype=torch.bfloat16) * 0.5
    sof_c = torch.arange(M_c * topk, device=dev, dtype=torch.int32)
    tw_c = torch.full((M_c, topk), 0.125, device=dev, dtype=torch.float32)
    w_lin = torch.randn(H, H, device=dev, dtype=torch.bfloat16) * 0.1
    wq_l, sw_l = _quant_ops.quantize_1x32_packed(w_lin, True)
    # Reference with explicit sync between moe_combine and consumer
    yc_ref = _moe_ops.moe_combine(dn_c, sof_c, tw_c)
    torch.cuda.synchronize()
    xq_ref, sx_ref = _quant_ops.quantize_1x32_packed(yc_ref, True)
    y_lin_ref = _dense_ops.linear_mxfp8_raw(xq_ref, wq_l, sx_ref, sw_l)
    torch.cuda.synchronize()

    # Back-to-back without sync inside CUDA graph (50x replay)
    s_p = torch.cuda.Stream()
    with torch.cuda.stream(s_p):
        _yc = _moe_ops.moe_combine(dn_c, sof_c, tw_c)
        _xq, _sx = _quant_ops.quantize_1x32_packed(_yc, True)
        _ = _dense_ops.linear_mxfp8_raw(_xq, wq_l, _sx, sw_l)
    torch.cuda.synchronize()
    gp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gp, stream=s_p):
        yc_g = _moe_ops.moe_combine(dn_c, sof_c, tw_c)
        xq_g, sx_g = _quant_ops.quantize_1x32_packed(yc_g, True)
        yl_g = _dense_ops.linear_mxfp8_raw(xq_g, wq_l, sx_g, sw_l)
    chain_bad = 0
    for _ in range(50):
        gp.replay()
        torch.cuda.synchronize()
        if not torch.equal(yl_g, y_lin_ref):
            chain_bad += 1
    # Also test moe_combine (M=8) -> linear_mxfp8_bf16x (small-M kernel reading combine output!)
    dn_s = torch.randn(8 * topk, H, device=dev, dtype=torch.bfloat16) * 0.5
    sof_s = torch.arange(8 * topk, device=dev, dtype=torch.int32)
    tw_s = torch.full((8, topk), 0.125, device=dev, dtype=torch.float32)
    ycs_ref = _moe_ops.moe_combine(dn_s, sof_s, tw_s)
    torch.cuda.synchronize()
    ybf_ref = _dense_ops.linear_mxfp8_bf16x(ycs_ref, wq_l, sw_l)
    torch.cuda.synchronize()
    gs = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s_p):
        _ = _dense_ops.linear_mxfp8_bf16x(_moe_ops.moe_combine(dn_s, sof_s, tw_s), wq_l, sw_l)
    torch.cuda.synchronize()
    with torch.cuda.graph(gs, stream=s_p):
        ycs_g = _moe_ops.moe_combine(dn_s, sof_s, tw_s)
        ybf_g = _dense_ops.linear_mxfp8_bf16x(ycs_g, wq_l, sw_l)
    chain_small_bad = 0
    for _ in range(50):
        gs.replay()
        torch.cuda.synchronize()
        if not torch.equal(ybf_g, ybf_ref):
            chain_small_bad += 1

    # 2 concurrent streams running full MoE layer
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    x_a = torch.randn(64, H, device=dev, dtype=torch.bfloat16) * 0.5
    x_b = torch.randn(64, H, device=dev, dtype=torch.bfloat16) * 0.5
    ids_a = torch.topk(torch.randn(64, E, device=dev), topk, dim=-1).indices.to(torch.int32).contiguous()
    ids_b = torch.topk(torch.randn(64, E, device=dev), topk, dim=-1).indices.to(torch.int32).contiguous()
    wts_a = torch.softmax(torch.randn(64, topk, device=dev), dim=-1)
    wts_b = torch.softmax(torch.randn(64, topk, device=dev), dim=-1)
    ya_ref = fso.moe.layer(x_a, ex, ids_a, wts_a)
    yb_ref = fso.moe.layer(x_b, ex, ids_b, wts_b)
    torch.cuda.synchronize()
    conc_bad = 0
    for _ in range(20):
        with torch.cuda.stream(s1):
            ya = fso.moe.layer(x_a, ex, ids_a, wts_a)
        with torch.cuda.stream(s2):
            yb = fso.moe.layer(x_b, ex, ids_b, wts_b)
        torch.cuda.synchronize()
        if not (torch.equal(ya, ya_ref) and torch.equal(yb, yb_ref)):
            conc_bad += 1
    print(f"  pdl_dis={pdl_dis} SUMMARY: layer_fails={fails} chain_quant_bad={chain_bad}/50 chain_bf16x_bad={chain_small_bad}/50 conc2stream_bad={conc_bad}/20", flush=True)


def subproc_moe_racecheck():
    """Single launch of every Round-4 MoE kernel for compute-sanitizer --tool racecheck."""
    dev = torch.device("cuda:0")
    torch.manual_seed(17)
    G, m_cap, K, N = 32, 64, 256, 512
    a_bf = torch.randn(G, m_cap, K, device=dev, dtype=torch.bfloat16) * 0.25
    w_bf = torch.randn(G, N, K, device=dev, dtype=torch.bfloat16) * 0.25
    aq, sa = quant_3d_bf16(a_bf)
    wq, sw = quant_3d_bf16(w_bf)
    # Mix of 1-tile and 2-tile experts to exercise prefix scan + LUT + persistent multi-tile!
    mm = torch.tensor([(g * 5) % 65 for g in range(G)], dtype=torch.int32, device=dev)
    # Direct LUT active case (<= 16 rows)
    mm_small = torch.tensor([(g % 8) + 1 for g in range(G)], dtype=torch.int32, device=dev)
    # Use raw _cached_kernel via _moe_ops.linear_mxfp8_grouped_masked with expected_m selecting each route:
    # 1) dec16x128s4 (m_cap=8, max_active_groups=8)
    aq8, sa8 = quant_3d_bf16(torch.randn(128, 8, 256, device=dev, dtype=torch.bfloat16) * 0.25)
    wq8, sw8 = quant_3d_bf16(torch.randn(128, 512, 256, device=dev, dtype=torch.bfloat16) * 0.25)
    mm8 = torch.zeros(128, dtype=torch.int32, device=dev); mm8[:8] = 4
    print("LAUNCH dec16x128s4_bf16", flush=True)
    _ = _moe_ops.linear_mxfp8_grouped_masked(aq8, wq8, sa8, sw8, mm8, expected_m=4, max_active_groups=8)
    torch.cuda.synchronize()
    print("LAUNCH dec16x128_bf16", flush=True)
    mm8b = torch.zeros(128, dtype=torch.int32, device=dev); mm8b[:64] = 4
    _ = _moe_ops.linear_mxfp8_grouped_masked(aq8, wq8, sa8, sw8, mm8b, expected_m=4, max_active_groups=64)
    torch.cuda.synchronize()
    print("LAUNCH pf64_bf16", flush=True)
    _ = _moe_ops.linear_mxfp8_grouped_masked(aq, wq, sa, sw, mm, expected_m=32)
    torch.cuda.synchronize()
    print("LAUNCH pf64x256_bf16", flush=True)
    _ = _moe_ops.linear_mxfp8_grouped_masked(aq, wq, sa, sw, mm, expected_m=64)
    torch.cuda.synchronize()
    print("LAUNCH pf64x256_swiglu", flush=True)
    _ = _moe_ops.linear_mxfp8_grouped_masked_swiglu(aq, wq, sa, sw, mm, expected_m=64)
    torch.cuda.synchronize()
    print("LAUNCH prefill_masked_bf16 (N=384 forces 128x128)", flush=True)
    wq384, sw384 = quant_3d_bf16(torch.randn(G, 384, K, device=dev, dtype=torch.bfloat16) * 0.25)
    _ = _moe_ops.linear_mxfp8_grouped_masked(aq, wq384, sa, sw384, mm, expected_m=128)
    torch.cuda.synchronize()
    print("LAUNCH moe_combine_sm120 (total_items > 32768)", flush=True)
    dn = torch.randn(512 * 8, 1024, device=dev, dtype=torch.bfloat16) * 0.25
    sof = torch.arange(512 * 8, device=dev, dtype=torch.int32)
    tw = torch.full((512, 8), 0.125, device=dev, dtype=torch.float32)
    _ = _moe_ops.moe_combine(dn, sof, tw)
    torch.cuda.synchronize()
    print("ALL_MOE_RACECHECK_LAUNCHES_DONE", flush=True)


def run_main():
    dev = torch.device("cuda:0")
    print("=" * 72)
    print("ROUND-4 AUDIT PROBE 3: MoE PERSISTENT PREFILL, SMALL-M, COMBINE & PDL")
    print("=" * 72)

    # ------------------------------------------------------------------
    # [1] 1-Warp shfl_up Prefix Scan & Direct LUT Group-Count Boundaries
    # ------------------------------------------------------------------
    print("\n[1] 1-Warp Prefix Scan & Direct LUT Boundaries (G in {1,2,31,32,33,64,127,128,129,256}, all-0, single hot M=4096)")
    torch.manual_seed(42)
    g_fails = 0
    for G in (1, 2, 31, 32, 33, 64, 127, 128, 129, 256):
        K, N, m_cap = 256, 512, 64
        a_bf = torch.randn(G, m_cap, K, device=dev, dtype=torch.bfloat16) * 0.25
        w_bf = torch.randn(G, N, K, device=dev, dtype=torch.bfloat16) * 0.25
        aq, sa = quant_3d_bf16(a_bf)
        wq, sw = quant_3d_bf16(w_bf)
        # Mix of 0, 1..16 (1-tile), and 17..64 rows
        counts_mix = [0 if (g % 5 == 0 and G > 1) else ((g * 13) % m_cap) + 1 for g in range(G)]
        counts_1t = [(g % 15) + 1 for g in range(G)]
        for ctag, counts, em, mag in [
            ("1tile_dec16x128", counts_1t, 4, min(G, 64)),
            ("mix_pf64", counts_mix, 32, G),
            ("mix_pf64x256", counts_mix, 64, G),
            ("all_zero", [0] * G, 64, G),
        ]:
            mm = torch.tensor(counts, dtype=torch.int32, device=dev)
            y = _moe_ops.linear_mxfp8_grouped_masked(aq, wq, sa, sw, mm, expected_m=em, max_active_groups=mag)
            hq, sh = _moe_ops.linear_mxfp8_grouped_masked_swiglu(aq, wq, sa, sw, mm, expected_m=em, max_active_groups=mag)
            if sum(counts) == 0:
                continue
            ref_y = fp64_grouped_bf16_masked(aq, sa, wq, sw, mm)
            ref_h = fp64_grouped_swiglu_masked(aq, sa, wq, sw, mm)
            hd = dequant_3d_fp64(hq, sh)
            ys = torch.cat([y[g, :c] for g, c in enumerate(counts) if c > 0])
            rys = torch.cat([ref_y[g, :c] for g, c in enumerate(counts) if c > 0])
            hs = torch.cat([hd[g, :c] for g, c in enumerate(counts) if c > 0])
            rhs = torch.cat([ref_h[g, :c] for g, c in enumerate(counts) if c > 0])
            cy, ry, _, fy = metrics(ys, rys)
            ch, rh, _, fh = metrics(hs, rhs)
            if not (fy and fh and cy > 0.9999 and ry < 5e-3 and ch > 0.998 and rh < 8e-2):
                g_fails += 1
                print(f"  FAIL G={G} {ctag}: y=({cy:.6f},{ry:.4e}) h=({ch:.6f},{rh:.4e})", flush=True)
    print(f"  Group-count boundary sweep (10 G x 4 configs = 40 BF16 + 40 SwiGLU): fails={g_fails}/40", flush=True)

    # Full MoE layer with E=256 (TP=1) and E=128 (EP=2): all-remote (-1), single hot expert M=4096, padded bucket!
    for E_test in (128, 256):
        H, I, topk = 1024, 512, 8
        w13_t = torch.randn(E_test, 2 * I, H, device=dev, dtype=torch.bfloat16) / math.sqrt(H)
        w2_t = torch.randn(E_test, H, I, device=dev, dtype=torch.bfloat16) / math.sqrt(I)
        ex_t = fso.moe.prepare_experts(w13_t, w2_t, format="mxfp8")
        # a) All remote (-1) -> 0 active tokens!
        x0 = torch.randn(32, H, device=dev, dtype=torch.bfloat16) * 0.5
        ids_rem = torch.full((32, topk), -1, device=dev, dtype=torch.int32)
        wts_rem = torch.full((32, topk), 0.125, device=dev, dtype=torch.float32)
        y_rem = fso.moe.layer(x0, ex_t, ids_rem, wts_rem)
        rem_ok = bool((y_rem == 0.0).all().item())
        # b) Single hot expert (expert E_test-1 gets ALL 4096 tokens!)
        x_hot = torch.randn(4096, H, device=dev, dtype=torch.bfloat16) * 0.5
        ids_hot = torch.full((4096, 1), E_test - 1, device=dev, dtype=torch.int32)
        wts_hot = torch.ones((4096, 1), device=dev, dtype=torch.float32)
        y_hot = fso.moe.layer(x_hot, ex_t, ids_hot, wts_hot)
        sel = torch.cat([torch.arange(0, 16, device=dev), torch.arange(4080, 4096, device=dev)])
        ref_hot = fp64_moe_ref(x_hot[sel], w13_t, w2_t, ids_hot[sel], wts_hot[sel])
        chot, rhot, _, fhot = metrics(y_hot[sel], ref_hot)
        # c) Padded bucket: M=512 with live=1 and live=0!
        x_pad = torch.randn(512, H, device=dev, dtype=torch.bfloat16) * 0.5
        logits_pad = torch.randn(512, E_test, device=dev, dtype=torch.bfloat16)
        n_live_1 = torch.tensor([1], dtype=torch.int32, device=dev)
        n_live_0 = torch.tensor([0], dtype=torch.int32, device=dev)
        ids_p1, wts_p1, _ = _moe_ops.moe_topk_from_logits(logits_pad, topk, True, False, n_live_1, None)
        ids_p0, wts_p0, _ = _moe_ops.moe_topk_from_logits(logits_pad, topk, True, False, n_live_0, None)
        y_p1 = fso.moe.layer(x_pad, ex_t, ids_p1, wts_p1)
        y_p0 = fso.moe.layer(x_pad, ex_t, ids_p0, wts_p0)
        ref_p1 = fp64_moe_ref(x_pad[:1], w13_t, w2_t, ids_p1[:1], wts_p1[:1])
        cp1, rp1, _, fp1 = metrics(y_p1[:1], ref_p1)
        p1_tail_zero = bool((y_p1[1:] == 0.0).all().item())
        p0_all_zero = bool((y_p0 == 0.0).all().item())
        print(f"  E={E_test:3d}: all_remote_zero={rem_ok} | single_hot_M4096(cos={chot:.6f} rel={rhot:.4e} fin={fhot}) | pad_live1(cos={cp1:.6f} tail0={p1_tail_zero}) pad_live0={p0_all_zero}", flush=True)

    # ------------------------------------------------------------------
    # [2] All 7 Routes (FSO_FORCE_TILE) + LUT Disable + Odd N/K + Cross-Route Bitwise + _pick_decode_wide Check
    # ------------------------------------------------------------------
    print("\n[2] All 7 Routes (FSO_FORCE_TILE) + LUT Disable Boundary + Odd N/K + Cross-Route Bitwise Identity")
    sha_map = {}
    for ft in ("16,64", "16,128,2", "16,128,4", "32,128", "64,128", "64,256", "128,128"):
        rc, out = run_subproc("force_route", extra_env={"FSO_FORCE_TILE": ft}, timeout_s=45)
        print(f"  [ft={ft:8s}] rc={rc} | {out}", flush=True)
        for tok in out.split():
            if tok.startswith("sha_bf16="):
                sha_map.setdefault("bf16", {})[ft] = tok.split("=")[1]
            elif tok.startswith("sha_sw_q="):
                sha_map.setdefault("sw_q", {})[ft] = tok.split("=")[1]
            elif tok.startswith("sha_sw_s="):
                sha_map.setdefault("sw_s", {})[ft] = tok.split("=")[1]
    print(f"  Cross-route unique SHA counts: bf16={len(set(sha_map.get('bf16', {}).values()))} sw_q={len(set(sha_map.get('sw_q', {}).values()))} sw_s={len(set(sha_map.get('sw_s', {}).values()))}", flush=True)

    # Static/runtime check: does _pick_decode_wide bypass force_route=0 / batch_invariant=1?
    r_w_bf = _moe_ops._pick_decode_wide("decode", 4, 2048, 8, 170, is_swiglu=False)
    r_w_bf2 = _moe_ops._pick_decode_wide("decode", 4, 2048, 32, 170, is_swiglu=False)
    r_w_sw = _moe_ops._pick_decode_wide("decode", 4, 1024, 16, 170, is_swiglu=True)
    print(f"  _pick_decode_wide check (no bi/force guard!): mag=8->{r_w_bf} mag=32->{r_w_bf2} swiglu_mag=16->{r_w_sw}", flush=True)

    # OOD Spikes + NaN/Inf/-0.0 isolation on full MoE layer (pf64x256 + dec16x128)
    w13_o = torch.randn(32, 1024, 512, device=dev, dtype=torch.bfloat16) * 0.1
    w2_o = torch.randn(32, 512, 512, device=dev, dtype=torch.bfloat16) * 0.1
    ex_o = fso.moe.prepare_experts(w13_o, w2_o, format="mxfp8")
    x_sp = torch.randn(64, 512, device=dev, dtype=torch.bfloat16) * 0.1
    x_sp[:, :32] *= 256.0
    ids_sp = torch.arange(4, device=dev, dtype=torch.int32).unsqueeze(0).expand(64, 4).contiguous()
    wts_sp = torch.full((64, 4), 0.25, device=dev, dtype=torch.float32)
    y_sp = fso.moe.layer(x_sp, ex_o, ids_sp, wts_sp)
    ref_sp = fp64_moe_ref(x_sp, w13_o, w2_o, ids_sp, wts_sp)
    csp, rsp, mxsp, fsp = metrics(y_sp, ref_sp)
    print(f"  MoE OOD_spikes (M=64, 256x ch0..31): cos={csp:.6f} rel={rsp:.4e} max={mxsp:.4f} fin={fsp}", flush=True)

    x_edge = torch.ones(16, 512, device=dev, dtype=torch.bfloat16) * 0.25
    x_edge[0, 0] = float("nan")
    x_edge[1, 0] = float("inf")
    x_edge[2, :] = -0.0
    ids_e = torch.zeros((16, 1), device=dev, dtype=torch.int32)
    wts_e = torch.ones((16, 1), device=dev, dtype=torch.float32)
    y_e = fso.moe.layer(x_edge, ex_o, ids_e, wts_e)
    print(f"  MoE NaN/Inf/-0.0 isolation: row0_nan={bool(torch.isnan(y_e[0]).any())} row1_nonfin={bool((~torch.isfinite(y_e[1])).any())} row2_zero={bool((y_e[2]==0).all())} rows3+_all_fin={bool(torch.isfinite(y_e[3:]).all())}", flush=True)

    # ------------------------------------------------------------------
    # [3] PDL RAW Race & Continuous TMA Ring (FSO_DISABLE_PDL=0 vs 1)
    # ------------------------------------------------------------------
    print("\n[3] PDL RAW Race & Continuous TMA Ring (FSO_DISABLE_PDL=0 vs 1, Full Layer + Raw-Op Chain + 2-Stream)")
    rc0, out0 = run_subproc("pdl_full_moe", extra_env={"FSO_DISABLE_PDL": "0"}, timeout_s=90)
    print(f"  [PDL=1 (default)] rc={rc0}\n{out0}", flush=True)
    rc1, out1 = run_subproc("pdl_full_moe", extra_env={"FSO_DISABLE_PDL": "1"}, timeout_s=90)
    print(f"  [PDL=0 (disabled)] rc={rc1}\n{out1}", flush=True)
    # Compare SHAs between PDL=1 and PDL=0!
    def parse_shas(txt):
        d = {}
        for line in txt.splitlines():
            parts = line.split()
            if len(parts) >= 2 and "sha=" in line:
                tag = parts[1].rstrip(":")
                sha = [p.split("=")[1] for p in parts if p.startswith("sha=")][0]
                d[tag] = sha
        return d
    s0, s1 = parse_shas(out0), parse_shas(out1)
    pdl_eq = (s0 == s1) and len(s0) > 0
    print(f"  PDL=1 vs PDL=0 bit-for-bit identical across all 7 MoE shapes: {pdl_eq} (matched {sum(1 for k in s0 if s0.get(k)==s1.get(k))}/{len(s0)})", flush=True)

    # ------------------------------------------------------------------
    # [4] Flattened moe_combine_sm120 & moe_combine_small_sm120 (STRIDED=0)
    # ------------------------------------------------------------------
    print("\n[4] Flattened moe_combine_sm120 & moe_combine_small_sm120 (STRIDED=0, Boundaries, Aliasing, Validation)")
    comb_fails = 0
    # 4a: total_items boundary 32767 / 32768 / 32769 + non-pow2 H//8 + topk in {1,2,4,8,9,12}
    comb_cases = [
        ("ti=32767_small", 32767, 8, 2),       # H//8 = 1 -> total_items = 32767 (small)
        ("ti=32768_small", 32768, 8, 2),       # total_items = 32768 (small exact boundary)
        ("ti=32769_flat",  32769, 8, 2),       # total_items = 32769 (moe_combine_sm120 STRIDED=0!)
        ("nonpow2_H24",    15000, 24, 4),      # H//8 = 3, total_items = 45000 (flat)
        ("nonpow2_H56",    5000,  56, 8),      # H//8 = 7, total_items = 35000 (flat)
        ("nonpow2_H384",   1000,  384, 9),     # H//8 = 48, topk=9 (flat)
        ("nonpow2_H2056",  200,   2056, 12),   # H//8 = 257, topk=12 (flat)
        ("topk1_small",    37,    256, 1),     # topk=1 (small)
        ("M0_empty",       0,     256, 8),     # M=0 empty
    ]
    for tag, M, H, topk in comb_cases:
        torch.manual_seed(M + H + topk)
        n_slots = max(1, M * topk)
        dn = torch.randn(n_slots, H, device=dev, dtype=torch.bfloat16) * 0.5
        if M == 0:
            sof = torch.empty((0,), device=dev, dtype=torch.int32)
            tw = torch.empty((0, topk), device=dev, dtype=torch.float32)
            y = _moe_ops.moe_combine(dn, sof, tw)
            if y.shape != (0, H):
                comb_fails += 1
            continue
        # Mix valid, duplicate slots, and -1 remote slots!
        sof = torch.randint(0, n_slots, (M, topk), device=dev, dtype=torch.int32)
        sof[0, :] = -1  # all -1 row!
        if M > 1:
            sof[1, 0] = -1
            sof[1, -1] = sof[1, 0] if topk == 1 else 0  # dup or valid
        if M > 2 and topk >= 2:
            sof[2, :] = 0  # all duplicate same slot!
        tw = torch.randn(M, topk, device=dev, dtype=torch.float32) * 0.5
        bias = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.5
        bscale = torch.randn(M, device=dev, dtype=torch.float32) * 0.5
        out_buf = torch.empty((M, H), device=dev, dtype=torch.bfloat16)
        y = _moe_ops.moe_combine(dn, sof.reshape(-1), tw, bias, bscale, out_buf)
        # Pure FP64 ref on sampled rows (0, 1, 2, M//2, M-1)
        sel = sorted(set([0, min(1, M - 1), min(2, M - 1), M // 2, M - 1]))
        ref = torch.zeros((len(sel), H), dtype=torch.float64, device=dev)
        for ii, r in enumerate(sel):
            acc = torch.zeros(H, dtype=torch.float64, device=dev)
            for k_i in range(topk):
                sl = int(sof[r, k_i].item())
                if sl >= 0:
                    acc = acc + dn[sl].double() * float(tw[r, k_i].item())
            acc = acc + bias[r].double() * float(bscale[r].item())
            ref[ii] = acc
        c, rel, mx, fin = metrics(y[sel], ref)
        ok = fin and c > 0.9999 and rel < 1e-2 and (y.data_ptr() == out_buf.data_ptr())
        if not ok:
            comb_fails += 1
            print(f"  FAIL combine {tag}: cos={c:.6f} rel={rel:.4e} max={mx:.4f} fin={fin}", flush=True)
    print(f"  moe_combine 9 boundary/nonpow2/topk/all-1/dup/bias cases: fails={comb_fails}/9", flush=True)

    # 4b: Aliasing & Strided/Misaligned validation checks!
    M_v, H_v, topk_v = 256, 2048, 8  # total_items = 65536 > 32768 -> moe_combine_sm120 (STRIDED=0)
    dn_v = torch.randn(M_v * topk_v, H_v, device=dev, dtype=torch.bfloat16) * 0.5
    sof_v = torch.arange(M_v * topk_v, device=dev, dtype=torch.int32)
    tw_v = torch.full((M_v, topk_v), 0.125, device=dev, dtype=torch.float32)
    bias_v = torch.randn(M_v, H_v, device=dev, dtype=torch.bfloat16) * 0.5
    # Aliasing out=bias (in-place residual add: safe since elementwise 1:1!)
    ref_ab = _moe_ops.moe_combine(dn_v, sof_v, tw_v, bias_v.clone())
    bias_alias = bias_v.clone()
    _moe_ops.moe_combine(dn_v, sof_v, tw_v, bias_alias, None, bias_alias)
    print(f"  moe_combine out==bias aliasing exact_match: {bool(torch.equal(bias_alias, ref_ab))}", flush=True)

    # Aliasing out==dn[:M_v] (HAZARD check: cross-row read/write race if dn is overwritten while read!)
    dn_al = dn_v.clone()
    ref_ad = _moe_ops.moe_combine(dn_v, sof_v, tw_v)
    # Reverse slot order so thread m reads from high slots while low slots are overwritten
    sof_rev = torch.arange(M_v - 1, -1, -1, device=dev, dtype=torch.int32).unsqueeze(1).expand(M_v, topk_v).reshape(-1).contiguous()
    ref_rev = _moe_ops.moe_combine(dn_v, sof_rev, tw_v)
    try:
        _moe_ops.moe_combine(dn_al, sof_rev, tw_v, None, None, dn_al[:M_v])
        alias_dn_corrupt = not bool(torch.equal(dn_al[:M_v], ref_rev))
        print(f"  moe_combine out==dn[:M] aliasing (unvalidated!): accepted=True corrupted={alias_dn_corrupt}", flush=True)
    except Exception as exc:
        print(f"  moe_combine out==dn[:M] aliasing: accepted=False raised {type(exc).__name__}: {str(exc)[:90]}", flush=True)

    # Validation refusals: non-contiguous out/dn/bias, misaligned 8B out/dn, H%8!=0
    for vtag, fn in [
        ("strided_out", lambda: _moe_ops.moe_combine(dn_v, sof_v, tw_v, None, None, torch.empty(M_v, H_v + 8, device=dev, dtype=torch.bfloat16)[:, :H_v])),
        ("strided_dn",  lambda: _moe_ops.moe_combine(torch.empty(M_v * topk_v, H_v + 8, device=dev, dtype=torch.bfloat16)[:, :H_v], sof_v, tw_v)),
        ("strided_bias",lambda: _moe_ops.moe_combine(dn_v, sof_v, tw_v, torch.empty(M_v, H_v + 8, device=dev, dtype=torch.bfloat16)[:, :H_v])),
        ("misalign8_out",lambda: _moe_ops.moe_combine(dn_v, sof_v, tw_v, None, None, torch.empty(M_v * H_v + 8, device=dev, dtype=torch.bfloat16)[4:4 + M_v * H_v].view(M_v, H_v))),
        ("misalign8_dn", lambda: _moe_ops.moe_combine(torch.empty(M_v * topk_v * H_v + 8, device=dev, dtype=torch.bfloat16)[4:4 + M_v * topk_v * H_v].view(M_v * topk_v, H_v), sof_v, tw_v)),
        ("H_mod8_ne0",  lambda: _moe_ops.moe_combine(torch.empty(8, 12, device=dev, dtype=torch.bfloat16), torch.arange(8, device=dev, dtype=torch.int32), torch.ones(1, 8, device=dev))),
    ]:
        try:
            _ = fn()
            torch.cuda.synchronize()
            print(f"  combine {vtag:14s}: NO_ERROR (CHECK!)", flush=True)
        except Exception as exc:
            print(f"  combine {vtag:14s}: raised {type(exc).__name__}: {str(exc)[:90]}", flush=True)

    # ------------------------------------------------------------------
    # [5] CUDA Graph In-Place OOD Mutation + 1,000-Call TMA Leak Test
    # ------------------------------------------------------------------
    print("\n[5] CUDA Graph In-Place OOD Mutation & 1,000-Call TMA Descriptor Leak Test (dec16x128, pf64, pf64x256)")
    E_g, H_g, I_g, topk_g = 128, 2048, 512, 8
    w13_g = torch.randn(E_g, 2 * I_g, H_g, device=dev, dtype=torch.bfloat16) / math.sqrt(H_g)
    w2_g = torch.randn(E_g, H_g, I_g, device=dev, dtype=torch.bfloat16) / math.sqrt(I_g)
    ex_g = fso.moe.prepare_experts(w13_g, w2_g, format="mxfp8")
    for M_g, lbl in [(4, "dec16x128"), (256, "pf64"), (1024, "pf64x256")]:
        x_g = torch.randn(M_g, H_g, device=dev, dtype=torch.bfloat16) * 0.25
        ids_g = torch.topk(torch.randn(M_g, E_g, device=dev), topk_g, dim=-1).indices.to(torch.int32).contiguous()
        wts_g = torch.softmax(torch.randn(M_g, topk_g, device=dev), dim=-1)
        s_g = torch.cuda.Stream()
        with torch.cuda.stream(s_g):
            _ = fso.moe.layer(x_g, ex_g, ids_g, wts_g)
        torch.cuda.synchronize()
        gg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gg, stream=s_g):
            yg = fso.moe.layer(x_g, ex_g, ids_g, wts_g)
        # In-place OOD mutation of x, routing ids (flip to hot skewed!), and weights!
        x_g.copy_(torch.randn(M_g, H_g, device=dev, dtype=torch.bfloat16) * 12.0)
        ids_g.copy_(torch.arange(topk_g, device=dev, dtype=torch.int32).unsqueeze(0).expand(M_g, topk_g))
        wts_g.fill_(1.0 / topk_g)
        gg.replay()
        torch.cuda.synchronize()
        y_eag = fso.moe.layer(x_g, ex_g, ids_g, wts_g)
        torch.cuda.synchronize()
        print(f"  MoE Graph OOD+routing mutation ({lbl:9s}, M={M_g:4d}): exact_eq_eager={bool(torch.equal(yg, y_eag))} finite={bool(torch.isfinite(yg).all())}", flush=True)

    # 1,000-call varying-shape TMA descriptor leak test across M in {1, 4, 8, 64, 256, 512, 1024}
    pool_m = []
    for M_l in (1, 4, 8, 64, 256, 512, 1024):
        x_l = torch.randn(M_l, H_g, device=dev, dtype=torch.bfloat16) * 0.2
        ids_l = torch.topk(torch.randn(M_l, E_g, device=dev), topk_g, dim=-1).indices.to(torch.int32).contiguous()
        wts_l = torch.softmax(torch.randn(M_l, topk_g, device=dev), dim=-1)
        pool_m.append((x_l, ids_l, wts_l))
        _ = fso.moe.layer(x_l, ex_g, ids_l, wts_l)
    torch.cuda.synchronize()
    free0, _ = torch.cuda.mem_get_info(dev)
    alloc0 = torch.cuda.memory_allocated(dev)
    for i in range(1000):
        x_l, ids_l, wts_l = pool_m[i % len(pool_m)]
        y_l = fso.moe.layer(x_l, ex_g, ids_l, wts_l)
        del y_l
    torch.cuda.synchronize()
    free1, _ = torch.cuda.mem_get_info(dev)
    alloc1 = torch.cuda.memory_allocated(dev)
    print(f"  1000 varying-M MoE TMA calls: driver_free_delta_MB={(free0-free1)/1048576.0:+.2f} torch_alloc_delta_MB={(alloc1-alloc0)/1048576.0:+.2f}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--subproc":
        mode = sys.argv[2]
        if mode == "force_route":
            subproc_force_route_test()
        elif mode == "pdl_full_moe":
            subproc_pdl_full_moe()
        elif mode == "moe_racecheck":
            subproc_moe_racecheck()
        else:
            raise SystemExit(f"unknown subproc mode {mode}")
    else:
        run_main()
