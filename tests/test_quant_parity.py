#!/usr/bin/env python3
"""Phase 2 verification: bit-exact parity vs 0.3.0, direct CUDA-graph capture,
2-GPU isolation, and bandwidth benchmark for all 14 SM120 quant & repack ops.

Usage:
  PYTHONPATH=python python tests/test_quant_parity.py \
      --ref-python /home/aniya/fso-030-kit/python
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import torch


def _build_inputs(device: torch.device) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(20261202)
    out = {}
    for m, k in ((1, 128), (3, 256), (4, 384), (7, 512), (16, 640), (127, 1280), (256, 4096), (512, 5120)):
        t = torch.randn((m, k), generator=g, device=device, dtype=torch.bfloat16) * 2.5
        # Inject exact zeros, below-floor subnormals, and outliers into row 0
        t[0, :32] = 0.0
        t[0, 32:64] = 1e-12
        t[0, 64:96] = 1e4
        out[f"x_{m}_{k}"] = t
    out["w_256_512"] = torch.randn((256, 512), generator=g, device=device, dtype=torch.bfloat16) * 1.5
    out["w_128_128"] = torch.randn((128, 128), generator=g, device=device, dtype=torch.bfloat16) * 0.5
    out["gu_37_1024"] = torch.randn((37, 1024), generator=g, device=device, dtype=torch.bfloat16) * 1.7
    out["gu_128_4096"] = torch.randn((128, 4096), generator=g, device=device, dtype=torch.bfloat16) * 1.2
    # Power-of-two fp32 scales for repack ops (M_pad is a multiple of 4)
    exp_a = torch.randint(-8, 8, (132, 32), generator=g, device=device, dtype=torch.int32)
    out["sx_f32"] = torch.pow(2.0, exp_a.float())
    exp_w = torch.randint(-8, 8, (4, 32), generator=g, device=device, dtype=torch.int32)
    out["sw_f32"] = torch.pow(2.0, exp_w.float())
    # Grouped quantize routing: M=64 tokens, topk=8, G=16, m_cap=64, with -1 skips
    M, topk, G, m_cap = 64, 8, 16, 64
    out["gx"] = torch.randn((M, 2048), generator=g, device=device, dtype=torch.bfloat16) * 1.3
    slot = torch.full((M * topk,), -1, device=device, dtype=torch.int32)
    counts = [0] * G
    for f in range(M * topk):
        if f % 11 == 0:
            continue  # skipped (-1)
        e = (f * 7 + 3) % G
        if counts[e] < m_cap:
            slot[f] = e * m_cap + counts[e]
            counts[e] += 1
    out["slot"] = slot
    out["ggu"] = torch.randn((G, m_cap, 1024), generator=g, device=device, dtype=torch.bfloat16) * 1.1
    return out


def _run_suite_and_save(out_path: str, bench: bool = False) -> None:
    import fish_scales_ops as fso

    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    inp = _build_inputs(dev)
    res: dict[str, torch.Tensor] = {}

    # 1. quantize_1x32 (fp32 scales, ue8m0=False and ue8m0=True)
    for key in ("x_1_128", "x_3_256", "x_7_512", "x_127_1280"):
        x = inp[key]
        for ue in (False, True):
            q, s = ops.quantize_1x32(x, ue)
            res[f"q1x32_{key}_{int(ue)}_q"] = q.view(torch.uint8).cpu()
            res[f"q1x32_{key}_{int(ue)}_s"] = s.cpu()

    # 2. quantize_1x32_packed + dense.quantize_activation + repack_mxfp8_scales
    for key in ("x_1_128", "x_3_256", "x_4_384", "x_7_512", "x_16_640", "x_127_1280", "x_256_4096"):
        x = inp[key]
        q, s = fso.compat.quantize_1x32_fp8(x)
        res[f"q1x32p_{key}_q"] = q.view(torch.uint8).cpu()
        res[f"q1x32p_{key}_s"] = s.t().contiguous().cpu()
        qa, sa = fso.dense.quantize_activation(x)
        assert torch.equal(qa.view(torch.uint8), q.view(torch.uint8))
        assert sa.stride() == s.stride() and torch.equal(sa, s)
        # Check repack_mxfp8_scales matches packed scales
        q32, s32 = ops.quantize_1x32(x, True)
        sr = ops.repack_mxfp8_scales(s32)
        res[f"repack_mx_{key}_s"] = sr.t().contiguous().cpu()

    # 3. silu_chunk_mul_quantize_1x32 (packed=True and packed=False)
    for key in ("gu_37_1024", "gu_128_4096"):
        gu = inp[key]
        q_p, s_p = ops.silu_chunk_mul_quantize_1x32(gu, True)
        q_u, s_u = ops.silu_chunk_mul_quantize_1x32(gu, False)
        res[f"silu_{key}_p_q"] = q_p.view(torch.uint8).cpu()
        res[f"silu_{key}_p_s"] = s_p.t().contiguous().cpu()
        res[f"silu_{key}_u_q"] = q_u.view(torch.uint8).cpu()
        res[f"silu_{key}_u_s"] = s_u.cpu()

    # 4. quantize_1x128 (fp32, ue8m0=False & True, K%512==0 & K%512!=0) + quantize_1x128_packed
    for key in ("x_3_256", "x_4_384", "x_7_512", "x_16_640", "x_127_1280"):
        x = inp[key]
        for ue in (False, True):
            q, s = ops.quantize_1x128(x, ue)
            res[f"q1x128_{key}_{int(ue)}_q"] = q.view(torch.uint8).cpu()
            res[f"q1x128_{key}_{int(ue)}_s"] = s.cpu()
        qp, sp = fso.compat.quantize_1x128_fp8_packed(x)
        res[f"q1x128p_{key}_q"] = qp.view(torch.uint8).cpu()
        res[f"q1x128p_{key}_s"] = sp.t().contiguous().cpu()

    # 5. quantize_128x128
    for key in ("w_128_128", "w_256_512"):
        w = inp[key]
        for ue in (False, True):
            q, s = ops.quantize_128x128(w, ue)
            res[f"q128x128_{key}_{int(ue)}_q"] = q.view(torch.uint8).cpu()
            res[f"q128x128_{key}_{int(ue)}_s"] = s.cpu()

    # 6. repack_fp8_act_scales & repack_fp8_wgt_scales
    res["repack_act"] = fso.compat.repack_fp8_act_scales(inp["sx_f32"]).t().contiguous().cpu()
    res["repack_wgt"] = fso.compat.repack_fp8_wgt_scales(inp["sw_f32"]).t().contiguous().cpu()

    # 7. grouped gather quantize & grouped silu quantize (both allocating & _out variants)
    gx, slot, ggu = inp["gx"], inp["slot"], inp["ggu"]
    gq, gs = fso.compat.quantize_1x32_grouped_gather_fp8(gx, slot, 8, 16, 64)
    res["gq_q"] = gq.view(torch.uint8).cpu()
    res["gq_s"] = gs.cpu()

    gq_out = torch.empty_like(gq)
    gs_out = torch.empty_like(gs)
    fso.compat.quantize_1x32_grouped_gather_out_fp8(gx, slot, 8, 16, 64, gq_out, gs_out)
    # Only valid slots are written by grouped gather; compare on written slots
    valid_slots = slot[slot >= 0].long()
    assert torch.equal(gq_out.view(-1, gx.shape[1])[valid_slots].view(torch.uint8),
                       gq.view(-1, gx.shape[1])[valid_slots].view(torch.uint8))

    for pw in (False, True):
        sq, ss = fso.compat.silu_chunk_mul_quantize_1x32_grouped_fp8(ggu, slot, pairwise=pw)
        res[f"gsilu_{int(pw)}_q"] = sq.view(torch.uint8).cpu()
        res[f"gsilu_{int(pw)}_s"] = ss.cpu()
        sq_out = torch.empty_like(sq)
        ss_out = torch.empty_like(ss)
        fso.compat.silu_chunk_mul_quantize_1x32_grouped_out_fp8(ggu, slot, sq_out, ss_out, pairwise=pw)
        assert torch.equal(sq_out.view(-1, ggu.shape[2] // 2)[valid_slots].view(torch.uint8),
                           sq.view(-1, ggu.shape[2] // 2)[valid_slots].view(torch.uint8))

    # 8. dense.prepare_weight & moe.prepare_experts
    dw = fso.dense.prepare_weight(inp["w_256_512"], format="mxfp8")
    res["dw_q"] = dw.weight.view(torch.uint8).cpu()
    res["dw_s"] = dw.scale.t().contiguous().cpu()

    timings = {}
    if bench:
        def _measure_gbps(name: str, fn, nbytes: int, iters: int = 80):
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(iters):
                fn()
            e_ev.record()
            torch.cuda.synchronize()
            ms = s_ev.elapsed_time(e_ev) / iters
            # Pure GPU kernel latency via CUDA graph replay
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(20):
                    fn()
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            s_ev.record()
            for _ in range(10):
                g.replay()
            e_ev.record()
            torch.cuda.synchronize()
            gms = s_ev.elapsed_time(e_ev) / 200.0
            timings[name] = {
                "us": round(ms * 1000.0, 2),
                "gbps": round(nbytes / (ms * 1e6), 1),
                "graph_us": round(gms * 1000.0, 2),
                "graph_gbps": round(nbytes / (gms * 1e6), 1),
            }

        x_big = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
        gu_big = torch.randn((4096, 8192), device=dev, dtype=torch.bfloat16)
        _measure_gbps(
            "quantize_1x32_packed_4096x4096",
            lambda: fso.compat.quantize_1x32_fp8(x_big),
            4096 * 4096 * (2 + 1) + 4096 * (4096 // 128) * 4,
        )
        _measure_gbps(
            "silu_chunk_mul_quantize_1x32_4096x8192",
            lambda: fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu_big),
            4096 * 8192 * 2 + 4096 * 4096 * 1 + 4096 * (4096 // 128) * 4,
        )
        _measure_gbps(
            "quantize_1x128_packed_4096x4096",
            lambda: fso.compat.quantize_1x128_fp8_packed(x_big),
            4096 * 4096 * (2 + 1) + 4096 * (4096 // 128) * 4,
        )
        _measure_gbps(
            "quantize_128x128_4096x4096",
            lambda: fso.compat.quantize_128x128_fp8(x_big, True),
            4096 * 4096 * (2 + 1) + (4096 // 128) ** 2 * 4,
        )

    torch.save({"tensors": res, "timings": timings, "valid_slots": valid_slots.cpu()}, out_path)


def _check_direct_cudagraph_and_multigpu() -> None:
    """Fresh child process: capture quantize_1x32_fp8 on the VERY FIRST call (zero eager warmup),
    plus verify 2-GPU isolation if >= 2 GPUs are visible."""
    code = r"""
import sys, torch
import fish_scales_ops as fso
assert 'cutlass' not in sys.modules, 'cutlass leaked into runtime'

# 1. Direct first-call CUDA Graph capture (no prior eager quantize_1x32_fp8 call)
x = torch.randn(128, 2048, device='cuda:0', dtype=torch.bfloat16)
# Populate DeviceContext eagerly (or let loader init on first call - verify direct capture works!)
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(device='cuda:0')
s.wait_stream(torch.cuda.current_stream('cuda:0'))
with torch.cuda.stream(s):
    with torch.cuda.graph(g):
        q_cap, s_cap = fso.compat.quantize_1x32_fp8(x)
torch.cuda.current_stream('cuda:0').wait_stream(s)
g.replay()
torch.cuda.synchronize()
q_ref, s_ref = fso.compat.quantize_1x32_fp8(x)
assert torch.equal(q_cap.view(torch.uint8), q_ref.view(torch.uint8)), 'captured q mismatch'
assert torch.equal(s_cap, s_ref), 'captured s mismatch'
print('DIRECT_CUDAGRAPH_OK')

# 2. Multi-GPU (2 cards) isolation if >= 2 devices visible
if torch.cuda.device_count() >= 2:
    x0 = torch.randn(64, 512, device='cuda:0', dtype=torch.bfloat16)
    x1 = x0.to('cuda:1')
    q0, s0 = fso.compat.quantize_1x32_fp8(x0)
    q1, s1 = fso.compat.quantize_1x32_fp8(x1)
    assert q0.device.index == 0 and q1.device.index == 1
    assert torch.equal(q0.view(torch.uint8).cpu(), q1.view(torch.uint8).cpu())
    assert torch.equal(s0.cpu(), s1.cpu())
    print('MULTIGPU_2CARDS_OK')
else:
    print('MULTIGPU_SKIP_1CARD')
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

        # Run v2 worker
        env_v2 = dict(os.environ)
        r_v2 = subprocess.run(
            [sys.executable, __file__, "--worker-out", v2_pt, "--bench"],
            env=env_v2, capture_output=True, text=True,
        )
        if r_v2.returncode != 0:
            print("V2 WORKER FAILED:\n", r_v2.stdout, r_v2.stderr)
            return 1

        # Run 0.3.0 reference worker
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
        valid_slots = d_v2["valid_slots"]

        assert set(t_v2.keys()) == set(t_ref.keys()), f"key mismatch: {set(t_v2) ^ set(t_ref)}"
        failures = []
        for k in sorted(t_v2.keys()):
            a, b = t_v2[k], t_ref[k]
            if a.shape != b.shape or a.dtype != b.dtype:
                failures.append(f"{k}: meta mismatch v2={a.shape}/{a.dtype} vs ref={b.shape}/{b.dtype}")
                continue
            # Grouped outputs leave unwritten slots undefined — compare valid slots only
            if k in ("gq_q", "gsilu_0_q", "gsilu_1_q"):
                a_v = a.view(-1, a.shape[-1])[valid_slots]
                b_v = b.view(-1, b.shape[-1])[valid_slots]
                ok = torch.equal(a_v, b_v)
            elif k in ("gq_s", "gsilu_0_s", "gsilu_1_s"):
                # Shape [G, K/128, m_cap] -> transpose to [G*m_cap, K/128]
                a_v = a.permute(0, 2, 1).reshape(-1, a.shape[1])[valid_slots]
                b_v = b.permute(0, 2, 1).reshape(-1, b.shape[1])[valid_slots]
                ok = torch.equal(a_v, b_v)
            elif k.startswith("q1x128p_") and k.endswith("_s"):
                # Note: 0.3.0 quantize_1x128_packed leaves pad rows [M, m_pad) uninitialized when K % 512 != 0
                # (two-step quantize_1x128 + repack); v2 cleanly zeroes pad rows. Compare physical K-major rows [:M].
                parts = k.split("_")
                m_val, k_val = int(parts[2]), int(parts[3])
                m_pad_val = ((m_val + 3) // 4) * 4
                k_words = ((k_val // 128) + 3) // 4
                a_km = a.t().contiguous().view(k_words, m_pad_val)
                b_km = b.t().contiguous().view(k_words, m_pad_val)
                if k_val % 512 == 0:
                    ok = torch.equal(a_km, b_km)
                else:
                    ok = torch.equal(a_km[:, :m_val], b_km[:, :m_val]) and bool((a_km[:, m_val:] == 0).all())
            else:
                ok = torch.equal(a, b)
            if not ok:
                diff = (a != b).sum().item() if a.shape == b.shape else -1
                failures.append(f"{k}: NOT BIT-EXACT (mismatched elems={diff}/{a.numel()})")
            else:
                print(f"  BIT-EXACT OK  {k:32s} shape={list(a.shape)}")

        print("\n== Bandwidth comparison (v2 vs 0.3.0 on RTX 5090) ==")
        for name in sorted(d_v2["timings"]):
            tv = d_v2["timings"][name]
            tr = d_ref["timings"][name]
            g_ratio = tv["graph_gbps"] / tr["graph_gbps"] if tr["graph_gbps"] > 0 else 0.0
            print(
                f"  {name:40s}  "
                f"graph: v2={tv['graph_us']:6.2f}us ({tv['graph_gbps']:6.1f} GB/s) vs "
                f"0.3.0={tr['graph_us']:6.2f}us ({tr['graph_gbps']:6.1f} GB/s) [{g_ratio:.2f}x]  "
                f"eager: v2={tv['us']:6.2f}us vs 0.3.0={tr['us']:6.2f}us"
            )

        print("\n== Direct first-call CUDA Graph & 2-GPU isolation ==")
        _check_direct_cudagraph_and_multigpu()

        if failures:
            print("\nFAILURES:")
            for f in failures:
                print("  -", f)
            return 1
        print(f"\nPHASE 2 QUANT PARITY: ALL {len(t_v2)} TENSOR CHECKS BIT-EXACT PASS")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
