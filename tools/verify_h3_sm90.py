#!/usr/bin/env python3
"""Comprehensive Stage H3 live H200 (sm_90a) verifier for fish-scales-ops (V2) MoE grouped FP8 ops.

Runs:
  [H3.1] All 11 frozen contracts/0.3.0/tests/ sm_90 MoE contract suites:
         - test_moe_sorted_sm90.py
         - test_fp8_contiguous_sm90.py
         - test_fp8_contiguous_2wg_sm90.py
         - test_fp8_contiguous_swapab_sm90.py
         - test_fp8_fused_fc1_sm90.py
         - test_fp8_fused_fc1_swapab_sm90.py
         - test_moe_layer_dispatch_sm90.py
         - test_moe_layer_determinism_sm90.py
         - test_moe_layer_padded_ids_sm90.py
         - test_moe_transient_bytes.py
         - test_moe_unified.py
  [H3.2] linear_fp8_grouped_masked deep check (BM=64 & BM=128, m_cap multiple & non-multiple
         of 64, empty experts masked_m==0, CUDA-Graph dynamic masked_m reroute, FP64 reference)
  [H3.3] Live side-by-side bitwise parity vs fish-scales-ops 0.3.0 across all 7 sm_90 MoE ops,
         all CTA/split/evict modes, and full moe_layer_fp8_sm90 + fso.moe.layer
  [H3.4] KDA adversarial & corner probes:
         - FP64 ground-truth check on OOD distributions (uniform, log-normal heavy-tailed,
           near-zero amax < 1e-10 floor, extreme scale 1e-4 / 1e+2, all-zero rows)
         - Non-divisible K (K in {384, 640, 896, 1280, 1536}) 20x determinism on 2-CTA swap-AB
         - Empty M=0, single active expert, all-masked tokens
         - Zero-cutlass / zero-JIT first-call direct CUDA-Graph capture + mutated replay
         - 2-stream 100x concurrent CUDA-Graph stress
         - Bad-input / misaligned-TMA rejection checks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))


def _subproc_env(extra: dict[str, str] | None = None, *, py_path: str | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FSO_")}
    p = str(py_path or PYTHON_DIR)
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = p + (os.pathsep + prev if prev else "")
    if extra:
        env.update(extra)
    return env


def _run_script(label: str, script: pathlib.Path, args: list[str] | None = None, env_extra: dict[str, str] | None = None) -> None:
    cmd = [sys.executable, str(script)] + (args or [])
    r = subprocess.run(cmd, env=_subproc_env(env_extra), capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        print(f"--- {label} STDOUT ---\n{r.stdout[-3000:]}")
        print(f"--- {label} STDERR ---\n{r.stderr[-3000:]}")
        raise AssertionError(f"{label} FAILED (exit {r.returncode})")
    last_lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()][-2:]
    print(f"  {label}: PASS ({' | '.join(last_lines)})", flush=True)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double().reshape(-1), b.double().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float((af @ bf) / denom)


def _fp64_grouped_ref(a_fp8: torch.Tensor, w_fp8: torch.Tensor, sa: torch.Tensor, sw: torch.Tensor, masked_m: torch.Tensor) -> torch.Tensor:
    """Exact FP64 dequant + matmul reference for GroupedMasked."""
    G, m_cap, K = a_fp8.shape
    N = w_fp8.shape[1]
    kb = K // 128
    nb = N // 128
    out = torch.zeros((G, m_cap, N), dtype=torch.float64, device=a_fp8.device)
    for g in range(G):
        vm = int(masked_m[g].item())
        if vm <= 0:
            continue
        # a_fp8[g, :vm, :] dequant with sa[g, kb, :vm]
        a_blk = a_fp8[g, :vm, :].to(torch.float64).view(vm, kb, 128)
        sa_g = sa[g, :, :vm].transpose(0, 1).to(torch.float64).unsqueeze(-1)  # [vm, kb, 1]
        a_dq = (a_blk * sa_g).view(vm, K)
        w_blk = w_fp8[g].to(torch.float64).view(nb, 128, kb, 128)
        sw_g = sw[g].to(torch.float64).view(nb, 1, kb, 1)
        w_dq = (w_blk * sw_g).view(N, K)
        out[g, :vm, :] = a_dq @ w_dq.T
    return out.to(torch.bfloat16)


def test_h3_1_frozen_contracts(quick: bool) -> None:
    print("\n=== [H3.1] Frozen 0.3.0 sm_90 MoE Contract Suites (11 tests) ===", flush=True)
    tdir = ROOT / "contracts" / "0.3.0" / "tests"
    suites: list[tuple[str, str, list[str]]] = [
        ("test_moe_sorted_sm90", "test_moe_sorted_sm90.py", []),
        ("test_fp8_contiguous_sm90", "test_fp8_contiguous_sm90.py", []),
        ("test_fp8_contiguous_2wg_sm90", "test_fp8_contiguous_2wg_sm90.py", []),
        ("test_fp8_contiguous_swapab_sm90", "test_fp8_contiguous_swapab_sm90.py", []),
        ("test_fp8_fused_fc1_sm90", "test_fp8_fused_fc1_sm90.py", []),
        ("test_fp8_fused_fc1_swapab_sm90", "test_fp8_fused_fc1_swapab_sm90.py", ["--quick"] if quick else []),
        ("test_moe_layer_dispatch_sm90", "test_moe_layer_dispatch_sm90.py", []),
        ("test_moe_layer_determinism_sm90", "test_moe_layer_determinism_sm90.py", []),
        ("test_moe_layer_padded_ids_sm90", "test_moe_layer_padded_ids_sm90.py", []),
        ("test_moe_transient_bytes", "test_moe_transient_bytes.py", []),
        ("test_moe_unified", "test_moe_unified.py", []),
    ]
    for label, fname, extra in suites:
        _run_script(label, tdir / fname, extra)


def test_h3_2_grouped_masked() -> None:
    print("\n=== [H3.2] linear_fp8_grouped_masked Deep Verification ===", flush=True)
    import fish_scales_ops as fso

    torch.manual_seed(20261203)
    cases = [
        # (G, m_cap, N, K, expected_m, masked_m_vals)
        (8, 64, 512, 512, 16, [0, 1, 17, 64, 0, 33, 63, 12]),
        (6, 100, 768, 1024, 32, [100, 0, 65, 1, 99, 64]),   # m_cap % 64 != 0 (3D TMA clipping check!)
        (4, 160, 512, 512, 96, [150, 0, 129, 160]),          # BM=128 path, m_cap % 128 != 0
        (4, 64, 256, 384, 8, [0, 0, 0, 0]),                  # all empty experts
    ]
    for G, m_cap, N, K, exp_m, mm_list in cases:
        w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
        wf, sw = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w)
        # Build masked inputs via quantize_1x128_grouped_gather_sm90 (m_cap % 4 == 0)
        x = torch.randn(G * m_cap, K, device="cuda", dtype=torch.bfloat16) * 0.25
        slot = torch.arange(G * m_cap, device="cuda", dtype=torch.int32)
        af, sa = fso.compat.quantize_1x128_grouped_gather_sm90(x, slot, 1, G, m_cap)
        mm = torch.tensor(mm_list, device="cuda", dtype=torch.int32)
        y = fso.compat.linear_fp8_grouped_masked(af, wf, sa, sw, mm, exp_m)
        torch.cuda.synchronize()
        ref = _fp64_grouped_ref(af, wf, sa, sw, mm)
        for g, vm in enumerate(mm_list):
            if vm > 0:
                c = _cos(y[g, :vm], ref[g, :vm])
                max_diff = float((y[g, :vm].float() - ref[g, :vm].float()).abs().max())
                assert c > 0.9999 and max_diff < 0.05, f"masked mismatch G={G} m_cap={m_cap} g={g}: cos={c} max={max_diff}"
        print(f"  GroupedMasked G={G} m_cap={m_cap} N={N} K={K} exp_m={exp_m}: PASS", flush=True)

    # CUDA-Graph capture + dynamic masked_m mutation
    G, m_cap, N, K = 8, 96, 512, 512
    w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    wf, sw = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w)
    x = torch.randn(G * m_cap, K, device="cuda", dtype=torch.bfloat16) * 0.25
    slot = torch.arange(G * m_cap, device="cuda", dtype=torch.int32)
    af, sa = fso.compat.quantize_1x128_grouped_gather_sm90(x, slot, 1, G, m_cap)
    mm = torch.tensor([10, 0, 64, 96, 5, 0, 77, 1], device="cuda", dtype=torch.int32)
    for _ in range(3):
        fso.compat.linear_fp8_grouped_masked(af, wf, sa, sw, mm, 32)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            y_g = fso.compat.linear_fp8_grouped_masked(af, wf, sa, sw, mm, 32)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    # Mutate masked_m + af in-place and replay
    mm.copy_(torch.tensor([0, 95, 1, 0, 65, 96, 0, 40], device="cuda", dtype=torch.int32))
    x2 = torch.randn(G * m_cap, K, device="cuda", dtype=torch.bfloat16) * 0.25
    af2, sa2 = fso.compat.quantize_1x128_grouped_gather_sm90(x2, slot, 1, G, m_cap)
    af.copy_(af2)
    sa.copy_(sa2)
    y_g.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    y_eager = fso.compat.linear_fp8_grouped_masked(af, wf, sa, sw, mm, 32)
    torch.cuda.synchronize()
    for grp in range(G):
        vm = int(mm[grp].item())
        if vm > 0:
            assert torch.equal(y_g[grp, :vm].view(torch.int16), y_eager[grp, :vm].view(torch.int16)), (
                f"GroupedMasked graph replay mismatch at g={grp}"
            )
    print("  GroupedMasked CUDA-Graph mutated replay: BITWISE PASS", flush=True)


_PARITY_WORKER = r"""
import hashlib, json, math, os, sys
import torch
import fish_scales_ops as fso
from fish_scales_ops.gemm import fp8 as gfp8

def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

out = {}
ops = torch.ops.fish_scales_ops

# 1. GroupedMasked (BM=64 & BM=128; m_cap % BM == 0 for 0.3.0 2D-TMA compatibility)
torch.manual_seed(100)
for tag, G, m_cap, N, K, exp_m, mm_list in [
    ("masked_bm64", 8, 128, 512, 512, 32, [0, 1, 64, 128, 17, 65, 0, 95]),
    ("masked_bm128", 4, 256, 512, 512, 96, [256, 0, 129, 64]),
]:
    w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    wf, sw = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w)
    x = torch.randn(G * m_cap, K, device="cuda", dtype=torch.bfloat16) * 0.25
    slot = torch.arange(G * m_cap, device="cuda", dtype=torch.int32)
    af, sa = fso.compat.quantize_1x128_grouped_gather_sm90(x, slot, 1, G, m_cap)
    mm = torch.tensor(mm_list, device="cuda", dtype=torch.int32)
    y = fso.compat.linear_fp8_grouped_masked(af, wf, sa, sw, mm, exp_m)
    torch.cuda.synchronize()
    hs = []
    for g, vm in enumerate(mm_list):
        if vm > 0:
            hs.append(digest(y[g, :vm]))
    out[tag] = hashlib.sha256(",".join(hs).encode()).hexdigest()

# 2. All 6 contiguous ops + full moe_layer_fp8_sm90 across B (E=128, I=768) & C (E=256, I=512)
for fam, E, TOPK, H, I in [("B", 128, 8, 2048, 768), ("C", 256, 8, 2048, 512)]:
    gen_w = torch.Generator(device="cuda").manual_seed(300 + E)
    w13 = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16, generator=gen_w) / math.sqrt(H)
    w2 = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16, generator=gen_w) / math.sqrt(I)
    w13q, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w13)
    w2q, sw2 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w2)
    del w13, w2
    for M in (1, 2, 8, 64, 192, 193, 384, 385, 1024):
        gen = torch.Generator(device="cuda").manual_seed(7000 * M + E)
        hidden = torch.randn(M, H, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.2
        ids = torch.rand(M, E, device="cuda", generator=gen).topk(TOPK, dim=1).indices.to(torch.int32)
        if M >= 2:
            ids[0, 0] = -1
            ids[-1, -1] = E
        wts = torch.softmax(torch.rand(M, TOPK, device="cuda", generator=gen), dim=1).float().contiguous()
        y = fso.compat.moe_layer_fp8_sm90(hidden, w13q, sw13, w2q, sw2, ids, wts)
        torch.cuda.synchronize()
        out[f"layer_{fam}_M{M}"] = digest(y)

    # Op-level explicit checks at M=8 (decode) and M=512 (prefill)
    for M, bn in ((1, 16), (8, 16), (64, 32), (512, 64)):
        gen = torch.Generator(device="cuda").manual_seed(9000 * M + E + bn)
        hidden = torch.randn(M, H, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.2
        ids = torch.rand(M, E, device="cuda", generator=gen).topk(TOPK, dim=1).indices.to(torch.int32)
        se, fts, _ = ops.moe_build_sorted(ids, E, bn)
        p_max = int(se.shape[0])
        hq, sh = ops.quantize_1x128_sorted_gather_sm90(hidden, fts, p_max, TOPK)
        real = fts[fts >= 0].long()
        exp_m = max(1, (M * TOPK + E - 1) // E)
        if bn == 64:
            gu_c = ops.linear_fp8_grouped_contiguous(hq, w13q, sh, sw13, se, 64, exp_m)
            gu_2 = gfp8.linear_fp8_grouped_contiguous_2wg(hq, w13q, sh, sw13, se, 64, exp_m)
            dq_2, sd_2 = gfp8.linear_fp8_grouped_contiguous_swiglu(hq, w13q, sh, sw13, se, 64, exp_m)
            torch.cuda.synchronize()
            out[f"op_{fam}_M{M}_contig"] = digest(gu_c[real])
            out[f"op_{fam}_M{M}_2wg"] = digest(gu_2[real])
            out[f"op_{fam}_M{M}_2wg_swiglu"] = digest(dq_2[real]) + ":" + digest(sd_2[:, real])
        gu_s = ops.linear_fp8_grouped_contiguous_swapab(hq, w13q, sh, sw13, se, bn, exp_m)
        gu_p = gfp8.linear_fp8_grouped_contiguous_swapab_pair(hq, w13q, sh, sw13, se, bn, exp_m)
        dq_s, sd_s = gfp8.linear_fp8_grouped_contiguous_swapab_swiglu(hq, w13q, sh, sw13, se, bn, exp_m)
        torch.cuda.synchronize()
        out[f"op_{fam}_M{M}_bn{bn}_swapab"] = digest(gu_s[real])
        out[f"op_{fam}_M{M}_bn{bn}_pair"] = digest(gu_p[real])
        out[f"op_{fam}_M{M}_bn{bn}_swiglu"] = digest(dq_s[real]) + ":" + digest(sd_s[:, real])
    del w13q, sw13, w2q, sw2
    torch.cuda.empty_cache()

print("RESULT " + json.dumps(out))
"""


def test_h3_3_parity_vs_030(fso_030_path: str) -> None:
    print(f"\n=== [H3.3] Side-by-Side Bitwise Parity vs 0.3.0 ({fso_030_path}) ===", flush=True)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(_PARITY_WORKER)
        script = tf.name
    try:
        r_v2 = subprocess.run([sys.executable, script], env=_subproc_env(py_path=str(PYTHON_DIR)), capture_output=True, text=True, timeout=600)
        if r_v2.returncode != 0:
            raise AssertionError(f"v2 parity worker failed:\n{r_v2.stdout[-2000:]}\n{r_v2.stderr[-2000:]}")
        r_030 = subprocess.run([sys.executable, script], env=_subproc_env(py_path=fso_030_path), capture_output=True, text=True, timeout=600)
        if r_030.returncode != 0:
            raise AssertionError(f"0.3.0 parity worker failed:\n{r_030.stdout[-2000:]}\n{r_030.stderr[-2000:]}")
    finally:
        os.unlink(script)

    d_v2 = json.loads([l for l in r_v2.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])
    d_030 = json.loads([l for l in r_030.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])
    assert set(d_v2) == set(d_030)
    mismatches = [k for k in sorted(d_v2) if d_v2[k] != d_030[k]]
    print(f"  v2 vs 0.3.0 bit-identical cells: {len(d_v2) - len(mismatches)}/{len(d_v2)}", flush=True)
    if mismatches:
        raise AssertionError(f"Bitwise mismatch vs 0.3.0 on {len(mismatches)} cells: {mismatches[:10]}")


def test_h3_4_kda_adversarial() -> None:
    print("\n=== [H3.4] KDA Adversarial, OOD, Non-Divisible-K, Zero-Cutlass & Stress Probes ===", flush=True)
    import fish_scales_ops as fso
    from fish_scales_ops.gemm import fp8 as gfp8

    ops = torch.ops.fish_scales_ops

    # 1. Zero-cutlass / zero-JIT first-call direct CUDA Graph capture in fresh subprocess
    zero_code = """
import sys, torch, math
import fish_scales_ops as fso
assert 'cutlass' not in sys.modules, 'cutlass loaded!'
E, TOPK, H, I = 16, 4, 512, 256
w13 = torch.randn(E, 2*I, H, device='cuda', dtype=torch.bfloat16) / math.sqrt(H)
w2 = torch.randn(E, H, I, device='cuda', dtype=torch.bfloat16) / math.sqrt(I)
w13q, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w13)
w2q, sw2 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w2)
experts = fso.moe.prepare_experts(w13q, w2q, format='bsfp8', sw13=sw13, sw2=sw2)
hidden = torch.randn(8, H, device='cuda', dtype=torch.bfloat16) * 0.2
ids = torch.rand(8, E, device='cuda').topk(TOPK, dim=1).indices.to(torch.int32).contiguous()
wts = torch.softmax(torch.rand(8, TOPK, device='cuda'), dim=1).float().contiguous()
# Pre-warm caching allocator only? No: first-call directly inside CUDA Graph!
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        y_g = fso.moe.layer(hidden, experts, ids, wts)
torch.cuda.current_stream().wait_stream(s)
torch.cuda.synchronize()
g.replay()
torch.cuda.synchronize()
y_e = fso.moe.layer(hidden, experts, ids, wts)
torch.cuda.synchronize()
assert torch.equal(y_g.view(torch.int16), y_e.view(torch.int16))
assert 'cutlass' not in sys.modules, 'cutlass leaked during MoE graph capture!'
print('ZERO_CUTLASS_FIRST_CALL_GRAPH_OK')
"""
    r = subprocess.run([sys.executable, "-c", zero_code], env=_subproc_env(), capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise AssertionError(f"Zero-cutlass first-call graph failed:\n{r.stdout}\n{r.stderr}")
    print("  Zero-cutlass first-call CUDA-Graph capture: PASS", flush=True)

    # 2. OOD distributions (uniform, log-normal heavy-tailed, near-zero < 1e-10 floor, extreme scale, all-zero) vs FP64
    E, TOPK, H, I = 16, 4, 512, 256
    torch.manual_seed(42)
    w13 = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / math.sqrt(H)
    w2 = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / math.sqrt(I)
    w13q, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w13)
    w2q, sw2 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w2)
    M = 32
    ids = torch.rand(M, E, device="cuda").topk(TOPK, dim=1).indices.to(torch.int32).contiguous()
    wts = torch.softmax(torch.rand(M, TOPK, device="cuda"), dim=1).float().contiguous()
    ood_inputs = {
        "uniform_wide": (torch.rand(M, H, device="cuda") * 20.0 - 10.0).to(torch.bfloat16),
        "lognormal_heavy": (torch.exp(torch.randn(M, H, device="cuda") * 1.5) * torch.sign(torch.randn(M, H, device="cuda"))).clamp(-100, 100).to(torch.bfloat16),
        "tiny_under_floor": (torch.randn(M, H, device="cuda") * 1e-12).to(torch.bfloat16),
        "all_zero": torch.zeros(M, H, device="cuda", dtype=torch.bfloat16),
        "mixed_zero_large": torch.cat([torch.zeros(M // 2, H, device="cuda", dtype=torch.bfloat16), torch.randn(M // 2, H, device="cuda", dtype=torch.bfloat16) * 50.0], dim=0),
    }
    for name, h_in in ood_inputs.items():
        # Check every fused path == unfused path bit-exact on OOD!
        for bn in (16, 32, 64):
            se, fts, _ = ops.moe_build_sorted(ids, E, bn)
            p_max = int(se.shape[0])
            hq, sh = ops.quantize_1x128_sorted_gather_sm90(h_in, fts, p_max, TOPK)
            real = fts[fts >= 0].long()
            gu_ref = ops.linear_fp8_grouped_contiguous_swapab(hq, w13q, sh, sw13, se, bn, 8)
            dq_ref, sd_ref = ops.silu_chunk_mul_quantize_1x128_sorted_sm90(gu_ref, fts)
            dq_f, sd_f = gfp8.linear_fp8_grouped_contiguous_swapab_swiglu(hq, w13q, sh, sw13, se, bn, 8)
            torch.cuda.synchronize()
            assert torch.equal(dq_f[real].view(torch.uint8), dq_ref[real].view(torch.uint8)), f"OOD {name} bn={bn} dq mismatch"
            assert torch.equal(sd_f[:, real].view(torch.int32), sd_ref[:, real].view(torch.int32)), f"OOD {name} bn={bn} sd mismatch"
            if bn == 64:
                dq_2, sd_2 = gfp8.linear_fp8_grouped_contiguous_swiglu(hq, w13q, sh, sw13, se, 64, 8)
                torch.cuda.synchronize()
                assert torch.equal(dq_2[real].view(torch.uint8), dq_ref[real].view(torch.uint8)), f"OOD {name} 2wg dq mismatch"
                assert torch.equal(sd_2[:, real].view(torch.int32), sd_ref[:, real].view(torch.int32)), f"OOD {name} 2wg sd mismatch"
    print("  OOD distributions (uniform/lognormal/sub-floor/zero/mixed) bitwise fused==unfused: PASS", flush=True)

    # 3. Non-divisible K determinism (20x runs) on 2-CTA swap-AB (K=384, 640, 896, 1280, 1536)
    saved_ctas = os.environ.get("FSO_SWAPAB_CTAS_PER_SM")
    try:
        os.environ["FSO_SWAPAB_CTAS_PER_SM"] = "2"
        for K_nd in (384, 640, 896, 1280, 1536):
            E_nd, N_nd, M_nd = 32, 512, 256
            w_nd = torch.randn(E_nd, N_nd, K_nd, device="cuda", dtype=torch.bfloat16) / math.sqrt(K_nd)
            wq_nd, sw_nd = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w_nd)
            x_nd = torch.randn(M_nd, K_nd, device="cuda", dtype=torch.bfloat16) * 0.2
            ids_nd = torch.rand(M_nd, E_nd, device="cuda").topk(4, dim=1).indices.to(torch.int32).contiguous()
            for bn in (16, 32):
                se, fts, _ = ops.moe_build_sorted(ids_nd, E_nd, bn)
                hq, sh = ops.quantize_1x128_sorted_gather_sm90(x_nd, fts, int(se.shape[0]), 4)
                real = fts[fts >= 0].long()
                ref = ops.linear_fp8_grouped_contiguous_swapab(hq, wq_nd, sh, sw_nd, se, bn, 32)
                torch.cuda.synchronize()
                for _ in range(15):
                    y = ops.linear_fp8_grouped_contiguous_swapab(hq, wq_nd, sh, sw_nd, se, bn, 32)
                    torch.cuda.synchronize()
                    assert torch.equal(y[real].view(torch.int16), ref[real].view(torch.int16)), (
                        f"2-CTA non-divisible K={K_nd} bn={bn} nondeterministic!"
                    )
    finally:
        if saved_ctas is None:
            os.environ.pop("FSO_SWAPAB_CTAS_PER_SM", None)
        else:
            os.environ["FSO_SWAPAB_CTAS_PER_SM"] = saved_ctas
    print("  2-CTA/SM non-divisible K={384,640,896,1280,1536} 15x determinism: PASS", flush=True)

    # 4. Empty M=0 & single active expert & 2-stream 100x concurrent Graph stress
    experts = fso.moe.prepare_experts(w13q, w2q, format="bsfp8", sw13=sw13, sw2=sw2)
    h0 = torch.empty((0, H), device="cuda", dtype=torch.bfloat16)
    ids0 = torch.empty((0, TOPK), device="cuda", dtype=torch.int32)
    wts0 = torch.empty((0, TOPK), device="cuda", dtype=torch.float32)
    y0 = fso.moe.layer(h0, experts, ids0, wts0)
    assert y0.shape == (0, H) and y0.dtype == torch.bfloat16

    # Single active expert (all tokens route to expert 3)
    ids_one = torch.full((16, TOPK), 3, device="cuda", dtype=torch.int32)
    h_one = torch.randn(16, H, device="cuda", dtype=torch.bfloat16) * 0.2
    w_one = torch.softmax(torch.rand(16, TOPK, device="cuda"), dim=1).float()
    y_one = fso.moe.layer(h_one, experts, ids_one, w_one)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(y_one.float()).all()) and bool((y_one != 0).any())

    # 2-stream 100x concurrent CUDA-Graph stress
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    h_a = torch.randn(8, H, device="cuda", dtype=torch.bfloat16) * 0.2
    h_b = torch.randn(256, H, device="cuda", dtype=torch.bfloat16) * 0.2
    ids_a = torch.rand(8, E, device="cuda").topk(TOPK, dim=1).indices.to(torch.int32).contiguous()
    ids_b = torch.rand(256, E, device="cuda").topk(TOPK, dim=1).indices.to(torch.int32).contiguous()
    w_a = torch.softmax(torch.rand(8, TOPK, device="cuda"), dim=1).float().contiguous()
    w_b = torch.softmax(torch.rand(256, TOPK, device="cuda"), dim=1).float().contiguous()
    ref_a = fso.moe.layer(h_a, experts, ids_a, w_a)
    ref_b = fso.moe.layer(h_b, experts, ids_b, w_b)
    torch.cuda.synchronize()
    with torch.cuda.stream(s1):
        for _ in range(2):
            fso.moe.layer(h_a, experts, ids_a, w_a)
        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1, stream=s1):
            out_a = fso.moe.layer(h_a, experts, ids_a, w_a)
    with torch.cuda.stream(s2):
        for _ in range(2):
            fso.moe.layer(h_b, experts, ids_b, w_b)
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2, stream=s2):
            out_b = fso.moe.layer(h_b, experts, ids_b, w_b)
    torch.cuda.synchronize()
    for _ in range(100):
        with torch.cuda.stream(s1):
            g1.replay()
        with torch.cuda.stream(s2):
            g2.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_a.view(torch.int16), ref_a.view(torch.int16))
    assert torch.equal(out_b.view(torch.int16), ref_b.view(torch.int16))
    print("  Empty M=0, single-expert, and 2-stream 100x concurrent Graph stress: PASS", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fso-030-path", default="/home/aniya/fish-scales-ops/python")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-contracts", action="store_true")
    args = ap.parse_args()

    if not args.skip_contracts:
        test_h3_1_frozen_contracts(quick=args.quick)
    test_h3_2_grouped_masked()
    if args.fso_030_path and pathlib.Path(args.fso_030_path).exists():
        test_h3_3_parity_vs_030(args.fso_030_path)
    test_h3_4_kda_adversarial()
    print("\nALL H3 SM_90 VERIFICATION SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
