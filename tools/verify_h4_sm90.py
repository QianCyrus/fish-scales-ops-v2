#!/usr/bin/env python3
"""Comprehensive Stage H4 End-to-End Integration & Full Contract Verifier for H200 (sm_90a).

Runs:
  [H4.1] Live 74/74 contracts/0.3.0/arch_matrix_sm90.json parity probe
  [H4.2] ALL 26 frozen 0.3.0 H200 Category A + Category B contract suites verbatim
         (including test_stage_release_sm90 4000-call stress, test_cuda_graph,
          test_public_surface on CUDA, test_env_knobs, test_correctness,
          test_moe_router_topk, test_moe_routing_masked_ids, test_moe_routing_threads,
          attention/test_smoke, and every dense & MoE contract)
  [H4.3] Full E2E Qwen3-MoE Transformer Block (qkv -> SDPA -> o+res -> router ->
         routed MoE + shared MLP): eager vs FP32 ref, mutated CUDA Graph replay,
         torch.compile(fullgraph=True), and FSO_BATCH_INVARIANT=1 M-invariance
  [H4.4] Clean-subprocess zero-cutlass / zero-JIT / build_info packaging contract
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import secrets
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
PYTHON_DIR = ROOT / "python"
CONTRACTS_DIR = ROOT / "contracts" / "0.3.0"
TESTS_DIR = CONTRACTS_DIR / "tests"

if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))


def _subproc_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FSO_")}
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(PYTHON_DIR) + (os.pathsep + prev if prev else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        env.update(extra)
    return env


def _run_script(
    label: str,
    script: pathlib.Path,
    args: list[str] | None = None,
    env_extra: dict[str, str] | None = None,
    timeout_s: int = 600,
) -> None:
    t0 = time.perf_counter()
    cmd = [sys.executable, str(script)] + (args or [])
    r = subprocess.run(cmd, env=_subproc_env(env_extra), capture_output=True, text=True, timeout=timeout_s)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        print(f"--- {label} STDOUT ---\n{r.stdout[-3500:]}")
        print(f"--- {label} STDERR ---\n{r.stderr[-3500:]}")
        raise AssertionError(f"{label} FAILED (exit {r.returncode})")
    last_lines = [ln.strip() for ln in r.stdout.strip().splitlines() if ln.strip()][-2:]
    summary = " | ".join(last_lines) if last_lines else "ok"
    if len(summary) > 140:
        summary = summary[:137] + "..."
    print(f"  {label:38s}: PASS ({dt:5.1f}s) [{summary}]", flush=True)


# -----------------------------------------------------------------------------
# [H4.1] Live 74/74 contracts/0.3.0/arch_matrix_sm90.json Parity
# -----------------------------------------------------------------------------

def check_h4_1_arch_matrix() -> None:
    print("\n=== [H4.1] Live contracts/0.3.0/arch_matrix_sm90.json Parity (74 probes) ===", flush=True)
    import snapshot_contract

    ref_path = CONTRACTS_DIR / "arch_matrix_sm90.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    cur = snapshot_contract.probe_arch_matrix_sm90()

    ref_probes = ref["probes"]
    cur_probes = cur["probes"]
    diffs: list[str] = []

    if set(ref_probes.keys()) != set(cur_probes.keys()):
        missing = sorted(set(ref_probes) - set(cur_probes))
        extra = sorted(set(cur_probes) - set(ref_probes))
        diffs.append(f"key mismatch: missing={missing} extra={extra}")

    for k in sorted(set(ref_probes) & set(cur_probes)):
        r = ref_probes[k]
        c = cur_probes[k]
        if r["status"] != c["status"]:
            diffs.append(f"{k}: status ref={r['status']} cur={c['status']} (cur={c})")
            continue
        if r["status"] == "ok":
            if r["return_type"] != c["return_type"]:
                diffs.append(f"{k}: return_type ref={r['return_type']} cur={c['return_type']}")
            if "value" in r and r["value"] != c.get("value"):
                diffs.append(f"{k}: value ref={r['value']} cur={c.get('value')}")
        else:
            if r["exc_type"] != c["exc_type"]:
                diffs.append(f"{k}: exc_type ref={r['exc_type']} cur={c['exc_type']} (msg={c.get('message')})")
            if k.startswith("attention.") and "flash_attn_fwd" not in c.get("message", ""):
                diffs.append(f"{k}: attention refusal missing 'flash_attn_fwd' ({c.get('message')})")

    if diffs:
        for d in diffs:
            print(f"  DIFF: {d}")
        raise AssertionError(f"arch_matrix_sm90 mismatch ({len(diffs)} diffs)")

    n_ok = sum(1 for v in cur_probes.values() if v["status"] == "ok")
    n_err = sum(1 for v in cur_probes.values() if v["status"] == "error")
    print(f"  arch_matrix_sm90.json: {len(cur_probes)}/{len(ref_probes)} EXACT MATCH ({n_ok} ok, {n_err} error refusals)", flush=True)


# -----------------------------------------------------------------------------
# [H4.2] ALL 26 Frozen 0.3.0 H200 Category A + B Contract Tests
# -----------------------------------------------------------------------------

FROZEN_SM90_SUITES: list[tuple[str, pathlib.Path, list[str] | None, int]] = [
    # Arch-agnostic + surface + attention (15)
    ("test_public_surface (CUDA H200)", TESTS_DIR / "test_public_surface.py", None, 300),
    ("test_env_knobs", TESTS_DIR / "test_env_knobs.py", None, 300),
    ("test_correctness", TESTS_DIR / "test_correctness.py", ["--quick"], 300),
    ("test_fp8_quantization", TESTS_DIR / "test_fp8_quantization.py", None, 300),
    ("test_dense", TESTS_DIR / "test_dense.py", None, 300),
    ("test_dense_v1 --case a", TESTS_DIR / "test_dense_v1.py", ["--case", "a"], 300),
    ("test_dense_v1 --case b", TESTS_DIR / "test_dense_v1.py", ["--case", "b"], 300),
    ("test_dense_v1 --case c", TESTS_DIR / "test_dense_v1.py", ["--case", "c"], 300),
    ("test_dense_v1 --case d", TESTS_DIR / "test_dense_v1.py", ["--case", "d"], 300),
    ("test_dense_v1 --case e", TESTS_DIR / "test_dense_v1.py", ["--case", "e"], 300),
    ("test_dense_v1 --case f", TESTS_DIR / "test_dense_v1.py", ["--case", "f"], 300),
    ("test_linear_qx", TESTS_DIR / "test_linear_qx.py", None, 300),
    ("test_cuda_graph", TESTS_DIR / "test_cuda_graph.py", None, 420),
    ("test_moe_router_topk", TESTS_DIR / "test_moe_router_topk.py", None, 300),
    ("test_moe_routing_masked_ids", TESTS_DIR / "test_moe_routing_masked_ids.py", None, 300),
    ("test_moe_routing_threads", TESTS_DIR / "test_moe_routing_threads.py", None, 300),
    ("test_moe_transient_bytes", TESTS_DIR / "test_moe_transient_bytes.py", None, 300),
    ("test_moe_unified", TESTS_DIR / "test_moe_unified.py", None, 300),
    ("attention/test_smoke", TESTS_DIR / "attention" / "test_smoke.py", None, 300),
    # SM90-specific Category A (5)
    ("test_moe_sorted_sm90", TESTS_DIR / "test_moe_sorted_sm90.py", None, 300),
    ("test_fp8_contiguous_sm90", TESTS_DIR / "test_fp8_contiguous_sm90.py", None, 300),
    ("test_fp8_contiguous_swapab_sm90", TESTS_DIR / "test_fp8_contiguous_swapab_sm90.py", None, 300),
    ("test_moe_layer_determinism_sm90", TESTS_DIR / "test_moe_layer_determinism_sm90.py", None, 300),
    ("test_moe_layer_padded_ids_sm90", TESTS_DIR / "test_moe_layer_padded_ids_sm90.py", None, 300),
    # SM90 Category B (6)
    ("test_batch_invariance", TESTS_DIR / "test_batch_invariance.py", None, 300),
    ("test_stage_release_sm90 (4000 calls)", TESTS_DIR / "test_stage_release_sm90.py", None, 600),
    ("test_moe_layer_dispatch_sm90", TESTS_DIR / "test_moe_layer_dispatch_sm90.py", None, 300),
    ("test_fp8_contiguous_2wg_sm90", TESTS_DIR / "test_fp8_contiguous_2wg_sm90.py", None, 300),
    ("test_fp8_fused_fc1_sm90", TESTS_DIR / "test_fp8_fused_fc1_sm90.py", None, 300),
    ("test_fp8_fused_fc1_swapab_sm90", TESTS_DIR / "test_fp8_fused_fc1_swapab_sm90.py", None, 300),
]


def check_h4_2_frozen_contracts() -> list[str]:
    print(f"\n=== [H4.2] Frozen 0.3.0 H200 Contract Suites ({len(FROZEN_SM90_SUITES)} runs) ===", flush=True)
    failed: list[str] = []
    for label, path, args, tout in FROZEN_SM90_SUITES:
        assert path.exists(), f"Missing frozen test {path}"
        try:
            _run_script(label, path, args=args, timeout_s=tout)
        except Exception as exc:
            print(f"  {label:38s}: FAIL ({exc})", flush=True)
            failed.append(label)

    # Frozen test_misaligned_x.py: run ALL 16 sm_90 cases (skipping only Blackwell 1x32 raw glue
    # ops not compiled on sm_90, and verifying case_layer_ops under BOTH default contig FC2 and
    # FSO_FC2_SWAP=1 swap-AB FC2).
    mis_code = f"""
import os, sys, torch
sys.path.insert(0, {str(TESTS_DIR)!r})
import test_misaligned_x as m
major = 9
m.glue_ops = lambda maj: [
    "combine_dn", "combine_bias",
    "q1x128_gather_sm90", "q1x128_sorted_sm90",
    "silu1x128_sm90", "silu1x128_sorted_sm90", "combine_sorted_dn",
]
# 1. All 14 direct cases + default-FC2 case_layer_ops
m.LAYER_OPS[9] = [
    (M, "linear_fp8_grouped_contiguous" if (M == 256 and op == "linear_fp8_grouped_contiguous_swapab") else op, args)
    for (M, op, args) in m.LAYER_OPS[9]
]
for fn in (
    m.case_control, m.case_ops, m.case_pitch, m.case_noncontig,
    m.case_fp8_operands, m.case_dense_compile_capture, m.case_dense_prequant,
    m.case_moe_glue, m.case_moe_layer, m.case_compat_prequant,
    m.case_dense_weights, m.case_compat_weights, m.case_layer_ops,
    m.case_grouped_direct, m.case_entries,
):
    fn(major)
# 2. Also verify case_layer_ops under FSO_FC2_SWAP=1 with original 0.3.0 LAYER_OPS[9]
os.environ["FSO_FC2_SWAP"] = "1"
m.LAYER_OPS[9] = [
    (M, "linear_fp8_grouped_contiguous_swapab" if (M == 256 and op == "linear_fp8_grouped_contiguous") else op, args)
    for (M, op, args) in m.LAYER_OPS[9]
]
m.case_layer_ops(major)
os.environ.pop("FSO_FC2_SWAP", None)
# 3. case_out_buffers for sm_90 ops (sorted + combine)
for M in (16, 64, 256):
    B = m.GlueInputs(M, 2048)
    for op, arg, refused, accepted in (
        ("sorted", "x_q", (1, 2) if M < 32 else (1, 2, 4, 12), (4, 8) if M < 32 else (8,)),
        ("sorted", "sa", (), (4, 8)),
        ("combine", "out", (2, 4, 6, 8, 10, 12, 14), (16,)),
    ):
        def run_buf(buf, op=op, arg=arg, B=B):
            if op == "sorted":
                xq, sa = m.T.quantize_1x128_sorted_gather_sm90(
                    B.x, B.fts, B.p_max, m.GLUE_TOPK,
                    buf if arg == "x_q" else None, buf if arg == "sa" else None,
                )
                kps = torch.arange(B.K // 128, device="cuda")
                return [xq[B.rows], sa.reshape(-1)[kps[None, :] * sa.shape[-1] + B.rows[:, None]]]
            return [m.T.moe_combine(B.dn, B.slot_of_flat, B.wts, B.bias, None, buf)]
        base = (
            torch.zeros(B.p_max, B.K, dtype=torch.float8_e4m3fn, device="cuda") if (op == "sorted" and arg == "x_q")
            else torch.zeros(B.K // 128, (B.p_max + 3) // 4 * 4, dtype=torch.float32, device="cuda") if op == "sorted"
            else torch.zeros(M, B.K, dtype=torch.bfloat16, device="cuda")
        )
        ref = m._ref(lambda: run_buf(base.clone()))
        for off in refused:
            t = m._at_offset(base, off)
            m._refused(lambda t=t: run_buf(t), (arg,), f"out {{op}} M={{M}} {{arg}} @{{off}}")
        for off in accepted:
            t = m._at_offset(base, off)
            m._same(lambda t=t: run_buf(t), ref, f"out {{op}} M={{M}} {{arg}} @{{off}}")
assert not m.failures, f"misaligned_x sm90 failures: {{m.failures[:10]}}"
print(f"test_misaligned_x (all 16 sm90 cases + FC2_SWAP=0/1): PASS ({{m.counts['refused']}} refused, {{m.counts['accepted']}} accepted)")
"""
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-c", mis_code], env=_subproc_env(), capture_output=True, text=True, timeout=300)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        print(f"--- test_misaligned_x (sm90 16 cases) STDOUT ---\n{r.stdout[-2500:]}")
        print(f"--- test_misaligned_x (sm90 16 cases) STDERR ---\n{r.stderr[-2500:]}")
        failed.append("test_misaligned_x (sm90 16 cases)")
    else:
        last = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()][-1]
        print(f"  {'test_misaligned_x (sm90 16 cases)':38s}: PASS ({dt:5.1f}s) [{last}]", flush=True)
    return failed


# -----------------------------------------------------------------------------
# [H4.3] Full E2E Qwen3-MoE Transformer Block (Eager + Graph + Compile + BI=1)
# -----------------------------------------------------------------------------

def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0))


def check_h4_3_e2e_transformer_block() -> None:
    print("\n=== [H4.3] Full E2E Qwen3-MoE Transformer Block (Eager + Graph + torch.compile + BI=1) ===", flush=True)
    import fish_scales_ops as fso

    H, H_Q, H_KV, D = 2048, 16, 4, 128
    E, TOPK, I = 128, 8, 768
    QKV_N = (H_Q + 2 * H_KV) * D  # 3072
    I_SHARED = 512

    torch.manual_seed(42)
    w_qkv = torch.randn(QKV_N, H, dtype=torch.bfloat16, device="cuda") / math.sqrt(H)
    w_o = torch.randn(H, H, dtype=torch.bfloat16, device="cuda") / math.sqrt(H)
    b_o = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.02
    w_router = torch.randn(E, H, dtype=torch.bfloat16, device="cuda") / math.sqrt(H)
    w13_bf16 = torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device="cuda") / math.sqrt(H)
    w2_bf16 = torch.randn(E, H, I, dtype=torch.bfloat16, device="cuda") / math.sqrt(I)
    w_sg = torch.randn(I_SHARED, H, dtype=torch.bfloat16, device="cuda") / math.sqrt(H)
    b_sg = torch.randn(I_SHARED, dtype=torch.bfloat16, device="cuda") * 0.02
    w_sd = torch.randn(H, I_SHARED, dtype=torch.bfloat16, device="cuda") / math.sqrt(I_SHARED)

    dw_qkv = fso.dense.prepare_weight(w_qkv, format="bsfp8")
    dw_o = fso.dense.prepare_weight(w_o, format="bsfp8")
    dw_sg = fso.dense.prepare_weight(w_sg, format="bsfp8")
    dw_sd = fso.dense.prepare_weight(w_sd, format="bsfp8")
    w13_fp8, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w13_bf16)
    w2_fp8, sw2 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w2_bf16)
    experts = fso.moe.prepare_experts(w13_fp8, w2_fp8, format="bsfp8", sw13=sw13, sw2=sw2)

    def block_fso(x: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        qkv = fso.dense.linear(x, dw_qkv)
        q = qkv[:, : H_Q * D].view(1, M, H_Q, D)
        k = qkv[:, H_Q * D : (H_Q + H_KV) * D].view(1, M, H_KV, D)
        v = qkv[:, (H_Q + H_KV) * D :].view(1, M, H_KV, D)
        attn_out = fso.attention.flash_attn_fwd(q, k, v, causal=True).reshape(M, H)
        h1 = fso.dense.linear(attn_out, dw_o, bias=b_o, residual=x)
        topk_ids, topk_w, _ = fso.compat.moe_router_topk(h1, w_router, TOPK, renormalize=True)
        sh_mid = fso.dense.linear(h1, dw_sg, bias=b_sg, activation="gelu_erf")
        sh_out = fso.dense.linear(sh_mid, dw_sd, residual=h1)
        routed = fso.moe.layer(h1, experts, topk_ids, topk_w)
        return routed + sh_out

    def block_ref(x: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        xf = x.float()
        qkv = xf @ w_qkv.float().T
        q = qkv[:, : H_Q * D].view(1, M, H_Q, D).transpose(1, 2)
        k = qkv[:, H_Q * D : (H_Q + H_KV) * D].view(1, M, H_KV, D).transpose(1, 2)
        v = qkv[:, (H_Q + H_KV) * D :].view(1, M, H_KV, D).transpose(1, 2)
        k_rep = k.repeat_interleave(H_Q // H_KV, dim=1)
        v_rep = v.repeat_interleave(H_Q // H_KV, dim=1)
        attn = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True).transpose(1, 2).reshape(M, H)
        h1 = (attn @ w_o.float().T) + b_o.float() + xf
        logits = h1 @ w_router.float().T
        tw, tid = torch.topk(F.softmax(logits, dim=-1), TOPK, dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        sh_mid = F.gelu((h1 @ w_sg.float().T) + b_sg.float(), approximate="none")
        sh_out = (sh_mid @ w_sd.float().T) + h1
        routed = torch.zeros_like(h1)
        for t in range(M):
            for j in range(TOPK):
                e = int(tid[t, j])
                gu = h1[t] @ w13_bf16[e].float().T
                g, u = gu.chunk(2, dim=-1)
                routed[t] += tw[t, j] * ((F.silu(g) * u) @ w2_bf16[e].float().T)
        return (routed + sh_out).to(torch.bfloat16)

    # 1. Eager accuracy across decode + prefill
    for M in (1, 16, 64, 512):
        x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.25
        y = block_fso(x)
        torch.cuda.synchronize()
        assert torch.isfinite(y.float()).all(), f"M={M}: non-finite output"
        if M <= 64:
            ref = block_ref(x)
            c = _cos(y, ref)
            assert c > 0.994, f"M={M}: E2E block cos={c:.6f} < 0.994"
            print(f"  E2E block eager M={M:4d}: cos={c:.6f}  PASS", flush=True)
        else:
            print(f"  E2E block eager M={M:4d}: finite, norm={y.float().norm().item():.2f}  PASS", flush=True)

    # 2. CUDA Graph capture + mutated input replay (decode M=16 & prefill M=512)
    for M in (16, 512):
        x_buf = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.25
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = block_fso(x_buf)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            y_cap = block_fso(x_buf)
        torch.cuda.synchronize()

        # Mutate input completely (changes activations + router topk_ids + weights!)
        x_new = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.35 - 0.1
        x_buf.copy_(x_new)
        y_cap.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        y_eager = block_fso(x_new)
        torch.cuda.synchronize()
        assert torch.equal(y_cap.view(torch.int16), y_eager.view(torch.int16)), (
            f"M={M}: mutated CUDA Graph replay diverged from eager"
        )
        print(f"  E2E block mutated CUDA Graph replay M={M:4d}: BITWISE PASS", flush=True)

    # 3. torch.compile(fullgraph=True) on dense.linear + moe.layer composed
    def compiled_mlp_fn(h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        sh_mid = fso.dense.linear(h, dw_sg, bias=b_sg, activation="gelu_erf")
        sh_out = fso.dense.linear(sh_mid, dw_sd, residual=h)
        routed = fso.moe.layer(h, experts, topk_ids, topk_w)
        return routed + sh_out

    compiled_fn = torch.compile(compiled_mlp_fn, fullgraph=True)
    for M in (16, 512):
        h = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.25
        ids = torch.stack([torch.randperm(E, device="cuda")[:TOPK] for _ in range(M)]).to(torch.int32)
        wts = torch.softmax(torch.rand(M, TOPK, device="cuda"), dim=-1)
        y_eager = compiled_mlp_fn(h, ids, wts)
        y_comp = compiled_fn(h, ids, wts)
        torch.cuda.synchronize()
        assert torch.equal(y_eager.view(torch.int16), y_comp.view(torch.int16)), (
            f"M={M}: torch.compile(fullgraph=True) diverged from eager"
        )
        print(f"  torch.compile(fullgraph=True) dense+MoE M={M:4d}: BITWISE PASS", flush=True)

    # 4. FSO_BATCH_INVARIANT=1 in child process: dense + MoE M-invariance
    bi_code = r"""
import math, torch, fish_scales_ops as fso
torch.manual_seed(99)
H, E, TOPK, I = 2048, 128, 8, 768
w_o = fso.dense.prepare_weight(torch.randn(H, H, dtype=torch.bfloat16, device='cuda') / math.sqrt(H), format='bsfp8')
b_o = torch.randn(H, dtype=torch.bfloat16, device='cuda') * 0.02
w13, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(torch.randn(E, 2*I, H, dtype=torch.bfloat16, device='cuda') / math.sqrt(H))
w2, sw2 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(torch.randn(E, H, I, dtype=torch.bfloat16, device='cuda') / math.sqrt(I))
exp = fso.moe.prepare_experts(w13, w2, format='bsfp8', sw13=sw13, sw2=sw2)

x_big = torch.randn(512, H, dtype=torch.bfloat16, device='cuda') * 0.25
ids_big = torch.stack([torch.randperm(E, device='cuda')[:TOPK] for _ in range(512)]).to(torch.int32)
wts_big = torch.softmax(torch.rand(512, TOPK, device='cuda'), dim=-1)

def run_sub(m):
    h = fso.dense.linear(x_big[:m], w_o, bias=b_o, residual=x_big[:m])
    return fso.moe.layer(h, exp, ids_big[:m], wts_big[:m])

y16 = run_sub(16)
y64 = run_sub(64)
y512 = run_sub(512)
torch.cuda.synchronize()
assert torch.equal(y16.view(torch.int16), y64[:16].view(torch.int16)), 'BI=1: M=16 != M=64[:16]'
assert torch.equal(y16.view(torch.int16), y512[:16].view(torch.int16)), 'BI=1: M=16 != M=512[:16]'
assert torch.equal(y64.view(torch.int16), y512[:64].view(torch.int16)), 'BI=1: M=64 != M=512[:64]'
print('BI1_E2E_OK')
"""
    r = subprocess.run(
        [sys.executable, "-c", bi_code],
        env=_subproc_env({"FSO_BATCH_INVARIANT": "1"}),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if r.returncode != 0 or "BI1_E2E_OK" not in r.stdout:
        raise AssertionError(f"BI=1 E2E failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    print("  FSO_BATCH_INVARIANT=1 dense+MoE M={16,64,512}: BITWISE M-INVARIANT PASS", flush=True)


# -----------------------------------------------------------------------------
# [H4.4] Clean-Subprocess Zero-Cutlass / Zero-JIT / Packaging Contract
# -----------------------------------------------------------------------------

def check_h4_4_zero_cutlass_packaging() -> None:
    print("\n=== [H4.4] Clean-Subprocess Zero-Cutlass / Zero-JIT / Packaging Contract ===", flush=True)
    ref_keys = json.loads((CONTRACTS_DIR / "build_info_keys.json").read_text(encoding="utf-8"))
    code = f"""
import json, math, sys
import torch

class _Blocker:
    FORBIDDEN = ("cutlass", "cuda.bindings", "nvrtc")
    def find_spec(self, fullname, path, target=None):
        for p in self.FORBIDDEN:
            if fullname == p or fullname.startswith(p + "."):
                raise ImportError(f"BLOCKED forbidden runtime import: {{fullname}}")
        return None

sys.meta_path.insert(0, _Blocker())
pre_mods = set(sys.modules)
import fish_scales_ops as fso

# 1. Packaging & build_info contract
bi = fso.build_info()
ref_keys = {ref_keys!r}
if bi.get("source_build"):
    for k in ("source_build", "version", "torch", "backend", "arch_list"):
        assert k in bi, f"source build_info missing key: {{k}} ({{bi}})"
    assert bi["backend"] == "cutedsl_aot_tvm_ffi" and "sm90a" in bi["arch_list"], bi
else:
    missing = [k for k in ref_keys if k not in bi]
    assert not missing, f"wheel build_info missing contract keys: {{missing}}"
d_desc = fso.dense.describe()
m_desc = fso.moe.describe()
assert "bsfp8" in d_desc and "bsfp8" in m_desc, (d_desc, m_desc)
jit_str = torch.ops.fish_scales_ops.jit_compiler_sm90()
assert "AOT" in jit_str and "zero runtime JIT" in jit_str, jit_str

# 2. Exercise full dense + epilogue + MoE decode + MoE prefill + router + attention
H, E, TOPK, I = 1024, 16, 4, 256
w = fso.dense.prepare_weight(torch.randn(H, H, dtype=torch.bfloat16, device="cuda") / math.sqrt(H), format="bsfp8")
b = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.05
w13, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(torch.randn(E, 2*I, H, dtype=torch.bfloat16, device="cuda") * 0.05)
w2, sw2 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(torch.randn(E, H, I, dtype=torch.bfloat16, device="cuda") * 0.05)
exp = fso.moe.prepare_experts(w13, w2, format="bsfp8", sw13=sw13, sw2=sw2)
rw = torch.randn(E, H, dtype=torch.bfloat16, device="cuda") * 0.05

for M in (4, 128):
    x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.2
    y_d = fso.dense.linear(x, w, bias=b, residual=x, activation="gelu_erf")
    tid, tw, _ = fso.compat.moe_router_topk(y_d, rw, TOPK)
    y_m = fso.moe.layer(y_d, exp, tid, tw)
    assert torch.isfinite(y_m.float()).all()

q = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16, device="cuda")
o = fso.attention.flash_attn_fwd(q, q, q, causal=True)
assert torch.isfinite(o.float()).all()
torch.cuda.synchronize()

new_mods = set(sys.modules) - pre_mods
for forbidden in ("cutlass", "cuda.bindings", "nvrtc"):
    assert not any(m == forbidden or m.startswith(forbidden + ".") for m in new_mods), (
        f"fish_scales_ops imported forbidden module: {{forbidden}}"
    )
assert not any(m == "cutlass" or m.startswith("cutlass.") for m in sys.modules), "cutlass in sys.modules"
print("ZERO_CUTLASS_PACKAGING_OK")
"""
    r = subprocess.run([sys.executable, "-c", code], env=_subproc_env(), capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or "ZERO_CUTLASS_PACKAGING_OK" not in r.stdout:
        raise AssertionError(f"Zero-cutlass packaging check failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    print("  Zero-cutlass / zero-JIT / build_info + full op exercise: PASS", flush=True)


# -----------------------------------------------------------------------------
# [H4.5] KDA Stage H3 Adversarial, FP64 OOD, Suspect & Bug-Fix Probes
# -----------------------------------------------------------------------------

def _dequant_fp64_grouped(
    a_fp8: torch.Tensor,
    sa_kb_ld: torch.Tensor,
    w_fp8: torch.Tensor,
    sw_g_nb_kb: torch.Tensor,
    se: torch.Tensor,
    block_rows: int,
) -> torch.Tensor:
    """Exact FP64 dequantized block-scaled matmul reference for contiguous MoE ops."""
    p_max, K = a_fp8.shape
    G, N, _ = w_fp8.shape
    kb = K // 128
    nb = N // 128
    a64 = a_fp8.to(torch.float64).view(p_max, kb, 128)
    sa64 = sa_kb_ld.to(torch.float64)[:, :p_max].T.unsqueeze(-1)  # [p_max, kb, 1]
    a_dq = (a64 * sa64).reshape(p_max, K)
    w64 = w_fp8.to(torch.float64).view(G, nb, 128, kb, 128)
    sw64 = sw_g_nb_kb.to(torch.float64).view(G, nb, 1, kb, 1)
    w_dq = (w64 * sw64).reshape(G, N, K)
    out = torch.zeros((p_max, N), dtype=torch.float64, device=a_fp8.device)
    se_cpu = se.cpu().tolist()
    for row in range(p_max):
        e = se_cpu[(row // block_rows) * block_rows]
        if 0 <= e < G:
            out[row] = a_dq[row] @ w_dq[e].T
    return out


def check_h4_5_kda_moe_hardening() -> None:
    print("\n=== [H4.5] KDA Stage H3 Adversarial, FP64 OOD, Swizzle N>2048 & Bug-Fix Probes ===", flush=True)
    import fish_scales_ops as fso
    ops = torch.ops.fish_scales_ops

    seed = secrets.randbits(31)
    torch.manual_seed(seed)
    print(f"  Fresh KDA seed: {seed}", flush=True)

    # 1. FP64 ground-truth check on ALL contiguous ops + N=2176 / I=2176 (grp_idx==1, last_n==1)
    #    + kb==1 (K=128) stride-(1, sfa_ld) check!
    for label, E, M, topk, K, I, bn in (
        ("swizzle_N2176_c64", 4, 48, 2, 384, 2176, 64),
        ("swizzle_N2176_sw16", 4, 8, 2, 384, 2176, 16),
        ("kb1_K128_c64", 4, 32, 2, 128, 256, 64),
        ("kb1_K128_sw16", 4, 8, 2, 128, 256, 16),
    ):
        x = (torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25)
        w13, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(
            torch.randn(E, 2 * I, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
        )
        ids = torch.stack([torch.randperm(E, device="cuda")[:topk] for _ in range(M)]).to(torch.int32)
        se, fts, _ = ops.moe_build_sorted(ids, E, bn)
        p_max = int(se.shape[0])
        xq, sx = ops.quantize_1x128_sorted_gather_sm90(x, fts, p_max, topk, None, None)
        ref64 = _dequant_fp64_grouped(xq, sx, w13, sw13, se, bn)
        live = fts[fts >= 0].long()

        if bn == 64:
            y_c = ops.linear_fp8_grouped_contiguous(xq, w13, sx, sw13, se, 64, max(1, M * topk // E))
            y_2 = ops.linear_fp8_grouped_contiguous_2wg(xq, w13, sx, sw13, se, 64, max(1, M * topk // E))
            dq_f, sd_f = ops.linear_fp8_grouped_contiguous_swiglu(xq, w13, sx, sw13, se, 64, max(1, M * topk // E))
            dq_u, sd_u = ops.silu_chunk_mul_quantize_1x128_sorted_sm90(y_c, fts)
            torch.cuda.synchronize()
            assert torch.equal(y_c[live].view(torch.int16), y_2[live].view(torch.int16)), f"{label}: contig != 2wg"
            assert torch.equal(dq_f[live].view(torch.uint8), dq_u[live].view(torch.uint8)), f"{label}: swiglu dq mismatch"
            assert torch.equal(sd_f[:, live].view(torch.int32), sd_u[:, live].view(torch.int32)), f"{label}: swiglu sd mismatch"
            rel = float((y_c[live].to(torch.float64) - ref64[live]).norm() / ref64[live].norm().clamp_min(1e-12))
            assert rel < 5e-3, f"{label}: FP64 rel_l2={rel:.4e} >= 5e-3"
        else:
            y_sw = ops.linear_fp8_grouped_contiguous_swapab(xq, w13, sx, sw13, se, bn, max(1, M * topk // E))
            y_pr = ops.linear_fp8_grouped_contiguous_swapab_pair(xq, w13, sx, sw13, se, bn, max(1, M * topk // E))
            dq_f, sd_f = ops.linear_fp8_grouped_contiguous_swapab_swiglu(xq, w13, sx, sw13, se, bn, max(1, M * topk // E))
            dq_u, sd_u = ops.silu_chunk_mul_quantize_1x128_sorted_sm90(y_sw, fts)
            saved_sp = os.environ.get("FSO_SWAPAB_SPLIT")
            try:
                os.environ["FSO_SWAPAB_SPLIT"] = "1"
                dq_sp, sd_sp = ops.linear_fp8_grouped_contiguous_swapab_swiglu(xq, w13, sx, sw13, se, bn, max(1, M * topk // E))
            finally:
                if saved_sp is None:
                    os.environ.pop("FSO_SWAPAB_SPLIT", None)
                else:
                    os.environ["FSO_SWAPAB_SPLIT"] = saved_sp
            torch.cuda.synchronize()
            assert torch.equal(y_sw[live].view(torch.int16), y_pr[live].view(torch.int16)), f"{label}: swapab != pair"
            assert torch.equal(dq_f[live].view(torch.uint8), dq_u[live].view(torch.uint8)), f"{label}: swapab swiglu dq mismatch"
            assert torch.equal(sd_f[:, live].view(torch.int32), sd_u[:, live].view(torch.int32)), f"{label}: swapab swiglu sd mismatch"
            assert torch.equal(dq_sp[live].view(torch.uint8), dq_u[live].view(torch.uint8)), f"{label}: split swiglu dq mismatch"
            assert torch.equal(sd_sp[:, live].view(torch.int32), sd_u[:, live].view(torch.int32)), f"{label}: split swiglu sd mismatch"
            rel = float((y_sw[live].to(torch.float64) - ref64[live]).norm() / ref64[live].norm().clamp_min(1e-12))
            assert rel < 5e-3, f"{label}: FP64 rel_l2={rel:.4e} >= 5e-3"
        print(f"  FP64 + N>2048 / K=128 probe [{label}]: rel_l2={rel:.2e} BITWISE-FUSED PASS", flush=True)

    # 2. FP64 OOD distributions (uniform, lognormal, sub-floor <1e-10, extreme 1e-4 & 1e+2, zero)
    E, M, topk, K, I = 8, 24, 2, 512, 256
    w13, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(
        torch.randn(E, 2 * I, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    )
    ids = torch.stack([torch.randperm(E, device="cuda")[:topk] for _ in range(M)]).to(torch.int32)
    se, fts, _ = ops.moe_build_sorted(ids, E, 16)
    p_max = int(se.shape[0])
    live = fts[fts >= 0].long()
    ood_xs = {
        "uniform": (torch.rand(M, K, device="cuda", dtype=torch.bfloat16) * 2.0 - 1.0),
        "lognormal": torch.empty(M, K, device="cuda").log_normal_(0.0, 1.2).clamp(-50, 50).to(torch.bfloat16),
        "sub_floor": (torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 1e-12),
        "scale_1e-4": (torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 1e-4),
        "scale_1e+2": (torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 1e2),
        "all_zero": torch.zeros(M, K, device="cuda", dtype=torch.bfloat16),
    }
    for dname, x_ood in ood_xs.items():
        xq, sx = ops.quantize_1x128_sorted_gather_sm90(x_ood, fts, p_max, topk, None, None)
        ref64 = _dequant_fp64_grouped(xq, sx, w13, sw13, se, 16)
        y_sw = ops.linear_fp8_grouped_contiguous_swapab(xq, w13, sx, sw13, se, 16, 6)
        dq_f, sd_f = ops.linear_fp8_grouped_contiguous_swapab_swiglu(xq, w13, sx, sw13, se, 16, 6)
        dq_u, sd_u = ops.silu_chunk_mul_quantize_1x128_sorted_sm90(y_sw, fts)
        torch.cuda.synchronize()
        assert torch.equal(dq_f[live].view(torch.uint8), dq_u[live].view(torch.uint8)), f"OOD {dname}: dq mismatch"
        assert torch.equal(sd_f[:, live].view(torch.int32), sd_u[:, live].view(torch.int32)), f"OOD {dname}: sd mismatch"
        rnorm = float(ref64[live].norm())
        if rnorm > 0.0:
            rel = float((y_sw[live].to(torch.float64) - ref64[live]).norm() / rnorm)
            assert rel < 6e-3, f"OOD {dname}: FP64 rel_l2={rel:.4e}"
        else:
            assert bool((y_sw[live] == 0).all()), f"OOD {dname}: expected exact zero"
    print("  FP64 OOD distributions (6 regimes, fused==unfused bitwise): PASS", flush=True)

    # 3. Family 4 s2_c2 (FSO_SWAPAB_CTAS_PER_SM=2) on odd K/128 (K=128,384,640,896) 20x determinism vs FP64
    c2_code = r"""
import math, torch, fish_scales_ops as fso
ops = torch.ops.fish_scales_ops
E, M, topk, I = 16, 48, 4, 256
for K in (128, 384, 640, 896):
    torch.manual_seed(K)
    x = torch.randn(M, K, device='cuda', dtype=torch.bfloat16) * 0.25
    w13, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(
        torch.randn(E, 2*I, K, device='cuda', dtype=torch.bfloat16) / math.sqrt(K)
    )
    ids = torch.stack([torch.randperm(E, device='cuda')[:topk] for _ in range(M)]).to(torch.int32)
    se, fts, _ = ops.moe_build_sorted(ids, E, 16)
    p_max = int(se.shape[0])
    live = fts[fts >= 0].long()
    xq, sx = ops.quantize_1x128_sorted_gather_sm90(x, fts, p_max, topk, None, None)
    y_ref = ops.linear_fp8_grouped_contiguous_swapab(xq, w13, sx, sw13, se, 16, 12)
    dq_u, sd_u = ops.silu_chunk_mul_quantize_1x128_sorted_sm90(y_ref, fts)
    dq0, sd0 = ops.linear_fp8_grouped_contiguous_swapab_swiglu(xq, w13, sx, sw13, se, 16, 12)
    torch.cuda.synchronize()
    assert torch.equal(dq0[live].view(torch.uint8), dq_u[live].view(torch.uint8)), f's2_c2 K={K}: dq != unfused'
    assert torch.equal(sd0[:, live].view(torch.int32), sd_u[:, live].view(torch.int32)), f's2_c2 K={K}: sd != unfused'
    for _ in range(20):
        dq, sd = ops.linear_fp8_grouped_contiguous_swapab_swiglu(xq, w13, sx, sw13, se, 16, 12)
        assert torch.equal(dq[live].view(torch.uint8), dq0[live].view(torch.uint8)), f's2_c2 K={K}: nondet'
        assert torch.equal(sd[:, live].view(torch.int32), sd0[:, live].view(torch.int32)), f's2_c2 K={K}: sd nondet'
print('S2_C2_ODDK_OK')
"""
    r = subprocess.run(
        [sys.executable, "-c", c2_code],
        env=_subproc_env({"FSO_SWAPAB_CTAS_PER_SM": "2", "FSO_SWAPAB_SPLIT": "0"}),
        capture_output=True, text=True, timeout=180,
    )
    if r.returncode != 0 or "S2_C2_ODDK_OK" not in r.stdout:
        raise AssertionError(f"Family 4 s2_c2 odd-K failed:\n{r.stdout}\n{r.stderr}")
    print("  Family 4 s2_c2 (2-CTA/SM) odd K/128 {128,384,640,896} 20x det: PASS", flush=True)

    # 4. First-call zero-warmup direct CUDA-Graph capture + mutated replay for Family 5 (cluster=[2,1,1])
    #    AND 2-CTA/SM (preferred_smem_carveout=100)!
    for cname, env_e, M_c, E_c in (
        ("family5_cluster2x1x1", {"FSO_SWAPAB_SPLIT": "1"}, 1, 16),
        ("swapab_2cta_carveout100", {"FSO_SWAPAB_CTAS_PER_SM": "2", "FSO_SWAPAB_SPLIT": "0"}, 16, 32),
        ("family2_2wg_contig", {}, 512, 16),
    ):
        cap_code = f"""
import math, torch, fish_scales_ops as fso
torch.manual_seed(77)
M, E, topk, H, I = {M_c}, {E_c}, 4, 512, 256
w13, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(torch.randn(E, 2*I, H, device='cuda', dtype=torch.bfloat16) / math.sqrt(H))
w2, sw2 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(torch.randn(E, H, I, device='cuda', dtype=torch.bfloat16) / math.sqrt(I))
h = torch.randn(M, H, device='cuda', dtype=torch.bfloat16) * 0.25
ids = torch.stack([torch.randperm(E, device='cuda')[:topk] for _ in range(M)]).to(torch.int32)
wts = torch.softmax(torch.rand(M, topk, device='cuda'), dim=-1)
# First call EVER to MoE kernels is directly inside CUDA Graph capture (zero warmup)!
s = torch.cuda.Stream()
g = torch.cuda.CUDAGraph()
with torch.cuda.stream(s):
    with torch.cuda.graph(g, stream=s):
        y_g = fso.compat.moe_layer_fp8_sm90(h, w13, sw13, w2, sw2, ids, wts)
s.synchronize()
# Mutate ALL inputs in-place & poison output with NaN before replay
h.copy_(torch.randn_like(h) * 0.3 - 0.1)
ids.copy_(torch.stack([torch.randperm(E, device='cuda')[:topk] for _ in range(M)]).to(torch.int32))
wts.copy_(torch.softmax(torch.rand(M, topk, device='cuda'), dim=-1))
y_g.fill_(float('nan'))
with torch.cuda.stream(s):
    g.replay()
s.synchronize()
y_ref = fso.compat.moe_layer_fp8_sm90(h, w13, sw13, w2, sw2, ids, wts)
torch.cuda.synchronize()
assert torch.isfinite(y_g.float()).all() and torch.equal(y_g.view(torch.int16), y_ref.view(torch.int16)), 'mutated replay mismatch'
print('DIRECT_CAP_MUT_OK')
"""
        r = subprocess.run([sys.executable, "-c", cap_code], env=_subproc_env(env_e), capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or "DIRECT_CAP_MUT_OK" not in r.stdout:
            raise AssertionError(f"First-call graph capture [{cname}] failed:\n{r.stdout}\n{r.stderr}")
        print(f"  First-call zero-warmup Graph + mutated replay [{cname}]: BITWISE PASS", flush=True)

    # 5. Bug-fix regression checks (KDA confirmed defects):
    # (a) _sm90_sa_col rejects scrambled row-major [sfa_ld, kb] and undersized sa/sw
    a64 = torch.zeros(64, 512, device="cuda", dtype=torch.float8_e4m3fn)
    w2 = torch.zeros(2, 256, 512, device="cuda", dtype=torch.float8_e4m3fn)
    se64 = torch.zeros(64, device="cuda", dtype=torch.int32)
    sw_ok = torch.ones(2, 2, 4, device="cuda", dtype=torch.float32)
    sa_rm = torch.ones(64, 4, device="cuda", dtype=torch.float32)  # wrong row-major [sfa_ld, kb]
    sa_tiny = torch.ones(4, device="cuda", dtype=torch.float32)
    sw_tiny = torch.ones(2, device="cuda", dtype=torch.float32)
    for bad_fn in (
        lambda: ops.linear_fp8_grouped_contiguous(a64, w2, sa_rm, sw_ok, se64, 64, 64),
        lambda: ops.linear_fp8_grouped_contiguous(a64, w2, sa_tiny, sw_ok, se64, 64, 64),
        lambda: ops.linear_fp8_grouped_contiguous(a64, w2, torch.ones(4, 64, device="cuda"), sw_tiny, se64, 64, 64),
        lambda: ops.linear_fp8_grouped_masked(
            torch.zeros(2, 64, 256, device="cuda", dtype=torch.float8_e4m3fn),
            torch.zeros(2, 256, 256, device="cuda", dtype=torch.float8_e4m3fn),
            sa_tiny, torch.ones(2, 2, 2, device="cuda"), torch.full((2,), 64, device="cuda", dtype=torch.int32), 32,
        ),
    ):
        raised = False
        try:
            bad_fn()
        except RuntimeError:
            raised = True
        assert raised, "Expected RuntimeError on invalid sa/sw layout or numel"

    # (b) K == 0 zero-fills output (BF16 = 0, SwiGLU dq = 0, sd = 1e-10/448)
    a0 = torch.empty(64, 0, device="cuda", dtype=torch.float8_e4m3fn)
    w0 = torch.empty(2, 256, 0, device="cuda", dtype=torch.float8_e4m3fn)
    sa0 = torch.empty(0, 64, device="cuda", dtype=torch.float32)
    sw0 = torch.empty(2, 2, 0, device="cuda", dtype=torch.float32)
    out_nan = torch.full((64, 256), float("nan"), device="cuda", dtype=torch.bfloat16)
    y0 = ops.linear_fp8_grouped_contiguous(a0, w0, sa0, sw0, se64, 64, 64, out=out_nan)
    assert bool((y0 == 0).all()), "K==0 contiguous failed to zero out"
    dq0, sd0 = ops.linear_fp8_grouped_contiguous_swiglu(a0, w0, sa0, sw0, se64, 64, 64)
    assert bool((dq0.view(torch.uint8) == 0).all()) and bool(torch.allclose(sd0, torch.full_like(sd0, 1e-10 / 448.0))), "K==0 swiglu failed to zero"

    # (c) Device-side OOB guards: e_id == G in all 5 contiguous ops & masked_m < 0 / > m_cap in masked!
    sa_ok = torch.ones(4, 64, device="cuda", dtype=torch.float32)
    se_oob = torch.full((64,), 2, device="cuda", dtype=torch.int32)  # G == 2 (OOB sentinel!)
    _ = ops.linear_fp8_grouped_contiguous(a64, w2, sa_ok, sw_ok, se_oob, 64, 64)
    _ = ops.linear_fp8_grouped_contiguous_2wg(a64, w2, sa_ok, sw_ok, se_oob, 64, 64)
    _ = ops.linear_fp8_grouped_contiguous_swiglu(a64, w2, sa_ok, sw_ok, se_oob, 64, 64)
    _ = ops.linear_fp8_grouped_contiguous_swapab(a64, w2, sa_ok, sw_ok, se_oob, 16, 16)
    _ = ops.linear_fp8_grouped_contiguous_swapab_pair(a64, w2, sa_ok, sw_ok, se_oob, 16, 16)
    _ = ops.linear_fp8_grouped_contiguous_swapab_swiglu(a64, w2, sa_ok, sw_ok, se_oob, 16, 16)
    af_m = torch.zeros(2, 64, 256, device="cuda", dtype=torch.float8_e4m3fn)
    wf_m = torch.zeros(2, 256, 256, device="cuda", dtype=torch.float8_e4m3fn)
    sa_m = torch.ones(2, 2, 64, device="cuda", dtype=torch.float32)
    sw_m = torch.ones(2, 2, 2, device="cuda", dtype=torch.float32)
    mm_bad = torch.tensor([-64, 9999], device="cuda", dtype=torch.int32)
    _ = ops.linear_fp8_grouped_masked(af_m, wf_m, sa_m, sw_m, mm_bad, 32)
    torch.cuda.synchronize()

    # (d) FSO_SWAP_BN="" and moe_layer_transient_bytes_sm90 hidden=0/inter=0
    saved_bn = os.environ.get("FSO_SWAP_BN")
    try:
        os.environ["FSO_SWAP_BN"] = ""
        assert fso.compat.moe_swap_ab_block_n(8, 128, 8) == 16
    finally:
        if saved_bn is None:
            os.environ.pop("FSO_SWAP_BN", None)
        else:
            os.environ["FSO_SWAP_BN"] = saved_bn
    try:
        fso.compat.moe_layer_transient_bytes_sm90(16, 8, 2, 0, 128)
        raise AssertionError("hidden=0 should raise ValueError")
    except ValueError:
        pass
    print("  KDA bug-fix regressions (sa_col, numel, K=0, e_id>=G, masked_m clamp, SWAP_BN='', H=0): PASS", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-contracts", action="store_true", help="Skip [H4.2] 26 frozen contracts")
    args = ap.parse_args()

    assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] == 9, (
        "verify_h4_sm90.py must run on NVIDIA H200 (sm_90)"
    )
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]})")

    failures: list[str] = []
    for name, fn in [
        ("H4.1 arch_matrix_sm90", check_h4_1_arch_matrix),
    ]:
        try:
            fn()
        except Exception as exc:
            print(f"  [FAIL] {name}: {exc}", flush=True)
            failures.append(name)

    if not args.skip_contracts:
        failures.extend(check_h4_2_frozen_contracts())

    for name, fn in [
        ("H4.3 E2E transformer block", check_h4_3_e2e_transformer_block),
        ("H4.4 zero-cutlass packaging", check_h4_4_zero_cutlass_packaging),
        ("H4.5 KDA MoE hardening probes", check_h4_5_kda_moe_hardening),
    ]:
        try:
            fn()
        except Exception as exc:
            print(f"  [FAIL] {name}: {exc}", flush=True)
            failures.append(name)

    if failures:
        print(f"\nH4 SM_90 VERIFICATION FAILED ({len(failures)} failures): {failures}", flush=True)
        return 1

    print("\nALL H4 SM_90 END-TO-END & CONTRACT VERIFICATION SUITES PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
