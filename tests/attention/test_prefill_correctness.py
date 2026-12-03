"""Correctness, adversarial edges, CUDA-Graph lifecycle, and 0.3.0 parity tests for Prefill & Paged Prefill."""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import fish_scales_ops as fso
from fish_scales_ops.attention.backends import (
    sm120_mxfp8 as pf_bk,
    sm120_mxfp8_paged_prefill as pp_bk,
)
from tests.utils.check import assert_bit_exact, assert_close
from tests.utils.inputs import make_paged_prefill_inputs, make_prefill_inputs
from tests.utils.refs import ref_attention_paged_prefill, ref_attention_prefill
from tests.utils.subproc_030 import Fso030Session

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.sm120
def test_prefill_contiguous_mxfp8_sm120() -> None:
    """Verify mxfp8_fwd across D={32,64,128,256}, causal, MHA/GQA, Sq!=Sk, OOD, and Sk=0."""
    dev = torch.device("cuda:0")
    cases = (
        (2, 256, 256, 8, 8, 32, False, False),
        (2, 256, 256, 8, 2, 32, True, False),
        (2, 192, 256, 16, 4, 64, False, True),
        (2, 256, 256, 16, 4, 64, True, False),
        (2, 256, 384, 16, 4, 128, False, True),
        (2, 384, 256, 16, 4, 128, True, False),  # Sq > Sk causal edge (all -inf handled safely)
        (1, 256, 256, 8, 2, 256, True, True),
        (1, 128, 0, 8, 2, 128, True, False),    # Sk = 0 must zero output cleanly
    )
    for idx, (b, sq, sk, hq, hkv, d, causal, ood) in enumerate(cases):
        inp = make_prefill_inputs(b, sq, sk, hq, hkv, d, device=dev, seed=1100 + idx * 17, ood=ood)
        qf, qsc = pf_bk.pre_quantize_q(inp.q)
        kf, ksc = pf_bk.pre_quantize_k(inp.k)
        vf, vsc = pf_bk.pre_quantize_v(inp.v)
        scale = 1.0 / math.sqrt(d)
        out = pf_bk.mxfp8_fwd(qf, qsc, kf, ksc, vf, vsc, softmax_scale=scale, causal=causal)
        assert out.shape == (b, sq, hq, d) and out.dtype == torch.bfloat16
        assert bool(torch.isfinite(out).all().item())
        if sk == 0:
            assert_bit_exact(out, torch.zeros_like(out), msg="Sk=0 prefill not zero")
            continue

        ref64 = ref_attention_prefill(
            inp.q, inp.k, inp.v, softmax_scale=scale, causal=causal, use_fp64=True, top_left_causal=True
        )
        assert_close(out, ref64, dtype="mxfp8", min_cos=0.98, max_rel_l2=0.20, msg=f"prefill d={d} c={causal} Sq={sq} Sk={sk}")


@pytest.mark.sm120
def test_prefill_paged_ragged_edges_sm120() -> None:
    """Verify mxfp8_paged_prefill_fwd / PrefillPagedPlan across ragged lengths, kv_len=0, gqa=32, 0x7F tails, unaligned q_scales."""
    dev = torch.device("cuda:0")
    cases = (
        (32, 32, True, 8, 2, [64, 128, 64], [192, 256, 64], False, False),
        (64, 64, True, 8, 2, [64, 128, 64], [192, 256, 64], False, True),
        (128, 32, True, 8, 2, [1, 7, 17, 64, 129], [129, 135, 145, 192, 257], False, False),
        (128, 64, True, 16, 4, [33, 64, 17], [0, 193, 0], False, True),   # mixed kv_len=0 + ragged tails
        (128, 64, True, 32, 1, [64, 65], [128, 193], False, True),        # gqa=32 + OOD
        (256, 32, True, 8, 2, [64, 65], [128, 193], True, True),          # D=256 R4-C3b 0x7F V-tail sanitizer
        (256, 64, False, 8, 2, [64, 64], [192, 128], False, False),
    )
    for idx, (d, ps, causal, hq, hkv, q_lens, kv_lens, poison, ood) in enumerate(cases):
        inp = make_paged_prefill_inputs(
            q_lens, kv_lens, hq, hkv, d, ps,
            device=dev,
            seed=2200 + idx * 19,
            shuffle_pages=True,
            poison_tail_nan=poison,
            ood=ood,
        )
        scale = 1.0 / math.sqrt(d)
        out = pp_bk.mxfp8_paged_prefill_fwd(
            inp.q_fp8, inp.q_scales,
            inp.k_pool, inp.k_chan_scale,
            inp.v_pool, inp.v_chan_scale,
            inp.qo_indptr, inp.paged_kv_indices, inp.paged_kv_indptr, inp.paged_kv_last_page_len,
            softmax_scale=scale, causal=causal,
        )
        plan = pp_bk.plan_paged_prefill(qo_indptr_cpu=inp.qo_indptr.cpu(), num_q_heads=hq, device=dev)
        out_plan = plan.run(
            inp.q_fp8, inp.q_scales,
            inp.k_pool, inp.k_chan_scale,
            inp.v_pool, inp.v_chan_scale,
            inp.qo_indptr, inp.paged_kv_indices, inp.paged_kv_indptr, inp.paged_kv_last_page_len,
            softmax_scale=scale, causal=causal,
        )
        assert_bit_exact(out, out_plan, msg=f"PrefillPagedPlan != fwd d={d} ps={ps}")
        assert bool(torch.isfinite(out).all().item())

        ref64 = ref_attention_paged_prefill(
            inp.q_list, inp.k_list, inp.v_list, softmax_scale=scale, causal=causal, use_fp64=True
        )
        assert_close(out, ref64, dtype="mxfp8", min_cos=0.985, max_rel_l2=0.18, msg=f"paged prefill d={d} ps={ps}")

    # Unaligned q_scales (data_ptr%4==1) and softmax_scale=0.0 check on D=256.
    inp_edge = make_paged_prefill_inputs([33, 64], [97, 128], 8, 2, 256, 32, device=dev, seed=2999, poison_tail_nan=True)
    raw = torch.empty(inp_edge.q_scales.numel() + 4, dtype=torch.uint8, device=dev)
    qs_unaligned = raw[1 : 1 + inp_edge.q_scales.numel()].view(inp_edge.q_scales.shape)
    qs_unaligned.copy_(inp_edge.q_scales)
    assert (qs_unaligned.data_ptr() % 4) != 0

    o_al = pp_bk.mxfp8_paged_prefill_fwd(
        inp_edge.q_fp8, inp_edge.q_scales,
        inp_edge.k_pool, inp_edge.k_chan_scale, inp_edge.v_pool, inp_edge.v_chan_scale,
        inp_edge.qo_indptr, inp_edge.paged_kv_indices, inp_edge.paged_kv_indptr, inp_edge.paged_kv_last_page_len,
        causal=True,
    )
    o_un = pp_bk.mxfp8_paged_prefill_fwd(
        inp_edge.q_fp8, qs_unaligned,
        inp_edge.k_pool, inp_edge.k_chan_scale, inp_edge.v_pool, inp_edge.v_chan_scale,
        inp_edge.qo_indptr, inp_edge.paged_kv_indices, inp_edge.paged_kv_indptr, inp_edge.paged_kv_last_page_len,
        causal=True,
    )
    assert_bit_exact(o_un, o_al, msg="unaligned q_scales paged prefill")

    o_s0 = pp_bk.mxfp8_paged_prefill_fwd(
        inp_edge.q_fp8, inp_edge.q_scales,
        inp_edge.k_pool, inp_edge.k_chan_scale, inp_edge.v_pool, inp_edge.v_chan_scale,
        inp_edge.qo_indptr, inp_edge.paged_kv_indices, inp_edge.paged_kv_indptr, inp_edge.paged_kv_last_page_len,
        softmax_scale=0.0, causal=False,
    )
    ref_s0 = ref_attention_paged_prefill(
        inp_edge.q_list, inp_edge.k_list, inp_edge.v_list, softmax_scale=0.0, causal=False, use_fp64=True
    )
    assert_close(o_s0, ref_s0, dtype="mxfp8", min_cos=0.99, max_rel_l2=0.14, msg="paged prefill softmax_scale=0.0")


@pytest.mark.sm120
def test_prefill_paged_0x7f_vtail_poison_sm120() -> None:
    """Regression test: 0x7F (FP8 NaN) in unused paged KV-cache V tail slots across ALL D={32,64,128,256}."""
    dev = torch.device("cuda:0")
    for d in (32, 64, 128, 256):
        inp = make_paged_prefill_inputs(
            [17, 65], [0, 97], 8, 2, d, 32,
            device=dev, seed=2800 + d, shuffle_pages=True, poison_tail_nan=True, ood=False,
        )
        scale = 1.0 / math.sqrt(d)
        out = pp_bk.mxfp8_paged_prefill_fwd(
            inp.q_fp8, inp.q_scales,
            inp.k_pool, inp.k_chan_scale, inp.v_pool, inp.v_chan_scale,
            inp.qo_indptr, inp.paged_kv_indices, inp.paged_kv_indptr, inp.paged_kv_last_page_len,
            softmax_scale=scale, causal=True,
        )
        assert bool(torch.isfinite(out.float()).all().item()), f"paged prefill 0x7F V-tail NaN/Inf d={d}"
        assert_bit_exact(out[:17], torch.zeros_like(out[:17]), msg=f"paged prefill 0x7F kv_len=0 not zero d={d}")
        ref64 = ref_attention_paged_prefill(
            inp.q_list, inp.k_list, inp.v_list, softmax_scale=scale, causal=True, use_fp64=True
        )
        assert_close(
            out[17:], ref64[17:], dtype="mxfp8", min_cos=0.985, max_rel_l2=0.18,
            msg=f"paged prefill 0x7F V-tail d={d}",
        )


@pytest.mark.sm120
def test_prefill_and_paged_scale0_sm120() -> None:
    """Regression test: REAL softmax_scale=0.0 across ALL D={32,64,128,256} for contiguous & paged prefill."""
    dev = torch.device("cuda:0")
    for d in (32, 64, 128, 256):
        inp = make_prefill_inputs(1, 128, 128, 8, 2, d, device=dev, seed=2850 + d, ood=True)
        qf, qsc = pf_bk.pre_quantize_q(inp.q)
        kf, ksc = pf_bk.pre_quantize_k(inp.k)
        vf, vsc = pf_bk.pre_quantize_v(inp.v)
        for causal in (False, True):
            out_pf = pf_bk.mxfp8_fwd(qf, qsc, kf, ksc, vf, vsc, softmax_scale=0.0, causal=causal)
            assert bool(torch.isfinite(out_pf.float()).all().item()), f"prefill scale=0.0 NaN/Inf d={d} c={causal}"
            ref_pf = ref_attention_prefill(
                inp.q, inp.k, inp.v, softmax_scale=0.0, causal=causal, use_fp64=True, top_left_causal=True
            )
            assert_close(
                out_pf, ref_pf, dtype="mxfp8", min_cos=0.98, max_rel_l2=0.18,
                msg=f"prefill scale=0.0 d={d} c={causal}",
            )

        inp_p = make_paged_prefill_inputs(
            [17, 65], [0, 97], 8, 2, d, 32,
            device=dev, seed=2870 + d, shuffle_pages=True, poison_tail_nan=True, ood=True,
        )
        for causal in (False, True):
            out_pp = pp_bk.mxfp8_paged_prefill_fwd(
                inp_p.q_fp8, inp_p.q_scales,
                inp_p.k_pool, inp_p.k_chan_scale, inp_p.v_pool, inp_p.v_chan_scale,
                inp_p.qo_indptr, inp_p.paged_kv_indices, inp_p.paged_kv_indptr, inp_p.paged_kv_last_page_len,
                softmax_scale=0.0, causal=causal,
            )
            assert bool(torch.isfinite(out_pp.float()).all().item()), f"paged prefill scale=0.0 NaN/Inf d={d} c={causal}"
            assert_bit_exact(out_pp[:17], torch.zeros_like(out_pp[:17]), msg=f"paged scale=0.0 kv=0 d={d} c={causal}")
            ref_pp = ref_attention_paged_prefill(
                inp_p.q_list, inp_p.k_list, inp_p.v_list, softmax_scale=0.0, causal=causal, use_fp64=True
            )
            assert_close(
                out_pp[17:], ref_pp[17:], dtype="mxfp8", min_cos=0.985, max_rel_l2=0.18,
                msg=f"paged prefill scale=0.0 d={d} c={causal}",
            )


@pytest.mark.sm120
def test_prefill_and_paged_r2c1_huge_logit_sm120() -> None:
    """R2-C1 regression: FP8-exact huge logits (~1.3e8) for contiguous & paged prefill across D={64,128,256}."""
    from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk

    dev = torch.device("cuda:0")
    for d, q_val, k_val in ((64, 4096.0, 4096.0), (128, 4096.0, 3072.0), (256, 4096.0, 2048.0)):
        gen = torch.Generator(device="cpu").manual_seed(2950 + d)
        q_big = torch.full((1, 64, 8, d), q_val, dtype=torch.bfloat16, device=dev)
        k_big = torch.full((1, 64, 2, d), k_val, dtype=torch.bfloat16, device=dev)
        v_big = (torch.randn((1, 64, 2, d), generator=gen, dtype=torch.float32) * 1.0).to(torch.bfloat16).to(dev)
        scale = 1.0 / math.sqrt(d)

        # 1. Contiguous prefill
        qf, qsc = pf_bk.pre_quantize_q(q_big)
        kf, ksc = pf_bk.pre_quantize_k(k_big)
        vf, vsc = pf_bk.pre_quantize_v(v_big)
        out_pf = pf_bk.mxfp8_fwd(qf, qsc, kf, ksc, vf, vsc, softmax_scale=scale, causal=False)
        assert bool(torch.isfinite(out_pf.float()).all().item()), f"prefill R2-C1 non-finite d={d}"
        ref_pf = ref_attention_prefill(q_big, k_big, v_big, softmax_scale=scale, causal=False, use_fp64=True)
        assert_close(
            out_pf, ref_pf, dtype="mxfp8", min_cos=0.99, max_rel_l2=0.08,
            msg=f"prefill R2-C1 huge-logit d={d}",
        )

        # 2. Paged prefill
        qpf, qps = pp_bk.quantize_q_ragged(q_big.squeeze(0).contiguous(), 8)
        kc, kcs, vc, vcs = dec_bk.quantize_kv_to_paged(k_big, v_big, 32)
        kp = kc.reshape(2, 32, 2, d).contiguous()
        vp = vc.reshape(2, d, 2, 32).contiguous()
        qo_ind = torch.tensor([0, 64], dtype=torch.int32, device=dev)
        kv_idx = torch.arange(2, dtype=torch.int32, device=dev)
        kv_ind = torch.tensor([0, 2], dtype=torch.int32, device=dev)
        kv_last = torch.tensor([32], dtype=torch.int32, device=dev)
        out_pp = pp_bk.mxfp8_paged_prefill_fwd(
            qpf, qps, kp, kcs, vp, vcs, qo_ind, kv_idx, kv_ind, kv_last,
            softmax_scale=scale, causal=False,
        )
        assert bool(torch.isfinite(out_pp.float()).all().item()), f"paged prefill R2-C1 non-finite d={d}"
        ref_pp = ref_attention_paged_prefill(
            [q_big.squeeze(0)], [k_big.squeeze(0)], [v_big.squeeze(0)],
            softmax_scale=scale, causal=False, use_fp64=True,
        )
        assert_close(
            out_pp, ref_pp, dtype="mxfp8", min_cos=0.99, max_rel_l2=0.08,
            msg=f"paged prefill R2-C1 huge-logit d={d}",
        )


@pytest.mark.sm120
def test_prefill_direct_cudagraph_and_mutation_sm120() -> None:
    """Capture mxfp8_fwd + PrefillPagedPlan.run on VERY FIRST call in subprocess, then mutate buffers & replay."""
    code = """
import math, sys, torch
from fish_scales_ops.attention.backends import (
    sm120_mxfp8 as pf_bk,
    sm120_mxfp8_decode as dec_bk,
    sm120_mxfp8_paged_prefill as pp_bk,
)
assert 'cutlass' not in sys.modules
dev = torch.device('cuda:0')
B, S, H_q, H_kv, D, ps = 2, 128, 8, 2, 128, 32
scale = 1.0 / math.sqrt(D)
q = torch.randn(B, S, H_q, D, dtype=torch.bfloat16, device=dev) * 0.5
k = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device=dev) * 0.5
v = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device=dev) * 0.5
qf, qsc = pf_bk.pre_quantize_q(q)
kf, ksc = pf_bk.pre_quantize_k(k)
vf, vsc = pf_bk.pre_quantize_v(v)

Kc, kcs, Vc, vcs = dec_bk.quantize_kv_to_paged(k, v, ps)
n_p = S // ps
kp = Kc.reshape(B * n_p, ps, H_kv, D).contiguous()
vp = Vc.reshape(B * n_p, D, H_kv, ps).contiguous()
qo_ind = torch.tensor([0, S, 2 * S], dtype=torch.int32, device=dev)
kv_idx = torch.arange(B * n_p, dtype=torch.int32, device=dev)
kv_ind = torch.tensor([0, n_p, 2 * n_p], dtype=torch.int32, device=dev)
kv_last = torch.tensor([ps, ps], dtype=torch.int32, device=dev)
qpf, qps = pp_bk.quantize_q_ragged(q.reshape(B * S, H_q, D).contiguous(), H_q)
plan = pp_bk.plan_paged_prefill(qo_indptr_cpu=qo_ind.cpu(), num_q_heads=H_q, device=dev)

o_pf = torch.empty(B, S, H_q, D, dtype=torch.bfloat16, device=dev)
o_pp = torch.empty(B * S, H_q, D, dtype=torch.bfloat16, device=dev)
cg = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(device=dev)
s.wait_stream(torch.cuda.current_stream(dev))
with torch.cuda.stream(s):
    with torch.cuda.graph(cg, stream=s):
        pf_bk.mxfp8_fwd(qf, qsc, kf, ksc, vf, vsc, softmax_scale=scale, causal=True, out=o_pf)
        plan.run(qpf, qps, kp, kcs, vp, vcs, qo_ind, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True, out=o_pp)
torch.cuda.current_stream(dev).wait_stream(s)

cg.replay()
torch.cuda.synchronize()
assert 'cutlass' not in sys.modules
assert torch.equal(o_pf, pf_bk.mxfp8_fwd(qf, qsc, kf, ksc, vf, vsc, softmax_scale=scale, causal=True))
assert torch.equal(o_pp, plan.run(qpf, qps, kp, kcs, vp, vcs, qo_ind, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True))

# Mutate inputs in-place and replay.
q2 = torch.randn_like(q) * 2.0
qf2, qsc2 = pf_bk.pre_quantize_q(q2)
qpf2, qps2 = pp_bk.quantize_q_ragged(q2.reshape(B * S, H_q, D).contiguous(), H_q)
qf.copy_(qf2)
qsc.copy_(qsc2)
qpf.copy_(qpf2)
qps.copy_(qps2)
cg.replay()
torch.cuda.synchronize()
assert torch.equal(o_pf, pf_bk.mxfp8_fwd(qf, qsc, kf, ksc, vf, vsc, softmax_scale=scale, causal=True))
assert torch.equal(o_pp, plan.run(qpf, qps, kp, kcs, vp, vcs, qo_ind, kv_idx, kv_ind, kv_last, softmax_scale=scale, causal=True))
print('DIRECT_PREFILL_CUDAGRAPH_OK')
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'python'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Child failed:\n{proc.stdout}\n{proc.stderr}"
    assert "DIRECT_PREFILL_CUDAGRAPH_OK" in proc.stdout


@pytest.mark.sm90
@pytest.mark.sm100
def test_prefill_non_sm120_refusal_and_flash_attn_fwd() -> None:
    """Verify non-SM120 raises NotImplementedError for MXFP8 prefill while flash_attn_fwd works cleanly."""
    dev = torch.device("cuda:0")
    q = torch.randn((2, 64, 8, 128), dtype=torch.bfloat16, device=dev)
    k = torch.randn((2, 64, 2, 128), dtype=torch.bfloat16, device=dev)
    v = torch.randn((2, 64, 2, 128), dtype=torch.bfloat16, device=dev)

    out, disp = fso.attention.flash_attn_fwd(q, k, v, causal=True, window_left=16, return_dispatch=True)
    assert disp.backend == "torch_sdpa" and out.shape == q.shape and bool(torch.isfinite(out).all().item())

    qf = torch.zeros((2, 64, 8, 128), dtype=torch.float8_e4m3fn, device=dev)
    qs = torch.full((2, 4, 8, 4), 127, dtype=torch.uint8, device=dev)
    vf = torch.zeros((2, 128, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
    vs = torch.full((2, 2, 1, 2), 127, dtype=torch.uint8, device=dev)
    with pytest.raises(NotImplementedError):
        fso.attention.mxfp8_fwd(qf, qs, qf[:, :, :2], qs[:, :1, :2], vf, vs, causal=True)
    with pytest.raises(NotImplementedError):
        fso.attention.PrefillPagedPlan(qo_indptr_cpu=torch.tensor([0, 64], dtype=torch.int32), num_q_heads=8, device=dev)


def _ref030_prefill_case(fso_030, payload):
    from fish_scales_ops.attention.backends import (
        sm120_mxfp8 as pf030,
        sm120_mxfp8_paged_prefill as pp030,
    )

    dev = torch.device("cuda:0")
    out = {}
    for key, c in payload["prefill"].items():
        d = int(c["d"])
        out[key] = pf030.mxfp8_fwd(
            c["qf"].to(dev), c["qs"].to(dev), c["kf"].to(dev), c["ks"].to(dev),
            c["vf"].to(dev), c["vs"].to(dev), softmax_scale=1.0 / math.sqrt(d), causal=bool(c["causal"]),
        ).cpu()
    for key, c in payload["paged"].items():
        d = int(c["d"])
        out[key] = pp030.mxfp8_paged_prefill_fwd(
            c["q_fp8"].to(dev), c["q_scales"].to(dev),
            c["k_pool"].to(dev), c["k_cs"].to(dev),
            c["v_pool"].to(dev), c["v_cs"].to(dev),
            c["qo_indptr"].to(dev), c["kv_idx"].to(dev), c["kv_indptr"].to(dev), c["kv_last"].to(dev),
            softmax_scale=1.0 / math.sqrt(d), causal=bool(c["causal"]),
        ).cpu()
    return out


@pytest.mark.ref_030
@pytest.mark.sm120
def test_prefill_parity_030(fso_030_session: Fso030Session) -> None:
    """Compare SM120 contiguous and paged MXFP8 prefill against 0.3.0 in an isolated worker."""
    dev = torch.device("cuda:0")
    pf_specs = (
        ("pf_d32_c0", 2, 256, 256, 8, 2, 32, False),
        ("pf_d64_c1", 2, 256, 256, 16, 4, 64, True),
        ("pf_d128_c0", 2, 256, 384, 16, 4, 128, False),
        ("pf_d256_c1", 1, 256, 256, 8, 2, 256, True),
    )
    pp_specs = (
        ("pp_d64_ps64_c1", 64, 64, True, [64, 128, 64], [192, 256, 64]),
        ("pp_d128_ps32_ragged_n5", 128, 32, True, [1, 7, 17, 64, 129], [129, 135, 145, 192, 257]),
        ("pp_d256_ps32_c1", 256, 32, True, [64, 64], [128, 192]),
    )

    pf_payload, pp_payload, v2_outs = {}, {}, {}
    for key, b, sq, sk, hq, hkv, d, causal in pf_specs:
        inp = make_prefill_inputs(b, sq, sk, hq, hkv, d, device=dev, seed=1700 + d + int(causal))
        qf, qsc = pf_bk.pre_quantize_q(inp.q)
        kf, ksc = pf_bk.pre_quantize_k(inp.k)
        vf, vsc = pf_bk.pre_quantize_v(inp.v)
        v2_outs[key] = pf_bk.mxfp8_fwd(
            qf, qsc, kf, ksc, vf, vsc, softmax_scale=1.0 / math.sqrt(d), causal=causal
        ).cpu()
        pf_payload[key] = {
            "d": d, "causal": causal,
            "qf": qf.cpu(), "qs": qsc.cpu(), "kf": kf.cpu(), "ks": ksc.cpu(), "vf": vf.cpu(), "vs": vsc.cpu(),
        }

    pp_fp64 = {}
    for key, d, ps, causal, q_lens, kv_lens in pp_specs:
        inp = make_paged_prefill_inputs(q_lens, kv_lens, 8, 2, d, ps, device=dev, seed=2700 + d + sum(q_lens))
        v2_outs[key] = pp_bk.mxfp8_paged_prefill_fwd(
            inp.q_fp8, inp.q_scales, inp.k_pool, inp.k_chan_scale, inp.v_pool, inp.v_chan_scale,
            inp.qo_indptr, inp.paged_kv_indices, inp.paged_kv_indptr, inp.paged_kv_last_page_len,
            softmax_scale=1.0 / math.sqrt(d), causal=causal,
        ).cpu()
        if key.endswith("_n5"):
            pp_fp64[key] = ref_attention_paged_prefill(
                inp.q_list, inp.k_list, inp.v_list, softmax_scale=1.0 / math.sqrt(d), causal=causal, use_fp64=True
            ).cpu()
        pp_payload[key] = {
            "d": d, "causal": causal,
            "q_fp8": inp.q_fp8.cpu(), "q_scales": inp.q_scales.cpu(),
            "k_pool": inp.k_pool.cpu(), "k_cs": inp.k_chan_scale.cpu(),
            "v_pool": inp.v_pool.cpu(), "v_cs": inp.v_chan_scale.cpu(),
            "qo_indptr": inp.qo_indptr.cpu(), "kv_idx": inp.paged_kv_indices.cpu(),
            "kv_indptr": inp.paged_kv_indptr.cpu(), "kv_last": inp.paged_kv_last_page_len.cpu(),
        }

    ref_outs = fso_030_session.run(_ref030_prefill_case, {"prefill": pf_payload, "paged": pp_payload})
    for key, out_v2 in v2_outs.items():
        if key.endswith("_n5"):
            # 0.3.0 has a known q_lo % 16 != 0 scale shift on ragged batches; verify V2 matches FP64 tightly.
            assert_close(out_v2, pp_fp64[key], dtype="mxfp8", min_cos=0.99, max_rel_l2=0.14, msg=f"fp64 {key}")
            assert_close(out_v2, ref_outs[key], dtype="mxfp8", min_cos=0.99, max_rel_l2=0.14, msg=f"0.3.0 parity {key}")
        else:
            assert_close(out_v2, ref_outs[key], dtype="bf16", min_cos=0.999, max_rel_l2=0.06, msg=f"0.3.0 parity {key}")
