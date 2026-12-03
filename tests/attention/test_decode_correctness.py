"""Correctness, adversarial edges, CUDA-Graph lifecycle, and 0.3.0 parity tests for Paged Decode Attention."""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import fish_scales_ops as fso
from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk
from tests.utils.check import assert_bit_exact, assert_close
from tests.utils.inputs import make_decode_paged_inputs
from tests.utils.refs import ref_attention_decode, ref_attention_prefill
from tests.utils.subproc_030 import Fso030Session

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.sm120
def test_decode_paged_dims_pages_splits_and_tails_sm120() -> None:
    """Verify mxfp8_decode_paged_fwd across D={32,64,128,256}, page_size={32..256}, split-K, and 0x7F tail NaN."""
    dev = torch.device("cuda:0")
    cases = (
        (32, 32, 2, 8, 2, [256, 127], 1, False, False),
        (32, 128, 2, 8, 2, [512, 33], 4, False, False),
        (64, 64, 2, 16, 4, [512, 193], 1, False, False),
        (64, 256, 2, 16, 4, [512, 0], 7, False, True),
        (128, 32, 4, 16, 2, [256, 1, 33, 0], 7, False, True),
        (128, 64, 2, 32, 8, [512, 384], 4, False, False),
        (128, 128, 2, 8, 8, [512, 256], 2, False, False),
        (128, 256, 2, 16, 4, [512, 64], 16, False, False),
        (256, 32, 3, 16, 2, [0, 33, 129], 7, False, True),
        (256, 64, 2, 8, 2, [512, 200], 4, False, False),
    )
    for idx, (d, ps, b, hq, hkv, sls, splits, poison, ood) in enumerate(cases):
        inp = make_decode_paged_inputs(
            b, hq, hkv, d, ps, sls,
            device=dev,
            seed=3100 + idx * 17,
            shuffle_pages=True,
            poison_tail_nan=poison,
            ood=ood,
        )
        scale = 1.0 / math.sqrt(d)
        out = dec_bk.mxfp8_decode_paged_fwd(
            inp.q_fp8, inp.q_scales,
            inp.k_pool, inp.k_chan_scale,
            inp.v_pool, inp.v_chan_scale,
            inp.block_table, inp.seq_lens,
            softmax_scale=scale,
            kv_split_k=splits,
        )
        assert out.shape == (b, hq, d) and out.dtype == torch.bfloat16
        assert bool(torch.isfinite(out).all().item()), f"Non-finite decode output at d={d}, ps={ps}, sp={splits}"

        for bi, sl in enumerate(sls):
            if sl == 0:
                assert_bit_exact(out[bi], torch.zeros_like(out[bi]), msg=f"seq_len=0 not exact zero d={d}")

        nz = [bi for bi, sl in enumerate(sls) if sl > 0]
        if nz:
            ref64 = ref_attention_decode(
                inp.q_bf16, inp.k_bf16, inp.v_bf16, sls, softmax_scale=scale, use_fp64=True
            )
            assert_close(
                out[nz], ref64[nz], dtype="mxfp8", min_cos=0.985, max_rel_l2=0.18,
                msg=f"decode fp64 ref d={d} ps={ps} sp={splits}",
            )


@pytest.mark.sm120
def test_decode_gqa_gt_16_sm120() -> None:
    """Verify V2-only large GQA ratios (gqa=32 and odd gqa=33 <= 64) against FP64 & SDPA refs."""
    dev = torch.device("cuda:0")
    for b, hkv, gqa, d, ps, sls, sp, ood in (
        (2, 1, 32, 128, 64, [256, 100], 1, False),
        (2, 1, 32, 128, 64, [256, 100], 4, True),
        (1, 2, 33, 256, 32, [259], 7, True),
    ):
        hq = hkv * gqa
        inp = make_decode_paged_inputs(
            b, hq, hkv, d, ps, sls,
            device=dev,
            seed=3500 + gqa * 13 + d + sp,
            poison_tail_nan=False,
            ood=ood,
        )
        scale = 1.0 / math.sqrt(d)
        out = dec_bk.mxfp8_decode_paged_fwd(
            inp.q_fp8, inp.q_scales,
            inp.k_pool, inp.k_chan_scale,
            inp.v_pool, inp.v_chan_scale,
            inp.block_table, inp.seq_lens,
            softmax_scale=scale,
            kv_split_k=sp,
        )
        ref64 = ref_attention_decode(inp.q_bf16, inp.k_bf16, inp.v_bf16, sls, softmax_scale=scale, use_fp64=True)
        assert_close(out, ref64, dtype="mxfp8", min_cos=0.985, max_rel_l2=0.18, msg=f"gqa={gqa} d={d} sp={sp}")


@pytest.mark.sm120
def test_decode_unaligned_qscales_and_scale0_sm120() -> None:
    """Verify byte-unaligned q_scales (data_ptr%4==1) and REAL softmax_scale=0.0 across D={32,64,128,256}."""
    dev = torch.device("cuda:0")
    for d in (32, 64, 128, 256):
        inp = make_decode_paged_inputs(
            2, 16, 2, d, 32, [65, 130], device=dev, seed=3700 + d, poison_tail_nan=False, ood=True
        )
        # Unaligned byte offset (data_ptr % 4 == 1).
        raw = torch.empty(inp.q_scales.numel() + 4, dtype=torch.uint8, device=dev)
        qs_unaligned = raw[1 : 1 + inp.q_scales.numel()].view(inp.q_scales.shape)
        qs_unaligned.copy_(inp.q_scales)
        assert (qs_unaligned.data_ptr() % 4) != 0

        for sp in (1, 4):
            o_al = dec_bk.mxfp8_decode_paged_fwd(
                inp.q_fp8, inp.q_scales, inp.k_pool, inp.k_chan_scale, inp.v_pool, inp.v_chan_scale,
                inp.block_table, inp.seq_lens, softmax_scale=1.0 / math.sqrt(d), kv_split_k=sp,
            )
            o_un = dec_bk.mxfp8_decode_paged_fwd(
                inp.q_fp8, qs_unaligned, inp.k_pool, inp.k_chan_scale, inp.v_pool, inp.v_chan_scale,
                inp.block_table, inp.seq_lens, softmax_scale=1.0 / math.sqrt(d), kv_split_k=sp,
            )
            if sp == 1:
                assert_bit_exact(o_un, o_al, msg=f"unaligned q_scales split=1 d={d}")
            else:
                assert_close(o_un, o_al, dtype="bf16", min_cos=0.9999, msg=f"unaligned q_scales split=4 d={d}")

            # REAL softmax_scale=0.0 must remain strictly finite and match uniform mean of V.
            o_s0 = dec_bk.mxfp8_decode_paged_fwd(
                inp.q_fp8, inp.q_scales, inp.k_pool, inp.k_chan_scale, inp.v_pool, inp.v_chan_scale,
                inp.block_table, inp.seq_lens, softmax_scale=0.0, kv_split_k=sp,
            )
            assert bool(torch.isfinite(o_s0.float()).all().item()), f"decode scale=0.0 non-finite d={d} sp={sp}"
            ref_s0 = ref_attention_decode(
                inp.q_bf16, inp.k_bf16, inp.v_bf16, [65, 130], softmax_scale=0.0, use_fp64=True
            )
            assert_close(o_s0, ref_s0, dtype="mxfp8", min_cos=0.985, max_rel_l2=0.16, msg=f"scale=0.0 d={d} sp={sp}")

        # Split-K silent-drop regression: seq_len=1, sp=4, softmax_scale=0.0 MUST NOT erase valid token to zero.
        inp1 = make_decode_paged_inputs(
            1, 16, 2, d, 32, [1], device=dev, seed=3750 + d, poison_tail_nan=False, ood=False
        )
        o_seq1 = dec_bk.mxfp8_decode_paged_fwd(
            inp1.q_fp8, inp1.q_scales, inp1.k_pool, inp1.k_chan_scale, inp1.v_pool, inp1.v_chan_scale,
            inp1.block_table, inp1.seq_lens, softmax_scale=0.0, kv_split_k=4,
        )
        assert bool(torch.isfinite(o_seq1.float()).all().item()), f"decode scale=0.0 seq=1 sp=4 non-finite d={d}"
        assert not bool((o_seq1 == 0).all().item()), f"decode scale=0.0 seq=1 sp=4 silent all-zero drop d={d}"
        ref_seq1 = ref_attention_decode(
            inp1.q_bf16, inp1.k_bf16, inp1.v_bf16, [1], softmax_scale=0.0, use_fp64=True
        )
        assert_close(o_seq1, ref_seq1, dtype="mxfp8", min_cos=0.99, max_rel_l2=0.14, msg=f"scale=0.0 seq=1 sp=4 d={d}")


@pytest.mark.sm120
def test_decode_0x7f_vtail_poison_sm120() -> None:
    """Regression test: 0x7F (FP8 NaN) in unused paged KV-cache V tail slots at normal softmax_scale=1/sqrt(D)."""
    dev = torch.device("cuda:0")
    for d in (32, 64, 128, 256):
        inp = make_decode_paged_inputs(
            2, 16, 2, d, 32, [65, 0], device=dev, seed=3800 + d, shuffle_pages=True, poison_tail_nan=True, ood=False
        )
        scale = 1.0 / math.sqrt(d)
        ref64 = ref_attention_decode(
            inp.q_bf16, inp.k_bf16, inp.v_bf16, [65, 0], softmax_scale=scale, use_fp64=True
        )
        for sp in (1, 4):
            out = dec_bk.mxfp8_decode_paged_fwd(
                inp.q_fp8, inp.q_scales, inp.k_pool, inp.k_chan_scale, inp.v_pool, inp.v_chan_scale,
                inp.block_table, inp.seq_lens, softmax_scale=scale, kv_split_k=sp,
            )
            assert bool(torch.isfinite(out.float()).all().item()), (
                f"decode 0x7F V-tail poison produced NaN/Inf d={d} sp={sp}"
            )
            assert_bit_exact(out[1], torch.zeros_like(out[1]), msg=f"0x7F V-tail seq_len=0 not zero d={d} sp={sp}")
            assert_close(
                out[0:1], ref64[0:1], dtype="mxfp8", min_cos=0.985, max_rel_l2=0.16,
                msg=f"decode 0x7F V-tail poison d={d} sp={sp}",
            )


@pytest.mark.sm120
def test_decode_r2c1_huge_logit_sm120() -> None:
    """R2-C1 regression: FP8-exact huge logits (~1.3e8) must not suffer 99.3% FP32 m_bias cancellation collapse."""
    dev = torch.device("cuda:0")
    for d, q_val, k_val in ((64, 4096.0, 4096.0), (128, 4096.0, 3072.0), (256, 4096.0, 2048.0)):
        gen = torch.Generator(device="cpu").manual_seed(3900 + d)
        q_big = torch.full((1, 8, d), q_val, dtype=torch.bfloat16, device=dev)
        k_big = torch.full((1, 64, 2, d), k_val, dtype=torch.bfloat16, device=dev)
        v_big = (torch.randn((1, 64, 2, d), generator=gen, dtype=torch.float32) * 1.0).to(torch.bfloat16).to(dev)
        scale = 1.0 / math.sqrt(d)

        qf, qs = dec_bk.quantize_q_grouped(q_big, 2)
        kc, kcs, vc, vcs = dec_bk.quantize_kv_to_paged(k_big, v_big, 32)
        kp = kc.reshape(2, 32, 2, d).contiguous()
        vp = vc.reshape(2, d, 2, 32).contiguous()
        bt = torch.arange(2, dtype=torch.int32, device=dev).unsqueeze(0)
        sl = torch.tensor([64], dtype=torch.int32, device=dev)
        ref64 = ref_attention_decode(q_big, k_big, v_big, [64], softmax_scale=scale, use_fp64=True)

        for sp in (1, 4):
            out = dec_bk.mxfp8_decode_paged_fwd(
                qf, qs, kp, kcs, vp, vcs, bt, sl, softmax_scale=scale, kv_split_k=sp
            )
            assert bool(torch.isfinite(out.float()).all().item()), f"decode R2-C1 non-finite d={d} sp={sp}"
            assert_close(
                out, ref64, dtype="mxfp8", min_cos=0.99, max_rel_l2=0.08,
                msg=f"decode R2-C1 huge-logit d={d} sp={sp}",
            )


@pytest.mark.sm120
def test_decode_plan_lifecycle_and_direct_cudagraph_sm120() -> None:
    """Verify DecodePagedPlan self-resetting sync counter, graph mutation replay, and first-call capture."""
    dev = torch.device("cuda:0")
    b, hq, hkv, d, ps = 4, 16, 2, 256, 32
    inp1 = make_decode_paged_inputs(b, hq, hkv, d, ps, [256, 33, 0, 129], device=dev, seed=4001, poison_tail_nan=False)
    inp2 = make_decode_paged_inputs(b, hq, hkv, d, ps, [129, 0, 256, 65], device=dev, seed=4002, poison_tail_nan=False, ood=True)
    scale = 1.0 / math.sqrt(d)

    for sp in (1, 7):
        plan = dec_bk.plan_decode_paged(
            B=b, H_q=hq, H_kv=hkv, D=d, max_blocks=inp1.block_table.size(1), kv_split_k=sp, device=dev
        )
        o_e1 = plan.run(
            inp1.q_fp8, inp1.q_scales, inp1.k_pool, inp1.k_chan_scale, inp1.v_pool, inp1.v_chan_scale,
            inp1.block_table, inp1.seq_lens, softmax_scale=scale,
        )
        assert int(plan._sync_counter.abs().sum().item()) == 0
        o_e2 = plan.run(
            inp2.q_fp8, inp2.q_scales, inp2.k_pool, inp2.k_chan_scale, inp2.v_pool, inp2.v_chan_scale,
            inp2.block_table, inp2.seq_lens, softmax_scale=scale,
        )
        assert int(plan._sync_counter.abs().sum().item()) == 0

        q_buf = inp1.q_fp8.clone()
        qs_buf = inp1.q_scales.clone()
        k_buf = inp1.k_pool.clone()
        kc_buf = inp1.k_chan_scale.clone()
        v_buf = inp1.v_pool.clone()
        vc_buf = inp1.v_chan_scale.clone()
        bt_buf = inp1.block_table.clone()
        sl_buf = inp1.seq_lens.clone()
        o_cap = torch.empty((b, hq, d), dtype=torch.bfloat16, device=dev)

        cg = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            with torch.cuda.graph(cg, stream=s):
                plan.run(
                    q_buf, qs_buf, k_buf, kc_buf, v_buf, vc_buf, bt_buf, sl_buf,
                    softmax_scale=scale, out=o_cap,
                )
        torch.cuda.current_stream(dev).wait_stream(s)

        cg.replay()
        torch.cuda.synchronize()
        assert int(plan._sync_counter.abs().sum().item()) == 0
        assert_close(o_cap, o_e1, dtype="bf16", min_cos=0.9999, msg=f"decode replay1 sp={sp}")

        q_buf.copy_(inp2.q_fp8)
        qs_buf.copy_(inp2.q_scales)
        k_buf.copy_(inp2.k_pool)
        kc_buf.copy_(inp2.k_chan_scale)
        v_buf.copy_(inp2.v_pool)
        vc_buf.copy_(inp2.v_chan_scale)
        bt_buf.copy_(inp2.block_table)
        sl_buf.copy_(inp2.seq_lens)
        cg.replay()
        torch.cuda.synchronize()
        assert int(plan._sync_counter.abs().sum().item()) == 0
        assert_close(o_cap, o_e2, dtype="bf16", min_cos=0.9999, msg=f"decode replay2 mutation sp={sp}")

        o_post = plan.run(
            inp1.q_fp8, inp1.q_scales, inp1.k_pool, inp1.k_chan_scale, inp1.v_pool, inp1.v_chan_scale,
            inp1.block_table, inp1.seq_lens, softmax_scale=scale,
        )
        assert_close(o_post, o_e1, dtype="bf16", min_cos=0.9999, msg=f"decode post-capture eager sp={sp}")

    # Direct first-call CUDA Graph capture in an isolated child process.
    code = """
import math, sys, torch
from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk
assert 'cutlass' not in sys.modules
dev = torch.device('cuda:0')
B, H_q, H_kv, D, ps, S = 2, 16, 4, 128, 32, 128
q = torch.randn(B, H_q, D, dtype=torch.bfloat16, device=dev) * 0.5
k = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device=dev) * 0.5
v = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device=dev) * 0.5
qf, qs = dec_bk.quantize_q_grouped(q, H_kv)
Kc, kc, Vc, vc = dec_bk.quantize_kv_to_paged(k, v, ps)
np_ = S // ps
kp = Kc.reshape(B * np_, ps, H_kv, D).contiguous()
vp = Vc.reshape(B * np_, D, H_kv, ps).contiguous()
bt = torch.arange(B * np_, dtype=torch.int32, device=dev).reshape(B, np_).contiguous()
sl = torch.tensor([S, 65], dtype=torch.int32, device=dev)
plan = dec_bk.plan_decode_paged(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=np_, kv_split_k=4, device=dev)
out_cap = torch.empty(B, H_q, D, dtype=torch.bfloat16, device=dev)
cg = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(device=dev)
s.wait_stream(torch.cuda.current_stream(dev))
with torch.cuda.stream(s):
    with torch.cuda.graph(cg, stream=s):
        plan.run(qf, qs, kp, kc, vp, vc, bt, sl, softmax_scale=1.0 / math.sqrt(D), out=out_cap)
torch.cuda.current_stream(dev).wait_stream(s)
cg.replay()
torch.cuda.synchronize()
assert 'cutlass' not in sys.modules
ref = plan.run(qf, qs, kp, kc, vp, vc, bt, sl, softmax_scale=1.0 / math.sqrt(D))
cos = torch.nn.functional.cosine_similarity(out_cap.float().flatten(), ref.float().flatten(), dim=0).item()
assert cos > 0.9999, f'cos={cos}'
print('DIRECT_DECODE_CUDAGRAPH_OK')
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'python'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Child failed:\n{proc.stdout}\n{proc.stderr}"
    assert "DIRECT_DECODE_CUDAGRAPH_OK" in proc.stdout


@pytest.mark.sm90
@pytest.mark.sm100
def test_decode_non_sm120_refusal_and_sdpa_fallback() -> None:
    """Verify non-SM120 refuses MXFP8 decode cleanly while flash_attn_fwd succeeds on every arch."""
    dev = torch.device("cuda:0")
    q = torch.randn((2, 32, 8, 128), dtype=torch.bfloat16, device=dev)
    k = torch.randn((2, 32, 2, 128), dtype=torch.bfloat16, device=dev)
    v = torch.randn((2, 32, 2, 128), dtype=torch.bfloat16, device=dev)
    out, disp = fso.attention.flash_attn_fwd(q, k, v, causal=True, return_dispatch=True)
    assert disp.backend == "torch_sdpa"
    ref = ref_attention_prefill(q, k, v, causal=True)
    assert_close(out, ref, dtype="bf16", rtol=1e-2, atol=2e-2, msg="SDPA fallback on non-SM120")

    with pytest.raises(NotImplementedError):
        fso.attention.DecodePagedPlan(B=1, H_q=8, H_kv=2, D=128, max_blocks=1, device=dev)
    q_dummy = torch.zeros((1, 8, 128), dtype=torch.float8_e4m3fn, device=dev)
    qs_dummy = torch.full((1, 2, 4), 127, dtype=torch.uint8, device=dev)
    kp_dummy = torch.zeros((1, 32, 2, 128), dtype=torch.float8_e4m3fn, device=dev)
    kc_dummy = torch.full((2, 4), 127, dtype=torch.uint8, device=dev)
    vp_dummy = torch.zeros((1, 128, 2, 32), dtype=torch.float8_e4m3fn, device=dev)
    vc_dummy = torch.ones((2, 128), dtype=torch.float32, device=dev)
    bt_dummy = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    sl_dummy = torch.ones((1,), dtype=torch.int32, device=dev)
    with pytest.raises(NotImplementedError):
        fso.attention.mxfp8_decode_paged_fwd(
            q_dummy, qs_dummy, kp_dummy, kc_dummy, vp_dummy, vc_dummy, bt_dummy, sl_dummy
        )


def _ref030_decode_case(fso_030, payload):
    from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec030

    dev = torch.device("cuda:0")
    out = {}
    for key, case in payload["cases"].items():
        d = int(case["d"])
        res = dec030.mxfp8_decode_paged_fwd(
            case["q_fp8"].to(dev),
            case["q_scales"].to(dev),
            case["k_pool"].to(dev),
            case["k_cs"].to(dev),
            case["v_pool"].to(dev),
            case["v_cs"].to(dev),
            case["bt"].to(dev),
            case["sl"].to(dev),
            softmax_scale=1.0 / math.sqrt(d),
            kv_split_k=int(case["splits"]),
        )
        out[key] = res.cpu()
    return out


@pytest.mark.ref_030
@pytest.mark.sm120
def test_decode_parity_030(fso_030_session: Fso030Session) -> None:
    """Compare SM120 paged decode across D={32,64,128,256}, splits, and seq_len=0 against 0.3.0."""
    dev = torch.device("cuda:0")
    specs = (
        ("d32_ps32_s1", 32, 32, 2, 8, 2, [256, 127], 1),
        ("d64_ps64_s4", 64, 64, 2, 16, 4, [512, 0], 4),
        ("d128_ps64_s4", 128, 64, 2, 32, 8, [512, 384], 4),
        ("d128_ps256_s16", 128, 256, 2, 16, 4, [512, 64], 16),
        ("d256_ps32_s4", 256, 32, 2, 8, 2, [256, 100], 4),
    )
    payload_cases = {}
    v2_outs = {}
    for key, d, ps, b, hq, hkv, sls, sp in specs:
        inp = make_decode_paged_inputs(b, hq, hkv, d, ps, sls, device=dev, seed=4400 + d + sp)
        v2_outs[key] = dec_bk.mxfp8_decode_paged_fwd(
            inp.q_fp8, inp.q_scales, inp.k_pool, inp.k_chan_scale, inp.v_pool, inp.v_chan_scale,
            inp.block_table, inp.seq_lens, softmax_scale=1.0 / math.sqrt(d), kv_split_k=sp,
        ).cpu()
        payload_cases[key] = {
            "d": d,
            "splits": sp,
            "q_fp8": inp.q_fp8.cpu(),
            "q_scales": inp.q_scales.cpu(),
            "k_pool": inp.k_pool.cpu(),
            "k_cs": inp.k_chan_scale.cpu(),
            "v_pool": inp.v_pool.cpu(),
            "v_cs": inp.v_chan_scale.cpu(),
            "bt": inp.block_table.cpu(),
            "sl": inp.seq_lens.cpu(),
        }

    ref_outs = fso_030_session.run(_ref030_decode_case, {"cases": payload_cases})
    for key, out_v2 in v2_outs.items():
        assert_close(out_v2, ref_outs[key], dtype="bf16", min_cos=0.999, max_rel_l2=0.04, msg=f"0.3.0 parity {key}")
