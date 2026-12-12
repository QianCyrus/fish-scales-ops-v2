"""Adversarial KDA & CUDA-Graph tests for SM120 Dynamic KV Split-K Paged Decode (Step 1 + Step 2)."""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk
from tests.utils.check import assert_bit_exact, assert_close

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _fp64_decode_ref_from_paged(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_pool: torch.Tensor,
    k_cs: torch.Tensor,
    v_pool: torch.Tensor,
    v_cs: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Pure-FP64 reference directly dequantizing the live paged MXFP8 inputs."""
    B, H_q, D = q_fp8.shape
    _, page_size, H_kv, _ = k_pool.shape
    gqa = H_q // H_kv
    out = torch.zeros((B, H_q, D), dtype=torch.float64, device=q_fp8.device)

    qs_f64 = torch.exp2(q_scales.to(torch.float64) - 127.0)  # [B, H_kv, D/32]
    q_f64 = (
        q_fp8.to(torch.float64).reshape(B, H_kv, gqa, D // 32, 32)
        * qs_f64.unsqueeze(2).unsqueeze(-1)
    ).reshape(B, H_kv, gqa, D)
    kcs_f64 = torch.exp2(k_cs.to(torch.float64) - 127.0)  # [H_kv, D/32]
    vcs_f64 = v_cs.to(torch.float64)  # [H_kv, D]

    sl_list = seq_lens.detach().cpu().tolist()
    for b, sl in enumerate(sl_list):
        if sl <= 0:
            continue
        n_pages = (sl + page_size - 1) // page_size
        pages = block_table[b, :n_pages].to(torch.int64)
        k_raw = k_pool[pages].reshape(n_pages * page_size, H_kv, D)[:sl].to(torch.float64)
        k_deq = (
            k_raw.reshape(sl, H_kv, D // 32, 32) * kcs_f64.unsqueeze(0).unsqueeze(-1)
        ).reshape(sl, H_kv, D)
        v_raw = (
            v_pool[pages].permute(0, 3, 2, 1).reshape(n_pages * page_size, H_kv, D)[:sl].to(torch.float64)
        )
        v_deq = v_raw * vcs_f64.unsqueeze(0)
        logits = torch.einsum("hgd,shd->hgs", q_f64[b], k_deq) * float(softmax_scale)
        logits = logits - logits.max(dim=-1, keepdim=True).values
        probs = torch.softmax(logits, dim=-1)
        out[b] = torch.einsum("hgs,shd->hgd", probs, v_deq).reshape(H_q, D)
    return out


def _poison_plan_buffers(plan: dec_bk.DecodeDynamicSplitPlan) -> None:
    """Fill partial scratch buffers with NaN before replay."""
    plan._m_partial.fill_(float("nan"))
    plan._l_partial.fill_(float("nan"))
    plan._o_partial.fill_(float("nan"))


def _build_skewed_paged(
    B: int,
    H_q: int,
    H_kv: int,
    D: int,
    page_size: int,
    seq_lens: list[int],
    max_blocks: int,
    device: torch.device,
    *,
    seed: int = 7000,
    poison_tail_nan: bool = True,
):
    """Memory-efficient paged MXFP8 generator supporting 32K+ skewed batches."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_pages_per_req = [(sl + page_size - 1) // page_size if sl > 0 else 0 for sl in seq_lens]
    total_pages = max(1, sum(n_pages_per_req))

    q_fp8 = (torch.randn((B, H_q, D), generator=gen) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn).to(device)
    q_scales = torch.randint(124, 130, (B, H_kv, D // 32), generator=gen, dtype=torch.int32).to(torch.uint8).to(device)
    k_pool = (torch.randn((total_pages, page_size, H_kv, D), generator=gen) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn).to(device)
    v_pool = (torch.randn((total_pages, D, H_kv, page_size), generator=gen) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn).to(device)
    k_cs = torch.randint(124, 130, (H_kv, D // 32), generator=gen, dtype=torch.int32).to(torch.uint8).to(device)
    v_cs = (torch.rand((H_kv, D), generator=gen, dtype=torch.float32) * 0.5 + 0.5).to(device)

    perm = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
    bt = torch.zeros((B, max_blocks), dtype=torch.int32)
    cur = 0
    for b, np_b in enumerate(n_pages_per_req):
        if np_b > 0:
            assert np_b <= max_blocks
            bt[b, :np_b] = perm[cur : cur + np_b]
            cur += np_b
    bt = bt.to(device)
    sl_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)

    if poison_tail_nan:
        for b, sl in enumerate(seq_lens):
            if sl > 0 and (sl % page_size) != 0:
                last_blk = (sl - 1) // page_size
                tail_start = sl % page_size
                last_pg = int(bt[b, last_blk].item())
                v_pool.view(torch.uint8)[last_pg, :, :, tail_start:] = 0x7F
    return q_fp8, q_scales, k_pool, k_cs, v_pool, v_cs, bt, sl_t


@pytest.mark.sm120
def test_gpu_planner_bit_exact_with_cpu_reference() -> None:
    """Verify GPU mxfp8_decode_plan_splits_sm120 matches CPU reference bit-for-bit."""
    dev = torch.device("cuda:0")
    zipf32 = [max(64, min(32768, int(round(32768 / ((i + 1) ** 1.35))))) for i in range(32)]
    cases = (
        (1, 16, 2, 128, [0]),
        (1, 16, 2, 128, [1]),
        (1, 16, 2, 128, [31]),
        (1, 16, 2, 128, [32]),
        (1, 16, 2, 128, [33]),
        (1, 16, 2, 128, [128]),
        (1, 16, 2, 128, [32768]),
        (8, 16, 2, 32, [0, 1, 31, 32, 33, 128, 4096, 32768]),
        (8, 16, 2, 64, [0, 1, 31, 32, 33, 128, 4096, 32768]),
        (8, 16, 2, 128, [128] * 7 + [32768]),
        (8, 16, 2, 256, [32768] + [128] * 7),
        (16, 16, 2, 128, [256] * 14 + [16384] * 2),
        (32, 16, 2, 128, zipf32),
        (16, 32, 4, 128, [0] * 12 + [8192] * 4),
        (4, 64, 2, 128, [128] * 3 + [16384]),
        (2, 66, 2, 128, [33, 8192]),
        (8, 16, 2, 128, [0] * 8),
    )
    for B, H_q, H_kv, D, sls in cases:
        mb = max(1, (max(sls) + 31) // 32)
        plan = dec_bk.plan_decode_dynamic_split(
            B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=mb, page_size=32, device=dev,
        )
        plan._work_table.fill_(-1)
        plan._plan_header.fill_(-1)
        sl_t = torch.tensor(sls, dtype=torch.int32, device=dev)
        plan.replan(sl_t)
        torch.cuda.synchronize()

        hdr = plan._plan_header.cpu().tolist()
        ref = dec_bk.compute_dynamic_split_plan_cpu(
            sls, H_q=H_q, H_kv=H_kv, D=D, num_sms=plan._sm_count, max_ctas=plan.max_ctas,
        )
        assert hdr == [ref["total_ctas"], ref["partial_stride"], ref["best_chunk"], ref["total_split_slots"]], (
            f"Header mismatch B={B} H={H_q}/{H_kv} D={D}: gpu={hdr} ref={ref}"
        )
        wt_gpu = [
            (int(r[0]) & 0xFFFFFFFF, int(r[1]) & 0xFFFFFFFF, int(r[2]) & 0xFFFFFFFF, int(r[3]) & 0xFFFFFFFF)
            for r in plan._work_table[: hdr[0]].cpu().tolist()
        ]
        assert wt_gpu == ref["work_table"], f"Work-table mismatch B={B} H={H_q}/{H_kv} D={D}"


@pytest.mark.sm120
def test_dynamic_splitk_fp64_parity_homogeneous_skewed_and_edges() -> None:
    """Pure-FP64 parity for Step 1 and Step 2 across D={32,64,128,256}, 7x128+1x32K, GQA=32, padded 0, odd lens, NaN poison, scale=0."""
    dev = torch.device("cuda:0")
    zipf16 = [max(33, min(16384, int(round(16384 / ((i + 1) ** 1.35))))) for i in range(16)]
    cases = (
        ("hom_d32", 4, 16, 2, 32, 32, [256, 256, 256, 256], 8),
        ("hom_d64", 4, 16, 4, 64, 64, [512, 512, 512, 512], 8),
        ("hom_d128", 4, 32, 8, 128, 32, [1024, 1024, 1024, 1024], 32),
        ("hom_d256", 2, 16, 2, 256, 64, [2048, 2048], 32),
        ("skew_7x128_1x32k_d128", 8, 16, 2, 128, 32, [128] * 7 + [32768], 1024),
        ("skew_7x128_1x32k_d256", 8, 16, 2, 256, 32, [128] * 7 + [32768], 1024),
        ("skew_14x256_2x16k_d128", 16, 16, 2, 128, 32, [256] * 14 + [16384] * 2, 512),
        ("skew_zipf16_d128", 16, 16, 2, 128, 32, zipf16, 512),
        ("padded_12x0_4x8k", 16, 32, 4, 128, 32, [0] * 12 + [8192] * 4, 256),
        ("gqa32_skew", 4, 64, 2, 128, 32, [128, 0, 33, 16384], 512),
        ("odd_boundaries", 12, 16, 2, 128, 32, [0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 224, 257], 16),
        ("all_zero", 8, 16, 2, 128, 32, [0] * 8, 16),
    )
    for idx, (name, B, H_q, H_kv, D, ps, sls, mb) in enumerate(cases):
        q_fp8, q_scales, k_pool, k_cs, v_pool, v_cs, bt, sl = _build_skewed_paged(
            B, H_q, H_kv, D, ps, sls, mb, dev, seed=7100 + idx * 31, poison_tail_nan=True,
        )
        scale = 1.0 / math.sqrt(D)
        ref64 = _fp64_decode_ref_from_paged(q_fp8, q_scales, k_pool, k_cs, v_pool, v_cs, bt, sl, scale)
        snaps = [t.clone() for t in (q_fp8, q_scales, k_pool, k_cs, v_pool, v_cs, bt, sl)]

        # Step 1 (DecodePagedPlan) with NaN-poisoned outputs & partial buffers
        p1 = dec_bk.plan_decode_paged(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=mb, device=dev)
        if p1.kv_split_k > 1:
            p1._m_partial.fill_(float("nan"))
            p1._l_partial.fill_(float("nan"))
            p1._o_partial.fill_(float("nan"))
        o1 = torch.full((B, H_q, D), float("nan"), dtype=torch.bfloat16, device=dev)
        p1.run(q_fp8, q_scales, k_pool, k_cs, v_pool, v_cs, bt, sl, softmax_scale=scale, out=o1)

        # Step 2 (DecodeDynamicSplitPlan) with NaN-poisoned outputs & partial buffers
        p2 = dec_bk.plan_decode_dynamic_split(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=mb, page_size=ps, device=dev)
        p2.replan(sl)
        _poison_plan_buffers(p2)
        o2 = torch.full((B, H_q, D), float("nan"), dtype=torch.bfloat16, device=dev)
        p2.run(q_fp8, q_scales, k_pool, k_cs, v_pool, v_cs, bt, sl, softmax_scale=scale, out=o2)
        torch.cuda.synchronize()

        for orig, cur in zip(snaps, (q_fp8, q_scales, k_pool, k_cs, v_pool, v_cs, bt, sl)):
            assert_bit_exact(cur, orig, msg=f"{name}: input mutated!")

        if p1.kv_split_k > 1:
            assert int(p1._sync_counter.abs().sum().item()) == 0, f"{name}: Step 1 sync_counter leak"
        assert int(p2._sync_counter.abs().sum().item()) == 0, f"{name}: Step 2 sync_counter leak"

        for tag, out in (("step1", o1), ("step2", o2)):
            assert bool(torch.isfinite(out.float()).all().item()), f"{name}/{tag}: non-finite output"
            for bi, s_i in enumerate(sls):
                if s_i == 0:
                    assert_bit_exact(out[bi], torch.zeros_like(out[bi]), msg=f"{name}/{tag}: seq_len=0 not zero")
            nz = [bi for bi, s_i in enumerate(sls) if s_i > 0]
            if nz:
                assert_close(
                    out[nz], ref64[nz], dtype="bf16", min_cos=0.999, max_rel_l2=0.04,
                    msg=f"{name}/{tag} vs pure-FP64 quantized ref",
                )

    # Extra edge: softmax_scale=0.0 on skewed dynamic split plan
    sls0 = [0, 1, 33, 4096]
    q0, qs0, kp0, kc0, vp0, vc0, bt0, sl0 = _build_skewed_paged(4, 16, 2, 128, 32, sls0, 128, dev, seed=7999)
    ref0 = _fp64_decode_ref_from_paged(q0, qs0, kp0, kc0, vp0, vc0, bt0, sl0, 0.0)
    p0 = dec_bk.plan_decode_dynamic_split(B=4, H_q=16, H_kv=2, D=128, max_blocks=128, page_size=32, device=dev)
    p0.replan(sl0)
    _poison_plan_buffers(p0)
    o0 = torch.full((4, 16, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    p0.run(q0, qs0, kp0, kc0, vp0, vc0, bt0, sl0, softmax_scale=0.0, out=o0)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(o0.float()).all().item())
    assert_bit_exact(o0[0], torch.zeros_like(o0[0]), msg="scale=0 seq=0")
    assert_close(o0[1:], ref0[1:], dtype="bf16", min_cos=0.999, max_rel_l2=0.04, msg="scale=0 dyn")


@pytest.mark.sm120
def test_dynamic_splitk_cudagraph_inplace_swap_mutation_and_multi_layer_reuse() -> None:
    """Capture static-grid CUDA Graph (reusing 1 plan across 2 layers), mutate KV lengths & swap 32K<->128 in-place, replay, verify vs fresh FP64."""
    dev = torch.device("cuda:0")
    B, H_q, H_kv, D, ps, mb = 8, 16, 2, 128, 32, 1024
    scale = 1.0 / math.sqrt(D)

    total_pages = 2100
    gen = torch.Generator(device="cpu").manual_seed(8100)
    k_pool_l0 = (torch.randn((total_pages, ps, H_kv, D), generator=gen) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn).to(device=dev)
    v_pool_l0 = (torch.randn((total_pages, D, H_kv, ps), generator=gen) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn).to(device=dev)
    k_pool_l1 = (torch.randn((total_pages, ps, H_kv, D), generator=gen) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn).to(device=dev)
    v_pool_l1 = (torch.randn((total_pages, D, H_kv, ps), generator=gen) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn).to(device=dev)
    k_cs = torch.full((H_kv, D // 32), 127, dtype=torch.uint8, device=dev)
    v_cs = torch.ones((H_kv, D), dtype=torch.float32, device=dev)

    q_buf = (torch.randn((B, H_q, D), generator=gen) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn).to(device=dev)
    qs_buf = torch.full((B, H_kv, D // 32), 127, dtype=torch.uint8, device=dev)
    bt_buf = torch.zeros((B, mb), dtype=torch.int32, device=dev)
    sl_buf = torch.zeros((B,), dtype=torch.int32, device=dev)
    o_l0 = torch.full((B, H_q, D), float("nan"), dtype=torch.bfloat16, device=dev)
    o_l1 = torch.full((B, H_q, D), float("nan"), dtype=torch.bfloat16, device=dev)

    def _fill_step(sls: list[int], step_seed: int) -> None:
        g = torch.Generator(device="cpu").manual_seed(step_seed)
        q_buf.copy_((torch.randn((B, H_q, D), generator=g) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn))
        perm = torch.randperm(total_pages, generator=g, dtype=torch.int32)
        bt_cpu = torch.zeros((B, mb), dtype=torch.int32)
        cur = 0
        for b, sl in enumerate(sls):
            np_b = (sl + ps - 1) // ps if sl > 0 else 0
            if np_b > 0:
                bt_cpu[b, :np_b] = perm[cur : cur + np_b]
                cur += np_b
        bt_buf.copy_(bt_cpu)
        sl_buf.copy_(torch.tensor(sls, dtype=torch.int32))

    # --- Mode A: plan.replan(sl_buf) outside graph, 2 layers sharing 1 plan inside graph ---
    plan = dec_bk.plan_decode_dynamic_split(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=mb, page_size=ps, device=dev)
    _fill_step([128] * 7 + [32768], 8200)
    plan.replan(sl_buf)
    torch.cuda.synchronize()

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    g_run = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        plan.run(q_buf, qs_buf, k_pool_l0, k_cs, v_pool_l0, v_cs, bt_buf, sl_buf, softmax_scale=scale, out=o_l0)
        plan.run(q_buf, qs_buf, k_pool_l1, k_cs, v_pool_l1, v_cs, bt_buf, sl_buf, softmax_scale=scale, out=o_l1)
        s.synchronize()
        with torch.cuda.graph(g_run, stream=s):
            plan.run(q_buf, qs_buf, k_pool_l0, k_cs, v_pool_l0, v_cs, bt_buf, sl_buf, softmax_scale=scale, out=o_l0)
            plan.run(q_buf, qs_buf, k_pool_l1, k_cs, v_pool_l1, v_cs, bt_buf, sl_buf, softmax_scale=scale, out=o_l1)
    torch.cuda.current_stream(dev).wait_stream(s)

    step_schedules = (
        ([128] * 7 + [32768], 8201),
        ([32768] + [128] * 7, 8202),
        ([0, 32768, 0, 1, 33, 128, 0, 257], 8203),
        ([0] * 8, 8204),
        ([16384, 65, 0, 16384, 31, 32, 33, 128], 8205),
    )
    for sls, seed in step_schedules:
        _fill_step(sls, seed)
        o_l0.fill_(float("nan"))
        o_l1.fill_(float("nan"))
        _poison_plan_buffers(plan)
        with torch.cuda.stream(s):
            plan.replan(sl_buf)
            g_run.replay()
        s.synchronize()
        assert int(plan._sync_counter.abs().sum().item()) == 0
        for layer_idx, (kp, vp, out) in enumerate(((k_pool_l0, v_pool_l0, o_l0), (k_pool_l1, v_pool_l1, o_l1))):
            assert bool(torch.isfinite(out.float()).all().item()), f"ModeA L{layer_idx} sls={sls} non-finite"
            ref64 = _fp64_decode_ref_from_paged(q_buf, qs_buf, kp, k_cs, vp, v_cs, bt_buf, sl_buf, scale)
            for bi, s_i in enumerate(sls):
                if s_i == 0:
                    assert_bit_exact(out[bi], torch.zeros_like(out[bi]), msg=f"ModeA L{layer_idx} seq=0")
            nz = [bi for bi, s_i in enumerate(sls) if s_i > 0]
            if nz:
                assert_close(out[nz], ref64[nz], dtype="bf16", min_cos=0.999, max_rel_l2=0.04, msg=f"ModeA L{layer_idx} {sls}")

    # --- Mode B: BOTH plan.replan(sl_buf) AND plan.run(...) captured inside the SAME CUDA Graph ---
    g_both = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g_both, stream=s):
            plan.replan(sl_buf)
            plan.run(q_buf, qs_buf, k_pool_l0, k_cs, v_pool_l0, v_cs, bt_buf, sl_buf, softmax_scale=scale, out=o_l0)
    torch.cuda.current_stream(dev).wait_stream(s)

    for sls, seed in (([32768] + [128] * 7, 8301), ([128] * 7 + [32768], 8302), ([0, 1, 33, 32768, 0, 128, 0, 64], 8303)):
        _fill_step(sls, seed)
        o_l0.fill_(float("nan"))
        _poison_plan_buffers(plan)
        with torch.cuda.stream(s):
            g_both.replay()
        s.synchronize()
        assert int(plan._sync_counter.abs().sum().item()) == 0
        ref64 = _fp64_decode_ref_from_paged(q_buf, qs_buf, k_pool_l0, k_cs, v_pool_l0, v_cs, bt_buf, sl_buf, scale)
        for bi, s_i in enumerate(sls):
            if s_i == 0:
                assert_bit_exact(o_l0[bi], torch.zeros_like(o_l0[bi]), msg="ModeB seq=0")
        nz = [bi for bi, s_i in enumerate(sls) if s_i > 0]
        if nz:
            assert_close(o_l0[nz], ref64[nz], dtype="bf16", min_cos=0.999, max_rel_l2=0.04, msg=f"ModeB {sls}")


@pytest.mark.sm120
def test_dynamic_splitk_direct_first_call_cudagraph_and_1000_call_zero_leak() -> None:
    """Verify direct first-call CUDA Graph capture without cutlass import AND 1000-call zero VRAM leak."""
    code = """
import math, sys, torch
from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk
assert "cutlass" not in sys.modules
dev = torch.device("cuda:0")
B, H_q, H_kv, D, ps, mb = 4, 16, 2, 128, 32, 64
q = (torch.randn(B, H_q, D, device=dev) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn)
qs = torch.full((B, H_kv, D // 32), 127, dtype=torch.uint8, device=dev)
kp = (torch.randn(B * mb, ps, H_kv, D, device=dev) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn)
vp = (torch.randn(B * mb, D, H_kv, ps, device=dev) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn)
kc = torch.full((H_kv, D // 32), 127, dtype=torch.uint8, device=dev)
vc = torch.ones((H_kv, D), dtype=torch.float32, device=dev)
bt = torch.arange(B * mb, dtype=torch.int32, device=dev).reshape(B, mb).contiguous()
sl = torch.tensor([128, 0, 33, 2048], dtype=torch.int32, device=dev)
plan = dec_bk.plan_decode_dynamic_split(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=mb, page_size=ps, device=dev)
out = torch.full((B, H_q, D), float("nan"), dtype=torch.bfloat16, device=dev)
s = torch.cuda.Stream(device=dev)
s.wait_stream(torch.cuda.current_stream(dev))
cg = torch.cuda.CUDAGraph()
with torch.cuda.stream(s):
    with torch.cuda.graph(cg, stream=s):
        plan.replan(sl)
        plan.run(q, qs, kp, kc, vp, vc, bt, sl, softmax_scale=1.0 / math.sqrt(D), out=out)
torch.cuda.current_stream(dev).wait_stream(s)
with torch.cuda.stream(s):
    cg.replay()
s.synchronize()
assert "cutlass" not in sys.modules
assert torch.isfinite(out.float()).all().item()
assert (out[1] == 0).all().item()
assert int(plan._sync_counter.abs().sum().item()) == 0
print("DIRECT_DYN_CUDAGRAPH_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'python'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Child failed:\n{proc.stdout}\n{proc.stderr}"
    assert "DIRECT_DYN_CUDAGRAPH_OK" in proc.stdout

    dev = torch.device("cuda:0")
    B, H_q, H_kv, D, ps, mb = 8, 16, 2, 128, 32, 128
    q_fp8, q_scales, k_pool, k_cs, v_pool, v_cs, bt, _ = _build_skewed_paged(
        B, H_q, H_kv, D, ps, [128] * 7 + [4096], mb, dev, seed=8400, poison_tail_nan=False,
    )
    sl_a = torch.tensor([128] * 7 + [4096], dtype=torch.int32, device=dev)
    sl_b = torch.tensor([4096] + [128] * 7, dtype=torch.int32, device=dev)
    bt[0, :128] = bt[7, :128]
    plan = dec_bk.plan_decode_dynamic_split(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=mb, page_size=ps, device=dev)
    out = torch.empty((B, H_q, D), dtype=torch.bfloat16, device=dev)
    scale = 1.0 / math.sqrt(D)

    for _ in range(5):
        plan.replan(sl_a)
        plan.run(q_fp8, q_scales, k_pool, k_cs, v_pool, v_cs, bt, sl_a, softmax_scale=scale, out=out)
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated(dev)
    free_before, _ = torch.cuda.mem_get_info(dev)

    for it in range(1000):
        sl_cur = sl_a if (it & 1) == 0 else sl_b
        plan.replan(sl_cur)
        plan.run(q_fp8, q_scales, k_pool, k_cs, v_pool, v_cs, bt, sl_cur, softmax_scale=scale, out=out)
    torch.cuda.synchronize()

    alloc_after = torch.cuda.memory_allocated(dev)
    free_after, _ = torch.cuda.mem_get_info(dev)
    assert alloc_after == alloc_before, f"PyTorch allocated leak: {alloc_before} -> {alloc_after}"
    assert abs(free_after - free_before) <= 2 * 1024 * 1024, (
        f"CUDA driver free VRAM delta > 2 MiB: {free_before} -> {free_after}"
    )
    assert int(plan._sync_counter.abs().sum().item()) == 0
    assert bool(torch.isfinite(out.float()).all().item())
