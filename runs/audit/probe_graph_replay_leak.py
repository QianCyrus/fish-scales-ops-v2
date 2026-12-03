#!/usr/bin/env python3
"""Adversarial Check F probe: CUDA Graph replay + in-place OOD input mutation +
eager/graph interleaving + 1,000-call varying-shape memory/descriptor leak test
across ALL 4 families (Quant, Dense, MoE, Attention).
"""
from __future__ import annotations

import gc
import math
import sys

import torch

import fish_scales_ops as fso
from fish_scales_ops.attention.backends import (
    sm120_mxfp8 as pf_bk,
    sm120_mxfp8_decode as dec_bk,
    sm120_mxfp8_paged_prefill as pp_bk,
)
from fish_scales_ops.attention.backends.sm120_mxfp8_decode import (
    mxfp8_decode_paged_fwd,
    plan_decode_paged,
    quantize_kv_to_paged,
    quantize_q_grouped,
)


def _exact_eq(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    it = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[a.element_size()]
    return bool(torch.equal(a.contiguous().view(it), b.contiguous().view(it)))


def _capture(fn, dev: torch.device):
    """Warmup once (for allocator pool), capture into CUDA Graph, return (graph, outputs)."""
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        _ = fn()
    torch.cuda.current_stream(dev).wait_stream(s)
    torch.cuda.synchronize(dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        outs = fn()
    torch.cuda.synchronize(dev)
    return g, outs


def _test_quant_graph_mutation(dev: torch.device) -> None:
    print("\n--- [1] Quant CUDA Graph: 30 replays + in-place OOD mutation ---")
    gen = torch.Generator(device=dev).manual_seed(101)
    x = torch.randn((127, 1024), device=dev, dtype=torch.bfloat16, generator=gen)
    gu = torch.randn((65, 2048), device=dev, dtype=torch.bfloat16, generator=gen)
    w = torch.randn((256, 512), device=dev, dtype=torch.bfloat16, generator=gen)

    def run_q():
        q32, s32 = fso.compat.quantize_1x32_fp8(x)
        qs, ss = fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu)
        q128, s128 = fso.compat.quantize_1x128_fp8_packed(x)
        qw, sw = fso.compat.quantize_128x128_fp8(w, use_ue8m0=True)
        return q32, s32, qs, ss, q128, s128, qw, sw

    g, outs = _capture(run_q, dev)
    for _ in range(30):
        g.replay()
    torch.cuda.synchronize(dev)
    pre_snap = [t.clone() for t in outs]
    ref_pre = run_q()
    assert all(_exact_eq(a, b) for a, b in zip(outs, ref_pre)), "Quant pre-mutation replay mismatch"

    # IN-PLACE MUTATE all inputs with fresh OOD data (100x scale, opposite sign, outliers)
    x.copy_(-torch.randn_like(x) * 100.0)
    x[0, :32] = 0.0
    x[1, 0] = 1e4
    gu.copy_(-torch.randn_like(gu) * 15.0)
    w.copy_(torch.randn_like(w) * 50.0)

    g.replay()
    torch.cuda.synchronize(dev)
    ref_post = run_q()
    for idx, (a, b, p) in enumerate(zip(outs, ref_post, pre_snap)):
        assert _exact_eq(a, b), f"Quant post-mutation mismatch on output {idx}"
        assert not _exact_eq(a, p), f"Quant output {idx} DID NOT CHANGE after mutation!"
    print("  [PASS] Quant graph 30 replays + in-place OOD mutation: 8/8 outputs bit-exact & updated")


def _test_dense_graph_mutation(dev: torch.device) -> None:
    print("\n--- [2] Dense CUDA Graph: 30 replays + in-place OOD mutation ---")
    gen = torch.Generator(device=dev).manual_seed(202)
    x_sm = (torch.randn((8, 2048), device=dev, generator=gen) * 0.2).bfloat16()
    x_big = (torch.randn((256, 2048), device=dev, generator=gen) * 0.2).bfloat16()
    w = (torch.randn((2560, 2048), device=dev, generator=gen) * 0.02).bfloat16()
    bias = (torch.randn((2560,), device=dev, generator=gen) * 0.5).bfloat16()
    res_sm = (torch.randn((8, 2560), device=dev, generator=gen) * 0.5).bfloat16()
    res_big = (torch.randn((256, 2560), device=dev, generator=gen) * 0.5).bfloat16()
    dw = fso.dense.prepare_weight(w, format="mxfp8")
    xq_sm, sx_sm = fso.dense.quantize_activation(x_sm)
    xq_big, sx_big = fso.dense.quantize_activation(x_big)

    def run_d():
        y_sm_bf = fso.dense.linear(x_sm, dw, bias=bias, residual=res_sm, activation="gelu_erf")
        y_sm_2b = fso.dense.linear(xq_sm, dw, x_scale=sx_sm, bias=bias, activation="gelu_erf")
        y_pre_bf = fso.dense.linear(xq_big, dw, x_scale=sx_big, bias=bias, residual=res_big, activation="gelu_erf")
        lq_q, lq_s = fso.dense.linear_quantized(xq_big, dw, x_scale=sx_big, bias=bias, activation="gelu_erf")
        y_bf16 = fso.compat.linear_bf16(x_sm, w)
        return y_sm_bf, y_sm_2b, y_pre_bf, lq_q, lq_s, y_bf16

    g, outs = _capture(run_d, dev)
    for _ in range(30):
        g.replay()
    torch.cuda.synchronize(dev)
    pre_snap = [t.clone() for t in outs]
    ref_pre = run_d()
    assert all(_exact_eq(a, b) for a, b in zip(outs, ref_pre)), "Dense pre-mutation replay mismatch"

    # IN-PLACE MUTATE ALL inputs including weights, scales, bias, residual!
    x_sm_new = (-torch.randn_like(x_sm) * 3.0).bfloat16()
    x_big_new = (-torch.randn_like(x_big) * 3.0).bfloat16()
    w_new = (torch.randn_like(w) * 0.08).bfloat16()
    dw_new = fso.dense.prepare_weight(w_new, format="mxfp8")
    xq_sm_n, sx_sm_n = fso.dense.quantize_activation(x_sm_new)
    xq_big_n, sx_big_n = fso.dense.quantize_activation(x_big_new)

    x_sm.copy_(x_sm_new)
    x_big.copy_(x_big_new)
    w.copy_(w_new)
    dw.weight.copy_(dw_new.weight)
    dw.scale.copy_(dw_new.scale)
    xq_sm.copy_(xq_sm_n)
    sx_sm.copy_(sx_sm_n)
    xq_big.copy_(xq_big_n)
    sx_big.copy_(sx_big_n)
    bias.copy_(-torch.randn_like(bias) * 2.0)
    res_sm.copy_(torch.randn_like(res_sm) * 5.0)
    res_big.copy_(torch.randn_like(res_big) * 5.0)

    g.replay()
    torch.cuda.synchronize(dev)
    ref_post = run_d()
    for idx, (a, b, p) in enumerate(zip(outs, ref_post, pre_snap)):
        assert _exact_eq(a, b), f"Dense post-mutation mismatch on output {idx}"
        assert not _exact_eq(a, p), f"Dense output {idx} DID NOT CHANGE after mutation!"
    print("  [PASS] Dense graph 30 replays + in-place OOD mutation (acts+weights+scales+bias+res): 6/6 outputs bit-exact & updated")


def _test_moe_graph_mutation(dev: torch.device) -> None:
    print("\n--- [3] MoE CUDA Graph (M=1, 8, 64, 512): 30 replays + in-place OOD mutation ---")
    gen = torch.Generator(device=dev).manual_seed(303)
    G, topk, H, I = 16, 4, 1024, 512
    w13 = (torch.randn(G, 2 * I, H, device=dev, generator=gen) * 0.03).to(torch.bfloat16)
    w2 = (torch.randn(G, H, I, device=dev, generator=gen) * 0.03).to(torch.bfloat16)
    experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")

    for M in (1, 8, 64, 512):
        hid = torch.randn(M, H, device=dev, dtype=torch.bfloat16, generator=gen)
        ids = torch.rand(M, G, device=dev, generator=gen).topk(topk, dim=1).indices.to(torch.int32)
        wts = torch.softmax(torch.rand(M, topk, device=dev, generator=gen), dim=1).float().contiguous()

        g, y_cap = _capture(lambda: fso.moe.layer(hid, experts, ids, wts), dev)
        for _ in range(30):
            g.replay()
        torch.cuda.synchronize(dev)
        pre_snap = y_cap.clone()
        ref_pre = fso.moe.layer(hid, experts, ids, wts)
        assert _exact_eq(y_cap, ref_pre), f"MoE M={M} pre-mutation mismatch"

        # Mutate ALL inputs in place: activations, topk_ids (with -1 and >= G skips!), topk_w, AND expert weights!
        hid.copy_(-torch.randn_like(hid) * 5.0)
        ids_new = torch.rand(M, G, device=dev, generator=gen).topk(topk, dim=1).indices.to(torch.int32)
        if M >= 4:
            ids_new[0, :] = -1
            ids_new[-1, :] = G + 3
        ids.copy_(ids_new)
        wts.copy_(torch.softmax(torch.rand(M, topk, device=dev, generator=gen) * 3.0, dim=1).float())
        w13_n = (torch.randn(G, 2 * I, H, device=dev, generator=gen) * 0.05).to(torch.bfloat16)
        w2_n = (torch.randn(G, H, I, device=dev, generator=gen) * 0.05).to(torch.bfloat16)
        ex_n = fso.moe.prepare_experts(w13_n, w2_n, format="mxfp8")
        experts.w13.copy_(ex_n.w13)
        experts.sw13.copy_(ex_n.sw13)
        experts.w2.copy_(ex_n.w2)
        experts.sw2.copy_(ex_n.sw2)

        g.replay()
        torch.cuda.synchronize(dev)
        ref_post = fso.moe.layer(hid, experts, ids, wts)
        assert _exact_eq(y_cap, ref_post), f"MoE M={M} post-mutation mismatch!"
        assert not _exact_eq(y_cap, pre_snap), f"MoE M={M} output DID NOT CHANGE!"
        if M >= 4:
            assert bool((y_cap[0] == 0).all()) and bool((y_cap[-1] == 0).all()), f"MoE M={M} skipped tokens not zero!"
        print(f"  [PASS] MoE M={M:3d}: 30 replays + in-place OOD mutation (acts+ids+skips+wts+weights) bit-exact & updated")


def _test_attn_graph_mutation(dev: torch.device) -> None:
    print("\n--- [4] Attention CUDA Graph (prefill, paged_prefill, decode split=1 & split=4 + eager/graph interleave) ---")
    gen = torch.Generator(device=dev).manual_seed(404)

    # 4a. Prefill raw op (mxfp8_attn_fwd)
    B, S, Hq, Hkv, D = 2, 128, 8, 2, 128
    q_bf = torch.randn(B, S, Hq, D, device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    k_bf = torch.randn(B, S, Hkv, D, device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    v_bf = torch.randn(B, S, Hkv, D, device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    qf, qs = pf_bk.pre_quantize_q(q_bf)
    kf, ks = pf_bk.pre_quantize_k(k_bf)
    vf, vs = pf_bk.pre_quantize_v(v_bf)
    sc = 1.0 / math.sqrt(D)

    g_p, o_p = _capture(lambda: pf_bk.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=sc, causal=True), dev)
    for _ in range(30):
        g_p.replay()
    torch.cuda.synchronize(dev)
    pre_p = o_p.clone()
    assert _exact_eq(o_p, pf_bk.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=sc, causal=True))

    # Mutate Q, K, V and scales in place!
    qf2, qs2 = pf_bk.pre_quantize_q(-torch.randn_like(q_bf) * 2.0)
    kf2, ks2 = pf_bk.pre_quantize_k(torch.randn_like(k_bf) * 2.0)
    vf2, vs2 = pf_bk.pre_quantize_v(-torch.randn_like(v_bf) * 3.0)
    qf.copy_(qf2); qs.copy_(qs2); kf.copy_(kf2); ks.copy_(ks2); vf.copy_(vf2); vs.copy_(vs2)
    g_p.replay()
    torch.cuda.synchronize(dev)
    ref_p2 = pf_bk.mxfp8_fwd(qf, qs, kf, ks, vf, vs, softmax_scale=sc, causal=True)
    assert _exact_eq(o_p, ref_p2) and not _exact_eq(o_p, pre_p), "Prefill post-mutation mismatch!"
    print("  [PASS] Attn prefill: 30 replays + in-place OOD mutation bit-exact & updated")

    # 4b. Paged prefill raw op (mutate Q, K_pool, V_pool, paged_kv_indices, paged_kv_last_page_len!)
    q_lens = [17, 33]
    kv_lens = [64, 96]
    ps = 32
    q_rag = torch.randn(sum(q_lens), Hq, D, device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    k_seqs = [torch.randn(kl, Hkv, D, device=dev, dtype=torch.bfloat16, generator=gen) * 0.5 for kl in kv_lens]
    v_seqs = [torch.randn(kl, Hkv, D, device=dev, dtype=torch.bfloat16, generator=gen) * 0.5 for kl in kv_lens]
    k_sc = dec_bk.compute_k_chan_scale(torch.cat(k_seqs, dim=0))
    v_sc = dec_bk.compute_v_chan_scale(torch.cat(v_seqs, dim=0))
    K_cs, V_cs = [], []
    for kb, vb in zip(k_seqs, v_seqs):
        Kq, _, Vq, _ = dec_bk.quantize_kv_to_paged(kb.unsqueeze(0), vb.unsqueeze(0), ps, k_chan_scale=k_sc, v_chan_scale=v_sc)
        K_cs.append(Kq.squeeze(0))
        V_cs.append(Vq.squeeze(0))
    k_pool = torch.cat(K_cs, dim=0).contiguous()
    v_pool = torch.cat(V_cs, dim=0).contiguous()
    kv_indptr = torch.tensor([0, 2, 5], dtype=torch.int32, device=dev)
    kv_indices = torch.arange(5, dtype=torch.int32, device=dev)
    kv_last = torch.tensor([32, 32], dtype=torch.int32, device=dev)
    qo_indptr = torch.tensor([0, 17, 50], dtype=torch.int32, device=dev)
    qf_r, qs_r = pp_bk.quantize_q_ragged(q_rag, Hq)
    plan_pp = pp_bk.plan_paged_prefill(qo_indptr_cpu=qo_indptr.cpu(), num_q_heads=Hq, device=dev)

    def run_pp():
        return plan_pp.run(
            qf_r, qs_r, k_pool, k_sc, v_pool, v_sc,
            qo_indptr, kv_indices, kv_indptr, kv_last,
            softmax_scale=sc, causal=True,
        )

    g_pp, o_pp = _capture(run_pp, dev)
    for _ in range(30):
        g_pp.replay()
    torch.cuda.synchronize(dev)
    pre_pp = o_pp.clone()
    assert _exact_eq(o_pp, run_pp())

    # Mutate Q, K/V pools, kv_indices (reverse page order!), AND kv_last (shrink last page len!)
    qf_r2, qs_r2 = pp_bk.quantize_q_ragged(-torch.randn_like(q_rag) * 3.0, Hq)
    qf_r.copy_(qf_r2); qs_r.copy_(qs_r2)
    kv_indices.copy_(kv_indices.flip(0))
    kv_last.copy_(torch.tensor([19, 7], dtype=torch.int32, device=dev))
    v_sc.mul_(-2.5)
    g_pp.replay()
    torch.cuda.synchronize(dev)
    ref_pp2 = run_pp()
    assert _exact_eq(o_pp, ref_pp2) and not _exact_eq(o_pp, pre_pp), "Paged prefill post-mutation mismatch!"
    print("  [PASS] Attn paged_prefill: 30 replays + in-place mutation (Q+kv_indices+kv_last+v_sc) bit-exact & updated")

    # 4c. Decode paged (splits=1 AND splits=4 via DecodePagedPlan) + eager/graph interleaving!
    Bd, Hqd, Hkvd, Dd, psd = 4, 16, 2, 128, 32
    max_pages = 8
    S_tot = max_pages * psd
    q_d = torch.randn(Bd, Hqd, Dd, device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    k_d = torch.randn(Bd, S_tot, Hkvd, Dd, device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    v_d = torch.randn(Bd, S_tot, Hkvd, Dd, device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    qf_d, qs_d = quantize_q_grouped(q_d, Hkvd)
    kc_d, ks_d, vc_d, vs_d = quantize_kv_to_paged(k_d, v_d, page_size=psd)
    kc_p = kc_d.reshape(Bd * max_pages, psd, Hkvd, Dd).contiguous()
    vc_p = vc_d.reshape(Bd * max_pages, Dd, Hkvd, psd).contiguous()
    bt = torch.arange(Bd * max_pages, device=dev, dtype=torch.int32).reshape(Bd, max_pages).contiguous()
    sl = torch.tensor([256, 129, 32, 1], dtype=torch.int32, device=dev)

    for nsplits in (1, 4):
        plan = plan_decode_paged(B=Bd, H_q=Hqd, H_kv=Hkvd, D=Dd, max_blocks=max_pages, kv_split_k=nsplits, device=dev)
        # Run eagerly BEFORE capture (advances _expected_counter in split>1!)
        o_eager_before = plan.run(qf_d, qs_d, kc_p, ks_d, vc_p, vs_d, bt, sl)
        o_eager_before2 = plan.run(qf_d, qs_d, kc_p, ks_d, vc_p, vs_d, bt, sl)
        assert _exact_eq(o_eager_before, o_eager_before2)

        # Capture graph on the SAME plan!
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        g_dec = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dec, stream=s):
            o_cap = plan.run(qf_d, qs_d, kc_p, ks_d, vc_p, vs_d, bt, sl)
        torch.cuda.synchronize(dev)

        # Replay 30 times!
        for _ in range(30):
            o_cap.fill_(float("nan"))
            g_dec.replay()
        torch.cuda.synchronize(dev)
        pre_d = o_cap.clone()
        assert _exact_eq(o_cap, o_eager_before), f"Decode sp={nsplits} pre-mutation replay mismatch!"

        # Interleave eager call on SAME plan AFTER capture!
        o_eager_mid = plan.run(qf_d, qs_d, kc_p, ks_d, vc_p, vs_d, bt, sl)
        assert _exact_eq(o_eager_mid, o_eager_before), f"Decode sp={nsplits} eager-after-capture mismatch!"

        # Now IN-PLACE MUTATE seq_lens (including 0!), block_table (permute pages!), Q, V scales!
        qf_d2, qs_d2 = quantize_q_grouped(-torch.randn_like(q_d) * 3.0, Hkvd)
        qf_d.copy_(qf_d2); qs_d.copy_(qs_d2)
        bt.copy_(bt.flip(1))
        sl.copy_(torch.tensor([0, 200, 65, 17], dtype=torch.int32, device=dev))
        vs_d.mul_(-1.75)

        o_cap.fill_(float("nan"))
        g_dec.replay()
        torch.cuda.synchronize(dev)
        o_eager_post = plan.run(qf_d, qs_d, kc_p, ks_d, vc_p, vs_d, bt, sl)
        o_fwd_post = mxfp8_decode_paged_fwd(qf_d, qs_d, kc_p, ks_d, vc_p, vs_d, bt, sl, kv_split_k=nsplits)
        assert _exact_eq(o_cap, o_eager_post), f"Decode sp={nsplits} post-mutation graph != plan eager!"
        assert _exact_eq(o_cap, o_fwd_post), f"Decode sp={nsplits} post-mutation graph != fwd eager!"
        assert bool((o_cap[0] == 0).all()), f"Decode sp={nsplits} seq_len=0 not exact zero!"
        assert not _exact_eq(o_cap[1:], pre_d[1:]), f"Decode sp={nsplits} output DID NOT CHANGE!"
        print(f"  [PASS] Attn decode (splits={nsplits}): eager->capture->30x replay->eager->mutate(sl/bt/Q/vs)->replay bit-exact!")


def _test_1000_call_leak_and_interleave(dev: torch.device) -> None:
    print("\n--- [5] 1,000 alternating calls (varying shapes + eager/graph mix + GPU memory leak check) ---")
    gen = torch.Generator(device=dev).manual_seed(505)

    # Pre-create reusable weights + one small captured graph per family
    w_d = (torch.randn(1024, 1024, device=dev, generator=gen) * 0.03).bfloat16()
    dw_d = fso.dense.prepare_weight(w_d, format="mxfp8")
    x_g = (torch.randn(16, 1024, device=dev, generator=gen) * 0.2).bfloat16()
    g_dense, y_gd = _capture(lambda: fso.dense.linear(x_g, dw_d), dev)
    ref_gd = fso.dense.linear(x_g, dw_d).clone()

    w13 = (torch.randn(8, 512, 512, device=dev, generator=gen) * 0.03).bfloat16()
    w2 = (torch.randn(8, 512, 256, device=dev, generator=gen) * 0.03).bfloat16()
    ex = fso.moe.prepare_experts(w13, w2, format="mxfp8")
    hm_g = (torch.randn(16, 512, device=dev, generator=gen) * 0.2).bfloat16()
    ids_g = torch.rand(16, 8, device=dev, generator=gen).topk(2, dim=1).indices.to(torch.int32)
    wts_g = torch.full((16, 2), 0.5, device=dev, dtype=torch.float32)
    g_moe, y_gm = _capture(lambda: fso.moe.layer(hm_g, ex, ids_g, wts_g), dev)
    ref_gm = fso.moe.layer(hm_g, ex, ids_g, wts_g).clone()

    # Decode plan reused across calls
    q_d = torch.randn(2, 8, 64, device=dev, dtype=torch.bfloat16, generator=gen) * 0.3
    k_d = torch.randn(2, 128, 2, 64, device=dev, dtype=torch.bfloat16, generator=gen) * 0.3
    v_d = torch.randn(2, 128, 2, 64, device=dev, dtype=torch.bfloat16, generator=gen) * 0.3
    qf_d, qs_d = quantize_q_grouped(q_d, 2)
    kc_d, ks_d, vc_d, vs_d = quantize_kv_to_paged(k_d, v_d, page_size=32)
    kc_p = kc_d.reshape(-1, 32, 2, 64).contiguous()
    vc_p = vc_d.reshape(-1, 64, 2, 32).contiguous()
    bt = torch.arange(8, device=dev, dtype=torch.int32).reshape(2, 4).contiguous()
    sl = torch.tensor([128, 97], device=dev, dtype=torch.int32)
    plan = plan_decode_paged(B=2, H_q=8, H_kv=2, D=64, max_blocks=4, kv_split_k=4, device=dev)
    ref_ad = plan.run(qf_d, qs_d, kc_p, ks_d, vc_p, vs_d, bt, sl).clone()

    # Warmup shapes & record baseline memory AFTER warmup
    for m_w in (1, 7, 16, 65, 131):
        xv = (torch.randn(m_w, 1024, device=dev, generator=gen) * 0.1).bfloat16()
        _ = fso.dense.linear(xv, dw_d)
        _ = fso.compat.quantize_1x32_fp8(xv)
        xm = (torch.randn(m_w, 512, device=dev, generator=gen) * 0.1).bfloat16()
        im = torch.randint(0, 8, (m_w, 2), device=dev, dtype=torch.int32)
        wm = torch.full((m_w, 2), 0.5, device=dev, dtype=torch.float32)
        _ = fso.moe.layer(xm, ex, im, wm)
        del xv, xm, im, wm
    torch.cuda.synchronize(dev)
    gc.collect()
    torch.cuda.empty_cache()

    alloc_start = torch.cuda.memory_allocated(dev)
    free_start, total_mem = torch.cuda.mem_get_info(dev)

    m_cycle = [1, 3, 7, 8, 15, 16, 33, 64, 65, 129]
    for step in range(1000):
        m = m_cycle[step % len(m_cycle)]
        kind = step % 4
        if kind == 0:
            # Quant varying M
            xv = (torch.randn(m, 1024, device=dev, generator=gen) * 0.1).bfloat16()
            q, s = fso.compat.quantize_1x32_fp8(xv)
            assert q.shape == (m, 1024)
            del xv, q, s
        elif kind == 1:
            # Dense eager varying M + graph replay exact check
            xv = (torch.randn(m, 1024, device=dev, generator=gen) * 0.1).bfloat16()
            y = fso.dense.linear(xv, dw_d)
            assert torch.isfinite(y).all()
            g_dense.replay()
            if step % 100 == 1:
                torch.cuda.synchronize(dev)
                assert _exact_eq(y_gd, ref_gd), f"Dense graph corrupted at step {step}"
            del xv, y
        elif kind == 2:
            # MoE eager varying M + graph replay exact check
            xm = (torch.randn(m, 512, device=dev, generator=gen) * 0.1).bfloat16()
            im = torch.randint(0, 8, (m, 2), device=dev, dtype=torch.int32)
            wm = torch.full((m, 2), 0.5, device=dev, dtype=torch.float32)
            ym = fso.moe.layer(xm, ex, im, wm)
            assert torch.isfinite(ym).all()
            g_moe.replay()
            if step % 100 == 2:
                torch.cuda.synchronize(dev)
                assert _exact_eq(y_gm, ref_gm), f"MoE graph corrupted at step {step}"
            del xm, im, wm, ym
        else:
            # Attention decode plan (split=4) + prefill
            o_d = plan.run(qf_d, qs_d, kc_p, ks_d, vc_p, vs_d, bt, sl)
            if step % 100 == 3:
                torch.cuda.synchronize(dev)
                assert _exact_eq(o_d, ref_ad), f"Attn decode plan corrupted at step {step}"
            if step % 20 == 3:
                s_len = 64 if (step // 20) % 2 == 0 else 128
                qa = torch.randn(1, s_len, 4, 64, device=dev, dtype=torch.bfloat16, generator=gen) * 0.2
                ka = torch.randn(1, s_len, 2, 64, device=dev, dtype=torch.bfloat16, generator=gen) * 0.2
                va = torch.randn(1, s_len, 2, 64, device=dev, dtype=torch.bfloat16, generator=gen) * 0.2
                qfa, qsa = pf_bk.pre_quantize_q(qa)
                kfa, ksa = pf_bk.pre_quantize_k(ka)
                vfa, vsa = pf_bk.pre_quantize_v(va)
                oa = pf_bk.mxfp8_fwd(qfa, qsa, kfa, ksa, vfa, vsa, causal=True)
                assert torch.isfinite(oa).all()
                del qa, ka, va, qfa, qsa, kfa, ksa, vfa, vsa, oa
            del o_d

    torch.cuda.synchronize(dev)
    assert _exact_eq(y_gd, ref_gd), "Final dense graph output mismatch after 1000 calls"
    assert _exact_eq(y_gm, ref_gm), "Final moe graph output mismatch after 1000 calls"
    gc.collect()
    torch.cuda.empty_cache()

    alloc_end = torch.cuda.memory_allocated(dev)
    free_end, _ = torch.cuda.mem_get_info(dev)
    delta_alloc = alloc_end - alloc_start
    delta_free = free_start - free_end
    print(f"  [PASS] 1,000 alternating calls completed cleanly!")
    print(f"    memory_allocated: start={alloc_start} B, end={alloc_end} B, delta={delta_alloc:+d} B")
    print(f"    mem_get_info free: start={free_start/1e6:.2f} MB, end={free_end/1e6:.2f} MB, driver_delta={delta_free/1e6:+.2f} MB")
    assert abs(delta_alloc) < 1024 * 1024, f"PyTorch memory leak detected: delta={delta_alloc} B"
    assert delta_free < 50 * 1024 * 1024, f"CUDA driver memory leak detected: delta={delta_free} B"


def main() -> int:
    assert "cutlass" not in sys.modules, "cutlass leaked before probes!"
    dev = torch.device("cuda:0")
    print("================ CHECK F: CUDA GRAPH REPLAY, MUTATION, INTERLEAVE & 1000-CALL LEAK ================")
    _test_quant_graph_mutation(dev)
    _test_dense_graph_mutation(dev)
    _test_moe_graph_mutation(dev)
    _test_attn_graph_mutation(dev)
    _test_1000_call_leak_and_interleave(dev)
    assert "cutlass" not in sys.modules, "cutlass leaked during probes!"
    print("\nALL CHECK F PROBES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
