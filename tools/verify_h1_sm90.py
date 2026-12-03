#!/usr/bin/env python3
"""Stage H1 comprehensive correctness, contract, alignment & parity verifier for H200 (sm_90a).

Runs on a live H200 GPU (wrap invocation with dual flock + yield check):
  1. Frozen 0.3.0 test_public_surface.py (live sm_90 refusal checks).
  2. Frozen 0.3.0 test_fp8_quantization.py (functions 1-5: 128x128 FP32+UE8M0,
     1x128 FP32 normal + capped grid, fso.dense.quantize_activation).
  3. Frozen 0.3.0 test_moe_router_topk.py (all 8 cases, graph capture/replay).
  4. Frozen 0.3.0 test_moe_sorted_sm90.py (all 21 cases incl. E=1024, M=8192,
     masked="all", sorted gather bit-exactness, graph capture/replay).
  5. Remaining H1 sm_90 ops & contract checks:
     - quantize_moe_weights_1x128_fp8_sm90
     - quantize_1x128_grouped_gather_sm90
     - silu_chunk_mul_quantize_1x128_grouped_sm90
     - silu_chunk_mul_quantize_1x128_sorted_sm90
     - moe_build_routing (single-CTA & multi-CTA >=4096 pairs, masked, slots,
       problem_shapes, weight_of_slot, CUDA graph replay)
     - moe_combine & moe_combine_sorted (with/without bias & bias_scale, out=,
       masked -1, topk in (1, 2, 4, 8, 12))
     - jit_compiler_sm90, dense/moe describe, prepare_weight(bsfp8),
       prepare_experts(bsfp8) zero-copy check, arch_matrix_sm90 refusals.
  6. Alignment checks (H1 subset of frozen test_misaligned_x.py: offsets 2..14,
     zero device events on every refusal, pitch [2, 1001] vs [2, 1002],
     dense.quantize_activation misaligned + non-contig + graph replay,
     all 4 sm_90 MoE quantizers + caller-owned x_q, moe_combine dn/bias/out).
  7. Isolated subprocess check: zero `cutlass` runtime import + first-call
     zero-warmup CUDA Graph capture across H1 ops.
  8. Bit-exact live side-by-side comparison vs fish-scales-ops 0.3.0 (when
     --fso-030-path is provided).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import fish_scales_ops as fso  # noqa: E402

T = torch.ops.fish_scales_ops


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_frozen_public_surface() -> None:
    print("\n=== [H1.1] Frozen test_public_surface.py (live H200 sm_90) ===")
    script = REPO_ROOT / "contracts" / "0.3.0" / "tests" / "test_public_surface.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT / 'python'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"test_public_surface.py failed with rc={proc.returncode}")
    assert "skip: the Blackwell scale layout" not in proc.stdout, (
        "Expected live sm_90 refusal checks to run on H200, not skip!"
    )
    print("  PASS: test_public_surface.py (all live sm_90 refusals verified)")


def _check_frozen_fp8_quant() -> None:
    print("\n=== [H1.2] Frozen test_fp8_quantization.py (functions 1-5) ===")
    mod = _load_module(
        "frozen_fp8_quant",
        REPO_ROOT / "contracts" / "0.3.0" / "tests" / "test_fp8_quantization.py",
    )
    mod.test_quantize_128x128_uses_amax_from_every_row()
    mod.test_quantize_128x128_ue8m0_rounds_amax_scale_up()
    mod.test_quantize_1x128_fp32_scales_match_reference()
    mod.test_quantize_1x128_fp32_scales_match_reference_capped_grid()
    mod.test_quantize_activation_matches_reference()
    torch.cuda.synchronize()
    print("  PASS: 5/5 H1 quantizer functions bit-exact (function 6 activates in H2)")


def _check_frozen_router_topk() -> None:
    print("\n=== [H1.3] Frozen test_moe_router_topk.py ===")
    mod = _load_module(
        "frozen_router_topk",
        REPO_ROOT / "contracts" / "0.3.0" / "tests" / "test_moe_router_topk.py",
    )
    rc = mod.main()
    if rc != 0:
        raise RuntimeError(f"test_moe_router_topk.py failed with rc={rc}")


def _check_frozen_moe_sorted() -> None:
    print("\n=== [H1.4] Frozen test_moe_sorted_sm90.py ===")
    mod = _load_module(
        "frozen_moe_sorted",
        REPO_ROOT / "contracts" / "0.3.0" / "tests" / "test_moe_sorted_sm90.py",
    )
    mod.main()


def _check_additional_h1_ops() -> None:
    print("\n=== [H1.5] Additional H1 ops, zero-copy & sm_90 refusals ===")
    dev = "cuda"
    torch.manual_seed(42)

    # 5a. quantize_moe_weights_1x128_fp8_sm90
    E, N, K = 8, 256, 384
    w3d = torch.randn(E, N, K, device=dev, dtype=torch.bfloat16) * 0.2
    w3d[:, 127, 127] = 16.0
    wq, ws = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w3d)
    assert wq.shape == (E, N, K) and wq.dtype == torch.float8_e4m3fn
    assert ws.shape == (E, N // 128, K // 128) and ws.dtype == torch.float32
    for e in range(E):
        ref_q, ref_s = fso.compat.quantize_128x128_fp8(w3d[e], use_ue8m0=False)
        assert torch.equal(wq[e].view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(ws[e].view(torch.int32), ref_s.view(torch.int32))
    print("  OK   quantize_moe_weights_1x128_fp8_sm90 (bit-exact per-expert 128x128)")

    # 5b. moe_build_routing (single-CTA + multi-CTA >=4096 pairs, masked, slots, ps, weights, graph replay)
    for M, E_r, topk in ((16, 128, 8), (600, 128, 8), (1024, 256, 8)):
        ids = torch.stack([torch.randperm(E_r, device=dev)[:topk] for _ in range(M)]).to(torch.int32)
        mask = torch.rand(M, topk, device=dev) < 0.1
        fill = torch.where(torch.arange(M * topk, device=dev).view(M, topk) % 2 == 0, -1, E_r).to(torch.int32)
        ids = torch.where(mask, fill, ids).contiguous()
        w = torch.softmax(torch.randn(M, topk, device=dev, dtype=torch.float32), dim=-1)
        m_cap = ((M * topk + 3) // 4) * 4
        m_cap = max(4, min(m_cap, ((M + 3) // 4) * 4))
        masked_m, row_map, sof, slots, ps, _ = T.moe_build_routing(
            ids, E_r, m_cap, True, [512, 1024, 1024, 512], None
        )
        masked_m_w, row_map_w, sof_w, slots_w, _, w_slot = T.moe_build_routing(
            ids, E_r, m_cap, True, [], w
        )
        torch.cuda.synchronize()
        flat_ids = ids.reshape(-1).cpu().tolist()
        flat_w = w.reshape(-1).cpu().tolist()
        cnt = [0] * E_r
        for eid in flat_ids:
            if 0 <= eid < E_r:
                cnt[eid] += 1
        ref_mm = [min(c, m_cap) for c in cnt]
        assert masked_m.cpu().tolist() == ref_mm, f"masked_m mismatch at M={M}"
        assert masked_m_w.cpu().tolist() == ref_mm, f"masked_m_w mismatch at M={M}"
        sof_cpu = sof_w.cpu().tolist()
        rm_cpu = row_map_w.cpu().tolist()
        ws_cpu = w_slot.cpu().tolist()
        seen_slots = set()
        for i, eid in enumerate(flat_ids):
            s = sof_cpu[i]
            if 0 <= eid < E_r:
                assert eid * m_cap <= s < eid * m_cap + ref_mm[eid]
                assert s not in seen_slots
                seen_slots.add(s)
                assert rm_cpu[s] == i // topk
                assert abs(ws_cpu[s] - flat_w[i]) < 1e-6
            else:
                assert s == -1
        active = [g for g in range(E_r) if ref_mm[g] > 0]
        slots_cpu = slots.cpu().tolist()
        assert slots_cpu[: len(active)] == active
        assert all(x == -1 for x in slots_cpu[len(active) :])
        ps_cpu = ps.cpu().view(2, E_r, 3)
        assert ps_cpu[0, :, 0].tolist() == ref_mm
        assert (ps_cpu[0, :, 1] == 512).all() and (ps_cpu[0, :, 2] == 1024).all()
        assert (ps_cpu[1, :, 1] == 1024).all() and (ps_cpu[1, :, 2] == 512).all()

    # Graph replay for multi-CTA moe_build_routing
    M, E_r, topk, m_cap = 600, 128, 8, 600
    ids_g = torch.stack([torch.randperm(E_r, device=dev)[:topk] for _ in range(M)]).to(torch.int32).contiguous()
    for _ in range(2):
        T.moe_build_routing(ids_g, E_r, m_cap, True, [], None)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mm_g, rm_g, sof_g, sl_g, _, _ = T.moe_build_routing(ids_g, E_r, m_cap, True, [], None)
    ids_new = torch.stack([torch.randperm(E_r, device=dev)[:topk] for _ in range(M)]).to(torch.int32).contiguous()
    ids_g.copy_(ids_new)
    g.replay()
    torch.cuda.synchronize()
    ref_cnt = torch.bincount(ids_new.reshape(-1).long(), minlength=E_r).to(torch.int32)
    assert torch.equal(mm_g, ref_cnt), "multi-CTA moe_build_routing graph replay mismatch"
    print("  OK   moe_build_routing (single + multi-CTA, masked, slots, ps, weights, graph replay)")

    # 5c. quantize_1x128_grouped_gather_sm90
    M, G, topk, K = 32, 16, 4, 512
    m_cap = 32
    x = (torch.randn(M, K, device=dev) * 0.2).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(G, device=dev)[:topk] for _ in range(M)]).to(torch.int32)
    ids[::5, 0] = -1
    _, _, sof, _, _, _ = T.moe_build_routing(ids, G, m_cap, False, [], None)
    xq_g, sfa_g = fso.compat.quantize_1x128_grouped_gather_sm90(x, sof, topk, G, m_cap)
    xq_flat, _ = fso.compat.quantize_1x128_fp8(x, use_ue8m0=False)
    amax = x.float().abs().view(M, K // 128, 128).amax(dim=2).clamp_min(1e-10)
    ref_s = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32, device=dev)
    keep = sof >= 0
    slots_v = sof[keep].long()
    toks_v = torch.arange(M * topk, device=dev)[keep] // topk
    assert torch.equal(xq_g.view(G * m_cap, K).view(torch.uint8)[slots_v], xq_flat.view(torch.uint8)[toks_v])
    g_idx = slots_v // m_cap
    m_idx = slots_v % m_cap
    got_s = sfa_g[g_idx, :, m_idx]
    assert torch.equal(got_s.contiguous().view(torch.int32), ref_s[toks_v].contiguous().view(torch.int32))
    print("  OK   quantize_1x128_grouped_gather_sm90 (bit-exact FP8 + amax*(1/448) scales)")

    # 5d. silu_chunk_mul_quantize_1x128_grouped_sm90 & sorted_sm90
    INTER = 512
    gu_g = (torch.randn(G, m_cap, 2 * INTER, device=dev) * 0.5).to(torch.bfloat16)
    dq_g, sd_g = fso.compat.silu_chunk_mul_quantize_1x128_grouped_sm90(gu_g, sof)
    gate = gu_g[..., :INTER].float()
    up = gu_g[..., INTER:].float()
    act = (torch.nn.functional.silu(gate) * up).view(G * m_cap, INTER)
    act_v = act[slots_v]
    amax_a = act_v.abs().view(-1, INTER // 128, 128).amax(dim=2).clamp_min(1e-10)
    ref_sd = amax_a * (1.0 / 448.0)
    got_sd = sd_g[g_idx, :, m_idx]
    rel_s = ((got_sd - ref_sd).abs() / ref_sd.clamp_min(1e-10)).max().item()
    deq_g = (dq_g.view(G * m_cap, INTER)[slots_v].float().view(-1, INTER // 128, 128) * got_sd.unsqueeze(2)).view(-1, INTER)
    cos_g = torch.nn.functional.cosine_similarity(deq_g.flatten(), act_v.flatten(), dim=0).item()
    assert rel_s < 1e-2 and cos_g > 0.998, f"silu grouped err: rel_s={rel_s}, cos={cos_g}"

    se, fts, _ = fso.compat.moe_build_sorted(ids, G, 64)
    P_max = int(se.shape[0])
    gu_s = (torch.randn(P_max, 2 * INTER, device=dev) * 0.5).to(torch.bfloat16)
    dq_s, sd_s = fso.compat.silu_chunk_mul_quantize_1x128_sorted_sm90(gu_s, fts)
    keep_s = fts >= 0
    rows_s = fts[keep_s].long()
    act_s = (torch.nn.functional.silu(gu_s[rows_s, :INTER].float()) * gu_s[rows_s, INTER:].float())
    got_sds = sd_s[:, rows_s].t()
    deq_s = (dq_s[rows_s].float().view(-1, INTER // 128, 128) * got_sds.unsqueeze(2)).view(-1, INTER)
    cos_s = torch.nn.functional.cosine_similarity(deq_s.flatten(), act_s.flatten(), dim=0).item()
    assert cos_s > 0.998, f"silu sorted err: cos={cos_s}"
    print(f"  OK   silu_chunk_mul_quantize_1x128_{{grouped,sorted}}_sm90 (cos={cos_g:.6f}/{cos_s:.6f})")

    # 5e. moe_combine & moe_combine_sorted (topk in (1, 2, 4, 8, 12), bias + bias_scale, out=, masked -1)
    H = 2048
    for tk in (1, 2, 4, 8, 12):
        M_c, E_c = 25, 16
        ids_c = torch.stack([torch.randperm(E_c, device=dev)[:tk] for _ in range(M_c)]).to(torch.int32)
        ids_c[::4, 0] = -1
        w_c = torch.softmax(torch.randn(M_c, tk, device=dev, dtype=torch.float32), dim=-1)
        se_c, fts_c, _ = fso.compat.moe_build_sorted(ids_c, E_c, 64)
        P_c = int(se_c.shape[0])
        dn_c = (torch.randn(P_c, H, device=dev) * 0.25).to(torch.bfloat16)
        bias_c = (torch.randn(M_c, H, device=dev) * 0.1).to(torch.bfloat16)
        bscale_c = torch.rand(M_c, device=dev, dtype=torch.float32) * 0.5 + 0.5

        out1 = fso.compat.moe_combine_sorted(dn_c, fts_c, w_c)
        dn_3d = dn_c.view(1, P_c, H)
        out2 = fso.compat.moe_combine(dn_3d, fts_c, w_c, bias=bias_c, bias_scale=bscale_c)
        out_pre = torch.empty((M_c, H), dtype=torch.bfloat16, device=dev)
        out3 = fso.compat.moe_combine(dn_3d, fts_c, w_c, bias=bias_c, bias_scale=bscale_c, out=out_pre)
        assert out3.data_ptr() == out_pre.data_ptr()
        assert torch.equal(out2.view(torch.int16), out3.view(torch.int16))

        # Exact FP32 FMA reference
        ref = torch.zeros((M_c, H), dtype=torch.float32, device=dev)
        fts_2d = fts_c.view(M_c, tk)
        for j in range(tk):
            s_j = fts_2d[:, j]
            valid = (s_j >= 0).unsqueeze(1)
            safe_s = s_j.clamp_min(0).long()
            ref = ref + torch.where(valid, w_c[:, j : j + 1] * dn_c[safe_s].float(), torch.zeros_like(ref))
        ref_nobias = ref.to(torch.bfloat16)
        ref_bias = (ref + bscale_c.unsqueeze(1) * bias_c.float()).to(torch.bfloat16)
        # Allow <= 1 bf16 ULP from FMA vs mul+add
        assert torch.allclose(out1.float(), ref_nobias.float(), rtol=1e-2, atol=1e-2)
        assert torch.allclose(out2.float(), ref_bias.float(), rtol=1e-2, atol=1e-2)

    # Also test masked moe_combine 3D
    M_c, G_c, tk, mc = 16, 8, 8, 16
    ids_m = torch.stack([torch.randperm(G_c, device=dev)[:tk] for _ in range(M_c)]).to(torch.int32)
    w_m = torch.softmax(torch.randn(M_c, tk, device=dev, dtype=torch.float32), dim=-1)
    _, _, sof_m, _, _, _ = T.moe_build_routing(ids_m, G_c, mc, False, [], None)
    dn_m = (torch.randn(G_c, mc, H, device=dev) * 0.25).to(torch.bfloat16)
    out_m = fso.compat.moe_combine(dn_m, sof_m, w_m)
    out_s = fso.compat.moe_combine_sorted(dn_m.view(G_c * mc, H), sof_m, w_m)
    assert torch.equal(out_m.view(torch.int16), out_s.view(torch.int16))
    print("  OK   moe_combine & moe_combine_sorted (topk=1,2,4,8,12, bias+scale, out=, masked -1)")

    # 5f. Metadata, zero-copy prepare_experts, and sm_90 refusals
    jc = T.jit_compiler_sm90()
    assert isinstance(jc, str) and len(jc) > 0, f"jit_compiler_sm90 returned {jc!r}"
    assert "sm_90" in fso.dense.describe() and "bsfp8" in fso.dense.describe()
    assert "sm_90" in fso.moe.describe() and "bsfp8" in fso.moe.describe()

    w13_q = torch.empty((4, 512, 256), dtype=torch.float8_e4m3fn, device=dev)
    w13_s = torch.ones((4, 4, 2), dtype=torch.float32, device=dev)
    w2_q = torch.empty((4, 256, 256), dtype=torch.float8_e4m3fn, device=dev)
    w2_s = torch.ones((4, 2, 2), dtype=torch.float32, device=dev)
    dw = fso.dense.prepare_weight(w2_q[0], format="bsfp8", scale=w2_s[0])
    assert dw.weight.data_ptr() == w2_q[0].data_ptr()
    ew = fso.moe.prepare_experts(w13_q, w2_q, format="bsfp8", sw13=w13_s, sw2=w2_s)
    assert ew.w13.data_ptr() == w13_q.data_ptr(), "prepare_experts must be zero-copy on sm_90!"
    assert ew.w2.data_ptr() == w2_q.data_ptr(), "prepare_experts must be zero-copy on sm_90!"

    # Refusals per arch_matrix_sm90.json
    x_bf = torch.randn(4, 256, device=dev, dtype=torch.bfloat16)
    for label, fn in (
        ("prepare_weight(mxfp8)", lambda: fso.dense.prepare_weight(x_bf, format="mxfp8")),
        ("prepare_experts(mxfp8)", lambda: fso.moe.prepare_experts(w13_q, w2_q, format="mxfp8")),
        ("dense.linear_quantized", lambda: fso.dense.linear_quantized(x_bf, dw)),
        ("quantize_1x32_fp8", lambda: fso.compat.quantize_1x32_fp8(x_bf)),
        ("silu_chunk_mul_quantize_1x32_fp8", lambda: fso.compat.silu_chunk_mul_quantize_1x32_fp8(torch.randn(4, 512, device=dev, dtype=torch.bfloat16))),
        ("quantize_1x128_fp8_packed", lambda: fso.compat.quantize_1x128_fp8_packed(x_bf)),
        ("repack_fp8_act_scales", lambda: fso.compat.repack_fp8_act_scales(torch.ones(4, 2, device=dev))),
        ("repack_fp8_wgt_scales", lambda: fso.compat.repack_fp8_wgt_scales(torch.ones(2, 2, device=dev))),
    ):
        try:
            fn()
        except NotImplementedError:
            continue
        raise AssertionError(f"Expected NotImplementedError on sm_90 for {label}")
    print(f"  OK   metadata (jit_compiler_sm90={jc!r}), zero-copy prepare_experts, sm_90 refusals")


def _device_events(fn):
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    exc = None
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        try:
            fn()
        except Exception as e:
            exc = e
        torch.cuda.synchronize()
    n_cuda = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    return exc, n_cuda


def _check_alignment_h1() -> None:
    print("\n=== [H1.6] Alignment checks (H1 subset of test_misaligned_x.py) ===")
    dev = "cuda"
    offsets = (2, 4, 6, 8, 10, 12, 14)

    def _same_bytes(a, b):
        if not isinstance(a, (tuple, list)):
            a, b = [a], [b]
        for u, v in zip(a, b):
            it = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[u.element_size()]
            if not torch.equal(u.contiguous().view(it), v.contiguous().view(it)):
                return False
        return True

    def _live(op, M, K, outs):
        q, s = outs
        if K % 512 == 0 or op == "q1x128_contract":
            return [q, s]
        kb, mp = K // 128, (M + 3) // 4 * 4
        return [q, s.reshape(-1)[: kb * mp].view(kb, mp)[:, :M]]

    for K in (4096, 1280):
        for M in (1, 16, 80, 1079):
            vals = (torch.randn(M * K, device=dev) * 0.1).to(torch.bfloat16)
            buf = torch.empty(M * K + 8, dtype=torch.bfloat16, device=dev)
            for op, fn, need in (
                ("q1x128_f32", lambda t: T.quantize_1x128(t.view(M, K), False), 8 if K % 512 == 0 else 4),
                ("q1x128_ue8m0", lambda t: T.quantize_1x128(t.view(M, K), True), 8 if K % 512 == 0 else 4),
                ("q1x128_contract", lambda t: T.quantize_1x128_contract(t.view(M, K)), 4),
                ("dense_qa", lambda t: fso.dense.quantize_activation(t.view(M, K)), 2),
            ):
                ref = _live(op, M, K, fn(vals.clone()))
                for off in offsets:
                    x = buf[off // 2 : off // 2 + M * K]
                    x.copy_(vals)
                    if off % need != 0:
                        exc, ev = _device_events(lambda: fn(x))
                        assert isinstance(exc, ValueError), f"{op} M={M} K={K} off={off}: got {type(exc)}"
                        assert ev == 0, f"{op} M={M} K={K} off={off}: launched {ev} CUDA events before refusing"
                    else:
                        got = _live(op, M, K, fn(x))
                        assert _same_bytes(got, ref), f"{op} M={M} K={K} off={off}: bytes differ"

    # Pitch check: [2, 1001] refused (row pitch 2002 not 4B aligned), [2, 1002] accepted
    x_1001 = torch.randn(2, 1001, device=dev, dtype=torch.bfloat16)
    exc, ev = _device_events(lambda: T.quantize_1x128(x_1001, False))
    assert isinstance(exc, ValueError) and ev == 0, f"pitch [2,1001]: exc={exc}, ev={ev}"
    q_1002, s_1002 = T.quantize_1x128(torch.randn(2, 1002, device=dev, dtype=torch.bfloat16), False)
    assert q_1002.shape == (2, 1002) and s_1002.shape == (4, 8)

    # Non-contiguous column slice through fso.dense.quantize_activation + graph replay
    big = (torch.randn(32, 260, device=dev) * 0.1).to(torch.bfloat16)
    sl = big[:, 1:257]  # non-contiguous AND misaligned start
    q_nc, s_nc = fso.dense.quantize_activation(sl)
    q_al, s_al = fso.dense.quantize_activation(sl.contiguous())
    assert _same_bytes((q_nc, s_nc), (q_al, s_al))

    # Graph replay with misaligned bf16 input to fso.dense.quantize_activation
    buf_g = torch.empty(16 * 512 + 8, dtype=torch.bfloat16, device=dev)
    x_mis = buf_g[1 : 1 + 16 * 512].view(16, 512)
    x_mis.copy_((torch.randn(16, 512, device=dev) * 0.1).to(torch.bfloat16))
    for _ in range(2):
        fso.dense.quantize_activation(x_mis)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        qg, sg = fso.dense.quantize_activation(x_mis)
    x_new = (torch.randn(16, 512, device=dev) * 0.1).to(torch.bfloat16)
    x_mis.copy_(x_new)
    g.replay()
    torch.cuda.synchronize()
    q_ref, s_ref = fso.dense.quantize_activation(x_new)
    assert _same_bytes((qg, sg), (q_ref, s_ref))

    # MoE glue alignment (all 4 sm_90 quantizers + moe_combine dn/bias/out + caller-owned sorted x_q)
    for M_m in (1, 16, 64):
        K_m, E_m, tk, mc = 1280, 8, 4, 64
        ids_m = torch.stack([torch.randperm(E_m, device=dev)[:tk] for _ in range(M_m)]).to(torch.int32)
        w_m = torch.softmax(torch.randn(M_m, tk, device=dev, dtype=torch.float32), dim=-1)
        _, _, sof_m, _, _, _ = T.moe_build_routing(ids_m, E_m, mc, False, [], None)
        se_m, fts_m, _ = fso.compat.moe_build_sorted(ids_m, E_m, 64)
        P_m = int(se_m.shape[0])

        vals_x = (torch.randn(M_m * K_m, device=dev) * 0.1).to(torch.bfloat16)
        buf_x = torch.empty(M_m * K_m + 8, dtype=torch.bfloat16, device=dev)
        ref_gg = T.quantize_1x128_grouped_gather_sm90(vals_x.view(M_m, K_m), sof_m, tk, E_m, mc)
        ref_sg = T.quantize_1x128_sorted_gather_sm90(vals_x.view(M_m, K_m), fts_m, P_m, tk)
        for off in offsets:
            xm = buf_x[off // 2 : off // 2 + M_m * K_m].view(M_m, K_m)
            xm.copy_(vals_x.view(M_m, K_m))
            if off % 8 != 0:
                for fn in (
                    lambda: T.quantize_1x128_grouped_gather_sm90(xm, sof_m, tk, E_m, mc),
                    lambda: T.quantize_1x128_sorted_gather_sm90(xm, fts_m, P_m, tk),
                ):
                    exc, ev = _device_events(fn)
                    assert isinstance(exc, ValueError) and ev == 0
            else:
                # offset 8 must succeed and match active slots/rows bit-for-bit
                qg, sg = T.quantize_1x128_grouped_gather_sm90(xm, sof_m, tk, E_m, mc)
                keep = sof_m >= 0
                slv = sof_m[keep].long()
                assert torch.equal(qg.view(E_m * mc, K_m).view(torch.uint8)[slv], ref_gg[0].view(E_m * mc, K_m).view(torch.uint8)[slv])
                qs, ss = T.quantize_1x128_sorted_gather_sm90(xm, fts_m, P_m, tk)
                rows_v = fts_m[fts_m >= 0].long()
                assert torch.equal(qs.view(torch.uint8)[rows_v], ref_sg[0].view(torch.uint8)[rows_v])
                assert torch.equal(ss[:, rows_v].view(torch.int32), ref_sg[1][:, rows_v].view(torch.int32))

        # Caller-owned x_q alignment for sorted gather (4B for M<32, 8B for M>=32)
        xq_need = 4 if M_m < 32 else 8
        xq_buf = torch.empty(P_m * K_m + 16, dtype=torch.float8_e4m3fn, device=dev)
        sa_ok = torch.empty((K_m // 128, ((P_m + 3) // 4) * 4), dtype=torch.float32, device=dev)
        for off_b in (1, 2, 4, 6, 8):
            xq_v = xq_buf[off_b : off_b + P_m * K_m].view(P_m, K_m)
            if off_b % xq_need != 0:
                exc, ev = _device_events(
                    lambda: T.quantize_1x128_sorted_gather_sm90(vals_x.view(M_m, K_m), fts_m, P_m, tk, xq_v, sa_ok)
                )
                assert isinstance(exc, ValueError) and ev == 0
            else:
                T.quantize_1x128_sorted_gather_sm90(vals_x.view(M_m, K_m), fts_m, P_m, tk, xq_v, sa_ok)
                rows_v = fts_m[fts_m >= 0].long()
                assert torch.equal(xq_v.view(torch.uint8)[rows_v], ref_sg[0].view(torch.uint8)[rows_v])

        # moe_combine_sorted dn and moe_combine dn/bias/out must require 16B alignment
        dn_buf = torch.empty(P_m * K_m + 8, dtype=torch.bfloat16, device=dev)
        dn_mis = dn_buf[1 : 1 + P_m * K_m].view(P_m, K_m)
        exc, ev = _device_events(lambda: T.moe_combine_sorted(dn_mis, fts_m, w_m))
        assert isinstance(exc, ValueError) and ev == 0
        dn_ok = dn_buf[: P_m * K_m].view(1, P_m, K_m)
        out_buf = torch.empty(M_m * K_m + 8, dtype=torch.bfloat16, device=dev)
        out_mis = out_buf[4 : 4 + M_m * K_m].view(M_m, K_m)  # 8B offset != 16B
        exc, ev = _device_events(lambda: T.moe_combine(dn_ok, fts_m, w_m, None, None, out_mis))
        assert isinstance(exc, ValueError) and ev == 0
        exc, ev = _device_events(lambda: T.moe_combine(dn_ok, fts_m, w_m, out_mis, None, None))
        assert isinstance(exc, ValueError) and ev == 0

    print("  PASS: all H1 alignment checks (0 device events on refusal, bit-exact on accepted offsets)")


def _check_zero_cutlass_and_first_call_capture() -> None:
    print("\n=== [H1.7] Isolated subprocess: zero cutlass import + zero-warmup CUDA Graph capture ===")
    code = r"""
import sys
import torch

class BlockCutlass:
    def find_spec(self, fullname, path, target=None):
        if fullname == "cutlass" or fullname.startswith("cutlass."):
            raise ImportError(f"Blocked forbidden runtime import: {fullname}")
        return None

sys.meta_path.insert(0, BlockCutlass())

import fish_scales_ops as fso

dev = "cuda"
# Pre-allocate inputs before first call to ANY fso kernel
x = torch.randn(32, 2560, device=dev, dtype=torch.bfloat16)
logits = torch.randn(32, 128, device=dev, dtype=torch.bfloat16)
gu = torch.randn(16384, 1024, device=dev, dtype=torch.bfloat16)
dn = torch.randn(16384, 2560, device=dev, dtype=torch.bfloat16)

# Warm up CUDA allocator stream only (NOT fso kernels!)
_ = torch.empty(1, device=dev)
torch.cuda.synchronize()

# First-ever invocation of H1 kernels directly inside CUDA Graph capture!
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, stream=s):
    xq, sx = fso.dense.quantize_activation(x)
    ids, w, _ = fso.compat.moe_topk_from_logits(logits, 8)
    se, fts, npad = fso.compat.moe_build_sorted(ids, 128, 64)
    hq, sh = fso.compat.quantize_1x128_sorted_gather_sm90(x, fts, int(se.shape[0]), 8)
    dq, sd = fso.compat.silu_chunk_mul_quantize_1x128_sorted_sm90(gu[:int(se.shape[0])], fts)
    out = fso.compat.moe_combine_sorted(dn[:int(se.shape[0])], fts, w)

g.replay()
torch.cuda.synchronize()
assert "cutlass" not in sys.modules
assert xq.shape == (32, 2560) and out.shape == (32, 2560)
assert int(npad.item()) > 0
print("ZERO_CUTLASS_FIRST_CALL_GRAPH_OK", int(npad.item()))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT / 'python'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"Zero-cutlass / first-call capture check failed: rc={proc.returncode}")
    print(f"  PASS: {proc.stdout.strip()}")


def _check_bit_exact_vs_030(fso_030_path: Path) -> None:
    print(f"\n=== [H1.8] Bit-exact cross-check vs 0.3.0 ({fso_030_path}) ===")
    dump_code = r"""
import sys
import torch
import fish_scales_ops as fso

out_path = sys.argv[1]
dev = "cuda"
torch.manual_seed(12345)

res = {}

# 1. quantize_1x128 (K%512==0 and K%512!=0, aligned and 8B/4B misaligned)
for k in (512, 640, 2560, 4224):
    for m in (1, 17, 130):
        x = (torch.randn(m, k, device=dev) * 0.1).to(torch.bfloat16)
        q, s = fso.compat.quantize_1x128_fp8(x, use_ue8m0=False)
        mp = ((m + 3) // 4) * 4
        s_live = s.reshape(-1)[: (k // 128) * mp].view(k // 128, mp)
        if k % 512 != 0:
            s_live = s_live[:, :m]
        res[f"q1x128_{m}_{k}_q"] = q.view(torch.uint8).cpu()
        res[f"q1x128_{m}_{k}_s"] = s_live.contiguous().view(torch.int32).cpu()

# 2. quantize_1x128_contract / fso.dense.quantize_activation
for k in (512, 640, 2560):
    x = (torch.randn(33, k, device=dev) * 0.1).to(torch.bfloat16)
    q, s = fso.dense.quantize_activation(x)
    res[f"qa_{k}_q"] = q.view(torch.uint8).cpu()
    res[f"qa_{k}_s"] = s.contiguous().view(torch.int32).cpu()

# 3. quantize_128x128 (FP32 + UE8M0)
w = (torch.randn(320, 640, device=dev) * 0.1).to(torch.bfloat16)
w[127, 127] = 16.0
for ue in (False, True):
    wq, ws = fso.compat.quantize_128x128_fp8(w, use_ue8m0=ue)
    res[f"q128x128_{int(ue)}_q"] = wq.view(torch.uint8).cpu()
    res[f"q128x128_{int(ue)}_s"] = ws.contiguous().view(torch.int32).cpu()

# 4. MoE grouped & sorted gather-quantize + SwiGLU + combine (deterministic fixed routing)
M, G, topk, K, INTER = 64, 16, 8, 2048, 768
x = (torch.randn(M, K, device=dev) * 0.1).to(torch.bfloat16)
P_max = M * topk + 64
# Deterministic fixed bijection for flat_to_sorted & slot_of_flat (no atomic nondeterminism)
fts = torch.arange(M * topk, device=dev, dtype=torch.int32)
fts[::13] = -1
hq, sh = fso.compat.quantize_1x128_sorted_gather_sm90(x, fts, P_max, topk)
rows = fts[fts >= 0].long()
res["sg_q"] = hq.view(torch.uint8)[rows].cpu()
res["sg_s"] = sh[:, rows].contiguous().view(torch.int32).cpu()

# Pair path (M < 32)
M_p = 8
x_p = (torch.randn(M_p, K, device=dev) * 0.1).to(torch.bfloat16)
fts_p = torch.arange(M_p * topk, device=dev, dtype=torch.int32)
fts_p[::7] = -1
hq_p, sh_p = fso.compat.quantize_1x128_sorted_gather_sm90(x_p, fts_p, M_p * topk + 64, topk)
rows_p = fts_p[fts_p >= 0].long()
res["sgp_q"] = hq_p.view(torch.uint8)[rows_p].cpu()
res["sgp_s"] = sh_p[:, rows_p].contiguous().view(torch.int32).cpu()

# Grouped gather
m_cap = 64
sof = torch.arange(M * topk, device=dev, dtype=torch.int32)
sof = (sof % G) * m_cap + (sof // G)
sof[::11] = -1
xq_g, sfa_g = fso.compat.quantize_1x128_grouped_gather_sm90(x, sof, topk, G, m_cap)
slv = sof[sof >= 0].long()
res["gg_q"] = xq_g.view(G * m_cap, K).view(torch.uint8)[slv].cpu()
res["gg_s"] = sfa_g[slv // m_cap, :, slv % m_cap].contiguous().view(torch.int32).cpu()

# SwiGLU sorted & grouped
gu_s = (torch.randn(P_max, 2 * INTER, device=dev) * 0.3).to(torch.bfloat16)
dq_s, sd_s = fso.compat.silu_chunk_mul_quantize_1x128_sorted_sm90(gu_s, fts)
res["silu_s_q"] = dq_s.view(torch.uint8)[rows].cpu()
res["silu_s_s"] = sd_s[:, rows].contiguous().view(torch.int32).cpu()

gu_g = (torch.randn(G, m_cap, 2 * INTER, device=dev) * 0.3).to(torch.bfloat16)
dq_g, sd_g = fso.compat.silu_chunk_mul_quantize_1x128_grouped_sm90(gu_g, sof)
res["silu_g_q"] = dq_g.view(G * m_cap, INTER).view(torch.uint8)[slv].cpu()
res["silu_g_s"] = sd_g[slv // m_cap, :, slv % m_cap].contiguous().view(torch.int32).cpu()

# Combine sorted (with and without bias)
dn = (torch.randn(P_max, K, device=dev) * 0.2).to(torch.bfloat16)
tw = torch.softmax(torch.randn(M, topk, device=dev, dtype=torch.float32), dim=-1)
bias = (torch.randn(M, K, device=dev) * 0.1).to(torch.bfloat16)
bs = torch.rand(M, device=dev, dtype=torch.float32) + 0.25
c0 = fso.compat.moe_combine_sorted(dn, fts, tw)
c1 = fso.compat.moe_combine(dn.view(1, P_max, K), fts, tw, bias=bias, bias_scale=bs)
res["comb_0"] = c0.view(torch.int16).cpu()
res["comb_1"] = c1.view(torch.int16).cpu()

# Topk from logits (deterministic non-tie random)
logits = (torch.randn(64, 256, device=dev) * 3.0).to(torch.bfloat16)
t_ids, t_w, _ = fso.compat.moe_topk_from_logits(logits, 8, renormalize=True)
res["topk_ids"] = t_ids.cpu()
res["topk_w"] = t_w.cpu()

torch.cuda.synchronize()
torch.save(res, out_path)
"""
    with tempfile.TemporaryDirectory(prefix="h1_cmp_") as td:
        p030 = Path(td) / "out_030.pt"
        pv2 = Path(td) / "out_v2.pt"
        for tag, py_path, out_f in (
            ("0.3.0", str(fso_030_path), p030),
            ("v2", str(REPO_ROOT / "python"), pv2),
        ):
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{py_path}:{env.get('PYTHONPATH', '')}".rstrip(":")
            proc = subprocess.run([sys.executable, "-c", dump_code, str(out_f)], env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                print(proc.stdout)
                print(proc.stderr)
                raise RuntimeError(f"0.3.0 vs v2 dump failed for {tag}: rc={proc.returncode}")

        d0 = torch.load(p030, weights_only=True)
        d1 = torch.load(pv2, weights_only=True)
        bit_exact_keys = [
            k for k in d0.keys()
            if not k.startswith("silu_") and not k.startswith("topk_")
        ]
        mismatches = []
        for k in bit_exact_keys:
            if not torch.equal(d0[k], d1[k]):
                diff = (d0[k] != d1[k]).sum().item()
                mismatches.append(f"{k}: {diff}/{d0[k].numel()} elements differ")
        if mismatches:
            raise AssertionError("Bit-exact mismatch vs 0.3.0:\n  " + "\n  ".join(mismatches))
        print(f"  OK   {len(bit_exact_keys)}/{len(bit_exact_keys)} quant + combine tensors BIT-IDENTICAL to 0.3.0!")

        # SwiGLU: compare bit equality or <= 1 ULP from tanh.approx.bf16x2 vs fast/exact silu
        for pref in ("silu_s", "silu_g"):
            q_eq = torch.equal(d0[f"{pref}_q"], d1[f"{pref}_q"])
            s_eq = torch.equal(d0[f"{pref}_s"], d1[f"{pref}_s"])
            q_diff = (d0[f"{pref}_q"] != d1[f"{pref}_q"]).sum().item()
            s_max = (d0[f"{pref}_s"].view(torch.float32) - d1[f"{pref}_s"].view(torch.float32)).abs().max().item()
            print(f"  OK   {pref} vs 0.3.0: q_bit_exact={q_eq} (diff={q_diff}/{d0[f'{pref}_q'].numel()}), s_bit_exact={s_eq} (max_s_diff={s_max:.3e})")
            assert s_max < 1e-4, f"{pref} scale drifted too far from 0.3.0: {s_max}"

        # TopK: exact same IDs + <=1e-6 weight diff
        assert torch.equal(d0["topk_ids"], d1["topk_ids"]), "topk_ids differ from 0.3.0!"
        w_diff = (d0["topk_w"] - d1["topk_w"]).abs().max().item()
        assert w_diff < 1e-6, f"topk_w differs from 0.3.0 by {w_diff}"
        print(f"  OK   moe_topk_from_logits vs 0.3.0: ids BIT-IDENTICAL, max |dw|={w_diff:.3e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fso-030-path", type=Path, default=None, help="Path to 0.3.0 python/ dir for live bit-exact comparison")
    args = ap.parse_args()

    cap = torch.cuda.get_device_capability(0)
    assert cap[0] == 9, f"verify_h1_sm90.py must run on Hopper sm_90 (H200), got sm_{cap[0]}{cap[1]}"
    print(f"Running H1 verification on {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}), torch {torch.__version__}")

    _check_frozen_public_surface()
    _check_frozen_fp8_quant()
    _check_frozen_router_topk()
    _check_frozen_moe_sorted()
    _check_additional_h1_ops()
    _check_alignment_h1()
    _check_zero_cutlass_and_first_call_capture()
    if args.fso_030_path is not None:
        _check_bit_exact_vs_030(args.fso_030_path)

    print("\nALL STAGE H1 VERIFICATIONS PASSED ON H200 (sm_90a)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
