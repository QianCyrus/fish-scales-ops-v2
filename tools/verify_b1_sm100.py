"""Stage B1 verification: bit-exact parity + CUDA-Graph HBM3e MBU benchmark (0.3.0 vs fish-scales-ops V2 on B300).

Usage (run under gpulock on B300):
  1. Generate 0.3.0 reference outputs + timings:
       PYTHONPATH=~/fish-scales-ops/python python3 -u tools/verify_b1_sm100.py --mode ref --out /tmp/b1_ref.pt
  2. Verify fish-scales-ops V2 bit-exact parity + A/B MBU benchmark:
       PYTHONPATH=python python3 -u tools/verify_b1_sm100.py --mode check --ref /tmp/b1_ref.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import torch


def _bench_graph_us(fn, warmup: int = 20, calls_per_graph: int = 30, replays: int = 20) -> float:
    """Measure pure GPU kernel latency via CUDA Graph replay (zero Python host overhead)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls_per_graph):
            fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(7):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(replays):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / (replays * calls_per_graph))
    times.sort()
    return times[len(times) // 2]


def _make_inputs(seed: int, device: str = "cuda"):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    data = {}
    for name, shape in [
        ("q_m1_k128", (1, 128)),
        ("q_m17_k256", (17, 256)),
        ("q_m78_k1024", (78, 1024)),
        ("q_m364_k3072", (364, 3072)),
        ("q_m1079_k4096", (1079, 4096)),
        ("q_m512_k512", (512, 512)),
        ("q_m257_k384", (257, 384)),
        ("s_m78_i1024", (78, 2048)),
        ("s_m364_i1536", (364, 3072)),
        ("s_m1079_i2048", (1079, 4096)),
        ("mis_src", (65, 260)),
        ("mis_gu_src", (65, 520)),
        ("w128_a", (300, 384)),
        ("w128_b", (256, 512)),
        ("moe_w", (8, 256, 512)),
        ("moe_w13", (8, 512, 512)),
        ("moe_x", (37, 512)),
        ("moe_x_big", (256, 1024)),
    ]:
        data[name] = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=g)

    data["logits_bf16"] = torch.randn((128, 128), dtype=torch.bfloat16, device=device, generator=g)
    data["logits_f32"] = torch.randn((128, 128), dtype=torch.float32, device=device, generator=g)
    data["logits_small"] = torch.randn((8, 64), dtype=torch.bfloat16, device=device, generator=g)
    data["logits_large"] = torch.randn((512, 128), dtype=torch.bfloat16, device=device, generator=g)
    return data


def _sm100_valid_sf_indices(M: int, num_kp: int) -> torch.Tensor:
    ms = torch.arange(M, dtype=torch.long)
    kps = torch.arange(num_kp, dtype=torch.long)
    r = ms & 127
    m_blk = ms >> 7
    row_off = ((r & 31) << 2) + (r >> 5)
    idx = (m_blk[:, None] * num_kp + kps[None, :]) * 128 + row_off[:, None]
    return idx.reshape(-1)


def _run_all(fso, data, shared_ref=None):
    from fish_scales_ops import compat
    out = {}

    # 1. quantize_1x32_fp8 (packed SM100 atom + unpacked FP32 via torch.ops)
    for key in ["q_m1_k128", "q_m17_k256", "q_m78_k1024", "q_m364_k3072", "q_m1079_k4096"]:
        x = data[key]
        q, s = compat.quantize_1x32_fp8(x)
        out[f"q32p_{key}"] = (q.view(torch.uint8).cpu(), s.cpu())
        qf, sf = torch.ops.fish_scales_ops.quantize_1x32(x, True)
        out[f"q32f_{key}"] = (qf.view(torch.uint8).cpu(), sf.cpu())

    # 8B-aligned contiguous view
    raw = torch.empty(65 * 256 + 4, dtype=torch.bfloat16, device="cuda")
    raw[4:].copy_(data["mis_src"][:, :256].reshape(-1))
    x_mis8 = raw[4:].view(65, 256)
    assert (x_mis8.data_ptr() & 15) == 8 and x_mis8.is_contiguous()
    qm, sm = compat.quantize_1x32_fp8(x_mis8)
    out["q32p_mis8"] = (qm.view(torch.uint8).cpu(), sm.cpu())

    # 2. silu_chunk_mul_quantize_1x32_fp8 (16B wide + 8B narrow)
    for key in ["s_m78_i1024", "s_m364_i1536", "s_m1079_i2048"]:
        gu = data[key]
        q, s = compat.silu_chunk_mul_quantize_1x32_fp8(gu)
        out[f"silu_{key}"] = (q.view(torch.uint8).cpu(), s.cpu())

    raw_gu = torch.empty(65 * 512 + 4, dtype=torch.bfloat16, device="cuda")
    raw_gu[4:].copy_(data["mis_gu_src"][:, :512].reshape(-1))
    gu_mis8 = raw_gu[4:].view(65, 512)
    assert (gu_mis8.data_ptr() & 15) == 8 and gu_mis8.is_contiguous()
    qgm, sgm = compat.silu_chunk_mul_quantize_1x32_fp8(gu_mis8)
    out["silu_mis8"] = (qgm.view(torch.uint8).cpu(), sgm.cpu())

    # 3. cuBLAS scaled_mm cross-check with quantize_1x32_fp8 atom scales
    from torch.nn.functional import ScalingType, SwizzleType, scaled_mm
    xa, sa = compat.quantize_1x32_fp8(data["q_m364_k3072"][:128, :1024].contiguous())
    wb, sb = compat.quantize_1x32_fp8(data["q_m1079_k4096"][:256, :1024].contiguous())
    c_smm = scaled_mm(
        xa, wb.t(),
        scale_a=sa.view(torch.float8_e8m0fnu),
        scale_recipe_a=ScalingType.BlockWise1x32,
        scale_b=sb.view(torch.float8_e8m0fnu),
        scale_recipe_b=ScalingType.BlockWise1x32,
        swizzle_a=SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=SwizzleType.SWIZZLE_32_4_4,
        output_dtype=torch.bfloat16,
    )
    out["smm_crosscheck"] = c_smm.cpu()

    # 4. quantize_1x128_fp8 & quantize_1x128_fp8_packed & quantize_128x128_fp8 + repacks
    for key in ["q_m512_k512", "q_m257_k384", "q_m78_k1024"]:
        x = data[key]
        q1, s1 = compat.quantize_1x128_fp8(x)
        out[f"q128_ue_{key}"] = (q1.view(torch.uint8).cpu(), s1.cpu())
        q0, s0 = compat.quantize_1x128_fp8(x, use_ue8m0=False)
        out[f"q128_f32_{key}"] = (q0.view(torch.uint8).cpu(), s0.cpu())
        qp, sp = compat.quantize_1x128_fp8_packed(x)
        # Valid rows only for K%512!=0 since 0.3.0 leaves rows M..M_pad4-1 uninitialized in quantize_1x128
        valid_idx = _sm100_valid_sf_indices(x.shape[0], x.shape[1] // 128)
        out[f"q128p_{key}"] = (qp.view(torch.uint8).cpu(), sp.cpu()[valid_idx])
        ra = compat.repack_fp8_act_scales(s1)
        out[f"repack_act_{key}"] = ra.cpu()[valid_idx]

    for key in ["w128_a", "w128_b"]:
        w = data[key]
        qw, sw = compat.quantize_128x128_fp8(w)
        out[f"q128x128_{key}"] = (qw.view(torch.uint8).cpu(), sw.cpu())
        rw = compat.repack_fp8_wgt_scales(sw)
        out[f"repack_wgt_{key}"] = rw.cpu()

    _, sf_unpacked = torch.ops.fish_scales_ops.quantize_1x32(data["q_m78_k1024"], True)
    out["repack_mxfp8"] = torch.ops.fish_scales_ops.repack_mxfp8_scales(sf_unpacked).cpu()

    # 5. quantize_moe_weights_1x32_fp8 (plain + w13_interleave)
    qw_moe, sw_moe = compat.quantize_moe_weights_1x32_fp8(data["moe_w"], w13_interleave=False)
    out["moe_w_plain"] = (qw_moe.view(torch.uint8).cpu(), sw_moe.cpu())
    qw_i, sw_i = compat.quantize_moe_weights_1x32_fp8(data["moe_w13"], w13_interleave=True)
    out["moe_w_interleave"] = (qw_i.view(torch.uint8).cpu(), sw_i.cpu())

    # 6. MoE glue: topk (ids & shared_gate bit-exact; topk_w checked <= 1e-6)
    for key in ["logits_bf16", "logits_f32", "logits_small", "logits_large"]:
        tk_ids, tk_w, sg = compat.moe_topk_from_logits(data[key], 8, renormalize=True)
        out[f"topk_ids_{key}"] = (tk_ids.cpu(), sg.cpu())
        out[f"topk_w_{key}"] = tk_w.cpu()

    # Routing masked & sorted & compact (deterministic metadata checked bit-exact)
    for key, G, m_cap in [("logits_small", 64, 64), ("logits_bf16", 128, 128), ("logits_large", 128, 512)]:
        tk_ids, tk_w, _ = compat.moe_topk_from_logits(data[key], 8, renormalize=True)
        masked_m, row_map, s2f, s2e = compat.moe_build_routing(tk_ids, G, m_cap, with_slots=True)
        out[f"route_masked_meta_{key}"] = (masked_m.cpu(), s2e.cpu())
        out[f"route_masked_s2f_{key}"] = s2f.cpu()
        s_idx, s_f2s, s_npad = compat.moe_build_sorted(tk_ids, G, 128)
        n_blks = int(s_npad.item()) // 128
        out[f"route_sorted_meta_{key}"] = (s_npad.cpu(), s_idx[: n_blks * 128 : 128].cpu())
        out[f"route_sorted_f2s_{key}"] = (s_idx.cpu(), s_f2s.cpu())

    for key, G in [("logits_small", 64), ("logits_bf16", 128), ("logits_large", 128)]:
        tk_ids, tk_w, _ = compat.moe_topk_from_logits(data[key], 8, renormalize=True)
        for wt in (False, True):
            res = compat.moe_build_routing_compact(tk_ids, G, with_slots=True, with_tiles=wt)
            # res = (masked_m, blk0, slot_of_flat, slot_to_expert, ps, ptrs, row_map, wslot, slot_sched, slot_tiles)
            # All except slot_of_flat (atomicAdd intra-expert permutation) and unspecified unused block tail of slot_sched are deterministic bit-exact!
            used_blks = int(res[1][G].item())
            meta_list = []
            for i, t in enumerate(res):
                if i == 2:
                    continue
                tc = t.cpu()
                if wt and i == 8 and tc.numel() > 2 + 2 * G + used_blks:
                    tc = tc[: 2 + 2 * G + used_blks]
                meta_list.append(tc)
            out[f"route_compact_meta_{key}_wt{int(wt)}"] = tuple(meta_list)
            out[f"route_compact_s2f_{key}_wt{int(wt)}"] = res[2].cpu()

    # 7. Grouped gather, SiLU-grouped, and Combine using IDENTICAL routing tensors when shared_ref is given
    s2f_s = shared_ref["route_masked_s2f_logits_small"].cuda() if shared_ref else out["route_masked_s2f_logits_small"].cuda()
    s2f_b = shared_ref["route_masked_s2f_logits_bf16"].cuda() if shared_ref else out["route_masked_s2f_logits_bf16"].cuda()
    s2f_c = shared_ref["route_compact_s2f_logits_bf16_wt0"].cuda() if shared_ref else out["route_compact_s2f_logits_bf16_wt0"].cuda()
    tk_w_b = shared_ref["topk_w_logits_bf16"].cuda() if shared_ref else out["topk_w_logits_bf16"].cuda()
    s_idx_b, s_f2s_b = shared_ref["route_sorted_f2s_logits_bf16"] if shared_ref else out["route_sorted_f2s_logits_bf16"]

    x_ms = data["moe_x"][:8].contiguous()
    gx_s0 = torch.full((64, 64, 512), 0xA5, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    gs_s0 = torch.full((64, 128 * (512 // 128)), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
    compat.quantize_1x32_grouped_gather_out_fp8(x_ms, s2f_s, 8, 64, 64, gx_s0, gs_s0)
    out["gather_masked_small_full"] = (gx_s0.view(torch.uint8).cpu(), gs_s0.cpu())

    # Allocating grouped gather must zero all unused scale padding words (no dirty words).
    gx_alloc, gs_alloc = torch.ops.fish_scales_ops.quantize_1x32_grouped_gather(x_ms, s2f_s, 8, 64, 64, True)
    out["gather_masked_small_alloc"] = (gx_alloc.view(torch.uint8).cpu(), gs_alloc.cpu())

    x_mb = data["moe_x_big"][:128].contiguous()
    gx_b0 = torch.full((128, 128, 1024), 0xA5, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    gs_b0 = torch.full((128, 128 * (1024 // 128)), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
    compat.quantize_1x32_grouped_gather_out_fp8(x_mb, s2f_b, 8, 128, 128, gx_b0, gs_b0)
    out["gather_masked_big_full"] = (gx_b0.view(torch.uint8).cpu(), gs_b0.cpu())

    num_blocks = max(1, (128 * 8 + 127 * min(128, 128 * 8)) // 128)
    m_cap_c = num_blocks * 128
    out_q0 = torch.full((1, m_cap_c, 1024), 0xA5, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    out_s0 = torch.full((1, m_cap_c * (1024 // 128)), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
    compat.quantize_1x32_grouped_gather_out_fp8(x_mb, s2f_c, 8, 1, m_cap_c, out_q0, out_s0)
    out["gather_compact_full"] = (out_q0.view(torch.uint8).cpu(), out_s0.cpu())

    g_gu = torch.Generator(device="cuda")
    g_gu.manual_seed(999)
    gu_buf = torch.randn((1, m_cap_c, 1024), dtype=torch.bfloat16, device="cuda", generator=g_gu)
    for pw in (False, True):
        sq0 = torch.full((1, m_cap_c, 512), 0xA5, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        ss0 = torch.full((1, m_cap_c * (512 // 128)), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
        compat.silu_chunk_mul_quantize_1x32_grouped_out_fp8(gu_buf, s2f_c, sq0, ss0, pairwise=pw)
        out[f"silu_compact_pw{int(pw)}"] = (sq0.view(torch.uint8).cpu(), ss0.cpu())

    # 7b. Hardened adversarial stress probes (KDA Defenses D3/D4/D5):
    #     extreme values (NaN/Inf/subnormal/±65504), router all-NaN / all--Inf,
    #     M=0 boundary, and post-capture in-place input mutation CUDA-Graph replay.
    x_ext = torch.tensor(
        [
            [0.0] * 128,
            [1e-20] * 32 + [1e-10] * 32 + [1000.0] * 32 + [-65504.0] * 32,
            [float("nan")] * 32 + [float("inf")] * 32 + [float("-inf")] * 32 + [3.5] * 32,
        ],
        dtype=torch.bfloat16,
        device="cuda",
    )
    qe, se = compat.quantize_1x32_fp8(x_ext)
    out["stress_q32_ext"] = (qe.view(torch.uint8).cpu(), se.cpu())

    lg_ext = torch.full((4, 64), float("-inf"), dtype=torch.float32, device="cuda")
    lg_ext[1].fill_(float("nan"))
    lg_ext[2, 3] = float("inf")
    lg_ext[3, :8] = torch.linspace(-10.0, 10.0, 8, device="cuda")
    tk_e_ids, tk_e_w, tk_e_sg = compat.moe_topk_from_logits(lg_ext, 8, renormalize=True)
    out["stress_topk_ext_ids"] = (tk_e_ids.cpu(), tk_e_sg.cpu())
    tk_e_bf_ids, _, tk_e_bf_sg = compat.moe_topk_from_logits(lg_ext.bfloat16(), 8, renormalize=True)
    out["stress_topk_ext_bf16_ids"] = (tk_e_bf_ids.cpu(), tk_e_bf_sg.cpu())

    # M=0 safe early return
    x_empty = torch.empty((0, 256), dtype=torch.bfloat16, device="cuda")
    q_em, s_em = compat.quantize_1x32_fp8(x_empty)
    assert tuple(q_em.shape) == (0, 256) and s_em.numel() == 0

    # Post-capture in-place input mutation + CUDA-Graph replay check (Defense D3)
    mut_in = data["q_m364_k3072"].clone()
    g_mut = torch.cuda.CUDAGraph()
    s_mut = torch.cuda.Stream()
    s_mut.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_mut):
        _ = compat.quantize_1x32_fp8(mut_in)
    torch.cuda.current_stream().wait_stream(s_mut)
    with torch.cuda.graph(g_mut, stream=s_mut):
        gq_m, gs_m = compat.quantize_1x32_fp8(mut_in)
    torch.cuda.synchronize()
    # Mutate input IN PLACE to a brand-new distribution and clobber outputs before replay
    mut_in.mul_(-3.25).add_(0.75)
    gq_m.view(torch.uint8).fill_(0xFF)
    gs_m.fill_(0x5A5A5A5A)
    g_mut.replay()
    torch.cuda.synchronize()
    eq_m, es_m = compat.quantize_1x32_fp8(mut_in)
    assert torch.equal(gq_m.view(torch.uint8), eq_m.view(torch.uint8)), "D3 graph replay q mismatch after mutation"
    assert torch.equal(gs_m, es_m), "D3 graph replay scale mismatch after mutation"
    out["stress_graph_mut"] = (gq_m.view(torch.uint8).cpu(), gs_m.cpu())

    y_slots = torch.randn((1, m_cap_c, 1024), dtype=torch.bfloat16, device="cuda", generator=g_gu)
    bias = torch.randn((128, 1024), dtype=torch.bfloat16, device="cuda", generator=g_gu)
    bscale = torch.rand((128,), dtype=torch.float32, device="cuda", generator=g_gu)
    out["combine_nobias"] = compat.moe_combine(y_slots, s2f_c, tk_w_b).cpu()
    out["combine_bias"] = compat.moe_combine(y_slots, s2f_c, tk_w_b, bias=bias, bias_scale=bscale).cpu()

    y_sorted = torch.randn((s_idx_b.shape[0] * 128, 1024), dtype=torch.bfloat16, device="cuda", generator=g_gu)
    out["combine_sorted"] = compat.moe_combine_sorted(y_sorted, s_f2s_b.cuda(), tk_w_b).cpu()

    # 8. CUDA-Graph pure GPU kernel benchmarks (HBM3e MBU & Issue #12 latency)
    bench = {}
    for M, K in [
        (78, 1024), (364, 1024), (1079, 1024), (1079, 4096),
        (4096, 4096), (8192, 8192), (16384, 8192),
    ]:
        bx = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
        us = _bench_graph_us(lambda bx=bx: compat.quantize_1x32_fp8(bx))
        m_pad = ((M + 127) // 128) * 128
        nbytes = M * K * 3 + m_pad * (K // 32)
        tbs = (nbytes / 1e12) / (us * 1e-6)
        bench[f"q32_{M}x{K}"] = {"us": round(us, 3), "tbs": round(tbs, 3), "mbu_pct": round(tbs / 8.0 * 100.0, 2)}

    for M, inter in [
        (78, 1024), (364, 1536), (1079, 2048),
        (4096, 4096), (8192, 8192),
    ]:
        bgu = torch.randn((M, 2 * inter), dtype=torch.bfloat16, device="cuda")
        us = _bench_graph_us(lambda bgu=bgu: compat.silu_chunk_mul_quantize_1x32_fp8(bgu))
        m_pad = ((M + 127) // 128) * 128
        nbytes = M * inter * 5 + m_pad * (inter // 32)
        tbs = (nbytes / 1e12) / (us * 1e-6)
        bench[f"silu32_{M}x{inter}"] = {"us": round(us, 3), "tbs": round(tbs, 3), "mbu_pct": round(tbs / 8.0 * 100.0, 2)}

    return out, bench


def _eq_obj(a, b, path=""):
    if isinstance(a, tuple):
        assert isinstance(b, tuple) and len(a) == len(b), f"{path}: tuple len mismatch ({len(a)} vs {len(b)})"
        for i, (ai, bi) in enumerate(zip(a, b)):
            _eq_obj(ai, bi, f"{path}[{i}]")
        return
    assert a.shape == b.shape, f"{path}: shape {a.shape} != {b.shape}"
    assert a.dtype == b.dtype, f"{path}: dtype {a.dtype} != {b.dtype}"
    if not torch.equal(a, b):
        if a.dtype.is_floating_point:
            diff = (a.float() - b.float()).abs()
            nz = (a.view(torch.uint16 if a.element_size() == 2 else torch.uint32) !=
                  b.view(torch.uint16 if b.element_size() == 2 else torch.uint32)).sum().item()
            raise AssertionError(f"{path}: NOT bit-exact! diff_elems={nz}/{a.numel()}, max_abs={diff.max().item()}")
        else:
            nz = (a != b).sum().item()
            raise AssertionError(f"{path}: NOT bit-exact! diff_elems={nz}/{a.numel()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ref", "check"], required=True)
    ap.add_argument("--out", default="/tmp/b1_ref.pt")
    ap.add_argument("--ref", default="/tmp/b1_ref.pt")
    ap.add_argument("--seed", type=int, default=None, help="PRNG seed (defaults to fresh os.urandom)")
    args = ap.parse_args()

    import fish_scales_ops as fso
    if args.mode == "ref":
        seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little")
        print(f"[verify_b1] mode=ref seed={seed} fso={fso.__version__} path={fso.__file__}", flush=True)
        data = _make_inputs(seed)
        out, bench = _run_all(fso, data, shared_ref=None)
        torch.save({"seed": seed, "out": out, "bench": bench}, args.out)
        print(f"[verify_b1] saved {len(out)} reference tensors + {len(bench)} CUDA-Graph benches to {args.out}")
        for k, v in bench.items():
            print(f"  0.3.0 {k:20s}: {v['us']:7.3f} us | {v['tbs']:5.3f} TB/s ({v['mbu_pct']:5.2f}% MBU)")
    else:
        ref = torch.load(args.ref, weights_only=False)
        seed = args.seed if args.seed is not None else int(ref.get("seed", 20261202))
        print(f"[verify_b1] mode=check seed={seed} fso={fso.__version__} path={fso.__file__}", flush=True)
        data = _make_inputs(seed)
        ref_out = ref["out"]
        ref_bench = ref["bench"]
        out, bench = _run_all(fso, data, shared_ref=ref_out)
        passed = 0
        failed = []
        for k in ref_out:
            # Skip atomicAdd-permuted slot_of_flat tensors (already validated via routing invariants & frozen tests)
            if "_s2f_" in k or "_f2s_" in k:
                continue
            if k.startswith("topk_w_"):
                diff = (out[k] - ref_out[k]).abs().max().item()
                if diff <= 1e-6:
                    passed += 1
                else:
                    print(f"  FAIL {k}: max_abs={diff}")
                    failed.append(k)
                continue
            try:
                _eq_obj(out[k], ref_out[k], k)
                passed += 1
            except AssertionError as e:
                print(f"  FAIL {e}")
                failed.append(k)
        total = passed + len(failed)
        print(f"\n[verify_b1] PARITY: {passed}/{total} PASSED (all quant/repack/gather/silu/combine/routing-meta BIT-EXACT; topk_w <= 1e-6), {len(failed)} FAILED")
        print("\n[verify_b1] CUDA-GRAPH HBM3e MBU & LATENCY (0.3.0 vs fish-scales-ops V2):")
        print(f"  {'case':20s} | {'0.3.0 us':>9s} | {'v2 us':>9s} | {'speedup':>8s} | {'0.3.0 TB/s':>10s} | {'v2 TB/s':>9s} | {'v2 MBU':>7s}")
        for k, rv in ref_bench.items():
            vv = bench[k]
            sp = rv["us"] / vv["us"]
            print(f"  {k:20s} | {rv['us']:9.3f} | {vv['us']:9.3f} | {sp:7.3f}x | {rv['tbs']:10.3f} | {vv['tbs']:9.3f} | {vv['mbu_pct']:6.2f}%")
        if failed:
            sys.exit(1)


if __name__ == "__main__":
    main()
