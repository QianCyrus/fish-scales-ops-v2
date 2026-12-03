"""Dual-Clock MFU benchmarks for SM120 MXFP8 contiguous and paged prefill vs 0.3.0."""
from __future__ import annotations

import math

import pytest
import torch

from fish_scales_ops.attention.backends import (
    sm120_mxfp8 as pf_bk,
    sm120_mxfp8_paged_prefill as pp_bk,
)
from tests.utils.bench import (
    BenchResult,
    compute_cold_rotations,
    format_issue_comparison_table,
    format_markdown_table,
    get_gpu_spec,
    make_bench_result,
    measure_copy_floor_gbps,
    time_cudagraph,
)
from tests.utils.inputs import make_paged_prefill_inputs, make_prefill_inputs
from tests.utils.subproc_030 import run_in_fso_030

pytestmark = [pytest.mark.perf]


def _tensor_bytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def _bench_030_prefill(fso_030, payload):
    import math as m_math
    import statistics

    from fish_scales_ops.attention.backends import (
        sm120_mxfp8 as pf030,
        sm120_mxfp8_decode as dec030,
        sm120_mxfp8_paged_prefill as pp030,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(payload["seed"])
    kind = payload["kind"]
    rot = int(payload["rotations"])

    if kind == "contiguous":
        b, sq, hq, hkv, d, causal = (
            payload["b"], payload["s"], payload["hq"], payload["hkv"], payload["d"], payload["causal"]
        )
        q = torch.randn((b, sq, hq, d), dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn((b, sq, hkv, d), dtype=torch.bfloat16, device=dev) * 0.5
        v = torch.randn((b, sq, hkv, d), dtype=torch.bfloat16, device=dev) * 0.5
        qf, qsc = pf030.pre_quantize_q(q)
        kf0, ksc = pf030.pre_quantize_k(k)
        vf0, vsc = pf030.pre_quantize_v(v)
        del q, k, v
        kfs = [kf0] + [kf0.clone() for _ in range(rot - 1)]
        vfs = [vf0] + [vf0.clone() for _ in range(rot - 1)]
        outs = [torch.empty((b, sq, hq, d), dtype=torch.bfloat16, device=dev) for _ in range(rot)]
        sc = 1.0 / m_math.sqrt(d)
        fns = [
            lambda kf=kfs[i], vf=vfs[i], o=outs[i]: pf030.mxfp8_fwd(
                qf, qsc, kf, ksc, vf, vsc, softmax_scale=sc, causal=causal, out=o
            )
            for i in range(rot)
        ]
    else:
        b, ql, kvl, hq, hkv, d, ps = (
            payload["b"], payload["ql"], payload["kvl"], payload["hq"], payload["hkv"], payload["d"], payload["ps"]
        )
        q_full = torch.randn((b * ql, hq, d), dtype=torch.bfloat16, device=dev) * 0.5
        k_b = torch.randn((b, kvl, hkv, d), dtype=torch.bfloat16, device=dev) * 0.5
        v_b = torch.randn((b, kvl, hkv, d), dtype=torch.bfloat16, device=dev) * 0.5
        qf, qsc = pp030.quantize_q_ragged(q_full, hq)
        kc_p, kcs, vc_p, vcs = dec030.quantize_kv_to_paged(k_b, v_b, ps)
        del q_full, k_b, v_b
        n_p = kvl // ps
        kp0 = kc_p.reshape(b * n_p, ps, hkv, d).contiguous()
        vp0 = vc_p.reshape(b * n_p, d, hkv, ps).contiguous()
        qo_ind = torch.arange(0, (b + 1) * ql, ql, dtype=torch.int32, device=dev)
        kv_idx = torch.arange(b * n_p, dtype=torch.int32, device=dev)
        kv_ind = torch.arange(0, (b + 1) * n_p, n_p, dtype=torch.int32, device=dev)
        kv_last = torch.full((b,), ps, dtype=torch.int32, device=dev)
        plan = pp030.plan_paged_prefill(qo_indptr_cpu=qo_ind.cpu(), num_q_heads=hq, device=dev)
        kps = [kp0] + [kp0.clone() for _ in range(rot - 1)]
        vps = [vp0] + [vp0.clone() for _ in range(rot - 1)]
        outs = [torch.empty((b * ql, hq, d), dtype=torch.bfloat16, device=dev) for _ in range(rot)]
        sc = 1.0 / m_math.sqrt(d)
        fns = [
            lambda kp=kps[i], vp=vps[i], o=outs[i]: plan.run(
                qf, qsc, kp, kcs, vp, vcs, qo_ind, kv_idx, kv_ind, kv_last,
                softmax_scale=sc, causal=True, out=o,
            )
            for i in range(rot)
        ]

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    rounds_us = []
    with torch.cuda.stream(s):
        for _ in range(5):
            for f in fns:
                f()
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for f in fns:
                f()
        s.synchronize()
        for _ in range(3):
            g.replay()
        s.synchronize()
        for _ in range(3):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s)
            for _ in range(15):
                g.replay()
            e1.record(s)
            e1.synchronize()
            rounds_us.append((float(e0.elapsed_time(e1)) * 1000.0) / (15 * rot))
    torch.cuda.current_stream(dev).wait_stream(s)
    return float(statistics.median(rounds_us))


@pytest.mark.sm120
def test_prefill_and_paged_perf_vs_030(fso_030_path: str | None) -> None:
    """Measure Dual-Clock MFU (Boost + Live) for SM120 MXFP8 contiguous & paged prefill vs 0.3.0."""
    dev = torch.device("cuda:0")
    spec = get_gpu_spec(dev)
    copy_floor = measure_copy_floor_gbps(dev)
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    vram_budget = int(0.55 * free_bytes)

    results: list[BenchResult] = []
    issue_rows: list[tuple[str, str, str]] = []

    # 1. Contiguous prefill: B=4, S=2048, H_q=32, H_kv=8, D in {64, 128, 256}.
    for d, causal in ((64, True), (128, True), (128, False), (256, True)):
        b, s, hq, hkv = 4, 2048, 32, 8
        seed = 5100 + d + int(causal)
        inp = make_prefill_inputs(b, s, s, hq, hkv, d, device=dev, seed=seed)
        qf, qsc = pf_bk.pre_quantize_q(inp.q)
        kf0, ksc = pf_bk.pre_quantize_k(inp.k)
        vf0, vsc = pf_bk.pre_quantize_v(inp.v)
        del inp

        unit_bytes = _tensor_bytes(kf0) + _tensor_bytes(vf0)
        rot = compute_cold_rotations(
            unit_bytes, spec.l2_bytes, target_mult=2.0, min_mult=2.0, max_r=8,
            full_copy_bytes=unit_bytes, vram_budget_bytes=vram_budget,
        )
        kfs = [kf0] + [kf0.clone() for _ in range(rot - 1)]
        vfs = [vf0] + [vf0.clone() for _ in range(rot - 1)]
        outs = [torch.empty((b, s, hq, d), dtype=torch.bfloat16, device=dev) for _ in range(rot)]
        sc = 1.0 / math.sqrt(d)
        fns = [
            lambda kf=kfs[i], vf=vfs[i], o=outs[i]: pf_bk.mxfp8_fwd(
                qf, qsc, kf, ksc, vf, vsc, softmax_scale=sc, causal=causal, out=o
            )
            for i in range(rot)
        ]

        def _mut(qb=qf) -> None:
            qb.copy_(torch.randn((b, s, hq, d), device=dev, dtype=torch.bfloat16).clamp(-448, 448).to(torch.float8_e4m3fn))

        timing = time_cudagraph(
            fns, warmup_eager=5, warmup_graph=3, iters=15, rounds=3,
            mutate_verify_fn=_mut, cold_bytes=rot * unit_bytes, l2_bytes=spec.l2_bytes, device=dev,
        )
        assert timing.replay_ok is True
        flops = 4.0 * b * hq * s * s * d * (0.5 if causal else 1.0)
        nbytes = float(_tensor_bytes(qf) + unit_bytes + _tensor_bytes(outs[0]))

        us_030 = None
        if fso_030_path is not None:
            del kfs, vfs, outs
            torch.cuda.empty_cache()
            us_030 = float(
                run_in_fso_030(
                    fso_030_path,
                    _bench_030_prefill,
                    {"kind": "contiguous", "b": b, "s": s, "hq": hq, "hkv": hkv, "d": d, "causal": causal, "rotations": rot, "seed": seed},
                )
            )
        else:
            del kfs, vfs, outs

        res = make_bench_result(
            f"prefill_B{b}_S{s}_H{hq}_{hkv}_D{d}_c{int(causal)}",
            timing, flops=flops, nbytes=nbytes, gpu_spec=spec, copy_floor_gbps=copy_floor, baseline_us=us_030,
        )
        res.check_physical_sanity(raise_on_alarm=True)
        results.append(res)
        v2_str = f"{res.us:.1f} us ({res.tflops:.0f} TF)"
        r030_str = f"{us_030:.1f} us ({flops / (us_030 * 1e6):.0f} TF)" if us_030 else "—"
        issue_rows.append((res.workload, r030_str, v2_str))
        torch.cuda.empty_cache()

    # 2. Paged prefill: B=4, q_len=512, kv_len=2048, H_q=32, H_kv=8, D=128, ps=64.
    b, ql, kvl, hq, hkv, d, ps = 4, 512, 2048, 32, 8, 128, 64
    seed_p = 5500
    inp_p = make_paged_prefill_inputs([ql] * b, [kvl] * b, hq, hkv, d, ps, device=dev, seed=seed_p, shuffle_pages=False)
    del inp_p.q_list, inp_p.k_list, inp_p.v_list, inp_p.q_full
    kv_bytes = _tensor_bytes(inp_p.k_pool) + _tensor_bytes(inp_p.v_pool)
    rot_p = compute_cold_rotations(
        kv_bytes, spec.l2_bytes, target_mult=2.0, min_mult=2.0, max_r=8,
        full_copy_bytes=kv_bytes, vram_budget_bytes=vram_budget,
    )
    kps = [inp_p.k_pool] + [inp_p.k_pool.clone() for _ in range(rot_p - 1)]
    vps = [inp_p.v_pool] + [inp_p.v_pool.clone() for _ in range(rot_p - 1)]
    plan_pp = pp_bk.plan_paged_prefill(qo_indptr_cpu=inp_p.qo_indptr.cpu(), num_q_heads=hq, device=dev)
    outs_pp = [torch.empty((b * ql, hq, d), dtype=torch.bfloat16, device=dev) for _ in range(rot_p)]
    sc_p = 1.0 / math.sqrt(d)
    fns_pp = [
        lambda kp=kps[i], vp=vps[i], o=outs_pp[i]: plan_pp.run(
            inp_p.q_fp8, inp_p.q_scales, kp, inp_p.k_chan_scale, vp, inp_p.v_chan_scale,
            inp_p.qo_indptr, inp_p.paged_kv_indices, inp_p.paged_kv_indptr, inp_p.paged_kv_last_page_len,
            softmax_scale=sc_p, causal=True, out=o,
        )
        for i in range(rot_p)
    ]
    def _mut_pp(qb=inp_p.q_fp8) -> None:
        qb.copy_(torch.randn((b * ql, hq, d), device=dev, dtype=torch.bfloat16).clamp(-448, 448).to(torch.float8_e4m3fn))

    timing_pp = time_cudagraph(
        fns_pp, warmup_eager=5, warmup_graph=3, iters=15, rounds=3,
        mutate_verify_fn=_mut_pp, cold_bytes=rot_p * kv_bytes, l2_bytes=spec.l2_bytes, device=dev,
    )
    assert timing_pp.replay_ok is True
    eff_pairs = ql * (kvl - ql) + 0.5 * ql * ql
    flops_pp = 4.0 * b * hq * eff_pairs * d
    nbytes_pp = float(_tensor_bytes(inp_p.q_fp8) + kv_bytes + _tensor_bytes(outs_pp[0]))
    us_030_pp = None
    if fso_030_path is not None:
        del kps, vps, outs_pp
        torch.cuda.empty_cache()
        us_030_pp = float(
            run_in_fso_030(
                fso_030_path,
                _bench_030_prefill,
                {"kind": "paged", "b": b, "ql": ql, "kvl": kvl, "hq": hq, "hkv": hkv, "d": d, "ps": ps, "rotations": rot_p, "seed": seed_p},
            )
        )
    else:
        del kps, vps, outs_pp

    res_pp = make_bench_result(
        f"paged_prefill_B{b}_Q{ql}_KV{kvl}_D{d}",
        timing_pp, flops=flops_pp, nbytes=nbytes_pp, gpu_spec=spec, copy_floor_gbps=copy_floor, baseline_us=us_030_pp,
    )
    res_pp.check_physical_sanity(raise_on_alarm=True)
    results.append(res_pp)
    v2_pp = f"{res_pp.us:.1f} us ({res_pp.tflops:.0f} TF)"
    r030_pp = f"{us_030_pp:.1f} us ({flops_pp / (us_030_pp * 1e6):.0f} TF)" if us_030_pp else "—"
    issue_rows.append((res_pp.workload, r030_pp, v2_pp))

    print("\n" + format_markdown_table(results))
    print("\n" + format_issue_comparison_table(issue_rows))
