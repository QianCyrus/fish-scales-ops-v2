"""Cold-L2 MBU benchmarks (Spec + Copy-Floor) for SM120 MXFP8 paged decode vs 0.3.0."""
from __future__ import annotations

import math

import pytest
import torch

from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk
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
from tests.utils.inputs import make_decode_paged_inputs
from tests.utils.subproc_030 import run_in_fso_030

pytestmark = [pytest.mark.perf]


def _tensor_bytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def _bench_030_decode(fso_030, payload):
    import math as m_math
    import statistics

    from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec030

    dev = torch.device("cuda:0")
    torch.manual_seed(payload["seed"])
    b, hq, hkv, d, ps, kvl = payload["b"], payload["hq"], payload["hkv"], payload["d"], payload["ps"], payload["kvl"]
    rot = int(payload["rotations"])

    q_b = torch.randn((b, hq, d), dtype=torch.bfloat16, device=dev) * 0.5
    k_b = torch.randn((b, kvl, hkv, d), dtype=torch.bfloat16, device=dev) * 0.5
    v_b = torch.randn((b, kvl, hkv, d), dtype=torch.bfloat16, device=dev) * 0.5
    qf, qs = dec030.quantize_q_grouped(q_b, hkv)
    kc_p, k_cs, vc_p, v_cs = dec030.quantize_kv_to_paged(k_b, v_b, ps)
    del q_b, k_b, v_b
    n_p = kvl // ps
    kp0 = kc_p.reshape(b * n_p, ps, hkv, d).contiguous()
    vp0 = vc_p.reshape(b * n_p, d, hkv, ps).contiguous()
    bt = torch.arange(b * n_p, dtype=torch.int32, device=dev).reshape(b, n_p).contiguous()
    sl = torch.full((b,), kvl, dtype=torch.int32, device=dev)
    kps = [kp0] + [kp0.clone() for _ in range(rot - 1)]
    vps = [vp0] + [vp0.clone() for _ in range(rot - 1)]

    plan = dec030.plan_decode_paged(B=b, H_q=hq, H_kv=hkv, D=d, max_blocks=n_p, device=dev)
    outs = [torch.empty((b, hq, d), dtype=torch.bfloat16, device=dev) for _ in range(rot)]
    sc = 1.0 / m_math.sqrt(d)
    fns = [
        lambda kp=kps[i], vp=vps[i], o=outs[i]: plan.run(qf, qs, kp, k_cs, vp, v_cs, bt, sl, softmax_scale=sc, out=o)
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
            for _ in range(25):
                g.replay()
            e1.record(s)
            e1.synchronize()
            rounds_us.append((float(e0.elapsed_time(e1)) * 1000.0) / (25 * rot))
    torch.cuda.current_stream(dev).wait_stream(s)
    return float(statistics.median(rounds_us))


@pytest.mark.sm120
def test_decode_paged_perf_vs_030(fso_030_path: str | None) -> None:
    """Measure Cold-L2 Spec MBU and Copy-Floor MBU for paged MXFP8 decode vs 0.3.0."""
    dev = torch.device("cuda:0")
    spec = get_gpu_spec(dev)
    copy_floor = measure_copy_floor_gbps(dev)
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    vram_budget = int(0.55 * free_bytes)

    workloads = (
        (1, 32, 8, 128, 64, 4096),
        (16, 32, 8, 128, 64, 4096),
        (1, 32, 8, 256, 64, 4096),
        (16, 32, 8, 256, 64, 4096),
    )

    results: list[BenchResult] = []
    issue_rows: list[tuple[str, str, str]] = []

    for b, hq, hkv, d, ps, kvl in workloads:
        seed = 4800 + b * 19 + d
        inp = make_decode_paged_inputs(
            b, hq, hkv, d, ps, [kvl] * b, device=dev, seed=seed, shuffle_pages=False
        )
        del inp.q_bf16, inp.k_bf16, inp.v_bf16

        kv_bytes = _tensor_bytes(inp.k_pool) + _tensor_bytes(inp.v_pool)
        nbytes = float(kv_bytes + _tensor_bytes(inp.q_fp8) + b * hq * d * 2)
        rot = compute_cold_rotations(
            kv_bytes,
            spec.l2_bytes,
            target_mult=3.0,
            min_mult=2.0,
            max_r=64,
            full_copy_bytes=kv_bytes,
            vram_budget_bytes=vram_budget,
        )
        kps = [inp.k_pool] + [inp.k_pool.clone() for _ in range(rot - 1)]
        vps = [inp.v_pool] + [inp.v_pool.clone() for _ in range(rot - 1)]

        plan = dec_bk.plan_decode_paged(
            B=b, H_q=hq, H_kv=hkv, D=d, max_blocks=inp.block_table.size(1), device=dev
        )
        outs = [torch.empty((b, hq, d), dtype=torch.bfloat16, device=dev) for _ in range(rot)]
        sc = 1.0 / math.sqrt(d)
        fns = [
            lambda kp=kps[i], vp=vps[i], o=outs[i]: plan.run(
                inp.q_fp8, inp.q_scales, kp, inp.k_chan_scale, vp, inp.v_chan_scale,
                inp.block_table, inp.seq_lens, softmax_scale=sc, out=o,
            )
            for i in range(rot)
        ]

        def _mut(qb=inp.q_fp8) -> None:
            qb.copy_(torch.randn((b, hq, d), device=dev, dtype=torch.bfloat16).clamp(-448, 448).to(torch.float8_e4m3fn))

        timing = time_cudagraph(
            fns,
            warmup_eager=5,
            warmup_graph=3,
            iters=25,
            rounds=3,
            mutate_verify_fn=_mut,
            cold_bytes=rot * kv_bytes,
            l2_bytes=spec.l2_bytes,
            device=dev,
        )

        us_030 = None
        if fso_030_path is not None:
            del kps, vps
            torch.cuda.empty_cache()
            us_030 = float(
                run_in_fso_030(
                    fso_030_path,
                    _bench_030_decode,
                    {"b": b, "hq": hq, "hkv": hkv, "d": d, "ps": ps, "kvl": kvl, "rotations": rot, "seed": seed},
                )
            )
        else:
            del kps, vps

        res = make_bench_result(
            f"decode_B{b}_KV{kvl}_H{hq}_{hkv}_D{d}",
            timing,
            flops=4.0 * b * kvl * hq * d,
            nbytes=nbytes,
            gpu_spec=spec,
            copy_floor_gbps=copy_floor,
            baseline_us=us_030,
        )
        res.check_physical_sanity(raise_on_alarm=True)
        results.append(res)

        v2_str = f"{res.us:.1f} us ({res.gbps:.0f} GB/s)"
        r030_str = f"{us_030:.1f} us ({nbytes / (us_030 * 1e3):.0f} GB/s)" if us_030 else "—"
        issue_rows.append((res.workload, r030_str, v2_str))
        torch.cuda.empty_cache()

    print("\n" + format_markdown_table(results))
    print("\n" + format_issue_comparison_table(issue_rows))
