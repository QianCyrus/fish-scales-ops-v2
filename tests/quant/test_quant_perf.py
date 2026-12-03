"""Cold-L2 memory-bandwidth benchmarks for quantization ops vs 0.3.0."""
from __future__ import annotations

import pytest
import torch

import fish_scales_ops as fso
from tests.utils import arch as arch_utils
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
from tests.utils.subproc_030 import run_in_fso_030

pytestmark = [pytest.mark.perf]


def _tensor_bytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def _bench_030_quant(fso_030, payload):
    import statistics

    dev = torch.device("cuda:0")
    torch.manual_seed(payload["seed"])
    m, k = int(payload["m"]), int(payload["k"])
    op = payload["op"]
    rot = int(payload["rotations"])
    xs = [torch.randn((m, k), device=dev, dtype=torch.bfloat16) for _ in range(rot)]

    def _call(t):
        if op == "q1x32":
            return fso_030.compat.quantize_1x32_fp8(t)
        if op == "silu_1x32":
            return fso_030.compat.silu_chunk_mul_quantize_1x32_fp8(t)
        if op == "q1x128_packed":
            return fso_030.compat.quantize_1x128_fp8_packed(t)
        if op == "q1x128":
            return fso_030.compat.quantize_1x128_fp8(t, False)
        return fso_030.compat.quantize_128x128_fp8(t, True)

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    rounds_us = []
    with torch.cuda.stream(s):
        for _ in range(5):
            for t in xs:
                _ = _call(t)
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            _ = [_call(t) for t in xs]
        s.synchronize()
        for _ in range(3):
            g.replay()
        s.synchronize()
        for _ in range(3):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s)
            for _ in range(30):
                g.replay()
            e1.record(s)
            e1.synchronize()
            rounds_us.append((float(e0.elapsed_time(e1)) * 1000.0) / (30 * rot))
    torch.cuda.current_stream(dev).wait_stream(s)
    return float(statistics.median(rounds_us))


@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_quant_cold_l2_bandwidth_vs_030(fso_030_path: str | None) -> None:
    """Measure Cold-L2 Spec MBU and Copy-Floor MBU for quantizers vs 0.3.0."""
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()
    spec = get_gpu_spec(dev)
    copy_floor = measure_copy_floor_gbps(dev)
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    vram_budget = int(0.55 * free_bytes)

    if sm == 9:
        workloads = (
            ("q1x128", 16384, 4096),
            ("q128x128", 16384, 4096),
        )
    else:
        workloads = (
            ("q1x32", 16384, 4096),
            ("silu_1x32", 16384, 8192),
            ("q1x128_packed", 16384, 4096),
            ("q128x128", 16384, 4096),
        )

    def _call_v2(op: str, t: torch.Tensor):
        if op == "q1x32":
            return fso.compat.quantize_1x32_fp8(t)
        if op == "silu_1x32":
            return fso.compat.silu_chunk_mul_quantize_1x32_fp8(t)
        if op == "q1x128_packed":
            return fso.compat.quantize_1x128_fp8_packed(t)
        if op == "q1x128":
            return fso.compat.quantize_1x128_fp8(t, False)
        return fso.compat.quantize_128x128_fp8(t, True)

    results: list[BenchResult] = []
    issue_rows: list[tuple[str, str, str]] = []

    for op, m, k in workloads:
        torch.manual_seed(1234 + m + k)
        x0 = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
        q0, s0 = _call_v2(op, x0)
        torch.cuda.synchronize(dev)
        unit_bytes = _tensor_bytes(x0) + _tensor_bytes(q0) + _tensor_bytes(s0)
        del q0, s0

        rot = compute_cold_rotations(
            unit_bytes,
            spec.l2_bytes,
            target_mult=3.0,
            min_mult=2.0,
            full_copy_bytes=unit_bytes,
            vram_budget_bytes=vram_budget,
        )
        xs = [x0] + [x0.clone() for _ in range(rot - 1)]
        fns = [lambda inp=t, op_k=op: _call_v2(op_k, inp) for t in xs]

        def _mutate(target=xs[0]) -> None:
            target.copy_(torch.randn_like(target) * 1.5)

        timing = time_cudagraph(
            fns,
            warmup_eager=5,
            warmup_graph=3,
            iters=30,
            rounds=3,
            mutate_verify_fn=_mutate,
            cold_bytes=rot * unit_bytes,
            l2_bytes=spec.l2_bytes,
            device=dev,
        )

        us_030 = None
        if fso_030_path is not None:
            us_030 = float(
                run_in_fso_030(
                    fso_030_path,
                    _bench_030_quant,
                    {"op": op, "m": m, "k": k, "rotations": rot, "seed": 1234 + m + k},
                )
            )

        res = make_bench_result(
            f"{op}_{m}x{k}",
            timing,
            nbytes=float(unit_bytes),
            gpu_spec=spec,
            copy_floor_gbps=copy_floor,
            baseline_us=us_030,
        )
        res.check_physical_sanity(raise_on_alarm=True)
        results.append(res)

        v2_str = f"{res.us:.1f} us ({res.gbps:.0f} GB/s, {res.mbu_copy_floor_pct:.1f}% Floor)" if not res.l2_hot else f"{res.us:.1f} us"
        if us_030 is not None:
            bw_030 = unit_bytes / (us_030 * 1e3)
            r030_str = f"{us_030:.1f} us ({bw_030:.0f} GB/s)"
        else:
            r030_str = "—"
        issue_rows.append((res.workload, r030_str, v2_str))

        del xs
        torch.cuda.empty_cache()

    print("\n" + format_markdown_table(results))
    print("\n" + format_issue_comparison_table(issue_rows))
