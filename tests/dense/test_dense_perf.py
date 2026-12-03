"""Cold-L2 MBU (decode) and Dual-Clock MFU (prefill) benchmarks for dense GEMMs vs 0.3.0."""
from __future__ import annotations

import pytest
import torch

import fish_scales_ops as fso
from tests.utils import arch as arch_utils
from tests.utils.bench import (
    BenchResult,
    GpuSpec,
    TelemetrySummary,
    TimingResult,
    format_issue_comparison_table,
    format_markdown_table,
    make_bench_result,
)
from tests.utils.subproc_030 import run_in_fso_030, run_in_fso_v2

pytestmark = [pytest.mark.perf]


def _bench_v2_dense(fso_v2, payload):
    import dataclasses as dc

    from tests.utils.bench import (
        clone_preserve_layout,
        compute_cold_rotations,
        get_gpu_spec,
        measure_copy_floor_gbps,
        time_cudagraph,
    )

    dev = torch.device("cuda:0")
    sm = int(payload["sm"])
    fmt = "bsfp8" if sm == 9 else "mxfp8"
    spec = get_gpu_spec(dev)
    copy_floor = measure_copy_floor_gbps(dev)
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    vram_budget = int(0.55 * free_bytes)

    workloads = (
        ("decode_bf16x", 1, 2560, 4096, True),
        ("decode_2b", 1, 6144, 2560, True),
        ("decode_bf16x", 16, 2560, 4096, True),
        ("prefill_2b", 2048, 6144, 2560, False),
        ("prefill_2b", 4096, 4096, 4096, False),
    )

    def _tbytes(t: torch.Tensor) -> int:
        return int(t.numel() * t.element_size())

    rows = []
    for mode_tag, m, n, k, is_mem_bound in workloads:
        mode = "bf16x" if "bf16x" in mode_tag else "2b"
        torch.manual_seed(1009 + m + n + k)
        x = (torch.randn((m, k), device=dev) * 0.25).to(torch.bfloat16)
        w = (torch.randn((n, k), device=dev) / (k ** 0.5)).to(torch.bfloat16)
        dw0 = fso_v2.dense.prepare_weight(w, format=fmt)
        del w

        w_bytes = _tbytes(dw0.weight) + _tbytes(dw0.scale)
        rot = (
            compute_cold_rotations(
                w_bytes,
                spec.l2_bytes,
                target_mult=3.0,
                min_mult=2.0,
                full_copy_bytes=w_bytes,
                vram_budget_bytes=vram_budget,
            )
            if is_mem_bound
            else compute_cold_rotations(
                w_bytes,
                spec.l2_bytes,
                target_mult=2.0,
                min_mult=2.0,
                max_r=16,
                full_copy_bytes=w_bytes,
                vram_budget_bytes=vram_budget,
            )
        )
        dws = [dw0] + [
            dc.replace(
                dw0,
                weight=clone_preserve_layout(dw0.weight),
                scale=clone_preserve_layout(dw0.scale),
            )
            for _ in range(rot - 1)
        ]

        if mode == "bf16x":
            y0 = fso_v2.dense.linear(x, dws[0])
            nbytes = _tbytes(x) + w_bytes + _tbytes(y0)
            del y0
            fns = [lambda d=dw: fso_v2.dense.linear(x, d) for dw in dws]

            def _mut(buf=x) -> None:
                buf.copy_(torch.randn_like(buf) * 0.35 + 0.05)
        else:
            xq, sx = fso_v2.dense.quantize_activation(x)
            y0 = fso_v2.dense.linear(xq, dws[0], x_scale=sx)
            nbytes = _tbytes(xq) + _tbytes(sx) + w_bytes + _tbytes(y0)
            del y0
            fns = [lambda d=dw: fso_v2.dense.linear(xq, d, x_scale=sx) for dw in dws]

            def _mut(xb=xq, sb=sx, x_src=x) -> None:
                x_new = torch.randn_like(x_src) * 0.35 + 0.05
                xqn, sxn = fso_v2.dense.quantize_activation(x_new)
                xb.copy_(xqn)
                sb.copy_(sxn)

        flops = 2.0 * m * n * k
        timing = time_cudagraph(
            fns,
            warmup_eager=5,
            warmup_graph=3,
            iters=25,
            rounds=3,
            mutate_verify_fn=_mut,
            cold_bytes=rot * w_bytes,
            l2_bytes=spec.l2_bytes,
            device=dev,
        )
        wl = f"{mode_tag}_{m}x{n}x{k}"
        rows.append(
            {
                "workload": wl,
                "timing": dc.asdict(timing),
                "flops": float(flops),
                "nbytes": float(nbytes),
                "is_mem_bound": bool(is_mem_bound),
                "case_030": {
                    "workload": wl,
                    "m": m,
                    "n": n,
                    "k": k,
                    "fmt": fmt,
                    "mode": mode,
                    "rotations": rot,
                    "seed": 1009 + m + n + k,
                },
            }
        )
        del dws
        torch.cuda.empty_cache()

    return {"spec": dc.asdict(spec), "copy_floor": float(copy_floor), "rows": rows}


def _bench_030_dense_batch(fso_030, payload):
    import dataclasses as dc
    import math
    import statistics

    dev = torch.device("cuda:0")
    out = {}
    for c in payload["cases"]:
        torch.manual_seed(c["seed"])
        m, n, k = int(c["m"]), int(c["n"]), int(c["k"])
        fmt = c["fmt"]
        mode = c["mode"]
        rot = int(c["rotations"])

        x = (torch.randn((m, k), device=dev) * 0.25).to(torch.bfloat16)
        w = (torch.randn((n, k), device=dev) / math.sqrt(k)).to(torch.bfloat16)
        dw0 = fso_030.dense.prepare_weight(w, format=fmt)
        del w

        def _clone_strided(t):
            res = torch.empty_strided(tuple(t.shape), tuple(t.stride()), dtype=t.dtype, device=t.device)
            res.copy_(t)
            return res

        dws = [dw0] + [
            dc.replace(dw0, weight=_clone_strided(dw0.weight), scale=_clone_strided(dw0.scale))
            for _ in range(rot - 1)
        ]

        if mode == "bf16x":
            fns = [lambda d=dw: fso_030.dense.linear(x, d) for dw in dws]
        else:
            xq, sx = fso_030.dense.quantize_activation(x)
            fns = [lambda d=dw: fso_030.dense.linear(xq, d, x_scale=sx) for dw in dws]

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        rounds_us = []
        with torch.cuda.stream(s):
            for _ in range(5):
                for f in fns:
                    _ = f()
            s.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                _ = [f() for f in fns]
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
        out[c["workload"]] = float(statistics.median(rounds_us))
        del dws
        torch.cuda.empty_cache()
    return out


def _timing_from_dict(d: dict) -> TimingResult:
    d2 = dict(d)
    d2["telemetry"] = TelemetrySummary(**d2["telemetry"])
    return TimingResult(**d2)


@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_dense_decode_and_prefill_perf_vs_030(fso_030_path: str | None) -> None:
    """Measure Cold-L2 MBU for decode GEMMs and Dual-Clock MFU for prefill GEMMs vs 0.3.0."""
    sm = arch_utils.current_sm_major()
    use_excl = arch_utils.is_exclusive_process_gpu()

    if use_excl:
        v2_data = run_in_fso_v2(_bench_v2_dense, {"sm": sm}, timeout_s=300.0)
    else:
        v2_data = _bench_v2_dense(fso, {"sm": sm})

    us_030_map: dict[str, float] = {}
    if fso_030_path is not None:
        us_030_map = run_in_fso_030(
            fso_030_path,
            _bench_030_dense_batch,
            {"cases": [r["case_030"] for r in v2_data["rows"]]},
            timeout_s=300.0,
        )

    spec = GpuSpec(**v2_data["spec"])
    copy_floor = float(v2_data["copy_floor"])
    results: list[BenchResult] = []
    issue_rows: list[tuple[str, str, str]] = []

    for row in v2_data["rows"]:
        wl = str(row["workload"])
        flops = float(row["flops"])
        nbytes = float(row["nbytes"])
        is_mem_bound = bool(row["is_mem_bound"])
        us_030 = us_030_map.get(wl)
        res = make_bench_result(
            wl,
            _timing_from_dict(row["timing"]),
            flops=flops,
            nbytes=nbytes,
            gpu_spec=spec,
            copy_floor_gbps=copy_floor,
            baseline_us=us_030,
        )
        res.check_physical_sanity(raise_on_alarm=True)
        results.append(res)

        if is_mem_bound:
            v2_str = f"{res.us:.1f} us ({res.gbps:.0f} GB/s)"
            r030_str = f"{us_030:.1f} us ({nbytes / (us_030 * 1e3):.0f} GB/s)" if us_030 else "—"
        else:
            v2_str = f"{res.us:.1f} us ({res.tflops:.0f} TF)"
            r030_str = f"{us_030:.1f} us ({flops / (us_030 * 1e6):.0f} TF)" if us_030 else "—"
        issue_rows.append((res.workload, r030_str, v2_str))

    print("\n" + format_markdown_table(results))
    print("\n" + format_issue_comparison_table(issue_rows))
