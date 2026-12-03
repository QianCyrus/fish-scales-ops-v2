"""Cold-L2 MBU (decode) and Dual-Clock MFU (prefill) benchmarks for dense GEMMs vs 0.3.0."""
from __future__ import annotations

import dataclasses

import pytest
import torch

import fish_scales_ops as fso
from tests.utils import arch as arch_utils
from tests.utils.bench import (
    BenchResult,
    clone_preserve_layout,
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


def _bench_030_dense(fso_030, payload):
    import dataclasses as dc
    import math
    import statistics

    dev = torch.device("cuda:0")
    torch.manual_seed(payload["seed"])
    m, n, k = int(payload["m"]), int(payload["n"]), int(payload["k"])
    fmt = payload["fmt"]
    mode = payload["mode"]
    rot = int(payload["rotations"])

    x = (torch.randn((m, k), device=dev) * 0.25).to(torch.bfloat16)
    w = (torch.randn((n, k), device=dev) / math.sqrt(k)).to(torch.bfloat16)
    dw0 = fso_030.dense.prepare_weight(w, format=fmt)
    del w

    def _clone_strided(t):
        out = torch.empty_strided(tuple(t.shape), tuple(t.stride()), dtype=t.dtype, device=t.device)
        out.copy_(t)
        return out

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
    return float(statistics.median(rounds_us))


@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_dense_decode_and_prefill_perf_vs_030(fso_030_path: str | None) -> None:
    """Measure Cold-L2 MBU for decode GEMMs and Dual-Clock MFU for prefill GEMMs vs 0.3.0."""
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()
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

    results: list[BenchResult] = []
    issue_rows: list[tuple[str, str, str]] = []

    for mode_tag, m, n, k, is_mem_bound in workloads:
        mode = "bf16x" if "bf16x" in mode_tag else "2b"
        torch.manual_seed(1009 + m + n + k)
        x = (torch.randn((m, k), device=dev) * 0.25).to(torch.bfloat16)
        w = (torch.randn((n, k), device=dev) / (k ** 0.5)).to(torch.bfloat16)
        dw0 = fso.dense.prepare_weight(w, format=fmt)
        del w

        w_bytes = _tensor_bytes(dw0.weight) + _tensor_bytes(dw0.scale)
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
            dataclasses.replace(
                dw0,
                weight=clone_preserve_layout(dw0.weight),
                scale=clone_preserve_layout(dw0.scale),
            )
            for _ in range(rot - 1)
        ]

        if mode == "bf16x":
            y0 = fso.dense.linear(x, dws[0])
            nbytes = _tensor_bytes(x) + w_bytes + _tensor_bytes(y0)
            del y0
            fns = [lambda d=dw: fso.dense.linear(x, d) for dw in dws]

            def _mut(buf=x) -> None:
                buf.copy_(torch.randn_like(buf) * 0.35 + 0.05)
        else:
            xq, sx = fso.dense.quantize_activation(x)
            y0 = fso.dense.linear(xq, dws[0], x_scale=sx)
            nbytes = _tensor_bytes(xq) + _tensor_bytes(sx) + w_bytes + _tensor_bytes(y0)
            del y0
            fns = [lambda d=dw: fso.dense.linear(xq, d, x_scale=sx) for dw in dws]

            def _mut(xb=xq, sb=sx, x_src=x) -> None:
                x_new = torch.randn_like(x_src) * 0.35 + 0.05
                xqn, sxn = fso.dense.quantize_activation(x_new)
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

        us_030 = None
        if fso_030_path is not None:
            us_030 = float(
                run_in_fso_030(
                    fso_030_path,
                    _bench_030_dense,
                    {"m": m, "n": n, "k": k, "fmt": fmt, "mode": mode, "rotations": rot, "seed": 1009 + m + n + k},
                )
            )

        res = make_bench_result(
            f"{mode_tag}_{m}x{n}x{k}",
            timing,
            flops=flops,
            nbytes=float(nbytes),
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

        del dws
        torch.cuda.empty_cache()

    print("\n" + format_markdown_table(results))
    print("\n" + format_issue_comparison_table(issue_rows))
