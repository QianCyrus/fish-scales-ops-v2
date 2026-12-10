"""Cold-L2 MBU (decode) and Dual-Clock MFU (prefill) benchmarks for MoE layer vs 0.3.0."""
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


def _bench_v2_moe(fso_v2, payload):
    import dataclasses as dc
    import math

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

    workloads = (
        ("FamB_decode", 128, 1, 8, 2048, 768, True),
        ("FamB_decode", 128, 8, 8, 2048, 768, True),
        ("FamB_decode", 128, 64, 8, 2048, 768, True),
        ("FamB_prefill", 128, 512, 8, 2048, 768, False),
        ("FamB_prefill", 128, 2048, 8, 2048, 768, False),
        ("FamC_decode", 256, 1, 8, 2048, 512, True),
        ("FamC_decode", 256, 16, 8, 2048, 512, True),
        ("FamC_prefill", 256, 512, 8, 2048, 512, False),
    )

    def _tbytes(t: torch.Tensor) -> int:
        return int(t.numel() * t.element_size())

    def _ebytes(ex) -> int:
        return _tbytes(ex.w13) + _tbytes(ex.sw13) + _tbytes(ex.w2) + _tbytes(ex.sw2)

    rows = []
    cache_key = None
    cached_ex0 = None

    for family_tag, e, m, topk, h, inter, is_mem_bound in workloads:
        torch.manual_seed(9000 + e * 7 + m + inter)
        if cache_key != (e, h, inter):
            cached_ex0 = None
            torch.cuda.empty_cache()
            w13 = (torch.randn((e, 2 * inter, h), device=dev) * 0.02).to(torch.bfloat16)
            w2 = (torch.randn((e, h, inter), device=dev) * 0.02).to(torch.bfloat16)
            if fmt == "bsfp8":
                wq13 = torch.empty((e, 2 * inter, h), dtype=torch.float8_e4m3fn, device=dev)
                sw13 = torch.empty((e, 2 * inter // 128, h // 128), dtype=torch.float32, device=dev)
                wq2 = torch.empty((e, h, inter), dtype=torch.float8_e4m3fn, device=dev)
                sw2 = torch.empty((e, h // 128, inter // 128), dtype=torch.float32, device=dev)
                for idx in range(e):
                    wq13[idx], sw13[idx] = fso_v2.gemm.fp8.quantize_128x128_fp8(w13[idx], use_ue8m0=False)
                    wq2[idx], sw2[idx] = fso_v2.gemm.fp8.quantize_128x128_fp8(w2[idx], use_ue8m0=False)
                cached_ex0 = fso_v2.moe.prepare_experts(wq13, wq2, format="bsfp8", sw13=sw13, sw2=sw2)
                del wq13, wq2, sw13, sw2
            else:
                cached_ex0 = fso_v2.moe.prepare_experts(w13, w2, format="mxfp8")
            del w13, w2
            cache_key = (e, h, inter)

        ex0 = cached_ex0
        bank_bytes = _ebytes(ex0)
        free_bytes, _ = torch.cuda.mem_get_info(dev)
        vram_budget = int(0.55 * free_bytes)

        hidden = torch.randn((m, h), device=dev, dtype=torch.bfloat16)
        ids = torch.rand((m, e), device=dev).topk(topk, dim=1).indices.to(torch.int32)
        wts = torch.softmax(torch.rand((m, topk), device=dev), dim=1).float().contiguous()
        # Capture active_experts BEFORE time_cudagraph's post-timing mutate_verify_fn overwrites `ids`!
        active_experts = float(torch.unique(ids).numel())
        per_expert_bytes = bank_bytes / float(e)
        active_w_bytes = max(1, int(math.ceil(max(1.0, active_experts) * per_expert_bytes)))

        rot = compute_cold_rotations(
            active_w_bytes,
            spec.l2_bytes,
            target_mult=2.5 if is_mem_bound else 2.0,
            min_mult=2.0,
            max_r=16,
            full_copy_bytes=bank_bytes,
            vram_budget_bytes=vram_budget,
        )
        exs = [ex0] + [
            dc.replace(
                ex0,
                w13=clone_preserve_layout(ex0.w13),
                sw13=clone_preserve_layout(ex0.sw13),
                w2=clone_preserve_layout(ex0.w2),
                sw2=clone_preserve_layout(ex0.sw2),
            )
            for _ in range(rot - 1)
        ]

        fns = [lambda ex=ex_i: fso_v2.moe.layer(hidden, ex, ids, wts) for ex_i in exs]

        def _mut(hb=hidden, idb=ids, m_v=m, e_v=e, k_v=topk) -> None:
            hb.copy_(torch.randn_like(hb) * 0.25)
            idb.copy_(torch.rand((m_v, e_v), device=dev).topk(k_v, dim=1).indices.to(torch.int32))

        iters = 20 if m <= 512 else 10
        timing = time_cudagraph(
            fns,
            warmup_eager=5,
            warmup_graph=3,
            iters=iters,
            rounds=3,
            mutate_verify_fn=_mut,
            cold_bytes=rot * active_w_bytes,
            l2_bytes=spec.l2_bytes,
            device=dev,
        )

        nbytes = active_experts * per_expert_bytes + 2.0 * m * h * 2.0
        flops = 2.0 * m * topk * (2.0 * inter * h + h * inter)
        wl = f"{family_tag}_E{e}_H{h}_I{inter}_M{m}"
        rows.append(
            {
                "workload": wl,
                "timing": dc.asdict(timing),
                "flops": float(flops),
                "nbytes": float(nbytes),
                "is_mem_bound": bool(is_mem_bound),
                "case_030": {
                    "workload": wl,
                    "e": e,
                    "m": m,
                    "topk": topk,
                    "h": h,
                    "inter": inter,
                    "fmt": fmt,
                    "rotations": rot,
                    "seed": 9000 + e * 7 + m + inter,
                },
            }
        )
        del exs
        torch.cuda.empty_cache()

    cached_ex0 = None
    torch.cuda.empty_cache()
    return {"spec": dc.asdict(spec), "copy_floor": float(copy_floor), "rows": rows}


def _bench_030_moe_batch(fso_030, payload):
    import dataclasses as dc
    import statistics

    dev = torch.device("cuda:0")
    out = {}
    cache_key = None
    cached_ex0 = None

    def _clone_strided(t):
        res = torch.empty_strided(tuple(t.shape), tuple(t.stride()), dtype=t.dtype, device=t.device)
        res.copy_(t)
        return res

    for c in payload["cases"]:
        torch.manual_seed(c["seed"])
        e, m, topk, h, inter = c["e"], c["m"], c["topk"], c["h"], c["inter"]
        fmt = c["fmt"]
        rot = int(c["rotations"])

        if cache_key != (e, h, inter):
            cached_ex0 = None
            torch.cuda.empty_cache()
            w13 = (torch.randn((e, 2 * inter, h), device=dev) * 0.02).to(torch.bfloat16)
            w2 = (torch.randn((e, h, inter), device=dev) * 0.02).to(torch.bfloat16)
            if fmt == "bsfp8":
                wq13 = torch.empty((e, 2 * inter, h), dtype=torch.float8_e4m3fn, device=dev)
                sw13 = torch.empty((e, 2 * inter // 128, h // 128), dtype=torch.float32, device=dev)
                wq2 = torch.empty((e, h, inter), dtype=torch.float8_e4m3fn, device=dev)
                sw2 = torch.empty((e, h // 128, inter // 128), dtype=torch.float32, device=dev)
                for idx in range(e):
                    wq13[idx], sw13[idx] = fso_030.gemm.fp8.quantize_128x128_fp8(w13[idx], use_ue8m0=False)
                    wq2[idx], sw2[idx] = fso_030.gemm.fp8.quantize_128x128_fp8(w2[idx], use_ue8m0=False)
                cached_ex0 = fso_030.moe.prepare_experts(wq13, wq2, format="bsfp8", sw13=sw13, sw2=sw2)
                del wq13, wq2, sw13, sw2
            else:
                cached_ex0 = fso_030.moe.prepare_experts(w13, w2, format="mxfp8")
            del w13, w2
            cache_key = (e, h, inter)

        ex0 = cached_ex0
        exs = [ex0] + [
            dc.replace(
                ex0,
                w13=_clone_strided(ex0.w13),
                sw13=_clone_strided(ex0.sw13),
                w2=_clone_strided(ex0.w2),
                sw2=_clone_strided(ex0.sw2),
            )
            for _ in range(rot - 1)
        ]

        hidden = torch.randn((m, h), device=dev, dtype=torch.bfloat16)
        ids = torch.rand((m, e), device=dev).topk(topk, dim=1).indices.to(torch.int32)
        wts = torch.softmax(torch.rand((m, topk), device=dev), dim=1).float().contiguous()
        fns = [lambda ex=ex_i: fso_030.moe.layer(hidden, ex, ids, wts) for ex_i in exs]

        iters = 20 if m <= 512 else 10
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
                for _ in range(iters):
                    g.replay()
                e1.record(s)
                e1.synchronize()
                rounds_us.append((float(e0.elapsed_time(e1)) * 1000.0) / (iters * rot))
        torch.cuda.current_stream(dev).wait_stream(s)
        out[c["workload"]] = float(statistics.median(rounds_us))
        del exs
        torch.cuda.empty_cache()
    return out


def _timing_from_dict(d: dict) -> TimingResult:
    d2 = dict(d)
    d2["telemetry"] = TelemetrySummary(**d2["telemetry"])
    return TimingResult(**d2)


@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_moe_layer_perf_vs_030(fso_030_path: str | None) -> None:
    """Measure Family B & C MoE layer Cold-L2 MBU (decode) and Dual-Clock MFU (prefill) vs 0.3.0."""
    sm = arch_utils.current_sm_major()
    use_excl = arch_utils.is_exclusive_process_gpu()

    if use_excl:
        v2_data = run_in_fso_v2(_bench_v2_moe, {"sm": sm}, timeout_s=420.0)
    else:
        v2_data = _bench_v2_moe(fso, {"sm": sm})

    us_030_map: dict[str, float] = {}
    if fso_030_path is not None:
        us_030_map = run_in_fso_030(
            fso_030_path,
            _bench_030_moe_batch,
            {"cases": [r["case_030"] for r in v2_data["rows"]]},
            timeout_s=420.0,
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
