"""2-process PCIe Gen 5 P2P latency, BusBW, and MoE fused-combine overhead benchmarks on 2x RTX 5090."""
from __future__ import annotations

import json
import os
import socket
import tempfile

import pytest
import torch
import torch.distributed as dist

import fish_scales_ops as fso
from tests.utils.bench import (
    BenchResult,
    format_markdown_table,
    get_gpu_spec,
    time_cudagraph,
)

pytestmark = [pytest.mark.perf, pytest.mark.sm120, pytest.mark.multi_gpu]

PCIE5_X16_PAYLOAD_CEILING_GBPS = 55.6


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gather_cpu(obj, world_size: int):
    out = [None] * world_size
    dist.all_gather_object(out, obj)
    return out


def _make_ep2_routing(m: int, topk: int, e_local: int, rank: int, seed: int, device: torch.device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    global_ids = torch.randint(0, 2 * e_local, (m, topk), generator=g, dtype=torch.int64)
    w = torch.rand((m, topk), generator=g, dtype=torch.float32) + 0.05
    w = w / w.sum(dim=-1, keepdim=True)
    lo, hi = rank * e_local, (rank + 1) * e_local
    local_ids = torch.where((global_ids >= lo) & (global_ids < hi), global_ids - lo, torch.full_like(global_ids, -1))
    return local_ids.to(device=device, dtype=torch.int32), w.to(device=device, dtype=torch.float32)


def _worker_comm_perf(rank: int, world_size: int, port: int, out_json: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)

    import fish_scales_ops as fso_w

    comm = fso_w.comm.prepare(world_size=2, rank=rank, max_tokens=8256, hidden=2048, dtype=torch.bfloat16, device=dev)
    handles = _gather_cpu(comm.export_handle(), world_size)
    comm.connect(handles, timeout_ms=5000)

    e_local, h, inter, topk = 128, 2048, 512, 8
    gw = torch.Generator(device="cpu").manual_seed(42 + rank)
    w13 = (torch.randn((e_local, 2 * inter, h), generator=gw, dtype=torch.float32) * 0.02).to(torch.bfloat16).to(dev)
    w2 = (torch.randn((e_local, h, inter), generator=gw, dtype=torch.float32) * 0.02).to(torch.bfloat16).to(dev)
    experts = fso_w.moe.prepare_experts(w13, w2, format="mxfp8")
    del w13, w2

    def _sync_round() -> None:
        dist.barrier()

    def _time_collective(fn, mut_fn, iters: int) -> tuple[float, float | None, float | None, float | None, bool | None]:
        res = time_cudagraph(
            fn,
            warmup_eager=5,
            warmup_graph=5,
            iters=iters,
            rounds=3,
            before_round_fn=_sync_round,
            mutate_verify_fn=mut_fn,
            cold_bytes=0,
            l2_bytes=0,
            sample_telemetry=(rank == 0),
            device=dev,
        )
        both_us = _gather_cpu(res.us, world_size)
        mean_us = 0.5 * (float(both_us[0]) + float(both_us[1]))
        return mean_us, res.telemetry.sm_mhz, res.telemetry.power_w, res.telemetry.temp_c, res.replay_ok

    records: list[dict[str, object]] = []
    for m in (1, 8, 64, 512, 2048, 8192):
        iters = 80 if m <= 64 else (40 if m <= 512 else 20)
        gx = torch.Generator(device="cpu").manual_seed(100 + m + rank * 7)
        x_buf = (torch.randn((m, h), generator=gx, dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev)
        out_ar = torch.empty((m, h), dtype=torch.bfloat16, device=dev)

        def _mut_x(xb=x_buf) -> None:
            xb.mul_(0.5).add_(0.125)

        t_ar, sm_mhz, pwr_w, temp_c, rep_ok = _time_collective(
            lambda x=x_buf, o=out_ar: fso_w.comm.all_reduce(x, comm, out=o),
            _mut_x,
            iters=iters,
        )
        ar_bytes = float(m * h * 2)
        records.append({
            "workload": f"p2p_all_reduce_M{m}_H{h}",
            "us": t_ar,
            "nbytes": ar_bytes,
            "busbw_gbps": ar_bytes / (t_ar * 1e3),
            "sm_mhz": sm_mhz,
            "power_w": pwr_w,
            "temp_c": temp_c,
            "replay_ok": rep_ok,
            "notes": f"pcie5={100.0 * (ar_bytes / (t_ar * 1e3)) / PCIE5_X16_PAYLOAD_CEILING_GBPS:.1f}%",
        })

        if m % 2 == 0:
            l_rows = m // 2
            out_rs = torch.empty((l_rows, h), dtype=torch.bfloat16, device=dev)
            t_rs, sm_mhz, pwr_w, temp_c, rep_ok = _time_collective(
                lambda x=x_buf, o=out_rs: fso_w.comm.reduce_scatter(x, comm, out=o),
                _mut_x,
                iters=iters,
            )
            rs_bytes = float(l_rows * h * 2)
            records.append({
                "workload": f"p2p_reduce_scatter_M{m}_H{h}",
                "us": t_rs,
                "nbytes": rs_bytes,
                "busbw_gbps": rs_bytes / (t_rs * 1e3),
                "sm_mhz": sm_mhz,
                "power_w": pwr_w,
                "temp_c": temp_c,
                "replay_ok": rep_ok,
                "notes": f"pcie5={100.0 * (rs_bytes / (t_rs * 1e3)) / PCIE5_X16_PAYLOAD_CEILING_GBPS:.1f}%",
            })

        # Fused MoE combine+reduce (report both e2e AND dFused = t_fused - t_combine_only).
        if m <= 2048:
            hidden = (torch.randn((m, h), generator=gx, dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev)
            ids, wts = _make_ep2_routing(m, topk, e_local, rank, seed=200 + m, device=dev)
            part = fso_w.comm.moe_experts(hidden, experts, ids, wts)
            torch.cuda.synchronize(dev)

            out_comb = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
            out_far = torch.empty((m, h), dtype=torch.bfloat16, device=dev)

            def _mut_dn(dn_b=part.dn) -> None:
                dn_b.mul_(0.5).add_(0.0625)

            t_comb, _, _, _, _ = _time_collective(
                lambda p=part, o=out_comb: torch.ops.fish_scales_ops.moe_combine(p.dn, p.slot_of_flat, p.topk_w, None, None, o),
                _mut_dn,
                iters=iters,
            )
            t_far, sm_mhz, pwr_w, temp_c, rep_ok = _time_collective(
                lambda p=part, o=out_far: fso_w.comm.moe_combine_reduce(p, comm=comm, reduce_mode="all_reduce", out=o),
                _mut_dn,
                iters=iters,
            )
            dfused_ar = max(t_far - t_comb, 1e-4)
            records.append({
                "workload": f"moe_combine_reduce_AR_M{m}_H{h}",
                "us": t_far,
                "e2e_us": t_far,
                "combine_us": t_comb,
                "dfused_us": dfused_ar,
                "nbytes": ar_bytes,
                "busbw_gbps": ar_bytes / (dfused_ar * 1e3),
                "sm_mhz": sm_mhz,
                "power_w": pwr_w,
                "temp_c": temp_c,
                "replay_ok": rep_ok,
                "notes": f"e2e={t_far:.2f}us dFused={dfused_ar:.2f}us (combine={t_comb:.2f}us)",
            })

            if m % 2 == 0:
                out_frs = torch.empty((m // 2, h), dtype=torch.bfloat16, device=dev)
                t_frs, sm_mhz, pwr_w, temp_c, rep_ok = _time_collective(
                    lambda p=part, o=out_frs: fso_w.comm.moe_combine_reduce(p, comm=comm, reduce_mode="reduce_scatter", out=o),
                    _mut_dn,
                    iters=iters,
                )
                rs_bytes = float((m // 2) * h * 2)
                dfused_rs = max(t_frs - t_comb, 1e-4)
                records.append({
                    "workload": f"moe_combine_reduce_RS_M{m}_H{h}",
                    "us": t_frs,
                    "e2e_us": t_frs,
                    "combine_us": t_comb,
                    "dfused_us": dfused_rs,
                    "nbytes": rs_bytes,
                    "busbw_gbps": rs_bytes / (dfused_rs * 1e3),
                    "sm_mhz": sm_mhz,
                    "power_w": pwr_w,
                    "temp_c": temp_c,
                    "replay_ok": rep_ok,
                    "notes": f"e2e={t_frs:.2f}us dFused={dfused_rs:.2f}us (combine={t_comb:.2f}us)",
                })

            del part

    if rank == 0:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

    dist.barrier()
    comm.close()
    dist.destroy_process_group()


def test_comm_p2p_2gpu_perf() -> None:
    """Benchmark 2x RTX 5090 P2P all_reduce, reduce_scatter, and moe_combine_reduce (e2e + dFused)."""
    if not fso.comm.supported(2, device="cuda:0"):
        pytest.skip("BAR1 P2P is unavailable across visible GPUs (fso.comm.supported(2) is False)")

    spec = get_gpu_spec("cuda:0")
    port = _find_free_port()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = tf.name

    try:
        mp_ctx = torch.multiprocessing.get_context("spawn")
        mp_ctx.spawn(_worker_comm_perf, args=(2, port, out_json), nprocs=2, join=True)
        with open(out_json, "r", encoding="utf-8") as f:
            records = json.load(f)
    finally:
        if os.path.exists(out_json):
            os.remove(out_json)

    results: list[BenchResult] = []
    fused_lines: list[str] = [
        "| Workload | e2e (us) | combine (us) | dFused (us) | BusBW (GB/s) | % of 55.6 GB/s |",
        "| -------- | -------: | -----------: | ----------: | -----------: | -------------: |",
    ]
    for r in records:
        br = BenchResult(
            workload=str(r["workload"]),
            us=float(r["us"]),
            nbytes=float(r["nbytes"]),
            l2_hot=True,  # P2P collective BusBW is PCIe5-bound, not GPU HBM MBU.
            gpu_spec=spec,
            live_sm_mhz=r.get("sm_mhz"),
            power_w=r.get("power_w"),
            temp_c=r.get("temp_c"),
            busbw_gbps=float(r["busbw_gbps"]),
            replay_ok=r.get("replay_ok"),
            notes=str(r.get("notes", "")),
        )
        results.append(br)
        if "dfused_us" in r:
            bw = float(r["busbw_gbps"])
            pct = 100.0 * bw / PCIE5_X16_PAYLOAD_CEILING_GBPS
            fused_lines.append(
                f"| {r['workload']} | {r['e2e_us']:.2f} | {r['combine_us']:.2f} | {r['dfused_us']:.2f} | "
                f"{bw:.2f} | {pct:.1f}% |"
            )

    print("\n" + format_markdown_table(results))
    if len(fused_lines) > 2:
        print("\n" + "\n".join(fused_lines))
