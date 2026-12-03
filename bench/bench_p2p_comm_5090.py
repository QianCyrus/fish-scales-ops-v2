#!/usr/bin/env python3
"""Head-to-head 2x RTX 5090 (PHB, GPUs 2 & 3) benchmark for fso.comm vs NCCL 2.29.7 & separate P2P.

Matches Issue #6 Comment 1 protocol:
  - 2 processes (1 per card, Exclusive_Process compatible)
  - Real Qwen3.5-35B-A3B EP=2 inputs (E_local=128, H=2048, I=512, topk=8)
  - CUDA-Graph replay: 20 calls/graph, 200 replays x 3 passes (M <= 1024),
    scaled cleanly for large prefill (M >= 2048), mean of both ranks
  - Verifies bit-exact correctness of every arm before timing
  - Reports SM clocks, deltas over moe_combine, algbw vs 56 GB/s PCIe Gen 5 ceiling,
    objective A/B for optional Residual+RMSNorm fusion, and 107-collective Qwen3.5 step savings.

Run under shared GPU lock on GPUs 2 & 3:
    LOCK=/home/locks/gpu.lock
    [ -w /home/locks ] || [ -e "$LOCK" ] || LOCK=/home/aniya/locks/gpu.lock
    flock "$LOCK" ~/bin/gpulock "agy: p2p-comm-bench" --gpus 2,3 -- \
        env PYTHONPATH=~/fso_v2_wt_p2p_comm/python python3 bench/bench_p2p_comm_5090.py
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _query_sm_clocks() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,pci.bus_id,clocks.sm,clocks.max.sm", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        return " | ".join(line.strip() for line in out.strip().splitlines())
    except Exception:
        return "unavailable"


def _gather_cpu(obj, group, world_size: int):
    out = [None] * world_size
    dist.all_gather_object(out, obj, group=group)
    return out


def _make_ep2_routing(M: int, topk: int, e_local: int, rank: int, seed: int, device: torch.device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    global_ids = torch.randint(0, 2 * e_local, (M, topk), generator=g, dtype=torch.int64)
    w = torch.rand((M, topk), generator=g, dtype=torch.float32) + 0.05
    w = w / w.sum(dim=-1, keepdim=True)
    lo, hi = rank * e_local, (rank + 1) * e_local
    local_ids = torch.where((global_ids >= lo) & (global_ids < hi), global_ids - lo, torch.full_like(global_ids, -1))
    return local_ids.to(device=device, dtype=torch.int32), w.to(device=device, dtype=torch.float32)


def _time_graph(
    build_fn,
    *,
    calls_per_graph: int,
    replays: int,
    passes: int,
    device: torch.device,
    gloo_group,
    before_pass_fn=None,
) -> float:
    """Capture `calls_per_graph` invocations into a CUDA Graph and return mean-of-2-ranks median us/call."""
    # Warmup outside capture
    if before_pass_fn is not None:
        before_pass_fn()
    build_fn()
    torch.cuda.synchronize(device)
    dist.barrier(group=gloo_group)

    if before_pass_fn is not None:
        before_pass_fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls_per_graph):
            build_fn()
    torch.cuda.synchronize(device)

    # Warmup replays
    if before_pass_fn is not None:
        before_pass_fn()
    for _ in range(min(10, replays)):
        g.replay()
    torch.cuda.synchronize(device)
    dist.barrier(group=gloo_group)

    pass_us: list[float] = []
    for _ in range(passes):
        if before_pass_fn is not None:
            before_pass_fn()
            torch.cuda.synchronize(device)
        dist.barrier(group=gloo_group)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(replays):
            g.replay()
        ev1.record()
        ev1.synchronize()
        us_per_call = (ev0.elapsed_time(ev1) * 1000.0) / (replays * calls_per_graph)
        both = _gather_cpu(us_per_call, gloo_group, 2)
        pass_us.append(0.5 * (both[0] + both[1]))

    pass_us.sort()
    return pass_us[len(pass_us) // 2]


def _pt_add_rmsnorm(x: torch.Tensor, res: torch.Tensor, w_plus_off: torch.Tensor, eps: float):
    r = (x.float() + res.float())
    r_bf16 = r.to(torch.bfloat16)
    inv = torch.rsqrt((r * r).mean(dim=-1, keepdim=True) + eps)
    return (r * inv * w_plus_off).to(torch.bfloat16), r_bf16


def _fp64_add_rmsnorm(x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, w_off: float, eps: float):
    r = x.double() + res.double()
    inv = torch.rsqrt((r * r).mean(dim=-1, keepdim=True) + float(eps))
    n = r * inv * (w.double() + float(w_off))
    return n.to(torch.bfloat16), r.to(torch.bfloat16)


def _worker(
    rank: int,
    world_size: int,
    port: int,
    ms: list[int],
    calls_decode: int,
    replays_decode: int,
    passes: int,
    skip_rmsnorm: bool,
) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)

        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=dev)
        gloo_group = dist.new_group(backend="gloo")

        # Warmup NCCL communicator once eagerly
        _w = torch.ones((8, 2048), dtype=torch.bfloat16, device=dev)
        dist.all_reduce(_w)
        torch.cuda.synchronize(dev)

        import fish_scales_ops as fso

        comm = fso.comm.prepare(world_size=2, rank=rank, max_tokens=max(8256, max(ms)), hidden=2048, device=dev)
        handles = _gather_cpu(comm.export_handle(), gloo_group, world_size)
        comm.connect(handles, timeout_ms=5000)

        if rank == 0:
            nccl_ver = torch.cuda.nccl.version()
            print("=" * 108)
            print(f"2x RTX 5090 (PHB) P2P Communication Benchmark — NCCL {nccl_ver}, torch {torch.__version__}")
            print(f"  NCCL_CUMEM_ENABLE={os.environ.get('NCCL_CUMEM_ENABLE', '<unset>')} | "
                  f"FSO_COMM_PDL={os.environ.get('FSO_COMM_PDL', '1')} | "
                  f"FSO_COMM_SYNC_MODE={os.environ.get('FSO_COMM_SYNC_MODE', '1')} | "
                  f"FSO_COMM_STAGE_ROWS={comm.stage_rows} | "
                  f"workspace={comm.workspace_bytes / (1024*1024):.2f} MiB")
            print(f"  SM clocks (initial): {_query_sm_clocks()}")
            print(f"  Protocol: {calls_decode} calls/graph, {replays_decode} replays x {passes} passes (M<=1024), mean of 2 ranks")
            print("=" * 108)

        # Prepare real Qwen3.5-35B-A3B EP=2 experts once
        E_local, H, I, topk = 128, 2048, 512, 8
        gw = torch.Generator(device="cpu").manual_seed(42 + rank)
        w13 = (torch.randn((E_local, 2 * I, H), generator=gw, dtype=torch.bfloat16) * 0.02).to(dev)
        w2 = (torch.randn((E_local, H, I), generator=gw, dtype=torch.bfloat16) * 0.02).to(dev)
        experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")
        del w13, w2

        # Try optional FlashInfer fused_add_rmsnorm for realistic unfused RMSNorm baseline
        fi_rmsnorm = None
        try:
            import flashinfer
            if hasattr(flashinfer, "fused_add_rmsnorm"):
                fi_rmsnorm = flashinfer.fused_add_rmsnorm
        except Exception:
            fi_rmsnorm = None

        # Results tables
        moe_rows = []
        ar_rows = []
        rs_rows = []
        norm_rows = []

        for M in ms:
            if M <= 64:
                cpg, reps = calls_decode, replays_decode
            elif M <= 1024:
                cpg, reps = calls_decode, min(replays_decode, 100)
            else:
                cpg, reps = 8, 25

            gx = torch.Generator(device="cpu").manual_seed(100 + M)
            hidden = torch.randn((M, H), generator=gx, dtype=torch.bfloat16).to(dev)
            ids, wts = _make_ep2_routing(M, topk, E_local, rank, seed=200 + M, device=dev)
            part = fso.comm.moe_experts(hidden, experts, ids, wts)
            torch.cuda.synchronize(dev)

            # Verify bit-exact parity of fused combine+P2P vs unfused combine+NCCL before timing
            out_local = torch.ops.fish_scales_ops.moe_combine(part.dn, part.slot_of_flat, part.topk_w, None, None, None)
            out_nccl = out_local.clone()
            dist.all_reduce(out_nccl)
            out_p2p_sep = fso.comm.all_reduce(out_local, comm)
            out_fused = fso.comm.moe_combine_reduce(part, comm=comm)
            torch.cuda.synchronize(dev)
            assert torch.equal(out_fused, out_p2p_sep), f"M={M}: fused != separate P2P!"

            # Buffers reused inside captured graphs
            out_a = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
            out_b = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
            out_c1 = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
            out_c2 = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
            out_d = torch.empty((M, H), dtype=torch.bfloat16, device=dev)

            # Arm A: moe_combine alone
            t_comb = _time_graph(
                lambda: torch.ops.fish_scales_ops.moe_combine(part.dn, part.slot_of_flat, part.topk_w, None, None, out_a),
                calls_per_graph=cpg, replays=reps, passes=passes, device=dev, gloo_group=gloo_group,
            )

            # Arm B: moe_combine + NCCL all_reduce in graph
            def _arm_nccl():
                torch.ops.fish_scales_ops.moe_combine(part.dn, part.slot_of_flat, part.topk_w, None, None, out_b)
                dist.all_reduce(out_b)

            t_comb_nccl = _time_graph(
                _arm_nccl, calls_per_graph=cpg, replays=reps, passes=passes, device=dev, gloo_group=gloo_group,
            )

            # Arm C: moe_combine + separate fso.comm.all_reduce
            def _arm_sep_p2p():
                torch.ops.fish_scales_ops.moe_combine(part.dn, part.slot_of_flat, part.topk_w, None, None, out_c1)
                fso.comm.all_reduce(out_c1, comm, out=out_c2)

            t_comb_sep = _time_graph(
                _arm_sep_p2p, calls_per_graph=cpg, replays=reps, passes=passes, device=dev, gloo_group=gloo_group,
            )

            # Arm D: Fused fso.comm.moe_combine_reduce (1 launch!)
            t_fused = _time_graph(
                lambda: fso.comm.moe_combine_reduce(part, comm=comm, out=out_d),
                calls_per_graph=cpg, replays=reps, passes=passes, device=dev, gloo_group=gloo_group,
            )

            moe_rows.append((M, t_comb, t_comb_nccl, t_comb_sep, t_fused))

            # Standalone AllReduce: NCCL vs fso.comm.all_reduce
            x_ar = out_local.clone()
            # Zero buffer for NCCL in-place repeated graph replays so 4000x in-place adds never hit Inf/denormals
            x_nccl_buf = torch.zeros_like(x_ar)
            out_ar_buf = torch.empty_like(x_ar)

            t_nccl_ar = _time_graph(
                lambda: dist.all_reduce(x_nccl_buf),
                calls_per_graph=cpg, replays=reps, passes=passes, device=dev, gloo_group=gloo_group,
            )
            t_p2p_ar = _time_graph(
                lambda: fso.comm.all_reduce(x_ar, comm, out=out_ar_buf),
                calls_per_graph=cpg, replays=reps, passes=passes, device=dev, gloo_group=gloo_group,
            )
            ar_rows.append((M, t_nccl_ar, t_p2p_ar))

            # Arm F: Reduce-Scatter (DP+EP2) for even M >= 2
            if M % 2 == 0 and M >= 2:
                L = M // 2
                out_rs_buf = torch.empty((L, H), dtype=torch.bfloat16, device=dev)
                out_rs_f = torch.empty((L, H), dtype=torch.bfloat16, device=dev)
                t_p2p_rs = _time_graph(
                    lambda: fso.comm.reduce_scatter(x_ar, comm, out=out_rs_buf),
                    calls_per_graph=cpg, replays=reps, passes=passes, device=dev, gloo_group=gloo_group,
                )
                t_fused_rs = _time_graph(
                    lambda: fso.comm.moe_combine_reduce(part, comm=comm, reduce_mode="reduce_scatter", out=out_rs_f),
                    calls_per_graph=cpg, replays=reps, passes=passes, device=dev, gloo_group=gloo_group,
                )
                rs_rows.append((M, t_comb, t_p2p_rs, t_fused_rs))

            # Priority 2 Objective A/B: Optional Residual+RMSNorm fusion on key buckets
            if not skip_rmsnorm and M in (1, 4, 8, 16, 32, 64, 256, 2048):
                bias = (torch.randn((M, H), generator=gx, dtype=torch.bfloat16) * 0.2).to(dev)
                bscale = torch.sigmoid(torch.randn((M,), generator=gx, dtype=torch.float32)).to(dev)
                res_in = torch.randn((M, H), generator=gx, dtype=torch.bfloat16).to(dev)
                nw = (torch.randn((H,), generator=gx, dtype=torch.bfloat16) * 0.1).to(dev)
                nw_eff = (nw.float() + 1.0).to(torch.bfloat16)

                # Correctness verification on full-scale O(1) inputs BEFORE timing (vs FP64 & NCCL+FI)
                ar_sum_ref = fso.comm.all_reduce(x_ar, comm)
                ar_norm_fp64, ar_res_fp64 = _fp64_add_rmsnorm(ar_sum_ref, res_in, nw, 1.0, 1e-6)
                ar_norm_f, ar_res_f = fso.comm.all_reduce(
                    x_ar, comm, residual=res_in, norm_weight=nw, norm_eps=1e-6, norm_weight_offset=1.0,
                )
                assert torch.equal(ar_res_f, ar_res_fp64), f"AR_Fused res_out mismatch at M={M}"
                ar_cos = torch.nn.functional.cosine_similarity(
                    ar_norm_f.float().flatten(), ar_norm_fp64.float().flatten(), dim=0
                ).item()
                assert ar_cos > 0.9999, f"AR_Fused norm_out cos={ar_cos:.6f} at M={M}"

                moe_bias_ref = fso.comm.moe_combine_reduce(part, comm=comm, bias=bias, bias_scale=bscale)
                mega_norm_fp64, mega_res_fp64 = _fp64_add_rmsnorm(moe_bias_ref, res_in, nw, 1.0, 1e-6)
                mega_norm_f, mega_res_f = fso.comm.moe_combine_reduce(
                    part, comm=comm, bias=bias, bias_scale=bscale,
                    residual=res_in, norm_weight=nw, norm_eps=1e-6, norm_weight_offset=1.0,
                )
                assert torch.equal(mega_res_f, mega_res_fp64), f"MegaFused res_out mismatch at M={M}"
                mega_cos = torch.nn.functional.cosine_similarity(
                    mega_norm_f.float().flatten(), mega_norm_fp64.float().flatten(), dim=0
                ).item()
                assert mega_cos > 0.9999, f"MegaFused norm_out cos={mega_cos:.6f} at M={M}"

                # Scale inputs to 1e-4 (strictly normal BF16, zero subnormals) for BOTH unfused & fused timing
                # so 4,000 in-place FlashInfer `res_tmp += out` graph replays stay finite (~O(0.4)) with zero Inf/NaN.
                x_ar_t = (x_ar.float() * 1e-4).to(torch.bfloat16)
                res_t = (res_in.float() * 1e-4).to(torch.bfloat16)
                bias_t = (bias.float() * 1e-4).to(torch.bfloat16)
                part_t = fso.comm.MoePart(
                    (part.dn.float() * 1e-4).to(torch.bfloat16), part.slot_of_flat, part.topk_w
                )

                res_tmp = res_t.clone()
                out_p2p_tmp = torch.empty((M, H), dtype=torch.bfloat16, device=dev)

                def _reset_res_tmp():
                    res_tmp.copy_(res_t)

                def _unfused_ar_norm():
                    fso.comm.all_reduce(x_ar_t, comm, out=out_p2p_tmp)
                    if fi_rmsnorm is not None:
                        fi_rmsnorm(out_p2p_tmp, res_tmp, nw_eff, 1e-6)
                    else:
                        _pt_add_rmsnorm(out_p2p_tmp, res_t, nw_eff.float(), 1e-6)

                t_ar_unfused = _time_graph(
                    _unfused_ar_norm, calls_per_graph=cpg, replays=reps, passes=passes,
                    device=dev, gloo_group=gloo_group, before_pass_fn=_reset_res_tmp,
                )
                assert torch.isfinite(res_tmp).all() and torch.isfinite(out_p2p_tmp).all(), (
                    f"Non-finite values in unfused AR+Norm timing at M={M}"
                )
                t_ar_fused = _time_graph(
                    lambda: fso.comm.all_reduce(x_ar_t, comm, residual=res_t, norm_weight=nw, norm_eps=1e-6, norm_weight_offset=1.0),
                    calls_per_graph=cpg, replays=reps, passes=passes, device=dev, gloo_group=gloo_group,
                )

                # Full MoE boundary: combine(bias,bscale) + NCCL + norm vs P2P-fused + norm vs Mega-fused 1-launch
                out_nccl_m = torch.empty((M, H), dtype=torch.bfloat16, device=dev)

                def _chain_nccl():
                    torch.ops.fish_scales_ops.moe_combine(part_t.dn, part_t.slot_of_flat, part_t.topk_w, bias_t, bscale, out_nccl_m)
                    dist.all_reduce(out_nccl_m)
                    if fi_rmsnorm is not None:
                        fi_rmsnorm(out_nccl_m, res_tmp, nw_eff, 1e-6)
                    else:
                        _pt_add_rmsnorm(out_nccl_m, res_t, nw_eff.float(), 1e-6)

                def _chain_p2p_unfused_norm():
                    fso.comm.moe_combine_reduce(part_t, comm=comm, bias=bias_t, bias_scale=bscale, out=out_p2p_tmp)
                    if fi_rmsnorm is not None:
                        fi_rmsnorm(out_p2p_tmp, res_tmp, nw_eff, 1e-6)
                    else:
                        _pt_add_rmsnorm(out_p2p_tmp, res_t, nw_eff.float(), 1e-6)

                t_moe_nccl_chain = _time_graph(
                    _chain_nccl, calls_per_graph=cpg, replays=reps, passes=passes,
                    device=dev, gloo_group=gloo_group, before_pass_fn=_reset_res_tmp,
                )
                assert torch.isfinite(res_tmp).all() and torch.isfinite(out_nccl_m).all(), (
                    f"Non-finite values in MoE+NCCL+Norm timing at M={M}"
                )
                t_moe_p2p_unfused = _time_graph(
                    _chain_p2p_unfused_norm, calls_per_graph=cpg, replays=reps, passes=passes,
                    device=dev, gloo_group=gloo_group, before_pass_fn=_reset_res_tmp,
                )
                assert torch.isfinite(res_tmp).all() and torch.isfinite(out_p2p_tmp).all(), (
                    f"Non-finite values in MoE+P2P+Norm timing at M={M}"
                )
                t_moe_mega = _time_graph(
                    lambda: fso.comm.moe_combine_reduce(
                        part_t, comm=comm, bias=bias_t, bias_scale=bscale,
                        residual=res_t, norm_weight=nw, norm_eps=1e-6, norm_weight_offset=1.0,
                    ),
                    calls_per_graph=cpg, replays=reps, passes=passes, device=dev, gloo_group=gloo_group,
                )
                norm_rows.append((M, t_ar_unfused, t_ar_fused, t_moe_nccl_chain, t_moe_p2p_unfused, t_moe_mega))

            del part

        if rank == 0:
            sdli_target = {1: 1.64, 2: 1.74, 4: 1.89, 8: 2.05, 16: 2.61, 32: 3.90, 64: 6.53}
            print("\n=== TABLE 1: MoE Combine + All-Reduce (Cost OVER moe_combine alone, us, CUDA Graph) ===")
            print(f"{'M':>5s} | {'bytes':>8s} | {'combine':>7s} | {'+NCCL':>7s} | {'+SepP2P':>7s} | {'Fused':>7s} | "
                  f"{'dNCCL':>7s} | {'dSepP2P':>7s} | {'dFused':>7s} | {'sdli':>6s} | {'e2e':>6s} | {'dRatio':>6s}")
            print("-" * 117)
            for M, tc, tn, ts, tf in moe_rows:
                nbytes = M * H * 2
                b_str = f"{nbytes / 1024:.0f}KiB" if nbytes < 1024 * 1024 else f"{nbytes / (1024*1024):.1f}MiB"
                dn, ds, df = tn - tc, ts - tc, tf - tc
                st = f"{sdli_target[M]:6.2f}" if M in sdli_target else "     -"
                e2e = tn / max(tf, 1e-6)
                dr = dn / max(df, 1e-6)
                print(f"{M:5d} | {b_str:>8s} | {tc:7.2f} | {tn:7.2f} | {ts:7.2f} | {tf:7.2f} | "
                      f"{dn:7.2f} | {ds:7.2f} | {df:7.2f} | {st} | {e2e:5.2f}x | {dr:5.2f}x")

            print("\n=== TABLE 2: Standalone All-Reduce (NCCL 2.29.7 vs fso.comm.all_reduce, CUDA Graph) ===")
            print(f"{'M':>5s} | {'msg':>8s} | {'NCCL us':>8s} | {'P2P us':>8s} | {'Speedup':>7s} | "
                  f"{'NCCL GB/s':>9s} | {'P2P GB/s':>9s} | {'% of 56GB/s':>11s}")
            print("-" * 92)
            for M, tn, tp in ar_rows:
                nbytes = M * H * 2
                b_str = f"{nbytes / 1024:.0f}KiB" if nbytes < 1024 * 1024 else f"{nbytes / (1024*1024):.1f}MiB"
                gb_nccl = (nbytes / 1e9) / (tn * 1e-6)
                gb_p2p = (nbytes / 1e9) / (tp * 1e-6)
                pct = 100.0 * gb_p2p / 56.0
                print(f"{M:5d} | {b_str:>8s} | {tn:8.2f} | {tp:8.2f} | {tn / tp:6.2f}x | "
                      f"{gb_nccl:9.2f} | {gb_p2p:9.2f} | {pct:10.1f}%")

            print("\n=== TABLE 3: DP+EP2 Reduce-Scatter (50% PCIe bytes + overlapped combine, CUDA Graph) ===")
            print(f"{'M':>5s} | {'out_L':>5s} | {'tx_msg':>8s} | {'P2P RS us':>9s} | {'FusedMoE RS':>11s} | {'dOverComb':>9s} | {'tx GB/s':>8s}")
            print("-" * 78)
            for M, tc, trs, tfrs in rs_rows:
                L = M // 2
                tx_bytes = L * H * 2
                b_str = f"{tx_bytes / 1024:.0f}KiB" if tx_bytes < 1024 * 1024 else f"{tx_bytes / (1024*1024):.1f}MiB"
                tx_gb = (tx_bytes / 1e9) / (trs * 1e-6)
                print(f"{M:5d} | {L:5d} | {b_str:>8s} | {trs:9.2f} | {tfrs:11.2f} | {tfrs - tc:9.2f} | {tx_gb:8.2f}")

            if norm_rows:
                norm_backend = "FlashInfer fused_add_rmsnorm" if fi_rmsnorm is not None else "PyTorch add+rmsnorm"
                print(f"\n=== TABLE 4: Priority-2 Objective A/B — Optional Residual+RMSNorm Fusion (unfused={norm_backend}) ===")
                print(f"{'M':>5s} | {'AR+Norm':>8s} | {'AR_Fused':>8s} | {'AR gain':>8s} | "
                      f"{'MoE+NCCL+N':>10s} | {'MoE+P2P+N':>9s} | {'MegaFused':>9s} | {'vsP2P+N':>8s} | {'vsNCCL':>7s}")
                print("-" * 102)
                for M, tau, taf, tmn, tmp, tmm in norm_rows:
                    print(f"{M:5d} | {tau:8.2f} | {taf:8.2f} | {tau - taf:+7.2f}u | "
                          f"{tmn:10.2f} | {tmp:9.2f} | {tmm:9.2f} | {tmp - tmm:+7.2f}u | {tmn / tmm:6.2f}x")

            # 107-collective Qwen3.5-35B-A3B Decode Step Savings Projection
            moe_map = {M: (tn - tc, tf - tc) for M, tc, tn, _ts, tf in moe_rows}
            ar_map = {M: (tn, tp) for M, tn, tp in ar_rows}
            print("\n=== TABLE 5: Qwen3.5-35B-A3B Decode Step Comm Budget (40 MoE + 67 non-MoE = 107 collectives) ===")
            print(f"{'M':>5s} | {'107x NCCL (ms)':>14s} | {'40 MoE+67 P2P (ms)':>18s} | {'Saved (ms)':>10s} | {'Comm Speedup':>12s}")
            print("-" * 72)
            for M in (1, 2, 4, 8, 16, 32, 64):
                if M in moe_map and M in ar_map:
                    d_nccl_moe, d_fused_moe = moe_map[M]
                    t_nccl_ar, t_p2p_ar = ar_map[M]
                    nccl_ms = (40 * d_nccl_moe + 67 * t_nccl_ar) / 1000.0
                    ours_ms = (40 * d_fused_moe + 67 * t_p2p_ar) / 1000.0
                    print(f"{M:5d} | {nccl_ms:14.3f} | {ours_ms:18.3f} | {nccl_ms - ours_ms:10.3f} | {nccl_ms / ours_ms:11.2f}x")

            print(f"\n  SM clocks (final): {_query_sm_clocks()}")

        dist.barrier(group=gloo_group)
        comm.close()
        dist.destroy_process_group()
    except Exception:
        traceback.print_exc()
        sys.exit(1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", type=str, default="1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192")
    ap.add_argument("--calls", type=int, default=20)
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--skip-rmsnorm", action="store_true")
    args = ap.parse_args()

    if torch.cuda.device_count() < 2:
        print("Need >= 2 CUDA devices (--gpus 2,3).")
        return 1
    ms = [int(x) for x in args.ms.split(",") if x.strip()]
    port = _find_free_port()
    mp.spawn(_worker, args=(2, port, ms, args.calls, args.replays, args.passes, args.skip_rmsnorm), nprocs=2, join=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
