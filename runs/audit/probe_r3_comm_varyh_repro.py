"""Focused Hardware Repro for Varying-H Ring-Slot Collision Race in comm_p2p.py.

Math:
  P2PComm prepared with hidden=2048, stage_rows=512, max_ctas=128 (slot_rows_per_cta=4).
  comm_p2p.py:994 computes slot_bytes = stage_rows * (H * 2) dynamically from the call's H:
    - Call 1 (H=2048, M=2560 = 5 chunks -> ep=1..5; final chunk ep=5 -> slot = 5 & 3 = 1):
      slot_off = 1 * (512 * 4096) = 2,097,152 B (2 MiB).
    - Call 2 (H=1024, M=512 = 1 chunk -> ep=6 -> slot = 6 & 3 = 2):
      slot_off = 2 * (512 * 2048) = 2,097,152 B (2 MiB) -> 100% OVERLAPS CALL 1's LIVE SLOT 1!

  In a CUDA Graph (zero Python launch gap), when Rank 0 finishes Call 1's drain slightly
  before Rank 1 finishes draining Call 1's 4-row RMSNorm (naturally or under realistic
  rank jitter / tiny concurrent stream work), Rank 0 launches Call 2 and BAR1-writes
  -100.0 straight into Rank 1's still-live Call 1 slot 1 buffer!
"""
from __future__ import annotations

import os
import sys
import traceback

import torch
import torch.multiprocessing as mp
import fish_scales_ops as fso


def _sync(qs, qr, val=None):
    qs.put(val)
    return qr.get()


def _worker(rank: int, q01, q10, res_q):
    qs, qr = (q01, q10) if rank == 0 else (q10, q01)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    logs = []
    try:
        comm = fso.comm.prepare(
            world_size=2, rank=rank, max_tokens=2560, hidden=2048,
            dtype=torch.bfloat16, device=dev, stage_rows=512,
        )
        mh = comm.export_handle()
        ph = _sync(qs, qr, mh)
        comm.connect([mh, ph] if rank == 0 else [ph, mh])
        torch.cuda.synchronize(dev)
        _sync(qs, qr, "conn")

        # Call 1: M=2560, H=2048 (5 chunks -> ep=1..5, chunk 5 uses slot 1 @ 2 MiB)
        # Call 2: M=512,  H=1024 (1 chunk  -> ep=6,    uses slot 2 @ 2 MiB == COLLISION!)
        # Call 3: M=1024, H=2048 (2 chunks -> ep=7,8   aligns cycle back to 0 mod 4!)
        x1 = torch.full((2560, 2048), 1.0 if rank == 0 else 2.0, dtype=torch.bfloat16, device=dev)
        res1 = torch.zeros((2560, 2048), dtype=torch.bfloat16, device=dev)
        nw1 = torch.ones((2048,), dtype=torch.bfloat16, device=dev)
        # Expected res_out of Call 1 = 1.0 + 2.0 + 0.0 = 3.0 everywhere!
        # If Call 2 (-100.0 / -200.0) clobbers Call 1's slot 1, res_out shows -98.0 or -199.0!
        x2 = torch.full((512, 1024), -100.0 if rank == 0 else -200.0, dtype=torch.bfloat16, device=dev)
        x3 = torch.full((1024, 2048), 4.0 if rank == 0 else 5.0, dtype=torch.bfloat16, device=dev)

        # Warmup (multiple of 4 epochs: 5 + 1 + 2 = 8 epochs)
        for _ in range(2):
            _ = fso.comm.all_reduce(x1, comm, residual=res1, norm_weight=nw1)
            _ = fso.comm.all_reduce(x2, comm)
            _ = fso.comm.all_reduce(x3, comm)
        torch.cuda.synchronize(dev)
        _sync(qs, qr, "warm")

        # Capture 4 back-to-back cycles inside a single CUDA Graph!
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            r_outs = []
            for _ in range(4):
                n1, r1 = fso.comm.all_reduce(x1, comm, residual=res1, norm_weight=nw1)
                _ = fso.comm.all_reduce(x2, comm)
                _ = fso.comm.all_reduce(x3, comm)
                r_outs.append(r1)
        torch.cuda.synchronize(dev)
        _sync(qs, qr, "cap")

        # Mode A: ZERO artificial skew (pure identical execution on both GPUs!)
        # Mode B: Realistic side-stream contention (1 small matmul on a side stream on Rank 1,
        #         simulating overlapped shared-expert / KV-cache work on Rank 1!)
        side_s = torch.cuda.Stream(device=dev)
        a_side = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
        b_side = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)

        for mode_name, use_side in [("A_zero_skew_identical", False), ("B_side_stream_overlap", True)]:
            bad_calls = 0
            bad_elems = 0
            samples = []
            for rep in range(100):
                if use_side and rank == 1:
                    with torch.cuda.stream(side_s):
                        _ = a_side @ b_side
                        _ = a_side @ b_side
                g.replay()
                torch.cuda.synchronize(dev)
                for k, r1 in enumerate(r_outs):
                    bm = (r1 != 3.0)
                    nb = int(bm.sum().item())
                    if nb > 0:
                        bad_calls += 1
                        bad_elems += nb
                        if len(samples) < 4:
                            samples.append((rank, rep, k, nb, torch.unique(r1[bm]).float().cpu().tolist()[:4]))
                _sync(qs, qr, rep)
            peer = _sync(qs, qr, (bad_calls, bad_elems, samples))
            if rank == 0:
                logs.append(
                    f"  {mode_name:24s} (400 cycles): "
                    f"rank0_corrupt={bad_calls:3d} (elems={bad_elems}), "
                    f"rank1_corrupt={peer[0]:3d} (elems={peer[1]}), "
                    f"samples={(samples + peer[2])[:4]}"
                )

        # Mode C: Also check plain AR (no RMSNorm!) with M=2560 H=2048 -> M=512 H=1024 + side-stream
        g_plain = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_plain):
            p_outs = []
            for _ in range(4):
                o1 = fso.comm.all_reduce(x1, comm)
                _ = fso.comm.all_reduce(x2, comm)
                _ = fso.comm.all_reduce(x3, comm)
                p_outs.append(o1)
        torch.cuda.synchronize(dev)
        _sync(qs, qr, "cap_p")

        bad_calls = 0
        bad_elems = 0
        samples = []
        for rep in range(100):
            if rank == 1:
                with torch.cuda.stream(side_s):
                    _ = a_side @ b_side
                    _ = a_side @ b_side
            g_plain.replay()
            torch.cuda.synchronize(dev)
            for k, o1 in enumerate(p_outs):
                bm = (o1 != 3.0)
                nb = int(bm.sum().item())
                if nb > 0:
                    bad_calls += 1
                    bad_elems += nb
                    if len(samples) < 4:
                        samples.append((rank, rep, k, nb, torch.unique(o1[bm]).float().cpu().tolist()[:4]))
            _sync(qs, qr, rep)
        peer = _sync(qs, qr, (bad_calls, bad_elems, samples))
        if rank == 0:
            logs.append(
                f"  {'C_plain_AR_side_overlap':24s} (400 cycles): "
                f"rank0_corrupt={bad_calls:3d} (elems={bad_elems}), "
                f"rank1_corrupt={peer[0]:3d} (elems={peer[1]}), "
                f"samples={(samples + peer[2])[:4]}"
            )

        comm.close()
    except Exception:
        logs.append(f"[RANK {rank} EXC]\n" + traceback.format_exc())
    res_q.put((rank, logs))


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    q01, q10, res_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
    p0 = ctx.Process(target=_worker, args=(0, q01, q10, res_q))
    p1 = ctx.Process(target=_worker, args=(1, q01, q10, res_q))
    p0.start()
    p1.start()
    out = dict([res_q.get(timeout=180), res_q.get(timeout=180)])
    p0.join(30)
    p1.join(30)
    print("=== Varying-H Ring-Slot Collision Hardware Repro (GPUs 2,3) ===")
    for r in (0, 1):
        for line in out.get(r, []):
            print(line)
