"""Round-3 Adversarial Audit Probe — Group 4: Issue #6 SM120 PCIe Gen 5 P2P Comm
(+ Group 5 RTX 5090 Actual SM Boost Clock Measurement).

Must be run with 2 GPUs (e.g. CUDA_VISIBLE_DEVICES=2,3 via --gpus 2,3).

Probes:
  1. CRITICAL RACE REPRO: Varying-H ring-slot byte-offset collision on a single P2PComm
     (comm_p2p.py:994, 1323 computes slot_bytes = stage_rows * H * 2 dynamically instead of
     fixed layout.slot_bytes). Tests both all_reduce and moe_combine_reduce with rank skew.
  2. SYNC_MODE=1 vs SYNC_MODE=0 torture + 4-slot ring wrap-around (500 wraps, 16-call graph,
     asymmetric rank skew) checking 100% bit-exactness & cross-rank identity.
  3. Edge cases & refusals: M=0, M=1, odd M in reduce_scatter, non-mult-8 H, H={8,24,2056,3072},
     out=x aliasing (fast_path=1 & fast_path=0, AR & RS), hidden=65536 default stage_rows=None.
  4. moe_combine_reduce + RMSNorm vs pure FP64 reference: all-(-1), duplicate slots,
     extreme topk_w/bias_scale, M=128 vs M=129 RMSNorm fast/slow ULP discontinuity,
     and extreme RMSNorm |r|=1e20 FP32 square-sum overflow -> zero collapse vs FP64.
  5. P2PComm prepare/connect/close 10x VRAM leak check + mixed AR/RS/MoE/RMSNorm CUDA Graph
     in-place OOD mutation + RTX 5090 boost clock check.
"""
from __future__ import annotations

import gc
import os
import subprocess
import sys
import traceback

import torch
import torch.multiprocessing as mp
import fish_scales_ops as fso


def _sync_ranks(q_send, q_recv, payload=None):
    q_send.put(payload)
    return q_recv.get()


def _connect_pair(rank: int, q_send, q_recv, max_tokens: int, hidden: int, stage_rows=None):
    dev = torch.device(f"cuda:{rank}")
    comm = fso.comm.prepare(
        world_size=2, rank=rank, max_tokens=max_tokens, hidden=hidden,
        dtype=torch.bfloat16, device=dev, stage_rows=stage_rows,
    )
    my_h = comm.export_handle()
    peer_handle = _sync_ranks(q_send, q_recv, my_h)
    handles = [my_h, peer_handle] if rank == 0 else [peer_handle, my_h]
    comm.connect(handles)
    torch.cuda.synchronize(dev)
    _sync_ranks(q_send, q_recv, "connected")
    return comm


def _rank_ordered_add_bf16(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    return (x0.float() + x1.float()).to(torch.bfloat16)


def _ref_rmsnorm_fp64(
    x0: torch.Tensor,
    x1: torch.Tensor,
    res: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    w_off: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Exact BF16 reduce first (matching kernel contract), then FP64 residual + RMSNorm
    red = _rank_ordered_add_bf16(x0, x1).to(torch.float64)
    r64 = red + res.to(torch.float64)
    ms = (r64 * r64).mean(dim=-1, keepdim=True)
    inv = torch.rsqrt(ms + float(eps))
    norm = r64 * inv * (w.to(torch.float64).unsqueeze(0) + float(w_off))
    return norm, r64


def _worker_main(rank: int, q01, q10, res_q, sync_mode_str: str):
    os.environ["FSO_COMM_SYNC_MODE"] = sync_mode_str
    q_send, q_recv = (q01, q10) if rank == 0 else (q10, q01)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    logs: list[str] = []

    def log(msg: str):
        if rank == 0:
            logs.append(msg)

    try:
        # =====================================================================
        # TEST 1: Varying-H Slot-Offset Collision Race Repro!
        # =====================================================================
        if sync_mode_str == "1":
            log("=== [1] CRITICAL RACE REPRO: Varying-H Ring-Slot Collision on Single P2PComm ===")
            # comm prepared with hidden=2048, max_tokens=256 (stage_rows=256, slot_mask=3)
            # Call 1 (ep%4==1, H=2048): slot_off = 1 * stage_rows * 4096 = 1 * stage_rows * 4096
            # Call 2 (ep%4==2, H=1024): slot_off = 2 * stage_rows * 2048 = 1 * stage_rows * 4096 -> 100% COLLISION!
            comm = _connect_pair(rank, q_send, q_recv, max_tokens=256, hidden=2048, stage_rows=256)
            M_var = 128  # fast_path=1: 1 CTA per row, 1 epoch per call
            x_h2048 = torch.full((M_var, 2048), 1.0 if rank == 0 else 2.0, dtype=torch.bfloat16, device=dev)
            x_h1024 = torch.full((M_var, 1024), -100.0 if rank == 0 else -200.0, dtype=torch.bfloat16, device=dev)
            x_pad = torch.full((M_var, 2048), 4.0 if rank == 0 else 5.0, dtype=torch.bfloat16, device=dev)

            corrupt_calls = 0
            corrupt_elems = 0
            sample_bad_vals = []
            # Run 40 cycles of 4 calls (ep = 1,2,3,4 mod 4):
            #   ep=1: H=2048 (slot 1 @ 1 MiB)
            #   ep=2: H=1024 (slot 2 @ 1 MiB -> COLLIDES WITH SLOT 1!)
            #   ep=3: H=2048 (slot 3 @ 3 MiB)
            #   ep=4: H=2048 (slot 0 @ 0 MiB)
            # Inject asymmetric GPU delay on Rank 1 between Call 0 and Call 1, and wait on Rank 1 before reading?
            # Actually, we want Rank 0 to finish Call 1 and enter Call 2 BEFORE Rank 1 finishes reading Call 1!
            # How? Make Rank 1 slightly slower at the start of Call 1 (wait: both must signal Call 1 first, then
            # Rank 0 receives Rank 1's Call 1 signal IMMEDIATELY and exits Call 1 and starts Call 2 while Rank 1
            # is still running Call 1's consumer OR has slight SM scheduling jitter!).
            # Even better: run multi-chunk (M=256, stage_rows=128) OR run 200 tight back-to-back cycles inside
            # a CUDA Graph where Call 1 (H=2048) -> Call 2 (H=1024) has zero host latency between launches!
            comm.close()
            comm = _connect_pair(rank, q_send, q_recv, max_tokens=512, hidden=2048, stage_rows=128)
            M_t = 128  # fast_path=1, 128 CTAs, 1 epoch per call
            x1 = torch.full((M_t, 2048), 1.0 if rank == 0 else 2.0, dtype=torch.bfloat16, device=dev)
            x2 = torch.full((M_t, 1024), -100.0 if rank == 0 else -200.0, dtype=torch.bfloat16, device=dev)
            x3 = torch.full((M_t, 2048), 4.0 if rank == 0 else 5.0, dtype=torch.bfloat16, device=dev)
            x4 = torch.full((M_t, 2048), 7.0 if rank == 0 else 8.0, dtype=torch.bfloat16, device=dev)
            # Use RMSNorm on Call 1 (Rank 1's consumer takes slightly longer doing RMSNorm) OR plain AR!
            # Test plain AR first in a 10-cycle CUDA Graph (zero launch gap between ep=1 and ep=2!)
            out1_list = [torch.empty((M_t, 2048), dtype=torch.bfloat16, device=dev) for _ in range(10)]
            out2_list = [torch.empty((M_t, 1024), dtype=torch.bfloat16, device=dev) for _ in range(10)]
            # Capture a 4-call cycle (ep=1,2,3,4 mod 4) repeated 10 times!
            # Note: capture runs warmup first -> keep warmup a multiple of 4 calls so ep%4 stays aligned!
            for _ in range(4):
                _ = fso.comm.all_reduce(x3, comm)
            torch.cuda.synchronize(dev)
            _sync_ranks(q_send, q_recv, "pre_cap")

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for k in range(10):
                    # ep%4==1: H=2048 -> slot_off = 1 * 128 * 4096 = 524,288 B
                    fso.comm.all_reduce(x1, comm, out=out1_list[k])
                    # ep%4==2: H=1024 -> slot_off = 2 * 128 * 2048 = 524,288 B (EXACT COLLISION!)
                    fso.comm.all_reduce(x2, comm, out=out2_list[k])
                    # ep%4==3, 0: align back to 0 mod 4
                    fso.comm.all_reduce(x3, comm)
                    fso.comm.all_reduce(x4, comm)
            torch.cuda.synchronize(dev)
            _sync_ranks(q_send, q_recv, "post_cap")

            # Also add a tiny asymmetric compute kernel on Rank 1 between replays? No, replay 50 times (500 Call-1/Call-2 pairs!)
            for rep in range(50):
                if rank == 1 and (rep % 2 == 0):
                    torch.cuda._sleep(50_000)  # tiny skew on Rank 1
                g.replay()
                torch.cuda.synchronize(dev)
                for k in range(10):
                    # Expected out1 == 3.0 everywhere; if collided with Call 2 (-100 / -200), we see -98.0 or -199.0!
                    bad_mask = (out1_list[k] != 3.0)
                    nbad = int(bad_mask.sum().item())
                    if nbad > 0:
                        corrupt_calls += 1
                        corrupt_elems += nbad
                        if len(sample_bad_vals) < 6:
                            vals = torch.unique(out1_list[k][bad_mask]).float().cpu().tolist()
                            sample_bad_vals.append((rank, rep, k, nbad, vals[:4]))
                    bad2 = int((out2_list[k] != -300.0).sum().item())
                    if bad2 > 0:
                        corrupt_calls += 1
                        corrupt_elems += bad2
                        if len(sample_bad_vals) < 6:
                            vals2 = torch.unique(out2_list[k][out2_list[k] != -300.0]).float().cpu().tolist()
                            sample_bad_vals.append((rank, rep, f"call2_{k}", bad2, vals2[:4]))
                _sync_ranks(q_send, q_recv, rep)

            peer_res = _sync_ranks(q_send, q_recv, (corrupt_calls, corrupt_elems, sample_bad_vals))
            if rank == 0:
                p_calls, p_elems, p_samp = peer_res
                log(
                    f"  Varying-H AR (H=2048 ep=1 -> H=1024 ep=2, 500 pairs): "
                    f"rank0_corrupt_calls={corrupt_calls} (elems={corrupt_elems}), "
                    f"rank1_corrupt_calls={p_calls} (elems={p_elems})"
                )
                if sample_bad_vals or p_samp:
                    log(f"    CONFIRMED CORRUPTED SAMPLES (rank, rep, k, nbad, bad_vals): {(sample_bad_vals + p_samp)[:4]}")

            # Also test with multi-chunk warp-specialized path (M=512 > stage_rows=128) where Rank 1 is still
            # draining Call 1's last chunk while Rank 0 ALREADY enters Call 2's first chunk!
            x1_mc = torch.full((512, 2048), 1.0 if rank == 0 else 2.0, dtype=torch.bfloat16, device=dev)
            # Call 1 has 4 chunks (ep = 1, 2, 3, 4 -> last chunk ep=4 slot 0).
            # Use 3 chunks (M=384, stage_rows=128) -> ep=1,2,3 (Wait: use M=128+1=129 -> 2 chunks: ep=1,2; or
            # start at ep=0: Call 1 M=129 (ep=1,2) -> Wait: ep=1 is slot 1 @ 512 KiB; if Call 1 is M=256 (ep=1,2) -> last chunk ep=2 slot 2 @ 1 MiB.
            # If Call 1 ends on ep%4==1 (e.g. M=640 = 5 chunks -> ep=1,2,3,4,5, last chunk slot 1 @ 512 KiB!),
            # then Call 2 (H=1024, M=256) starts at ep=6 (slot 2 @ 512 KiB) -> 100% OVERLAP with Call 1's live drain chunk!
            x1_5c = torch.full((640, 2048), 1.0 if rank == 0 else 2.0, dtype=torch.bfloat16, device=dev)
            x2_2c = torch.full((256, 1024), -100.0 if rank == 0 else -200.0, dtype=torch.bfloat16, device=dev)
            x3_1c = torch.full((128, 2048), 4.0 if rank == 0 else 5.0, dtype=torch.bfloat16, device=dev)
            # 5 + 2 + 1 = 8 epochs per cycle (0 mod 4!)
            o1_mc = torch.empty((640, 2048), dtype=torch.bfloat16, device=dev)
            o2_mc = torch.empty((256, 1024), dtype=torch.bfloat16, device=dev)
            mc_bad_calls = 0
            mc_bad_elems = 0
            mc_samples = []
            for rep in range(60):
                # No barrier between Call 1 and Call 2!
                fso.comm.all_reduce(x1_5c, comm, out=o1_mc)
                fso.comm.all_reduce(x2_2c, comm, out=o2_mc)
                fso.comm.all_reduce(x3_1c, comm)
                torch.cuda.synchronize(dev)
                bm = (o1_mc != 3.0)
                nb = int(bm.sum().item())
                if nb > 0:
                    mc_bad_calls += 1
                    mc_bad_elems += nb
                    if len(mc_samples) < 4:
                        mc_samples.append((rank, rep, nb, torch.unique(o1_mc[bm]).float().cpu().tolist()[:4]))
                _sync_ranks(q_send, q_recv, rep)
            peer_mc = _sync_ranks(q_send, q_recv, (mc_bad_calls, mc_bad_elems, mc_samples))
            if rank == 0:
                log(
                    f"  Varying-H Multi-Chunk AR (M=640 H=2048 ep=..5 -> M=256 H=1024 ep=6, 60 cycles): "
                    f"rank0_corrupt={mc_bad_calls} (elems={mc_bad_elems}), "
                    f"rank1_corrupt={peer_mc[0]} (elems={peer_mc[1]}) samples={(mc_samples + peer_mc[2])[:4]}"
                )
            comm.close()
            _sync_ranks(q_send, q_recv, "done_t1")

        # =====================================================================
        # TEST 2: SYNC_MODE=0 vs SYNC_MODE=1 Torture + 4-Slot Ring Wrap-Around
        # =====================================================================
        log(f"=== [2] SYNC_MODE={sync_mode_str} Torture & 4-Slot Ring Wrap-Around (Fixed H=2048) ===")
        comm = _connect_pair(rank, q_send, q_recv, max_tokens=2048, hidden=2048, stage_rows=256)
        gen = torch.Generator(device=dev).manual_seed(7777 + rank * 1000)
        # 2a. 500 ring wraps on fast_path=1 (M=64) and multi-chunk fast_path=0 (M=1024)
        for mode_name, M_s in [("fast_M64", 64), ("multichunk_M1024", 1024)]:
            # Pre-generate 8 distinct input pairs on both ranks (same seed on both ranks for peer ref!)
            g0 = torch.Generator(device=dev).manual_seed(9000 + M_s)
            g1 = torch.Generator(device=dev).manual_seed(9500 + M_s)
            xs0 = [torch.randn((M_s, 2048), dtype=torch.bfloat16, device=dev, generator=g0) * (10.0 if i % 3 == 0 else 1.0) for i in range(8)]
            xs1 = [torch.randn((M_s, 2048), dtype=torch.bfloat16, device=dev, generator=g1) * (0.1 if i % 2 == 0 else 5.0) for i in range(8)]
            refs = [_rank_ordered_add_bf16(xs0[i], xs1[i]) for i in range(8)]
            my_xs = xs0 if rank == 0 else xs1

            # Capture 16 back-to-back calls (4 full ring wraps per replay!)
            outs = [torch.empty((M_s, 2048), dtype=torch.bfloat16, device=dev) for _ in range(16)]
            for _ in range(2):
                fso.comm.all_reduce(my_xs[0], comm)
            torch.cuda.synchronize(dev)
            _sync_ranks(q_send, q_recv, "w2")
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for k in range(16):
                    fso.comm.all_reduce(my_xs[k % 8], comm, out=outs[k])
            torch.cuda.synchronize(dev)
            _sync_ranks(q_send, q_recv, "c2")

            mismatches = 0
            for rep in range(32):  # 32 * 16 = 512 calls!
                if (rank == 0 and rep % 4 == 1) or (rank == 1 and rep % 4 == 3):
                    torch.cuda._sleep(80_000)
                g.replay()
                torch.cuda.synchronize(dev)
                for k in range(16):
                    if not torch.equal(outs[k], refs[k % 8]):
                        mismatches += 1
                _sync_ranks(q_send, q_recv, rep)
            # Check cross-rank bit identity on final output
            my_crc = int(outs[-1].view(torch.uint16).to(torch.int64).sum().item())
            peer_crc = _sync_ranks(q_send, q_recv, my_crc)
            peer_mm = _sync_ranks(q_send, q_recv, mismatches)
            log(
                f"  SYNC_MODE={sync_mode_str} {mode_name:18s}: 512 calls (128 ring wraps + skew) "
                f"r0_bit_mismatches={mismatches} r1_bit_mismatches={peer_mm} cross_rank_crc_match={my_crc == peer_crc}"
            )
        comm.close()
        _sync_ranks(q_send, q_recv, "done_t2")

        if sync_mode_str != "1":
            res_q.put((rank, logs))
            return

        # =====================================================================
        # TEST 3: Edge Cases, Refusals, Aliasing, Non-Pow2 H, hidden=65536
        # =====================================================================
        log("=== [3] Edge Cases, Refusals, out=x Aliasing, Non-Pow2 H, hidden=65536 ===")
        comm = _connect_pair(rank, q_send, q_recv, max_tokens=512, hidden=3072, stage_rows=256)

        # 3a. M=0 on AR, RS, AR+RMSNorm -> followed by valid M=1 call!
        x_empty = torch.empty((0, 2048), dtype=torch.bfloat16, device=dev)
        y_e_ar = fso.comm.all_reduce(x_empty, comm)
        y_e_rs = fso.comm.reduce_scatter(x_empty, comm)
        w_e = torch.ones((2048,), dtype=torch.bfloat16, device=dev)
        y_e_rn, r_e_rn = fso.comm.all_reduce(x_empty, comm, residual=x_empty, norm_weight=w_e)
        m0_ok = (y_e_ar.shape == (0, 2048) and y_e_rs.shape == (0, 2048) and y_e_rn.shape == (0, 2048))

        # 3b. Odd M in reduce_scatter & non-mult-8 H refusal
        odd_rs_rejected = False
        try:
            fso.comm.reduce_scatter(torch.ones((3, 2048), dtype=torch.bfloat16, device=dev), comm)
        except (ValueError, RuntimeError):
            odd_rs_rejected = True

        bad_h_rejected = False
        try:
            fso.comm.all_reduce(torch.ones((4, 12), dtype=torch.bfloat16, device=dev), comm)
        except (ValueError, RuntimeError):
            bad_h_rejected = True

        # 3c. hidden=65536 default stage_rows=None check
        h65536_msg = "OK"
        try:
            _ = fso.comm.workspace_bytes(2, 128, 65536, torch.bfloat16, stage_rows=None)
        except Exception as e:
            h65536_msg = f"{type(e).__name__}: {e}"

        log(f"  M=0 shapes_ok={m0_ok} | odd_M_RS_rejected={odd_rs_rejected} | H=12_rejected={bad_h_rejected}")
        log(f"  workspace_bytes(H=65536, stage_rows=None) -> {h65536_msg}")

        # 3d. M=1 & non-pow2 H={8, 24, 2056, 3072} (separate comm per H to avoid Bug #1!)
        comm.close()
        _sync_ranks(q_send, q_recv, "t3_h")
        h_fails = 0
        for H_test in (8, 24, 2056, 3072):
            c_h = _connect_pair(rank, q_send, q_recv, max_tokens=256, hidden=H_test)
            for M_test in (1, 17, 130):
                g0 = torch.Generator(device=dev).manual_seed(100 + H_test + M_test)
                g1 = torch.Generator(device=dev).manual_seed(200 + H_test + M_test)
                x0 = torch.randn((M_test, H_test), dtype=torch.bfloat16, device=dev, generator=g0)
                x1 = torch.randn((M_test, H_test), dtype=torch.bfloat16, device=dev, generator=g1)
                ref = _rank_ordered_add_bf16(x0, x1)
                out = fso.comm.all_reduce(x0 if rank == 0 else x1, c_h)
                torch.cuda.synchronize(dev)
                if not torch.equal(out, ref):
                    h_fails += 1
            c_h.close()
            _sync_ranks(q_send, q_recv, H_test)
        log(f"  Edge M={{1,17,130}} x H={{8,24,2056,3072}} bit-exact failures: {h_fails}/12")

        # 3e. out=x in-place aliasing (AR fast_path=1, AR fast_path=0, RS out=x[:M//2] and out=x[M//2:])
        c_alias = _connect_pair(rank, q_send, q_recv, max_tokens=512, hidden=2048, stage_rows=128)
        alias_fails = []
        for tag, M_a, is_rs, slice_hi in [
            ("AR_fast_M64_out=x", 64, False, False),
            ("AR_slow_M512_out=x", 512, False, False),
            ("RS_fast_M64_out=x[:L]", 64, True, False),
            ("RS_slow_M512_out=x[:L]", 512, True, False),
            ("RS_slow_M512_out=x[L:]", 512, True, True),
        ]:
            g0 = torch.Generator(device=dev).manual_seed(300 + M_a)
            g1 = torch.Generator(device=dev).manual_seed(400 + M_a)
            x0 = torch.randn((M_a, 2048), dtype=torch.bfloat16, device=dev, generator=g0)
            x1 = torch.randn((M_a, 2048), dtype=torch.bfloat16, device=dev, generator=g1)
            ref_full = _rank_ordered_add_bf16(x0, x1)
            x_in = (x0 if rank == 0 else x1).clone()
            if not is_rs:
                out_a = fso.comm.all_reduce(x_in, c_alias, out=x_in)
                ref_a = ref_full
            else:
                L = M_a // 2
                out_slice = x_in[L:] if slice_hi else x_in[:L]
                out_a = fso.comm.reduce_scatter(x_in, c_alias, out=out_slice)
                ref_a = ref_full[rank * L : (rank + 1) * L]
            torch.cuda.synchronize(dev)
            ok = torch.equal(out_a, ref_a)
            peer_ok = _sync_ranks(q_send, q_recv, ok)
            if not (ok and peer_ok):
                alias_fails.append((tag, ok, peer_ok))
        c_alias.close()
        log(f"  out=x aliasing checks (5 modes): fails={alias_fails}")
        _sync_ranks(q_send, q_recv, "done_t3")

        # =====================================================================
        # TEST 4: moe_combine_reduce + RMSNorm vs Pure FP64 Reference
        # =====================================================================
        log("=== [4] moe_combine_reduce + RMSNorm vs Pure FP64 Reference ===")
        c_m = _connect_pair(rank, q_send, q_recv, max_tokens=512, hidden=2048, stage_rows=128)
        H = 2048
        # 4a. moe_combine_reduce: all-(-1), duplicate slots, extreme topk_w, pre/post bias + bias_scale
        for cname, M_c, mode_c, rmode in [
            ("all_neg1_AR_M64", 64, "all_neg1", "all_reduce"),
            ("dup_slots_AR_M64", 64, "dup", "all_reduce"),
            ("dup_slots_RS_M256", 256, "dup", "reduce_scatter"),
            ("extreme_w_AR_M256", 256, "extreme", "all_reduce"),
        ]:
            topk = 8
            n_slots = 64
            g0 = torch.Generator(device=dev).manual_seed(500 + M_c)
            g1 = torch.Generator(device=dev).manual_seed(600 + M_c)
            dn0 = torch.randn((n_slots, H), dtype=torch.bfloat16, device=dev, generator=g0)
            dn1 = torch.randn((n_slots, H), dtype=torch.bfloat16, device=dev, generator=g1)
            if mode_c == "all_neg1":
                sof0 = torch.full((M_c * topk,), -1, dtype=torch.int32, device=dev)
                sof1 = torch.full((M_c * topk,), -1, dtype=torch.int32, device=dev)
                tw0 = torch.ones((M_c, topk), dtype=torch.float32, device=dev)
                tw1 = torch.ones((M_c, topk), dtype=torch.float32, device=dev)
            elif mode_c == "dup":
                # Duplicate slot 3 repeated 4 times + -1s
                base = torch.tensor([3, 3, -1, 3, 7, 3, -1, 0], dtype=torch.int32, device=dev)
                sof0 = base.unsqueeze(0).expand(M_c, topk).reshape(-1).contiguous()
                sof1 = base.flip(0).unsqueeze(0).expand(M_c, topk).reshape(-1).contiguous()
                tw0 = torch.rand((M_c, topk), dtype=torch.float32, device=dev, generator=g0)
                tw1 = torch.rand((M_c, topk), dtype=torch.float32, device=dev, generator=g1)
            else:
                sof0 = torch.randint(-10, n_slots, (M_c * topk,), dtype=torch.int32, device=dev, generator=g0).clamp_min(-1)
                sof1 = torch.randint(-10, n_slots, (M_c * topk,), dtype=torch.int32, device=dev, generator=g1).clamp_min(-1)
                tw0 = torch.where(torch.arange(topk, device=dev) % 2 == 0, 1e-4, 50.0).unsqueeze(0).expand(M_c, topk).contiguous()
                tw1 = torch.where(torch.arange(topk, device=dev) % 2 == 1, 1e-4, 50.0).unsqueeze(0).expand(M_c, topk).contiguous()

            bias0 = torch.randn((M_c, H), dtype=torch.bfloat16, device=dev, generator=g0) * 0.25
            bias1 = torch.randn((M_c, H), dtype=torch.bfloat16, device=dev, generator=g1) * 0.25
            bscale0 = torch.rand((M_c,), dtype=torch.float32, device=dev, generator=g0) * 2.0
            bscale1 = torch.rand((M_c,), dtype=torch.float32, device=dev, generator=g1) * 2.0

            out = fso.comm.moe_combine_reduce(
                dn0 if rank == 0 else dn1,
                sof0 if rank == 0 else sof1,
                tw0 if rank == 0 else tw1,
                c_m,
                bias=bias0 if rank == 0 else bias1,
                bias_scale=bscale0 if rank == 0 else bscale1,
                bias_after_reduce=False,
                reduce_mode=rmode,
            )
            torch.cuda.synchronize(dev)

            # Pure FP64 combine reference per rank
            def combine64(dn_t, sof_t, tw_t, b_t, bs_t):
                dn64 = dn_t.to(torch.float64)
                s_mat = sof_t.view(M_c, topk)
                y = b_t.to(torch.float64) * bs_t.to(torch.float64).unsqueeze(-1)
                for k_i in range(topk):
                    sk = s_mat[:, k_i]
                    valid = sk >= 0
                    if valid.any():
                        y[valid] += dn64[sk[valid].long()] * tw_t[valid, k_i].to(torch.float64).unsqueeze(-1)
                return y

            r0_64 = combine64(dn0, sof0, tw0, bias0, bscale0)
            r1_64 = combine64(dn1, sof1, tw1, bias1, bscale1)
            ref64 = r0_64 + r1_64
            if rmode == "reduce_scatter":
                L = M_c // 2
                ref64 = ref64[rank * L : (rank + 1) * L]
            o64 = out.to(torch.float64)
            rn = float(ref64.norm().item())
            rel_l2 = float((o64 - ref64).norm().item() / rn) if rn > 0 else float(o64.abs().max().item())
            max_abs = float((o64 - ref64).abs().max().item())
            fin = bool(torch.isfinite(o64).all().item())
            log(f"  moe_combine {cname:20s}: finite={fin} rel_l2={rel_l2:.6f} max_abs={max_abs:.5f}")
            _sync_ranks(q_send, q_recv, cname)

        # 4b. RMSNorm fast_path (M=128) vs slow_path (M=129) ULP discontinuity on IDENTICAL rows 0..127!
        g0 = torch.Generator(device=dev).manual_seed(700)
        g1 = torch.Generator(device=dev).manual_seed(701)
        x0_129 = torch.randn((129, H), dtype=torch.bfloat16, device=dev, generator=g0)
        x1_129 = torch.randn((129, H), dtype=torch.bfloat16, device=dev, generator=g1)
        res_129 = torch.randn((129, H), dtype=torch.bfloat16, device=dev, generator=g0)
        nw = torch.randn((H,), dtype=torch.bfloat16, device=dev, generator=g0)
        my_x129 = x0_129 if rank == 0 else x1_129

        n128, r128 = fso.comm.all_reduce(my_x129[:128].contiguous(), c_m, residual=res_129[:128].contiguous(), norm_weight=nw, norm_eps=1e-6, norm_weight_offset=1.0)
        n129, r129 = fso.comm.all_reduce(my_x129, c_m, residual=res_129, norm_weight=nw, norm_eps=1e-6, norm_weight_offset=1.0)
        torch.cuda.synchronize(dev)
        ref_n, ref_r = _ref_rmsnorm_fp64(x0_129[:128], x1_129[:128], res_129[:128], nw, 1e-6, 1.0)
        diff_u16 = (n128.view(torch.uint16).to(torch.int32) - n129[:128].view(torch.uint16).to(torch.int32)).abs()
        n_diff_elems = int((diff_u16 > 0).sum().item())
        max_ulp = int(diff_u16.max().item())
        rel_128 = float((n128.to(torch.float64) - ref_n).norm().item() / ref_n.norm().item())
        rel_129 = float((n129[:128].to(torch.float64) - ref_n).norm().item() / ref_n.norm().item())
        log(
            f"  RMSNorm M=128 (fast_path) vs M=129 (multipass) on identical rows 0..127: "
            f"diff_elems={n_diff_elems}/{128*H} ({100.0*n_diff_elems/(128*H):.2f}%), max_bf16_ulp={max_ulp}, "
            f"rel_l2_vs_fp64(128)={rel_128:.6f} vs (129)={rel_129:.6f}"
        )

        # 4c. Extreme RMSNorm magnitudes: |r| ~ 1e-20, 1e18, 1e20 (FP32 r*r overflow -> inv_rms=0 -> zero collapse!)
        for mag_name, mag in [("tiny_1e-20", 1e-20), ("near_ovf_1e18", 1e18), ("ovf_1e20", 1e20)]:
            xm0 = torch.full((4, H), mag, dtype=torch.bfloat16, device=dev)
            xm1 = torch.full((4, H), mag, dtype=torch.bfloat16, device=dev)
            rm = torch.full((4, H), mag, dtype=torch.bfloat16, device=dev)
            wm = torch.ones((H,), dtype=torch.bfloat16, device=dev)
            nout, rout = fso.comm.all_reduce(xm0 if rank == 0 else xm1, c_m, residual=rm, norm_weight=wm, norm_eps=1e-6)
            torch.cuda.synchronize(dev)
            rn64, _ = _ref_rmsnorm_fp64(xm0, xm1, rm, wm, 1e-6, 0.0)
            n_fin = bool(torch.isfinite(nout).all().item())
            zfrac = float((nout == 0).float().mean().item())
            rel = float((nout.to(torch.float64) - rn64).norm().item() / rn64.norm().item()) if rn64.norm().item() > 0 else 0.0
            log(f"  RMSNorm extreme {mag_name:14s}: finite={n_fin} zero_frac={zfrac:.4f} rel_l2_vs_fp64={rel:.6f}")

        c_m.close()
        _sync_ranks(q_send, q_recv, "done_t4")

        # =====================================================================
        # TEST 5: P2PComm 10x Lifecycle VRAM Leak + Mixed Graph OOD Replay + SM Boost Clock
        # =====================================================================
        log("=== [5] P2PComm 10x Lifecycle Leak + Mixed Collective Graph OOD Mutation ===")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        # Warmup one prepare/connect/close cycle first
        cw = _connect_pair(rank, q_send, q_recv, max_tokens=256, hidden=2048)
        _ = fso.comm.all_reduce(torch.ones((16, 2048), dtype=torch.bfloat16, device=dev), cw)
        torch.cuda.synchronize(dev)
        cw.close()
        _sync_ranks(q_send, q_recv, "warm_l")
        gc.collect()
        torch.cuda.empty_cache()
        free_b, _ = torch.cuda.mem_get_info(dev)

        for it in range(10):
            ci = _connect_pair(rank, q_send, q_recv, max_tokens=256, hidden=2048)
            _ = fso.comm.all_reduce(torch.ones((16, 2048), dtype=torch.bfloat16, device=dev), ci)
            torch.cuda.synchronize(dev)
            _sync_ranks(q_send, q_recv, it)
            ci.close()
            _sync_ranks(q_send, q_recv, f"c{it}")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        free_a, _ = torch.cuda.mem_get_info(dev)
        peer_delta = _sync_ranks(q_send, q_recv, (free_b - free_a) / 1e6)
        log(f"  10x prepare/connect/close driver_free_delta_MB: rank0={(free_b - free_a)/1e6:+.2f}, rank1={peer_delta:+.2f}")

        # Mixed AR + RS + AR_RMSNorm in single CUDA Graph with in-place OOD mutation
        cmix = _connect_pair(rank, q_send, q_recv, max_tokens=256, hidden=2048)
        x_ar = torch.randn((32, 2048), dtype=torch.bfloat16, device=dev)
        x_rs = torch.randn((64, 2048), dtype=torch.bfloat16, device=dev)
        res_m = torch.randn((32, 2048), dtype=torch.bfloat16, device=dev)
        nw_m = torch.ones((2048,), dtype=torch.bfloat16, device=dev)
        for _ in range(2):
            fso.comm.all_reduce(x_ar, cmix)
            fso.comm.reduce_scatter(x_rs, cmix)
            fso.comm.all_reduce(x_ar, cmix, residual=res_m, norm_weight=nw_m)
        torch.cuda.synchronize(dev)
        _sync_ranks(q_send, q_recv, "mix_w")
        g_mix = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_mix):
            o_ar = fso.comm.all_reduce(x_ar, cmix)
            o_rs = fso.comm.reduce_scatter(x_rs, cmix)
            o_rn, o_rr = fso.comm.all_reduce(x_ar, cmix, residual=res_m, norm_weight=nw_m)
        torch.cuda.synchronize(dev)
        _sync_ranks(q_send, q_recv, "mix_c")

        mix_bad = 0
        for rep, scale in enumerate([1.0, -50.0, 0.01, 200.0, -0.5]):
            g0 = torch.Generator(device=dev).manual_seed(8000 + rep)
            g1 = torch.Generator(device=dev).manual_seed(8100 + rep)
            a0 = torch.randn((32, 2048), dtype=torch.bfloat16, device=dev, generator=g0) * scale
            a1 = torch.randn((32, 2048), dtype=torch.bfloat16, device=dev, generator=g1) * scale
            s0 = torch.randn((64, 2048), dtype=torch.bfloat16, device=dev, generator=g0) * scale
            s1 = torch.randn((64, 2048), dtype=torch.bfloat16, device=dev, generator=g1) * scale
            r0 = torch.randn((32, 2048), dtype=torch.bfloat16, device=dev, generator=g0) * scale
            x_ar.copy_(a0 if rank == 0 else a1)
            x_rs.copy_(s0 if rank == 0 else s1)
            res_m.copy_(r0)
            g_mix.replay()
            torch.cuda.synchronize(dev)
            if not torch.equal(o_ar, _rank_ordered_add_bf16(a0, a1)):
                mix_bad += 1
            rs_ref = _rank_ordered_add_bf16(s0, s1)[rank * 32 : (rank + 1) * 32]
            if not torch.equal(o_rs, rs_ref):
                mix_bad += 1
            rn_ref, _ = _ref_rmsnorm_fp64(a0, a1, r0, nw_m, 1e-6, 0.0)
            if float((o_rn.to(torch.float64) - rn_ref).norm().item() / rn_ref.norm().item()) > 0.01:
                mix_bad += 1
            _sync_ranks(q_send, q_recv, rep)
        peer_mb = _sync_ranks(q_send, q_recv, mix_bad)
        log(f"  Mixed AR/RS/AR+RMSNorm CUDA Graph 5x OOD in-place mutations: r0_bad={mix_bad} r1_bad={peer_mb}")
        cmix.close()

        # Measure actual RTX 5090 SM boost clock under FP8 dense GEMM load (for Group 5 MFU honesty!)
        if rank == 0:
            x_clk = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
            w_clk = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev) * 0.02
            xq_c, sx_c = torch.ops.fish_scales_ops.quantize_1x32_packed(x_clk, True)
            wq_c, sw_c = torch.ops.fish_scales_ops.quantize_1x32_packed(w_clk, True)
            for _ in range(5):
                _ = torch.ops.fish_scales_ops.linear_mxfp8_raw(xq_c, wq_c, sx_c, sw_c)
            torch.cuda.synchronize(dev)
            # Launch 80 GEMMs asynchronously and sample nvidia-smi clocks.sm mid-flight
            for _ in range(80):
                _ = torch.ops.fish_scales_ops.linear_mxfp8_raw(xq_c, wq_c, sx_c, sw_c)
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.max.sm,power.draw", "--format=csv,noheader"],
                capture_output=True, text=True,
            )
            torch.cuda.synchronize(dev)
            log("=== [6] Group 5 MFU Check: Actual RTX 5090 SM Boost Clock Under MXFP8 Load ===")
            for line in smi.stdout.strip().splitlines():
                log(f"  nvidia-smi: {line}")

    except Exception:
        logs.append(f"[RANK {rank} EXCEPTION]\n" + traceback.format_exc())

    res_q.put((rank, logs))


def run_pair(sync_mode_str: str):
    ctx = mp.get_context("spawn")
    q01 = ctx.Queue()
    q10 = ctx.Queue()
    res_q = ctx.Queue()
    p0 = ctx.Process(target=_worker_main, args=(0, q01, q10, res_q, sync_mode_str))
    p1 = ctx.Process(target=_worker_main, args=(1, q01, q10, res_q, sync_mode_str))
    p0.start()
    p1.start()
    out = {}
    for _ in range(2):
        r, lg = res_q.get(timeout=240)
        out[r] = lg
    p0.join(timeout=30)
    p1.join(timeout=30)
    for r in (0, 1):
        for line in out.get(r, []):
            print(line)


if __name__ == "__main__":
    print(f"Visible GPUs: {torch.cuda.device_count()} ({[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]})")
    if torch.cuda.device_count() < 2:
        print("ERROR: Need 2 GPUs (run with --gpus 2,3)")
        sys.exit(2)
    run_pair("1")
    run_pair("0")
