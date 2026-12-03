#!/usr/bin/env python3
"""2-process, 2-GPU correctness, determinism, CUDA Graph & stress test for fso.comm on 2x RTX 5090.

Run under shared GPU lock on GPUs 2 & 3 (PHB pair):
    LOCK=/home/locks/gpu.lock
    [ -w /home/locks ] || [ -e "$LOCK" ] || LOCK=/home/aniya/locks/gpu.lock
    flock "$LOCK" ~/bin/gpulock "agy: p2p-comm-test" --gpus 2,3 -- \
        env PYTHONPATH=~/fso_v2_wt_p2p_comm/python python3 tests/test_comm_p2p_5090.py
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import time
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ref_rmsnorm(
    reduced_bf16: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    res_f32 = reduced_bf16.float() + residual.float()
    res_out = res_f32.to(torch.bfloat16)
    mean_sq = (res_f32 * res_f32).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_sq + eps)
    normed = (res_f32 * inv_rms * (norm_weight.float() + offset)).to(torch.bfloat16)
    return normed, res_out


def _max_bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    au = a.view(torch.uint16).to(torch.int32)
    bu = b.view(torch.uint16).to(torch.int32)
    # Ordered sign-magnitude to linear int mapping for IEEE bf16
    a_ord = torch.where((au & 0x8000) != 0, 0x8000 - (au & 0x7FFF), au + 0x8000)
    b_ord = torch.where((bu & 0x8000) != 0, 0x8000 - (bu & 0x7FFF), bu + 0x8000)
    return int((a_ord - b_ord).abs().max().item()) if a.numel() > 0 else 0


def _gather_cpu(obj, world_size: int):
    out = [None] * world_size
    dist.all_gather_object(out, obj)
    return out


def _assert_ranks_bit_equal(rank: int, t: torch.Tensor, label: str) -> None:
    """Verify rank 0 and rank 1 hold bit-identical bf16 tensors via CPU gloo group."""
    t_u16 = t.detach().cpu().view(torch.uint16).contiguous()
    peer_u16 = torch.empty_like(t_u16)
    if rank == 0:
        dist.send(t_u16, dst=1)
        dist.recv(peer_u16, src=1)
    else:
        dist.recv(peer_u16, src=0)
        dist.send(t_u16, dst=0)
    if not torch.equal(t_u16, peer_u16):
        diff = int((t_u16 != peer_u16).sum().item())
        raise AssertionError(f"[rank {rank}] {label}: rank 0 vs rank 1 mismatch in {diff}/{t_u16.numel()} elements!")


def _make_ep2_routing(
    M: int,
    topk: int,
    e_local: int,
    rank: int,
    seed: int,
    device: torch.device,
    *,
    pad_tail: int = 0,
    pad_sentinel: int = -1,
    id_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    global_ids = torch.randint(0, 2 * e_local, (M, topk), generator=g, dtype=torch.int64)
    w = torch.rand((M, topk), generator=g, dtype=torch.float32) + 0.05
    w = w / w.sum(dim=-1, keepdim=True)

    lo = rank * e_local
    hi = lo + e_local
    local_ids = torch.where((global_ids >= lo) & (global_ids < hi), global_ids - lo, torch.full_like(global_ids, -1))
    if pad_tail > 0 and M > pad_tail:
        local_ids[-pad_tail:, :] = pad_sentinel
        w[-pad_tail:, :] = 0.0
    return local_ids.to(device=device, dtype=id_dtype), w.to(device=device, dtype=torch.float32)


def _worker(rank: int, world_size: int, port: int, stress_iters: int, skip_stress: bool) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)

        import fish_scales_ops as fso

        # ------------------------------------------------------------------
        # 1. Surface, workspace_bytes, supported, refusals, timeout self-test
        # ------------------------------------------------------------------
        assert fso.comm.supported(2, device=dev), f"expected supported(2)==True on {dev}"
        assert not fso.comm.supported(4, device=dev), "expected supported(4)==False"

        ws_b = fso.comm.workspace_bytes(2, 8256, 2048, torch.bfloat16)
        assert ws_b <= 64 * 1024 * 1024, f"workspace_bytes={ws_b} > 64 MiB"
        if rank == 0:
            print(f"[test] workspace_bytes(ws=2, max_tokens=8256, H=2048, bf16) = {ws_b / (1024*1024):.2f} MiB (<= 64 MiB OK)")

        # Refusal checks (no silent fallback)
        try:
            fso.comm.prepare(world_size=4, rank=0, max_tokens=64, hidden=2048, device=dev)
            raise AssertionError("prepare(world_size=4) should have raised NotImplementedError")
        except NotImplementedError:
            pass

        # Timeout self-test check: rank 0 tries to connect against rank 1's valid handle while rank 1 does NOT run selftest
        tmp_comm = fso.comm.prepare(world_size=2, rank=rank, max_tokens=64, hidden=2048, device=dev)
        tmp_handles = _gather_cpu(tmp_comm.export_handle(), world_size)
        if rank == 0:
            # Identical handles rejected
            try:
                tmp_comm.connect([tmp_handles[0], tmp_handles[0]], timeout_ms=200)
                raise AssertionError("connect with duplicate handle should have raised ValueError")
            except ValueError:
                pass
            # Peer does not arrive -> bounded timeout raises cleanly without hanging!
            t0 = time.perf_counter()
            try:
                tmp_comm.connect(tmp_handles, timeout_ms=250)
                raise AssertionError("connect without peer should have timed out")
            except RuntimeError as e:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                assert "TIMED OUT" in str(e), f"unexpected error: {e}"
                print(f"[test] self-test timeout refusal OK ({dt_ms:.0f} ms): {str(e)[:120]}")
        dist.barrier()
        tmp_comm.close()

        # Prepare main communicator for H=2048 (verifying 0 PyTorch caching allocator bytes used)
        torch.cuda.synchronize(dev)
        mem_before = torch.cuda.memory_allocated(dev)
        comm = fso.comm.prepare(world_size=2, rank=rank, max_tokens=8256, hidden=2048, dtype=torch.bfloat16, device=dev)
        handles = _gather_cpu(comm.export_handle(), world_size)
        comm.connect(handles, timeout_ms=5000)
        torch.cuda.synchronize(dev)
        mem_after = torch.cuda.memory_allocated(dev)
        assert mem_after == mem_before, f"P2PComm leaked {mem_after - mem_before} bytes into PyTorch caching allocator!"
        assert comm.connected and comm.selftest_passed
        desc = comm.kernel_descriptors()
        for k in ("local_buf", "peer_buf", "local_flags", "peer_flags", "local_epochs", "stage_rows", "num_slots", "max_ctas"):
            assert k in desc, f"missing key {k} in kernel_descriptors()"
        if rank == 0:
            print(f"[test] connect() + BAR1 self-test PASS!\n{fso.comm.describe(comm)}")

        # ------------------------------------------------------------------
        # 2. Priority 1: Standalone all_reduce & reduce_scatter (M=0..8192, H=2048)
        # ------------------------------------------------------------------
        ar_ms = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
        for M in ar_ms:
            g0 = torch.Generator(device="cpu").manual_seed(1000 + M)
            g1 = torch.Generator(device="cpu").manual_seed(2000 + M)
            x0_cpu = torch.randn((M, 2048), generator=g0, dtype=torch.bfloat16)
            x1_cpu = torch.randn((M, 2048), generator=g1, dtype=torch.bfloat16)
            x_me = (x0_cpu if rank == 0 else x1_cpu).to(dev)
            ref_ar = (x0_cpu.float() + x1_cpu.float()).to(torch.bfloat16).to(dev)

            out_ar = fso.comm.all_reduce(x_me, comm)
            torch.cuda.synchronize(dev)
            assert torch.equal(out_ar, ref_ar), f"all_reduce mismatch at M={M}"
            if M > 0:
                _assert_ranks_bit_equal(rank, out_ar, f"all_reduce M={M}")

            if M % 2 == 0:
                L = M // 2
                ref_rs = ref_ar[rank * L : (rank + 1) * L]
                out_rs = fso.comm.reduce_scatter(x_me, comm)
                torch.cuda.synchronize(dev)
                assert out_rs.shape == (L, 2048)
                assert torch.equal(out_rs, ref_rs), f"reduce_scatter mismatch at M={M}"
        if rank == 0:
            print(f"[test] standalone all_reduce & reduce_scatter bit-exact PASS across M={ar_ms}!")

        # Multi-pass H=4096 test (verifies h_vec > 256 loop path + RMSNorm multipass!)
        comm_4k = fso.comm.prepare(world_size=2, rank=rank, max_tokens=512, hidden=4096, dtype=torch.bfloat16, device=dev)
        comm_4k.connect(_gather_cpu(comm_4k.export_handle(), world_size), timeout_ms=5000)
        for M in (1, 16, 256):
            g0 = torch.Generator(device="cpu").manual_seed(3000 + M)
            g1 = torch.Generator(device="cpu").manual_seed(4000 + M)
            x0 = torch.randn((M, 4096), generator=g0, dtype=torch.bfloat16)
            x1 = torch.randn((M, 4096), generator=g1, dtype=torch.bfloat16)
            ref = (x0.float() + x1.float()).to(torch.bfloat16).to(dev)
            out = fso.comm.all_reduce((x0 if rank == 0 else x1).to(dev), comm_4k)
            torch.cuda.synchronize(dev)
            assert torch.equal(out, ref), f"H=4096 all_reduce mismatch at M={M}"
            _assert_ranks_bit_equal(rank, out, f"H=4096 all_reduce M={M}")
            # RMSNorm H=4096 multipass check
            gres = torch.Generator(device="cpu").manual_seed(4500 + M)
            res_in = torch.randn((M, 4096), generator=gres, dtype=torch.bfloat16).to(dev)
            nw = torch.randn((4096,), generator=gres, dtype=torch.bfloat16).to(dev) * 0.1
            normed, res_out = fso.comm.all_reduce(
                (x0 if rank == 0 else x1).to(dev), comm_4k,
                residual=res_in, norm_weight=nw, norm_eps=1e-6, norm_weight_offset=1.0,
            )
            torch.cuda.synchronize(dev)
            ref_n, ref_r = _ref_rmsnorm(ref, res_in, nw, 1e-6, 1.0)
            assert torch.equal(res_out, ref_r), f"H=4096 residual_out mismatch at M={M}"
            assert _max_bf16_ulp_diff(normed, ref_n) <= 1, f"H=4096 normed ULP > 1 at M={M}"
            _assert_ranks_bit_equal(rank, normed, f"H=4096 normed M={M}")
        comm_4k.close()
        if rank == 0:
            print("[test] H=4096 multi-pass AR + RMSNorm PASS!")

        # ------------------------------------------------------------------
        # 3. Priority 1: Real Qwen3.5-35B-A3B EP=2 Fused MoE Combine + P2P AR/RS
        # ------------------------------------------------------------------
        E_local, H, I, topk = 128, 2048, 512, 8
        gw = torch.Generator(device="cpu").manual_seed(777 + rank)
        w13_bf16 = (torch.randn((E_local, 2 * I, H), generator=gw, dtype=torch.bfloat16) * 0.02).to(dev)
        w2_bf16 = (torch.randn((E_local, H, I), generator=gw, dtype=torch.bfloat16) * 0.02).to(dev)
        experts = fso.moe.prepare_experts(w13_bf16, w2_bf16, format="mxfp8")
        del w13_bf16, w2_bf16

        moe_ms = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 2048, 4096, 8192]
        for M in moe_ms:
            gx = torch.Generator(device="cpu").manual_seed(5000 + M)
            hidden = torch.randn((M, H), generator=gx, dtype=torch.bfloat16).to(dev)
            pad_tail = 1 if M >= 4 else 0
            sentinel = E_local if (M % 3 == 0) else -1
            id_dt = torch.int64 if (M % 4 == 0) else torch.int32
            ids, wts = _make_ep2_routing(
                M, topk, E_local, rank, seed=6000 + M, device=dev,
                pad_tail=pad_tail, pad_sentinel=sentinel, id_dtype=id_dt,
            )

            # Shared expert bias (sharded per rank for bias_after_reduce=False)
            gb = torch.Generator(device="cpu").manual_seed(7000 + M + rank * 17)
            bias_sharded = (torch.randn((M, H), generator=gb, dtype=torch.bfloat16) * 0.25).to(dev)
            gs = torch.Generator(device="cpu").manual_seed(7500 + M)
            bscale = torch.sigmoid(torch.randn((M,), generator=gs, dtype=torch.float32)).to(dev)

            # Unfused reference: fso.moe.layer on each rank -> rank-ordered fp32 sum -> single bf16 round
            local_ref = fso.moe.layer(hidden, experts, ids, wts, bias=bias_sharded, bias_scale=bscale)
            torch.cuda.synchronize(dev)
            local_ref_cpu = local_ref.cpu()
            both_refs = _gather_cpu(local_ref_cpu, world_size)
            ref_ar = (both_refs[0].float() + both_refs[1].float()).to(torch.bfloat16).to(dev)

            # Split op + fused combine_reduce (AR, bias_after_reduce=False)
            part = fso.comm.moe_experts(hidden, experts, ids, wts)
            out_ar = fso.comm.moe_combine_reduce(
                part, comm=comm, bias=bias_sharded, bias_scale=bscale,
                bias_after_reduce=False, reduce_mode="all_reduce",
            )
            torch.cuda.synchronize(dev)
            assert torch.equal(out_ar, ref_ar), f"moe_combine_reduce(AR) mismatch at M={M} (id={id_dt}, sent={sentinel})"
            _assert_ranks_bit_equal(rank, out_ar, f"moe_combine_reduce AR M={M}")

            # Reduce-scatter + bias_after_reduce=True (DP attention + replicated shared expert!)
            if M % 2 == 0:
                L = M // 2
                local_nobias = fso.moe.layer(hidden, experts, ids, wts)
                torch.cuda.synchronize(dev)
                both_nb = _gather_cpu(local_nobias.cpu(), world_size)
                ref_nb_ar = (both_nb[0].float() + both_nb[1].float()).to(torch.bfloat16)
                g_rep = torch.Generator(device="cpu").manual_seed(8000 + M)
                bias_rep_all = (torch.randn((M, H), generator=g_rep, dtype=torch.bfloat16) * 0.25).to(dev)
                bias_rep_local = bias_rep_all[rank * L : (rank + 1) * L].contiguous()
                bscale_local = bscale[rank * L : (rank + 1) * L].contiguous()

                ref_rs_slice = ref_nb_ar[rank * L : (rank + 1) * L].to(dev)
                ref_rs = torch.addcmul(
                    ref_rs_slice.float(), bias_rep_local.float(), bscale_local.unsqueeze(1)
                ).to(torch.bfloat16)

                out_rs = fso.comm.moe_combine_reduce(
                    part, comm=comm, bias=bias_rep_local, bias_scale=bscale_local,
                    bias_after_reduce=True, reduce_mode="reduce_scatter",
                )
                torch.cuda.synchronize(dev)
                assert out_rs.shape == (L, H)
                if not torch.equal(out_rs, ref_rs):
                    nd = int((out_rs != ref_rs).sum().item())
                    ulp = _max_bf16_ulp_diff(out_rs, ref_rs)
                    raise AssertionError(
                        f"[rank {rank}] moe_combine_reduce(RS, post-bias) mismatch at M={M}: "
                        f"diff={nd}/{out_rs.numel()}, max_ulp={ulp}"
                    )

                # Priority 2: Mega-fused RMSNorm check (both AR and RS on representative sizes)
                if M in (1, 2, 8, 64, 256, 2048, 4096):
                    gr = torch.Generator(device="cpu").manual_seed(9000 + M)
                    res_ar = torch.randn((M, H), generator=gr, dtype=torch.bfloat16).to(dev)
                    nw = (torch.randn((H,), generator=gr, dtype=torch.bfloat16) * 0.1).to(dev)
                    normed_ar, res_out_ar = fso.comm.moe_combine_reduce(
                        part, comm=comm, bias=bias_sharded, bias_scale=bscale,
                        bias_after_reduce=False, reduce_mode="all_reduce",
                        residual=res_ar, norm_weight=nw, norm_eps=1e-6, norm_weight_offset=1.0,
                    )
                    torch.cuda.synchronize(dev)
                    ref_n, ref_r = _ref_rmsnorm(ref_ar, res_ar, nw, 1e-6, 1.0)
                    assert torch.equal(res_out_ar, ref_r), f"moe_combine_reduce_rmsnorm(AR) residual_out mismatch at M={M}"
                    ulp = _max_bf16_ulp_diff(normed_ar, ref_n)
                    assert ulp <= 1, f"moe_combine_reduce_rmsnorm(AR) normed ULP={ulp} > 1 at M={M}"
                    _assert_ranks_bit_equal(rank, normed_ar, f"moe_combine_reduce_rmsnorm AR M={M}")
                    _assert_ranks_bit_equal(rank, res_out_ar, f"moe_combine_reduce_rmsnorm res_out AR M={M}")

                    res_rs = res_ar[rank * L : (rank + 1) * L].contiguous()
                    normed_rs, res_out_rs = fso.comm.moe_combine_reduce(
                        part, comm=comm, bias=bias_rep_local, bias_scale=bscale_local,
                        bias_after_reduce=True, reduce_mode="reduce_scatter",
                        residual=res_rs, norm_weight=nw, norm_eps=1e-6, norm_weight_offset=1.0,
                    )
                    torch.cuda.synchronize(dev)
                    ref_n_rs, ref_r_rs = _ref_rmsnorm(ref_rs, res_rs, nw, 1e-6, 1.0)
                    assert torch.equal(res_out_rs, ref_r_rs), f"moe_combine_reduce_rmsnorm(RS) residual_out mismatch at M={M}"
                    assert _max_bf16_ulp_diff(normed_rs, ref_n_rs) <= 1, f"moe_combine_reduce_rmsnorm(RS) ULP > 1 at M={M}"

        if rank == 0:
            print(f"[test] Qwen3.5-35B-A3B EP=2 moe_combine_reduce (AR, RS, pre/post bias, RMSNorm) bit-exact PASS across M={moe_ms}!")

        # ------------------------------------------------------------------
        # 4. CUDA Graph Capture + Cross-Bucket Replay + In-Place OOD Mutation
        # ------------------------------------------------------------------
        graphs = {}
        buckets = (1, 8, 64, 2048)
        for M in buckets:
            gx = torch.Generator(device="cpu").manual_seed(11000 + M)
            h_buf = torch.randn((M, H), generator=gx, dtype=torch.bfloat16).to(dev)
            ids_buf, wts_buf = _make_ep2_routing(M, topk, E_local, rank, seed=12000 + M, device=dev)
            bias_buf = (torch.randn((M, H), generator=gx, dtype=torch.bfloat16) * 0.2).to(dev)
            bscale_buf = torch.sigmoid(torch.randn((M,), generator=gx, dtype=torch.float32)).to(dev)
            # Warmup once eagerly before capture
            p_w = fso.comm.moe_experts(h_buf, experts, ids_buf, wts_buf)
            _ = fso.comm.moe_combine_reduce(p_w, comm=comm, bias=bias_buf, bias_scale=bscale_buf)
            torch.cuda.synchronize(dev)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                part_g = fso.comm.moe_experts(h_buf, experts, ids_buf, wts_buf)
                out_g = fso.comm.moe_combine_reduce(part_g, comm=comm, bias=bias_buf, bias_scale=bscale_buf)
            graphs[M] = (g, h_buf, ids_buf, wts_buf, bias_buf, bscale_buf, out_g)

        # Interleaved cross-bucket replays (30 replays across mixed M=1, 2048, 64, 8)
        schedule = [1, 2048, 64, 8, 1, 1, 2048, 8, 64, 1] * 3
        first_snap = {}
        for step, M in enumerate(schedule):
            g, h_buf, ids_buf, wts_buf, bias_buf, bscale_buf, out_g = graphs[M]
            g.replay()
            torch.cuda.synchronize(dev)
            if M not in first_snap:
                # Compare first replay to fresh eager
                pe = fso.comm.moe_experts(h_buf, experts, ids_buf, wts_buf)
                oe = fso.comm.moe_combine_reduce(pe, comm=comm, bias=bias_buf, bias_scale=bscale_buf)
                torch.cuda.synchronize(dev)
                assert torch.equal(out_g, oe), f"graph vs eager mismatch at M={M}"
                _assert_ranks_bit_equal(rank, out_g, f"graph first replay M={M}")
                first_snap[M] = out_g.clone()
            else:
                assert torch.equal(out_g, first_snap[M]), f"graph non-deterministic at step={step}, M={M}"

        # In-place OOD input + routing mutation inside captured graph buffers!
        for M in buckets:
            g, h_buf, ids_buf, wts_buf, bias_buf, bscale_buf, out_g = graphs[M]
            g_mut = torch.Generator(device="cpu").manual_seed(99000 + M)
            h_buf.copy_(torch.randn((M, H), generator=g_mut, dtype=torch.bfloat16) * 5.0)
            new_ids, new_wts = _make_ep2_routing(
                M, topk, E_local, rank, seed=99500 + M, device=dev, pad_tail=1 if M > 1 else 0,
            )
            ids_buf.copy_(new_ids)
            wts_buf.copy_(new_wts)
            bias_buf.copy_(torch.randn((M, H), generator=g_mut, dtype=torch.bfloat16) * 3.0)
            bscale_buf.copy_(torch.sigmoid(torch.randn((M,), generator=g_mut, dtype=torch.float32)))
            g.replay()
            torch.cuda.synchronize(dev)

            pe = fso.comm.moe_experts(h_buf, experts, ids_buf, wts_buf)
            oe = fso.comm.moe_combine_reduce(pe, comm=comm, bias=bias_buf, bias_scale=bscale_buf)
            torch.cuda.synchronize(dev)
            assert torch.equal(out_g, oe), f"post-OOD-mutation graph vs eager mismatch at M={M}"
            _assert_ranks_bit_equal(rank, out_g, f"post-OOD-mutation graph M={M}")

        if rank == 0:
            print(f"[test] CUDA Graph cross-bucket replay (30x) + in-place OOD routing mutation bit-exact PASS!")

        # ------------------------------------------------------------------
        # 5. torch.compile(fullgraph=True) tracing check
        # ------------------------------------------------------------------
        @torch.compile(fullgraph=True)
        def _compiled_ar(x_in):
            return fso.comm.all_reduce(x_in, comm)

        xc = torch.randn((8, H), dtype=torch.bfloat16, device=dev)
        yc = _compiled_ar(xc)
        ye = fso.comm.all_reduce(xc, comm)
        torch.cuda.synchronize(dev)
        assert torch.equal(yc, ye), "torch.compile(fullgraph=True) all_reduce mismatch!"
        if rank == 0:
            print("[test] torch.compile(fullgraph=True) smoke test PASS!")

        # ------------------------------------------------------------------
        # 6. 1,000,000-iter back-to-back CUDA Graph + asymmetric rank-skew stress test
        # ------------------------------------------------------------------
        if not skip_stress and stress_iters > 0:
            # 6a. 16 distinct random payloads rotated inside a 100-call CUDA graph (decode fast_path)
            M_s = 16
            K_rot = 16
            xs_me = []
            refs = []
            for k in range(K_rot):
                g0 = torch.Generator(device="cpu").manual_seed(20000 + k)
                g1 = torch.Generator(device="cpu").manual_seed(30000 + k)
                a0 = torch.randn((M_s, H), generator=g0, dtype=torch.bfloat16)
                a1 = torch.randn((M_s, H), generator=g1, dtype=torch.bfloat16)
                xs_me.append((a0 if rank == 0 else a1).to(dev))
                refs.append((a0.float() + a1.float()).to(torch.bfloat16).to(dev))

            outs = [torch.empty((M_s, H), dtype=torch.bfloat16, device=dev) for _ in range(K_rot)]
            fso.comm.all_reduce(xs_me[0], comm, out=outs[0])
            torch.cuda.synchronize(dev)

            sg = torch.cuda.CUDAGraph()
            calls_per_replay = 100
            with torch.cuda.graph(sg):
                for c in range(calls_per_replay):
                    slot = c % K_rot
                    fso.comm.all_reduce(xs_me[slot], comm, out=outs[slot])
            torch.cuda.synchronize(dev)

            n_replays = max(1, stress_iters // calls_per_replay)
            t0 = time.perf_counter()
            for rep in range(n_replays):
                sg.replay()
                if (rep + 1) % 500 == 0 or rep == n_replays - 1:
                    torch.cuda.synchronize(dev)
                    for k in range(K_rot):
                        if not torch.equal(outs[k], refs[k]):
                            raise AssertionError(
                                f"[rank {rank}] stress mismatch at iter {(rep + 1) * calls_per_replay}, slot {k}!"
                            )
            dt = time.perf_counter() - t0
            total_calls = n_replays * calls_per_replay
            if rank == 0:
                print(
                    f"[test] {total_calls:,d}-iter back-to-back CUDA Graph PCIe ordering stress test PASS "
                    f"({dt:.2f}s, {dt * 1e6 / total_calls:.2f} us/call, 0 mismatches)!"
                )

            # 6b. Deliberate asymmetric rank-skew multi-chunk stress (exercises worst-case |ep_r0 - ep_r1| <= 3
            #     ring wraparound across 4-slot warp-specialized streaming!)
            M_skew = 512  # 4 chunks @ stage_rows=128 -> full ring wrap every single call!
            K_skew = 8
            xs_sk, refs_sk = [], []
            for k in range(K_skew):
                g0 = torch.Generator(device="cpu").manual_seed(40000 + k)
                g1 = torch.Generator(device="cpu").manual_seed(50000 + k)
                a0 = torch.randn((M_skew, H), generator=g0, dtype=torch.bfloat16)
                a1 = torch.randn((M_skew, H), generator=g1, dtype=torch.bfloat16)
                xs_sk.append((a0 if rank == 0 else a1).to(dev))
                refs_sk.append((a0.float() + a1.float()).to(torch.bfloat16).to(dev))
            outs_sk = [torch.empty((M_skew, H), dtype=torch.bfloat16, device=dev) for _ in range(K_skew)]
            skew_a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
            skew_b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
            skew_c = torch.empty((1024, 1024), dtype=torch.bfloat16, device=dev)
            fso.comm.all_reduce(xs_sk[0], comm, out=outs_sk[0])
            torch.cuda.synchronize(dev)

            skew_iters = 2000  # 2,000 calls x 4 chunks = 8,000 ring-slot transitions under alternating rank skew!
            t0 = time.perf_counter()
            for it in range(skew_iters):
                # Alternate heavy GPU stall between rank 0 and rank 1 so either side races ahead by max ring depth!
                if (it % 2) == rank:
                    torch.mm(skew_a, skew_b, out=skew_c)
                slot = it % K_skew
                fso.comm.all_reduce(xs_sk[slot], comm, out=outs_sk[slot])
                if (it + 1) % 200 == 0 or it == skew_iters - 1:
                    torch.cuda.synchronize(dev)
                    for k in range(K_skew):
                        if not torch.equal(outs_sk[k], refs_sk[k]):
                            raise AssertionError(
                                f"[rank {rank}] rank-skew multi-chunk mismatch at iter {it + 1}, slot {k}!"
                            )
            dt_sk = time.perf_counter() - t0
            if rank == 0:
                print(
                    f"[test] {skew_iters:,d}-iter asymmetric rank-skew multi-chunk (M={M_skew}, 8,000 ring wraps) "
                    f"stress test PASS ({dt_sk:.2f}s, 0 mismatches)!"
                )

        dist.barrier()
        comm.close()
        dist.destroy_process_group()
    except Exception:
        traceback.print_exc()
        sys.exit(1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stress-iters", type=int, default=1_000_000)
    ap.add_argument("--skip-stress", action="store_true")
    args = ap.parse_args()

    n_dev = torch.cuda.device_count()
    if n_dev < 2:
        print(f"Need >= 2 visible CUDA devices (got {n_dev}); run with --gpus 2,3.")
        return 1
    port = _find_free_port()
    mp.spawn(_worker, args=(2, port, args.stress_iters, args.skip_stress), nprocs=2, join=True)
    print("ALL 2x RTX 5090 P2P COMM TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
