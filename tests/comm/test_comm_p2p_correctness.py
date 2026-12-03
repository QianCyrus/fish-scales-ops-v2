"""2-process, 2-GPU correctness, determinism, refusal, and CUDA-Graph tests for fso.comm (SM120 P2P)."""
from __future__ import annotations

import os
import socket
import sys
import time

import pytest
import torch
import torch.distributed as dist

import fish_scales_ops as fso
from tests.utils.check import assert_bit_exact, max_bf16_ulp
from tests.utils.inputs import make_comm_inputs
from tests.utils.refs import ref_all_reduce, ref_reduce_scatter, ref_rmsnorm


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gather_cpu(obj, world_size: int):
    out = [None] * world_size
    dist.all_gather_object(out, obj)
    return out


def _assert_ranks_bit_equal(rank: int, t: torch.Tensor, label: str) -> None:
    """Verify rank 0 and rank 1 hold bit-identical bf16 tensors across the CPU Gloo group."""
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
        raise AssertionError(f"[rank {rank}] {label}: rank 0 vs rank 1 mismatch in {diff}/{t_u16.numel()} elements")


def _make_ep2_routing(
    m: int,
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
    global_ids = torch.randint(0, 2 * e_local, (m, topk), generator=g, dtype=torch.int64)
    w = torch.rand((m, topk), generator=g, dtype=torch.float32) + 0.05
    w = w / w.sum(dim=-1, keepdim=True)
    lo, hi = rank * e_local, (rank + 1) * e_local
    local_ids = torch.where((global_ids >= lo) & (global_ids < hi), global_ids - lo, torch.full_like(global_ids, -1))
    if pad_tail > 0 and m > pad_tail:
        local_ids[-pad_tail:, :] = pad_sentinel
        w[-pad_tail:, :] = 0.0
    return local_ids.to(device=device, dtype=id_dtype), w.to(device=device, dtype=torch.float32)


def _worker_comm_correctness(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)

    import fish_scales_ops as fso_w

    assert "cutlass" not in sys.modules, "cutlass leaked before P2P tests"
    assert fso_w.comm.supported(2, device=dev)
    assert not fso_w.comm.supported(4, device=dev)
    assert fso_w.comm.workspace_bytes(2, 4096, 2048, torch.bfloat16) <= 64 * 1024 * 1024

    # 1. Refusals: world_size=4, duplicate handle, peer timeout self-test.
    try:
        fso_w.comm.prepare(world_size=4, rank=0, max_tokens=64, hidden=2048, device=dev)
        raise AssertionError("prepare(world_size=4) should raise NotImplementedError")
    except NotImplementedError:
        pass

    tmp_comm = fso_w.comm.prepare(world_size=2, rank=rank, max_tokens=64, hidden=2048, device=dev)
    tmp_handles = _gather_cpu(tmp_comm.export_handle(), world_size)
    if rank == 0:
        try:
            tmp_comm.connect([tmp_handles[0], tmp_handles[0]], timeout_ms=200)
            raise AssertionError("connect with duplicate handle should raise ValueError")
        except ValueError:
            pass
        t0 = time.perf_counter()
        try:
            tmp_comm.connect(tmp_handles, timeout_ms=250)
            raise AssertionError("connect without peer should time out")
        except RuntimeError as e:
            assert "TIMED OUT" in str(e), f"unexpected timeout msg: {e}"
            assert (time.perf_counter() - t0) < 3.0
    dist.barrier()
    tmp_comm.close()

    # 2. Main communicator prepare + connect (0 PyTorch caching allocator bytes!).
    torch.cuda.synchronize(dev)
    mem_before = torch.cuda.memory_allocated(dev)
    comm = fso_w.comm.prepare(world_size=2, rank=rank, max_tokens=4096, hidden=2048, dtype=torch.bfloat16, device=dev)
    handles = _gather_cpu(comm.export_handle(), world_size)
    comm.connect(handles, timeout_ms=5000)
    torch.cuda.synchronize(dev)
    mem_after = torch.cuda.memory_allocated(dev)
    assert mem_after == mem_before, f"P2PComm leaked {mem_after - mem_before} bytes into caching allocator"
    assert comm.connected and comm.selftest_passed

    # 3. Standalone all_reduce & reduce_scatter (+ fused RMSNorm, OOD, H=4096 multi-pass).
    for m in (0, 1, 2, 8, 64, 256, 2048):
        ood = m in (8, 64)
        inp = make_comm_inputs(m, 2048, rank=rank, world_size=2, device=dev, seed=1000 + m, with_rmsnorm=True, ood=ood)
        ref_ar = ref_all_reduce([t.to(dev) for t in inp.x_all])
        out_ar = fso_w.comm.all_reduce(inp.x_local, comm)
        torch.cuda.synchronize(dev)
        assert_bit_exact(out_ar, ref_ar, msg=f"all_reduce m={m}")
        if m > 0:
            _assert_ranks_bit_equal(rank, out_ar, f"all_reduce m={m}")

            norm_ar, res_ar = fso_w.comm.all_reduce(
                inp.x_local, comm, residual=inp.residual, norm_weight=inp.norm_weight, norm_eps=1e-6, norm_weight_offset=1.0
            )
            torch.cuda.synchronize(dev)
            ref_n, ref_r = ref_all_reduce(
                [t.to(dev) for t in inp.x_all], residual=inp.residual, norm_weight=inp.norm_weight,
                norm_eps=1e-6, norm_weight_offset=1.0,
            )
            assert_bit_exact(res_ar, ref_r, msg=f"all_reduce_rmsnorm res_out m={m}")
            assert max_bf16_ulp(norm_ar, ref_n) <= 1, f"all_reduce_rmsnorm normed ULP > 1 m={m}"
            _assert_ranks_bit_equal(rank, norm_ar, f"all_reduce_rmsnorm normed m={m}")

        if m % 2 == 0:
            l_rows = m // 2
            ref_rs = ref_reduce_scatter([t.to(dev) for t in inp.x_all], rank)
            out_rs = fso_w.comm.reduce_scatter(inp.x_local, comm)
            torch.cuda.synchronize(dev)
            assert out_rs.shape == (l_rows, 2048)
            assert_bit_exact(out_rs, ref_rs, msg=f"reduce_scatter m={m}")
            if m > 0:
                res_rs_in = inp.residual[rank * l_rows : (rank + 1) * l_rows].contiguous()
                n_rs, r_rs = fso_w.comm.reduce_scatter(
                    inp.x_local, comm, residual=res_rs_in, norm_weight=inp.norm_weight,
                    norm_eps=1e-6, norm_weight_offset=1.0,
                )
                torch.cuda.synchronize(dev)
                ref_nrs, ref_rrs = ref_reduce_scatter(
                    [t.to(dev) for t in inp.x_all], rank, residual=res_rs_in, norm_weight=inp.norm_weight,
                    norm_eps=1e-6, norm_weight_offset=1.0,
                )
                assert_bit_exact(r_rs, ref_rrs, msg=f"reduce_scatter_rmsnorm res_out m={m}")
                assert max_bf16_ulp(n_rs, ref_nrs) <= 1, f"reduce_scatter_rmsnorm normed ULP > 1 m={m}"

    # Multi-pass H=4096 path.
    comm_4k = fso_w.comm.prepare(world_size=2, rank=rank, max_tokens=128, hidden=4096, dtype=torch.bfloat16, device=dev)
    comm_4k.connect(_gather_cpu(comm_4k.export_handle(), world_size), timeout_ms=5000)
    for m in (1, 16):
        inp4 = make_comm_inputs(m, 4096, rank=rank, world_size=2, device=dev, seed=3000 + m, with_rmsnorm=True)
        ref4 = ref_all_reduce([t.to(dev) for t in inp4.x_all])
        out4 = fso_w.comm.all_reduce(inp4.x_local, comm_4k)
        torch.cuda.synchronize(dev)
        assert_bit_exact(out4, ref4, msg=f"H=4096 all_reduce m={m}")
        _assert_ranks_bit_equal(rank, out4, f"H=4096 all_reduce m={m}")

        n4, r4 = fso_w.comm.all_reduce(
            inp4.x_local, comm_4k, residual=inp4.residual, norm_weight=inp4.norm_weight, norm_eps=1e-6, norm_weight_offset=1.0
        )
        ref_n4, ref_r4 = ref_all_reduce(
            [t.to(dev) for t in inp4.x_all], residual=inp4.residual, norm_weight=inp4.norm_weight,
            norm_eps=1e-6, norm_weight_offset=1.0,
        )
        assert_bit_exact(r4, ref_r4, msg=f"H=4096 rmsnorm res m={m}")
        assert max_bf16_ulp(n4, ref_n4) <= 1
    comm_4k.close()

    # 4. Qwen3.5-35B-A3B style EP=2 moe_experts + moe_combine_reduce (AR/RS, pre/post bias, RMSNorm).
    e_local, h, inter, topk = 64, 2048, 512, 8
    gw = torch.Generator(device="cpu").manual_seed(777 + rank)
    w13 = (torch.randn((e_local, 2 * inter, h), generator=gw, dtype=torch.float32) * 0.02).to(torch.bfloat16).to(dev)
    w2 = (torch.randn((e_local, h, inter), generator=gw, dtype=torch.float32) * 0.02).to(torch.bfloat16).to(dev)
    experts = fso_w.moe.prepare_experts(w13, w2, format="mxfp8")
    del w13, w2

    for m in (1, 2, 8, 64, 256, 1024):
        gx = torch.Generator(device="cpu").manual_seed(5000 + m)
        hidden = (torch.randn((m, h), generator=gx, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(dev)
        pad_tail = 1 if m >= 4 else 0
        sentinel = e_local if (m % 3 == 0) else -1
        id_dt = torch.int64 if (m % 4 == 0) else torch.int32
        ids, wts = _make_ep2_routing(
            m, topk, e_local, rank, seed=6000 + m, device=dev,
            pad_tail=pad_tail, pad_sentinel=sentinel, id_dtype=id_dt,
        )
        gb = torch.Generator(device="cpu").manual_seed(7000 + m + rank * 17)
        bias_sharded = (torch.randn((m, h), generator=gb, dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev)
        gs = torch.Generator(device="cpu").manual_seed(7500 + m)
        bscale = torch.sigmoid(torch.randn((m,), generator=gs, dtype=torch.float32)).to(dev)

        local_ref = fso_w.moe.layer(hidden, experts, ids, wts, bias=bias_sharded, bias_scale=bscale)
        torch.cuda.synchronize(dev)
        both_refs = _gather_cpu(local_ref.cpu(), world_size)
        ref_ar = (both_refs[0].float() + both_refs[1].float()).to(torch.bfloat16).to(dev)

        part = fso_w.comm.moe_experts(hidden, experts, ids, wts)
        out_ar = fso_w.comm.moe_combine_reduce(
            part, comm=comm, bias=bias_sharded, bias_scale=bscale,
            bias_after_reduce=False, reduce_mode="all_reduce",
        )
        torch.cuda.synchronize(dev)
        assert_bit_exact(out_ar, ref_ar, msg=f"moe_combine_reduce(AR) m={m}")
        _assert_ranks_bit_equal(rank, out_ar, f"moe_combine_reduce(AR) m={m}")

        if m % 2 == 0 and m in (2, 8, 64, 256):
            l_rows = m // 2
            local_nb = fso_w.moe.layer(hidden, experts, ids, wts)
            torch.cuda.synchronize(dev)
            both_nb = _gather_cpu(local_nb.cpu(), world_size)
            ref_nb_ar = (both_nb[0].float() + both_nb[1].float()).to(torch.bfloat16)

            g_rep = torch.Generator(device="cpu").manual_seed(8000 + m)
            bias_rep = (torch.randn((m, h), generator=g_rep, dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev)
            bias_local = bias_rep[rank * l_rows : (rank + 1) * l_rows].contiguous()
            bscale_local = bscale[rank * l_rows : (rank + 1) * l_rows].contiguous()
            ref_rs = torch.addcmul(
                ref_nb_ar[rank * l_rows : (rank + 1) * l_rows].to(dev).float(),
                bias_local.float(),
                bscale_local.unsqueeze(1),
            ).to(torch.bfloat16)

            out_rs = fso_w.comm.moe_combine_reduce(
                part, comm=comm, bias=bias_local, bias_scale=bscale_local,
                bias_after_reduce=True, reduce_mode="reduce_scatter",
            )
            torch.cuda.synchronize(dev)
            assert_bit_exact(out_rs, ref_rs, msg=f"moe_combine_reduce(RS, post-bias) m={m}")

            gr = torch.Generator(device="cpu").manual_seed(9000 + m)
            res_ar = torch.randn((m, h), generator=gr, dtype=torch.float32).to(torch.bfloat16).to(dev)
            nw = (torch.randn((h,), generator=gr, dtype=torch.float32) * 0.1).to(torch.bfloat16).to(dev)
            norm_m, res_m = fso_w.comm.moe_combine_reduce(
                part, comm=comm, bias=bias_sharded, bias_scale=bscale,
                bias_after_reduce=False, reduce_mode="all_reduce",
                residual=res_ar, norm_weight=nw, norm_eps=1e-6, norm_weight_offset=1.0,
            )
            torch.cuda.synchronize(dev)
            ref_nm, ref_rm = ref_rmsnorm(ref_ar, res_ar, nw, eps=1e-6, weight_offset=1.0)
            assert_bit_exact(res_m, ref_rm, msg=f"mega_fused res_out m={m}")
            assert max_bf16_ulp(norm_m, ref_nm) <= 1, f"mega_fused normed ULP > 1 m={m}"
            _assert_ranks_bit_equal(rank, norm_m, f"mega_fused AR m={m}")

    # 5. CUDA Graph capture + cross-bucket replay + in-place OOD & routing mutation.
    graphs = {}
    buckets = (1, 8, 64, 512)
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    for m in buckets:
        gx = torch.Generator(device="cpu").manual_seed(11000 + m)
        h_buf = (torch.randn((m, h), generator=gx, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(dev)
        ids_buf, wts_buf = _make_ep2_routing(m, topk, e_local, rank, seed=12000 + m, device=dev)
        bias_buf = (torch.randn((m, h), generator=gx, dtype=torch.float32) * 0.2).to(torch.bfloat16).to(dev)
        bscale_buf = torch.sigmoid(torch.randn((m,), generator=gx, dtype=torch.float32)).to(dev)

        p_w = fso_w.comm.moe_experts(h_buf, experts, ids_buf, wts_buf)
        _ = fso_w.comm.moe_combine_reduce(p_w, comm=comm, bias=bias_buf, bias_scale=bscale_buf)
        torch.cuda.synchronize(dev)

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            with torch.cuda.graph(cg, stream=s):
                part_g = fso_w.comm.moe_experts(h_buf, experts, ids_buf, wts_buf)
                out_g = fso_w.comm.moe_combine_reduce(part_g, comm=comm, bias=bias_buf, bias_scale=bscale_buf)
        torch.cuda.current_stream(dev).wait_stream(s)
        graphs[m] = (cg, h_buf, ids_buf, wts_buf, bias_buf, bscale_buf, out_g)

    for m in (1, 512, 64, 8, 1, 512, 8, 64):
        cg, h_buf, ids_buf, wts_buf, bias_buf, bscale_buf, out_g = graphs[m]
        cg.replay()
        torch.cuda.synchronize(dev)
        pe = fso_w.comm.moe_experts(h_buf, experts, ids_buf, wts_buf)
        oe = fso_w.comm.moe_combine_reduce(pe, comm=comm, bias=bias_buf, bias_scale=bscale_buf)
        torch.cuda.synchronize(dev)
        assert_bit_exact(out_g, oe, msg=f"cross-bucket graph!=eager m={m}")
        _assert_ranks_bit_equal(rank, out_g, f"cross-bucket graph m={m}")

    for m in buckets:
        cg, h_buf, ids_buf, wts_buf, bias_buf, bscale_buf, out_g = graphs[m]
        gm = torch.Generator(device="cpu").manual_seed(99000 + m)
        h_buf.copy_((torch.randn((m, h), generator=gm, dtype=torch.float32) * 3.0).to(torch.bfloat16))
        nids, nwts = _make_ep2_routing(
            m, topk, e_local, rank, seed=99500 + m, device=dev, pad_tail=1 if m > 1 else 0
        )
        ids_buf.copy_(nids)
        wts_buf.copy_(nwts)
        bias_buf.copy_((torch.randn((m, h), generator=gm, dtype=torch.float32) * 2.0).to(torch.bfloat16))
        bscale_buf.copy_(torch.sigmoid(torch.randn((m,), generator=gm, dtype=torch.float32)))
        cg.replay()
        torch.cuda.synchronize(dev)
        pe = fso_w.comm.moe_experts(h_buf, experts, ids_buf, wts_buf)
        oe = fso_w.comm.moe_combine_reduce(pe, comm=comm, bias=bias_buf, bias_scale=bscale_buf)
        torch.cuda.synchronize(dev)
        assert_bit_exact(out_g, oe, msg=f"post-OOD-mutation graph!=eager m={m}")
        _assert_ranks_bit_equal(rank, out_g, f"post-OOD-mutation graph m={m}")

    assert "cutlass" not in sys.modules, "cutlass imported during comm operations"
    dist.barrier()
    comm.close()
    dist.destroy_process_group()


@pytest.mark.sm90
@pytest.mark.sm100
def test_comm_non_sm120_refusal() -> None:
    """Verify fso.comm refuses non-SM120 architectures cleanly without silent fallback."""
    assert not fso.comm.supported(2, device="cuda:0")
    with pytest.raises(NotImplementedError):
        fso.comm.prepare(world_size=2, rank=0, max_tokens=64, hidden=2048, device="cuda:0")


@pytest.mark.sm120
@pytest.mark.multi_gpu
def test_comm_p2p_2gpu_correctness() -> None:
    """Spawn 2 independent rank processes over Gloo and verify SM120 P2P collectives & fused MoE combine."""
    if not fso.comm.supported(2, device="cuda:0"):
        pytest.skip("BAR1 P2P is unavailable across visible GPUs (fso.comm.supported(2) is False)")
    port = _find_free_port()
    mp_ctx = torch.multiprocessing.get_context("spawn")
    mp_ctx.spawn(_worker_comm_correctness, args=(2, port), nprocs=2, join=True)
