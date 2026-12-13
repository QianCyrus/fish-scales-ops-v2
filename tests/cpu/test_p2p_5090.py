"""CPU contracts for the opt-in dual-5090 AllGather and MoE path."""
from __future__ import annotations

import ctypes
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from bench import bench_moe_ep as ep
from bench import p2p_5090 as probe
from fish_scales_ops.comm import ep2_5090 as ag

pytestmark = pytest.mark.cpu


def _peers():
    return [
        {"host": "node", "name": "NVIDIA GeForce RTX 5090", "sm": (12, 0), "device": rank,
         "visible": 2, "uuid": f"device-{rank}", "peer_uuid": f"device-{1 - rank}",
         "peer": True, "max_tokens": 4096}
        for rank in range(2)
    ]


@pytest.mark.parametrize(("key", "value"), [
    ("host", "other"), ("name", "NVIDIA RTX PRO 6000 Blackwell"), ("sm", (12, 1)),
    ("device", 0), ("visible", 4), ("uuid", "device-0"), ("uuid", ""), ("peer", False),
    ("max_tokens", 1024), ("peer_uuid", "device-2"),
])
def test_refuse_wrong_device_or_peer(key, value):
    peers = _peers()
    ag._validate_pair(peers)
    peers[1][key] = value
    with pytest.raises(RuntimeError):
        ag._validate_pair(peers)


def test_refuse_mismatched_workspace_before_ipc(monkeypatch):
    comm = SimpleNamespace(device=0, max_tokens=1024, hidden=2080, stage_rows=1024, max_ctas=128,
                           num_slots=4, workspace_bytes=17043456, export_handle=lambda: b"one")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(ag, "_exchange", lambda current: [current, (("different",), b"two")])
    with pytest.raises(RuntimeError, match="layouts differ"):
        ag._connect_pair(comm)


def test_ring_checks_abi_and_workspace_limits():
    capacity = 1024 * 4 * 4160
    desc = {
        "world_size": 2, "rank": 0, "hidden": 2080, "dtype_bytes": 2,
        "num_slots": 4, "slot_mask": 3, "flag_stride": 128, "stage_rows": 1024,
        "max_ctas": 128, "slot_rows_per_cta": 8, "local_buf": 4096,
        "peer_buf": 4096 + 2 * capacity, "local_flags": 4096 + capacity,
        "peer_flags": 4096 + 3 * capacity, "local_epochs": 4096 + capacity + 128 * 128,
    }
    ring = ag._ring(desc, 0)
    assert ctypes.sizeof(ring) == 56
    assert ring.local_flags == 4096 + capacity
    for key, value in [("hidden", 2048), ("stage_rows", 127), ("rank", 1), ("num_slots", 3),
                       ("flag_stride", 32), ("local_buf", 4100), ("peer_flags", 4096 + 3 * capacity - 16)]:
        with pytest.raises(RuntimeError):
            ag._ring({**desc, key: value}, 0)


def test_reject_unaligned_contiguous_slice_and_wrong_types():
    device = torch.device("cpu")
    inputs = probe._test_input(3, 0, 0, device)
    assert ag._check_inputs(inputs, device, 3) == 3
    for index in range(3):
        src = inputs[index]
        offset = torch.empty(src.numel() + 1, dtype=src.dtype)[1:].view_as(src)
        assert offset.is_contiguous() and offset.data_ptr() % 16 != 0
        for bad in (offset, src.double(), src[:, :-1]):
            broken = list(inputs)
            broken[index] = bad
            with pytest.raises(ValueError):
                ag._check_inputs(broken, device, 3)
    with pytest.raises(ValueError):
        ag._check_inputs(inputs, device, 2)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("m", [1, 127, 128, 129, 257, 1025, 4096])
def test_byte_reference_covers_last_probability(monkeypatch, rank, m):
    sources = [probe._test_input(m, r, 5, "cpu") for r in range(2)]
    gathered = list(map(torch.cat, zip(*sources)))
    refs = iter(gathered)

    def gather(dst, src):
        assert src.dtype == dst.dtype == torch.uint8
        dst.copy_(next(refs).view(torch.uint8))

    monkeypatch.setattr(ag.dist, "all_gather_into_tensor", gather)
    output = (gathered[0], ep.localize(gathered[1], rank), gathered[2].clone())
    probe._check_bytes(sources[rank], output, rank)
    refs = iter(gathered)
    output[2].view(torch.uint8)[-1, -1] ^= 1
    with pytest.raises(AssertionError):
        probe._check_bytes(sources[rank], output, rank)


@pytest.mark.parametrize("outcome", ["ok", "aborted", "unmap-error", "free-error"])
def test_both_unmaps_before_either_free(monkeypatch, outcome):
    from fish_scales_ops._ops.comm import base

    log = []
    comm = SimpleNamespace(_local_base=4096, _peer_base=8192, device_index=0, device=0)

    def detach():
        assert comm._local_base == comm._peer_base == 0
        log.append("detach")

    def exchange(status):
        log.append("exchange")
        if outcome == "unmap-error" and "free" not in log:
            return [status, 1]
        if outcome == "free-error" and "free" in log:
            return [status, 1]
        return [status, 0]

    def unmap(ptr):
        assert ptr.value == 8192
        log.append("unmap")
        return 0

    def release(ptr):
        assert ptr.value == 4096
        log.append("free")
        return 0

    comm.close = detach
    lib = SimpleNamespace(cudaIpcCloseMemHandle=unmap, cudaFree=release)
    monkeypatch.setattr(ag, "_exchange", exchange)
    monkeypatch.setattr(ag.dist, "barrier", lambda: log.append("barrier"))
    monkeypatch.setattr(ag.torch.cuda, "synchronize", lambda _: log.append("drain"))
    monkeypatch.setattr(base, "_cudart_device_guard", lambda *_: nullcontext())
    monkeypatch.setattr(base, "_load_cudart", lambda: lib)
    with pytest.raises(RuntimeError) if outcome.endswith("error") else nullcontext():
        ag._release_pair(comm, completed=outcome != "aborted")
    expected = ["detach"]
    if outcome != "aborted":
        expected += ["drain", "barrier", "unmap", "exchange"]
        if outcome != "unmap-error":
            expected += ["free", "exchange"]
    assert log == expected


def test_fso_forward_uses_only_ipc_for_data_exchange(monkeypatch):
    calls = []

    def fail(*_args, **_kwargs):
        raise AssertionError("Unexpected NCCL call in the forward")

    for fn in ("all_gather_into_tensor", "reduce_scatter_tensor", "all_reduce", "barrier"):
        monkeypatch.setattr(ag.dist, fn, fail)
    parts = [ep.make_batch(8, rank, "local", 1, "cpu") for rank in (0, 1)]
    full = ep.join(parts)
    p2p = object()

    def gather(x, ids, probs):
        assert x is parts[0].x and ids is parts[0].ids and probs is parts[0].probs
        calls.append("gather")
        return full.x, ep.localize(full.ids, 0), full.probs

    def rs(x, comm):
        assert x is full.x and comm is p2p
        calls.append("rs")
        return x.chunk(2)[0]

    context = SimpleNamespace(dispatch=gather, combine=lambda x: rs(x, p2p))
    comm = ep.FsoP2P(context)
    rx, handle = comm.dispatch(parts[0])
    assert handle is None
    assert torch.equal(comm.combine(rx.x, handle), parts[0].x)
    assert calls == ["gather", "rs"]


@pytest.mark.parametrize("remote", [False, True])
def test_strict_shard_check_detects_even_signed_zero(monkeypatch, remote):
    reference = torch.zeros((1, ep.H), dtype=torch.bfloat16)
    actual = reference.clone()
    if not remote:
        actual[0, -1] = -0.0
    monkeypatch.setattr(ep.Nccl, "dispatch", lambda self, batch: (batch, None))
    monkeypatch.setattr(ep.Nccl, "combine", lambda self, partial, handle: partial)
    monkeypatch.setattr(ep, "gather_ranks", lambda n: [n, int(remote)])
    relaxed = ep.compare_shards(actual, reference, 0, lambda x: x)
    assert relaxed["max_abs"] == 0 and relaxed["different_elements"] == int(not remote)
    with pytest.raises(AssertionError, match="bit differences"):
        ep.compare_shards(actual, reference, 0, lambda x: x, strict=True)


def test_constructor_and_eligibility_are_separate(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Unexpected library load or collective")

    monkeypatch.setattr(ag.ctypes, "CDLL", fail)
    monkeypatch.setattr(ag, "_exchange", fail)
    monkeypatch.setattr(ag.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(ag.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(ag.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ag.torch.cuda, "is_current_stream_capturing", lambda: True)
    context = ag.MoeEP2(8, library="not_installed.so")
    with pytest.raises(RuntimeError, match="outside CUDA graph capture"):
        with context:
            pass
    with pytest.raises(RuntimeError, match="inside its context"):
        context.describe()
    for capacity in (0, True, 1.25, 2**20 + 1):
        with pytest.raises(ValueError):
            ag.MoeEP2(capacity, library="not_installed.so")


def test_remote_or_local_setup_failure_ends_both_ranks(monkeypatch):
    monkeypatch.setattr(ag, "_exchange", lambda error: [error, "peer allocation failed"])
    with pytest.raises(RuntimeError, match="peer allocation failed"):
        ag._setup_both("test", object)

    def missing():
        raise OSError("unavailable library")

    monkeypatch.setattr(ag, "_exchange", lambda error: [error, None])
    with pytest.raises(RuntimeError, match="unavailable library"):
        ag._setup_both("test", missing)


def test_public_layer_uses_exactly_one_application_of_weights(monkeypatch):
    from fish_scales_ops import moe

    ctx = ag.MoeEP2(2, library="not_installed.so")
    ctx._ag = ctx._rs = object()
    ctx.device = torch.device("cpu")
    hidden, ids, weights = ep.make_batch(2, 0, "uniform", 1, "cpu")
    data = torch.empty(0)
    experts = moe.MoeExperts("mxfp4", 120, 128, 2048, 512, data, data, data, data, True)
    events = []

    def dispatch(x, idx, probs):
        assert x is hidden and idx is ids and probs is weights
        events.append("dispatch")
        return x.repeat(2, 1), ep.localize(idx.repeat(2, 1), 0), probs.repeat(2, 1)

    def layer(x, local, idx, probs):
        assert local is experts and torch.equal(probs[:2], weights)
        assert torch.equal(idx[:2], ep.localize(ids, 0))
        events.append("layer")
        return x

    def combine(partial):
        assert torch.equal(partial[:2], hidden)
        events.append("combine")
        return partial[:2]

    monkeypatch.setattr(ctx, "dispatch", dispatch)
    monkeypatch.setattr(ctx, "combine", combine)
    monkeypatch.setattr(moe, "layer", layer)
    assert torch.equal(ctx.layer(hidden, experts, ids, weights), hidden)
    assert events == ["dispatch", "layer", "combine"]
    with pytest.raises(ValueError):
        ctx.layer(hidden, object(), ids, weights)


def test_public_combine_input_and_stream_guards(monkeypatch):
    from fish_scales_ops import comm

    ctx = ag.MoeEP2(8, library="not_installed.so")
    ctx._ag = ctx._rs = object()
    ctx.device = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)
    stream = SimpleNamespace(cuda_stream=21)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    monkeypatch.setattr(comm, "reduce_scatter", lambda x, rs: x[:x.size(0) // 2])
    for invalid in [torch.empty(2, 2048), torch.empty(3, 2048, dtype=torch.bfloat16),
                    torch.empty(18, 2048, dtype=torch.bfloat16), torch.empty(4, 8, dtype=torch.bfloat16)]:
        with pytest.raises(ValueError):
            ctx.combine(invalid)
    x = torch.rand(16, 2048, dtype=torch.bfloat16)
    assert torch.equal(ctx.combine(x), x[:8])
    stream.cuda_stream = 22
    with pytest.raises(RuntimeError, match="one ordered stream"):
        ctx.combine(x)


def test_public_teardown_stops_on_prior_reduction_failure(monkeypatch):
    ctx = ag.MoeEP2(8, library="not_installed.so")
    ctx._ag, ctx._rs = "ag", "rs"
    calls = []

    def release(comm, *, completed):
        calls.append((comm, completed))
        if comm == "rs":
            raise RuntimeError("release failed")

    monkeypatch.setattr(ag, "_release_pair", release)
    with pytest.raises(RuntimeError, match="release failed"):
        ctx._close(completed=True)
    assert calls == [("rs", True), ("ag", False)]
    assert ctx._ag is None and ctx._rs is None


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("peer_failed", [False, True])
def test_gpu_negative_probe_exercises_both_ranks_and_reports_remote_errors(monkeypatch, tmp_path, rank, peer_failed):
    library = tmp_path / "libp2p_5090.so"
    device = torch.device("cpu")
    streams, opens, calls = [], [], []

    @contextmanager
    def on_stream(stream):
        streams.append(stream)
        yield
        streams.pop()

    def enter(ctx):
        opens.append(ctx.library)
        if len(opens) == 1:
            raise RuntimeError("MoeEP2 library load failed")
        if len(opens) == 2:
            raise RuntimeError("Initialize MoeEP2 outside CUDA graph capture")
        ctx._ag = ctx._rs = object()
        ctx.device = device
        ctx._ring = ag._Ring()
        ctx._launch = lambda *_: calls.append("launch") or 0
        return ctx

    def gather(out, local):
        out[rank] = local
        out[1 - rank] = ["remote error"] if peer_failed else []

    monkeypatch.setattr(probe.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(probe.dist, "all_gather_object", gather)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: SimpleNamespace(cuda_stream=len(streams)))
    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: streams[-1])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: calls.append("replay")))
    monkeypatch.setattr(torch.cuda, "graph", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(ag.MoeEP2, "__enter__", enter)
    monkeypatch.setattr(ag.MoeEP2, "__exit__", lambda *_: calls.append("close"))
    monkeypatch.setattr(probe, "_check_bytes", lambda *_: calls.append("check"))
    with pytest.raises(AssertionError, match="remote error") if peer_failed else nullcontext():
        probe.negative_checks(library, device)
    assert (opens[0] == library) == (rank == 0)
    assert opens[1:] == [library, library]
    assert calls == ["replay", "launch", "check", "launch", "check", "close"]
