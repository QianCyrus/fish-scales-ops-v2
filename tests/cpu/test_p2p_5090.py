"""CPU contracts for the opt-in dual-5090 AllGather and MoE path."""
from __future__ import annotations

import ctypes
from contextlib import nullcontext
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
         "visible": 2, "uuid": f"device-{rank}", "peer": True, "max_tokens": 4096}
        for rank in range(2)
    ]


@pytest.mark.parametrize(("key", "value"), [
    ("host", "other"), ("name", "NVIDIA RTX PRO 6000 Blackwell"), ("sm", (12, 1)),
    ("device", 0), ("visible", 4), ("uuid", "device-0"), ("uuid", ""), ("peer", False),
    ("max_tokens", 1024),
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
