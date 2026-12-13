"""CPU contracts for the two-source FSO communication benchmark."""

from types import SimpleNamespace

import pytest
import torch

from bench import bench_moe_ep as ep

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("route", ["uniform", "local"])
@pytest.mark.parametrize("m", [1, 8, 32, 1024])
def test_routes_and_identity(m, route):
    parts = [ep.make_batch(m, r, route, 1214, "cpu") for r in range(ep.EP)]
    assert not torch.equal(parts[0].x, parts[1].x)
    for rank, part in enumerate(parts):
        assert torch.equal(part.ids, ep.make_batch(m, rank, route, 1214, "cpu").ids)
        assert part.ids.sort().values.diff().gt(0).all()
        assert (part.ids >= 0).all() and (part.ids < ep.E).all()
        torch.testing.assert_close(part.probs.sum(1), torch.ones(m))
        if route == "local":
            traffic = ep.traffic(part.ids, rank)
            assert traffic["tokens_touching_local"] == m
            assert traffic["tokens_touching_remote"] == round(m / 5)
            assert traffic["tokens_touching_both"] == round(m / 5)
    full = ep.join(parts)
    local = [ep.Batch(full.x, ep.localize(full.ids, r), full.probs) for r in range(ep.EP)]
    assert torch.equal((local[0].ids >= 0), (local[1].ids < 0))
    # Filtering experts conserves the original probability of each assignment.
    total = sum(part.probs * part.ids.ge(0) for part in local)
    assert torch.equal(total, full.probs)
    combined = sum(ep.identity_partial(part) for part in local)
    ep.check_output(combined, ep.identity_reference(full), exact=True)


@pytest.mark.parametrize("rank", [0, 1])
def test_nonexpanded_dispatch_contract(rank):
    # Model a non-deterministic receive order and completely uninitialized tail.
    full = ep.join(ep.make_batch(32, r, "local", 1214, "cpu") for r in range(ep.EP))
    ids = ep.localize(full.ids, rank)
    rows = (ids >= 0).any(1).nonzero().flatten().flip(0)
    n = torch.tensor(len(rows))
    handle = SimpleNamespace(psum_num_recv_tokens_per_scaleup_rank=n[None], recv_src_metadata=rows[:, None])
    raw = ep.Batch(torch.full_like(full.x, torch.nan), torch.zeros_like(ids), torch.full_like(full.probs, torch.nan))
    raw.x[:n], raw.ids[:n], raw.probs[:n] = full.x[rows], ids[rows], full.probs[rows]
    rx = ep.mask_capacity(raw, n, torch.arange(len(ids))[:, None])
    meta = ep.check_dispatch(rx, handle, full, rank)
    assert meta["received_rows"] == len(rows)
    assert meta["capacity_rows"] == len(ids)
    assert (ep.identity_partial(rx)[n:] == 0).all()
    with pytest.raises(AssertionError):
        ep.check_dispatch(raw, handle, full, rank)
    rx.probs[0, 0] *= 2
    with pytest.raises(AssertionError):
        ep.check_dispatch(rx, handle, full, rank)


def test_error_checks_reject_bad_rows_and_nan():
    expected = torch.ones((256, 64), dtype=torch.bfloat16)
    changed = expected.clone()
    changed[0] *= 1.05
    with pytest.raises(AssertionError):
        ep.check_output(changed, expected)
    changed[0] = torch.nan
    with pytest.raises(AssertionError):
        ep.check_output(changed, expected)


def test_latency_uses_slowest_rank_per_sample():
    times = ep.summarize([[1, 30, 6], [10, 4, 20]])
    assert times["samples_us"] == [10, 30, 20]
    assert times["first_us"] == 10
    assert times["median_us"] == 20
    assert times["p90_us"] == 28


def test_cold_loop_counts_include_partial_slot_rotation():
    ids = [torch.full((1, ep.K), expert, dtype=torch.int32) for expert in (0, ep.LOCAL_E)]
    stats = ep.traffic_per_call(ids, 0, 5)
    assert stats["remote_token_fraction"] == 2 / 5
    assert stats["tokens_touching_local"] == 3 / 5
    assert stats["tokens_touching_both"] == 0


@pytest.mark.parametrize("route", ["uniform", "local"])
@pytest.mark.parametrize("m", [1, 8, 128])
def test_packed_nccl_single_gather(route, m, monkeypatch):
    inputs = [ep.make_batch(m, r, route, 1214, "cpu") for r in range(ep.EP)]
    full = ep.join(inputs)
    partials = []
    calls = []

    def gather(words):
        assert words.shape == (m, ep.H // 2 + 2 * ep.K)
        assert words.dtype == torch.int32
        calls.append(words)
        return torch.cat([ep.pack_rows(b) for b in inputs])

    monkeypatch.setattr(ep, "all_gather", gather)
    for rank, part in enumerate(inputs):
        rx, handle = ep.PackedNccl(rank).dispatch(part)
        assert handle is None
        assert len(calls) == rank + 1
        assert torch.equal(calls[-1], ep.pack_rows(part))
        assert all(t.is_contiguous() for t in rx)
        assert torch.equal(rx.x.view(torch.int16), full.x.view(torch.int16))
        assert torch.equal(rx.probs.view(torch.int32), full.probs.view(torch.int32))
        assert torch.equal(rx.ids, full.ids - rank * ep.LOCAL_E)
        ep.check_dispatch(rx, handle, full, rank)
        partials.append(ep.identity_partial(rx))
    ep.check_output(sum(partials), ep.identity_reference(full), exact=True)


@pytest.mark.parametrize("rank", [0, 1])
def test_fso_rs_reuses_packed_dispatch_and_passes_weighted_bf16_once(rank, monkeypatch):
    parts = [ep.make_batch(8, r, "local", 1214, "cpu") for r in range(ep.EP)]
    full = ep.join(parts)
    monkeypatch.setattr(ep, "all_gather", lambda _: ep.pack_rows(full))
    p2p = object()
    partial = torch.randn_like(full.x)
    result = partial.chunk(2)[rank]

    def reduce_scatter(x, comm):
        assert x is partial and x.dtype == torch.bfloat16
        assert comm is p2p
        return result

    fso = SimpleNamespace(comm=SimpleNamespace(reduce_scatter=reduce_scatter))
    transport = ep.FsoReduceScatter(rank, fso, p2p)
    rx, handle = transport.dispatch(parts[rank])
    ep.check_dispatch(rx, handle, full, rank)
    assert transport.combine(partial, handle) is result


@pytest.mark.parametrize("state", ["complete", "failed", "barrier-error"])
def test_p2p_export_outlives_both_imports(monkeypatch, state):
    from fish_scales_ops._ops import comm

    calls = []
    ipc = SimpleNamespace(_local_base=0x1234, device_index=1)

    def close():
        assert ipc._local_base == 0
        calls.append("unmap")

    def barrier():
        calls.append("barrier")
        if state == "barrier-error":
            raise RuntimeError("peer error")

    def release(ptr, device):
        assert (ptr, device) == (0x1234, 1)
        calls.append("free")

    ipc.close = close
    monkeypatch.setattr(comm, "cuda_free_ptr", release)
    monkeypatch.setattr(ep.dist, "barrier", barrier)
    if state == "barrier-error":
        with pytest.raises(RuntimeError, match="peer error"):
            ep.close_p2p(ipc, True)
        assert calls == ["unmap", "barrier"]
    else:
        ep.close_p2p(ipc, state == "complete")
        assert calls == (["unmap", "barrier", "free"] if state == "complete" else ["unmap"])
    assert ipc._local_base == 0
