"""Two-source MoE inference benchmark. See bench/README.md for method definitions."""
from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist

H, INTER, E, K = 2048, 512, 256, 8
EP, LOCAL_E = 2, E // 2


class Batch(NamedTuple):
    x: torch.Tensor
    ids: torch.Tensor
    probs: torch.Tensor


def make_batch(m, rank, route, seed, device):
    """Recreate either source independently, including when running the single GPU control."""
    g = torch.Generator(device=device).manual_seed(seed + 2 * m + rank)
    x = torch.randn((m, H), dtype=torch.bfloat16, device=device, generator=g)
    scores = torch.randn((m, E), dtype=torch.float32, device=device, generator=g)
    if route == "uniform":
        ids = scores.topk(K, dim=1).indices
    elif route == "local":
        # Exactly round(20% of M) tokens cross GPUs, splitting their eight experts 4+4.
        lo = rank * LOCAL_E
        ids = scores[:, lo:lo + LOCAL_E].topk(K, dim=1).indices + lo
        other = LOCAL_E - lo
        mixed = torch.randperm(m, generator=g, device=device)[:round(m / 5)]
        ids[mixed, K // 2:] = scores[mixed, other:other + LOCAL_E].topk(K // 2, dim=1).indices + other
        order = torch.rand((m, K), device=device, generator=g).argsort(1)
        ids = ids.gather(1, order)
    else:
        raise ValueError(route)
    probs = torch.randn((m, K), dtype=torch.float32, device=device, generator=g).softmax(dim=1)
    return Batch(x, ids.int(), probs)


def join(inputs):
    return Batch(*(torch.cat(parts, dim=0) for parts in zip(*inputs)))


def traffic(ids, rank):
    remote = ids // LOCAL_E != rank
    return {
        "tokens_touching_local": int((~remote).any(1).sum()),
        "tokens_touching_remote": int(remote.any(1).sum()),
        "tokens_touching_both": int((remote.any(1) & (~remote).any(1)).sum()),
        "remote_token_fraction": float(remote.any(1).float().mean()),
        "remote_assignment_fraction": float(remote.float().mean()),
    }


def traffic_per_call(slot_ids, rank, calls):
    """Weight each slot by how often the timed loop actually selected it."""
    if len(slot_ids) == 1:
        return traffic(slot_ids[0], rank)
    per_slot = [traffic(ids, rank) for ids in slot_ids]
    counts = [calls // len(slot_ids) + (i < calls % len(slot_ids)) for i in range(len(slot_ids))]
    return {key: sum(n * stats[key] for n, stats in zip(counts, per_slot)) / calls for key in per_slot[0]}


def make_experts(fso, rank, seed, device, need_shard):
    """Use identical checkpoint bytes in the independent full layer and each shard."""
    g = torch.Generator(device=device).manual_seed(seed)
    def rand(n, k, low, high):
        return torch.randint(low, high, (E, n, k), dtype=torch.uint8, device=device, generator=g)

    w13, w2 = rand(2 * INTER, H // 2, 0, 256), rand(H, INTER // 2, 0, 256)
    s13, s2 = rand(2 * INTER, H // 32, 119, 122), rand(H, INTER // 32, 120, 123)

    def prepare(s):
        return fso.moe.prepare_experts(w13[s], w2[s], format="mxfp4", sw13=s13[s], sw2=s2[s])

    return prepare(slice(None)), prepare(slice(rank * LOCAL_E, (rank + 1) * LOCAL_E)) if need_shard else None


def localize(ids, rank):
    local = ids - rank * LOCAL_E
    return local.masked_fill((local < 0) | (local >= LOCAL_E), -1)


def all_gather(tensor):
    out = tensor.new_empty((EP * tensor.size(0), *tensor.shape[1:]))
    dist.all_gather_into_tensor(out, tensor)
    return out


class Nccl:
    """AllGather activations and both router outputs. Scatter the sum of rank partials."""

    def __init__(self, rank):
        self.rank = rank

    def dispatch(self, batch):
        x, ids, probs = map(all_gather, batch)
        return Batch(x, localize(ids, self.rank), probs), None

    def combine(self, partial, handle):
        result = partial.new_empty((partial.size(0) // EP, H))
        dist.reduce_scatter_tensor(result, partial, op=dist.ReduceOp.SUM)
        return result


def pack_rows(batch):
    # Copy bits without a floating-point conversion, two BF16 lanes per word.
    return torch.cat((batch.x.view(torch.int32), batch.ids, batch.probs.view(torch.int32)), dim=1)


def unpack_rows(words, rank):
    x, ids, probs = words.split((H // 2, K, K), dim=1)
    # FSO skips every ID outside [0, LOCAL_E), so subtracting the offset
    # suffices here. The elementwise subtraction also makes the IDs contiguous.
    return Batch(x.view(torch.bfloat16).contiguous(), ids - rank * LOCAL_E,
                 probs.view(torch.float32).contiguous())


class PackedNccl(Nccl):
    """One AllGather with pack and unpack inside the timed boundary."""

    def dispatch(self, batch):
        return unpack_rows(all_gather(pack_rows(batch)), self.rank), None


class FsoReduceScatter(PackedNccl):
    """SM120 PCIe control. Only the return path differs from PackedNccl."""

    def __init__(self, rank, fso, p2p, ep2=None):
        super().__init__(rank)
        self.p2p = p2p
        self.ep2 = ep2
        self.reduce_scatter = fso.comm.reduce_scatter

    def combine(self, partial, handle):
        if self.ep2 is not None:
            return self.ep2.combine(partial)
        return self.reduce_scatter(partial, self.p2p)


class FsoP2P:
    """Expose the public context's isolated phases with the same interface as the controls."""

    def __init__(self, ep2):
        self.ep2 = ep2

    def dispatch(self, batch):
        return Batch(*self.ep2.dispatch(*batch)), None

    def combine(self, partial, handle):
        return self.ep2.combine(partial)


def close_p2p(p2p, completed):
    # P2PComm.close() unmaps the peer and immediately frees its own export.
    # Separate the two operations so neither exporter frees a mapped allocation.
    # On failure leave the export to process cleanup, without another collective.
    local = p2p._local_base
    p2p._local_base = 0
    p2p.close()
    if completed:
        from fish_scales_ops._ops.comm import cuda_free_ptr

        dist.barrier()
        cuda_free_ptr(local, p2p.device_index)


def mask_capacity(received, valid_rows, rows):
    # GPU-only receive counts. The non-expanded DeepEP tail is uninitialized.
    valid = rows < valid_rows
    return Batch(received.x, torch.where(valid, received.ids, -1), torch.where(valid, received.probs, 0.0))


class DeepEP:
    """DeepEP v2 EPBuffer, one received row per (source token, destination rank)."""

    def __init__(self, buffer, m, device, cpu_sync, num_sms):
        import deep_ep
        self.idx_dtype = deep_ep.topk_idx_t
        self.buffer = buffer
        self.cpu_sync = cpu_sync
        self.m = m
        self.rows = torch.arange(EP * m, device=device, dtype=torch.int32)[:, None]
        self.num_sms = num_sms

    def dispatch(self, batch):
        # A fresh dispatch (including layout) belongs to each forward. The default
        # current-stream wait orders both EP calls with FSO, also during capture.
        x, ids, probs, handle, _ = self.buffer.dispatch(
            batch.x, topk_idx=batch.ids.to(self.idx_dtype), topk_weights=batch.probs,
            num_experts=E, num_max_tokens_per_rank=self.m, num_sms=self.num_sms,
            do_expand=False, do_cpu_sync=self.cpu_sync,
        )
        received = Batch(x, ids.int(), probs)
        if not self.cpu_sync:
            received = mask_capacity(received, handle.psum_num_recv_tokens_per_scaleup_rank[-1], self.rows)
        return received, handle

    def combine(self, partial, handle):
        # FSO already multiplied each FC2 result by its original router probability.
        return self.buffer.combine(partial, handle)[0]


def identity_partial(received):
    """Return one copy per participating rank, selecting zero for inactive NCCL rows."""
    active = (received.ids >= 0) & (received.ids < LOCAL_E)
    return torch.where(active.any(1, keepdim=True), received.x, 0)


def identity_reference(batch):
    destinations = batch.ids // LOCAL_E
    copies = 1 + (destinations != destinations[:, :1]).any(1, keepdim=True).int()
    return batch.x * copies


def check_dispatch(received, handle, sources, rank):
    """Match source tokens, local IDs and probabilities exactly outside timed regions."""
    ids = localize(sources.ids, rank)
    if handle is None:
        rows = torch.arange(len(ids), device=ids.device)
        # Canonicalize the out-of-range sentinels used by the packed control.
        received = received._replace(ids=localize(received.ids, 0))
    else:
        n = int(handle.psum_num_recv_tokens_per_scaleup_rank[-1])
        rows = handle.recv_src_metadata[:n, 0].long()
        wanted = (ids >= 0).any(1).nonzero().flatten()
        torch.testing.assert_close(rows.sort().values, wanted, rtol=0, atol=0)
        if (received.ids[n:] != -1).any() or (received.probs[n:] != 0).any():
            raise AssertionError("Unmasked DeepEP capacity rows")
    for got, want in zip(received, Batch(sources.x, ids, sources.probs)):
        torch.testing.assert_close(got[:len(rows)], want[rows], rtol=0, atol=0)
    return {
        "received_rows": len(rows),
        "capacity_rows": len(received.x),
        "local_assignments": int((ids >= 0).sum()),
    }


def check_output(y, reference, exact=False):
    if y.shape != reference.shape or y.dtype != torch.bfloat16:
        raise AssertionError((y.shape, y.dtype, reference.shape))
    if exact:
        torch.testing.assert_close(y, reference, rtol=0, atol=0)
    delta = y.float() - reference.float()
    norm = torch.linalg.vector_norm
    rel = norm(delta) / norm(reference.float()).clamp_min(1e-12)
    by_row = norm(delta, dim=1) / norm(reference.float(), dim=1).clamp_min(1e-12)
    result = {"rel_l2": float(rel), "max_row_rel_l2": float(by_row.max()), "max_abs": float(delta.abs().max())}
    if not (result["rel_l2"] <= 0.01 and result["max_row_rel_l2"] <= 0.02):
        raise AssertionError(f"Mismatch vs unsharded FSO layer {result}")
    return result


def compare_shards(actual, batch, rank, local, strict=False):
    """Use the same shard weights and dense three-gather NCCL reference."""
    nccl = Nccl(rank)
    rx, handle = nccl.dispatch(batch)
    reference = nccl.combine(local(rx), handle)
    different = int((actual.view(torch.int16) != reference.view(torch.int16)).sum())
    if strict:
        differences = gather_ranks(different)
        if any(differences):
            raise AssertionError(f"BF16 bit differences from NCCL shards by rank: {differences}")
    errors = check_output(actual, reference)
    return {**errors, "bitwise_equal": different == 0, "different_elements": different}


def gather_ranks(data):
    if not dist.is_initialized():
        return [data]
    result = [None] * EP
    dist.all_gather_object(result, data)
    return result


def synchronize():
    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()


def prepare_call(fn, mode):
    # Initialize JIT kernels, workspaces and NCCL streams before capturing.
    for _ in range(3):
        fn()
    synchronize()
    if mode == "eager":
        return fn

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn()

    def replay():
        graph.replay()
        return out

    return replay


def summarize(samples):
    critical = [max(pair) for pair in zip(*samples)]
    ordered = sorted(critical)

    def quantile(p):
        pos = (len(ordered) - 1) * p
        i = int(pos)
        return ordered[i] + (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]) * (pos - i)

    return {
        "first_us": critical[0], "median_us": quantile(0.5), "p90_us": quantile(0.9),
        "p99_us": quantile(0.99), "samples_us": critical,
    }


def measure_hot(call, args):
    # One uninterrupted train of batches. No per-step rank/host barriers.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(args.samples + 1)]
    for event in events:
        event.record()  # allocate the event before timing
    for _ in range(args.warmup):
        call()
    synchronize()
    events[0].record()
    for stop in events[1:]:
        for _ in range(args.iters):
            call()
        stop.record()
    events[-1].synchronize()
    samples = [start.elapsed_time(end) * 1000 / args.iters for start, end in itertools.pairwise(events)]
    return summarize(gather_ranks(samples))


def measure_cold(call, args, eviction, load_slot=None):
    """Keep the eviction, input copies and both-rank rendezvous outside every event pair."""
    rendezvous = eviction.new_zeros(1)
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(args.samples * args.iters)]
    for start, stop in pairs:
        start.record()
        stop.record()

    def before_step(i):
        eviction.add_(1)
        if load_slot is not None:
            load_slot(i % args.slots)
        if dist.is_initialized():
            # Enqueue the current stream's wait for NCCL before the start event.
            dist.all_reduce(rendezvous, async_op=True).wait()

    for i in range(args.warmup):
        before_step(i)
        call()
    synchronize()
    for i, (start, stop) in enumerate(pairs):
        before_step(i)
        start.record()
        call()
        stop.record()
    pairs[-1][1].synchronize()
    us = [start.elapsed_time(stop) * 1000 for start, stop in pairs]
    samples = [sum(us[j:j + args.iters]) / args.iters for j in range(0, len(us), args.iters)]
    return summarize(gather_ranks(samples))


def run_method(args, method, m, rank, route, device, fso, full, shard, buffer, eviction, p2p=None, ep2=None):
    def data(layout, seed):
        if method == "single":
            return join(make_batch(m, r, layout, seed, device) for r in range(EP))
        return make_batch(m, rank, layout, seed, device)

    slots = [data(route, args.seed + i * 1000003) for i in range(args.slots)]
    fixed = slots[0]
    trial = data("local" if route == "uniform" else "uniform", args.seed + 100000)
    static = Batch(*(t.clone() for t in fixed))
    meta = {}
    if method in ("nccl", "packed"):
        comm = Nccl(rank) if method == "nccl" else PackedNccl(rank)
    elif method == "fso-p2p":
        comm = FsoP2P(ep2)
        meta.update(ep2.describe())
    elif method == "fso-rs":
        comm = FsoReduceScatter(rank, fso, p2p, ep2)
        if ep2 is not None:
            meta.update({k: v for k, v in ep2.describe().items() if k.startswith("p2p_")})
        else:
            meta.update(p2p_selftest=p2p.selftest_passed, p2p_stage_rows=p2p.stage_rows,
                        p2p_workspace_bytes=p2p.workspace_bytes)
    elif method.startswith("deepep"):
        comm = DeepEP(buffer, m, device, method == "deepep-sync", args.num_sms)
    else:
        comm = None

    def reference(batch):
        if args.comm_only:
            return identity_reference(batch)
        return fso.moe.layer(batch.x, full, batch.ids, batch.probs)

    def local(rx):
        if args.comm_only:
            return identity_partial(rx)
        return fso.moe.layer(rx.x, shard, rx.ids, rx.probs)

    def forward():
        if comm is None:
            return reference(static)
        if method == "fso-p2p" and not args.comm_only:
            return ep2.layer(static.x, shard, static.ids, static.probs)
        rx, handle = comm.dispatch(static)
        return comm.combine(local(rx), handle)

    if comm is not None:
        sources = Batch(*(all_gather(t) for t in fixed))
        rx, handle = comm.dispatch(fixed)
        meta.update(check_dispatch(rx, handle, sources, rank))
        if handle is not None:
            meta["num_sms"] = handle.num_sms
        identity = comm.combine(identity_partial(rx), handle)
        check_output(identity, identity_reference(fixed), exact=True)
        meta["identity_exact"] = True

    def load(inputs):
        for dst, src in zip(static, inputs):
            dst.copy_(src)

    expected = reference(fixed)
    expected_trial = reference(trial)
    call = prepare_call(forward, args.mode)

    def verify(label, inputs, target):
        load(inputs)
        actual = call()
        if comm is not None and (args.strict_shards or (
                args.check_shards and method != "nccl" and label in ("changed", "fixed"))):
            meta.setdefault("vs_nccl", {})[label] = compare_shards(actual, inputs, rank, local, args.strict_shards)
        return check_output(actual, target, exact=args.comm_only)

    # Mutate all three inputs at stable addresses. Even graph replay must rebuild
    # the routing layout and consume new probabilities and receive counts.
    meta["changed"] = verify("changed", trial, expected_trial)
    meta["rotated"] = []
    for i, inputs in enumerate(slots[1:], 1):
        meta["rotated"].append(verify(f"slot_{i}", inputs, reference(inputs)))
    meta["fixed"] = verify("fixed", fixed, expected)
    if args.cold:
        times = {"total": measure_cold(call, args, eviction, lambda i: load(slots[i]))}
    else:
        times = {"total": measure_hot(call, args)}
    meta["after"] = verify("after", fixed, expected)
    meta["changed_after"] = verify("changed_after", trial, expected_trial)
    call = None  # Release the full graph before capturing the isolated phases.
    if args.phases and comm is not None:
        # These are isolated measurements at the original fixed layout. Reusing
        # that handle here measures combine alone. No dispatch ever gets a handle.
        phases = {"dispatch": lambda: comm.dispatch(fixed)}
        if not args.comm_only:
            phases["local"] = lambda: local(rx)
        partial = local(rx)
        phases["combine"] = lambda: comm.combine(partial, handle)
        for name, fn in phases.items():
            phase = prepare_call(fn, args.mode)
            times[name] = measure_cold(phase, args, eviction) if args.cold else measure_hot(phase, args)
            out = phase()
            if name == "dispatch":
                check_dispatch(*out, sources, rank)
            elif name == "combine":
                check_output(out, expected, exact=args.comm_only)
            else:
                check_output(out, partial, exact=True)
            del out, phase

    by_rank = gather_ranks(meta)
    calls = args.samples * args.iters
    if method == "single":
        sends = [traffic_per_call([b.ids.chunk(EP)[r] for b in slots], r, calls) for r in range(EP)]
    else:
        sends = gather_ranks(traffic_per_call([b.ids for b in slots], rank, calls))
    return {
        "method": method, "route": route, "m": m, "global_tokens": EP * m,
        "traffic": sends, "checks": by_rank, "timing": times,
        "tokens_per_second": EP * m * 1e6 / times["total"]["median_us"],
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=["single", "replica", "nccl", "packed", "fso-rs", "fso-p2p",
                                                          "deepep", "deepep-sync"],
                        default=["nccl", "deepep"])
    parser.add_argument("--p2p-library", type=Path, default=Path(__file__).with_name("libp2p_5090.so"),
                        help="Shared library for fso-p2p on two RTX 5090s")
    parser.add_argument("--m", type=int, nargs="+", default=[1, 8, 32, 64, 128, 256, 1024])
    parser.add_argument("--routes", nargs="+", choices=["uniform", "local"], default=["uniform"])
    parser.add_argument("--mode", choices=["graph", "eager"], default="graph")
    parser.add_argument("--phases", action="store_true", help="Also measure isolated dispatch/local/combine")
    parser.add_argument("--check-shards", action="store_true", help="Compare alternative transports against NCCL shards")
    parser.add_argument("--strict-shards", action="store_true",
                        help="Fail both ranks on any BF16 bit difference from NCCL shards, including rotated inputs")
    parser.add_argument("--comm-only", action="store_true", help="Replace experts by the exact identity probe")
    parser.add_argument("--num-sms", type=int, default=0, help="DeepEP SM count (0 uses the official estimate)")
    parser.add_argument("--cold", action="store_true", help="Evict L2 and rotate input slots outside each forward")
    parser.add_argument("--slots", type=int, help="Number of cold-mode inputs (default 4)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--iters", type=int, help="Calls per sample (cold default 1, warm default 10)")
    parser.add_argument("--seed", type=int, default=1214)
    parser.add_argument("--output", type=Path, help="Append one JSON line per completed measurement")
    args = parser.parse_args()
    if args.slots is not None and not args.cold:
        parser.error("--slots requires --cold")
    if args.slots is None:
        args.slots = 4 if args.cold else 1
    if args.iters is None:
        args.iters = 1 if args.cold else 10
    if min(*args.m, args.iters, args.samples, args.warmup, args.slots) < 1:
        parser.error("M, warmup, samples, slots and iters must be positive")
    if args.num_sms < 0 or args.num_sms % 2:
        parser.error("DeepEP SM count must be an even positive number or 0 for the upstream default")
    if "deepep-sync" in args.methods and args.mode != "eager":
        parser.error("deepep-sync waits for CPU receive counts and requires --mode eager")
    if "single" in args.methods and args.methods != ["single"]:
        parser.error("Run --methods single separately as one process")
    if args.comm_only and {"single", "replica"}.intersection(args.methods):
        parser.error("--comm-only requires communication methods")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != (1 if args.methods == ["single"] else EP):
        parser.error("Launch single with one process, all other methods with two local torchrun processes")
    return args


def setup_deepep(args, rank):
    import deep_ep

    if args.num_sms > torch.cuda.get_device_properties(rank).multi_processor_count:
        raise ValueError("Requested more SMs than the device provides")
    group = dist.group.WORLD
    domain = tuple(deep_ep.get_physical_domain_size(group))
    print(f"rank={rank} DeepEP {deep_ep.__version__} physical domain (RDMA, NVLink)={domain}", flush=True)
    if domain != (1, EP):
        raise RuntimeError(f"Expected one NVLink domain with {EP} ranks, got {domain}")
    buffer = deep_ep.EPBuffer(group=group, num_max_tokens_per_rank=max(args.m), hidden=H, num_topk=K,
                              allow_hybrid_mode=False, explicitly_destroy=True)
    return buffer, deep_ep.__version__


def nccl_runtime():
    """Query the already loaded library. PyTorch's compile-time headers may differ."""
    try:
        nccl = ctypes.CDLL("libnccl.so.2", mode=os.RTLD_NOLOAD)
        version = ctypes.c_int()
        if nccl.ncclGetVersion(ctypes.byref(version)) == 0:
            return version.value
    except (OSError, AttributeError):
        pass
    return None


@torch.no_grad()
def main():
    args = parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    buffer = p2p = fso = full = shard = None
    completed = False
    eviction = None
    if args.cold:
        size = int(torch.cuda.get_device_properties(device).L2_cache_size)
        if size <= 0:
            raise RuntimeError("A valid device L2 size is required for cold runs")
        eviction = torch.zeros((3 * size + 3) // 4, device=device, dtype=torch.int32)
    details = {
        "mode": args.mode, "comm_only": args.comm_only, "seed": args.seed, "strict_shards": args.strict_shards,
        "cold": args.cold, "slots": args.slots, "eviction_bytes": eviction.nbytes if args.cold else 0,
        "warmup": args.warmup, "samples": args.samples, "iters": args.iters,
        "hidden": H, "intermediate": INTER, "experts": E, "topk": K, "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
    }
    try:
        if args.methods != ["single"]:
            dist.init_process_group(backend="nccl", device_id=device)
            if dist.get_rank() != rank:
                raise RuntimeError("This experiment requires a single node")
            dist.barrier()
            details["torch_nccl_version"] = torch.cuda.nccl.version()
            details["nccl_runtime"] = nccl_runtime()
        if any(method.startswith("deepep") for method in args.methods):
            buffer, details["deepep_version"] = setup_deepep(args, rank)
        use_rs = bool({"fso-rs", "fso-p2p"}.intersection(args.methods))
        context = nullcontext()
        if "fso-p2p" in args.methods:
            from fish_scales_ops.comm.ep2_5090 import MoeEP2

            context = MoeEP2(max_tokens=max(args.m), library=args.p2p_library)
        if not args.comm_only or use_rs:
            import fish_scales_ops as fso
            details.update(fso_version=getattr(fso, "__version__", "unknown"))
        if "fso-rs" in args.methods and "fso-p2p" not in args.methods:
            p2p = fso.comm.prepare(world_size=EP, rank=rank, max_tokens=EP * max(args.m), hidden=H, device=device)
            handles = gather_ranks(p2p.export_handle())
            p2p.connect(handles, timeout_ms=5000)
        if not args.comm_only:
            details.update(format="mxfp4")
            full, shard = make_experts(fso, rank, args.seed, device,
                                       use_rs or bool({"nccl", "packed", "deepep", "deepep-sync"}.intersection(args.methods)))

        with context as ep2:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for route in args.routes:
                    for m in args.m:
                        for method in args.methods:
                            if rank == 0:
                                print(f"Running {method} {args.mode} M/rank={m} route={route}", flush=True)
                            result = run_method(args, method, m, rank, route, device, fso, full, shard, buffer,
                                                eviction, p2p, ep2)
                            if rank == 0:
                                line = json.dumps({**details, **result}, allow_nan=False)
                                print(line, flush=True)
                                if args.output:
                                    args.output.parent.mkdir(parents=True, exist_ok=True)
                                    with args.output.open("a") as fp:
                                        fp.write(line + "\n")
            synchronize()
        completed = True
    finally:
        try:
            if p2p is not None:
                close_p2p(p2p, completed)
        finally:
            if buffer is not None:
                buffer.destroy()
            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
