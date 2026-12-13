"""Experimental MoE AllGather for two local RTX 5090s.

Invoke this file under two-process torchrun for a bytewise stress test. Both
ranks must use the same sequence of row counts on one stream, drain all graph
replays, and close the component collectively. See bench/README.md.
"""
from __future__ import annotations

import argparse
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

H, K, LOCAL_E = 2048, 8, 128
LIBRARY = Path(__file__).with_name("libp2p_5090.so")


def _test_input(m, rank, version, device):
    """Distinct bytes for each row, origin and replay, including unusual FP32 bit patterns."""
    rng = torch.Generator(device=device).manual_seed(12000 + 2 * version + rank)
    x = torch.randint(0, 256, (m, H * 2), dtype=torch.uint8, device=device, generator=rng)
    edge = torch.tensor([0, 1, 126, 127, 128, 129, 254, 255], device=device, dtype=torch.int32)
    rows = torch.arange(m, device=device, dtype=torch.int32)
    ids = (edge + rows[:, None] * 19 + version * 17 + rank * 73) % 256
    probs = torch.randint(0, 256, (m, K * 4), dtype=torch.uint8, device=device, generator=rng)
    # -0, NaN with a payload, and a subnormal value expose numeric conversion.
    probs.view(torch.int32)[:, :3] = torch.tensor([-2147483648, 0x7FC12345, 1], device=device, dtype=torch.int32)
    return x.view(torch.bfloat16), ids, probs.view(torch.float32)


def _check_bytes(inputs, output, rank):
    for i, (src, got) in enumerate(zip(inputs, output)):
        raw = src.view(torch.uint8)
        expected = raw.new_empty((raw.size(0) * 2, raw.size(1)))
        dist.all_gather_into_tensor(expected, raw)
        if i == 1:
            ids = expected.view(torch.int32)
            valid = ids // LOCAL_E == rank
            ids.copy_(torch.where(valid, ids % LOCAL_E, -1))
        torch.testing.assert_close(got.view(torch.uint8), expected, rtol=0, atol=0)


def stress(ag, m, replays):
    """Check every output after a train of replays with no other collectives in the train."""
    rank = dist.get_rank()
    static = _test_input(m, rank, 0, ag.device)
    for _ in range(3):
        result = ag.dispatch(*static)
    _check_bytes(static, result, rank)
    sources = [_test_input(m, rank, i + 1, ag.device) for i in range(replays)]
    saved = [tuple(torch.empty_like(t) for t in result) for _ in sources]
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = ag.dispatch(*static)
    for inputs, output in zip(sources, saved):
        for dst, src in zip(static, inputs):
            dst.copy_(src)
        graph.replay()
        for dst, src in zip(output, captured):
            dst.copy_(src)
    torch.cuda.synchronize()
    for inputs, output in zip(sources, saved):
        _check_bytes(inputs, output, rank)


def negative_checks(library, device):
    """Reject invalid calls, then verify a legal exchange before the normal cycles."""
    from fish_scales_ops.comm.ep2_5090 import MoeEP2

    rank = dist.get_rank()
    failures = []

    def expect(label, kind, text, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report all unexpected errors on both test ranks
            if isinstance(exc, kind) and text in str(exc):
                return
            failures.append(f"{label} raised {type(exc).__name__}: {exc}")
        else:
            failures.append(f"{label} unexpectedly succeeded")

    def open_pair(path):
        with MoeEP2(max_tokens=1, library=path):
            pass

    missing = library.with_name(f".missing-{os.getpid()}.so")
    expect("one missing library", RuntimeError, "library load failed",
           lambda: open_pair(missing if rank == 1 else library))
    with torch.cuda.stream(torch.cuda.Stream()):
        marker = torch.zeros(1, device=device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            marker.add_(1)
            expect("capture", RuntimeError, "outside CUDA graph capture", lambda: open_pair(library))
        graph.replay()
        if marker.item() != 1:
            failures.append("graph replay failed after capture rejection")

        # Both ranks reject the same malformed calls before launching a kernel.
        x, ids, probs = _test_input(1, rank, 17, device)
        with MoeEP2(max_tokens=1, library=library) as ep:
            _check_bytes((x, ids, probs), ep.dispatch(x, ids, probs), rank)
            expect("dispatch width", ValueError, "aligned", lambda: ep.dispatch(x[:, :-1], ids, probs))
            expect("combine rows", ValueError, "within capacity", lambda: ep.combine(x))
            with torch.cuda.stream(torch.cuda.Stream()):
                expect("second stream", RuntimeError, "one ordered stream", lambda: ep.dispatch(x, ids, probs))
            _check_bytes((x, ids, probs), ep.dispatch(x, ids, probs), rank)

    both = [None, None]
    dist.all_gather_object(both, failures)
    if any(both):
        raise AssertionError(f"Negative checks failed by rank {both}")
    if rank == 0:
        print("One-rank library failure, capture, shapes, stream and recovery passed", flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--m", type=int, nargs="+", default=[1, 127, 128, 129, 257, 1024, 1025, 4096])
    parser.add_argument("--replays", type=int, default=12)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--negative-checks", action="store_true", help="Check error handling and recovery first")
    args = parser.parse_args()
    if min(*args.m, args.replays, args.cycles) < 1:
        parser.error("Positive M, replays and cycles required")
    from fish_scales_ops.comm.ep2_5090 import MoeEP2

    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    timeout = timedelta(seconds=60) if args.negative_checks else None
    dist.init_process_group(backend="nccl", device_id=dev, timeout=timeout)
    try:
        if args.negative_checks:
            negative_checks(args.library, dev)
        for cycle in range(args.cycles):
            with (
                MoeEP2(max_tokens=max(args.m), library=args.library) as ag,
                torch.cuda.stream(torch.cuda.Stream()),
            ):
                for m in args.m:
                    stress(ag, m, args.replays)
                    if dist.get_rank() == 0:
                        print(f"cycle={cycle} rows={m} replays={args.replays} bytewise=ok", flush=True)
        if dist.get_rank() == 0:
            print(f"AllGather passed {args.cycles} create/release cycles", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
