"""Experimental MoE AllGather for two local RTX 5090s.

Invoke this file under two-process torchrun for a bytewise stress test. Both
ranks must use the same sequence of row counts on one stream, drain all graph
replays, and close the component collectively. See bench/README.md.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import socket
from pathlib import Path

import torch
import torch.distributed as dist

H, K, LOCAL_E = 2048, 8, 128
ROW_BYTES = H * 2 + 2 * K * 4
LIBRARY = Path(__file__).with_name("libp2p_5090.so")


def _exchange(value):
    both = [None, None]
    dist.all_gather_object(both, value)
    return both


def _validate_pair(peers):
    if len(peers) != 2 or peers[0]["host"] != peers[1]["host"]:
        raise RuntimeError("MoE AllGather requires two local ranks")
    if not all(p["uuid"] for p in peers) or peers[0]["uuid"] == peers[1]["uuid"]:
        raise RuntimeError("Two distinct GPU UUIDs are required")
    for rank, p in enumerate(peers):
        if (p["name"] != "NVIDIA GeForce RTX 5090" or p["sm"] != (12, 0)
                or p["visible"] != 2 or p["device"] != rank or not p["peer"]):
            raise RuntimeError(f"Expected two RTX 5090s with bidirectional peer access, got {peers}")
    if peers[0]["max_tokens"] != peers[1]["max_tokens"]:
        raise RuntimeError("Both ranks must use the same token capacity")


def check_pair(max_tokens):
    if not dist.is_initialized() or dist.get_world_size() != 2:
        raise RuntimeError("Initialize exactly two processes first")
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    visible = torch.cuda.device_count()
    info = {"host": socket.gethostname(), "device": dev, "visible": visible, "name": props.name,
            "sm": (props.major, props.minor), "uuid": str(getattr(props, "uuid", "") or ""),
            "peer": visible == 2 and torch.cuda.can_device_access_peer(dev, 1 - dev),
            "max_tokens": max_tokens}
    _validate_pair(_exchange(info))


def connect_pair(comm):
    """Validate both exported layouts before the FSO self-test touches peer memory."""
    torch.cuda.synchronize(comm.device)
    layout = (comm.max_tokens, comm.hidden, comm.stage_rows, comm.max_ctas,
              comm.num_slots, comm.workspace_bytes)
    peers = _exchange((layout, comm.export_handle()))
    if peers[0][0] != peers[1][0]:
        raise RuntimeError("P2P workspace layouts differ between ranks")
    comm.connect([peer[1] for peer in peers], timeout_ms=5000)


def release_pair(comm, *, completed):
    """Drain and unmap both imports before releasing either exported allocation."""
    # Detach both pointers from P2PComm.close and __del__. After a failed
    # distributed operation, process teardown owns any remaining allocations.
    export, peer = comm._local_base, comm._peer_base
    comm._local_base = comm._peer_base = 0
    comm.close()
    if not completed:
        return
    from fish_scales_ops._ops.comm.base import _cudart_device_guard, _load_cudart

    torch.cuda.synchronize(comm.device)
    dist.barrier()
    lib = _load_cudart()
    with _cudart_device_guard(lib, comm.device_index):
        statuses = _exchange(lib.cudaIpcCloseMemHandle(ctypes.c_void_p(peer)))
        if any(statuses):
            raise RuntimeError(f"Peer unmap failed with CUDA statuses {statuses}")
        statuses = _exchange(lib.cudaFree(ctypes.c_void_p(export)))
        if any(statuses):
            raise RuntimeError(f"Workspace free failed with CUDA statuses {statuses}")


class _Ring(ctypes.Structure):
    _fields_ = [
        ("local_buf", ctypes.c_void_p), ("peer_buf", ctypes.c_void_p),
        ("local_flags", ctypes.c_void_p), ("peer_flags", ctypes.c_void_p),
        ("local_epochs", ctypes.c_void_p), ("rank", ctypes.c_int),
        ("stage_rows", ctypes.c_int), ("max_ctas", ctypes.c_int), ("flag_stride", ctypes.c_int),
    ]


def _ring(desc, rank):
    if not (ctypes.sizeof(_Ring) == 56 and desc["world_size"] == 2 and desc["rank"] == rank
            and desc["hidden"] == ROW_BYTES // 2 and desc["dtype_bytes"] == 2
            and desc["num_slots"] == 4 and desc["slot_mask"] == 3 and desc["flag_stride"] == 128
            and 1 <= desc["max_ctas"] <= 128 and desc["max_ctas"] <= desc["stage_rows"] <= 2048
            and desc["slot_rows_per_cta"] * desc["max_ctas"] == desc["stage_rows"]):
        raise RuntimeError("Unsupported FSO IPC ring layout")
    capacity = 4 * desc["stage_rows"] * ROW_BYTES
    for side in ("local", "peer"):
        ptr = desc[f"{side}_buf"]
        if not ptr or ptr % 16 or desc[f"{side}_flags"] - ptr < capacity:
            raise RuntimeError("Insufficient or misaligned IPC storage")
    return _Ring(*(desc[key] for key, _ in _Ring._fields_))


def _check_inputs(tensors, device, max_tokens):
    m = tensors[0].size(0)
    if not 1 <= m <= max_tokens:
        raise ValueError(f"Expected 1..{max_tokens} rows, got {m}")
    for t, width, dtype in zip(tensors, (H, K, K), (torch.bfloat16, torch.int32, torch.float32)):
        if (t.shape != (m, width) or t.dtype != dtype or t.device != device
                or not t.is_contiguous() or t.data_ptr() % 16):
            raise ValueError(f"Expected contiguous 16-byte aligned {dtype} [{m}, {width}] on {device}")
    return m


class MoEAllGather:
    """Two-rank, same-shape AllGather with GPU-side conversion to 128 local experts."""

    def __init__(self, max_tokens, library=LIBRARY):
        if not 1 <= max_tokens <= 1 << 20:
            raise ValueError("Token capacity out of range")
        check_pair(max_tokens)
        import fish_scales_ops as fso

        self.device = torch.device("cuda", torch.cuda.current_device())
        self.max_tokens = max_tokens
        self._stream = None
        self._lib = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        self._launch = self._lib.launch_moe_ag_5090
        self._launch.argtypes = [ctypes.POINTER(_Ring), ctypes.c_int] + [ctypes.c_void_p] * 7
        self._launch.restype = ctypes.c_int

        # Keep four slots even for the largest bucket. Loop over 1024-row
        # chunks when needed. This workspace never participates in reductions.
        stage_rows = min(1024, (max_tokens + 127) // 128 * 128)
        rank = dist.get_rank()
        self.comm = fso.comm.prepare(world_size=2, rank=rank, max_tokens=max_tokens,
                                     hidden=ROW_BYTES // 2, stage_rows=stage_rows, device=self.device)
        try:
            connect_pair(self.comm)
            self._ring = _ring(self.comm.kernel_descriptors(), rank)
        except BaseException:
            self.close(completed=False)
            raise

    def __call__(self, x, ids, probs):
        if self.comm is None:
            raise RuntimeError("MoE AllGather is closed")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("MoE AllGather must run on the owning device")
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if self._stream is not None and stream != self._stream:
            raise RuntimeError("Use one ordered stream per MoE AllGather")
        self._stream = stream
        inputs = x, ids, probs
        m = _check_inputs(inputs, self.device, self.max_tokens)
        outputs = tuple(t.new_empty((2 * m, t.size(1))) for t in inputs)
        status = self._launch(ctypes.byref(self._ring), m, *(t.data_ptr() for t in inputs + outputs), stream)
        if status:
            raise RuntimeError(f"MoE AllGather CUDA launch error {status}")
        return outputs

    def close(self, *, completed=True):
        if self.comm is None:
            return
        comm, self.comm = self.comm, None
        release_pair(comm, completed=completed)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.close(completed=exc_type is None)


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
        result = ag(*static)
    _check_bytes(static, result, rank)
    sources = [_test_input(m, rank, i + 1, ag.device) for i in range(replays)]
    saved = [tuple(torch.empty_like(t) for t in result) for _ in sources]
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = ag(*static)
    for inputs, output in zip(sources, saved):
        for dst, src in zip(static, inputs):
            dst.copy_(src)
        graph.replay()
        for dst, src in zip(output, captured):
            dst.copy_(src)
    torch.cuda.synchronize()
    for inputs, output in zip(sources, saved):
        _check_bytes(inputs, output, rank)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--m", type=int, nargs="+", default=[1, 127, 128, 129, 257, 1024, 1025, 4096])
    parser.add_argument("--replays", type=int, default=12)
    parser.add_argument("--cycles", type=int, default=2)
    args = parser.parse_args()
    if min(*args.m, args.replays, args.cycles) < 1:
        parser.error("Positive M, replays and cycles required")
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    dist.init_process_group(backend="nccl", device_id=dev)
    try:
        for cycle in range(args.cycles):
            with MoEAllGather(max(args.m), args.library) as ag:
                with torch.cuda.stream(torch.cuda.Stream()):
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
