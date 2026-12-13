"""Opt-in PCIe MoE inference for a pair of local RTX 5090 GPUs.

The CUDA component is built separately. Import and object construction do not
load the shared library, initialize CUDA, or establish a process group.
"""
from __future__ import annotations

import ctypes
import socket
from pathlib import Path

import torch
import torch.distributed as dist

__all__ = ["MoeEP2"]

H, K, LOCAL_E = 2048, 8, 128
ROW_BYTES = H * 2 + 2 * K * 4


def _exchange(value):
    both = [None, None]
    dist.all_gather_object(both, value)
    return both


def _setup_both(label, create):
    """Fail before the next IPC handshake if either local setup failed."""
    result = error = None
    try:
        result = create()
    except Exception as exc:  # noqa: BLE001 - propagate every local setup error before peer IPC
        error = f"{type(exc).__name__}: {exc}"
    errors = _exchange(error)
    if any(errors):
        raise RuntimeError(f"MoeEP2 {label} failed on at least one rank: {errors}")
    return result


def _validate_pair(peers):
    if len(peers) != 2 or peers[0]["host"] != peers[1]["host"]:
        raise RuntimeError("MoE AllGather requires two local ranks")
    if not all(p["uuid"] for p in peers) or peers[0]["uuid"] == peers[1]["uuid"]:
        raise RuntimeError("Two distinct GPU UUIDs are required")
    for rank, p in enumerate(peers):
        if (p["name"] != "NVIDIA GeForce RTX 5090" or p["sm"] != (12, 0)
                or p["visible"] != 2 or p["device"] != rank or not p["peer"]
                or p["peer_uuid"] != peers[1 - rank]["uuid"]):
            raise RuntimeError(f"Expected two RTX 5090s with bidirectional peer access, got {peers}")
    if peers[0]["max_tokens"] != peers[1]["max_tokens"]:
        raise RuntimeError("Both ranks must use the same token capacity")


def _check_pair(max_tokens):
    if not dist.is_initialized() or dist.get_world_size() != 2:
        raise RuntimeError("Initialize exactly two processes first")
    if not torch.cuda.is_available():
        raise RuntimeError("MoeEP2 requires CUDA")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Initialize MoeEP2 outside CUDA graph capture")
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    visible = torch.cuda.device_count()
    peer = torch.cuda.get_device_properties(1 - dev) if visible == 2 else None
    info = {"host": socket.gethostname(), "device": dev, "visible": visible, "name": props.name,
            "sm": (props.major, props.minor), "uuid": str(getattr(props, "uuid", "") or ""),
            "peer_uuid": str(getattr(peer, "uuid", "") or ""),
            "peer": visible == 2 and torch.cuda.can_device_access_peer(dev, 1 - dev),
            "max_tokens": max_tokens}
    _validate_pair(_exchange(info))


def _connect_pair(comm):
    """Validate both exported layouts before the FSO self-test touches peer memory."""
    torch.cuda.synchronize(comm.device)
    layout = (comm.max_tokens, comm.hidden, comm.stage_rows, comm.max_ctas,
              comm.num_slots, comm.workspace_bytes)
    peers = _exchange((layout, comm.export_handle()))
    if peers[0][0] != peers[1][0]:
        raise RuntimeError("P2P workspace layouts differ between ranks")
    comm.connect([peer[1] for peer in peers], timeout_ms=5000)


def _release_pair(comm, *, completed):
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
    if not all(isinstance(t, torch.Tensor) and t.ndim == 2 for t in tensors):
        raise ValueError("Expected three 2-D tensors")
    m = tensors[0].size(0)
    if not 1 <= m <= max_tokens:
        raise ValueError(f"Expected 1..{max_tokens} rows, got {m}")
    for t, width, dtype in zip(tensors, (H, K, K), (torch.bfloat16, torch.int32, torch.float32)):
        if (t.shape != (m, width) or t.dtype != dtype or t.device != device
                or not t.is_contiguous() or t.data_ptr() % 16):
            raise ValueError(f"Expected contiguous 16-byte aligned {dtype} [{m}, {width}] on {device}")
    return m


class MoeEP2:
    """Collective context for two equal-size batches and 128 MXFP4A8 experts per rank.

    Initialize a two-rank torch.distributed group and select device i on rank i.
    Pass the shared library produced by bench/build_p2p_5090.sh explicitly.
    All communication must follow the same order and batch sizes on both ranks.
    Use one ordered stream per context, warm up before graph capture and finish
    all replays before leaving the context. The context owns the IPC pointers.

    For example

        with MoeEP2(max_tokens=1024, library="/opt/fso/libp2p_5090.so") as ep:
            output = ep.layer(x, local_experts, topk_ids, topk_weights)
    """

    def __init__(self, max_tokens: int, *, library: str | Path):
        if type(max_tokens) is not int or not 1 <= max_tokens <= 1 << 20:
            raise ValueError("Expected a positive per-rank capacity of at most 1048576")
        self.max_tokens = max_tokens
        self.library = Path(library)
        self._ag = self._rs = self._stream = None

    def __enter__(self):
        if self._ag is not None:
            raise RuntimeError("MoeEP2 context is already active")
        _check_pair(self.max_tokens)
        from . import prepare

        self.device = torch.device("cuda", torch.cuda.current_device())
        def bind():
            lib = ctypes.CDLL(str(self.library.resolve(strict=True)))
            launch = lib.launch_moe_ag_5090
            launch.argtypes = [ctypes.POINTER(_Ring), ctypes.c_int] + [ctypes.c_void_p] * 7
            launch.restype = ctypes.c_int
            return lib, launch

        self._lib, self._launch = _setup_both("library load", bind)

        # Keep the gather and reduction rings independent across graph replays.
        stage_rows = min(1024, (self.max_tokens + 127) // 128 * 128)
        rank = dist.get_rank()
        try:
            self._ag = _setup_both("AllGather allocation", lambda: prepare(
                world_size=2, rank=rank, max_tokens=self.max_tokens,
                hidden=ROW_BYTES // 2, stage_rows=stage_rows, device=self.device))
            _connect_pair(self._ag)
            self._ring = _ring(self._ag.kernel_descriptors(), rank)
            self._rs = _setup_both("ReduceScatter allocation", lambda: prepare(
                world_size=2, rank=rank, max_tokens=2 * self.max_tokens, hidden=H, device=self.device))
            _connect_pair(self._rs)
        except BaseException:
            self._close(completed=False)
            raise
        return self

    def _current_stream(self):
        if self._ag is None or self._rs is None:
            raise RuntimeError("Use MoeEP2 inside its context")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("MoeEP2 must run on the owning device")
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if self._stream is not None and stream != self._stream:
            raise RuntimeError("Use one ordered stream per MoeEP2 instance")
        self._stream = stream
        return stream

    def dispatch(self, hidden, topk_ids, topk_w):
        """Gather BF16 [M,2048], int32 [M,8] global IDs and FP32 [M,8] weights.

        Inputs must be contiguous, 16-byte aligned CUDA tensors. The three
        outputs have 2M rows in source rank order. Remote IDs become -1, local
        IDs are offset into [0,128), and weights retain their exact bit pattern.
        """
        stream = self._current_stream()
        inputs = hidden, topk_ids, topk_w
        m = _check_inputs(inputs, self.device, self.max_tokens)
        outputs = tuple(t.new_empty((2 * m, t.size(1))) for t in inputs)
        status = self._launch(ctypes.byref(self._ring), m, *(t.data_ptr() for t in inputs + outputs), stream)
        if status:
            raise RuntimeError(f"MoE AllGather CUDA launch error {status}")
        return outputs

    def combine(self, partial):
        """Sum already weighted BF16 [2M,2048] partials and return this rank's M rows."""
        self._current_stream()
        if (not isinstance(partial, torch.Tensor) or partial.ndim != 2 or partial.size(1) != H or partial.size(0) % 2
                or not 1 <= partial.size(0) // 2 <= self.max_tokens
                or partial.device != self.device or partial.dtype != torch.bfloat16
                or not partial.is_contiguous() or partial.data_ptr() % 16):
            raise ValueError(f"Expected contiguous 16-byte aligned BF16 [2M,{H}] on {self.device} within capacity")
        from . import reduce_scatter

        return reduce_scatter(partial, self._rs)

    def layer(self, hidden, experts, topk_ids, topk_w):
        """Dispatch, run local FSO experts with the original probabilities, then ReduceScatter."""
        from .. import moe

        if self._ag is None:
            raise RuntimeError("Use MoeEP2 inside its context")
        if (not isinstance(experts, moe.MoeExperts) or experts.kind != "mxfp4"
                or experts.arch != 120 or experts.num_experts != LOCAL_E or experts.hidden != H
                or experts.inter != 512
                or any(t.device != self.device for t in (experts.w13, experts.w2, experts.sw13, experts.sw2))):
            raise ValueError("Expected 128 local SM120 MXFP4A8 experts with H=2048 and I=512 on the owning GPU")
        x, ids, weights = self.dispatch(hidden, topk_ids, topk_w)
        return self.combine(moe.layer(x, experts, ids, weights))

    def describe(self):
        """Return workspace sizes and hardware self-test results for this active pair."""
        if self._ag is None or self._rs is None:
            raise RuntimeError("Use MoeEP2 inside its context")
        return {
            "ag_selftest": self._ag.selftest_passed,
            "ag_stage_rows": self._ag.stage_rows,
            "ag_workspace_bytes": self._ag.workspace_bytes,
            "p2p_selftest": self._rs.selftest_passed,
            "p2p_stage_rows": self._rs.stage_rows,
            "p2p_workspace_bytes": self._rs.workspace_bytes,
        }

    def _close(self, *, completed):
        ag, rs = self._ag, self._rs
        self._ag = self._rs = self._stream = None
        released = False
        try:
            if rs is not None:
                _release_pair(rs, completed=completed)
            released = completed
        finally:
            if ag is not None:
                _release_pair(ag, completed=released)

    def __exit__(self, exc_type, *_):
        self._close(completed=exc_type is None)
