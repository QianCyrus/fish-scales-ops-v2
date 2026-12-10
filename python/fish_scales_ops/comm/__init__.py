"""``fish_scales_ops.comm`` — SM120 PCIe Gen 5 P2P communicator & fused MoE combine collectives.

Public API (Issue #6):
  - prepare(world_size, rank, max_tokens, hidden, dtype=torch.bfloat16) -> P2PComm
  - workspace_bytes(world_size, max_tokens, hidden, dtype=torch.bfloat16) -> int
  - supported(world_size=2) -> bool
  - describe(comm=None) -> str
  - all_reduce(x, comm, *, residual=None, norm_weight=None, norm_eps=1e-6, norm_weight_offset=0.0, out=None)
  - reduce_scatter(x, comm, *, residual=None, norm_weight=None, norm_eps=1e-6, norm_weight_offset=0.0, out=None)
  - MoePart, moe_experts(hidden, experts, topk_ids, topk_w) -> MoePart
  - moe_combine_reduce(..., comm=..., reduce_mode="all_reduce"|"reduce_scatter", ...)

Transport properties (RTX 5090 / sm_120a over PCIe Gen 5 PHB):
  - Single cudaMalloc IPC workspace outside PyTorch's caching allocator (<= 64 MiB;
    2.02 MiB default for H=2048 bf16), so CUDA Graphs never register peer pool buffers.
  - Push-only 128-bit streaming posted stores + local-only acquire polling; zero peer atomics.
  - Deterministic fixed-rank-order FP32 summation with single RN bf16 rounding,
    guaranteeing bit-identical outputs across both ranks and across eager/graph replays.
  - Refuses MIG, unsupported world_size, missing P2P, or failed data self-test cleanly;
    never silently falls back.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import torch

from .._arch import sm_major
from .._core.device_ctx import current_device_ctx, get_device_ctx
from .._core.loader import has_aot_library
from .._ops.comm import (
    WorkspaceLayout,
    compute_workspace_layout,
    cuda_can_access_peer,
    cuda_free_ptr,
    cuda_ipc_close_handle,
    cuda_ipc_get_handle,
    cuda_ipc_open_handle,
    cuda_malloc_zeroed,
    cuda_p2p_native_atomics,
    is_mig_env,
    ptr_to_i64,
    register_comm_ops,
    run_selftest_kernel,
)

register_comm_ops()

__all__ = [
    "P2PComm",
    "MoePart",
    "prepare",
    "workspace_bytes",
    "supported",
    "describe",
    "all_reduce",
    "reduce_scatter",
    "moe_experts",
    "moe_combine_reduce",
]


def _resolve_device(device=None) -> torch.device:
    if not torch.cuda.is_available():
        raise NotImplementedError("fish_scales_ops.comm: CUDA device is required for P2P collectives.")
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"fish_scales_ops.comm: device must be CUDA, got {dev}")
    idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    return torch.device("cuda", idx)


def _bf16_contiguous_aligned(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


class P2PComm:
    """Fixed-workspace 2-rank CUDA IPC P2P communicator (zero peer atomics, CUDA-Graph safe)."""

    def __init__(
        self,
        *,
        world_size: int,
        rank: int,
        max_tokens: int,
        hidden: int,
        dtype: torch.dtype,
        device: torch.device,
        layout: WorkspaceLayout,
        local_base: int,
        local_handle: bytes,
    ) -> None:
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.peer_rank = 1 - int(rank)
        self.max_tokens = int(max_tokens)
        self.hidden = int(hidden)
        self.dtype = dtype
        self.device = device
        self.device_index = int(device.index)
        self._layout = layout
        self._local_base = int(local_base)
        self._local_handle = bytes(local_handle)
        self._peer_base = 0
        self._connected = False
        self._selftest_passed = False
        self._closed = False
        self._desc_cache: Optional[dict[str, int]] = None

    @property
    def stage_rows(self) -> int:
        return self._layout.stage_rows

    @property
    def num_slots(self) -> int:
        return self._layout.num_slots

    @property
    def max_ctas(self) -> int:
        return self._layout.max_ctas

    @property
    def workspace_bytes(self) -> int:
        return self._layout.total_bytes

    @property
    def connected(self) -> bool:
        return self._connected and not self._closed

    @property
    def selftest_passed(self) -> bool:
        return self._selftest_passed

    def export_handle(self) -> bytes:
        """Return the 64-byte CUDA IPC handle for this rank's workspace."""
        if self._closed:
            raise RuntimeError("fish_scales_ops.comm.P2PComm: communicator has been closed")
        return self._local_handle

    def connect(self, peer_handles: list[bytes] | tuple[bytes, ...], *, timeout_ms: int = 5000) -> None:
        """Map the peer rank's CUDA IPC workspace and run the mandatory BAR1 data self-test."""
        if self._closed:
            raise RuntimeError("fish_scales_ops.comm.P2PComm: communicator has been closed")
        if self._connected:
            raise RuntimeError("fish_scales_ops.comm.P2PComm: connect() was already called")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("fish_scales_ops.comm.P2PComm: connect() must run outside CUDA graph capture")
        if not isinstance(peer_handles, (list, tuple)) or len(peer_handles) != self.world_size:
            raise ValueError(
                f"fish_scales_ops.comm.P2PComm.connect: expected {self.world_size} IPC handles, "
                f"got {type(peer_handles).__name__} of length "
                f"{len(peer_handles) if hasattr(peer_handles, '__len__') else 'N/A'}"
            )
        peer_handle = peer_handles[self.peer_rank]
        if peer_handle == self._local_handle:
            raise ValueError(
                f"fish_scales_ops.comm.P2PComm.connect: rank {self.rank}'s peer handle (index {self.peer_rank}) "
                f"is identical to its own handle; verify handles were gathered across distinct GPUs/processes"
            )

        # When multiple GPUs are visible in this process (e.g. CUDA_VISIBLE_DEVICES=uuid2,uuid3),
        # fail fast if no visible peer GPU supports P2P BAR1 access with this card.
        n_devs = torch.cuda.device_count()
        if n_devs >= self.world_size:
            peer_candidates = [d for d in range(n_devs) if d != self.device_index]
            if peer_candidates and not any(cuda_can_access_peer(self.device_index, d) for d in peer_candidates):
                raise RuntimeError(
                    f"fish_scales_ops.comm.P2PComm.connect: cudaDeviceCanAccessPeer(cuda:{self.device_index}, peer) "
                    f"is False for all visible peers {peer_candidates}. Peer-to-peer BAR1 access is required; "
                    f"nothing falls back."
                )

        peer_base = cuda_ipc_open_handle(peer_handle, self.device_index)
        local_st = self._local_base + self._layout.selftest_off
        peer_st = peer_base + self._layout.selftest_off

        try:
            code, bad_idx, exp_w, obs_w = run_selftest_kernel(
                local_st, peer_st, self.rank, self.device, timeout_ms=timeout_ms,
            )
            if code != 0:
                if code == 1:
                    raise RuntimeError(
                        f"fish_scales_ops.comm.P2PComm.connect: P2P data self-test TIMED OUT ({timeout_ms} ms) "
                        f"on rank {self.rank} waiting for peer rank {self.peer_rank}. "
                        f"Check that all ranks call connect() together and P2P BAR1 writes are functional."
                    )
                if code == 2:
                    raise RuntimeError(
                        f"fish_scales_ops.comm.P2PComm.connect: P2P data self-test FAILED on rank {self.rank} "
                        f"(corrupt BAR1 write from peer rank {self.peer_rank} at word {bad_idx}: "
                        f"expected 0x{exp_w:08x}, observed 0x{obs_w:08x}). "
                        f"Refusing to use broken P2P mapping."
                    )
                if code == 3:
                    raise RuntimeError(
                        f"fish_scales_ops.comm.P2PComm.connect: P2P data self-test FAILED because peer "
                        f"rank {self.peer_rank} detected corrupt data from rank {self.rank}. "
                        f"Refusing to use broken P2P mapping."
                    )
                raise RuntimeError(
                    f"fish_scales_ops.comm.P2PComm.connect: P2P data self-test FAILED on rank {self.rank} "
                    f"waiting for peer rank {self.peer_rank} phase-2 ack (code={code})."
                )
        except Exception:
            cuda_ipc_close_handle(peer_base, self.device_index)
            raise

        self._peer_base = peer_base
        self._connected = True
        self._selftest_passed = True
        self._desc_cache = {
            "local_buf": ptr_to_i64(self._local_base),
            "peer_buf": ptr_to_i64(self._peer_base),
            "local_flags": ptr_to_i64(self._local_base + self._layout.flags_off),
            "peer_flags": ptr_to_i64(self._peer_base + self._layout.flags_off),
            "local_epochs": ptr_to_i64(self._local_base + self._layout.epochs_off),
            "local_selftest": ptr_to_i64(local_st),
            "peer_selftest": ptr_to_i64(peer_st),
            "stage_rows": self._layout.stage_rows,
            "slot_rows_per_cta": self._layout.slot_rows_per_cta,
            "num_slots": self._layout.num_slots,
            "slot_mask": self._layout.slot_mask,
            "max_ctas": self._layout.max_ctas,
            "flag_stride": self._layout.flag_stride,
            "rank": self.rank,
            "world_size": self.world_size,
            "hidden": self.hidden,
            "dtype_bytes": 2,
            "workspace_bytes": self._layout.total_bytes,
        }

    def kernel_descriptors(self) -> dict[str, int]:
        """Return fixed device addresses & staging descriptors for direct CuTe-DSL kernel binding."""
        if not self.connected or self._desc_cache is None:
            raise RuntimeError(
                "fish_scales_ops.comm.P2PComm: communicator is not connected; call connect(peer_handles) first"
            )
        return dict(self._desc_cache)

    def _descriptors_fast(self) -> dict[str, int]:
        if not self._connected or self._closed or self._desc_cache is None:
            raise RuntimeError(
                "fish_scales_ops.comm.P2PComm: communicator is not connected; call connect(peer_handles) first"
            )
        return self._desc_cache

    def close(self) -> None:
        """Close the peer CUDA IPC mapping and free the local workspace."""
        if self._closed:
            return
        self._closed = True
        self._connected = False
        self._desc_cache = None
        if self._peer_base:
            try:
                cuda_ipc_close_handle(self._peer_base, self.device_index)
            finally:
                self._peer_base = 0
        if self._local_base:
            try:
                cuda_free_ptr(self._local_base, self.device_index)
            finally:
                self._local_base = 0

    def __enter__(self) -> "P2PComm":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"P2PComm(world_size={self.world_size}, rank={self.rank}, device={self.device}, "
            f"hidden={self.hidden}, stage_rows={self.stage_rows}, num_slots={self.num_slots}, "
            f"workspace_bytes={self.workspace_bytes}, connected={self.connected}, "
            f"selftest_passed={self.selftest_passed})"
        )


def workspace_bytes(
    world_size: int,
    max_tokens: int,
    hidden: int,
    dtype: torch.dtype = torch.bfloat16,
    *,
    stage_rows: int | None = None,
) -> int:
    """Exact byte size allocated via cudaMalloc per rank for the P2P IPC workspace."""
    return compute_workspace_layout(world_size, max_tokens, hidden, dtype, stage_rows=stage_rows).total_bytes


def supported(world_size: int = 2, *, device=None) -> bool:
    """Return True if this device and topology can serve SM120 PCIe P2P collectives; never raises."""
    try:
        if world_size != 2:
            return False
        if is_mig_env():
            return False
        if not torch.cuda.is_available():
            return False
        dev = _resolve_device(device)
        ctx = get_device_ctx(dev)
        if ctx.sm_major != 12:
            return False
        if not has_aot_library():
            return False
        n_devs = torch.cuda.device_count()
        if n_devs >= 2:
            d0 = int(dev.index)
            if not any(cuda_can_access_peer(d0, d) for d in range(n_devs) if d != d0):
                return False
        return True
    except Exception:
        return False


def prepare(
    world_size: int,
    rank: int,
    max_tokens: int,
    hidden: int,
    dtype: torch.dtype = torch.bfloat16,
    *,
    device=None,
    stage_rows: int | None = None,
) -> P2PComm:
    """Allocate the rank's fixed CUDA IPC workspace and export its handle. Must run outside graph capture."""
    if is_mig_env():
        raise NotImplementedError(
            "fish_scales_ops.comm.prepare: MIG instances do not support cross-instance CUDA IPC; "
            "run without MIG or stay at tensor parallel 1."
        )
    if world_size != 2:
        raise NotImplementedError(
            f"fish_scales_ops.comm.prepare: world_size={world_size} is not served on SM120 PCIe P2P; "
            f"currently world_size=2 is supported."
        )
    if not isinstance(rank, int) or isinstance(rank, bool) or rank not in (0, 1):
        raise ValueError(f"fish_scales_ops.comm.prepare: rank must be 0 or 1 for world_size=2, got {rank!r}")

    dev = _resolve_device(device)
    ctx = get_device_ctx(dev)
    if ctx.sm_major != 12:
        raise NotImplementedError(
            f"fish_scales_ops.comm.prepare: SM120 PCIe P2P requires sm_120/sm_121, got {ctx.arch_label}."
        )
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("fish_scales_ops.comm.prepare: must be called outside CUDA graph capture")

    layout = compute_workspace_layout(world_size, max_tokens, hidden, dtype, stage_rows=stage_rows)
    local_base = cuda_malloc_zeroed(layout.total_bytes, int(dev.index))
    try:
        local_handle = cuda_ipc_get_handle(local_base, int(dev.index))
    except Exception:
        cuda_free_ptr(local_base, int(dev.index))
        raise

    return P2PComm(
        world_size=world_size,
        rank=rank,
        max_tokens=max_tokens,
        hidden=hidden,
        dtype=dtype,
        device=dev,
        layout=layout,
        local_base=local_base,
        local_handle=local_handle,
    )


def describe(comm: P2PComm | None = None) -> str:
    """Human-readable summary of SM120 P2P transport, topology, workspace, and self-test status."""
    ctx = current_device_ctx(comm.device if comm is not None else None)
    lines = [
        f"fish_scales_ops.comm: SM120 PCIe Gen 5 P2P collectives (push-only CUDA IPC, zero peer atomics).",
        f"  device: {ctx.arch_label}" + (f" ({ctx.name})" if ctx.name else ""),
        f"  supported(world_size=2): {supported(2, device=comm.device if comm is not None else None)}",
    ]
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        n_devs = torch.cuda.device_count()
        d0 = int(comm.device.index) if comm is not None else torch.cuda.current_device()
        peers = [d for d in range(n_devs) if d != d0]
        if peers:
            d1 = next((d for d in peers if cuda_can_access_peer(d0, d)), peers[0])
            lines.append(
                f"  cuda:{d0}<->cuda:{d1}: can_access_peer={cuda_can_access_peer(d0, d1)}, "
                f"native_peer_atomics={cuda_p2p_native_atomics(d0, d1)}"
            )
    if comm is not None:
        lines.append(
            f"  communicator: world_size={comm.world_size}, rank={comm.rank}, hidden={comm.hidden}, "
            f"stage_rows={comm.stage_rows}, ring_slots={comm.num_slots}, "
            f"workspace={comm.workspace_bytes / (1024 * 1024):.2f} MiB, "
            f"connected={comm.connected}, selftest_passed={comm.selftest_passed}"
        )
    return "\n".join(lines)


def _check_comm(comm: P2PComm, device: torch.device, hidden: int, op: str) -> dict[str, int]:
    if not isinstance(comm, P2PComm):
        raise TypeError(f"{op}: comm must be a P2PComm handle from fso.comm.prepare(), got {type(comm).__name__}")
    desc = comm._descriptors_fast()
    if comm.device != device:
        raise ValueError(f"{op}: input tensor is on {device}, but comm was prepared on {comm.device}")
    if hidden > comm.hidden:
        raise ValueError(
            f"{op}: tensor hidden={hidden} exceeds comm.hidden={comm.hidden}; "
            f"prepare the communicator with hidden >= {hidden}"
        )
    return desc


def _parse_reduce_mode(reduce_mode: str, op: str) -> int:
    if reduce_mode == "all_reduce":
        return 0
    if reduce_mode == "reduce_scatter":
        return 1
    raise ValueError(f"{op}: reduce_mode must be 'all_reduce' or 'reduce_scatter', got {reduce_mode!r}")


def _validate_rmsnorm_args(residual, norm_weight, out_rows: int, hidden: int, device: torch.device, op: str) -> bool:
    if residual is None and norm_weight is None:
        return False
    if residual is None or norm_weight is None:
        raise ValueError(f"{op}: residual and norm_weight must both be provided (or both None)")
    if not isinstance(residual, torch.Tensor) or residual.dim() != 2 or residual.dtype != torch.bfloat16:
        raise ValueError(f"{op}: residual must be bf16 [{out_rows}, {hidden}]")
    if tuple(residual.shape) != (out_rows, hidden) or residual.device != device:
        raise ValueError(
            f"{op}: residual must be [{out_rows}, {hidden}] on {device}, "
            f"got {tuple(residual.shape)} on {residual.device}"
        )
    if not isinstance(norm_weight, torch.Tensor) or norm_weight.dtype != torch.bfloat16 or norm_weight.numel() != hidden:
        raise ValueError(f"{op}: norm_weight must be bf16 with {hidden} elements")
    if norm_weight.device != device:
        raise ValueError(f"{op}: norm_weight is on {norm_weight.device}, expected {device}")
    return True


def _run_plain_collective(
    x: torch.Tensor,
    comm: P2PComm,
    *,
    reduce_mode: int,
    op: str,
    residual: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    out: Optional[torch.Tensor] = None,
):
    if not isinstance(x, torch.Tensor) or x.dim() != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"{op}: x must be bf16 [M, H]")
    M, H = int(x.shape[0]), int(x.shape[1])
    if reduce_mode == 1 and M % 2 != 0:
        raise ValueError(f"{op}: reduce_scatter requires M divisible by world_size=2, got M={M}")
    desc = _check_comm(comm, x.device, H, op)
    out_rows = M if reduce_mode == 0 else (M // 2)
    x_c = _bf16_contiguous_aligned(x)

    if _validate_rmsnorm_args(residual, norm_weight, out_rows, H, x.device, op):
        if out is not None:
            raise ValueError(f"{op}: out= is not supported with the RMSNorm epilogue")
        res_c = _bf16_contiguous_aligned(residual)
        nw_c = _bf16_contiguous_aligned(norm_weight.reshape(-1))
        return torch.ops.fish_scales_ops_comm.p2p_allreduce_rmsnorm(
            x_c, res_c, nw_c, float(norm_eps), float(norm_weight_offset),
            desc["local_buf"], desc["peer_buf"], desc["local_flags"], desc["peer_flags"],
            desc["local_epochs"], desc["hidden"], desc["stage_rows"], desc["slot_mask"], desc["flag_stride"],
            desc["max_ctas"], desc["rank"], reduce_mode,
        )

    if out is not None:
        torch.ops.fish_scales_ops_comm.p2p_allreduce_out(
            x_c,
            desc["local_buf"], desc["peer_buf"], desc["local_flags"], desc["peer_flags"],
            desc["local_epochs"], desc["hidden"], desc["stage_rows"], desc["slot_mask"], desc["flag_stride"],
            desc["max_ctas"], desc["rank"], reduce_mode,
            out,
        )
        return out

    return torch.ops.fish_scales_ops_comm.p2p_allreduce(
        x_c,
        desc["local_buf"], desc["peer_buf"], desc["local_flags"], desc["peer_flags"],
        desc["local_epochs"], desc["hidden"], desc["stage_rows"], desc["slot_mask"], desc["flag_stride"],
        desc["max_ctas"], desc["rank"], reduce_mode,
    )


def all_reduce(
    x: torch.Tensor,
    comm: P2PComm,
    *,
    residual: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    out: Optional[torch.Tensor] = None,
):
    """Deterministic 2-rank PCIe P2P All-Reduce on bf16 [M, H] (with optional fused Residual+RMSNorm)."""
    return _run_plain_collective(
        x, comm, reduce_mode=0, op="fso.comm.all_reduce",
        residual=residual, norm_weight=norm_weight,
        norm_eps=norm_eps, norm_weight_offset=norm_weight_offset, out=out,
    )


def reduce_scatter(
    x: torch.Tensor,
    comm: P2PComm,
    *,
    residual: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    out: Optional[torch.Tensor] = None,
):
    """Deterministic 2-rank PCIe P2P Reduce-Scatter on bf16 [2*L, H] -> [L, H] (50% PCIe bytes)."""
    return _run_plain_collective(
        x, comm, reduce_mode=1, op="fso.comm.reduce_scatter",
        residual=residual, norm_weight=norm_weight,
        norm_eps=norm_eps, norm_weight_offset=norm_weight_offset, out=out,
    )


@dataclasses.dataclass(frozen=True, eq=False)
class MoePart:
    """Uncombined down-projection slab produced by fso.comm.moe_experts(), consumed by moe_combine_reduce()."""

    dn: torch.Tensor
    slot_of_flat: torch.Tensor
    topk_w: torch.Tensor
    _keepalive: Optional[torch.Tensor] = None


def moe_experts(
    hidden: torch.Tensor,
    experts,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
) -> MoePart:
    """Run MoE routing -> gather-quantize -> FC1 (+SwiGLU) -> FC2 without combine (Issue #6 split op).

    Returns a MoePart holding the FC2 slab, slot_of_flat, and topk_w so the caller can overlap
    a shared expert on another stream, join, and then execute the single-launch fused
    fso.comm.moe_combine_reduce(part, comm=comm, ...).
    """
    from ..gemm.mxfp8 import _compact_region, _mxfp8_layer_plan
    from ..moe import MoeExperts, _bf16_storage, _require_experts_aligned

    op = "fso.comm.moe_experts"
    if not isinstance(experts, MoeExperts):
        raise TypeError(f"{op}: experts must be a MoeExperts handle from fso.moe.prepare_experts()")
    dev_sm_major = (
        get_device_ctx(hidden.device).sm_major
        if isinstance(hidden, torch.Tensor) and hidden.is_cuda
        else sm_major()
    )
    if dev_sm_major != 12 or experts.kind != "mxfp8":
        raise NotImplementedError(f"{op}: currently serves sm_120/sm_121 kind='mxfp8' experts")
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or hidden.dtype != torch.bfloat16:
        raise ValueError(f"{op}: hidden must be bf16 [M, H]")

    m, hsz = int(hidden.shape[0]), int(hidden.shape[1])
    if hsz != experts.hidden:
        raise ValueError(f"{op}: hidden width {hsz} != experts.hidden {experts.hidden}")
    if (
        topk_ids.dim() != 2
        or topk_w.dim() != 2
        or tuple(topk_ids.shape) != tuple(topk_w.shape)
        or int(topk_ids.shape[0]) != m
    ):
        raise ValueError(f"{op}: topk_ids and topk_w must both be [{m}, topk]")

    if m > 0:
        _require_experts_aligned(experts.kind, experts.w13, experts.sw13, experts.w2, experts.sw2, f"sm_{experts.arch}")

    ids = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)).contiguous()
    wts = (topk_w if topk_w.dtype == torch.float32 else topk_w.to(torch.float32)).contiguous()
    x = _bf16_storage(hidden)
    dev = x.device

    if m == 0:
        empty_dn = torch.empty((0, hsz), dtype=torch.bfloat16, device=dev)
        empty_slot = torch.empty((0,), dtype=torch.int32, device=dev)
        return MoePart(empty_dn, empty_slot, wts)

    ops = torch.ops.fish_scales_ops
    topk = int(ids.shape[1])
    num_experts = experts.num_experts
    n_w = 2 * experts.inter
    inter = experts.inter
    # Never use atomic scatter combine when we are producing a MoePart for P2P combine.
    plan = _mxfp8_layer_plan(m, topk, num_experts, n_w, hsz, inter, experts.w13_interleaved, fused_combine=False)

    if plan.compact:
        r = plan.rows
        fp8 = torch.float8_e4m3fn
        reg = _compact_region(plan, hsz, n_w)
        region = torch.empty(reg.total, device=dev, dtype=torch.uint8)
        hq = region[: r * hsz].view(fp8).view(1, r, hsz)
        sh = region[reg.sh_off : reg.sh_off + 4 * r * (hsz // 128)].view(torch.int32).view(1, hsz // 128, r)
        gu = None if plan.fused_fc1 else (
            region[reg.gu_off : reg.gu_off + 2 * r * n_w].view(torch.bfloat16).view(1, r, n_w)
        )
        dq = torch.empty(1, r, inter, device=dev, dtype=fp8)
        sd = torch.empty(1, inter // 128, r, device=dev, dtype=torch.int32)
        dn = region[: 2 * r * hsz].view(torch.bfloat16).view(1, r, hsz)

        masked_m, blk0, slot_of_flat, *_ = ops.moe_build_routing_compact(
            ids, num_experts, plan.num_blocks, False, False, None, [], None, [], False,
        )
        ops.quantize_1x32_grouped_gather_out(x, slot_of_flat, topk, 1, r, True, hq, sh)
        a1 = hq.view(r, hsz)
        if plan.fused_fc1:
            ops.linear_mxfp8_grouped_compact_swiglu(
                a1, experts.w13, sh, experts.sw13, masked_m, blk0, plan.m_cap, plan.expected_m,
                plan.max_active_groups, None, None, None, dq.view(r, inter), sd, None, None,
            )
        else:
            ops.linear_mxfp8_grouped_compact(
                a1, experts.w13, sh, experts.sw13, masked_m, blk0, plan.m_cap, plan.expected_m,
                plan.max_active_groups, None, None, None, gu.view(r, n_w), None, None,
            )
            ops.silu_chunk_mul_quantize_1x32_grouped_out(gu, slot_of_flat, True, experts.w13_interleaved, dq, sd)
        ops.linear_mxfp8_grouped_compact(
            dq.view(r, inter), experts.w2, sd, experts.sw2, masked_m, blk0, plan.m_cap, plan.expected_m,
            plan.max_active_groups, None, None, None, dn.view(r, hsz), None, None,
        )
        return MoePart(dn, slot_of_flat, wts, _keepalive=region)

    masked_m, _row_map, slot_of_flat, *_ = ops.moe_build_routing(ids, num_experts, plan.m_cap)
    hq, sh = ops.quantize_1x32_grouped_gather(x, slot_of_flat, topk, num_experts, plan.m_cap)
    if plan.fused_fc1:
        dq, sd = ops.linear_mxfp8_grouped_masked_swiglu(
            hq, experts.w13, sh, experts.sw13, masked_m, plan.expected_m, plan.max_active_groups, None, None,
        )
    else:
        gu = ops.linear_mxfp8_grouped_masked(
            hq, experts.w13, sh, experts.sw13, masked_m, plan.expected_m, plan.max_active_groups, None, None,
        )
        dq, sd = ops.silu_chunk_mul_quantize_1x32_grouped(gu, slot_of_flat, True, experts.w13_interleaved)
    dn = ops.linear_mxfp8_grouped_masked(
        dq, experts.w2, sd, experts.sw2, masked_m, plan.expected_m, plan.max_active_groups, None, None,
    )
    return MoePart(dn, slot_of_flat, wts)


def moe_combine_reduce(
    part_or_dn,
    slot_of_flat: Optional[torch.Tensor] = None,
    topk_w: Optional[torch.Tensor] = None,
    comm: Optional[P2PComm] = None,
    *,
    bias: Optional[torch.Tensor] = None,
    bias_scale: Optional[torch.Tensor] = None,
    bias_after_reduce: bool = False,
    reduce_mode: str = "all_reduce",
    residual: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    out: Optional[torch.Tensor] = None,
):
    """Single-launch Fused MoE Combine + P2P All-Reduce / Reduce-Scatter (+ optional Residual & RMSNorm).

    Accepts either:
      - High-level split handle: `moe_combine_reduce(part, comm=comm, ...)` (or `moe_combine_reduce(part, comm, ...)`)
      - Raw combine tensors:     `moe_combine_reduce(dn, slot_of_flat, topk_w, comm, ...)`
    """
    op = "fso.comm.moe_combine_reduce"
    if isinstance(part_or_dn, MoePart):
        if isinstance(slot_of_flat, P2PComm) and comm is None:
            comm = slot_of_flat
            slot_of_flat = None
        dn = part_or_dn.dn
        sof = part_or_dn.slot_of_flat
        tw = part_or_dn.topk_w
    else:
        dn = part_or_dn
        sof = slot_of_flat
        tw = topk_w

    if comm is None:
        raise ValueError(f"{op}: comm (P2PComm handle) is required")
    if dn is None or sof is None or tw is None:
        raise ValueError(f"{op}: pass either a MoePart or (dn, slot_of_flat, topk_w)")

    rmode = _parse_reduce_mode(reduce_mode, op)
    M, H = int(tw.shape[0]), int(dn.shape[-1])
    if rmode == 1 and M % 2 != 0:
        raise ValueError(f"{op}: reduce_scatter requires M divisible by world_size=2, got M={M}")
    desc = _check_comm(comm, dn.device, H, op)
    out_rows = M if rmode == 0 else (M // 2)

    sof_c = sof if (sof.dtype == torch.int32 and sof.is_contiguous()) else sof.to(torch.int32).contiguous()
    tw_c = tw if (tw.dtype == torch.float32 and tw.is_contiguous()) else tw.to(torch.float32).contiguous()
    dn_c = _bf16_contiguous_aligned(dn)

    bias_c = None
    bscale_c = None
    if bias is not None:
        if bias.dim() != 2 or bias.dtype != torch.bfloat16 or int(bias.shape[1]) != H:
            raise ValueError(f"{op}: bias must be bf16 [rows, {H}], got {bias.dtype} {tuple(bias.shape)}")
        if bias_after_reduce and rmode == 1 and int(bias.shape[0]) == M:
            # Convenience: if caller passes full [M, H] bias in reduce_scatter + bias_after_reduce=True,
            # slice the rank's owned rows [rank*L, (rank+1)*L).
            r0 = comm.rank * out_rows
            bias = bias[r0 : r0 + out_rows]
        bias_c = _bf16_contiguous_aligned(bias)
    if bias_scale is not None:
        if bias is None:
            raise ValueError(f"{op}: bias_scale requires bias")
        bs = bias_scale.reshape(-1)
        if bias_after_reduce and rmode == 1 and bs.numel() == M:
            r0 = comm.rank * out_rows
            bs = bs[r0 : r0 + out_rows]
        bscale_c = (bs if bs.dtype == torch.float32 else bs.to(torch.float32)).contiguous()

    if _validate_rmsnorm_args(residual, norm_weight, out_rows, H, dn.device, op):
        if out is not None:
            raise ValueError(f"{op}: out= is not supported with the RMSNorm epilogue")
        res_c = _bf16_contiguous_aligned(residual)
        nw_c = _bf16_contiguous_aligned(norm_weight.reshape(-1))
        return torch.ops.fish_scales_ops_comm.moe_combine_p2p_rmsnorm(
            dn_c, sof_c, tw_c, bias_c, bscale_c, bool(bias_after_reduce),
            res_c, nw_c, float(norm_eps), float(norm_weight_offset),
            desc["local_buf"], desc["peer_buf"], desc["local_flags"], desc["peer_flags"],
            desc["local_epochs"], desc["hidden"], desc["stage_rows"], desc["slot_mask"], desc["flag_stride"],
            desc["max_ctas"], desc["rank"], rmode,
        )

    if out is not None:
        torch.ops.fish_scales_ops_comm.moe_combine_p2p_out(
            dn_c, sof_c, tw_c, bias_c, bscale_c, bool(bias_after_reduce),
            desc["local_buf"], desc["peer_buf"], desc["local_flags"], desc["peer_flags"],
            desc["local_epochs"], desc["hidden"], desc["stage_rows"], desc["slot_mask"], desc["flag_stride"],
            desc["max_ctas"], desc["rank"], rmode,
            out,
        )
        return out

    return torch.ops.fish_scales_ops_comm.moe_combine_p2p(
        dn_c, sof_c, tw_c, bias_c, bscale_c, bool(bias_after_reduce),
        desc["local_buf"], desc["peer_buf"], desc["local_flags"], desc["peer_flags"],
        desc["local_epochs"], desc["hidden"], desc["stage_rows"], desc["slot_mask"], desc["flag_stride"],
        desc["max_ctas"], desc["rank"], rmode,
    )
