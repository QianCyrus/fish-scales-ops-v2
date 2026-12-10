"""CUDA IPC runtime plumbing, validation, ArchDispatcher, and lazy torch.library registration for P2P comm."""
from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import os
from typing import Iterator, Optional

import torch

from ..._core.config import get_config
from ..._core.device_ctx import ArchDispatcher, DeviceContext
from .._align import require_bf16_vector_aligned, require_out_aligned

NUM_SLOTS = 4
SLOT_MASK = NUM_SLOTS - 1
MAX_CTAS = 128
FLAG_STRIDE = 128  # 128 B cacheline per CTA to avoid cross-SM false sharing
DEFAULT_STAGE_ROWS = 128  # 4 x 128 rows = 2.02 MiB @ H=2048 bf16 (optimal warp-spec chunking & 32x under 64 MiB cap)
MAX_WORKSPACE_BYTES = 64 * 1024 * 1024
_IPC_HANDLE_SIZE = 64


class _CudaIpcMemHandle(ctypes.Structure):
    """Exact ABI match for C `typedef struct { char reserved[64]; } cudaIpcMemHandle_t` (passed by value!)."""

    _fields_ = [("reserved", ctypes.c_char * _IPC_HANDLE_SIZE)]


_CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1
_CUDA_P2P_ATTR_ACCESS_SUPPORTED = 2
_CUDA_P2P_ATTR_NATIVE_ATOMIC_SUPPORTED = 3
_SELFTEST_REGION_BYTES = 4096
_SECTION_ALIGN = 256

_CUDART: Optional[ctypes.CDLL] = None
_COMM_LIB: Optional[torch.library.Library] = None
_COMM_KNOBS_CACHE: Optional[tuple[int, bool, int, int, int]] = None


def _align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def ptr_to_i64(ptr: int) -> int:
    """Losslessly pack a 64-bit unsigned device address into signed int64 for torch/TVM-FFI."""
    return ctypes.c_int64(int(ptr)).value


def _load_cudart() -> ctypes.CDLL:
    global _CUDART
    if _CUDART is not None:
        return _CUDART
    candidates = ("libcudart.so.13", "libcudart.so.12", "libcudart.so", None)
    last_err: Exception | None = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            if hasattr(lib, "cudaIpcGetMemHandle") and hasattr(lib, "cudaIpcOpenMemHandle"):
                _setup_cudart_signatures(lib)
                _CUDART = lib
                return lib
        except OSError as exc:
            last_err = exc
    raise RuntimeError(
        f"fish_scales_ops.comm: failed to load CUDA runtime library (libcudart) for CUDA IPC: {last_err}"
    )


def _setup_cudart_signatures(lib: ctypes.CDLL) -> None:
    lib.cudaGetErrorString.argtypes = [ctypes.c_int]
    lib.cudaGetErrorString.restype = ctypes.c_char_p

    lib.cudaGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.cudaGetDevice.restype = ctypes.c_int

    lib.cudaSetDevice.argtypes = [ctypes.c_int]
    lib.cudaSetDevice.restype = ctypes.c_int

    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int

    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int

    lib.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.cudaMemset.restype = ctypes.c_int

    lib.cudaIpcGetMemHandle.argtypes = [ctypes.POINTER(_CudaIpcMemHandle), ctypes.c_void_p]
    lib.cudaIpcGetMemHandle.restype = ctypes.c_int

    lib.cudaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _CudaIpcMemHandle, ctypes.c_uint]
    lib.cudaIpcOpenMemHandle.restype = ctypes.c_int

    lib.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    lib.cudaIpcCloseMemHandle.restype = ctypes.c_int

    lib.cudaDeviceCanAccessPeer.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    lib.cudaDeviceCanAccessPeer.restype = ctypes.c_int

    lib.cudaDeviceGetP2PAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.cudaDeviceGetP2PAttribute.restype = ctypes.c_int

    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int


def _check_cuda(err: int, call_name: str, extra: str = "") -> None:
    if err == 0:
        return
    lib = _load_cudart()
    msg_b = lib.cudaGetErrorString(int(err))
    msg = msg_b.decode("utf-8", errors="replace") if msg_b else f"error {err}"
    suffix = f" ({extra})" if extra else ""
    raise RuntimeError(f"fish_scales_ops.comm: {call_name} failed: cudaError {err} ({msg}){suffix}")


@contextlib.contextmanager
def _cudart_device_guard(lib: ctypes.CDLL, dev_idx: int, *, check_set: bool = True) -> Iterator[None]:
    """Temporarily set active CUDA runtime device and restore caller's device on exit."""
    prev = ctypes.c_int(-1)
    has_prev = lib.cudaGetDevice(ctypes.byref(prev)) == 0 and int(prev.value) >= 0
    target = int(dev_idx)
    need_switch = (not has_prev) or (int(prev.value) != target)
    if need_switch:
        err = lib.cudaSetDevice(target)
        if check_set:
            _check_cuda(err, "cudaSetDevice")
    try:
        yield
    finally:
        if need_switch and has_prev:
            lib.cudaSetDevice(int(prev.value))


def cuda_malloc_zeroed(nbytes: int, dev_idx: int) -> int:
    lib = _load_cudart()
    with _cudart_device_guard(lib, int(dev_idx), check_set=True):
        ptr = ctypes.c_void_p(0)
        _check_cuda(lib.cudaMalloc(ctypes.byref(ptr), int(nbytes)), "cudaMalloc", f"bytes={nbytes}")
        err = lib.cudaMemset(ptr, 0, int(nbytes))
        if err != 0:
            lib.cudaFree(ptr)
            _check_cuda(err, "cudaMemset", f"bytes={nbytes}")
        return int(ptr.value)


def cuda_free_ptr(ptr: int, dev_idx: int) -> None:
    if not ptr:
        return
    lib = _load_cudart()
    with _cudart_device_guard(lib, int(dev_idx), check_set=False):
        lib.cudaFree(ctypes.c_void_p(int(ptr)))


def cuda_ipc_get_handle(ptr: int, dev_idx: int) -> bytes:
    lib = _load_cudart()
    with _cudart_device_guard(lib, int(dev_idx), check_set=True):
        handle = _CudaIpcMemHandle()
        err = lib.cudaIpcGetMemHandle(ctypes.byref(handle), ctypes.c_void_p(int(ptr)))
        if err != 0:
            msg_b = lib.cudaGetErrorString(int(err))
            msg = msg_b.decode("utf-8", errors="replace") if msg_b else f"error {err}"
            raise RuntimeError(
                f"fish_scales_ops.comm: cudaIpcGetMemHandle failed on cuda:{dev_idx} "
                f"(cudaError {err}: {msg}). CUDA IPC is not available (e.g. MIG instances do not "
                f"support cross-instance CUDA IPC; run without MIG or use NCCL instead)."
            )
        return bytes(ctypes.string_at(ctypes.byref(handle), _IPC_HANDLE_SIZE))


def cuda_ipc_open_handle(handle_bytes: bytes, dev_idx: int) -> int:
    if not isinstance(handle_bytes, (bytes, bytearray)) or len(handle_bytes) != _IPC_HANDLE_SIZE:
        raise ValueError(
            f"fish_scales_ops.comm: peer IPC handle must be {_IPC_HANDLE_SIZE} bytes, "
            f"got {type(handle_bytes).__name__} of length {len(handle_bytes) if hasattr(handle_bytes, '__len__') else 'N/A'}"
        )
    lib = _load_cudart()
    with _cudart_device_guard(lib, int(dev_idx), check_set=True):
        handle = _CudaIpcMemHandle()
        ctypes.memmove(ctypes.byref(handle), bytes(handle_bytes), _IPC_HANDLE_SIZE)
        peer_ptr = ctypes.c_void_p(0)
        err = lib.cudaIpcOpenMemHandle(ctypes.byref(peer_ptr), handle, _CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
        if err != 0:
            msg_b = lib.cudaGetErrorString(int(err))
            msg = msg_b.decode("utf-8", errors="replace") if msg_b else f"error {err}"
            raise RuntimeError(
                f"fish_scales_ops.comm: cudaIpcOpenMemHandle failed on cuda:{dev_idx} "
                f"(cudaError {err}: {msg}). Verify peer GPUs have P2P access enabled, are not MIG "
                f"instances, and are run with one process per card."
            )
        return int(peer_ptr.value)


def cuda_ipc_close_handle(ptr: int, dev_idx: int) -> None:
    if not ptr:
        return
    lib = _load_cudart()
    with _cudart_device_guard(lib, int(dev_idx), check_set=False):
        lib.cudaIpcCloseMemHandle(ctypes.c_void_p(int(ptr)))


def cuda_can_access_peer(dev: int, peer_dev: int) -> bool:
    lib = _load_cudart()
    can = ctypes.c_int(0)
    err = lib.cudaDeviceCanAccessPeer(ctypes.byref(can), int(dev), int(peer_dev))
    return err == 0 and int(can.value) != 0


def cuda_p2p_native_atomics(dev: int, peer_dev: int) -> bool:
    lib = _load_cudart()
    val = ctypes.c_int(0)
    err = lib.cudaDeviceGetP2PAttribute(
        ctypes.byref(val), _CUDA_P2P_ATTR_NATIVE_ATOMIC_SUPPORTED, int(dev), int(peer_dev)
    )
    return err == 0 and int(val.value) != 0


def is_mig_env() -> bool:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return "MIG-" in cvd


@dataclasses.dataclass(frozen=True)
class WorkspaceLayout:
    stage_rows: int
    slot_rows_per_cta: int
    num_slots: int
    slot_mask: int
    max_ctas: int
    flag_stride: int
    row_bytes: int
    slot_bytes: int
    buf_bytes: int
    flags_off: int
    epochs_off: int
    selftest_off: int
    total_bytes: int


def compute_workspace_layout(
    world_size: int,
    max_tokens: int,
    hidden: int,
    dtype: torch.dtype = torch.bfloat16,
    *,
    stage_rows: int | None = None,
) -> WorkspaceLayout:
    if world_size != 2:
        raise NotImplementedError(
            f"fish_scales_ops.comm: world_size={world_size} is not supported; "
            f"SM120 PCIe P2P currently serves world_size=2 only."
        )
    if dtype != torch.bfloat16:
        raise ValueError(f"fish_scales_ops.comm: dtype must be torch.bfloat16, got {dtype}")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError(f"fish_scales_ops.comm: max_tokens must be a positive int, got {max_tokens!r}")
    if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden < 8 or hidden % 8 != 0:
        raise ValueError(f"fish_scales_ops.comm: hidden must be a positive multiple of 8, got {hidden!r}")

    row_bytes = hidden * 2
    ctas_raw = os.environ.get("FSO_COMM_MAX_CTAS", "").strip()
    cta_cap = max(1, min(MAX_CTAS, int(ctas_raw))) if ctas_raw else MAX_CTAS

    env_sr = os.environ.get("FSO_COMM_STAGE_ROWS", "").strip()
    if stage_rows is None and env_sr:
        stage_rows = int(env_sr)

    if stage_rows is None:
        max_cap_rows = max(1, ((MAX_WORKSPACE_BYTES - 65536) // NUM_SLOTS) // row_bytes)
        sr = min(max_tokens, DEFAULT_STAGE_ROWS, max_cap_rows)
    else:
        if not isinstance(stage_rows, int) or isinstance(stage_rows, bool) or stage_rows < 1:
            raise ValueError(f"fish_scales_ops.comm: stage_rows must be a positive int, got {stage_rows!r}")
        sr = int(stage_rows)

    if sr >= world_size and sr % world_size != 0:
        sr = _align_up(sr, world_size)

    eff_max_ctas = min(cta_cap, sr)
    if sr > eff_max_ctas:
        sr = _align_up(sr, eff_max_ctas)
    slot_rows_per_cta = sr // eff_max_ctas

    slot_bytes = sr * row_bytes
    buf_bytes = _align_up(NUM_SLOTS * slot_bytes, _SECTION_ALIGN)
    flags_off = buf_bytes
    flags_bytes = _align_up(eff_max_ctas * FLAG_STRIDE, _SECTION_ALIGN)
    epochs_off = flags_off + flags_bytes
    epochs_bytes = _align_up(eff_max_ctas * 4, _SECTION_ALIGN)
    selftest_off = epochs_off + epochs_bytes
    total_bytes = _align_up(selftest_off + _SELFTEST_REGION_BYTES, 4096)

    if total_bytes > MAX_WORKSPACE_BYTES:
        raise ValueError(
            f"fish_scales_ops.comm: requested workspace ({total_bytes / (1024 * 1024):.2f} MiB) "
            f"exceeds 64 MiB cap (stage_rows={sr}, hidden={hidden}). Lower stage_rows."
        )

    return WorkspaceLayout(
        stage_rows=sr,
        slot_rows_per_cta=slot_rows_per_cta,
        num_slots=NUM_SLOTS,
        slot_mask=SLOT_MASK,
        max_ctas=eff_max_ctas,
        flag_stride=FLAG_STRIDE,
        row_bytes=row_bytes,
        slot_bytes=slot_bytes,
        buf_bytes=buf_bytes,
        flags_off=flags_off,
        epochs_off=epochs_off,
        selftest_off=selftest_off,
        total_bytes=total_bytes,
    )


def _comm_runtime_knobs() -> tuple[int, int, int]:
    """Return cached `(pdl, sync_mode, max_spin)` invalidated on `reset_config_cache()`."""
    global _COMM_KNOBS_CACHE
    cfg = get_config()
    cfg_id = id(cfg)
    pdl_en = bool(cfg.pdl_enabled)
    cached = _COMM_KNOBS_CACHE
    if cached is not None and cached[0] == cfg_id and cached[1] == pdl_en:
        return cached[2], cached[3], cached[4]

    pdl_raw = os.environ.get("FSO_COMM_PDL", "").strip()
    if not pdl_en:
        pdl = 0
    elif pdl_raw:
        pdl = 1 if int(pdl_raw) != 0 else 0
    else:
        pdl = 1

    sync_raw = os.environ.get("FSO_COMM_SYNC_MODE", "").strip()
    # Modes: 1 = standard PTX 8.5 cumulativity (bar.sync -> T0 st.release.sys); 2 = fence.acq_rel.sys.
    sync_mode = int(sync_raw) if sync_raw else 1
    if sync_mode not in (1, 2):
        raise ValueError(f"fish_scales_ops.comm: FSO_COMM_SYNC_MODE must be 1 or 2, got {sync_mode}")

    spin_raw = os.environ.get("FSO_COMM_MAX_SPIN", "").strip()
    max_spin = max(0, int(spin_raw)) if spin_raw else 0
    _COMM_KNOBS_CACHE = (cfg_id, pdl_en, pdl, sync_mode, max_spin)
    return pdl, sync_mode, max_spin


def _ensure_bf16_aligned16(t: torch.Tensor) -> torch.Tensor:
    if t.numel() > 0 and (not t.is_contiguous() or t.data_ptr() % 16 != 0):
        return t.contiguous() if not t.is_contiguous() else t.clone()
    return t


def _resolve_grid(active_rows: int, max_ctas: int) -> int:
    return max(1, min(active_rows, max_ctas))


def _validate_allreduce_x(
    op: str,
    x: torch.Tensor,
    slot_hidden: int,
    reduce_mode: int,
) -> tuple[int, int, int]:
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()):
        raise RuntimeError(f"{op}: x must be contiguous CUDA bf16 [M, H]")
    M, H = int(x.shape[0]), int(x.shape[1])
    if H < 8 or H % 8 != 0:
        raise RuntimeError(f"{op}: H must be a positive multiple of 8, got {H}")
    if int(slot_hidden) < H or int(slot_hidden) % 8 != 0:
        raise RuntimeError(f"{op}: slot_hidden={slot_hidden} must be >= H={H} and a multiple of 8")
    if reduce_mode not in (0, 1):
        raise RuntimeError(f"{op}: reduce_mode must be 0 or 1, got {reduce_mode}")
    if reduce_mode == 1 and M % 2 != 0:
        raise RuntimeError(f"{op}: reduce_scatter requires M divisible by world_size=2, got M={M}")
    out_rows = M if reduce_mode == 0 else (M // 2)
    return M, H, out_rows


def _validate_rmsnorm_tensors(
    op: str,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    out_rows: int,
    H: int,
    dev: torch.device,
) -> None:
    if not (residual.is_cuda and residual.dtype == torch.bfloat16 and residual.is_contiguous()):
        raise RuntimeError(f"{op}: residual must be contiguous CUDA bf16")
    if residual.device != dev or tuple(residual.shape) != (out_rows, H):
        raise RuntimeError(f"{op}: residual must be [{out_rows}, {H}] on {dev}")
    if not (norm_weight.is_cuda and norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()):
        raise RuntimeError(f"{op}: norm_weight must be contiguous CUDA bf16")
    if norm_weight.device != dev or norm_weight.numel() != H:
        raise RuntimeError(f"{op}: norm_weight must have {H} elements on {dev}")


def _resolve_out(
    op: str,
    out_opt: Optional[torch.Tensor],
    out_rows: int,
    H: int,
    dev: torch.device,
    *,
    check_align_now: bool = False,
) -> torch.Tensor:
    if out_opt is not None:
        if not (out_opt.is_cuda and out_opt.dtype == torch.bfloat16 and out_opt.is_contiguous()):
            raise RuntimeError(f"{op}: out must be contiguous CUDA bf16")
        if out_opt.device != dev or tuple(out_opt.shape) != (out_rows, H):
            raise RuntimeError(f"{op}: out must have shape ({out_rows}, {H}) on {dev}")
        if check_align_now and out_rows > 0:
            require_out_aligned(out_opt, out_rows, H * 2, 16, op, "out")
        return out_opt
    return torch.empty((out_rows, H), dtype=torch.bfloat16, device=dev)


def _validate_combine_inputs(
    op: str,
    dn: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk_w: torch.Tensor,
    bias: Optional[torch.Tensor],
    bias_scale: Optional[torch.Tensor],
    bias_after_reduce: bool,
    reduce_mode: int,
    slot_hidden: int,
) -> tuple[int, int, int, int, bool, bool, torch.Tensor, Optional[torch.Tensor]]:
    dev = dn.device
    if not (dn.is_cuda and dn.dtype == torch.bfloat16 and dn.dim() in (2, 3) and dn.is_contiguous()):
        raise RuntimeError(f"{op}: dn must be contiguous CUDA bf16 [G, m_cap, H] or [R, H]")
    if not (slot_of_flat.is_cuda and slot_of_flat.dtype == torch.int32 and slot_of_flat.is_contiguous()):
        raise RuntimeError(f"{op}: slot_of_flat must be contiguous CUDA int32")
    if not (topk_w.is_cuda and topk_w.dtype == torch.float32 and topk_w.dim() == 2 and topk_w.is_contiguous()):
        raise RuntimeError(f"{op}: topk_w must be contiguous CUDA fp32 [M, topk]")
    if slot_of_flat.device != dev or topk_w.device != dev:
        raise RuntimeError(f"{op}: every tensor must be on {dev}")

    M, topk = int(topk_w.shape[0]), int(topk_w.shape[1])
    H = int(dn.shape[-1])
    dn_rows = dn.numel() // H if H > 0 else 0
    if H < 8 or H % 8 != 0:
        raise RuntimeError(f"{op}: H must be a positive multiple of 8, got {H}")
    if int(slot_hidden) < H or int(slot_hidden) % 8 != 0:
        raise RuntimeError(f"{op}: slot_hidden={slot_hidden} must be >= H={H} and a multiple of 8")
    if slot_of_flat.numel() != M * topk:
        raise RuntimeError(f"{op}: slot_of_flat must have M * topk = {M * topk} entries")
    if reduce_mode not in (0, 1):
        raise RuntimeError(f"{op}: reduce_mode must be 0 or 1, got {reduce_mode}")
    if reduce_mode == 1 and M % 2 != 0:
        raise RuntimeError(f"{op}: reduce_scatter requires M divisible by 2, got M={M}")
    out_rows = M if reduce_mode == 0 else (M // 2)

    if M > 0:
        dn = _ensure_bf16_aligned16(dn)
        require_bf16_vector_aligned(dn, dn_rows, H, 16, op, "dn")

    has_bias = bias is not None and bias.numel() > 0
    bias_rows = out_rows if bias_after_reduce else M
    if has_bias:
        if not (bias.is_cuda and bias.dtype == torch.bfloat16 and bias.is_contiguous()):
            raise RuntimeError(f"{op}: bias must be contiguous CUDA bf16")
        if bias.device != dev or bias.dim() != 2 or int(bias.shape[0]) != bias_rows or int(bias.shape[1]) != H:
            raise RuntimeError(f"{op}: bias must be [{bias_rows}, {H}] on {dev}")
        bias = _ensure_bf16_aligned16(bias)
        require_bf16_vector_aligned(bias, bias_rows, H, 16, op, "bias")

    has_bias_scale = bias_scale is not None and bias_scale.numel() > 0
    if has_bias_scale:
        if not has_bias:
            raise RuntimeError(f"{op}: bias_scale requires bias")
        if not (bias_scale.is_cuda and bias_scale.dtype == torch.float32 and bias_scale.is_contiguous()):
            raise RuntimeError(f"{op}: bias_scale must be contiguous CUDA fp32")
        if bias_scale.device != dev or bias_scale.numel() != bias_rows:
            raise RuntimeError(f"{op}: bias_scale must have {bias_rows} entries on {dev}")

    return M, topk, H, out_rows, has_bias, has_bias_scale, dn, bias


class CommBase:
    """Base class for architecture-dispatched P2P collectives and fused MoE combine."""

    __slots__ = ("ctx", "sm_count", "sm_major")

    def __init__(self, ctx: DeviceContext) -> None:
        self.ctx = ctx
        self.sm_count = max(1, ctx.sm_count)
        self.sm_major = ctx.sm_major

    def selftest(
        self,
        local_selftest: int,
        peer_selftest: int,
        rank: int,
        device: torch.device,
        timeout_ms: int = 5000,
    ) -> tuple[int, int, int, int]:
        timeout_ns = max(1_000_000, int(timeout_ms) * 1_000_000)
        vals = self._launch_selftest(local_selftest, peer_selftest, rank, timeout_ns, device)
        return int(vals[0]), int(vals[1]), int(vals[2]) & 0xFFFFFFFF, int(vals[3]) & 0xFFFFFFFF

    def allreduce(
        self,
        x: torch.Tensor,
        local_buf: int,
        peer_buf: int,
        local_flags: int,
        peer_flags: int,
        local_epochs: int,
        slot_hidden: int,
        stage_rows: int,
        slot_mask: int,
        flag_stride: int,
        max_ctas: int,
        rank: int,
        reduce_mode: int,
        out_opt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        op = "fish_scales_ops_comm::p2p_allreduce"
        M, H, out_rows = _validate_allreduce_x(op, x, slot_hidden, reduce_mode)
        out = _resolve_out(op, out_opt, out_rows, H, x.device)
        if out_rows == 0:
            return out

        x = _ensure_bf16_aligned16(x)
        require_bf16_vector_aligned(x, M, H, 16, op, "x")
        require_out_aligned(out, out_rows, H * 2, 16, op, "out")

        pdl, sync_mode, max_spin = _comm_runtime_knobs()
        grid_x = _resolve_grid(out_rows, max_ctas)
        slot_rows_per_cta = max(1, int(stage_rows) // int(max_ctas))

        self._launch_allreduce(
            x,
            out,
            int(local_buf),
            int(peer_buf),
            int(local_flags),
            int(peer_flags),
            int(local_epochs),
            M,
            H,
            int(slot_hidden),
            int(stage_rows),
            slot_rows_per_cta,
            int(slot_mask),
            int(flag_stride),
            int(rank),
            int(reduce_mode),
            grid_x,
            pdl,
            sync_mode,
            max_spin,
        )
        return out

    def allreduce_rmsnorm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        norm_weight_offset: float,
        local_buf: int,
        peer_buf: int,
        local_flags: int,
        peer_flags: int,
        local_epochs: int,
        slot_hidden: int,
        stage_rows: int,
        slot_mask: int,
        flag_stride: int,
        max_ctas: int,
        rank: int,
        reduce_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = "fish_scales_ops_comm::p2p_allreduce_rmsnorm"
        M, H, out_rows = _validate_allreduce_x(op, x, slot_hidden, reduce_mode)
        _validate_rmsnorm_tensors(op, residual, norm_weight, out_rows, H, x.device)

        norm_out = torch.empty((out_rows, H), dtype=torch.bfloat16, device=x.device)
        res_out = torch.empty((out_rows, H), dtype=torch.bfloat16, device=x.device)
        if out_rows == 0:
            return norm_out, res_out

        x = _ensure_bf16_aligned16(x)
        residual = _ensure_bf16_aligned16(residual)
        norm_weight = _ensure_bf16_aligned16(norm_weight)
        require_bf16_vector_aligned(x, M, H, 16, op, "x")
        require_bf16_vector_aligned(residual, out_rows, H, 16, op, "residual")
        require_bf16_vector_aligned(norm_weight.view(1, H), 1, H, 16, op, "norm_weight")

        pdl, sync_mode, max_spin = _comm_runtime_knobs()
        grid_x = _resolve_grid(out_rows, max_ctas)
        slot_rows_per_cta = max(1, int(stage_rows) // int(max_ctas))

        self._launch_allreduce_rmsnorm(
            x,
            residual,
            norm_weight,
            norm_out,
            res_out,
            int(local_buf),
            int(peer_buf),
            int(local_flags),
            int(peer_flags),
            int(local_epochs),
            M,
            H,
            int(slot_hidden),
            int(stage_rows),
            slot_rows_per_cta,
            int(slot_mask),
            int(flag_stride),
            int(rank),
            int(reduce_mode),
            float(norm_eps),
            float(norm_weight_offset),
            grid_x,
            pdl,
            sync_mode,
            max_spin,
        )
        return norm_out, res_out

    def moe_combine(
        self,
        dn: torch.Tensor,
        slot_of_flat: torch.Tensor,
        topk_w: torch.Tensor,
        bias: Optional[torch.Tensor],
        bias_scale: Optional[torch.Tensor],
        bias_after_reduce: bool,
        local_buf: int,
        peer_buf: int,
        local_flags: int,
        peer_flags: int,
        local_epochs: int,
        slot_hidden: int,
        stage_rows: int,
        slot_mask: int,
        flag_stride: int,
        max_ctas: int,
        rank: int,
        reduce_mode: int,
        out_opt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        op = "fish_scales_ops_comm::moe_combine_p2p"
        M, topk, H, out_rows, has_bias, has_bias_scale, dn, bias = _validate_combine_inputs(
            op, dn, slot_of_flat, topk_w, bias, bias_scale, bias_after_reduce, reduce_mode, slot_hidden
        )
        dev = dn.device
        out = _resolve_out(op, out_opt, out_rows, H, dev, check_align_now=True)
        if out_rows == 0:
            return out

        pdl, sync_mode, max_spin = _comm_runtime_knobs()
        grid_x = _resolve_grid(out_rows, max_ctas)
        slot_rows_per_cta = max(1, int(stage_rows) // int(max_ctas))

        dn_i64 = dn.view(-1).view(torch.int64)
        out_i64 = out.view(-1).view(torch.int64)
        bias_i64 = bias.view(-1).view(torch.int64) if has_bias else out_i64
        bscale_arg = bias_scale.reshape(-1) if has_bias_scale else topk_w.reshape(-1)

        self._launch_moe_combine(
            dn_i64,
            slot_of_flat.reshape(-1),
            topk_w.reshape(-1),
            out_i64,
            bias_i64,
            bscale_arg,
            int(local_buf),
            int(peer_buf),
            int(local_flags),
            int(peer_flags),
            int(local_epochs),
            M,
            topk,
            H,
            int(slot_hidden),
            1 if has_bias else 0,
            1 if has_bias_scale else 0,
            1 if bias_after_reduce else 0,
            int(stage_rows),
            slot_rows_per_cta,
            int(slot_mask),
            int(flag_stride),
            int(rank),
            int(reduce_mode),
            grid_x,
            pdl,
            sync_mode,
            max_spin,
            dev,
        )
        return out

    def moe_combine_rmsnorm(
        self,
        dn: torch.Tensor,
        slot_of_flat: torch.Tensor,
        topk_w: torch.Tensor,
        bias: Optional[torch.Tensor],
        bias_scale: Optional[torch.Tensor],
        bias_after_reduce: bool,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        norm_weight_offset: float,
        local_buf: int,
        peer_buf: int,
        local_flags: int,
        peer_flags: int,
        local_epochs: int,
        slot_hidden: int,
        stage_rows: int,
        slot_mask: int,
        flag_stride: int,
        max_ctas: int,
        rank: int,
        reduce_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = "fish_scales_ops_comm::moe_combine_p2p_rmsnorm"
        M, topk, H, out_rows, has_bias, has_bias_scale, dn, bias = _validate_combine_inputs(
            op, dn, slot_of_flat, topk_w, bias, bias_scale, bias_after_reduce, reduce_mode, slot_hidden
        )
        dev = dn.device
        _validate_rmsnorm_tensors(op, residual, norm_weight, out_rows, H, dev)

        norm_out = torch.empty((out_rows, H), dtype=torch.bfloat16, device=dev)
        res_out = torch.empty((out_rows, H), dtype=torch.bfloat16, device=dev)
        if out_rows == 0:
            return norm_out, res_out

        residual = _ensure_bf16_aligned16(residual)
        norm_weight = _ensure_bf16_aligned16(norm_weight)
        require_bf16_vector_aligned(residual, out_rows, H, 16, op, "residual")
        require_bf16_vector_aligned(norm_weight.view(1, H), 1, H, 16, op, "norm_weight")

        pdl, sync_mode, max_spin = _comm_runtime_knobs()
        grid_x = _resolve_grid(out_rows, max_ctas)
        slot_rows_per_cta = max(1, int(stage_rows) // int(max_ctas))

        dn_i64 = dn.view(-1).view(torch.int64)
        norm_out_i64 = norm_out.view(-1).view(torch.int64)
        bias_i64 = bias.view(-1).view(torch.int64) if has_bias else norm_out_i64
        bscale_arg = bias_scale.reshape(-1) if has_bias_scale else topk_w.reshape(-1)

        self._launch_moe_combine_rmsnorm(
            dn_i64,
            slot_of_flat.reshape(-1),
            topk_w.reshape(-1),
            bias_i64,
            bscale_arg,
            residual.view(-1).view(torch.int64),
            norm_weight.view(-1).view(torch.int64),
            norm_out_i64,
            res_out.view(-1).view(torch.int64),
            int(local_buf),
            int(peer_buf),
            int(local_flags),
            int(peer_flags),
            int(local_epochs),
            M,
            topk,
            H,
            int(slot_hidden),
            1 if has_bias else 0,
            1 if has_bias_scale else 0,
            1 if bias_after_reduce else 0,
            int(stage_rows),
            slot_rows_per_cta,
            int(slot_mask),
            int(flag_stride),
            int(rank),
            int(reduce_mode),
            float(norm_eps),
            float(norm_weight_offset),
            grid_x,
            pdl,
            sync_mode,
            max_spin,
            dev,
        )
        return norm_out, res_out

    def _launch_selftest(self, local_selftest: int, peer_selftest: int, rank: int, timeout_ns: int, device: torch.device) -> list[int]:
        raise NotImplementedError

    def _launch_allreduce(self, *args) -> None:
        raise NotImplementedError

    def _launch_allreduce_rmsnorm(self, *args) -> None:
        raise NotImplementedError

    def _launch_moe_combine(self, *args) -> None:
        raise NotImplementedError

    def _launch_moe_combine_rmsnorm(self, *args) -> None:
        raise NotImplementedError


from .sm120 import CommSM120  # noqa: E402

_COMM_DISPATCH = ArchDispatcher(
    "fish_scales_ops_comm",
    {12: CommSM120},
    err_cls=NotImplementedError,
)


def run_selftest_kernel(
    local_selftest: int,
    peer_selftest: int,
    rank: int,
    device: torch.device,
    timeout_ms: int = 5000,
) -> tuple[int, int, int, int]:
    dev = torch.device(device) if isinstance(device, str) else device
    return _COMM_DISPATCH.get(dev, "fish_scales_ops.comm.connect").selftest(
        local_selftest, peer_selftest, rank, dev, timeout_ms=timeout_ms
    )


# =============================================================================
# Raw CUDA Op Implementations
# =============================================================================


def p2p_allreduce_cuda(
    x: torch.Tensor,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
) -> torch.Tensor:
    return _COMM_DISPATCH.get(x.device, "fish_scales_ops_comm::p2p_allreduce").allreduce(
        x,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
        None,
    )


def p2p_allreduce_out_cuda(
    x: torch.Tensor,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
    out: torch.Tensor,
) -> None:
    _COMM_DISPATCH.get(x.device, "fish_scales_ops_comm::p2p_allreduce_out").allreduce(
        x,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
        out,
    )


def p2p_allreduce_rmsnorm_cuda(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    norm_weight_offset: float,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _COMM_DISPATCH.get(x.device, "fish_scales_ops_comm::p2p_allreduce_rmsnorm").allreduce_rmsnorm(
        x,
        residual,
        norm_weight,
        norm_eps,
        norm_weight_offset,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
    )


def moe_combine_p2p_cuda(
    dn: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk_w: torch.Tensor,
    bias: Optional[torch.Tensor],
    bias_scale: Optional[torch.Tensor],
    bias_after_reduce: bool,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
) -> torch.Tensor:
    return _COMM_DISPATCH.get(dn.device, "fish_scales_ops_comm::moe_combine_p2p").moe_combine(
        dn,
        slot_of_flat,
        topk_w,
        bias,
        bias_scale,
        bias_after_reduce,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
        None,
    )


def moe_combine_p2p_out_cuda(
    dn: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk_w: torch.Tensor,
    bias: Optional[torch.Tensor],
    bias_scale: Optional[torch.Tensor],
    bias_after_reduce: bool,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
    out: torch.Tensor,
) -> None:
    _COMM_DISPATCH.get(dn.device, "fish_scales_ops_comm::moe_combine_p2p_out").moe_combine(
        dn,
        slot_of_flat,
        topk_w,
        bias,
        bias_scale,
        bias_after_reduce,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
        out,
    )


def moe_combine_p2p_rmsnorm_cuda(
    dn: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk_w: torch.Tensor,
    bias: Optional[torch.Tensor],
    bias_scale: Optional[torch.Tensor],
    bias_after_reduce: bool,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    norm_weight_offset: float,
    local_buf: int,
    peer_buf: int,
    local_flags: int,
    peer_flags: int,
    local_epochs: int,
    slot_hidden: int,
    stage_rows: int,
    slot_mask: int,
    flag_stride: int,
    max_ctas: int,
    rank: int,
    reduce_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _COMM_DISPATCH.get(dn.device, "fish_scales_ops_comm::moe_combine_p2p_rmsnorm").moe_combine_rmsnorm(
        dn,
        slot_of_flat,
        topk_w,
        bias,
        bias_scale,
        bias_after_reduce,
        residual,
        norm_weight,
        norm_eps,
        norm_weight_offset,
        local_buf,
        peer_buf,
        local_flags,
        peer_flags,
        local_epochs,
        slot_hidden,
        stage_rows,
        slot_mask,
        flag_stride,
        max_ctas,
        rank,
        reduce_mode,
    )


# =============================================================================
# Fake / Meta Implementations (torch.compile(fullgraph=True) Safe)
# =============================================================================


def _p2p_allreduce_meta(
    x,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
):
    out_rows = x.shape[0] if reduce_mode == 0 else (x.shape[0] // 2)
    return x.new_empty((out_rows, x.shape[1]))


def _p2p_allreduce_out_meta(
    x,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
    out,
):
    return None


def _p2p_allreduce_rmsnorm_meta(
    x,
    residual,
    norm_weight,
    norm_eps,
    norm_weight_offset,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
):
    out_rows = x.shape[0] if reduce_mode == 0 else (x.shape[0] // 2)
    return x.new_empty((out_rows, x.shape[1])), x.new_empty((out_rows, x.shape[1]))


def _moe_combine_p2p_meta(
    dn,
    slot_of_flat,
    topk_w,
    bias,
    bias_scale,
    bias_after_reduce,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
):
    out_rows = topk_w.shape[0] if reduce_mode == 0 else (topk_w.shape[0] // 2)
    return dn.new_empty((out_rows, dn.shape[-1]))


def _moe_combine_p2p_out_meta(
    dn,
    slot_of_flat,
    topk_w,
    bias,
    bias_scale,
    bias_after_reduce,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
    out,
):
    return None


def _moe_combine_p2p_rmsnorm_meta(
    dn,
    slot_of_flat,
    topk_w,
    bias,
    bias_scale,
    bias_after_reduce,
    residual,
    norm_weight,
    norm_eps,
    norm_weight_offset,
    local_buf,
    peer_buf,
    local_flags,
    peer_flags,
    local_epochs,
    slot_hidden,
    stage_rows,
    slot_mask,
    flag_stride,
    max_ctas,
    rank,
    reduce_mode,
):
    out_rows = topk_w.shape[0] if reduce_mode == 0 else (topk_w.shape[0] // 2)
    return dn.new_empty((out_rows, dn.shape[-1])), dn.new_empty((out_rows, dn.shape[-1]))


def register_comm_ops() -> None:
    """Register isolated `fish_scales_ops_comm::*` custom ops and Meta/fake kernels lazily once."""
    global _COMM_LIB
    if _COMM_LIB is not None:
        return
    lib = torch.library.Library("fish_scales_ops_comm", "DEF")

    specs = (
        (
            "p2p_allreduce",
            "p2p_allreduce(Tensor x, int local_buf, int peer_buf, int local_flags, int peer_flags, "
            "int local_epochs, int slot_hidden, int stage_rows, int slot_mask, int flag_stride, int max_ctas, "
            "int rank, int reduce_mode) -> Tensor",
            p2p_allreduce_cuda,
            _p2p_allreduce_meta,
        ),
        (
            "p2p_allreduce_out",
            "p2p_allreduce_out(Tensor x, int local_buf, int peer_buf, int local_flags, int peer_flags, "
            "int local_epochs, int slot_hidden, int stage_rows, int slot_mask, int flag_stride, int max_ctas, "
            "int rank, int reduce_mode, Tensor(a!) out) -> ()",
            p2p_allreduce_out_cuda,
            _p2p_allreduce_out_meta,
        ),
        (
            "p2p_allreduce_rmsnorm",
            "p2p_allreduce_rmsnorm(Tensor x, Tensor residual, Tensor norm_weight, float norm_eps, "
            "float norm_weight_offset, int local_buf, int peer_buf, int local_flags, int peer_flags, "
            "int local_epochs, int slot_hidden, int stage_rows, int slot_mask, int flag_stride, int max_ctas, "
            "int rank, int reduce_mode) -> (Tensor, Tensor)",
            p2p_allreduce_rmsnorm_cuda,
            _p2p_allreduce_rmsnorm_meta,
        ),
        (
            "moe_combine_p2p",
            "moe_combine_p2p(Tensor dn, Tensor slot_of_flat, Tensor topk_w, Tensor? bias, "
            "Tensor? bias_scale, bool bias_after_reduce, int local_buf, int peer_buf, "
            "int local_flags, int peer_flags, int local_epochs, int slot_hidden, int stage_rows, int slot_mask, "
            "int flag_stride, int max_ctas, int rank, int reduce_mode) -> Tensor",
            moe_combine_p2p_cuda,
            _moe_combine_p2p_meta,
        ),
        (
            "moe_combine_p2p_out",
            "moe_combine_p2p_out(Tensor dn, Tensor slot_of_flat, Tensor topk_w, Tensor? bias, "
            "Tensor? bias_scale, bool bias_after_reduce, int local_buf, int peer_buf, "
            "int local_flags, int peer_flags, int local_epochs, int slot_hidden, int stage_rows, int slot_mask, "
            "int flag_stride, int max_ctas, int rank, int reduce_mode, Tensor(a!) out) -> ()",
            moe_combine_p2p_out_cuda,
            _moe_combine_p2p_out_meta,
        ),
        (
            "moe_combine_p2p_rmsnorm",
            "moe_combine_p2p_rmsnorm(Tensor dn, Tensor slot_of_flat, Tensor topk_w, Tensor? bias, "
            "Tensor? bias_scale, bool bias_after_reduce, Tensor residual, Tensor norm_weight, "
            "float norm_eps, float norm_weight_offset, int local_buf, int peer_buf, "
            "int local_flags, int peer_flags, int local_epochs, int slot_hidden, int stage_rows, int slot_mask, "
            "int flag_stride, int max_ctas, int rank, int reduce_mode) -> (Tensor, Tensor)",
            moe_combine_p2p_rmsnorm_cuda,
            _moe_combine_p2p_rmsnorm_meta,
        ),
    )

    for name, schema, cuda_fn, meta_fn in specs:
        lib.define(schema)
        lib.impl(name, cuda_fn, "CUDA")
        lib.impl(name, meta_fn, "Meta")

    _COMM_LIB = lib
