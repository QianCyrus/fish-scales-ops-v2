"""Per-device cached CUDA metadata and side-stream registry.

Eliminates 0.3.0's single-GPU process-wide statics and never queries CUDA
device attributes during CUDA graph capture once resolved.
"""
from __future__ import annotations

import contextlib
import dataclasses
from typing import Optional

import torch


def device_guard(device):
    """Return a torch.cuda.device guard for CUDA devices, or a no-op context on CPU."""
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return contextlib.nullcontext()
        return torch.cuda.device(device)
    if isinstance(device, int) and device >= 0:
        return torch.cuda.device(device)
    return contextlib.nullcontext()


@dataclasses.dataclass
class DeviceContext:
    device_index: int
    sm_major: int
    sm_minor: int
    sm_count: int
    smem_per_sm: int
    name: str
    _side_stream: Optional[torch.cuda.Stream] = None
    _sm90_cluster_caps: Optional[tuple[dict[int, int], dict[int, int]]] = None

    @property
    def arch(self) -> int:
        return self.sm_major * 10 + self.sm_minor if self.sm_major > 0 else 0

    @property
    def arch_label(self) -> str:
        return f"sm_{self.arch}" if self.arch > 0 else "no CUDA device"

    def sm90_cluster_caps(self) -> tuple[dict[int, int], dict[int, int]]:
        """Cached (1-CTA/SM, 2-CTA/SM) active cluster counts for Hopper sm_90 (graph-capture safe)."""
        if self._sm90_cluster_caps is None:
            if self.sm_count == 132:
                # Verified via cuOccupancyMaxActiveClusters on H200 SXM5 (132 SMs) in H0 PoC 8.
                cap1 = {2: 66, 3: 39, 4: 30, 5: 22, 6: 17, 7: 15, 8: 15}
                cap2 = {2: 132, 3: 79, 4: 62}
            else:
                sms = max(1, self.sm_count)
                cap1 = {c: sms // c for c in range(2, 9)}
                cap2 = {c: (2 * sms) // c for c in range(2, 5)}
            self._sm90_cluster_caps = (cap1, cap2)
        return self._sm90_cluster_caps

    def get_side_stream(self) -> torch.cuda.Stream:
        if self._side_stream is None:
            with torch.cuda.device(self.device_index):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "moe_block_mxfp8_sm120 wants to run the shared expert on a side stream, and the "
                        "first call of the process creates that stream, which cannot happen inside a CUDA "
                        "graph capture. Call the block once eagerly before capturing, or pass "
                        "overlap_shared=False (FSO_MOE_BLOCK_OVERLAP=0 disables it process-wide)."
                    )
                self._side_stream = torch.cuda.Stream(device=self.device_index)
        return self._side_stream


_CPU_CTX = DeviceContext(
    device_index=-1,
    sm_major=0,
    sm_minor=0,
    sm_count=0,
    smem_per_sm=0,
    name="",
)

_CTX_CACHE: dict[int, DeviceContext] = {}


def _resolve_index(device=None) -> int:
    if not torch.cuda.is_available():
        return -1
    if device is None:
        return 0
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return -1
        return torch.cuda.current_device() if device.index is None else int(device.index)
    return int(device)


def get_device_ctx(device=None) -> DeviceContext:
    """Return cached DeviceContext for `device` (device 0 when None, matching 0.3.0)."""
    idx = _resolve_index(device)
    if idx < 0:
        return _CPU_CTX
    ctx = _CTX_CACHE.get(idx)
    if ctx is not None:
        return ctx
    major, minor = torch.cuda.get_device_capability(idx)
    props = torch.cuda.get_device_properties(idx)
    smem = int(getattr(props, "shared_memory_per_multiprocessor", 101376))
    ctx = DeviceContext(
        device_index=idx,
        sm_major=int(major),
        sm_minor=int(minor),
        sm_count=int(props.multi_processor_count),
        smem_per_sm=smem,
        name=str(props.name),
    )
    _CTX_CACHE[idx] = ctx
    return ctx


def current_device_ctx(device=None) -> DeviceContext:
    """Return cached DeviceContext for `device` or the active current CUDA device."""
    if device is None and torch.cuda.is_available():
        return get_device_ctx(torch.cuda.current_device())
    return get_device_ctx(device)


def require_arch(
    op: str,
    device,
    allowed_majors: tuple[int, ...],
    *,
    err_cls: type[Exception] = NotImplementedError,
    detail: Optional[str] = None,
) -> DeviceContext:
    """Resolve `DeviceContext` for `device` and enforce supported `sm_major` families."""
    ctx = get_device_ctx(device)
    if ctx.sm_major not in allowed_majors:
        if detail is not None:
            raise err_cls(detail.format(op=op, arch=ctx.arch_label))
        fams = " / ".join(f"sm_{m}0" for m in allowed_majors)
        raise err_cls(f"{op}: requires {fams}; got {ctx.arch_label}")
    return ctx


class ArchDispatcher:
    """Lazy per-device-index backend dispatcher keyed by `sm_major`.

    Zero CUDA calls happen at import or construction time (Gate 3 clean-import
    safe).  On first execution on a device, resolves `get_device_ctx(device)`,
    instantiates the matching architecture subclass (`sm_major -> cls(ctx)`),
    and caches it per `device.index` so steady-state dispatch is a single dict
    lookup (~30 ns) while supporting heterogeneous multi-GPU setups.
    """

    __slots__ = ("_op_family", "_registry", "_instances", "_err_cls")

    def __init__(
        self,
        op_family: str,
        registry: dict[int, type],
        *,
        err_cls: type[Exception] = NotImplementedError,
    ) -> None:
        self._op_family = op_family
        self._registry = dict(registry)
        self._instances: dict[int, object] = {}
        self._err_cls = err_cls

    def get(self, device, op_name: Optional[str] = None):
        if isinstance(device, torch.device):
            if device.type != "cuda":
                idx = -1
            else:
                idx = device.index if device.index is not None else torch.cuda.current_device()
        elif isinstance(device, int):
            idx = device
        else:
            idx = _resolve_index(device)

        inst = self._instances.get(idx)
        if inst is not None:
            return inst

        ctx = get_device_ctx(device)
        cls = self._registry.get(ctx.sm_major)
        if cls is None:
            label = op_name or self._op_family
            supported = ", ".join(f"sm_{m}x" for m in sorted(self._registry))
            raise self._err_cls(
                f"{label}: unsupported architecture {ctx.arch_label} (supported: {supported})"
            )
        inst = cls(ctx)
        if idx >= 0:
            self._instances[idx] = inst
        return inst

    def clear_cache(self) -> None:
        self._instances.clear()
