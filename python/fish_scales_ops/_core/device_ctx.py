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
