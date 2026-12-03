"""Unified CUDA-Graph-capture-safe dummy tensor and self-resetting flag caches.

Replaces duplicated per-module ``_DUMMY_*_CACHE`` and ``_SK_FLAGS_CACHE`` copies
across ``_ops/`` families.  Zero CUDA calls happen at import time.

Invariants:
- During ``torch.cuda.is_current_stream_capturing()``, allocations are NEVER
  inserted into process-wide caches (avoids dangling graph-private addresses or
  cross-graph flag aliasing on concurrent multi-stream replay — KDA R4-C2).
- All cached dummy tensors are keyed by ``(device_index, shape, dtype)`` so
  multi-GPU / heterogeneous-device callers never cross devices.
"""
from __future__ import annotations

import torch

from .device_ctx import device_guard

_DUMMY_CACHE: dict[tuple[int, tuple[int, ...], torch.dtype], torch.Tensor] = {}
_SK_FLAGS_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _dev_idx(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def dummy_tensor(
    device: torch.device,
    dtype: torch.dtype,
    shape: tuple[int, ...] = (1,),
) -> torch.Tensor:
    """Return a cached per-device 1-element (or given shape) placeholder tensor.

    CUDA-Graph capture safe: allocates a fresh graph-private tensor if a cache
    miss occurs during stream capture and never stores it globally.
    """
    idx = _dev_idx(device)
    key = (idx, shape, dtype)
    t = _DUMMY_CACHE.get(key)
    if t is not None:
        return t
    with device_guard(device):
        if torch.cuda.is_current_stream_capturing():
            return torch.empty(shape, dtype=dtype, device=device)
        t = torch.empty(shape, dtype=dtype, device=device)
    _DUMMY_CACHE[key] = t
    return t


def dummy_u16(device: torch.device) -> torch.Tensor:
    return dummy_tensor(device, torch.uint16, (1,))


def dummy_bf16_1d(device: torch.device) -> torch.Tensor:
    return dummy_tensor(device, torch.bfloat16, (1,))


def dummy_bf16_2d(device: torch.device) -> torch.Tensor:
    return dummy_tensor(device, torch.bfloat16, (1, 1))


def dummy_f32(device: torch.device) -> torch.Tensor:
    return dummy_tensor(device, torch.float32, (1,))


def dummy_i32(device: torch.device) -> torch.Tensor:
    return dummy_tensor(device, torch.int32, (1,))


def streamk_flags_i32(device: torch.device, grid_x: int) -> torch.Tensor:
    """Per-(device, stream) zero-initialized Stream-K flags (self-reset to 0 by owner CTAs).

    During CUDA Graph capture, always allocates a fresh graph-private zeroed
    buffer so two graphs captured on the same stream never alias global flags
    when replayed concurrently on different streams.
    """
    with device_guard(device):
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros((grid_x,), dtype=torch.int32, device=device)
        idx = _dev_idx(device)
        stream_id = int(torch.cuda.current_stream(device).cuda_stream)
        key = (idx, stream_id)
        t = _SK_FLAGS_CACHE.get(key)
        if t is not None and int(t.numel()) >= grid_x:
            return t
        t = torch.zeros((max(512, grid_x),), dtype=torch.int32, device=device)
        _SK_FLAGS_CACHE[key] = t
        return t
