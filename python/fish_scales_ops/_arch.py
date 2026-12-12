"""Cached compute-capability probe shared across modules.

Delegates to per-device DeviceContext so `cudaDeviceGetAttribute` is never
called during CUDA graph capture and multi-GPU processes cache per device.
"""
from __future__ import annotations

from ._core.device_ctx import get_device_ctx


def sm_major(device=None) -> int:
    return get_device_ctx(device).sm_major


def sm_version(device=None) -> tuple[int, int]:
    ctx = get_device_ctx(device)
    return (ctx.sm_major, ctx.sm_minor)
