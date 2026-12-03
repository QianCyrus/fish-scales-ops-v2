"""Lightweight CUDA / SM-architecture helpers for pytest test suites.

Wraps ``fish_scales_ops._core.device_ctx`` without triggering CUDA context
initialization on CPU-only hosts.
"""
from __future__ import annotations

import functools
import os
import subprocess

import pytest
import torch

from fish_scales_ops._core.device_ctx import get_device_ctx


@functools.lru_cache(maxsize=1)
def _query_smi_device0() -> tuple[int, int, bool] | None:
    """Query (sm_major, sm_minor, is_exclusive_process) via nvidia-smi with zero CUDA init."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis == "-1":
        return None
    cmd = ["nvidia-smi", "--query-gpu=compute_cap,compute_mode", "--format=csv,noheader"]
    if vis:
        first = vis.split(",")[0].strip()
        if first:
            cmd.extend(["-i", first])
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5)
        first_line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 2 or "." not in parts[0]:
            return None
        maj_s, min_s = parts[0].split(".", 1)
        return int(maj_s), int(min_s), ("exclusive" in parts[1].lower())
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def is_exclusive_process_gpu() -> bool:
    """Return True if the active CUDA GPU runs in Exclusive_Process compute mode (zero CUDA init)."""
    if not torch.cuda.is_available():
        return False
    info = _query_smi_device0()
    return bool(info[2]) if info is not None else False


def current_sm_major(device=None) -> int:
    """Return the SM major version (9, 10, 12) of ``device``, or 0 on CPU hosts."""
    if not torch.cuda.is_available():
        return 0
    if device is None and not torch.cuda.is_initialized():
        info = _query_smi_device0()
        if info is not None:
            return info[0]
    return int(get_device_ctx(device).sm_major)


def current_arch_label(device=None) -> str:
    """Return ``sm_<major><minor>`` or ``'no CUDA device'``."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    if device is None and not torch.cuda.is_initialized():
        info = _query_smi_device0()
        if info is not None:
            return f"sm_{info[0] * 10 + info[1]}"
    return str(get_device_ctx(device).arch_label)


def has_arch(*majors: int, device=None) -> bool:
    """Return True if CUDA is available and active device's SM major is in ``majors``."""
    if not torch.cuda.is_available():
        return False
    return current_sm_major(device) in majors


def gpu_count() -> int:
    """Return visible CUDA GPU count, or 0 when CUDA is unavailable."""
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.device_count())


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device required",
)


def requires_arch(*majors: int):
    """Decorator skipping a test unless active CUDA device matches one of ``majors``."""
    wanted = ", ".join(f"sm_{m}x" for m in majors)
    return pytest.mark.skipif(
        not has_arch(*majors),
        reason=f"Requires {wanted}, found {current_arch_label()}",
    )


def requires_multi_gpu(n: int = 2):
    """Decorator skipping a test unless at least ``n`` CUDA GPUs are visible."""
    count = gpu_count()
    return pytest.mark.skipif(
        count < n,
        reason=f"Requires >= {n} CUDA GPUs, found {count}",
    )


__all__ = [
    "current_sm_major",
    "current_arch_label",
    "has_arch",
    "gpu_count",
    "is_exclusive_process_gpu",
    "requires_cuda",
    "requires_arch",
    "requires_multi_gpu",
]
