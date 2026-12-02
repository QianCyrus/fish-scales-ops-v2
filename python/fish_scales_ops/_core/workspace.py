"""Workspace allocation via PyTorch's caching allocator (zero thread_local pools).

Inside CUDA Graph capture, torch.empty allocates from the graph-private pool,
and in eager mode it reuses cached blocks with zero host-device sync.
"""
from __future__ import annotations

import torch


def alloc_workspace(nbytes: int, device: torch.device) -> torch.Tensor:
    """Allocate a 1-D uint8 workspace tensor on `device` (empty 0-byte tensor when nbytes == 0)."""
    if nbytes <= 0:
        return torch.empty((0,), dtype=torch.uint8, device=device)
    return torch.empty((int(nbytes),), dtype=torch.uint8, device=device)


def caching_allocator_upper_bound(nbytes: int) -> int:
    """Upper bound on what PyTorch's CUDA caching allocator charges for `nbytes`."""
    n = int(nbytes)
    if n <= 0:
        return 0
    r = (n + 511) // 512 * 512
    return r + (1 << 20) if r > (1 << 20) else r
