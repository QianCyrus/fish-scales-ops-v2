"""Single-point architecture registration for MoE backends."""
from __future__ import annotations

from ..._core.device_ctx import ArchDispatcher, current_device_ctx
from .base import MoEBase
from .sm90 import MoESM90
from .sm100 import MoESM100
from .sm120 import MoESM120

_DISPATCHER = ArchDispatcher("moe", {9: MoESM90, 10: MoESM100, 12: MoESM120})


def build_moe_dispatcher() -> ArchDispatcher:
    """Return a fresh MoE ArchDispatcher across {sm90, sm100, sm120}."""
    return ArchDispatcher("moe", {9: MoESM90, 10: MoESM100, 12: MoESM120})


def get_moe_backend(device=None, op_name: str | None = None) -> MoEBase:
    """Return the lazy per-device MoE backend instance for `device`."""
    if device is None:
        device = current_device_ctx().device_index
    return _DISPATCHER.get(device, op_name)


__all__ = [
    "_DISPATCHER",
    "MoESM90",
    "MoESM100",
    "MoESM120",
    "build_moe_dispatcher",
    "get_moe_backend",
]
