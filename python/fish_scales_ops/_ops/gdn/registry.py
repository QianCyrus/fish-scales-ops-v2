"""Single-point architecture registration for GDN backends."""
from __future__ import annotations

from ..._core.device_ctx import ArchDispatcher, current_device_ctx
from .base import GdnBase
from .sm100 import GdnSM100

_GDN_DISPATCH = ArchDispatcher(
    "fish_scales_ops_gdn",
    {10: GdnSM100},
    err_cls=NotImplementedError,
)


def get_gdn_backend(device=None, op_name: str | None = None) -> GdnBase:
    """Return the lazy per-device GDN backend instance for `device`."""
    if device is None:
        device = current_device_ctx().device_index
    return _GDN_DISPATCH.get(device, op_name)


__all__ = [
    "_GDN_DISPATCH",
    "GdnSM100",
    "get_gdn_backend",
]
