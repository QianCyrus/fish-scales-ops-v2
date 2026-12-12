"""Single-point architecture registration for quantization backends."""
from __future__ import annotations

from ..._core.device_ctx import ArchDispatcher
from .base import QuantBase
from .sm90 import QuantSM90
from .sm100 import QuantSM100
from .sm120 import QuantSM120

QUANT_DISPATCHER = ArchDispatcher(
    "quant",
    {9: QuantSM90, 10: QuantSM100, 12: QuantSM120},
)
QuantBase._DISPATCHER = QUANT_DISPATCHER

__all__ = [
    "QUANT_DISPATCHER",
    "QuantSM90",
    "QuantSM100",
    "QuantSM120",
]
