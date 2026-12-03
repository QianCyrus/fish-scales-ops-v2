"""Multi-architecture MXFP8 attention raw op package (zero CUDA calls at import time)."""
from __future__ import annotations

from .base import (
    _BC_BY_D,
    _DECODE_DISPATCH,
    _LOG2E,
    _PAGED_PREFILL_DISPATCH,
    _PREFILL_DISPATCH,
    _SUPPORTED_D,
    DecodeBase,
    PagedPrefillBase,
    PrefillBase,
    get_decode_op,
    get_paged_prefill_op,
    get_prefill_op,
    mxfp8_attn_fwd,
    mxfp8_attn_fwd_paged,
    mxfp8_decode_paged,
)
from .sm90 import DecodeSM90, PagedPrefillSM90, PrefillSM90
from .sm100 import DecodeSM100, PagedPrefillSM100, PrefillSM100
from .sm120 import DecodeSM120, PagedPrefillSM120, PrefillSM120

__all__ = [
    "_LOG2E",
    "_BC_BY_D",
    "_SUPPORTED_D",
    "_PREFILL_DISPATCH",
    "_PAGED_PREFILL_DISPATCH",
    "_DECODE_DISPATCH",
    "PrefillBase",
    "PagedPrefillBase",
    "DecodeBase",
    "PrefillSM120",
    "PagedPrefillSM120",
    "DecodeSM120",
    "PrefillSM100",
    "PagedPrefillSM100",
    "DecodeSM100",
    "PrefillSM90",
    "PagedPrefillSM90",
    "DecodeSM90",
    "get_prefill_op",
    "get_paged_prefill_op",
    "get_decode_op",
    "mxfp8_attn_fwd",
    "mxfp8_attn_fwd_paged",
    "mxfp8_decode_paged",
]
