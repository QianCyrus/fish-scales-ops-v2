"""SM90 (Hopper) MXFP8 attention stubs preserving 0.3.0 refusal semantics."""
from __future__ import annotations

from .base import DecodeBase, PagedPrefillBase, PrefillBase


class PrefillSM90(PrefillBase):
    """SM90 refusal stub for `mxfp8_attn_fwd`."""

    __slots__ = ()
    _supported = False

    def _launch(self, *args, **kwargs) -> None:
        raise RuntimeError("mxfp8_attn_fwd launch failed: operation not supported")


class PagedPrefillSM90(PagedPrefillBase):
    """SM90 refusal stub for `mxfp8_attn_fwd_paged`."""

    __slots__ = ()
    _supported = False

    def _launch(self, *args, **kwargs) -> None:
        raise RuntimeError("mxfp8_attn_fwd_paged launch failed: operation not supported")


class DecodeSM90(DecodeBase):
    """SM90 refusal stub for `mxfp8_decode_paged`."""

    __slots__ = ()
    _supported = False

    def _launch(self, *args, **kwargs) -> None:
        raise RuntimeError("mxfp8_decode_paged launch failed: operation not supported")
