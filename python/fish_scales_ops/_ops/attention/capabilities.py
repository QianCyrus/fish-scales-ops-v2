"""Composable runtime-checkable capability protocols & workspace contracts for attention backends."""
from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

from ..._core.plan import ZERO_WORKSPACE, LaunchPlan, WorkspaceSpec


def decode_paged_workspace_spec(B: int, H_q: int, D: int, num_splits: int) -> WorkspaceSpec:
    """Honest SM120 paged-decode split-K scratch WorkspaceSpec.

    Scratch layout when `num_splits > 1`:
      - `m_partial`: `[B, H_q, num_splits]` fp32 (`B * H_q * num_splits * 4` bytes)
      - `l_partial`: `[B, H_q, num_splits]` fp32 (`B * H_q * num_splits * 4` bytes)
      - `o_partial`: `[B, H_q, num_splits, D]` fp32 (`B * H_q * num_splits * D * 4` bytes)
      - `sync_counter`: `[B, H_q]` int32 (`B * H_q * 4` bytes, zero-initialized, self-resetting on last CTA)
    Total bytes: `B * H_q * (num_splits * (D + 2) + 1) * 4`.
    """
    ns = int(num_splits)
    if ns <= 1:
        return ZERO_WORKSPACE
    total_bytes = int(B) * int(H_q) * (ns * (int(D) + 2) + 1) * 4
    return WorkspaceSpec(
        bytes_expr_or_size=total_bytes,
        alignment=256,
        needs_zero_init=True,
        self_resetting=True,
        allow_concurrent_reuse=False,
    )


@runtime_checkable
class PrefillCapable(Protocol):
    """Contiguous MXFP8 attention prefill capability."""

    _supported: bool

    def _get_fn(self, D: int): ...


@runtime_checkable
class PagedPrefillCapable(Protocol):
    """Paged-KV ragged MXFP8 attention prefill capability."""

    _supported: bool

    def _get_fn(self, D: int): ...


@runtime_checkable
class PagedDecodeCapable(Protocol):
    """Paged-KV single-token MXFP8 decode capability with LaunchPlan support."""

    _supported: bool

    def _get_fn(self, D: int): ...

    def plan(
        self,
        B: int,
        H_q: int,
        H_kv: int,
        D: int,
        *,
        max_blocks: Optional[int] = None,
        kv_split_k: Optional[int] = None,
        page_size: int = 32,
    ) -> LaunchPlan: ...


__all__ = [
    "PagedDecodeCapable",
    "PagedPrefillCapable",
    "PrefillCapable",
    "decode_paged_workspace_spec",
]
