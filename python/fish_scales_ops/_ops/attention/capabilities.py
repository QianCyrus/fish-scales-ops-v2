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


def decode_dynamic_split_workspace_spec(
    B: int, H_q: int, H_kv: int, D: int, max_ctas: int
) -> WorkspaceSpec:
    """Honest SM120 dynamic split-K paged-decode fixed-address workspace spec.

    Matches `DecodeDynamicSplitPlan.__init__` allocation byte-for-byte:
      - `work_table`: `[max_ctas, 4]` int32 (`max_ctas * 4 * 4` bytes, zero-init)
      - `plan_header`: `[4]` int32 (`4 * 4` bytes, zero-init)
      - `m_partial`: `[H_q, partial_stride]` fp32 (`H_q * partial_stride * 4` bytes)
      - `l_partial`: `[H_q, partial_stride]` fp32 (`H_q * partial_stride * 4` bytes)
      - `o_partial`: `[H_q, partial_stride, D]` fp32 (`H_q * partial_stride * D * 4` bytes)
      - `sync_counter`: `[max(1, B), H_q]` int32 (`max(1, B) * H_q * 4` bytes, zero-init, self-resetting)
    where `partial_stride = max(1, max_ctas // (H_kv * ceil((H_q // H_kv) / 16)))`.
    """
    gqa_group = int(H_q) // int(H_kv)
    h_wu = int(H_kv) * ((gqa_group + 15) >> 4)
    mc = max(1, int(max_ctas))
    partial_stride = max(1, mc // max(1, h_wu))
    total_bytes = (mc * 4 + 4 + int(H_q) * partial_stride * (int(D) + 2) + max(1, int(B)) * int(H_q)) * 4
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
        dynamic_split: bool = False,
        max_ctas: Optional[int] = None,
    ) -> LaunchPlan: ...


__all__ = [
    "PagedDecodeCapable",
    "PagedPrefillCapable",
    "PrefillCapable",
    "decode_dynamic_split_workspace_spec",
    "decode_paged_workspace_spec",
]
