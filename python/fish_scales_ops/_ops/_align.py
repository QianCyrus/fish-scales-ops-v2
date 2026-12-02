"""Input/output pointer alignment checks matching 0.3.0 csrc/gemm/ops/input_alignment.h."""
from __future__ import annotations

import torch


def require_bf16_vector_aligned(
    t: torch.Tensor,
    rows: int,
    row_elems: int,
    vector_bytes: int,
    op: str,
    name: str,
) -> None:
    if t.numel() == 0 or vector_bytes <= 2:
        return
    addr = t.data_ptr()
    pitch = row_elems * 2
    if addr % vector_bytes != 0:
        raise ValueError(
            f"{op}: the bf16 {name}'s data pointer is {addr % 16} bytes past a 16-byte boundary; "
            f"the kernel this call runs reads it in {vector_bytes}-byte vectors, so it must be "
            f"{vector_bytes}-byte aligned (a 16-byte aligned {name} is read on every path). "
            f"Pass a tensor of its own (e.g. .clone()) or a view that starts at a multiple of 8 elements"
        )
    if rows > 1 and pitch % vector_bytes != 0:
        raise ValueError(
            f"{op}: the bf16 {name}'s rows are {row_elems} elements ({pitch} bytes) apart; "
            f"the kernel this call runs reads each row in {vector_bytes}-byte vectors, "
            f"so the row pitch must be a multiple of {vector_bytes} bytes"
        )


def require_tma_aligned(t: torch.Tensor, op: str, name: str) -> None:
    if t.numel() == 0:
        return
    addr = t.data_ptr()
    if addr % 16 != 0:
        raise ValueError(
            f"{op}: {name}'s data pointer is {addr % 16} bytes past a 16-byte boundary; "
            f"the GEMM reads it with TMA, which needs a 16-byte aligned address. "
            f"Pass a tensor of its own (e.g. .clone()) or a view that starts at a multiple of 16 bytes"
        )


def require_tma_store_aligned(t: torch.Tensor, op: str, name: str) -> None:
    if t.numel() == 0:
        return
    addr = t.data_ptr()
    if addr % 16 != 0:
        raise ValueError(
            f"{op}: the output {name}'s data pointer is {addr % 16} bytes past a 16-byte boundary; "
            f"the GEMM writes it through a TMA descriptor or in 16-byte vectors, which need a 16-byte "
            f"aligned address. Pass a tensor of its own or a view that starts at a multiple of 16 bytes"
        )


def require_out_aligned(
    t: torch.Tensor,
    rows: int,
    row_bytes: int,
    vector_bytes: int,
    op: str,
    name: str,
) -> None:
    if t.numel() == 0 or vector_bytes <= 1:
        return
    addr = t.data_ptr()
    if addr % vector_bytes != 0:
        raise ValueError(
            f"{op}: the output {name}'s data pointer is {addr % 16} bytes past a 16-byte boundary; "
            f"the kernel this call runs writes it in {vector_bytes}-byte stores, so it must be "
            f"{vector_bytes}-byte aligned (a 16-byte aligned {name} is written on every path). "
            f"Pass a tensor of its own or a view that starts at a multiple of 16 bytes"
        )
    if rows > 1 and row_bytes % vector_bytes != 0:
        raise ValueError(
            f"{op}: the output {name}'s rows are {row_bytes} bytes apart; "
            f"the kernel this call runs writes each row in {vector_bytes}-byte stores, "
            f"so the row pitch must be a multiple of {vector_bytes} bytes"
        )
