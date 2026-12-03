"""Test-only shared utilities for fish-scales-ops V2 verification and benchmarking."""
from __future__ import annotations

from .arch import (
    current_arch_label,
    current_sm_major,
    gpu_count,
    has_arch,
    requires_arch,
    requires_cuda,
    requires_multi_gpu,
)
from .check import (
    assert_bit_exact,
    assert_close,
    cosine_sim,
    max_bf16_ulp,
    rel_l2,
)
from .subproc_030 import (
    Fso030Session,
    compare_against_030,
    resolve_fso_030_path,
    run_in_fso_030,
)

__all__ = [
    "current_sm_major",
    "current_arch_label",
    "has_arch",
    "gpu_count",
    "requires_cuda",
    "requires_arch",
    "requires_multi_gpu",
    "assert_close",
    "assert_bit_exact",
    "cosine_sim",
    "rel_l2",
    "max_bf16_ulp",
    "resolve_fso_030_path",
    "run_in_fso_030",
    "Fso030Session",
    "compare_against_030",
]
