"""Thin re-export façade for dense GEMM raw ops & host query ops."""
from __future__ import annotations

from .dense import (
    jit_compiler_sm90,
    linear_bf16,
    linear_fp8,
    linear_mxfp8_bf16x,
    linear_mxfp8_quantized_raw,
    linear_mxfp8_raw,
    linear_qx,
    mxfp8_dense_route_sm120,
    mxfp8_dense_smallm_route_sm120,
    sm120_smallm_rules_impl,
)

__all__ = [
    "jit_compiler_sm90",
    "mxfp8_dense_route_sm120",
    "mxfp8_dense_smallm_route_sm120",
    "sm120_smallm_rules_impl",
    "linear_bf16",
    "linear_fp8",
    "linear_mxfp8_bf16x",
    "linear_mxfp8_quantized_raw",
    "linear_mxfp8_raw",
    "linear_qx",
]
