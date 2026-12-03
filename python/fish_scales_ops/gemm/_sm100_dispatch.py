"""Lightweight sm_100/sm_103 dense route query shim (zero cutlass/JIT imports)."""
from __future__ import annotations

from .._core.device_ctx import current_device_ctx, get_device_ctx
from .._core.routing import select_dense_family
from . import _epilogue as E


def served_fields(M: int, N: int, K: int) -> frozenset[str]:
    """Epilogue fields served by fish-scales-ops's unified AOT CuTe-DSL sm_100/sm_103 dense kernels."""
    del M, N, K
    return E.SERVED["sm100.mxfp8"]


def plan(M: int, N: int, K: int, epilogue=None, device=None) -> str:
    """Return the logical sm_100 route label for (M, N, K, epilogue)."""
    quantized = bool(getattr(epilogue, "quantized_out", False))
    if quantized:
        return "sm100.cascade"
    ctx = get_device_ctx(device) if device is not None else current_device_ctx()
    fam = select_dense_family(M, N, K, bf16x=False, quantized=False, ctx=ctx)
    if fam == "sm100.smallm":
        return "sm100.decode"
    return "sm100.cascade"
