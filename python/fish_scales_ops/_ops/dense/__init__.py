"""Dense GEMM raw ops & host query ops backed by AOT CuTe-DSL TVM-FFI kernels."""
from __future__ import annotations

from typing import Optional

import torch

from ..._core.device_ctx import ArchDispatcher
from .._align import require_tma_aligned
from .base import (
    DenseBase,
    _validate_dense_epilogue,
    jit_compiler_sm90,
    mxfp8_dense_route_sm120,
    mxfp8_dense_smallm_route_sm120,
    sm120_smallm_rules_impl,
)
from .sm90 import DenseSM90
from .sm100 import DenseSM100
from .sm120 import DenseSM120

DenseBase._DISPATCHER = ArchDispatcher(
    "dense",
    {9: DenseSM90, 10: DenseSM100, 12: DenseSM120},
)


def linear_mxfp8_raw(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx_int32: torch.Tensor,
    sw_int32: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    act: int = 0,
) -> torch.Tensor:
    op = "fish_scales_ops::linear_mxfp8_raw"
    if not (x_fp8.is_cuda and w_fp8.is_cuda):
        raise RuntimeError("x/w must be on CUDA")
    if x_fp8.dtype != torch.float8_e4m3fn or w_fp8.dtype != torch.float8_e4m3fn:
        raise RuntimeError("x_fp8 / w_fp8 must be float8_e4m3fn")
    if sx_int32.dtype != torch.int32 or sw_int32.dtype != torch.int32:
        raise RuntimeError("sx / sw must be int32 (packed UE8M0)")
    if x_fp8.dim() != 2 or w_fp8.dim() != 2:
        raise RuntimeError("x_fp8 / w_fp8 must be 2D")

    M, K = int(x_fp8.shape[0]), int(x_fp8.shape[1])
    N = int(w_fp8.shape[0])
    if int(w_fp8.shape[1]) != K:
        raise RuntimeError("w.size(1) must match x.size(1)")
    if K % 128 != 0:
        raise RuntimeError("K must be a multiple of 128")
    if N % 128 != 0:
        raise RuntimeError("N must be a multiple of 128 (BlockScaled atom requires it)")

    require_tma_aligned(x_fp8, op, "x_fp8")
    require_tma_aligned(sx_int32, op, "sx_int32")
    if M > 0:
        require_tma_aligned(w_fp8, op, "w_fp8")
        require_tma_aligned(sw_int32, op, "sw_int32")

    has_bias, has_res, act_code = _validate_dense_epilogue(op, bias, residual, act, M, N, x_fp8.device)
    backend = DenseBase.for_device(x_fp8.device, op)
    if backend.sm_major not in (10, 12):
        raise backend._require_blackwell_error(op)
    dev = x_fp8.device
    if w_fp8.device != dev or sx_int32.device != dev or sw_int32.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")
    return backend.linear_mxfp8_raw(
        x_fp8, w_fp8, sx_int32, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K
    )


def linear_mxfp8_bf16x(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    sw_int32: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    act: int = 0,
) -> torch.Tensor:
    op = "fish_scales_ops::linear_mxfp8_bf16x"
    if not (x.is_cuda and w_fp8.is_cuda):
        raise RuntimeError("linear_mxfp8_bf16x: x / w must be on CUDA")
    return DenseBase.for_device(x.device, op).linear_mxfp8_bf16x(
        x, w_fp8, sw_int32, bias, residual, act
    )


def linear_mxfp8_quantized_raw(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx_int32: torch.Tensor,
    sw_int32: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    act: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    op = "fish_scales_ops::linear_mxfp8_quantized_raw"
    if not (x_fp8.is_cuda and w_fp8.is_cuda):
        raise RuntimeError(f"{op}: x/w must be on CUDA")
    if x_fp8.dtype != torch.float8_e4m3fn or w_fp8.dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"{op}: x_fp8 / w_fp8 must be float8_e4m3fn")
    if sx_int32.dtype != torch.int32 or sw_int32.dtype != torch.int32:
        raise RuntimeError(f"{op}: sx / sw must be int32 (packed UE8M0)")
    if x_fp8.dim() != 2 or w_fp8.dim() != 2:
        raise RuntimeError(f"{op}: x_fp8 / w_fp8 must be 2D")

    M, K = int(x_fp8.shape[0]), int(x_fp8.shape[1])
    N = int(w_fp8.shape[0])
    if int(w_fp8.shape[1]) != K:
        raise RuntimeError(f"{op}: w.size(1) must match x.size(1)")
    if K % 128 != 0:
        raise RuntimeError(f"{op}: K must be a multiple of 128")
    if N % 128 != 0:
        raise ValueError(
            f"{op}: N = {N} must be a multiple of 128 (the quantized result is the next "
            "GEMM's activation, whose K is a multiple of 128)"
        )

    require_tma_aligned(x_fp8, op, "x_fp8")
    require_tma_aligned(sx_int32, op, "sx_int32")
    if M > 0:
        require_tma_aligned(w_fp8, op, "w_fp8")
        require_tma_aligned(sw_int32, op, "sw_int32")

    has_bias, _, act_code = _validate_dense_epilogue(op, bias, None, act, M, N, x_fp8.device)
    backend = DenseBase.for_device(x_fp8.device, op)
    if backend.sm_major not in (10, 12):
        raise backend._require_blackwell_error(op)
    dev = x_fp8.device
    if w_fp8.device != dev or sx_int32.device != dev or sw_int32.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")
    return backend.linear_mxfp8_quantized_raw(
        x_fp8, w_fp8, sx_int32, sw_int32, bias, has_bias, act_code, M, N, K
    )


def linear_fp8(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    act: int = 0,
) -> torch.Tensor:
    op = "fish_scales_ops::linear_fp8"
    if not (x_fp8.is_cuda and w_fp8.is_cuda):
        raise RuntimeError("x_fp8 / w_fp8 must be on CUDA")
    if x_fp8.dtype != torch.float8_e4m3fn or w_fp8.dtype != torch.float8_e4m3fn:
        raise RuntimeError("x_fp8 / w_fp8 must be fp8_e4m3")
    if not (x_fp8.is_contiguous() and w_fp8.is_contiguous()):
        raise RuntimeError("x_fp8 / w_fp8 must be contiguous")
    if x_fp8.dim() != 2 or w_fp8.dim() != 2:
        raise RuntimeError("x_fp8 / w_fp8 must be 2D")
    if not (sx.is_cuda and sw.is_cuda):
        raise RuntimeError("scales must be on CUDA")

    M, K = int(x_fp8.shape[0]), int(x_fp8.shape[1])
    N = int(w_fp8.shape[0])
    if int(w_fp8.shape[1]) != K:
        raise RuntimeError("w.size(1) must match x.size(1)")
    if K % 128 != 0:
        raise RuntimeError(f"K must be a multiple of 128 (1x128 activation scale blocks); got K={K}")

    backend = DenseBase.for_device(x_fp8.device, op)
    require_tma_aligned(x_fp8, op, "x_fp8")
    if sx.dtype == torch.int32 or backend.sm_major == 9:
        require_tma_aligned(sx, op, "sx")
    if M > 0:
        require_tma_aligned(w_fp8, op, "w_fp8")
        if sw.dtype == torch.int32:
            require_tma_aligned(sw, op, "sw")

    has_bias, has_res, act_code = _validate_dense_epilogue(op, bias, residual, act, M, N, x_fp8.device)
    return backend.linear_fp8(
        x_fp8, w_fp8, sx, sw, bias, residual, has_bias, has_res, act_code, M, N, K
    )


def linear_qx(
    x_bf16: torch.Tensor,
    w_fp8: torch.Tensor,
    sw: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    act: int = 0,
) -> torch.Tensor:
    op = "fish_scales_ops::linear_qx"
    if not (x_bf16.is_cuda and x_bf16.dtype == torch.bfloat16 and x_bf16.is_contiguous()):
        raise RuntimeError("x_bf16 must be contiguous CUDA bf16")
    return DenseBase.for_device(x_bf16.device, op).linear_qx(x_bf16, w_fp8, sw, bias, residual, act)


def linear_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    op = "fish_scales_ops::linear_bf16"
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()):
        raise RuntimeError("x must be contiguous CUDA bf16")
    if not (w.is_cuda and w.dtype == torch.bfloat16 and w.is_contiguous()):
        raise RuntimeError("w must be contiguous CUDA bf16")
    if x.dim() != 2 or w.dim() != 2:
        raise RuntimeError("x and w must be 2D")

    M, K = int(x.shape[0]), int(x.shape[1])
    N = int(w.shape[0])
    if int(w.shape[1]) != K:
        raise RuntimeError("w.size(1) must match x.size(1)")

    return DenseBase.for_device(x.device, op).linear_bf16(x, w, M, N, K)


__all__ = [
    "DenseBase",
    "DenseSM90",
    "DenseSM100",
    "DenseSM120",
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
