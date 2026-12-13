"""Composable runtime-checkable capability protocols for dense GEMM backends."""
from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import torch

from ..._core.plan import LaunchPlan


@runtime_checkable
class DensePlannable(Protocol):
    """Backend capable of producing a canonical immutable LaunchPlan."""

    def plan(
        self,
        M: int,
        N: int,
        K: int,
        *,
        dtype: str = "mxfp8",
        has_bias: bool = False,
        has_res: bool = False,
        act_code: int = 0,
        quantized: bool = False,
        bf16x: bool = False,
        weights_ready: bool = True,
    ) -> LaunchPlan: ...


@runtime_checkable
class DenseMXFP8Capable(Protocol):
    """Blackwell (sm_100/sm_120) prequantized MXFP8 GEMM + quantized-output GEMM."""

    def linear_mxfp8_raw(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sx_int32: torch.Tensor,
        sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor],
        residual: Optional[torch.Tensor],
        has_bias: int,
        has_res: int,
        act_code: int,
        M: int,
        N: int,
        K: int,
    ) -> torch.Tensor: ...

    def linear_mxfp8_quantized_raw(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sx_int32: torch.Tensor,
        sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor],
        has_bias: int,
        act_code: int,
        M: int,
        N: int,
        K: int,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


@runtime_checkable
class DenseBF16XCapable(Protocol):
    """Direct BF16-activation x MXFP8-weight fused-quantize dense entry (sm_120)."""

    def linear_mxfp8_bf16x(
        self,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        act: int = 0,
    ) -> torch.Tensor: ...


@runtime_checkable
class DenseMXFP4Capable(Protocol):
    """Blackwell (sm_100/sm_120) prequantized MXFP8 x MXFP4 GEMM + quantized-output GEMM."""

    def linear_mxfp4_raw(
        self,
        x_fp8: torch.Tensor,
        w_u8: torch.Tensor,
        sx_int32: torch.Tensor,
        sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor],
        residual: Optional[torch.Tensor],
        has_bias: int,
        has_res: int,
        act_code: int,
        M: int,
        N: int,
        K: int,
    ) -> torch.Tensor: ...

    def linear_mxfp4_quantized_raw(
        self,
        x_fp8: torch.Tensor,
        w_u8: torch.Tensor,
        sx_int32: torch.Tensor,
        sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor],
        has_bias: int,
        act_code: int,
        M: int,
        N: int,
        K: int,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


@runtime_checkable
class DenseMXFP4BF16XCapable(Protocol):
    """Direct BF16-activation x MXFP4-weight fused-quantize dense entry (sm_120)."""

    def linear_mxfp4_bf16x(
        self,
        x: torch.Tensor,
        w_u8: torch.Tensor,
        sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        act: int = 0,
    ) -> torch.Tensor: ...


@runtime_checkable
class DenseRMSNormCapable(Protocol):
    """Fused projection + residual-add + RMSNorm + MXFP8 quantize epilogue (sm_120)."""

    def linear_mxfp8_rmsnorm(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sx_int32: torch.Tensor,
        sw_int32: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        is_offset: int,
        out_bf16: Optional[torch.Tensor],
        out_xq: torch.Tensor,
        out_sx: torch.Tensor,
        M: int,
        N: int,
        K: int,
    ) -> bool: ...

    def linear_mxfp8_bf16x_rmsnorm(
        self,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        sw_int32: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        is_offset: int,
        out_bf16: Optional[torch.Tensor],
        out_xq: torch.Tensor,
        out_sx: torch.Tensor,
    ) -> bool: ...


@runtime_checkable
class DenseQXCapable(Protocol):
    """Fused quantize-x + block-FP8 GEMM runner path (sm_90 / sm_120)."""

    def linear_qx(
        self,
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        sw: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        act: int = 0,
    ) -> torch.Tensor: ...


__all__ = [
    "DenseBF16XCapable",
    "DenseMXFP4BF16XCapable",
    "DenseMXFP4Capable",
    "DenseMXFP8Capable",
    "DensePlannable",
    "DenseQXCapable",
    "DenseRMSNormCapable",
]
