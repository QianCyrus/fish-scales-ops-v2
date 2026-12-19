"""Producer-fused normalization + activation quantization & linear surface (`fso.quant`).

Follows `fso.dense.activation_contract()` v1 across architectures without modifying
the frozen `0.3.0` top-level `fso.__all__` or `torch.ops.fish_scales_ops` schemas.
"""
from __future__ import annotations

import math

import torch

from .._core.device_ctx import get_device_ctx
from .._ops.dense.sm90 import launch_sm90_dense_fp8
from .._ops.quant import HopperQuantCapable, QuantBase, quantize_1x32_packed
from ..dense import DenseWeight, _batch_invariant_note, _check_handle, linear as _dense_linear
from ..gemm import _epilogue
from ..moe import _arch_label

__all__ = ["rmsnorm_quantize_activation", "rmsnorm_linear"]


def rmsnorm_quantize_activation(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm(x, norm_weight, eps) -> activation_contract v1 `(xq [M, K], x_scale)`."""
    if not (isinstance(x, torch.Tensor) and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() >= 1):
        raise ValueError("fso.quant.rmsnorm_quantize_activation: x must be CUDA bfloat16 [..., K]")
    k = int(x.shape[-1])
    if (k & 127) != 0:
        raise ValueError(
            f"fso.quant.rmsnorm_quantize_activation: K = {k} must be a multiple of 128 (activation contract v1)"
        )
    if not (
        isinstance(norm_weight, torch.Tensor)
        and norm_weight.is_cuda
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.dim() == 1
        and int(norm_weight.shape[0]) == k
        and norm_weight.device == x.device
    ):
        raise ValueError(
            f"fso.quant.rmsnorm_quantize_activation: norm_weight must be CUDA bfloat16 [{k}] on {x.device}"
        )

    m = int(x.shape[0]) if x.dim() == 2 else (math.prod(x.shape[:-1]) if x.dim() > 1 else 1)
    x2 = x if (x.dim() == 2 and x.is_contiguous()) else x.reshape(m, k).contiguous()
    nw = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()

    backend = QuantBase.for_device(x.device, "fso.quant.rmsnorm_quantize_activation")
    if isinstance(backend, HopperQuantCapable):
        return backend.rmsnorm_quantize_1x128_contract(x2, nw, eps)

    xf = x2.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    normed = (xf * rstd * nw.float()).to(torch.bfloat16)
    return quantize_1x32_packed(normed, True)


def rmsnorm_linear(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: DenseWeight,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    activation: str | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Producer-consumer fused RMSNorm -> activation_contract v1 Quant -> Dense Linear.

    Supports arbitrary leading dimensions `[..., K]` -> `[..., N]`, `bias`, `residual`, and
    `activation`, matching `fso.dense.linear` validation and routing across 100% of shapes.
    """
    if not isinstance(weight, DenseWeight):
        raise TypeError(
            f"fso.quant.rmsnorm_linear: weight must be a DenseWeight from fso.dense.prepare_weight, "
            f"got {type(weight).__name__}"
        )
    dev_ctx = get_device_ctx(weight.weight.device) if weight.weight.is_cuda else get_device_ctx()
    where = _arch_label(dev_ctx.arch)
    _check_handle(weight, where, "fso.quant.rmsnorm_linear")

    if not (isinstance(x, torch.Tensor) and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() >= 1):
        raise ValueError(f"fso.quant.rmsnorm_linear ({where}): x must be CUDA bfloat16 [..., {weight.in_features}]")
    if x.device != weight.weight.device:
        raise ValueError(
            f"fso.quant.rmsnorm_linear ({where}): x is on {x.device} and weight is on {weight.weight.device}"
        )
    k = int(x.shape[-1])
    n = weight.out_features
    if k != weight.in_features:
        raise ValueError(
            f"fso.quant.rmsnorm_linear ({where}): x last dim K = {k} != weight.in_features = {weight.in_features}"
        )

    lead = x.shape[:-1]
    want_out = tuple(lead) + (n,)
    r2: torch.Tensor | None = None
    if residual is not None:
        if not isinstance(residual, torch.Tensor) or tuple(residual.shape) != want_out or residual.dtype != torch.bfloat16:
            got = f"{residual.dtype} {list(residual.shape)}" if isinstance(residual, torch.Tensor) else type(residual).__name__
            raise ValueError(
                f"fso.quant.rmsnorm_linear ({where}): residual must be bfloat16 with shape {list(want_out)}, got {got}"
            )
        if residual.device != x.device:
            raise ValueError(
                f"fso.quant.rmsnorm_linear ({where}): residual is on {residual.device} and x is on {x.device}"
            )
        if not residual.is_contiguous():
            raise ValueError(
                f"fso.quant.rmsnorm_linear ({where}): residual must be contiguous, got strides {tuple(residual.stride())}"
            )

    xq, x_scale = rmsnorm_quantize_activation(x, norm_weight, eps)
    m = int(xq.shape[0])
    if residual is not None:
        r2 = residual.view(m, n)

    # Direct SM90 Eager fast path bypassing torch.ops custom_op boxing while honoring all runtime configs & routes
    if (
        dev_ctx.sm_major == 9
        and weight.kind == "bsfp8"
        and m > 0
        and (n & 7) == 0
        and not torch.compiler.is_compiling()
    ):
        w_fp8, w_scale = weight.weight, weight.scale
        if (
            w_fp8.dtype == torch.float8_e4m3fn
            and tuple(w_fp8.shape) == (n, k)
            and w_fp8.is_contiguous()
            and w_scale.dtype == torch.float32
            and tuple(w_scale.shape) == ((n + 127) >> 7, k >> 7)
            and w_scale.is_contiguous()
            and ((xq.data_ptr() | x_scale.data_ptr() | w_fp8.data_ptr() | w_scale.data_ptr()) & 15) == 0
        ):
            ctx_label = f"fso.quant.rmsnorm_linear ({where}, kind 'bsfp8')"
            epi = _epilogue.make(
                ctx_label,
                m=m,
                n=n,
                device=x.device,
                bias=bias,
                residual=r2,
                activation=activation,
            )
            _epilogue.require("sm90", epi, ctx_label)
            epi_bias, epi_res, act_code = _epilogue.raw_args(epi)
            _batch_invariant_note(9)
            y2 = launch_sm90_dense_fp8(
                xq,
                w_fp8,
                x_scale,
                w_scale,
                epi_bias,
                epi_res,
                1 if epi_bias is not None else 0,
                1 if epi_res is not None else 0,
                act_code,
                m,
                n,
                k,
                dev_ctx,
            )
            return y2.reshape(want_out)

    y2 = _dense_linear(xq, weight, bias=bias, x_scale=x_scale, residual=r2, activation=activation)
    return y2.reshape(want_out)
