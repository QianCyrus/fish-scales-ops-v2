"""Dense GEMM raw ops & host query ops backed by AOT CuTe-DSL TVM-FFI kernels."""
from __future__ import annotations

from typing import Optional

import torch

from .._align import require_bf16_vector_aligned, require_tma_aligned
from ..quant import quantize_1x32_packed
from .base import (
    DenseBase,
    _validate_dense_epilogue,
    mxfp8_dense_smallm_route_sm120,
    raw_flat_i32,
    sm120_smallm_rules_impl,
    zero_k_dense_bf16,
)
from .capabilities import (
    DenseBF16XCapable,
    DenseMXFP4BF16XCapable,
    DenseMXFP4Capable,
    DenseMXFP8Capable,
    DensePlannable,
    DenseQXCapable,
    DenseRMSNormCapable,
)
from .registry import (
    DENSE_DISPATCHER,
    DenseSM90,
    DenseSM100,
    DenseSM120,
    jit_compiler_sm90,
    mxfp8_dense_route_sm120,
    plan_dense,
)


def _check_mxfp8_scale_bounds(
    op: str,
    sm_major: int,
    M: int,
    N: int,
    K: int,
    sx_int32: Optional[torch.Tensor],
    sw_int32: torch.Tensor,
) -> None:
    """Validate contiguity/layout and minimum element counts for packed UE8M0 int32 scales."""
    kb = K // 128
    if sx_int32 is not None:
        raw_flat_i32(sx_int32)
        min_sx = (((M + 127) // 128) * 128 * kb) if sm_major == 10 else (((M + 3) & ~3) * kb)
        if int(sx_int32.numel()) < min_sx:
            raise ValueError(
                f"{op}: sx_int32 has {int(sx_int32.numel())} int32 words, below required minimum {min_sx} "
                f"for [M, K] = [{M}, {K}] on sm_{sm_major}0"
            )
    if not (sm_major == 10 and sw_int32.dim() == 1):
        raw_flat_i32(sw_int32)
    min_sw = N * kb
    if int(sw_int32.numel()) < min_sw:
        raise ValueError(
            f"{op}: sw_int32 has {int(sw_int32.numel())} int32 words, below required minimum {min_sw} "
            f"for [N, K] = [{N}, {K}]"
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
    """fish_scales_ops::linear_mxfp8_raw -- prequantized MXFP8 GEMM.

    Precondition (sm_100 / sm_103 and sm_120 / sm_121 PDL weight prefetch): the GEMM may start reading
    ``w_fp8`` / ``sw_int32`` before ``griddepcontrol.wait`` while the previous kernel on the stream is still
    finishing (TMA weight prefetch on sm_100 / sm_103; small-M weight prefetch on sm_120 / sm_121). The weights
    must therefore already be in place before the call -- quantized / prepared at load time
    (``fso.dense.prepare_weight``, ``quantize_1x32_fp8`` once, etc.). Do not quantize or otherwise write the
    weights and then immediately call this GEMM on the same stream with nothing in between: its weight reads
    could overlap the producer's last writes. Any copy this op makes itself (non-contiguous ``w_fp8``,
    non-canonical or 1-D strided ``sw_int32``) is handled automatically by disabling pre-wait PDL weight
    prefetch (``weights_ready=False`` on sm_100 / sm_103; no PDL on sm_120 / sm_121).
    """
    op = "fish_scales_ops::linear_mxfp8_raw"
    if not (x_fp8.is_cuda and w_fp8.is_cuda and sx_int32.is_cuda and sw_int32.is_cuda):
        raise RuntimeError("x/w/scales must be on CUDA")
    if x_fp8.dtype != torch.float8_e4m3fn or w_fp8.dtype != torch.float8_e4m3fn:
        raise RuntimeError("x_fp8 / w_fp8 must be float8_e4m3fn")
    if sx_int32.dtype != torch.int32 or sw_int32.dtype != torch.int32:
        raise RuntimeError("sx / sw must be int32 (packed UE8M0)")
    if x_fp8.dim() != 2 or w_fp8.dim() != 2:
        raise RuntimeError("x_fp8 / w_fp8 must be 2D")

    M, K = x_fp8.shape
    N, weight_k = w_fp8.shape
    if weight_k != K:
        raise RuntimeError("w.size(1) must match x.size(1)")
    if K % 128 != 0:
        raise RuntimeError("K must be a multiple of 128")
    if N % 128 != 0:
        raise RuntimeError("N must be a multiple of 128 (BlockScaled atom requires it)")

    dev = x_fp8.device
    backend = DenseBase.for_device(dev, op)
    # All four nonempty SM120 operands have the same alignment rule. Resolve
    # failures individually to preserve the offending tensor and error text.
    if (
        backend.sm_major != 12 or not (M and N and K)
        or (x_fp8.data_ptr() | w_fp8.data_ptr() | sx_int32.data_ptr() | sw_int32.data_ptr()) & 15
    ):
        require_tma_aligned(x_fp8, op, "x_fp8")
        require_tma_aligned(sx_int32, op, "sx_int32")
        if M > 0:
            if backend.sm_major != 10 or w_fp8.is_contiguous():
                require_tma_aligned(w_fp8, op, "w_fp8")
            if backend.sm_major != 10 or sw_int32.is_contiguous() or (sw_int32.dim() == 2 and sw_int32.t().is_contiguous()):
                require_tma_aligned(sw_int32, op, "sw_int32")

    has_bias, has_res, act_code = _validate_dense_epilogue(op, bias, residual, act, M, N, dev)
    if not isinstance(backend, DenseMXFP8Capable):
        raise backend._require_blackwell_error(op)
    if w_fp8.device != dev or sx_int32.device != dev or sw_int32.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")
    if hasattr(backend, "_require_residual_aligned16"):
        backend._require_residual_aligned16(op, residual, M, N)
    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    if K == 0:
        return zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
    if backend.sm_major == 12:
        # Validate scales once while preparing physical matrices for the SM120 host wrapper.
        return backend.linear_mxfp8_raw(
            x_fp8, w_fp8, sx_int32, sw_int32, bias, residual, has_bias, has_res, act_code,
            M, N, K, _strict_scales=True,
        )
    _check_mxfp8_scale_bounds(op, backend.sm_major, M, N, K, sx_int32, sw_int32)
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
    """fish_scales_ops::linear_mxfp8_bf16x -- bf16 activations x MXFP8 weights.

    Precondition (sm_120 / sm_121, small M): the GEMM may start reading ``w_fp8`` / ``sw_int32`` while the previous kernel
    on the stream is still finishing (PDL weight prefetch before griddepcontrol.wait). The weights must therefore
    already be in place before the call -- quantized / prepared at load time (``fso.dense.prepare_weight``,
    ``quantize_1x32_fp8`` once, ...). Do not quantize or otherwise write the weights and then immediately call this
    GEMM on the same stream with nothing in between: its weight reads could overlap the producer's last writes.
    A copy this op makes itself (non-contiguous weight, non-canonical scale view) is handled: that call runs without
    PDL.
    """
    op = "fish_scales_ops::linear_mxfp8_bf16x"
    if not (x.is_cuda and w_fp8.is_cuda and sw_int32.is_cuda):
        raise RuntimeError("linear_mxfp8_bf16x: x / w / sw must be on CUDA")
    backend = DenseBase.for_device(x.device, op)
    if not isinstance(backend, DenseBF16XCapable):
        raise RuntimeError(
            "linear_mxfp8_bf16x: the current device is not sm_120/sm_121 (it is the bf16-x entry of the sm_120 dense "
            "MXFP8 GEMM; other architectures quantize with quantize_1x32_packed and call linear_mxfp8_raw)"
        )
    if x.dtype != torch.bfloat16:
        raise RuntimeError(f"linear_mxfp8_bf16x: x must be bf16, got {x.dtype}")
    if w_fp8.dtype != torch.float8_e4m3fn:
        raise RuntimeError("linear_mxfp8_bf16x: w_fp8 must be float8_e4m3fn")
    if sw_int32.dtype != torch.int32:
        raise RuntimeError("linear_mxfp8_bf16x: sw must be int32 (packed UE8M0)")
    if x.dim() != 2 or w_fp8.dim() != 2:
        raise RuntimeError("linear_mxfp8_bf16x: x / w_fp8 must be 2D")
    if not x.is_contiguous():
        raise RuntimeError("linear_mxfp8_bf16x: x must be contiguous")

    M, K = int(x.shape[0]), int(x.shape[1])
    N = int(w_fp8.shape[0])
    if int(w_fp8.shape[1]) != K:
        raise RuntimeError("linear_mxfp8_bf16x: w.size(1) must match x.size(1)")
    if K % 128 != 0:
        raise RuntimeError("linear_mxfp8_bf16x: K must be a multiple of 128")
    if N % 128 != 0:
        raise RuntimeError("linear_mxfp8_bf16x: N must be a multiple of 128 (BlockScaled atom requires it)")

    require_bf16_vector_aligned(x, M, K, 8, op, "x")
    if M > 0:
        require_tma_aligned(w_fp8, op, "w_fp8")
        require_tma_aligned(sw_int32, op, "sw_int32")

    has_bias, has_res, act_code = _validate_dense_epilogue(op, bias, residual, act, M, N, x.device)
    dev = x.device
    if w_fp8.device != dev or sw_int32.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")
    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    if K == 0:
        return zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
    _check_mxfp8_scale_bounds(op, backend.sm_major, M, N, K, None, sw_int32)
    return backend.linear_mxfp8_bf16x(x, w_fp8, sw_int32, bias, residual, act)


def _check_norm_epilogue_args(op: str, M: int, N: int, dev, residual, norm_weight, out_bf16, out_xq, out_sx) -> None:
    """Metadata-only checks of the S1-D norm-epilogue tensors (residual updated in place, outputs written)."""
    def _need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(f"{op}: {msg}")

    _need(residual.dtype == torch.bfloat16 and residual.dim() == 2 and tuple(residual.shape) == (M, N)
          and residual.is_contiguous() and residual.device == dev, f"residual must be a contiguous bf16 [{M}, {N}] tensor on {dev}")
    _need(norm_weight.dtype == torch.bfloat16 and norm_weight.numel() == N and norm_weight.is_contiguous()
          and norm_weight.device == dev, f"norm_weight must be a contiguous bf16 [{N}] tensor on {dev}")
    _need(out_xq.element_size() == 1 and out_xq.numel() >= M * N and out_xq.is_contiguous() and out_xq.device == dev,
          f"out_xq must be a contiguous 1-byte tensor of >= {M * N} elements on {dev}")
    m_pad = (M + 3) & ~3
    _need(out_sx.dtype == torch.int32 and out_sx.numel() >= (N // 128) * m_pad and out_sx.is_contiguous()
          and out_sx.device == dev, f"out_sx must be a contiguous int32 tensor of >= {(N // 128) * m_pad} words on {dev}")
    if out_bf16 is not None:
        _need(out_bf16.dtype == torch.bfloat16 and tuple(out_bf16.shape) == (M, N) and out_bf16.is_contiguous()
              and out_bf16.device == dev, f"out_bf16 must be a contiguous bf16 [{M}, {N}] tensor on {dev}")
    for name, t in (("residual", residual), ("norm_weight", norm_weight), ("out_xq", out_xq), ("out_sx", out_sx),
                    ("out_bf16", out_bf16)):
        if t is not None and t.numel() > 0:
            _need(t.data_ptr() % 16 == 0, f"{name} must be 16-byte aligned")


def linear_mxfp8_rmsnorm_raw(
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
) -> bool:
    """S1-D internal entry (not a torch op, not public API; spec ~/fso-work/opt/specs/S1-fused-norm-epilogue.md):
    Y = x_fp8 W^T with keel's norm epilogue fused. Returns False and launches nothing when the norm route does not
    take the call (every architecture but sm_120 today; see select_dense_norm_route_sm120); then the caller runs
    linear_mxfp8_raw and its own RMSNorm. When it returns True, `residual` holds RN_bf16(RN_bf16(Y) + residual),
    out_xq / out_sx the 1x32 MXFP8 of the normalized row (and out_bf16 the normalized bf16 row when given)."""
    op = "fish_scales_ops linear_mxfp8_rmsnorm_raw"
    if x_fp8.dtype != torch.float8_e4m3fn or w_fp8.dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"{op}: x_fp8 / w_fp8 must be float8_e4m3fn")
    if sx_int32.dtype != torch.int32 or sw_int32.dtype != torch.int32:
        raise RuntimeError(f"{op}: sx / sw must be int32 (packed UE8M0)")
    if x_fp8.dim() != 2 or w_fp8.dim() != 2:
        raise RuntimeError(f"{op}: x_fp8 / w_fp8 must be 2D")
    M, K = int(x_fp8.shape[0]), int(x_fp8.shape[1])
    N = int(w_fp8.shape[0])
    if int(w_fp8.shape[1]) != K or K % 128 != 0 or N % 128 != 0:
        raise RuntimeError(f"{op}: invalid shapes x [{M}, {K}], w [{N}, {int(w_fp8.shape[1])}]")
    backend = DenseBase.for_device(x_fp8.device, op)
    if not isinstance(backend, DenseRMSNormCapable) or M == 0:
        return False
    dev = x_fp8.device
    require_tma_aligned(x_fp8, op, "x_fp8")
    require_tma_aligned(sx_int32, op, "sx_int32")
    require_tma_aligned(w_fp8, op, "w_fp8")
    require_tma_aligned(sw_int32, op, "sw_int32")
    _check_mxfp8_scale_bounds(op, backend.sm_major, M, N, K, sx_int32, sw_int32)
    _check_norm_epilogue_args(op, M, N, dev, residual, norm_weight, out_bf16, out_xq, out_sx)
    return backend.linear_mxfp8_rmsnorm(
        x_fp8, w_fp8, sx_int32, sw_int32, residual, norm_weight, eps, is_offset, out_bf16, out_xq, out_sx, M, N, K
    )


def linear_mxfp8_bf16x_rmsnorm(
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
) -> bool:
    """BF16-x form of linear_mxfp8_rmsnorm_raw (internal; follows linear_mxfp8_bf16x)."""
    op = "fish_scales_ops linear_mxfp8_bf16x_rmsnorm"
    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
        raise RuntimeError(f"{op}: x must be a contiguous 2D bf16 tensor")
    if w_fp8.dtype != torch.float8_e4m3fn or sw_int32.dtype != torch.int32 or w_fp8.dim() != 2:
        raise RuntimeError(f"{op}: w_fp8 must be 2D float8_e4m3fn and sw int32")
    M, K = int(x.shape[0]), int(x.shape[1])
    N = int(w_fp8.shape[0])
    if int(w_fp8.shape[1]) != K or K % 128 != 0 or N % 128 != 0:
        raise RuntimeError(f"{op}: invalid shapes x [{M}, {K}], w [{N}, {int(w_fp8.shape[1])}]")
    backend = DenseBase.for_device(x.device, op)
    if not isinstance(backend, DenseRMSNormCapable) or M == 0:
        return False
    require_bf16_vector_aligned(x, M, K, 8, op, "x")
    require_tma_aligned(w_fp8, op, "w_fp8")
    require_tma_aligned(sw_int32, op, "sw_int32")
    _check_mxfp8_scale_bounds(op, backend.sm_major, M, N, K, None, sw_int32)
    _check_norm_epilogue_args(op, M, N, x.device, residual, norm_weight, out_bf16, out_xq, out_sx)
    return backend.linear_mxfp8_bf16x_rmsnorm(
        x, w_fp8, sw_int32, residual, norm_weight, eps, is_offset, out_bf16, out_xq, out_sx
    )


def linear_mxfp8_quantized_raw(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx_int32: torch.Tensor,
    sw_int32: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    act: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """fish_scales_ops::linear_mxfp8_quantized_raw -- prequantized MXFP8 GEMM with quantized FP8 output.

    Precondition (sm_100 / sm_103 PDL weights-first prefetch): when ``K >= 512``, the kernel may start reading
    ``w_fp8`` / ``sw_int32`` via TMA before ``griddepcontrol.wait`` while the previous kernel on the stream is still
    finishing. Weights must already be in place before the call (prepared at load time); do not quantize or write
    weights and immediately call this op on the same stream. Any contiguous copy this op makes itself
    (non-contiguous ``w_fp8`` or 1-D strided ``sw_int32``) is handled automatically by launching with
    ``weights_ready=False``.
    """
    op = "fish_scales_ops::linear_mxfp8_quantized_raw"
    if not (x_fp8.is_cuda and w_fp8.is_cuda and sx_int32.is_cuda and sw_int32.is_cuda):
        raise RuntimeError(f"{op}: x/w/scales must be on CUDA")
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

    backend = DenseBase.for_device(x_fp8.device, op)
    require_tma_aligned(x_fp8, op, "x_fp8")
    require_tma_aligned(sx_int32, op, "sx_int32")
    if M > 0:
        if backend.sm_major != 10 or w_fp8.is_contiguous():
            require_tma_aligned(w_fp8, op, "w_fp8")
        if backend.sm_major != 10 or sw_int32.is_contiguous() or (sw_int32.dim() == 2 and sw_int32.t().is_contiguous()):
            require_tma_aligned(sw_int32, op, "sw_int32")

    has_bias, _, act_code = _validate_dense_epilogue(op, bias, None, act, M, N, x_fp8.device)
    if not isinstance(backend, DenseMXFP8Capable):
        raise backend._require_blackwell_error(op)
    dev = x_fp8.device
    if w_fp8.device != dev or sx_int32.device != dev or sw_int32.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")
    if M == 0 or N == 0:
        if backend.sm_major == 10:
            m_pad = ((M + 127) // 128) * 128
            return (
                torch.empty((M, N), dtype=torch.float8_e4m3fn, device=dev),
                torch.empty((m_pad * (N >> 7),), dtype=torch.int32, device=dev),
            )
        m_pad = (M + 3) & ~3
        return (
            torch.empty((M, N), dtype=torch.float8_e4m3fn, device=dev),
            torch.empty((N >> 7, m_pad), dtype=torch.int32, device=dev).t(),
        )
    if K == 0:
        y_bf16 = zero_k_dense_bf16(M, N, dev, bias, None, act_code)
        return quantize_1x32_packed(y_bf16, True)
    _check_mxfp8_scale_bounds(op, backend.sm_major, M, N, K, sx_int32, sw_int32)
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
    """fish_scales_ops::linear_fp8 -- block-scaled FP8 GEMM (1x128 / 128x128).

    Precondition (sm_100 / sm_103 with pre-packed int32 ``sw``): the GEMM may start reading ``w_fp8`` / ``sw`` via
    TMA before ``griddepcontrol.wait`` while the previous kernel on the stream is still finishing. Weights and
    pre-packed int32 scales must already be in place before the call (prepared at load time via
    ``quantize_128x128_fp8`` + ``repack_fp8_wgt_scales``); do not write them and immediately call this op on the
    same stream. FP32 ``sw`` repacks inside the op and runs with ``weights_ready=False``; any contiguous copy of
    non-contiguous ``w_fp8`` or 1-D strided int32 ``sw`` made by this op also runs with ``weights_ready=False``.
    """
    op = "fish_scales_ops::linear_fp8"
    if not (x_fp8.is_cuda and w_fp8.is_cuda):
        raise RuntimeError("x_fp8 / w_fp8 must be on CUDA")
    if x_fp8.dtype != torch.float8_e4m3fn or w_fp8.dtype != torch.float8_e4m3fn:
        raise RuntimeError("x_fp8 / w_fp8 must be fp8_e4m3")
    if not x_fp8.is_contiguous():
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
    if backend.sm_major != 10 and not w_fp8.is_contiguous():
        raise RuntimeError("x_fp8 / w_fp8 must be contiguous")
    require_tma_aligned(x_fp8, op, "x_fp8")
    if sx.dtype == torch.int32 or backend.sm_major == 9:
        require_tma_aligned(sx, op, "sx")
    if M > 0:
        if backend.sm_major != 10 or w_fp8.is_contiguous():
            require_tma_aligned(w_fp8, op, "w_fp8")
        if sw.dtype == torch.int32 and (
            backend.sm_major != 10 or sw.is_contiguous() or (sw.dim() == 2 and sw.t().is_contiguous())
        ):
            require_tma_aligned(sw, op, "sw")

    has_bias, has_res, act_code = _validate_dense_epilogue(op, bias, residual, act, M, N, x_fp8.device)
    dev = x_fp8.device

    if backend.sm_major == 9 and M > 0 and N > 0 and K == 0:
        if sx.dtype != torch.float32 or sw.dtype != torch.float32:
            return backend.linear_fp8(x_fp8, w_fp8, sx, sw, bias, residual, has_bias, has_res, act_code, M, N, K)
        if w_fp8.device != dev or sx.device != dev or sw.device != dev:
            raise RuntimeError(f"{op}: all tensors must be on {dev}")
        return zero_k_dense_bf16(M, N, dev, bias, residual, act_code)

    if M > 0 and N > 0 and K > 0:
        kb = K // 128
        n_blocks = (N + 127) // 128
        if backend.sm_major == 10:
            if sx.dtype == torch.float32:
                m_pad4 = (M + 3) & ~3
                if sx.dim() != 2 or int(sx.shape[0]) < m_pad4 or int(sx.shape[1]) != kb:
                    raise RuntimeError(f"sx must be 2D with shape >= [{m_pad4}, {kb}]; got {list(sx.shape)}")
            elif sx.dtype == torch.int32:
                raw_flat_i32(sx)
                min_sx = ((M + 127) // 128) * 128 * kb
                if int(sx.numel()) < min_sx:
                    raise ValueError(f"{op}: sx has {int(sx.numel())} words, below minimum {min_sx}")
            if sw.dtype == torch.float32:
                if sw.dim() != 2 or int(sw.shape[0]) < n_blocks or int(sw.shape[1]) != kb:
                    raise RuntimeError(f"sw must be 2D with shape >= [{n_blocks}, {kb}]; got {list(sw.shape)}")
            elif sw.dtype == torch.int32:
                if sw.dim() != 1:
                    raw_flat_i32(sw)
                min_sw = n_blocks * 128 * kb
                if int(sw.numel()) < min_sw:
                    raise ValueError(f"{op}: sw has {int(sw.numel())} words, below minimum {min_sw}")
        elif backend.sm_major == 12:
            kp = (kb + 3) // 4
            if sx.dtype == torch.float32 and sw.dtype == torch.float32:
                m_pad4 = (M + 3) & ~3
                if sx.dim() != 2 or int(sx.shape[0]) < m_pad4 or int(sx.shape[1]) != kb:
                    raise RuntimeError(f"sx must be 2D with shape >= [{m_pad4}, {kb}]; got {list(sx.shape)}")
                if sw.dim() != 2 or int(sw.shape[0]) < n_blocks or int(sw.shape[1]) != kb:
                    raise RuntimeError(f"sw must be 2D with shape >= [{n_blocks}, {kb}]; got {list(sw.shape)}")
            elif sx.dtype == torch.int32 and sw.dtype == torch.int32:
                raw_flat_i32(sx)
                raw_flat_i32(sw)
                min_sx = ((M + 3) & ~3) * kp
                min_sw = ((N + 3) & ~3) * kp
                if int(sx.numel()) < min_sx:
                    raise ValueError(f"{op}: sx has {int(sx.numel())} words, below minimum {min_sx}")
                if int(sw.numel()) < min_sw:
                    raise ValueError(f"{op}: sw has {int(sw.numel())} words, below minimum {min_sw}")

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
    backend = DenseBase.for_device(x_bf16.device, op)
    if backend.sm_major == 9 and x_bf16.dim() == 2 and int(x_bf16.shape[1]) == 0:
        M, N, _, _, _, act_code = backend._validate_linear_qx_operands(op, x_bf16, w_fp8, sw, bias, residual, act)
        dev = x_bf16.device
        if w_fp8.device != dev or sw.device != dev:
            raise RuntimeError(f"{op}: all tensors must be on {dev}")
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        return zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
    if not isinstance(backend, DenseQXCapable):
        if backend.sm_major == 10:
            raise RuntimeError(
                "linear_qx (runner path) is not available on sm_100/sm_103; use quantize_1x128_fp8_packed + "
                "linear_fp8 with UE8M0 weight scales (repack_fp8_wgt_scales) instead"
            )
        raise NotImplementedError(
            f"{op}: MXFP8/BSFP8 AOT dense kernels require sm_90 or sm_120/sm_121; "
            f"this device is {backend.ctx.arch_label}"
        )
    return backend.linear_qx(x_bf16, w_fp8, sw, bias, residual, act)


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
    "DENSE_DISPATCHER",
    "DenseBase",
    "DenseBF16XCapable",
    "DenseMXFP4BF16XCapable",
    "DenseMXFP4Capable",
    "DenseMXFP8Capable",
    "DensePlannable",
    "DenseQXCapable",
    "DenseRMSNormCapable",
    "plan_dense",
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
