"""Internal sm_90 (H200) dense SwiGLU entry points of fso V2 (not a torch op, not public API, not in __all__).

Spec: ~/fso-work/opt/specs/S2-h200-fused-swiglu.md (r3). keel's V2 backend (libkeel_fso.so, kernels/fso/v2/
fso_v2_sm90.cc) ports these calls; tools/fso_export/fso_v2_check.py --ops mlp_swiglu,silu_quant compares the two
launch by launch and bit by bit.

- gate_up_swiglu_quant(xq, sx, w, sw): (hq, hs) = 1x128 FP8 of RN_bf16(SiLU(gate) * up) of the gate_up projection
  x W^T, W = [gate rows; up rows] [2I, K] (BSFP8: fp32 128x128 weight scales sw, 1x128 activation scales sx).
  Routed (select_dense_swiglu_route) to the fused dual-box swap-AB kernel; otherwise linear_fp8 + the standalone
  silu_mul_quantize_1x128. Both give the same bits as keel's V2 path before S2 (V2 dense GEMM -> bf16 gu -> keel's
  sm_90 SiLU kernel): SiLU in the exp form at M < 32 and the tanh form at M >= 32, keel's 1x128 quantize.
- silu_mul_quantize_1x128(gu, silu_form=None): the standalone SiLU * up + 1x128 FP8 quantize of a bf16 gu [M, 2I].
- _gate_up_pair_debug / _gate_up_swiglu_debug: the fused kernel's bf16 gate | up ("pair" variant) and the fused kernel
  with a forced BLOCK_N / SiLU form / PDL trigger, for the bit tests.
hs (and sx of the standalone kernel) is an fp32 [align4(M), I/128] tensor with strides (1, align4(M)) over the
[I/128][align4(M)] scale buffer (M fastest, rows >= M zero): the view fso.dense.quantize_activation returns (activation
contract v1 of sm_90: hs[m, j] is the scale of row m, group j), so fso.dense.linear(hq, w, x_scale=hs) accepts it and
linear_fp8 reads it without a copy.
"""
from __future__ import annotations

from typing import Optional

import torch

from ._core.loader import get_tuning_table
from ._ops._align import require_tma_aligned
from ._ops.dense import linear_fp8
from ._ops.dense.base import DenseBase

__all__: list[str] = []


def _sm90_backend(t: torch.Tensor, op: str) -> DenseBase:
    backend = DenseBase.for_device(t.device, op)
    if backend.sm_major != 9:
        raise NotImplementedError(f"{op}: the dense SwiGLU entry points are sm_90 (H200) only; this device is "
                                  f"{backend.ctx.arch_label}")
    return backend


def _check_gate_up(op: str, xq: torch.Tensor, sx: torch.Tensor, w: torch.Tensor, sw: torch.Tensor):
    for name, t in (("xq", xq), ("sx", sx), ("w", w), ("sw", sw)):
        if not t.is_cuda:
            raise RuntimeError(f"{op}: {name} must be a CUDA tensor")
    if xq.dtype != torch.float8_e4m3fn or w.dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"{op}: xq / w must be float8_e4m3fn")
    if sx.dtype != torch.float32 or sw.dtype != torch.float32:
        raise RuntimeError(f"{op}: sx / sw must be float32 (sm_90 BSFP8 scales)")
    if xq.dim() != 2 or w.dim() != 2 or not xq.is_contiguous() or not w.is_contiguous():
        raise RuntimeError(f"{op}: xq [M, K] and w [2I, K] must be contiguous 2D tensors")
    M, K = int(xq.shape[0]), int(xq.shape[1])
    N = int(w.shape[0])
    if int(w.shape[1]) != K or K % 128 != 0 or N % 256 != 0:
        raise RuntimeError(f"{op}: shapes xq [{M}, {K}], w [{N}, {int(w.shape[1])}]: need w [2I, K] with I and K "
                           "multiples of 128")
    I = N // 2
    m_pad = (M + 3) & ~3
    kb = K // 128
    if sw.dim() != 2 or tuple(sw.shape) != (N // 128, kb):
        raise RuntimeError(f"{op}: sw must have shape [{N // 128}, {kb}]; got {list(sw.shape)}")
    if sx.dim() != 2 or tuple(sx.shape) != (m_pad, kb):
        raise RuntimeError(f"{op}: sx must have shape [{m_pad}, {kb}]; got {list(sx.shape)}")
    if xq.device != w.device or sx.device != xq.device or sw.device != xq.device:
        raise RuntimeError(f"{op}: all tensors must be on {xq.device}")
    for name, t in (("xq", xq), ("sx", sx), ("w", w), ("sw", sw)):
        require_tma_aligned(t, op, name)
    return M, I, K


def _empty_outputs(M: int, I: int, dev) -> tuple[torch.Tensor, torch.Tensor]:
    m_pad = (M + 3) & ~3
    return (torch.empty((M, I), dtype=torch.float8_e4m3fn, device=dev),
            torch.empty((I // 128 * m_pad,), dtype=torch.float32, device=dev).view(I // 128, m_pad).t())


def gate_up_swiglu_quant(
    xq: torch.Tensor,
    sx: torch.Tensor,
    w: torch.Tensor,
    sw: torch.Tensor,
    *,
    weights_static: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(hq [M, I] e4m3, hs [align4(M), I/128] fp32, M-fastest view) of SiLU(x W_gate^T) * (x W_up^T), x = (xq, sx)
    pre-quantized.

    weights_static is accepted for the spec's interface; this build never reads weights before the PDL wait, so it
    changes nothing."""
    del weights_static
    from ._ops.dense import sm90 as _sm90

    op = "fish_scales_ops _dense_swiglu.gate_up_swiglu_quant"
    backend = _sm90_backend(xq, op)
    M, I, K = _check_gate_up(op, xq, sx, w, sw)
    if M == 0:
        return _empty_outputs(M, I, xq.device)
    fused, block_n, silu_form = _sm90.select_dense_swiglu_route(
        backend.ctx.sm_count, M, I, K, get_tuning_table(9)["families"]["dense_bsfp8"]
    )
    if fused:
        return _sm90.launch_sm90_dense_swiglu(
            xq, sx, w, sw, M, I, K, backend.ctx, block_n, silu_form, _sm90.swiglu_trigger_mode()
        )
    gu = linear_fp8(xq, w, sx, sw)
    return _sm90.launch_sm90_silu_mul_quantize_1x128(gu, M, I, silu_form, backend.ctx)


def silu_mul_quantize_1x128(gu: torch.Tensor, silu_form: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(xq [M, I] e4m3, sx [align4(M), I/128] fp32) = 1x128 FP8 of RN_bf16(SiLU(gate) * up), gu = gate | up [M, 2I]
    bf16; silu_form None = keel's form for this M (0 = exp form at M < 32, 1 = tanh form at M >= 32)."""
    from ._ops.dense import sm90 as _sm90

    op = "fish_scales_ops _dense_swiglu.silu_mul_quantize_1x128"
    if not (gu.is_cuda and gu.dtype == torch.bfloat16 and gu.dim() == 2 and gu.is_contiguous()):
        raise RuntimeError(f"{op}: gu must be a contiguous 2D CUDA bf16 tensor [M, 2I]")
    backend = _sm90_backend(gu, op)
    M, N = int(gu.shape[0]), int(gu.shape[1])
    if N % 256 != 0:
        raise RuntimeError(f"{op}: gu [M, 2I] needs I a multiple of 128; got 2I = {N}")
    I = N // 2
    if silu_form is None:
        silu_form = _sm90.silu_form_for_m(M)
    if silu_form not in (0, 1):
        raise ValueError(f"{op}: silu_form must be 0 (exp form) or 1 (tanh form); got {silu_form}")
    if M == 0:
        return _empty_outputs(M, I, gu.device)
    if gu.data_ptr() % 16 != 0:
        raise ValueError(f"{op}: gu must be 16-byte aligned")
    return _sm90.launch_sm90_silu_mul_quantize_1x128(gu, M, I, int(silu_form), backend.ctx)


def _gate_up_pair_debug(xq: torch.Tensor, sx: torch.Tensor, w: torch.Tensor, sw: torch.Tensor,
                        block_n: Optional[int] = None) -> torch.Tensor:
    """Debug: the fused kernel's mainloop with the bf16 "pair" epilogue (dense_bsfp8_gemm_swapab_pair_128x{16,32}):
    gate | up [M, 2I] bf16, bit-identical to linear_fp8(xq, w, sx, sw) by design (spec invariant 1)."""
    from ._ops.dense import sm90 as _sm90

    op = "fish_scales_ops _dense_swiglu._gate_up_pair_debug"
    backend = _sm90_backend(xq, op)
    M, I, K = _check_gate_up(op, xq, sx, w, sw)
    if block_n is None:
        block_n = 16 if M <= 16 else 32
    if block_n not in (16, 32):
        raise ValueError(f"{op}: block_n must be 16 or 32")
    if M == 0:
        return torch.empty((0, 2 * I), dtype=torch.bfloat16, device=xq.device)
    return _sm90.launch_sm90_dense_swiglu(xq, sx, w, sw, M, I, K, backend.ctx, block_n, 0, 0, fused=False)


def _gate_up_swiglu_debug(xq: torch.Tensor, sx: torch.Tensor, w: torch.Tensor, sw: torch.Tensor, block_n: int,
                          silu_form: int, trigger: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Debug: the fused kernel (dense_bsfp8_gemm_swapab_swiglu_128x{16,32}) with a forced BLOCK_N, SiLU form and PDL
    trigger (0 never, 1 after the wait, 2 after the last TMA load; + 4 = W prefetch before the producer's wait),
    whatever the route would pick."""
    from ._ops.dense import sm90 as _sm90

    op = "fish_scales_ops _dense_swiglu._gate_up_swiglu_debug"
    backend = _sm90_backend(xq, op)
    M, I, K = _check_gate_up(op, xq, sx, w, sw)
    if block_n not in (16, 32) or silu_form not in (0, 1) or trigger not in (0, 1, 2, 4, 5, 6):
        raise ValueError(f"{op}: block_n in (16, 32), silu_form in (0, 1), trigger in (0, 1, 2) [+ 4 = W prefetch]")
    if M == 0:
        return _empty_outputs(M, I, xq.device)
    return _sm90.launch_sm90_dense_swiglu(xq, sx, w, sw, M, I, K, backend.ctx, block_n, silu_form, trigger)
