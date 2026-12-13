"""``fish_scales_ops.dense`` — one dense linear surface for every architecture.

Public signatures and activation contract v1 match fish-scales-ops 0.3.0.
"""
import dataclasses
import math
import os
import warnings

import torch

from .._core.device_ctx import current_device_ctx, get_device_ctx
from .._env import env_flag
from .._ops.dense import DenseBase, DenseMXFP4Capable, DenseMXFP4BF16XCapable
from ..gemm import _epilogue
from ..gemm.fp8 import _sm90_act_scale, linear_fp8, quantize_128x128_fp8
from ..gemm.mxfp8 import (
    _quantize_mxfp4_1x32,
    _sm_count,
    _ue8m0_scale_handle,
    linear_mxfp8,
    quantize_1x32_fp8,
)
from ..moe import _arch_label, _arch_major, _build_line, _sm90_jit_compiler_line


def _dev_ctx(t=None):
    if isinstance(t, torch.Tensor) and t.is_cuda:
        return get_device_ctx(t.device)
    return current_device_ctx()

__all__ = [
    "FORMATS",
    "ACTIVATIONS",
    "DenseWeight",
    "prepare_weight",
    "linear",
    "linear_quantized",
    "quantize_activation",
    "activation_contract",
    "include_dir",
    "supported",
    "describe",
]

ACTIVATIONS = _epilogue.ACTIVATIONS

_BATCH_INVARIANT_SEEN = False


def _batch_invariant_note(major: int) -> None:
    global _BATCH_INVARIANT_SEEN
    if _BATCH_INVARIANT_SEEN:
        return
    _BATCH_INVARIANT_SEEN = True
    if major != 9 and env_flag("FSO_BATCH_INVARIANT"):
        warnings.warn(
            "fish_scales_ops: FSO_BATCH_INVARIANT=1 makes the dense GEMM batch-invariant on sm_90 only in "
            "this release; on this architecture it has no effect (docs/api/dense.md, \"Determinism and "
            "batch invariance\")",
            RuntimeWarning,
            stacklevel=3,
        )


_CONTRACT_VERSION = 1
FORMATS = ("bsfp8", "mxfp8", "mxfp4")
_SERVED = {"bsfp8": (9, 10, 12), "mxfp8": (10, 12), "mxfp4": (10, 12)}
_UNSERVED = (
    "bf16", "bfloat16", "fp16", "float16", "fp32", "float32",
    "fp8", "int8", "w8a8", "int4", "w4a16", "w4a8", "nvfp4",
)
_CONVERT_BUDGET_BYTES = 256 * 1024 * 1024


def supported(format, arch=None) -> bool:
    if not isinstance(format, str):
        return False
    majors = _SERVED.get(format.strip().lower())
    if majors is None:
        return False
    major = current_device_ctx().sm_major if arch is None else _arch_major(arch)
    return major in majors


def describe() -> str:
    ctx = current_device_ctx()
    arch = ctx.arch
    major = arch // 10
    name = f" ({ctx.name})" if arch > 0 and ctx.name else ""
    families = (
        (9, "sm_90 (H200)"),
        (10, "sm_100/sm_103 (B200, B300)"),
        (12, "sm_120/sm_121 (RTX 5090, RTX PRO 6000)"),
    )
    rows = {
        "bsfp8": {
            9: "served: the block-FP8 weight is kept as it is (a bf16 weight is quantized with "
               "quantize_128x128_fp8); every call runs linear_qx, which quantizes the activation "
               "to 1x128 inside the GEMM op",
            10: "served: dequantized block by block at load time and requantized to MXFP8 1x32 (a bf16 "
                "weight is quantized to MXFP8 directly); every call runs the 1x32 activation quantize "
                "and the MXFP8 router",
            12: "served: dequantized block by block at load time and requantized to MXFP8 1x32 (a bf16 "
                "weight is quantized to MXFP8 directly); a call runs the MXFP8 routes of format 'mxfp8' below",
        },
        "mxfp8": {
            9: "not served: sm_90 has no MXFP8 hardware; serve a block-FP8 checkpoint or a bf16 "
               "weight with format 'bsfp8' instead",
            10: "served: a bf16 weight is quantized to MXFP8 1x32 at load time and an MXFP8 checkpoint "
                "keeps its bytes, uint8 UE8M0 scales packed into the atom layout; every call runs the "
                "1x32 activation quantize and the MXFP8 router",
            12: "served: a bf16 weight is quantized to MXFP8 1x32 at load time and an MXFP8 checkpoint "
                "keeps its bytes, its scale packed or restored to the N-fastest layout the GEMM reads; "
                "in the decode band (M <= 64) the small-M route sm120.smallm serves the shapes its "
                "rules pick (one launch for a bf16 x, the activation quantized inside the kernel; the "
                "2b call likewise), every other call runs the 1x32 activation quantize and the "
                "CuTe-DSL AOT MXFP8 kernel",
        },
        "mxfp4": {
            9: "not served: sm_90 has no native MXFP4A8 hardware; serve a block-FP8 checkpoint or "
               "bf16 weight with format 'bsfp8' instead",
            10: "served: packed uint8 MXFP4 checkpoints (compressed-tensors mxfp4-pack-quantized) "
                "keep their exact nibbles and uint8 UE8M0 scales (repacked to SM100 128x4 atoms), "
                "and bf16 weights are RTN-quantized to MXFP4 at load time; every call runs native "
                "tcgen05 MXFP8xMXFP4 Swap-AB / Split-K / Peak kernels (N % 128 != 0 supported)",
            12: "served: packed uint8 MXFP4 checkpoints (compressed-tensors mxfp4-pack-quantized) "
                "keep their exact nibbles and uint8 UE8M0 scales (packed to N-fastest int32), "
                "and bf16 weights are RTN-quantized to MXFP4 at load time; the small-M route and "
                "CuTe-DSL TMA kernels use native mixed QMMA.SF.16832 (N % 128 != 0 supported)",
        },
    }
    heads = {
        "bsfp8": "format 'bsfp8': a float8_e4m3fn weight with fp32 128x128 block scales, or a bf16 "
                 "weight quantized at load time",
        "mxfp8": "format 'mxfp8': a bf16 weight quantized to MXFP8 1x32 at load time, or a "
                 "float8_e4m3fn weight with uint8 UE8M0 scales [N, K/32] as an MXFP8 checkpoint "
                 "stores them, or with the int32 MXFP8 scales of quantize_1x32_fp8 on this architecture",
        "mxfp4": "format 'mxfp4': packed uint8 E2M1 weight [N, K/2] with uint8 UE8M0 scales [N, K/32] "
                 "(compressed-tensors mxfp4-pack-quantized) or a bf16 weight RTN-quantized at load time, "
                 "served as native MXFP4A8 on Blackwell. K must be a multiple of 128; linear_quantized "
                 "also requires N to be a multiple of 128",
    }
    lines = [
        f"fish_scales_ops.dense: one dense linear for every architecture; this device is {_arch_label(arch)}{name}.",
        _build_line(),
    ]
    for fmt in FORMATS:
        lines.append(heads[fmt])
        for fam, label in families:
            mark = "   <- this device" if fam == major else ""
            lines.append(f"  {label:40s} {rows[fmt][fam]}{mark}")
    lines.append(
        "Any other format (a bf16-precision GEMM, int8, nvfp4, ...) is served on no architecture: "
        "prepare_weight raises and nothing falls back."
    )
    if major not in (9, 10, 12):
        lines.append(f"This device ({_arch_label(arch)}) serves no format.")
    lines.append(
        "linear(): x is bf16 [..., K], quantized inside the op, or the float8_e4m3fn [M, K] of "
        "quantize_activation with its x_scale (activation contract v1, no quantize inside); the result "
        "is bf16 [..., N]. The epilogue arguments bias / residual / activation and linear_quantized are "
        "validated and passed to the architecture's GEMM."
    )
    if major == 9:
        lines.append(_sm90_jit_compiler_line())
    return "\n".join(lines)


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class DenseWeight:
    kind: str
    format: str
    arch: int
    in_features: int
    out_features: int
    weight: torch.Tensor
    scale: torch.Tensor

    def __repr__(self) -> str:
        return (
            f"DenseWeight(kind={self.kind!r}, format={self.format!r}, arch=sm_{self.arch}, "
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"weight={tuple(self.weight.shape)} {self.weight.dtype}, "
            f"scale={tuple(self.scale.shape)} {self.scale.dtype} stride={tuple(self.scale.stride())})"
        )


def _format_error(format, where: str, major: int | None = None) -> Exception:
    maj = current_device_ctx().sm_major if major is None else major
    served_here = [f for f in FORMATS if maj in _SERVED[f]]
    here = (
        f"this device ({where}) serves {', '.join(repr(f) for f in served_here)}"
        if served_here
        else f"this device ({where}) serves no format"
    )
    if isinstance(format, str) and format.strip().lower() in _UNSERVED:
        return NotImplementedError(
            f"fso.dense.prepare_weight: format {format!r} is not served by fish_scales_ops on any "
            f"architecture, and {here}. A bf16 weight is quantized at load time with format='bsfp8' "
            f"or, on sm_100/sm_103 and sm_120/sm_121, format='mxfp8'; a block-FP8 checkpoint is "
            f"format='bsfp8' and an MXFP8 checkpoint (float8_e4m3fn with uint8 UE8M0 scales) "
            f"format='mxfp8'. Otherwise serve this weight with another GEMM."
        )
    return ValueError(
        f"fso.dense.prepare_weight: unknown format {format!r} on {where}; the formats are 'bsfp8' "
        f"(a float8_e4m3fn weight with fp32 128x128 block scales, or a bf16 weight), 'mxfp8' (a "
        f"bf16 weight, or a float8_e4m3fn weight with uint8 UE8M0 scales or the MXFP8 scales of "
        f"quantize_1x32_fp8), and 'mxfp4' (packed uint8 E2M1 weight with uint8 UE8M0 scales or a "
        f"bf16 weight on sm_100/sm_103 and sm_120/sm_121), and {here}."
    )


def _arch_error(fmt: str, arch: int) -> NotImplementedError:
    where = _arch_label(arch)
    if fmt == "mxfp8" and arch // 10 == 9:
        return NotImplementedError(
            f"fso.dense.prepare_weight: format 'mxfp8' needs MXFP8 hardware (sm_100/sm_103 or "
            f"sm_120/sm_121) and this device is {where}, which has none. On sm_90 serve a block-FP8 "
            f"checkpoint, or a bf16 weight, with format='bsfp8'."
        )
    if fmt == "mxfp4":
        return NotImplementedError(
            f"fso.dense.prepare_weight: format 'mxfp4' is served on sm_100/sm_103 (B200/B300) "
            f"and sm_120/sm_121 (RTX 5090/RTX PRO 6000) and this device is {where}. Serve this "
            f"weight with format='bsfp8' (on sm_90) or another GEMM here."
        )
    return NotImplementedError(
        f"fso.dense.prepare_weight: fish_scales_ops has no dense GEMM for {where}; format 'bsfp8' "
        f"is served on sm_90, sm_100/sm_103 and sm_120/sm_121, and formats 'mxfp8' / 'mxfp4' on "
        f"sm_100/sm_103 and sm_120/sm_121. Serve this weight with another GEMM here."
    )


def _aligned_storage(t: torch.Tensor, align: int = 16) -> torch.Tensor:
    if t.numel() == 0 or t.data_ptr() % align == 0:
        return t
    out = torch.empty_strided(tuple(t.shape), tuple(t.stride()), dtype=t.dtype, device=t.device)
    out.copy_(t)
    return out


def _block_scale(scale, n: int, k: int, device, ctx: str) -> torch.Tensor:
    want = ((n + 127) // 128, k // 128)
    if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32 or tuple(scale.shape) != want:
        got = f"{scale.dtype} {list(scale.shape)}" if isinstance(scale, torch.Tensor) else type(scale).__name__
        raise ValueError(
            f"{ctx}: scale must be fp32 {list(want)}, one scale per 128x128 block of the [N, K] = "
            f"[{n}, {k}] weight (value = fp8 * scale), got {got}"
        )
    if scale.device != device:
        raise ValueError(
            f"{ctx}: scale is on {scale.device} and the weight on {device}; both must be on the serving device"
        )
    return scale.detach().contiguous()


def _mxfp8_scale(scale, n: int, k: int, device, major: int, ctx: str) -> torch.Tensor:
    kb = k // 128
    if not isinstance(scale, torch.Tensor):
        raise ValueError(
            f"{ctx}: scale must be the checkpoint's uint8 UE8M0 scale [N, K/32] = [{n}, {k // 32}] "
            f"or the int32 tensor fso.compat.quantize_1x32_fp8 returns for the weight on this architecture, "
            f"got {type(scale).__name__}"
        )
    if scale.dtype != torch.int32:
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        hint = (
            "; a float8_e8m0fnu tensor holds the same bytes, pass scale.view(torch.uint8)"
            if e8m0 is not None and scale.dtype == e8m0
            else ""
        )
        raise ValueError(
            f"{ctx}: the MXFP8 scale must be the checkpoint's uint8 UE8M0 scale [N, K/32] = "
            f"[{n}, {k // 32}] (one byte per 32 elements along K, row-major, byte b = 2^(b - 127)) "
            f"or the int32 tensor fso.compat.quantize_1x32_fp8 returns for the weight on this "
            f"architecture (four UE8M0 bytes per word), got {scale.dtype}{hint}"
        )
    if scale.device != device:
        raise ValueError(
            f"{ctx}: scale is on {scale.device} and the weight on {device}; both must be on the serving device"
        )
    s = scale.detach()
    if major == 12:
        if tuple(s.shape) != (n, kb):
            raise ValueError(
                f"{ctx}: on sm_120/sm_121 the MXFP8 scale of an [N, K] = [{n}, {k}] weight is int32 "
                f"[N, K/128] = [{n}, {kb}], got {list(s.shape)}; a scale produced on another "
                f"architecture is not valid here"
            )
        if kb == 1:
            return s.contiguous()
        if s.stride() == (1, n):
            return s
        if s.stride() == (kb, 1):
            return s.t().contiguous().t()
        raise ValueError(
            f"{ctx}: the MXFP8 scale has strides {tuple(s.stride())}; it must be the N-fastest tensor "
            f"quantize_1x32_fp8 returns (strides (1, {n})) or its .contiguous() copy (strides ({kb}, 1)). "
            f"Any other view (a transpose, a slice) does not describe the scale bytes the GEMM reads"
        )
    want = n * kb
    if s.dim() != 1 or s.numel() != want:
        raise ValueError(
            f"{ctx}: on sm_100/sm_103 the MXFP8 scale of an [N, K] = [{n}, {k}] weight is a 1-D int32 "
            f"tensor of N * K/128 = {want} words in the CUTLASS block-scaled atom layout, got shape "
            f"{list(s.shape)}; a scale produced on another architecture is not valid here"
        )
    if s.stride() != (1,):
        raise ValueError(
            f"{ctx}: the MXFP8 scale has stride {tuple(s.stride())}; it must be the contiguous 1-D tensor "
            f"quantize_1x32_fp8 returns"
        )
    return s


def _ue8m0_scale(scale: torch.Tensor, n: int, k: int, device, major: int, ctx: str) -> torch.Tensor:
    want = (n, k // 32)
    if tuple(scale.shape) != want:
        raise ValueError(
            f"{ctx}: the uint8 UE8M0 scale of an [N, K] = [{n}, {k}] weight is [N, K/32] = "
            f"{list(want)} (one byte per 32 elements along K, row-major, byte b = 2^(b - 127)), "
            f"got uint8 {list(scale.shape)}"
        )
    if scale.device != device:
        raise ValueError(
            f"{ctx}: scale is on {scale.device} and the weight on {device}; both must be on the serving device"
        )
    packed = _ue8m0_scale_handle(scale.detach().unsqueeze(0))[0]
    if major != 12:
        return packed
    out = torch.empty_strided((n, k // 128), (1, n), dtype=torch.int32, device=packed.device)
    out.copy_(packed.t())
    return out


def _dequantize_block_fp8(wq: torch.Tensor, scale: torch.Tensor, r0: int, r1: int) -> torch.Tensor:
    rows, k = r1 - r0, int(wq.shape[1])
    w = wq[r0:r1].to(torch.float32)
    w.view(rows // 128, 128, k // 128, 128).mul_(scale[r0 // 128 : r1 // 128].view(rows // 128, 1, k // 128, 1))
    return w.to(torch.bfloat16)


def _requantize_block_fp8(wq: torch.Tensor, scale: torch.Tensor, major: int):
    n, k = int(wq.shape[0]), int(wq.shape[1])
    kb = k // 128
    rows = max(128, (_CONVERT_BUDGET_BYTES // (k * 4)) // 128 * 128)
    if rows >= n:
        return quantize_1x32_fp8(_dequantize_block_fp8(wq, scale, 0, n))
    q_out = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=wq.device)
    if major == 12:
        s_out = torch.empty_strided((n, kb), (1, n), dtype=torch.int32, device=wq.device)
    else:
        s_out = torch.empty((n * kb,), dtype=torch.int32, device=wq.device)
    for r0 in range(0, n, rows):
        r1 = min(r0 + rows, n)
        q, s = quantize_1x32_fp8(_dequantize_block_fp8(wq, scale, r0, r1))
        q_out[r0:r1].copy_(q)
        if major == 12:
            s_out[r0:r1].copy_(s)
        else:
            s_out[r0 * kb : r1 * kb].copy_(s)
        del q, s
    return q_out, s_out


def _complete_handle(dw: DenseWeight) -> DenseWeight:
    if dw.arch // 10 == 10:
        torch.zeros(1, dtype=torch.int32, device=dw.weight.device)
    return dw


def _prepare_mxfp4_weight(w: torch.Tensor, scale, arch: int, ctx: str) -> DenseWeight:
    """Validate and prepare a dense MXFP4 weight (packed uint8 checkpoint or bf16 RTN) on sm_100/sm_103/sm_120."""
    major = arch // 10
    fp4_x2 = getattr(torch, "float4_e2m1fn_x2", None)
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    wd = w.detach()
    if w.dtype == torch.uint8:
        n, k_half = int(w.shape[0]), int(w.shape[1])
        k = k_half * 2
        if n < 1 or k < 1:
            raise ValueError(f"{ctx}: w is empty, shape {tuple(w.shape)}")
        if k % 128 != 0:
            raise ValueError(
                f"{ctx}: packed weight shape {tuple(w.shape)} implies in_features K = {k}, which is not "
                f"a multiple of 128 (required by Blackwell 1x32 block-scaled GEMMs)"
            )
        want_s = (n, k // 32)
        need = f"uint8 {list(want_s)}, one UE8M0 byte per 32 elements along K (b in [0, 254], 2^(b - 127))"
        if scale is None:
            raise ValueError(f"{ctx}: packed uint8 weight requires its scale ({need})")
        if not isinstance(scale, torch.Tensor):
            raise ValueError(f"{ctx}: scale must be a tensor, {need}; got {type(scale).__name__}")
        if scale.dtype != torch.uint8 or tuple(scale.shape) != want_s:
            hint = "; pass scale.view(torch.uint8)" if (e8m0 is not None and scale.dtype == e8m0) else ""
            raise ValueError(f"{ctx}: scale must be {need}; got {scale.dtype} {list(scale.shape)}{hint}")
        if scale.device != w.device:
            raise ValueError(
                f"{ctx}: scale is on {scale.device} and the weight on {w.device}; both must be on the serving device"
            )
        if bool((scale == 255).any().item()):
            raise ValueError(f"{ctx}: scale contains UE8M0 NaN byte 255; every scale byte must be in [0, 254]")
        w_u8 = wd.contiguous()
        sf_u8 = scale.detach()
    elif w.dtype == torch.bfloat16:
        if scale is not None:
            raise ValueError(
                f"{ctx}: a bf16 weight is RTN-quantized here and takes no scale; pass scale only with a "
                f"packed uint8 [N, K/2] MXFP4 checkpoint weight"
            )
        n, k = int(w.shape[0]), int(w.shape[1])
        if n < 1 or k < 1:
            raise ValueError(f"{ctx}: w is empty, shape {tuple(w.shape)}")
        if k % 128 != 0:
            raise ValueError(
                f"{ctx}: in_features K = {k} is not a multiple of 128, which every "
                f"block-scaled GEMM here requires (one scale per 128 elements along K)"
            )
        w_u8, sf_u8 = _quantize_mxfp4_1x32(wd, budget_bytes=_CONVERT_BUDGET_BYTES)
    else:
        hint = "; pass w.view(torch.uint8)" if (fp4_x2 is not None and w.dtype == fp4_x2) else ""
        raise ValueError(
            f"{ctx}: w must be packed uint8 [N, K/2] (compressed-tensors mxfp4-pack-quantized, with uint8 "
            f"UE8M0 scale [N, K/32]) or bf16 [N, K] (quantized here), got {w.dtype}{hint}"
        )

    # Only odd tails that violate the 16-row TMA/epilogue constraint need physical
    # padding. In particular N=12352 keeps its original packed weight allocation.
    if n % 16:
        pad = _align(n, 128) - n
        w_u8 = torch.nn.functional.pad(w_u8, (0, 0, 0, pad))
        if major == 12:
            sf_u8 = torch.nn.functional.pad(sf_u8, (0, 0, 0, pad))
    # SM100 atom packing pads the scale rows independently, even for N % 16 == 0.
    sq = _ue8m0_scale(sf_u8, int(sf_u8.shape[0]), k, w.device, major, ctx)
    return _complete_handle(DenseWeight(
        "mxfp4", "mxfp4", arch, k, n, _aligned_storage(w_u8), _aligned_storage(sq, 32 if major == 10 else 16)
    ))


def prepare_weight(w, *, format, scale=None) -> DenseWeight:
    dev_ctx = _dev_ctx(w)
    arch = dev_ctx.arch
    major = dev_ctx.sm_major
    where = _arch_label(arch)
    if not isinstance(format, str) or format.strip().lower() not in FORMATS:
        raise _format_error(format, where, major=major)
    fmt = format.strip().lower()
    if major not in _SERVED[fmt]:
        raise _arch_error(fmt, arch)
    ctx = f"fso.dense.prepare_weight (format {fmt!r}, {where})"
    if not isinstance(w, torch.Tensor):
        raise ValueError(f"{ctx}: w must be a tensor, got {type(w).__name__}")
    if w.dim() != 2:
        raise ValueError(f"{ctx}: w must be 2-D [N, K] (out_features, in_features), got shape {tuple(w.shape)}")
    if not w.is_cuda:
        raise ValueError(f"{ctx}: w must be on the CUDA device that will serve it, got {w.device}")
    if fmt == "mxfp4":
        return _prepare_mxfp4_weight(w, scale, arch, ctx)
    n, k = int(w.shape[0]), int(w.shape[1])
    if n < 1 or k < 1:
        raise ValueError(f"{ctx}: w is empty, shape {tuple(w.shape)}")
    if k % 128 != 0:
        raise ValueError(
            f"{ctx}: in_features K = {k} is not a multiple of 128, which every "
            f"block-scaled GEMM here requires (one scale per 128 elements along K)"
        )
    kind = "bsfp8" if major == 9 else "mxfp8"
    if kind == "mxfp8" and n % 128 != 0:
        raise ValueError(
            f"{ctx}: out_features N = {n} is not a multiple of 128, which the MXFP8 "
            f"GEMMs of sm_100/sm_103 and sm_120/sm_121 require"
        )
    if w.dtype not in (torch.float8_e4m3fn, torch.bfloat16):
        raise ValueError(
            f"{ctx}: w must be float8_e4m3fn (with its scale) or bf16 (quantized here), got {w.dtype}"
        )
    is_fp8 = w.dtype == torch.float8_e4m3fn
    if is_fp8 and scale is None:
        need = (
            "fp32 128x128 block scales [ceil(N/128), K/128]"
            if fmt == "bsfp8"
            else f"the checkpoint's uint8 UE8M0 scale [N, K/32] = [{n}, {k // 32}] or the int32 "
                 f"MXFP8 scale quantize_1x32_fp8 returns for it"
        )
        raise ValueError(
            f"{ctx}: a float8_e4m3fn weight needs its scale, {need}; a bf16 weight is quantized here and takes none"
        )
    if not is_fp8 and scale is not None:
        takes = (
            "fp32 128x128 block scales [ceil(N/128), K/128]"
            if fmt == "bsfp8"
            else f"its uint8 UE8M0 scale [N, K/32] = [{n}, {k // 32}] or the int32 scale of quantize_1x32_fp8"
        )
        raise ValueError(
            f"{ctx}: a bf16 weight is quantized here and takes no scale; pass scale "
            f"only with a float8_e4m3fn weight, which takes {takes}"
        )
    wd = w.detach()

    if fmt == "bsfp8":
        if is_fp8:
            s = _block_scale(scale, n, k, w.device, ctx)
            if kind == "bsfp8":
                return DenseWeight("bsfp8", fmt, arch, k, n, _aligned_storage(wd.contiguous()), _aligned_storage(s))
            q, sq = _requantize_block_fp8(wd.contiguous(), s, major)
        elif kind == "bsfp8":
            q, sq = quantize_128x128_fp8(wd)
            return DenseWeight("bsfp8", fmt, arch, k, n, q, sq)
        else:
            q, sq = quantize_1x32_fp8(wd)
        return _complete_handle(DenseWeight("mxfp8", fmt, arch, k, n, q, sq))

    if is_fp8:
        if isinstance(scale, torch.Tensor) and scale.dtype == torch.uint8:
            sq = _ue8m0_scale(scale, n, k, w.device, major, ctx)
        else:
            sq = _mxfp8_scale(scale, n, k, w.device, major, ctx)
        return _complete_handle(
            DenseWeight(
                "mxfp8", fmt, arch, k, n,
                _aligned_storage(wd.contiguous()),
                _aligned_storage(sq, 32 if major == 10 else 16),
            )
        )
    q, sq = quantize_1x32_fp8(wd)
    return _complete_handle(DenseWeight("mxfp8", fmt, arch, k, n, q, sq))


def _align(v, a: int):
    return (v + a - 1) // a * a


def _act_scale_meta(major: int, m, k: int):
    kb = k // 128
    if major == 9:
        mp = _align(m, 4)
        return torch.float32, (mp, kb), (1, mp)
    if major == 12:
        mp = _align(m, 4)
        return torch.int32, (mp, kb), (1, mp)
    return torch.int32, (_align(m, 128) * kb,), (1,)


def _empty_act_scale(major: int, m, k: int, device) -> torch.Tensor:
    dtype, shape, strides = _act_scale_meta(major, m, k)
    return torch.empty_strided(shape, strides, dtype=dtype, device=device)


def _contract_layout(major: int) -> dict:
    if major == 9:
        return {
            "format": "bsfp8_1x128",
            "x_scale_dtype": "float32",
            "x_scale_shape": "[align(M, 4), K/128]",
            "x_scale_strides": "(1, align(M, 4)): M fastest, so torch indexing is exact (x_scale[m, kb] is the scale "
                               "of row m, group kb)",
            "x_scale_index": "scale(m, kb) = x_scale[m, kb] = x_scale.data_ptr()[kb * align(M, 4) + m]",
            "padded_rows": "zero (0.f)",
            "rule": "per 128-element group of a row: amax = max |x| in fp32, floored at bf16(1e-10f) = 1.00044e-10 "
                    "(fp32 bits 0x2EDC0000) for every K; qs = 448.f / amax; scale = 1.f / qs (fp32, not a power of "
                    "two); code = cvt.rn.satfinite.e4m3(x * qs). This is the quantize linear(x, w) runs inside "
                    "linear_qx; fso.compat.quantize_1x128_fp8 differs from it for K % 512 == 0 (it floors at 1e-10f) "
                    "on a group whose amax is below 1.00044e-10, and leaves the padded rows unwritten when "
                    "K % 512 != 0",
            "header_functions": [
                "fso_bsfp8_amax_floor()",
                "fso_bsfp8_quant_scale(amax, &scale)",
                "fso_bsfp8_quantize4(x0, x1, x2, x3, qs)",
                "fso_bsfp8_scale_index(m, kb, m_pad)",
            ],
        }
    common_rule = (
        "per 32-element block of a row: amax = max |x| in fp32, floored at 1e-10f; q = 448.f / amax; "
        "d = 1.f / q; b = exp_field(d) + (mantissa(d) != 0), capped at 254; code = "
        "cvt.rn.satfinite.e4m3(x * 2^(127 - b)); word(m, kp) = b0 | b1 << 8 | b2 << 16 | b3 << 24 with b_i "
        "the byte of block 4 * kp + i; byte b means the scale 2^(b - 127)"
    )
    if major == 12:
        return {
            "format": "mxfp8_1x32",
            "x_scale_dtype": "int32",
            "x_scale_shape": "[align(M, 4), K/128]",
            "x_scale_strides": "(1, align(M, 4)): M fastest, so torch indexing is exact (x_scale[m, kp] is word (m, kp))",
            "x_scale_index": "word(m, kp) = x_scale[m, kp] = x_scale.data_ptr()[kp * align(M, 4) + m]",
            "padded_rows": "zero words",
            "rule": common_rule,
            "header_functions": [
                "fso_mx_amax_floor()",
                "fso_e8m0_from_amax(amax, &quant_scale)",
                "fso_mx_quantize4(x0, x1, x2, x3, quant_scale)",
                "fso_mx_pack_word(b0, b1, b2, b3)",
                "fso_mx_sf_word_index_sm120(m, kp, m_pad)",
            ],
        }
    return {
        "format": "mxfp8_1x32",
        "x_scale_dtype": "int32",
        "x_scale_shape": "[align(M, 128) * K/128] (1-D)",
        "x_scale_strides": "(1,)",
        "x_scale_index": "word(m, kp) = x_scale.data_ptr()[((m / 128) * (K/128) + kp) * 128 + (m % 32) * 4 + "
                         "(m % 128) / 32] (the CUTLASS Sm1xxBlockScaledConfig atom layout)",
        "padded_rows": "zero words",
        "rule": common_rule,
        "header_functions": [
            "fso_mx_amax_floor()",
            "fso_e8m0_from_amax(amax, &quant_scale)",
            "fso_mx_quantize4(x0, x1, x2, x3, quant_scale)",
            "fso_mx_pack_word(b0, b1, b2, b3)",
            "fso_mx_sf_word_index_sm100(m, kp, k)",
        ],
    }


def _contract_want(major: int, m: int, k: int) -> str:
    dtype, shape, strides = _act_scale_meta(major, m, k)
    dt = "fp32" if dtype == torch.float32 else "int32"
    form = "M fastest: element (m, j) at j * align(M, 4) + m" if major in (9, 12) else "the 1-D Sm1xx atom layout"
    return f"{dt} {list(shape)} with strides {tuple(strides)} ({form}) for an [M, K] = [{m}, {k}] activation"


def activation_contract() -> dict:
    dev_ctx = current_device_ctx()
    arch = dev_ctx.arch
    major = dev_ctx.sm_major
    if major not in (9, 10, 12):
        raise NotImplementedError(
            f"fso.dense.activation_contract: this device ({_arch_label(arch)}) has no dense "
            f"route and therefore no activation contract; the contract exists on sm_90, sm_100/sm_103 and sm_120/sm_121"
        )
    out = {"version": _CONTRACT_VERSION, "arch": _arch_label(arch)}
    layout = _contract_layout(major)
    out["format"] = layout.pop("format")
    out["xq"] = {"dtype": "float8_e4m3fn", "shape": "[M, K]", "layout": "row-major, contiguous, 16-byte aligned"}
    out["k_multiple"] = 128
    out.update(layout)
    out["header"] = "fso/activation_contract.h"
    out["include_dir"] = include_dir()
    return out


def include_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "include")


def _check_x_scale(op: str, major: int, x_scale, m: int, k: int, device) -> None:
    want = _contract_want(major, m, k)
    head = f"{op}: x_scale does not follow activation contract v1 of this device (expected {want})"
    if not isinstance(x_scale, torch.Tensor):
        raise ValueError(f"{head}; got {type(x_scale).__name__}")
    dtype, shape, strides = _act_scale_meta(major, m, k)
    if x_scale.dtype != dtype:
        raise ValueError(
            f"{head}; got dtype {x_scale.dtype}. Produce it with fso.dense.quantize_activation on this device"
        )
    if x_scale.device != device:
        raise ValueError(f"{head}; got a tensor on {x_scale.device}, the weight is on {device}")
    if x_scale.dim() != len(shape) or tuple(x_scale.shape) != tuple(shape):
        raise ValueError(
            f"{head}; got shape {list(x_scale.shape)}. A scale produced on another architecture or "
            f"for another M is not valid here"
        )
    if x_scale.numel() > 0:
        if major in (9, 12) and k // 128 > 1:
            ok = x_scale.stride() == tuple(strides)
        else:
            ok = x_scale.is_contiguous()
        if not ok:
            hint = ""
            if major in (9, 12) and x_scale.is_contiguous():
                hint = (
                    ". These are row-major strides (K/128, 1), the strides of a .contiguous() copy of the "
                    "M-fastest tensor"
                    + (" and of fso.compat.quantize_1x128_fp8's scale" if major == 9 else "")
                    + "; pass the tensor quantize_activation returned"
                )
            raise ValueError(f"{head}; got strides {tuple(x_scale.stride())}{hint}")
        if x_scale.data_ptr() % 16 != 0:
            raise ValueError(f"{head}; its data pointer is not 16-byte aligned (offset {x_scale.data_ptr() % 16})")


def _check_xq(op: str, x, device) -> None:
    if x.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"{op}: with x_scale, x must be the float8_e4m3fn [M, K] activation of "
            f"fso.dense.quantize_activation (activation contract v1), got {x.dtype}"
        )
    if x.device != device:
        raise ValueError(f"{op}: x is on {x.device} and the weight on {device}")
    if not x.is_contiguous():
        raise ValueError(
            f"{op}: the float8_e4m3fn activation must be contiguous (row-major [M, K], activation "
            f"contract v1), got strides {tuple(x.stride())}"
        )
    if x.numel() > 0 and x.data_ptr() % 16 != 0:
        raise ValueError(
            f"{op}: the float8_e4m3fn activation's data pointer is not 16-byte aligned (offset "
            f"{x.data_ptr() % 16}); activation contract v1 requires it"
        )


def _x_bf16_storage(x: torch.Tensor) -> torch.Tensor:
    if x.numel() > 0 and x.is_contiguous() and x.data_ptr() % 16 != 0:
        return x.clone()
    return x


def _check_operands(op: str, kind: str, x, weight, x_scale) -> None:
    is_fp4 = kind == "mxfp4"
    want_w_dtype = torch.uint8 if is_fp4 else torch.float8_e4m3fn
    if x.dim() != 2 or weight.dim() != 2 or x.shape[1] != weight.shape[1] * (2 if is_fp4 else 1):
        w_doc = "[N, K/2]" if is_fp4 else "[N, K]"
        raise ValueError(
            f"{op}: x must be [M, K] and weight {w_doc} with the same K, got "
            f"{tuple(x.shape)} and {tuple(weight.shape)}; fso.dense.linear flattens the leading dimensions of x"
        )
    if x_scale is None:
        if x.dtype == torch.float8_e4m3fn:
            raise ValueError(
                f"{op}: x is float8_e4m3fn but no x_scale was given; a pre-quantized activation comes "
                f"with its scale (xq, x_scale = fso.dense.quantize_activation(x)), and a bf16 x is "
                f"quantized inside the op"
            )
        if x.dtype != torch.bfloat16 or weight.dtype != want_w_dtype:
            raise ValueError(f"{op}: x must be bf16 and weight {want_w_dtype}, got {x.dtype} and {weight.dtype}")
    else:
        if x.dtype == torch.bfloat16:
            raise ValueError(
                f"{op}: x_scale was given with a bf16 x; x_scale belongs to the float8_e4m3fn x that "
                f"fso.dense.quantize_activation returns, and a bf16 x is quantized inside the op"
            )
        if weight.dtype != want_w_dtype:
            raise ValueError(f"{op}: weight must be {want_w_dtype}, got {weight.dtype}")


def _check_weight_scale(op: str, major: int, kind: str, scale, n: int, k: int) -> None:
    if kind == "bsfp8":
        if major != 9:
            raise NotImplementedError(
                f"{op}: kind 'bsfp8' is the sm_90 block-FP8 GEMM; prepare the weight on this device "
                f"with fso.dense.prepare_weight, which serves block-FP8 checkpoints as MXFP8 on "
                f"sm_100/sm_103 and sm_120/sm_121"
            )
        if scale.dtype != torch.float32 or tuple(scale.shape) != ((n + 127) // 128, k // 128):
            raise ValueError(
                f"{op}: scale must be the fp32 [ceil(N/128), K/128] block scales, got {scale.dtype} {list(scale.shape)}"
            )
        return
    if kind in ("mxfp8", "mxfp4"):
        if kind == "mxfp4":
            if k % 128 or n % 16:
                raise ValueError(f"{op}: packed MXFP4 requires K % 128 == 0 and N % 16 == 0; use prepare_weight")
        if major not in (10, 12):
            raise NotImplementedError(
                f"{op}: kind {kind!r} needs Blackwell hardware (sm_100/sm_103 or sm_120/sm_121); on sm_90 "
                f"prepare the weight with format='bsfp8'"
            )
        kb = k // 128
        if major == 12:
            ok = scale.dtype == torch.int32 and tuple(scale.shape) == (n, kb) and (kb <= 1 or scale.stride() == (1, n))
            want = f"int32 [{n}, {kb}] with strides (1, {n}) (N fastest)"
        else:
            words = (_align(n, 128) if kind == "mxfp4" else n) * kb
            ok = scale.dtype == torch.int32 and scale.dim() == 1 and scale.numel() == words and scale.stride() == (1,)
            want = f"a contiguous 1-D int32 tensor of {words} words (the atom layout)"
        if not ok:
            raise ValueError(
                f"{op}: scale must be {want}, got {scale.dtype} {list(scale.shape)} "
                f"strides {tuple(scale.stride())}; fso.dense.prepare_weight produces it"
            )
        return
    raise ValueError(f"{op}: unknown kind; the kinds are 'bsfp8', 'mxfp8' and 'mxfp4', produced by fso.dense.prepare_weight")


def _check_weight_aligned(op: str, kind: str, weight, scale) -> None:
    for name, t in (("weight", weight), ("scale", scale)) if kind in ("mxfp8", "mxfp4") else (("weight", weight),):
        if t.numel() > 0 and t.data_ptr() % 16 != 0:
            raise ValueError(
                f"{op}: the {name}'s data pointer is {t.data_ptr() % 16} bytes past a 16-byte boundary; "
                f"the GEMM reads it in place with TMA, which needs a 16-byte aligned address. "
                f"fso.dense.prepare_weight returns aligned tensors; a handle built from views at other "
                f"offsets is refused, and a weight is never copied per call"
            )


def _sm120_route(m: int, n: int, k: int, bf16x: bool, quantized: bool = False, sms=None, device=None) -> str:
    if quantized:
        return "sm120.mxfp8"
    r = torch.ops.fish_scales_ops.sm120_smallm_rules(m, n, k, _sm_count(device) if sms is None else int(sms))
    return "sm120.smallm" if r[1 if bf16x else 0] else "sm120.mxfp8"


def _route_require(major: int, m: int, n: int, k: int, epilogue, op: str, bf16x: bool = False, device=None) -> None:
    if epilogue is None:
        return
    if major == 9:
        _epilogue.require("sm90", epilogue, op)
    elif major == 12:
        _epilogue.require(_sm120_route(m, n, k, bf16x, epilogue.quantized, device=device), epilogue, op)
    else:
        _epilogue.require("sm100.mxfp8", epilogue, op)


def _mxfp4_inputs(x, x_scale, major: int):
    if x_scale is not None:
        return x, x_scale
    if x.shape[1] == 0:
        return x.new_empty(x.shape, dtype=torch.float8_e4m3fn), _empty_act_scale(major, int(x.shape[0]), 0, x.device)
    return quantize_1x32_fp8(x)


def _gemm(major: int, kind: str, x, weight, scale, x_scale, epilogue):
    if kind == "mxfp4":
        backend = DenseBase.for_device(weight.device, "fish_scales_ops::dense_linear")
        bias, residual, act_code = _epilogue.raw_args(epilogue)
        if x_scale is None and isinstance(backend, DenseMXFP4BF16XCapable):
            return backend.linear_mxfp4_bf16x(x.contiguous(), weight, scale, bias, residual, act_code)
        if not isinstance(backend, DenseMXFP4Capable):
            raise NotImplementedError("dense MXFP4A8 requires a Blackwell backend")
        xq, sx = _mxfp4_inputs(x, x_scale, major)
        # Keep W and SW unchanged so the backend can suppress early PDL reads
        # when materializing a non-contiguous tensor for this particular call.
        return backend.linear_mxfp4_raw(
            xq, weight, sx, scale, bias, residual, int(bias is not None), int(residual is not None),
            act_code, int(x.shape[0]), int(weight.shape[0]), int(x.shape[1]),
        )
    kw = {}
    if epilogue is not None:
        kw = {"bias": epilogue.bias, "residual": epilogue.residual, "activation": epilogue.activation}
    if kind == "bsfp8":
        if x_scale is not None:
            return linear_fp8(x, weight.contiguous(), _sm90_act_scale(x_scale), scale.contiguous(), **kw)
        return torch.ops.fish_scales_ops.linear_qx(
            x.contiguous(), weight.contiguous(), scale.contiguous(),
            *(() if epilogue is None else _epilogue.raw_args(epilogue)),
        )
    if x_scale is not None:
        return linear_mxfp8(x, weight, x_scale, scale, **kw)
    if major == 12:
        return torch.ops.fish_scales_ops.linear_mxfp8_bf16x(
            x.contiguous(), weight, scale, *(() if epilogue is None else _epilogue.raw_args(epilogue))
        )
    xq, sx = quantize_1x32_fp8(x)
    return linear_mxfp8(xq, weight, sx, scale, **kw)


def _gemm_quantized(major: int, kind: str, x, weight, scale, x_scale, epilogue, op: str):
    if kind == "mxfp4":
        backend = DenseBase.for_device(weight.device, op)
        if not isinstance(backend, DenseMXFP4Capable):
            raise NotImplementedError(f"{op}: dense MXFP4A8 requires a Blackwell backend")
        xq, sx = _mxfp4_inputs(x, x_scale, major)
        return backend.linear_mxfp4_quantized_raw(
            xq, weight, sx, scale, epilogue.bias, int(epilogue.bias is not None), epilogue.act_code,
            int(x.shape[0]), int(weight.shape[0]), int(x.shape[1]),
        )
    if major in (10, 12) and kind == "mxfp8":
        if x_scale is None:
            x, x_scale = quantize_1x32_fp8(x)
        # Pass weight as is so the sm100/sm120 backend sees any non-contiguous copy and sets weights_ready=False.
        return torch.ops.fish_scales_ops.linear_mxfp8_quantized_raw(
            x.contiguous(),
            weight,
            x_scale.contiguous() if x_scale.is_contiguous() else x_scale,
            scale.contiguous() if scale.is_contiguous() else scale,
            epilogue.bias,
            epilogue.act_code,
        )
    raise NotImplementedError(f"{op}: no route writes the quantized output on this architecture in this build (interface v1)")


@torch.library.custom_op(
    "fish_scales_ops::dense_linear",
    mutates_args=(),
    schema="(Tensor x, Tensor weight, Tensor scale, str kind, Tensor? bias=None, Tensor? x_scale=None, "
           "Tensor? residual=None, str? activation=None) -> Tensor",
)
def _dense_linear_op(x, weight, scale, kind, bias=None, x_scale=None, residual=None, activation=None):
    dev_ctx = _dev_ctx(weight)
    major = dev_ctx.sm_major
    _batch_invariant_note(major)
    where = _arch_label(dev_ctx.arch)
    op = f"fish_scales_ops::dense_linear ({where}, kind {kind!r})"
    _check_operands(op, kind, x, weight, x_scale)
    if kind == "mxfp4" and (weight.device != scale.device or weight.device != x.device):
        raise ValueError(f"{op}: x, weight and scale must be on the same device")
    m, n, k = int(x.shape[0]), int(weight.shape[0]), int(x.shape[1])
    _check_weight_scale(op, major, kind, scale, n, k)
    epilogue = _epilogue.make(
        op, m=m, n=n, device=weight.device, bias=bias, residual=residual, activation=activation
    )
    if m > 0:
        _check_weight_aligned(op, kind, weight, scale)
    if x_scale is not None:
        _check_xq(op, x, weight.device)
        _check_x_scale(op, major, x_scale, m, k, weight.device)
    else:
        x = _x_bf16_storage(x)
    if m == 0:
        return x.new_empty((0, n), dtype=torch.bfloat16)
    _route_require(major, m, n, k, epilogue, op, bf16x=x_scale is None, device=weight.device)
    return _gemm(major, kind, x, weight, scale, x_scale, epilogue)


@_dense_linear_op.register_fake
def _dense_linear_fake(x, weight, scale, kind, bias=None, x_scale=None, residual=None, activation=None):
    if x.dim() != 2 or weight.dim() != 2:
        raise ValueError(
            f"fish_scales_ops::dense_linear: x must be [M, K] and weight [N, K], got {x.dim()}-D and {weight.dim()}-D tensors"
        )
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op(
    "fish_scales_ops::dense_linear_quantized",
    mutates_args=(),
    schema="(Tensor x, Tensor weight, Tensor scale, str kind, Tensor? bias=None, Tensor? x_scale=None, "
           "str? activation=None) -> (Tensor, Tensor)",
)
def _dense_linear_quantized_op(x, weight, scale, kind, bias=None, x_scale=None, activation=None):
    dev_ctx = _dev_ctx(weight)
    major = dev_ctx.sm_major
    _batch_invariant_note(major)
    where = _arch_label(dev_ctx.arch)
    op = f"fish_scales_ops::dense_linear_quantized ({where}, kind {kind!r})"
    _check_operands(op, kind, x, weight, x_scale)
    if kind == "mxfp4" and (weight.device != scale.device or weight.device != x.device):
        raise ValueError(f"{op}: x, weight and scale must be on the same device")
    m, n, k = int(x.shape[0]), int(weight.shape[0]), int(x.shape[1])
    _check_weight_scale(op, major, kind, scale, n, k)
    if n % 128 != 0:
        raise ValueError(
            f"{op}: out_features N = {n} is not a multiple of 128; the quantized result is the next "
            f"GEMM's activation, whose K must be a multiple of 128"
        )
    epilogue = _epilogue.make(
        op, m=m, n=n, device=weight.device, bias=bias, activation=activation, quantized=True
    )
    if m > 0:
        _check_weight_aligned(op, kind, weight, scale)
    if x_scale is not None:
        _check_xq(op, x, weight.device)
        _check_x_scale(op, major, x_scale, m, k, weight.device)
    else:
        x = _x_bf16_storage(x)
    if m == 0:
        return (x.new_empty((0, n), dtype=torch.float8_e4m3fn), _empty_act_scale(major, 0, n, x.device))
    _route_require(major, m, n, k, epilogue, op, device=weight.device)
    return _gemm_quantized(major, kind, x, weight, scale, x_scale, epilogue, op)


@_dense_linear_quantized_op.register_fake
def _dense_linear_quantized_fake(x, weight, scale, kind, bias=None, x_scale=None, activation=None):
    if x.dim() != 2 or weight.dim() != 2:
        raise ValueError(
            f"fish_scales_ops::dense_linear_quantized: x must be [M, K] and weight [N, K], got "
            f"{x.dim()}-D and {weight.dim()}-D tensors"
        )
    m, n = x.shape[0], weight.shape[0]
    return (x.new_empty((m, n), dtype=torch.float8_e4m3fn), _empty_act_scale(_dev_ctx(x).sm_major, m, int(n), x.device))


def _quantize_activation_checks(x, op: str) -> int:
    dev_ctx = _dev_ctx(x)
    major = dev_ctx.sm_major
    arch = dev_ctx.arch
    if major not in (9, 10, 12):
        raise NotImplementedError(
            f"{op}: this device ({_arch_label(arch)}) has no dense route and no activation "
            f"contract; quantize_activation exists on sm_90, sm_100/sm_103 and sm_120/sm_121"
        )
    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or x.dim() < 1:
        got = f"{x.dtype} {tuple(x.shape)}" if isinstance(x, torch.Tensor) else type(x).__name__
        raise ValueError(f"{op}: x must be bf16 [..., K], got {got}")
    if not x.is_cuda:
        raise ValueError(f"{op}: x must be on the CUDA device, got {x.device}")
    if x.shape[-1] % 128 != 0:
        raise ValueError(
            f"{op}: K = {x.shape[-1]} is not a multiple of 128, which activation contract v1 requires "
            f"(one scale word per 128 elements along K)"
        )
    return major


@torch.library.custom_op(
    "fish_scales_ops::dense_quantize_activation",
    mutates_args=(),
    schema="(Tensor x) -> (Tensor, Tensor)",
)
def _dense_quantize_activation_op(x):
    op = f"fish_scales_ops::dense_quantize_activation ({_arch_label(_dev_ctx(x).arch)})"
    major = _quantize_activation_checks(x, op)
    k = int(x.shape[-1])
    m = math.prod(x.shape[:-1]) if x.dim() > 1 else 1
    if m == 0 or k == 0:
        return (x.new_empty((m, k), dtype=torch.float8_e4m3fn), _empty_act_scale(major, m, k, x.device))
    x2 = _x_bf16_storage(x.reshape(m, k))
    if major == 9:
        xq, sx = torch.ops.fish_scales_ops.quantize_1x128_contract(x2.contiguous())
        sx = sx.view(k // 128, sx.shape[0]).t()
    else:
        xq, sx = quantize_1x32_fp8(x2)
    return xq.view(m, k), sx


@_dense_quantize_activation_op.register_fake
def _dense_quantize_activation_fake(x):
    k = x.shape[-1]
    m = math.prod(x.shape[:-1]) if x.dim() > 1 else 1
    return (x.new_empty((m, k), dtype=torch.float8_e4m3fn), _empty_act_scale(_dev_ctx(x).sm_major, m, int(k), x.device))


def _trim_none(*args) -> tuple:
    args = list(args)
    while args and args[-1] is None:
        args.pop()
    return tuple(args)


def _check_handle(weight, where: str, ctx: str) -> None:
    if not isinstance(weight, DenseWeight):
        raise TypeError(
            f"{ctx} ({where}): weight must be the DenseWeight handle from "
            f"fso.dense.prepare_weight, got {type(weight).__name__}"
        )
    arch = _dev_ctx(weight.weight).arch
    if weight.arch // 10 != arch // 10:
        raise ValueError(
            f"{ctx}: the weight was prepared on sm_{weight.arch} and this device is "
            f"{where}; the weight and scale layouts are architecture-specific, so prepare it with "
            f"fso.dense.prepare_weight on the serving device"
        )


def _flatten_x(x, weight, x_scale, where: str, ctx: str):
    if x_scale is None:
        if isinstance(x, torch.Tensor) and x.dtype == torch.float8_e4m3fn:
            raise ValueError(
                f"{ctx} ({where}, kind {weight.kind!r}): x is float8_e4m3fn but no x_scale was given; "
                f"pass the scale fso.dense.quantize_activation returned with it, or a bf16 x"
            )
        if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or x.dim() < 1 or x.shape[-1] != weight.in_features:
            got = f"{x.dtype} {tuple(x.shape)}" if isinstance(x, torch.Tensor) else type(x).__name__
            raise ValueError(
                f"{ctx} ({where}, kind {weight.kind!r}): x must be bf16 [..., K] "
                f"with K = in_features = {weight.in_features}, got {got}"
            )
    else:
        if (
            not isinstance(x, torch.Tensor)
            or x.dtype != torch.float8_e4m3fn
            or x.dim() != 2
            or x.shape[-1] != weight.in_features
            or not x.is_contiguous()
        ):
            got = (
                f"{x.dtype} {tuple(x.shape)} strides {tuple(x.stride())}"
                if isinstance(x, torch.Tensor)
                else type(x).__name__
            )
            raise ValueError(
                f"{ctx} ({where}, kind {weight.kind!r}): with x_scale, x must be the float8_e4m3fn "
                f"[M, K] activation of fso.dense.quantize_activation (2-D, contiguous, K = in_features = "
                f"{weight.in_features}; activation contract v1), got {got}"
            )
    if x.device != weight.weight.device:
        raise ValueError(
            f"{ctx} ({where}, kind {weight.kind!r}): x is on {x.device} and the weight on {weight.weight.device}"
        )
    lead = x.shape[:-1]
    if x_scale is not None:
        return x, lead
    m = math.prod(lead) if lead else 1
    return x.reshape(m, weight.in_features), lead


def linear(x, weight, *, bias=None, x_scale=None, residual=None, activation=None) -> torch.Tensor:
    where = _arch_label(
        _dev_ctx(weight.weight).arch if isinstance(weight, DenseWeight) else current_device_ctx().arch
    )
    _check_handle(weight, where, "fso.dense.linear")
    x2, lead = _flatten_x(x, weight, x_scale, where, "fso.dense.linear")
    r2 = None
    if residual is not None:
        want = tuple(lead) + (weight.out_features,)
        if not isinstance(residual, torch.Tensor) or tuple(residual.shape) != want:
            got = list(residual.shape) if isinstance(residual, torch.Tensor) else type(residual).__name__
            raise ValueError(
                f"fso.dense.linear ({where}, kind {weight.kind!r}): residual must have the result's "
                f"shape {list(want)}, got {got}"
            )
        if not residual.is_contiguous():
            raise ValueError(
                f"fso.dense.linear ({where}, kind {weight.kind!r}): residual must be contiguous, got "
                f"strides {tuple(residual.stride())}"
            )
        r2 = residual.view(int(x2.shape[0]), weight.out_features)
    n_out = weight.out_features
    n_pad = int(weight.weight.shape[0]) if weight.kind == "mxfp4" else n_out
    bias_use = bias
    if n_out != n_pad:
        ctx = f"fso.dense.linear ({where}, kind {weight.kind!r})"
        if bias is not None:
            _epilogue.make(ctx, m=int(x2.shape[0]), n=n_out, device=weight.weight.device, bias=bias)
            bias_use = torch.nn.functional.pad(bias, (0, n_pad - n_out))
        if r2 is not None:
            _epilogue.make(ctx, m=int(x2.shape[0]), n=n_out, device=weight.weight.device, residual=r2)
            r2 = torch.nn.functional.pad(r2, (0, n_pad - n_out))
    y = torch.ops.fish_scales_ops.dense_linear(
        x2, weight.weight, weight.scale, weight.kind, *_trim_none(bias_use, x_scale, r2, activation)
    )
    if n_out != n_pad:
        y = y[:, :n_out].contiguous()
    return y.reshape(*lead, n_out)


def linear_quantized(x, weight, *, bias=None, x_scale=None, activation=None):
    where = _arch_label(
        _dev_ctx(weight.weight).arch if isinstance(weight, DenseWeight) else current_device_ctx().arch
    )
    _check_handle(weight, where, "fso.dense.linear_quantized")
    if weight.kind == "mxfp4" and weight.out_features % 128 != 0:
        raise ValueError(
            f"fso.dense.linear_quantized ({where}, kind {weight.kind!r}): out_features N = "
            f"{weight.out_features} is not a multiple of 128; the quantized result is the next "
            f"GEMM's activation, whose K must be a multiple of 128"
        )
    x2, _ = _flatten_x(x, weight, x_scale, where, "fso.dense.linear_quantized")
    return torch.ops.fish_scales_ops.dense_linear_quantized(
        x2, weight.weight, weight.scale, weight.kind, *_trim_none(bias, x_scale, activation)
    )


def quantize_activation(x):
    return torch.ops.fish_scales_ops.dense_quantize_activation(x)
