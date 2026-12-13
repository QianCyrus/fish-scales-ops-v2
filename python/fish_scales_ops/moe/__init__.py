"""``fish_scales_ops.moe`` — one MoE layer surface for every architecture.

Public API matches fish-scales-ops 0.3.0 verbatim.
"""
import dataclasses

import torch

from .._core.device_ctx import current_device_ctx, device_guard
from .._env import env_flag
from ..gemm.fp8 import moe_layer_fp8_sm90, moe_layer_transient_bytes_sm90
from ..gemm.mxfp8 import (
    _moe_layer_mxfp8,
    _moe_layer_transient_bytes_mxfp8,
    _ue8m0_scale_handle,
    _w13_interleave_perm,
    moe_layer_transient_bytes_mxfp8,
    mxfp8_grouped_swiglu_available,
    quantize_moe_weights_1x32_fp8,
)

__all__ = [
    "FORMATS",
    "MoeExperts",
    "prepare_experts",
    "layer",
    "transient_bytes",
    "supported",
    "describe",
]

FORMATS = ("bsfp8", "mxfp8", "mxfp4")
_SERVED = {"bsfp8": (9, 10, 12), "mxfp8": (10, 12), "mxfp4": (10, 12)}
_UNSERVED = (
    "bf16", "bfloat16", "fp16", "float16", "fp32", "float32",
    "fp8", "int8", "w8a8", "int4", "w4a16", "w4a8", "nvfp4",
)
_CONVERT_BUDGET_BYTES = 256 * 1024 * 1024


def _device_arch(device=None) -> int:
    return current_device_ctx(device).arch


def _arch_label(arch: int) -> str:
    return f"sm_{arch}" if arch > 0 else "no CUDA device"


def _sm90_jit_compiler_line() -> str:
    try:
        compiler = torch.ops.fish_scales_ops.jit_compiler_sm90()
    except Exception as e:  # noqa: BLE001
        compiler = "unavailable: " + " ".join(str(e).splitlines())
    return f"sm_90 JIT compiler: {compiler}"


def _build_line() -> str:
    try:
        from .. import build_info

        info = build_info()
        if info.get("source_build"):
            return (
                f"build: fish-scales-ops {info.get('version')}, an in-place build of the source tree, "
                f"running torch {info.get('torch')}"
            )
        commit = str(info.get("commit") or "unknown")[:12] + (" (dirty)" if info.get("dirty") else "")
        return (
            f"build: fish-scales-ops {info.get('version')}, commit {commit}, built against torch "
            f"{info.get('torch')}"
        )
    except Exception as e:  # noqa: BLE001
        return "build: unavailable: " + " ".join(str(e).splitlines())


def _arch_major(arch) -> int:
    if isinstance(arch, bool):
        raise ValueError(f"arch must name a compute capability, got {arch!r}")
    if isinstance(arch, (tuple, list)) and len(arch) == 2 and all(isinstance(v, int) for v in arch):
        return int(arch[0])
    if isinstance(arch, str):
        s = arch.strip().lower()
        if s.startswith("sm_"):
            s = s[3:]
        elif s.startswith("sm"):
            s = s[2:]
        if "." in s:
            head = s.split(".", 1)[0]
            if head.isdigit():
                return int(head)
        s = s.rstrip("af")
        if not s.isdigit():
            raise ValueError(f"arch {arch!r} does not name a compute capability (e.g. 'sm_90', 'sm_120')")
        arch = int(s)
    if isinstance(arch, int):
        if 0 < arch < 20:
            return arch
        if 20 <= arch < 1000:
            return arch // 10
    raise ValueError(f"arch {arch!r} does not name a compute capability (e.g. 'sm_90', 'sm_120')")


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
            9: "served: the checkpoint's block-FP8 tensors are kept as they are and run "
               "through the expert-sorted block-FP8 layer (moe_layer_fp8_sm90)",
            10: "served: dequantized block by block at load time, requantized to MXFP8 1x32 "
                "with the FC1 rows interleaved, run through the compact MXFP8 layer",
            12: "served: dequantized block by block at load time, requantized to MXFP8 1x32 "
                "with the FC1 rows interleaved, run through the compact MXFP8 layer",
        },
        "mxfp8": {
            9: "not served: sm_90 has no MXFP8 hardware; serve block-FP8 experts with "
               "format 'bsfp8' instead",
            10: "served: bf16 experts are quantized to MXFP8 1x32 at load time, an MXFP8 "
                "checkpoint keeps its bytes and has its scales repacked; the FC1 rows are "
                "interleaved, run through the compact MXFP8 layer",
            12: "served: bf16 experts are quantized to MXFP8 1x32 at load time, an MXFP8 "
                "checkpoint keeps its bytes and has its scales repacked; the FC1 rows are "
                "interleaved, run through the compact MXFP8 layer",
        },
        "mxfp4": {
            9: "not served: sm_90 has no native MXFP4A8 hardware; serve block-FP8 experts with "
               "format 'bsfp8' instead",
            10: "served: packed uint8 MXFP4 checkpoints (compressed-tensors mxfp4-pack-quantized) "
                "keep their exact nibbles and UE8M0 scales (repacked to SM100 128x4 atoms, FC1 "
                "rows interleaved) and run native tcgen05 MXFP8xMXFP4 grouped kernels",
            12: "served: packed uint8 MXFP4 experts retain their nibbles and UE8M0 scale bytes. "
                "Native MXFP8 x MXFP4 grouped GEMMs support fused SwiGLU and ordered FC2 reduction",
        },
    }
    heads = {
        "bsfp8": "format 'bsfp8': float8_e4m3fn experts with fp32 128x128 block scales (the bsgemm-moe dialect)",
        "mxfp8": "format 'mxfp8': bf16 experts quantized to MXFP8 1x32 at load time (the mxfp8 "
                 "dialect), or float8_e4m3fn experts with uint8 UE8M0 scales [E, N, K/32] as an "
                 "MXFP8 checkpoint stores them",
        "mxfp4": "format 'mxfp4': packed uint8 E2M1 experts ([E, 2*I, H/2] and [E, H, I/2]) with "
                 "uint8 UE8M0 scales [E, N, K/32] served as native MXFP4A8 (MXFP8 act x MXFP4 weight)",
    }
    lines = [
        f"fish_scales_ops.moe: one MoE layer for every architecture; this device is {_arch_label(arch)}{name}.",
        _build_line(),
    ]
    for fmt in FORMATS:
        lines.append(heads[fmt])
        for fam, label in families:
            mark = "   <- this device" if fam == major else ""
            lines.append(f"  {label:40s} {rows[fmt][fam]}{mark}")
    lines.append(
        "Any other format (bf16 experts, int8, fp4, ...) is served on no architecture: "
        "prepare_experts raises and nothing falls back."
    )
    if major not in (9, 10, 12):
        lines.append(f"This device ({_arch_label(arch)}) serves no format.")
    lines.append(
        "layer(): top-k ids outside [0, E_local) are skipped at no expert cost, and the "
        "result is this rank's partial sum, which the caller reduces across ranks."
    )
    if major == 9:
        lines.append(_sm90_jit_compiler_line())
    return "\n".join(lines)


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class MoeExperts:
    kind: str
    arch: int
    num_experts: int
    hidden: int
    inter: int
    w13: torch.Tensor
    sw13: torch.Tensor
    w2: torch.Tensor
    sw2: torch.Tensor
    w13_interleaved: bool

    def __repr__(self) -> str:
        return (
            f"MoeExperts(kind={self.kind!r}, arch=sm_{self.arch}, num_experts={self.num_experts}, "
            f"hidden={self.hidden}, inter={self.inter}, w13_interleaved={self.w13_interleaved}, "
            f"w13={tuple(self.w13.shape)} {self.w13.dtype}, sw13={tuple(self.sw13.shape)} "
            f"{self.sw13.dtype}, w2={tuple(self.w2.shape)} {self.w2.dtype}, "
            f"sw2={tuple(self.sw2.shape)} {self.sw2.dtype})"
        )


def _format_error(format, where: str, arch: int | None = None) -> Exception:
    served_here = [f for f in FORMATS if supported(f, arch=arch)]
    here = (
        f"this device ({where}) serves {', '.join(repr(f) for f in served_here)}"
        if served_here
        else f"this device ({where}) serves no format"
    )
    if isinstance(format, str) and format.strip().lower() in _UNSERVED:
        return NotImplementedError(
            f"fso.moe.prepare_experts: format {format!r} is not served by fish_scales_ops on any "
            f"architecture, and {here}. bf16 experts can be quantized at load time with "
            f"format='mxfp8' on sm_100/sm_103 and sm_120/sm_121, which also takes MXFP8 "
            f"experts as stored (float8_e4m3fn with uint8 UE8M0 scales); block-FP8 experts are "
            f"format='bsfp8'. Otherwise serve this checkpoint with another MoE backend."
        )
    return ValueError(
        f"fso.moe.prepare_experts: unknown format {format!r} on {where}; the formats are "
        f"'bsfp8' (float8_e4m3fn experts with fp32 128x128 block scales), 'mxfp8' "
        f"(bf16 experts quantized to MXFP8 1x32 at load time, or float8_e4m3fn experts with "
        f"uint8 UE8M0 scales as an MXFP8 checkpoint stores them), and 'mxfp4' "
        f"(packed uint8 MXFP4 E2M1 experts with uint8 UE8M0 1x32 scales on sm_100/sm_103), and {here}."
    )


def _arch_error(fmt: str, arch: int) -> NotImplementedError:
    where = _arch_label(arch)
    major = arch // 10
    if fmt == "mxfp8" and major == 9:
        return NotImplementedError(
            f"fso.moe.prepare_experts: format 'mxfp8' needs MXFP8 hardware (sm_100/sm_103 or "
            f"sm_120/sm_121) and this device is {where}, which has none. On sm_90 serve "
            f"block-FP8 experts with format='bsfp8', or serve this checkpoint with another MoE "
            f"backend."
        )
    if fmt == "mxfp4":
        return NotImplementedError(
            f"fso.moe.prepare_experts: format 'mxfp4' is served on sm_100/sm_103 (B200/B300) "
            f"and sm_120/sm_121. This device is {where}. Serve this checkpoint with format='mxfp8' or another "
            f"MoE backend here."
        )
    return NotImplementedError(
        f"fso.moe.prepare_experts: fish_scales_ops has no MoE layer for {where}; format "
        f"'bsfp8' is served on sm_90, sm_100/sm_103 and sm_120/sm_121, format 'mxfp8' on "
        f"sm_100/sm_103 and sm_120/sm_121, and format 'mxfp4' on sm_100/sm_103 and sm_120/sm_121. Serve this "
        f"checkpoint with another MoE backend here."
    )


def _check_expert_tensors(w13, w2, fmt: str, where: str):
    packed_div = 2 if fmt == "mxfp4" else 1
    for name, t in (("w13", w13), ("w2", w2)):
        if not isinstance(t, torch.Tensor):
            raise ValueError(
                f"fso.moe.prepare_experts (format {fmt!r}, {where}): {name} must be a tensor, got {type(t).__name__}"
            )
        if t.dim() != 3:
            shape_doc = (
                ("[E_local, 2*I_local, H//2]" if name == "w13" else "[E_local, H, I_local//2]")
                if packed_div == 2
                else ("[E_local, 2*I_local, H]" if name == "w13" else "[E_local, H, I_local]")
            )
            raise ValueError(
                f"fso.moe.prepare_experts (format {fmt!r}, {where}): {name} must be 3-D "
                f"({shape_doc}), got shape {tuple(t.shape)}"
            )
        if not t.is_cuda:
            raise ValueError(
                f"fso.moe.prepare_experts (format {fmt!r}, {where}): {name} must be on the CUDA "
                f"device that will serve the layer, got {t.device}"
            )
    if w2.device != w13.device:
        raise ValueError(
            f"fso.moe.prepare_experts (format {fmt!r}, {where}): w13 is on {w13.device} "
            f"and w2 on {w2.device}; both must be on the serving device"
        )
    e, two_i, h_stored = (int(v) for v in w13.shape)
    e2, h2, i_stored = (int(v) for v in w2.shape)
    h = h_stored * packed_div
    i = i_stored * packed_div
    if e2 != e:
        raise ValueError(
            f"fso.moe.prepare_experts (format {fmt!r}, {where}): w13 holds {e} experts "
            f"and w2 {e2}; both must hold the rank's local experts"
        )
    if not 1 <= e <= 1024:
        raise ValueError(
            f"fso.moe.prepare_experts (format {fmt!r}, {where}): {e} local experts; "
            f"the routing kernels take 1 to 1024"
        )
    if h2 != h:
        raise ValueError(
            f"fso.moe.prepare_experts (format {fmt!r}, {where}): w13 implies H = {h} "
            f"but w2 has {h2} rows; both must span the same hidden size"
        )
    if two_i != 2 * i:
        raise ValueError(
            f"fso.moe.prepare_experts (format {fmt!r}, {where}): w13 has {two_i} rows per expert "
            f"and w2 contracts over {i}; w13 must stack gate and up, [2 * I_local, H{'//2' if packed_div == 2 else ''}] per expert"
        )
    if h % 128 != 0:
        raise ValueError(
            f"fso.moe.prepare_experts (format {fmt!r}, {where}): hidden size {h} is not "
            f"a multiple of 128, which every block-scaled kernel here requires"
        )
    if i % 128 != 0:
        raise ValueError(
            f"fso.moe.prepare_experts (format {fmt!r}, {where}): intermediate size per rank "
            f"I_local = {i} is not a multiple of 128, which the 128-element scale blocks require; "
            f"under tensor parallelism choose a tp that keeps intermediate_size / tp a multiple of 128"
        )
    return e, h, i


def _aligned_storage(t: torch.Tensor) -> torch.Tensor:
    if t.numel() == 0 or t.data_ptr() % 16 == 0:
        return t
    return t.clone()


def _quantize_mxfp8_chunked(num_experts: int, source, per_expert_elems: int, interleave: bool):
    step = max(1, _CONVERT_BUDGET_BYTES // max(1, per_expert_elems * 4))
    w_out = None
    s_out = None
    for e0 in range(0, num_experts, step):
        e1 = min(e0 + step, num_experts)
        chunk = source(e0, e1)
        q, s = quantize_moe_weights_1x32_fp8(chunk, w13_interleave=interleave)
        if w_out is None:
            w_out = torch.empty((num_experts,) + tuple(q.shape[1:]), dtype=q.dtype, device=q.device)
            s_out = torch.empty((num_experts,) + tuple(s.shape[1:]), dtype=s.dtype, device=s.device)
        w_out[e0:e1].copy_(q)
        s_out[e0:e1].copy_(s)
        del chunk, q, s
    return w_out, s_out


def _dequantize_block_fp8(wq: torch.Tensor, scale: torch.Tensor, e0: int, e1: int) -> torch.Tensor:
    c = e1 - e0
    n, k = int(wq.shape[1]), int(wq.shape[2])
    w = wq[e0:e1].to(torch.float32)
    w.view(c, n // 128, 128, k // 128, 128).mul_(scale[e0:e1].view(c, n // 128, 1, k // 128, 1))
    return w.to(torch.bfloat16)


def _mxfp8_checkpoint_form(w13, w2, sw13, sw2, e: int, h: int, i: int, where: str) -> bool:
    ctx = f"fso.moe.prepare_experts (format 'mxfp8', {where})"
    want = {"sw13": (e, 2 * i, h // 32), "sw2": (e, h, i // 32)}
    forms = (
        f"bf16 experts and no scales (quantized here), or float8_e4m3fn experts with "
        f"uint8 UE8M0 scales sw13 {list(want['sw13'])} and sw2 {list(want['sw2'])} "
        f"(one byte per 32 elements along K, byte b = 2^(b - 127), as an MXFP8 checkpoint stores them)"
    )
    fp8 = torch.float8_e4m3fn
    for name, t in (("w13", w13), ("w2", w2)):
        if t.dtype not in (torch.bfloat16, fp8):
            raise ValueError(
                f"{ctx}: {name} is {t.dtype}; format 'mxfp8' takes {forms}. Block-FP8 "
                f"experts with fp32 128x128 scales are format='bsfp8'"
            )
    if w13.dtype != w2.dtype:
        raise ValueError(f"{ctx}: w13 is {w13.dtype} and w2 {w2.dtype}; format 'mxfp8' takes {forms}, the same dtype for both")
    if w13.dtype == torch.bfloat16:
        if sw13 is not None or sw2 is not None:
            raise ValueError(
                f"{ctx}: bf16 experts are quantized here and take no scales; sw13/sw2 go "
                f"with float8_e4m3fn experts (uint8 sw13 {list(want['sw13'])}, sw2 "
                f"{list(want['sw2'])}), and fp32 128x128 block scales with format='bsfp8'"
            )
        return False
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    for name, t in (("sw13", sw13), ("sw2", sw2)):
        need = f"uint8 {list(want[name])}, one UE8M0 byte per 32 elements along K, row-major, byte b = 2^(b - 127)"
        if t is None:
            raise ValueError(f"{ctx}: float8_e4m3fn experts need their scales; {name} is missing and must be {need}")
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"{ctx}: {name} must be a tensor, {need}; got {type(t).__name__}")
        if t.dtype != torch.uint8 or tuple(t.shape) != want[name]:
            hint = ""
            if e8m0 is not None and t.dtype == e8m0:
                hint = f"; a float8_e8m0fnu tensor holds the same bytes, pass {name}.view(torch.uint8)"
            elif t.dtype == torch.int32:
                hint = (
                    "; the int32 scale handle quantize_moe_weights_1x32_fp8 returns is "
                    "architecture-specific and not taken here, pass the checkpoint's uint8 bytes"
                )
            elif t.dtype == torch.float32:
                hint = "; fp32 128x128 block scales are format='bsfp8'"
            raise ValueError(f"{ctx}: {name} must be {need}; got {t.dtype} {list(t.shape)}{hint}")
        if t.device != w13.device:
            raise ValueError(
                f"{ctx}: {name} is on {t.device} and the weights on {w13.device}; both must be on the serving device"
            )
    return True


def _prepare_mxfp4_checkpoint(w13, w2, sw13, sw2, arch: int, e: int, h: int, i: int, where: str) -> MoeExperts:
    """Validate and repack a stored compressed-tensors MXFP4 checkpoint with zero requantization."""
    ctx = f"fso.moe.prepare_experts (format 'mxfp4', {where})"
    fp4_x2 = getattr(torch, "float4_e2m1fn_x2", None)
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    for name, t in (("w13", w13), ("w2", w2)):
        if t.dtype != torch.uint8:
            hint = f"; pass {name}.view(torch.uint8)" if (fp4_x2 is not None and t.dtype == fp4_x2) else ""
            raise ValueError(
                f"{ctx}: {name} must be packed uint8 (compressed-tensors mxfp4-pack-quantized), "
                f"got {t.dtype}{hint}"
            )
    want = {"sw13": (e, 2 * i, h // 32), "sw2": (e, h, i // 32)}
    for name, t in (("sw13", sw13), ("sw2", sw2)):
        need = f"uint8 {list(want[name])}, one UE8M0 byte per 32 elements along K (b in [0, 254], 2^(b - 127))"
        if t is None:
            raise ValueError(f"{ctx}: {name} is required and must be {need}")
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"{ctx}: {name} must be a tensor, {need}; got {type(t).__name__}")
        if t.dtype != torch.uint8 or tuple(t.shape) != want[name]:
            hint = f"; pass {name}.view(torch.uint8)" if (e8m0 is not None and t.dtype == e8m0) else ""
            raise ValueError(f"{ctx}: {name} must be {need}; got {t.dtype} {list(t.shape)}{hint}")
        if t.device != w13.device:
            raise ValueError(f"{ctx}: {name} is on {t.device} and the weights on {w13.device}; both must be on the serving device")
        if bool((t == 255).any().item()):
            raise ValueError(f"{ctx}: {name} contains UE8M0 NaN byte 255; every scale byte must be in [0, 254]")

    interleave = bool(mxfp8_grouped_swiglu_available(2 * i, h))
    perm = _w13_interleave_perm(2 * i, w13.device) if interleave else None
    w13_d = w13.detach()
    w13_q = _aligned_storage(w13_d.index_select(1, perm).contiguous()) if interleave else _aligned_storage(w13_d.contiguous())
    s13_q = _ue8m0_scale_handle(sw13.detach(), row_perm=perm)
    w2_q = _aligned_storage(w2.detach().contiguous())
    s2_q = _ue8m0_scale_handle(sw2.detach())
    return MoeExperts("mxfp4", arch, e, h, i, w13_q, s13_q, w2_q, s2_q, interleave)


def _prepare_mxfp8_checkpoint(w13, w2, sw13, sw2, arch: int, e: int, h: int, i: int) -> MoeExperts:
    interleave = bool(mxfp8_grouped_swiglu_available(2 * i, h))
    perm = _w13_interleave_perm(2 * i, w13.device) if interleave else None
    w13_d = w13.detach()
    w13_q = w13_d.index_select(1, perm) if interleave else _aligned_storage(w13_d.contiguous())
    s13_q = _ue8m0_scale_handle(sw13.detach(), row_perm=perm)
    w2_q = _aligned_storage(w2.detach().contiguous())
    s2_q = _ue8m0_scale_handle(sw2.detach())
    return MoeExperts("mxfp8", arch, e, h, i, w13_q, s13_q, w2_q, s2_q, interleave)


def prepare_experts(w13, w2, *, format, sw13=None, sw2=None) -> MoeExperts:
    """Prepare MoE expert weights for serving. Pre-quantized formats ('bsfp8', 'mxfp8', 'mxfp4')
    may reuse 16B-aligned contiguous storage of w2 (and w13 when not interleaved) zero-copy;
    callers must treat passed checkpoint tensors as immutable after preparation."""
    target_dev = (
        w13.device if isinstance(w13, torch.Tensor) and w13.is_cuda
        else (w2.device if isinstance(w2, torch.Tensor) and w2.is_cuda else None)
    )
    arch = _device_arch(target_dev)
    where = _arch_label(arch)
    if not isinstance(format, str) or format.strip().lower() not in FORMATS:
        raise _format_error(format, where, arch=arch)
    fmt = format.strip().lower()
    if not supported(fmt, arch=arch):
        raise _arch_error(fmt, arch)
    e, h, i = _check_expert_tensors(w13, w2, fmt, where)

    with device_guard(w13.device):
        if fmt == "bsfp8":
            for name, t in (("w13", w13), ("w2", w2)):
                if t.dtype != torch.float8_e4m3fn:
                    raise ValueError(
                        f"fso.moe.prepare_experts (format 'bsfp8', {where}): {name} must be "
                        f"float8_e4m3fn, got {t.dtype}; bf16 experts are format='mxfp8'"
                    )
            want = {"sw13": (e, 2 * i // 128, h // 128), "sw2": (e, h // 128, i // 128)}
            for name, t in (("sw13", sw13), ("sw2", sw2)):
                if not isinstance(t, torch.Tensor):
                    raise ValueError(
                        f"fso.moe.prepare_experts (format 'bsfp8', {where}): {name} is required, "
                        f"fp32 {list(want[name])} (one scale per 128x128 block)"
                    )
                if t.dtype != torch.float32 or tuple(t.shape) != want[name]:
                    raise ValueError(
                        f"fso.moe.prepare_experts (format 'bsfp8', {where}): {name} must be fp32 "
                        f"{list(want[name])} (one scale per 128x128 block), got {t.dtype} {list(t.shape)}"
                    )
                if t.device != w13.device:
                    raise ValueError(
                        f"fso.moe.prepare_experts (format 'bsfp8', {where}): {name} is on {t.device}, "
                        f"the weights on {w13.device}"
                    )
            w13_c = w13.detach().contiguous()
            w2_c = w2.detach().contiguous()
            s13_c = sw13.detach().contiguous()
            s2_c = sw2.detach().contiguous()
            if arch // 10 == 9:
                return MoeExperts(
                    "bsfp8", arch, e, h, i,
                    *(_aligned_storage(t) for t in (w13_c, s13_c, w2_c, s2_c)),
                    False,
                )

            def src13(e0, e1):
                return _dequantize_block_fp8(w13_c, s13_c, e0, e1)

            def src2(e0, e1):
                return _dequantize_block_fp8(w2_c, s2_c, e0, e1)
        elif fmt == "mxfp4":
            return _prepare_mxfp4_checkpoint(w13, w2, sw13, sw2, arch, e, h, i, where)
        else:
            if _mxfp8_checkpoint_form(w13, w2, sw13, sw2, e, h, i, where):
                return _prepare_mxfp8_checkpoint(w13, w2, sw13, sw2, arch, e, h, i)
            w13_d = w13.detach()
            w2_d = w2.detach()

            def src13(e0, e1):
                return w13_d[e0:e1]

            def src2(e0, e1):
                return w2_d[e0:e1]

        interleave = bool(mxfp8_grouped_swiglu_available(2 * i, h))
        w13_q, s13_q = _quantize_mxfp8_chunked(e, src13, 2 * i * h, interleave)
        w2_q, s2_q = _quantize_mxfp8_chunked(e, src2, h * i, False)
        return MoeExperts("mxfp8", arch, e, h, i, w13_q, s13_q, w2_q, s2_q, interleave)


# Kept with exact attribute names for contracts/0.3.0/tests/test_env_knobs.py compatibility.
_fused_combine_env: bool | None = None


def _fused_combine_allowed(device=None) -> bool:
    global _fused_combine_env
    if _fused_combine_env is None:
        _fused_combine_env = env_flag("FSO_MOE_FUSED_COMBINE")
    return _fused_combine_env and current_device_ctx(device).sm_major == 12


def _bf16_storage(t: torch.Tensor) -> torch.Tensor:
    if t.numel() > 0 and (not t.is_contiguous() or t.data_ptr() % 16 != 0):
        return t.contiguous() if not t.is_contiguous() else t.clone()
    return t


def _require_experts_aligned(kind, w13, sw13, w2, sw2, where: str) -> None:
    named = (("w13", w13), ("sw13", sw13), ("w2", w2), ("sw2", sw2)) if kind in ("mxfp8", "mxfp4") else (("w13", w13), ("w2", w2))
    for name, t in named:
        if t.numel() > 0 and t.data_ptr() % 16 != 0:
            raise ValueError(
                f"fish_scales_ops::moe_layer ({where}, kind {kind!r}): {name}'s data pointer is "
                f"{t.data_ptr() % 16} bytes past a 16-byte boundary; the grouped GEMMs read it in place "
                f"with TMA, which needs a 16-byte aligned address. fso.moe.prepare_experts returns "
                f"aligned tensors; a handle built from views at other offsets is refused, and the experts "
                f"are never copied per call"
            )


@torch.library.custom_op(
    "fish_scales_ops::moe_layer",
    mutates_args=(),
    schema="(Tensor hidden, Tensor w13, Tensor sw13, Tensor w2, Tensor sw2, Tensor topk_ids, "
           "Tensor topk_w, Tensor? bias, Tensor? bias_scale, str kind, bool w13_interleaved) -> Tensor",
)
def _moe_layer_op(hidden, w13, sw13, w2, sw2, topk_ids, topk_w, bias, bias_scale, kind, w13_interleaved):
    dev = hidden.device if hidden.is_cuda else (w13.device if w13.is_cuda else None)
    ctx = current_device_ctx(dev)
    major = ctx.sm_major
    arch = ctx.arch
    if int(hidden.shape[0]) > 0 and (
        (kind == "bsfp8" and major == 9)
        or (kind == "mxfp8" and major in (10, 12))
        or (kind == "mxfp4" and major in (10, 12))
    ):
        _require_experts_aligned(kind, w13, sw13, w2, sw2, _arch_label(arch))
    if kind == "mxfp4" and topk_ids.dtype == torch.int64:
        # Prevent invalid 64-bit IDs from wrapping into a valid expert on narrowing.
        topk_ids = topk_ids.clamp(-1, w13.shape[0])
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        topk_ids = topk_ids.to(torch.int32).contiguous()
    if topk_w.dtype != torch.float32 or not topk_w.is_contiguous():
        topk_w = topk_w.to(torch.float32).contiguous()
    hidden = _bf16_storage(hidden)
    if bias is not None:
        bias = bias.contiguous()
    if bias_scale is not None:
        if bias is None:
            raise ValueError(f"fish_scales_ops::moe_layer ({_arch_label(arch)}): bias_scale scales bias and needs it")
        bias_scale = bias_scale.reshape(-1).to(torch.float32).contiguous()
    if kind == "bsfp8":
        if major != 9:
            raise NotImplementedError(
                f"fish_scales_ops::moe_layer: kind 'bsfp8' is the sm_90 block-FP8 layer and this "
                f"device is {_arch_label(arch)}; prepare the experts on this device with "
                f"fso.moe.prepare_experts, which requantizes block-FP8 experts to MXFP8 on "
                f"sm_100/sm_103 and sm_120/sm_121"
            )
        if w13_interleaved:
            raise ValueError(
                "fish_scales_ops::moe_layer: the sm_90 block-FP8 layer takes w13 in the "
                "[gate; up] order; w13_interleaved must be False for kind 'bsfp8'"
            )
        if int(hidden.shape[0]) == 0:
            return hidden.new_empty(hidden.shape)
        with device_guard(dev):
            y = moe_layer_fp8_sm90(hidden, w13, sw13, w2, sw2, topk_ids, topk_w)
            if bias is not None:
                if bias_scale is None:
                    y.add_(bias)
                else:
                    y.addcmul_(bias, bias_scale.unsqueeze(1))
        return y
    if kind in ("mxfp8", "mxfp4"):
        if kind == "mxfp4" and major not in (10, 12):
            raise NotImplementedError(
                f"fish_scales_ops::moe_layer: kind 'mxfp4' needs Blackwell hardware "
                f"(sm_100/sm_103 or sm_120/sm_121) and this device is {_arch_label(arch)}"
            )
        if kind == "mxfp8" and major not in (10, 12):
            raise NotImplementedError(
                f"fish_scales_ops::moe_layer: kind 'mxfp8' needs MXFP8 hardware (sm_100/sm_103 or "
                f"sm_120/sm_121) and this device is {_arch_label(arch)}; on sm_90 prepare "
                f"block-FP8 experts with format='bsfp8'"
            )
        if bias is not None:
            bias = _bf16_storage(bias)
        with device_guard(dev):
            return _moe_layer_mxfp8(
                hidden, w13, sw13, w2, sw2, topk_ids, topk_w,
                bias=bias, bias_scale=bias_scale,
                w13_interleaved=w13_interleaved, fused_combine=(False if kind == "mxfp4" else _fused_combine_allowed(dev)),
            )
    raise ValueError(
        f"fish_scales_ops::moe_layer: unknown kind {kind!r} on {_arch_label(arch)}; "
        f"the kinds are 'bsfp8', 'mxfp8', and 'mxfp4', produced by fso.moe.prepare_experts"
    )


@_moe_layer_op.register_fake
def _moe_layer_fake(hidden, w13, sw13, w2, sw2, topk_ids, topk_w, bias, bias_scale, kind, w13_interleaved):
    return hidden.new_empty(hidden.shape)


def layer(hidden, experts, topk_ids, topk_w, *, bias=None, bias_scale=None) -> torch.Tensor:
    target_dev = (
        hidden.device if isinstance(hidden, torch.Tensor) and hidden.is_cuda
        else (experts.w13.device if isinstance(experts, MoeExperts) and experts.w13.is_cuda else None)
    )
    arch = _device_arch(target_dev)
    where = _arch_label(arch)
    if not isinstance(experts, MoeExperts):
        raise TypeError(
            f"fso.moe.layer ({where}): experts must be the MoeExperts handle from "
            f"fso.moe.prepare_experts, got {type(experts).__name__}"
        )
    if experts.arch // 10 != arch // 10:
        raise ValueError(
            f"fso.moe.layer: the experts were prepared on sm_{experts.arch} and this device is "
            f"{where}; the weight and scale layouts are architecture-specific, so prepare them "
            f"with fso.moe.prepare_experts on the serving device"
        )
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or hidden.dtype != torch.bfloat16:
        raise ValueError(f"fso.moe.layer ({where}, kind {experts.kind!r}): hidden must be bf16 [M, H]")
    m = int(hidden.shape[0])
    if int(hidden.shape[1]) != experts.hidden:
        raise ValueError(
            f"fso.moe.layer ({where}, kind {experts.kind!r}): hidden is "
            f"[{m}, {int(hidden.shape[1])}] but the experts span H = {experts.hidden}"
        )
    if (
        topk_ids.dim() != 2
        or topk_w.dim() != 2
        or tuple(topk_ids.shape) != tuple(topk_w.shape)
        or int(topk_ids.shape[0]) != m
    ):
        raise ValueError(
            f"fso.moe.layer ({where}, kind {experts.kind!r}): topk_ids and topk_w must both be "
            f"[M, topk] with M = {m}, got {tuple(topk_ids.shape)} and {tuple(topk_w.shape)}"
        )
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"fso.moe.layer ({where}, kind {experts.kind!r}): topk_ids must be int32 or int64, got {topk_ids.dtype}"
        )
    if not topk_w.is_floating_point():
        raise ValueError(
            f"fso.moe.layer ({where}, kind {experts.kind!r}): topk_w must be floating point, got {topk_w.dtype}"
        )
    # Narrow FP4 int64 IDs inside the custom op, where invalid indices can be
    # clamped before conversion without introducing a graph break.
    ids = topk_ids if topk_ids.dtype == torch.int32 or experts.kind == "mxfp4" else topk_ids.to(torch.int32)
    ids = ids.contiguous()
    wts = (topk_w if topk_w.dtype == torch.float32 else topk_w.to(torch.float32)).contiguous()
    x = hidden if hidden.is_contiguous() else hidden.contiguous()
    if bias is not None:
        if bias.dim() != 2 or tuple(bias.shape) != (m, experts.hidden) or bias.dtype != torch.bfloat16:
            raise ValueError(
                f"fso.moe.layer ({where}, kind {experts.kind!r}): bias must be bf16 "
                f"[{m}, {experts.hidden}], got {bias.dtype} {tuple(bias.shape)}"
            )
        bias = bias.contiguous()
    if bias_scale is not None:
        if bias is None:
            raise ValueError(f"fso.moe.layer ({where}, kind {experts.kind!r}): bias_scale scales bias and needs it")
        if bias_scale.numel() != m or not bias_scale.is_floating_point():
            raise ValueError(
                f"fso.moe.layer ({where}, kind {experts.kind!r}): bias_scale must hold "
                f"one floating-point factor per token ({m}), got {bias_scale.dtype} {tuple(bias_scale.shape)}"
            )
        bias_scale = bias_scale.reshape(m)
        bias_scale = (bias_scale if bias_scale.dtype == torch.float32 else bias_scale.to(torch.float32)).contiguous()
    return torch.ops.fish_scales_ops.moe_layer(
        x, experts.w13, experts.sw13, experts.w2, experts.sw2, ids, wts, bias, bias_scale,
        experts.kind, experts.w13_interleaved,
    )


def transient_bytes(experts, tokens, topk) -> int:
    target_dev = experts.w13.device if isinstance(experts, MoeExperts) and experts.w13.is_cuda else None
    arch = _device_arch(target_dev)
    where = _arch_label(arch)
    if not isinstance(experts, MoeExperts):
        raise TypeError(
            f"fso.moe.transient_bytes ({where}): experts must be the MoeExperts handle from "
            f"fso.moe.prepare_experts, got {type(experts).__name__}"
        )
    if experts.arch // 10 != arch // 10:
        raise ValueError(
            f"fso.moe.transient_bytes: the experts were prepared on sm_{experts.arch} and this device is "
            f"{where}; the layout, and so the memory it needs, is architecture-specific"
        )
    for name, v in (("tokens", tokens), ("topk", topk)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise ValueError(f"fso.moe.transient_bytes ({where}): {name} must be a non-negative int, got {v!r}")
    if tokens == 0:
        return 0
    if topk < 1:
        raise ValueError(f"fso.moe.transient_bytes ({where}): topk must be >= 1, got {topk}")
    if experts.kind == "bsfp8":
        return moe_layer_transient_bytes_sm90(tokens, experts.num_experts, topk, experts.hidden, experts.inter)
    with device_guard(target_dev):
        is_fp4 = experts.kind == "mxfp4"
        return _moe_layer_transient_bytes_mxfp8(
            tokens, experts.num_experts, topk, experts.hidden, experts.inter,
            w13_interleaved=experts.w13_interleaved,
            fused_combine=(False if is_fp4 else _fused_combine_allowed(target_dev)),
            fp4_weights=is_fp4,
        )
