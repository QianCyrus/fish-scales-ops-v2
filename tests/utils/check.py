"""Unified numerical accuracy, ULP, and bit-exactness verification helpers."""
from __future__ import annotations

import dataclasses
from typing import Any

import torch


@dataclasses.dataclass(frozen=True)
class _DtypeThresholds:
    rtol: float | None
    atol: float | None
    min_cos: float
    max_rel_l2: float


_DEFAULT_THRESHOLDS: dict[str, _DtypeThresholds] = {
    "fp32": _DtypeThresholds(rtol=1e-5, atol=1e-6, min_cos=0.999999, max_rel_l2=1e-4),
    "fp16": _DtypeThresholds(rtol=5e-3, atol=5e-3, min_cos=0.9998, max_rel_l2=0.01),
    "bf16": _DtypeThresholds(rtol=2e-2, atol=2e-2, min_cos=0.9995, max_rel_l2=0.03),
    "fp8": _DtypeThresholds(rtol=None, atol=None, min_cos=0.985, max_rel_l2=0.18),
    "bsfp8": _DtypeThresholds(rtol=None, atol=None, min_cos=0.985, max_rel_l2=0.18),
    "mxfp8": _DtypeThresholds(rtol=None, atol=None, min_cos=0.995, max_rel_l2=0.10),
}

_DTYPE_ALIASES: dict[Any, str] = {
    "fp32": "fp32",
    "float32": "fp32",
    torch.float32: "fp32",
    "fp16": "fp16",
    "float16": "fp16",
    torch.float16: "fp16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    torch.bfloat16: "bf16",
    "fp8": "fp8",
    "float8_e4m3fn": "fp8",
    torch.float8_e4m3fn: "fp8",
    "bsfp8": "bsfp8",
    "mxfp8": "mxfp8",
}


def _resolve_dtype_key(dtype: Any, actual: torch.Tensor) -> str:
    if dtype is None:
        key = _DTYPE_ALIASES.get(actual.dtype)
        return key if key is not None else "fp32"
    if isinstance(dtype, str):
        norm = dtype.strip().lower()
        if norm in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[norm]
    elif dtype in _DTYPE_ALIASES:
        return _DTYPE_ALIASES[dtype]
    raise ValueError(f"Unsupported dtype/format key for assert_close: {dtype!r}")


def _int_bit_view(t: torch.Tensor) -> torch.Tensor:
    esize = t.element_size()
    itype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}.get(esize)
    if itype is None:
        raise ValueError(f"Unsupported element_size={esize} for bit view")
    tc = t if t.is_contiguous() else t.contiguous()
    return tc.view(itype)


def cosine_sim(actual: torch.Tensor, ref: torch.Tensor) -> float:
    """Compute cosine similarity in float64."""
    if tuple(actual.shape) != tuple(ref.shape):
        raise AssertionError(f"Shape mismatch: {tuple(actual.shape)} vs {tuple(ref.shape)}")
    if actual.numel() == 0:
        return 1.0
    a64 = actual.detach().reshape(-1).to(torch.float64)
    r64 = ref.detach().to(device=actual.device, dtype=torch.float64).reshape(-1)
    if not (bool(torch.isfinite(a64).all()) and bool(torch.isfinite(r64).all())):
        return float("nan")
    an = float(a64.norm().item())
    rn = float(r64.norm().item())
    if an == 0.0 and rn == 0.0:
        return 1.0
    if an == 0.0 or rn == 0.0:
        return 0.0
    return float(torch.dot(a64, r64).item() / (an * rn))


def rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> float:
    """Compute relative L2 error ``||actual - ref||_2 / ||ref||_2`` in float64."""
    if tuple(actual.shape) != tuple(ref.shape):
        raise AssertionError(f"Shape mismatch: {tuple(actual.shape)} vs {tuple(ref.shape)}")
    if actual.numel() == 0:
        return 0.0
    a64 = actual.detach().reshape(-1).to(torch.float64)
    r64 = ref.detach().to(device=actual.device, dtype=torch.float64).reshape(-1)
    rn = float(r64.norm().item())
    an = float(a64.norm().item())
    if rn == 0.0 and an == 0.0:
        return 0.0
    if rn == 0.0:
        return float("inf")
    return float((a64 - r64).norm().item() / rn)


def max_row_rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> float:
    """Compute worst per-row relative L2 error across dim 0 in float64.

    For zero-norm reference rows (``||ref[i]||_2 <= 1e-12``), uses absolute L2 norm
    ``||actual[i] - ref[i]||_2`` so dead/unmasked rows cannot hide behind zero refs.
    """
    if tuple(actual.shape) != tuple(ref.shape):
        raise AssertionError(f"Shape mismatch: {tuple(actual.shape)} vs {tuple(ref.shape)}")
    if actual.numel() == 0:
        return 0.0
    if actual.dim() < 2 or actual.shape[0] == 0:
        return rel_l2(actual, ref)
    a2 = actual.detach().to(torch.float64).reshape(actual.shape[0], -1)
    r2 = ref.detach().to(device=actual.device, dtype=torch.float64).reshape(ref.shape[0], -1)
    if not (bool(torch.isfinite(a2).all()) and bool(torch.isfinite(r2).all())):
        return float("inf")
    rn2 = r2.norm(dim=1)
    dn2 = (a2 - r2).norm(dim=1)
    row_err = torch.where(rn2 > 1e-12, dn2 / rn2.clamp_min(1e-12), dn2)
    return float(row_err.max().item())


def max_bf16_ulp(actual: torch.Tensor, ref: torch.Tensor) -> int:
    """Compute maximum IEEE-754 bfloat16 ULP distance between ``actual`` and ``ref``."""
    if tuple(actual.shape) != tuple(ref.shape):
        raise AssertionError(f"Shape mismatch: {tuple(actual.shape)} vs {tuple(ref.shape)}")
    if actual.numel() == 0:
        return 0
    a_bf = actual.detach().to(torch.bfloat16).contiguous()
    r_bf = ref.detach().to(device=actual.device, dtype=torch.bfloat16).contiguous()
    au = a_bf.view(torch.uint16).to(torch.int32)
    bu = r_bf.view(torch.uint16).to(torch.int32)
    a_ord = torch.where((au & 0x8000) != 0, 0x8000 - (au & 0x7FFF), au + 0x8000)
    b_ord = torch.where((bu & 0x8000) != 0, 0x8000 - (bu & 0x7FFF), bu + 0x8000)
    return int((a_ord - b_ord).abs().max().item())


def assert_bit_exact(
    actual: torch.Tensor,
    ref: torch.Tensor,
    *,
    msg: str = "",
    check_stride: bool = False,
) -> None:
    """Assert exact bit-level equality (dtype, shape, optional stride, and raw bits)."""
    prefix = f"{msg}: " if msg else ""
    if actual.dtype != ref.dtype:
        raise AssertionError(f"{prefix}dtype mismatch {actual.dtype} vs {ref.dtype}")
    if tuple(actual.shape) != tuple(ref.shape):
        raise AssertionError(f"{prefix}shape mismatch {tuple(actual.shape)} vs {tuple(ref.shape)}")
    if check_stride and tuple(actual.stride()) != tuple(ref.stride()):
        raise AssertionError(f"{prefix}stride mismatch {tuple(actual.stride())} vs {tuple(ref.stride())}")
    if actual.numel() == 0:
        return
    ref_dev = ref.to(actual.device) if ref.device != actual.device else ref
    av = _int_bit_view(actual.detach())
    rv = _int_bit_view(ref_dev.detach())
    if not torch.equal(av, rv):
        diff = int((av != rv).sum().item())
        raise AssertionError(
            f"{prefix}not bit-exact ({diff}/{av.numel()} differing elements, dtype={actual.dtype}, "
            f"shape={tuple(actual.shape)})"
        )


def assert_close(
    actual: torch.Tensor,
    ref: torch.Tensor,
    *,
    dtype: Any = None,
    rtol: float | None = None,
    atol: float | None = None,
    min_cos: float | None = None,
    max_rel_l2: float | None = None,
    max_row_rel_l2: float | None = None,
    bit_exact: bool = False,
    msg: str = "",
) -> None:
    """Verify finiteness and closeness (or bit-exactness) between ``actual`` and ``ref``."""
    prefix = f"{msg}: " if msg else ""
    if tuple(actual.shape) != tuple(ref.shape):
        raise AssertionError(f"{prefix}shape mismatch {tuple(actual.shape)} vs {tuple(ref.shape)}")
    if actual.numel() == 0:
        return

    ref_dev = ref.to(actual.device) if ref.device != actual.device else ref

    # Mandatory finiteness check for floating-point tensors (in float64 to avoid fp32 overflow).
    if actual.is_floating_point():
        af = actual.detach().to(torch.float64)
        if not bool(torch.isfinite(af).all()):
            raise AssertionError(
                f"{prefix}actual contains non-finite values "
                f"(nan={int(torch.isnan(af).sum())}, inf={int(torch.isinf(af).sum())})"
            )
    if ref_dev.is_floating_point():
        rf = ref_dev.detach().to(torch.float64)
        if not bool(torch.isfinite(rf).all()):
            raise AssertionError(
                f"{prefix}ref contains non-finite values "
                f"(nan={int(torch.isnan(rf).sum())}, inf={int(torch.isinf(rf).sum())})"
            )

    if bit_exact:
        assert_bit_exact(actual, ref_dev, msg=msg)
        return

    if not actual.is_floating_point():
        assert_bit_exact(actual, ref_dev, msg=msg)
        return

    spec = _DEFAULT_THRESHOLDS[_resolve_dtype_key(dtype, actual)]
    eff_rtol = spec.rtol if rtol is None else float(rtol)
    eff_atol = spec.atol if atol is None else float(atol)
    eff_min_cos = spec.min_cos if min_cos is None else float(min_cos)
    eff_max_rel_l2 = spec.max_rel_l2 if max_rel_l2 is None else float(max_rel_l2)
    eff_max_row_rel_l2 = (1.5 * eff_max_rel_l2) if max_row_rel_l2 is None else float(max_row_rel_l2)

    cos = cosine_sim(actual, ref_dev)
    rl2 = rel_l2(actual, ref_dev)

    if not (cos >= eff_min_cos):
        raise AssertionError(
            f"{prefix}cosine_sim={cos:.6f} < {eff_min_cos:.6f} (rel_l2={rl2:.4e})"
        )
    if not (rl2 <= eff_max_rel_l2):
        raise AssertionError(
            f"{prefix}rel_l2={rl2:.4e} > {eff_max_rel_l2:.4e} (cosine_sim={cos:.6f})"
        )

    if actual.dim() >= 2 and actual.shape[0] > 0:
        a2 = actual.detach().to(torch.float64).reshape(actual.shape[0], -1)
        r2 = ref_dev.detach().to(torch.float64).reshape(ref_dev.shape[0], -1)
        rn2 = r2.norm(dim=1)
        dn2 = (a2 - r2).norm(dim=1)
        row_err = torch.where(rn2 > 1e-12, dn2 / rn2.clamp_min(1e-12), dn2)
        worst_val = float(row_err.max().item())
        if not (worst_val <= eff_max_row_rel_l2):
            worst_row = int(row_err.argmax().item())
            raise AssertionError(
                f"{prefix}max_row_rel_l2={worst_val:.4e} > {eff_max_row_rel_l2:.4e} "
                f"at row={worst_row} (ref_norm={float(rn2[worst_row].item()):.4e}, "
                f"diff_norm={float(dn2[worst_row].item()):.4e}, cos={cos:.6f}, rel_l2={rl2:.4e})"
            )

    if eff_rtol is not None or eff_atol is not None:
        r_tol = 0.0 if eff_rtol is None else eff_rtol
        a_tol = 0.0 if eff_atol is None else eff_atol
        a64 = actual.detach().to(torch.float64)
        r64 = ref_dev.detach().to(torch.float64)
        if not torch.allclose(a64, r64, rtol=r_tol, atol=a_tol):
            diff = (a64 - r64).abs()
            max_abs = float(diff.max().item())
            max_idx = int(diff.argmax().item())
            a_val = float(a64.reshape(-1)[max_idx].item())
            r_val = float(r64.reshape(-1)[max_idx].item())
            raise AssertionError(
                f"{prefix}allclose failed (rtol={r_tol}, atol={a_tol}): "
                f"max_abs={max_abs:.4e} at flat_idx={max_idx} (actual={a_val:.6g}, ref={r_val:.6g}), "
                f"cos={cos:.6f}, rel_l2={rl2:.4e}"
            )


def assert_dequant_fp64_close(
    actual: torch.Tensor,
    ref_fp64: torch.Tensor,
    *,
    max_rel_l2: float = 0.015,
    max_row_rel_l2: float = 0.025,
    min_cosine: float = 0.9995,
    rtol: float | None = None,
    atol: float | None = None,
    msg: str = "",
) -> None:
    """Verify ``actual`` tightly matches an exact dequantized-FP64 reference.

    Eliminates quantization noise so tight global + per-row tolerances immediately catch
    kernel math, scale-layout, reduction-order, or single-row corruption bugs.
    """
    assert_close(
        actual,
        ref_fp64,
        dtype="mxfp8",
        rtol=rtol,
        atol=atol,
        min_cos=min_cosine,
        max_rel_l2=max_rel_l2,
        max_row_rel_l2=max_row_rel_l2,
        msg=msg,
    )


__all__ = [
    "assert_close",
    "assert_dequant_fp64_close",
    "assert_bit_exact",
    "cosine_sim",
    "rel_l2",
    "max_row_rel_l2",
    "max_bf16_ulp",
]
