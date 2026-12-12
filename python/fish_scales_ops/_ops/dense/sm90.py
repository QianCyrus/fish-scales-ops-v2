"""Isolated sm_90 (H200) dense block-FP8 GEMM launcher & router (migrated from _dense_sm90.py).

Enforces:
  - FSO_BATCH_INVARIANT=1 > FSO_SM90_DENSE_SPLITK=force precedence (with exact
    0.3.0 one-time stderr line)
  - Exact 0.3.0 1-WG & 2-WG in-cluster DSMEM split-K bands
  - Zero-copy activation scale views supporting both M-fastest (1, m_pad) and
    row-major (kb, 1) metadata over physical [K/128, align4(M)] storage
  - Full 0.3.0 fused bias / erf-GELU / residual epilogue on every route
  - Zero device synchronizations and CUDA-Graph capture safety from first call
"""
from __future__ import annotations

import functools
import os
import sys
from typing import Optional

import torch

from ..._core.buffers import dummy_u16
from ..._core.config import get_config, log_stderr
from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.fast_divmod import fast_divmod_u32_params
from ..._core.loader import get_kernel, get_tuning_table
from ..._core.plan import (
    ZERO_WORKSPACE,
    LaunchPlan,
    cached_planner,
    epilogue_label,
)
from ..._core.routing import quant_pdl_flag
from .._align import require_bf16_vector_aligned
from ..quant import quantize_1x128_contract, quantize_128x128
from .base import DenseBase, dense_pdl_flag

_SPLITK_MODE_RESOLVED: Optional[str] = None
_SPLITK_S_RESOLVED: Optional[int] = None


def _zero_k_dense_bf16(
    M: int,
    N: int,
    dev: torch.device,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    act_code: int,
) -> torch.Tensor:
    """Exact zero-GEMM result for K == 0 with optional bias / erf-GELU / residual."""
    if bias is None and residual is None:
        return torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
    with device_guard(dev):
        acc = torch.zeros((M, N), dtype=torch.float32, device=dev)
        if bias is not None:
            acc = acc + bias.to(torch.float32)
        if act_code == 1:
            acc = torch.nn.functional.gelu(acc, approximate="none")
        if residual is not None:
            acc = acc + residual.to(torch.float32)
        return acc.to(torch.bfloat16)


def _validate_sm90_scale_2d(
    t: torch.Tensor, rows: int, cols: int, op: str, name: str
) -> None:
    if t.dim() != 2 or int(t.shape[0]) != rows or int(t.shape[1]) != cols:
        raise RuntimeError(f"{name} must have shape [{rows}, {cols}]; got {list(t.shape)}")
    if t.numel() > 0:
        if any(sz > 1 and st == 0 for sz, st in zip(t.shape, t.stride())):
            raise ValueError(
                f"{op}: {name} cannot be a zero-stride broadcast view; "
                f"got shape={list(t.shape)}, stride={list(t.stride())}"
            )
        if t.untyped_storage().nbytes() < t.numel() * t.element_size():
            raise ValueError(
                f"{op}: {name} storage ({t.untyped_storage().nbytes()} B) is smaller than "
                f"required {t.numel() * t.element_size()} B for shape {list(t.shape)}"
            )


# Swap-AB kernels compiled from the per-stage SX TMA factory (kernels/sm90/dense_gemm.py::_SXTMA_SWAPAB_NAMES) take
# the 2D col-major [m_pad, kb] SA view; every other swap-AB kernel (bb8a72c design) takes the flat [kb * m_pad] SX.
_SXTMA_SWAPAB_NAMES = frozenset((
    "dense_bsfp8_gemm_swapab_64x40_s8_sm90",
    "dense_bsfp8_gemm_swapab_splitk2_th_t128_c5_s7_sm90",
    "dense_bsfp8_gemm_swapab_splitk2_th_t128_c6_s7_sm90",
    "dense_bsfp8_gemm_swapab_splitk2_th_t96_c3_s8_sm90",
))


# Large-K twins: restored kernel -> (twin built from the per-stage SX TMA factory, the twin's max_slice = main's value).
# The pickers switch to the twin only when the restored kernel's bb8a72c max_slice is exceeded.
_SXTMA_TWINS: dict[str, tuple[str, int]] = {
    "dense_bsfp8_gemm_swapab_64x16_s9_sm90": ("dense_bsfp8_gemm_swapab_64x16_s9_sxtma_sm90", 256),
    "dense_bsfp8_gemm_swapab_64x24_s8_sm90": ("dense_bsfp8_gemm_swapab_64x24_s8_sxtma_sm90", 256),
    "dense_bsfp8_gemm_swapab_64x32_s8_sm90": ("dense_bsfp8_gemm_swapab_64x32_s8_sxtma_sm90", 256),
    "dense_bsfp8_gemm_swapab_64x48_s6_sm90": ("dense_bsfp8_gemm_swapab_64x48_s6_sxtma_sm90", 256),
    "dense_bsfp8_gemm_swapab_64x64_s6_sm90": ("dense_bsfp8_gemm_swapab_64x64_s6_sxtma_sm90", 256),
    "dense_bsfp8_gemm_swapab_128x32_s6_sm90": ("dense_bsfp8_gemm_swapab_128x32_s6_sxtma_sm90", 256),
    "dense_bsfp8_gemm_swapab_splitk2_th_t112_c5_s7_sm90": ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c5_s7_sxtma_sm90", 64),
    "dense_bsfp8_gemm_swapab_splitk2_th_t64_c6_s8_sm90": ("dense_bsfp8_gemm_swapab_splitk2_th_t64_c6_s8_sxtma_sm90", 64),
    "dense_bsfp8_gemm_swapab_splitk2_th_t80_c6_s8_sm90": ("dense_bsfp8_gemm_swapab_splitk2_th_t80_c6_s8_sxtma_sm90", 64),
    "dense_bsfp8_gemm_swapab_splitk2_th_t96_c6_s8_sm90": ("dense_bsfp8_gemm_swapab_splitk2_th_t96_c6_s8_sxtma_sm90", 64),
    "dense_bsfp8_gemm_swapab_splitk2_th_t112_c6_s7_sm90": ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c6_s7_sxtma_sm90", 64),
    "dense_bsfp8_gemm_swapab_splitk2_wh_t64_c4_s7_sm90": ("dense_bsfp8_gemm_swapab_splitk2_wh_t64_c4_s7_sxtma_sm90", 64),
    "dense_bsfp8_gemm_swapab_splitk2_wh_t96_c4_s5_sm90": ("dense_bsfp8_gemm_swapab_splitk2_wh_t96_c4_s5_sxtma_sm90", 64),
    "dense_bsfp8_gemm_swapab_splitk2_wh_t112_c4_s4_sm90": ("dense_bsfp8_gemm_swapab_splitk2_wh_t112_c4_s4_sxtma_sm90", 64),
    "dense_bsfp8_gemm_swapab_splitk2_wh_t64_c5_s7_sm90": ("dense_bsfp8_gemm_swapab_splitk2_wh_t64_c5_s7_sxtma_sm90", 64),
    "dense_bsfp8_gemm_swapab_splitk2_wh_t80_c5_s6_sm90": ("dense_bsfp8_gemm_swapab_splitk2_wh_t80_c5_s6_sxtma_sm90", 64),
    "dense_bsfp8_gemm_swapab_splitk2_wh_t96_c5_s5_sm90": ("dense_bsfp8_gemm_swapab_splitk2_wh_t96_c5_s5_sxtma_sm90", 64),
    "dense_bsfp8_gemm_swapab_splitk2_wh_t112_c5_s4_sm90": ("dense_bsfp8_gemm_swapab_splitk2_wh_t112_c5_s4_sxtma_sm90", 64),
}


def _sxtma_twin(kname: str, kb_slice: int) -> Optional[str]:
    t = _SXTMA_TWINS.get(kname)
    return t[0] if (t is not None and kb_slice <= t[1]) else None


def _swapab_sx_arg(kname: str, sa_col: torch.Tensor, sx_flat: torch.Tensor) -> torch.Tensor:
    return sa_col if (kname in _SXTMA_SWAPAB_NAMES or kname.endswith("_sxtma_sm90")) else sx_flat


def _sm90_splitk_mode() -> str:
    """Resolve sm_90 split-K mode once per process with exact 0.3.0 precedence & stderr line."""
    global _SPLITK_MODE_RESOLVED
    if _SPLITK_MODE_RESOLVED is not None:
        return _SPLITK_MODE_RESOLVED

    cfg = get_config()
    raw = cfg.sm90_dense_splitk_raw
    fams = get_tuning_table(9)["families"]
    bi = (
        cfg.batch_invariant
        or (int(fams["dense_smallm"].get("batch_invariant", 0)) != 0)
        or (int(fams["dense_bsfp8"].get("batch_invariant", 0)) != 0)
    )

    if bi:
        if raw is not None and raw != "" and raw != "0":
            print(
                f"[fish_scales_ops] FSO_BATCH_INVARIANT=1 turns the sm_90 split-K route off; "
                f"FSO_SM90_DENSE_SPLITK={raw} is ignored",
                file=sys.stderr,
                flush=True,
            )
        _SPLITK_MODE_RESOLVED = "off"
        return _SPLITK_MODE_RESOLVED

    if raw is None or raw == "" or raw == "1":
        _SPLITK_MODE_RESOLVED = "rule"
    elif raw == "0":
        _SPLITK_MODE_RESOLVED = "off"
    elif raw == "force":
        _SPLITK_MODE_RESOLVED = "force"
    else:
        print(
            f"[fish_scales_ops] FSO_SM90_DENSE_SPLITK={raw} is not 0, 1 or force; using the default (1)",
            file=sys.stderr,
            flush=True,
        )
        _SPLITK_MODE_RESOLVED = "rule"
    return _SPLITK_MODE_RESOLVED


def _sm90_splitk_s_override() -> int:
    global _SPLITK_S_RESOLVED
    if _SPLITK_S_RESOLVED is not None:
        return _SPLITK_S_RESOLVED
    s = get_config().sm90_splitk_s
    if s < 0 or s > 4:
        print(
            f"[fish_scales_ops] FSO_SM90_SPLITK_S={s} is not in 1 .. 4; using the route's count",
            file=sys.stderr,
            flush=True,
        )
        s = 0
    _SPLITK_S_RESOLVED = s
    return _SPLITK_S_RESOLVED


def _sm90_sa_views(sx: torch.Tensor, m_pad: int, kb: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy (sa_col [m_pad, kb] stride (1, m_pad), sx_flat [kb*m_pad]) from either sm_90 layout.

    Rejects non-contiguous / row-sliced column-major scale tensors with an explicit
    ValueError instead of calling .contiguous() (which would silently transpose layout).
    """
    if sx.dim() == 2 and sx.stride(0) == 1 and (kb == 1 or sx.stride(1) == m_pad):
        sx_flat = sx.t().reshape(-1)
    elif sx.dim() == 2 and sx.is_contiguous():
        sx_flat = sx.view(-1)
    else:
        raise ValueError(
            f"fish_scales_ops::linear_fp8 (sm_90): sx must be contiguous [{m_pad}, {kb}] "
            f"(physical [K/128, m_pad] buffer from quantize_1x128) or tight column-major "
            f"[{m_pad}, {kb}] with stride (1, {m_pad}); got shape={list(sx.shape)}, "
            f"stride={list(sx.stride())}"
        )
    sa_col = sx_flat.as_strided((m_pad, kb), (1, m_pad))
    return sa_col, sx_flat


# -----------------------------------------------------------------------------
# Compiled AOT Tile Tables (must match build/manifest_sm90.py)
# -----------------------------------------------------------------------------

# (name, BM, BN, CM, CN, num_stages, two_sets)
_NORMAL_TILES: tuple[tuple[str, int, int, int, int, int, bool], ...] = (
    ("dense_bsfp8_gemm_16x160_c1x1_s10_sm90", 16, 160, 1, 1, 10, False),
    ("dense_bsfp8_gemm_32x160_c1x1_s8_sm90", 32, 160, 1, 1, 8, False),
    ("dense_bsfp8_gemm_64x32_c1x1_s16_2s_sm90", 64, 32, 1, 1, 16, True),
    ("dense_bsfp8_gemm_64x48_c1x1_s15_2s_sm90", 64, 48, 1, 1, 15, True),
    ("dense_bsfp8_gemm_64x64_c1x1_s13_2s_sm90", 64, 64, 1, 1, 13, True),
    ("dense_bsfp8_gemm_64x80_c1x1_s11_2s_sm90", 64, 80, 1, 1, 11, True),
    ("dense_bsfp8_gemm_64x96_c1x1_s10_2s_sm90", 64, 96, 1, 1, 10, True),
    ("dense_bsfp8_gemm_64x128_c1x1_s8_2s_sm90", 64, 128, 1, 1, 8, True),
    ("dense_bsfp8_gemm_64x128_c2x1_s8_2s_sm90", 64, 128, 2, 1, 8, True),
    ("dense_bsfp8_gemm_64x128_c1x2_s8_2s_sm90", 64, 128, 1, 2, 8, True),
    ("dense_bsfp8_gemm_64x160_c1x1_s7_sm90", 64, 160, 1, 1, 7, False),
    ("dense_bsfp8_gemm_64x192_c1x1_s6_sm90", 64, 192, 1, 1, 6, False),
    ("dense_bsfp8_gemm_128x32_c1x1_s8_sm90", 128, 32, 1, 1, 8, False),
    ("dense_bsfp8_gemm_128x64_c1x1_s8_sm90", 128, 64, 1, 1, 8, False),
    ("dense_bsfp8_gemm_128x64_c2x1_s8_sm90", 128, 64, 2, 1, 8, False),
    ("dense_bsfp8_gemm_128x64_c1x2_s8_sm90", 128, 64, 1, 2, 8, False),
    ("dense_bsfp8_gemm_128x80_c1x1_s7_sm90", 128, 80, 1, 1, 7, False),
    ("dense_bsfp8_gemm_128x96_c1x1_s7_sm90", 128, 96, 1, 1, 7, False),
    ("dense_bsfp8_gemm_128x128_c1x1_s5_sm90", 128, 128, 1, 1, 5, False),
    ("dense_bsfp8_gemm_128x128_c2x1_s5_sm90", 128, 128, 2, 1, 5, False),
    ("dense_bsfp8_gemm_128x128_c1x2_s5_sm90", 128, 128, 1, 2, 5, False),
    ("dense_bsfp8_gemm_128x160_c1x1_s5_sm90", 128, 160, 1, 1, 5, False),
    ("dense_bsfp8_gemm_128x160_c2x1_s5_sm90", 128, 160, 2, 1, 5, False),
    ("dense_bsfp8_gemm_128x160_c1x2_s5_sm90", 128, 160, 1, 2, 5, False),
    ("dense_bsfp8_gemm_128x192_c1x1_s4_sm90", 128, 192, 1, 1, 4, False),
    ("dense_bsfp8_gemm_128x192_c2x1_s4_sm90", 128, 192, 2, 1, 4, False),
    ("dense_bsfp8_gemm_128x192_c1x2_s4_sm90", 128, 192, 1, 2, 4, False),
    ("dense_bsfp8_gemm_256x128_c1x2_s3_sm90", 256, 128, 1, 2, 3, False),
)

_NOEPI_MAP: dict[str, str] = {
    "dense_bsfp8_gemm_64x64_c1x1_s13_2s_sm90": "dense_bsfp8_gemm_64x64_c1x1_s13_2s_noepi_sm90",
    "dense_bsfp8_gemm_64x80_c1x1_s11_2s_sm90": "dense_bsfp8_gemm_64x80_c1x1_s11_2s_noepi_sm90",
    "dense_bsfp8_gemm_64x96_c1x1_s10_2s_sm90": "dense_bsfp8_gemm_64x96_c1x1_s10_2s_noepi_sm90",
    "dense_bsfp8_gemm_64x128_c1x1_s8_2s_sm90": "dense_bsfp8_gemm_64x128_c1x1_s8_2s_noepi_sm90",
    "dense_bsfp8_gemm_64x128_c2x1_s8_2s_sm90": "dense_bsfp8_gemm_64x128_c2x1_s8_2s_noepi_sm90",
    "dense_bsfp8_gemm_128x32_c1x1_s8_sm90": "dense_bsfp8_gemm_128x32_c1x1_s8_noepi_sm90",
    "dense_bsfp8_gemm_128x64_c1x1_s8_sm90": "dense_bsfp8_gemm_128x64_c1x1_s8_noepi_sm90",
    "dense_bsfp8_gemm_128x64_c2x1_s8_sm90": "dense_bsfp8_gemm_128x64_c2x1_s8_noepi_sm90",
    "dense_bsfp8_gemm_128x64_c1x2_s8_sm90": "dense_bsfp8_gemm_128x64_c1x2_s8_noepi_sm90",
    "dense_bsfp8_gemm_128x80_c1x1_s7_sm90": "dense_bsfp8_gemm_128x80_c1x1_s7_noepi_sm90",
    "dense_bsfp8_gemm_128x96_c1x1_s7_sm90": "dense_bsfp8_gemm_128x96_c1x1_s7_noepi_sm90",
    "dense_bsfp8_gemm_128x128_c1x1_s5_sm90": "dense_bsfp8_gemm_128x128_c1x1_s5_noepi_sm90",
    "dense_bsfp8_gemm_128x128_c2x1_s5_sm90": "dense_bsfp8_gemm_128x128_c2x1_s5_noepi_sm90",
    "dense_bsfp8_gemm_128x128_c1x2_s5_sm90": "dense_bsfp8_gemm_128x128_c1x2_s5_noepi_sm90",
    "dense_bsfp8_gemm_128x160_c1x1_s5_sm90": "dense_bsfp8_gemm_128x160_c1x1_s5_noepi_sm90",
    "dense_bsfp8_gemm_128x160_c2x1_s5_sm90": "dense_bsfp8_gemm_128x160_c2x1_s5_noepi_sm90",
    "dense_bsfp8_gemm_128x192_c1x1_s4_sm90": "dense_bsfp8_gemm_128x192_c1x1_s4_noepi_sm90",
    "dense_bsfp8_gemm_128x192_c2x1_s4_sm90": "dense_bsfp8_gemm_128x192_c2x1_s4_noepi_sm90",
    "dense_bsfp8_gemm_256x128_c1x2_s3_sm90": "dense_bsfp8_gemm_256x128_c1x2_s3_noepi_sm90",
}

_BGELU_MAP: dict[str, str] = {
    "dense_bsfp8_gemm_128x128_c1x1_s5_sm90": "dense_bsfp8_gemm_128x128_c1x1_s5_bgelu_sm90",
}

_SPLITK1_MAP: dict[tuple[int, int, bool], str] = {
    # (BLOCK_T, C, two_cta) -> kernel name
    (16, 2, False): "dense_bsfp8_gemm_swapab_splitk_t16_c2_s8_sm90",
    (16, 3, False): "dense_bsfp8_gemm_swapab_splitk_t16_c3_s8_sm90",
    (16, 3, True):  "dense_bsfp8_gemm_swapab_splitk_t16_c3_s8_2cta_sm90",
    (16, 4, False): "dense_bsfp8_gemm_swapab_splitk_t16_c4_s8_sm90",
    (24, 2, False): "dense_bsfp8_gemm_swapab_splitk_t24_c2_s8_sm90",
    (24, 3, False): "dense_bsfp8_gemm_swapab_splitk_t24_c3_s8_sm90",
    (24, 3, True):  "dense_bsfp8_gemm_swapab_splitk_t24_c3_s8_2cta_sm90",
    (24, 4, False): "dense_bsfp8_gemm_swapab_splitk_t24_c4_s8_sm90",
    (32, 2, False): "dense_bsfp8_gemm_swapab_splitk_t32_c2_s8_sm90",
    (32, 3, False): "dense_bsfp8_gemm_swapab_splitk_t32_c3_s8_sm90",
    (32, 4, False): "dense_bsfp8_gemm_swapab_splitk_t32_c4_s8_sm90",
    (40, 2, False): "dense_bsfp8_gemm_swapab_splitk_t40_c2_s8_sm90",
    (40, 3, False): "dense_bsfp8_gemm_swapab_splitk_t40_c3_s8_sm90",
    (40, 4, False): "dense_bsfp8_gemm_swapab_splitk_t40_c4_s8_sm90",
    (48, 2, False): "dense_bsfp8_gemm_swapab_splitk_t48_c2_s6_sm90",
    (48, 3, False): "dense_bsfp8_gemm_swapab_splitk_t48_c3_s6_sm90",
    (48, 4, False): "dense_bsfp8_gemm_swapab_splitk_t48_c4_s6_sm90",
    (56, 2, False): "dense_bsfp8_gemm_swapab_splitk_t56_c2_s6_sm90",
    (56, 3, False): "dense_bsfp8_gemm_swapab_splitk_t56_c3_s6_sm90",
    (56, 4, False): "dense_bsfp8_gemm_swapab_splitk_t56_c4_s6_sm90",
    (64, 2, False): "dense_bsfp8_gemm_swapab_splitk_t64_c2_s6_sm90",
    (64, 3, False): "dense_bsfp8_gemm_swapab_splitk_t64_c3_s6_sm90",
    (64, 4, False): "dense_bsfp8_gemm_swapab_splitk_t64_c4_s6_sm90",
}

_SPLITK2_TH_MAP: dict[tuple[int, int], tuple[str, int]] = {
    # (BLOCK_T, C) -> (kernel_name, max_slice)
    (64, 3):  ("dense_bsfp8_gemm_swapab_splitk2_th_t64_c3_s8_sm90", 32),
    (80, 3):  ("dense_bsfp8_gemm_swapab_splitk2_th_t80_c3_s8_sm90", 32),
    (96, 3):  ("dense_bsfp8_gemm_swapab_splitk2_th_t96_c3_s8_sm90", 32),
    (112, 3): ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c3_s7_sm90", 28),
    (64, 4):  ("dense_bsfp8_gemm_swapab_splitk2_th_t64_c4_s8_sm90", 32),
    (96, 4):  ("dense_bsfp8_gemm_swapab_splitk2_th_t96_c4_s8_sm90", 32),
    (112, 4): ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c4_s7_sm90", 28),
    (64, 5):  ("dense_bsfp8_gemm_swapab_splitk2_th_t64_c5_s8_sm90", 32),
    (80, 5):  ("dense_bsfp8_gemm_swapab_splitk2_th_t80_c5_s8_sm90", 32),
    (96, 5):  ("dense_bsfp8_gemm_swapab_splitk2_th_t96_c5_s8_sm90", 32),
    (112, 5): ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c5_s7_sm90", 28),
    (128, 5): ("dense_bsfp8_gemm_swapab_splitk2_th_t128_c5_s7_sm90", 64),
    (64, 6):  ("dense_bsfp8_gemm_swapab_splitk2_th_t64_c6_s8_sm90", 32),
    (80, 6):  ("dense_bsfp8_gemm_swapab_splitk2_th_t80_c6_s8_sm90", 32),
    (96, 6):  ("dense_bsfp8_gemm_swapab_splitk2_th_t96_c6_s8_sm90", 32),
    (112, 6): ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c6_s7_sm90", 28),
    (128, 6): ("dense_bsfp8_gemm_swapab_splitk2_th_t128_c6_s7_sm90", 64),
}

_SPLITK2_WH_MAP: dict[tuple[int, int], tuple[str, int]] = {
    (64, 4):  ("dense_bsfp8_gemm_swapab_splitk2_wh_t64_c4_s7_sm90", 28),
    (96, 4):  ("dense_bsfp8_gemm_swapab_splitk2_wh_t96_c4_s5_sm90", 28),
    (112, 4): ("dense_bsfp8_gemm_swapab_splitk2_wh_t112_c4_s4_sm90", 28),
    (64, 5):  ("dense_bsfp8_gemm_swapab_splitk2_wh_t64_c5_s7_sm90", 28),
    (80, 5):  ("dense_bsfp8_gemm_swapab_splitk2_wh_t80_c5_s6_sm90", 28),
    (96, 5):  ("dense_bsfp8_gemm_swapab_splitk2_wh_t96_c5_s5_sm90", 28),
    (112, 5): ("dense_bsfp8_gemm_swapab_splitk2_wh_t112_c5_s4_sm90", 28),
}

_SWAPAB_C1_MAP: dict[tuple[int, int], tuple[str, int]] = {
    # (BLOCK_W, BLOCK_T) -> (kernel_name, max_slice)
    (64, 16):  ("dense_bsfp8_gemm_swapab_64x16_s9_sm90", 128),
    (64, 24):  ("dense_bsfp8_gemm_swapab_64x24_s8_sm90", 128),
    (64, 32):  ("dense_bsfp8_gemm_swapab_64x32_s8_sm90", 96),
    (64, 40):  ("dense_bsfp8_gemm_swapab_64x40_s8_sm90", 256),
    (64, 48):  ("dense_bsfp8_gemm_swapab_64x48_s6_sm90", 96),
    (64, 64):  ("dense_bsfp8_gemm_swapab_64x64_s6_sm90", 96),
    (128, 32): ("dense_bsfp8_gemm_swapab_128x32_s6_sm90", 96),
}


# -----------------------------------------------------------------------------
# Pure-Python Route Selection (cached per shape, zero GPU syncs)
# -----------------------------------------------------------------------------

def _splitk1_preferred_slices(
    N: int, K: int, sms: int, min_kb: int = 4, max_s: int = 4, ratio_num: int = 3, ratio_den: int = 4
) -> int:
    if sms <= 0 or N <= 0 or K <= 0 or (K & 127) != 0:
        return 0
    tiles = (N + 63) // 64
    kb = K >> 7
    if kb < min_kb:
        return 0
    for s in range(min(max_s, 4), 2, -1):
        if ratio_den * s * tiles <= ratio_num * sms and 2 * s <= kb:
            return s
    if max_s >= 3 and K > 4096 and 3 * tiles <= sms and kb >= 6:
        return 3
    if max_s >= 2 and 2 * tiles <= sms and kb >= max(4, min_kb):
        return 2
    return 0


def _splitk1_max_m(s: int, K: int) -> int:
    if K >= 8192:
        return 64
    if K >= 4096:
        return 56
    if K >= 2048 and s >= 3:
        return 40
    return 24


def _bucket_t_splitk1(M: int) -> int:
    for t in (16, 24, 32, 40, 48, 56, 64):
        if M <= t:
            return t
    return 64


def _pick_splitk2(
    M: int,
    N: int,
    K: int,
    sms: int,
    cap1: dict[int, int],
    mode: str,
    forced_s: int,
    swap_overridden: bool,
    smallm_m_max: int = 128,
    min_kb: int = 32,
    max_s: int = 6,
) -> Optional[tuple[str, int, int]]:
    """Exact 0.3.0 get_dense_splitk2_config rule -> (kname, block_w, splits) or None."""
    if mode != "rule" or swap_overridden:
        return None
    kb = K >> 7
    if not (56 < M <= smallm_m_max and kb >= min_kb and (K & 127) == 0 and (N & 7) == 0):
        return None
    best = None  # (wh, s, ctas)
    for wh in (False, True):
        bw = 128 if wh else 64
        tiles = (N + bw - 1) // bw
        for s in range(min(8, max_s + 2), 1, -1):
            if cap1.get(s, 0) < tiles or s * tiles > sms or 2 * s > kb:
                continue
            ctas = s * tiles
            if best is None or ctas > best[2]:
                best = (wh, s, ctas)
            break
    if best is None or 2 * best[2] < sms:
        return None
    wh, s, _ = best
    accept = (K >= 8192 and M <= 104) if wh else (s >= 5 or (s >= 3 and M <= 104))
    if not accept:
        return None

    if forced_s == 1:
        return None
    if forced_s >= 2:
        bw_check = 128 if wh else 64
        tiles_check = (N + bw_check - 1) // bw_check
        if cap1.get(forced_s, 0) < tiles_check or 2 * forced_s > kb:
            return None
        s = forced_s

    if wh:
        c = min(max(s, 4), min(5, max_s)) if s >= 4 else 0
        if c < 4:
            return None
        cand_ts = (64, 80, 96, 112) if c == 5 else (64, 96, 112)
        bt = next((t for t in cand_ts if M <= t), None)
        if bt is None:
            return None
        entry = _SPLITK2_WH_MAP.get((bt, c))
        if entry is None:
            return None
        kname, max_sl = entry
        kb_slice = (kb + c - 1) // c
        if kb_slice > max_sl:
            kname = _sxtma_twin(kname, kb_slice)
            if kname is None:
                return None
        return kname, 128, c

    # Token halves
    c = min(s, 6, max_s)
    if c < 3:
        return None
    cand_ts = (64, 80, 96, 112, 128) if c in (5, 6) else ((64, 96, 112) if c == 4 else (64, 80, 96, 112))
    bt = next((t for t in cand_ts if M <= t), None)
    if bt is None:
        return None
    entry = _SPLITK2_TH_MAP.get((bt, c))
    if entry is None:
        return None
    kname, max_sl = entry
    kb_slice = (kb + c - 1) // c
    if kb_slice > max_sl:
        kname = _sxtma_twin(kname, kb_slice)
        if kname is None:
            return None
    return kname, 64, c


def _pick_splitk1(
    M: int,
    N: int,
    K: int,
    sms: int,
    cap1: dict[int, int],
    cap2: dict[int, int],
    mode: str,
    forced_s: int,
    swap_overridden: bool,
    min_kb: int = 4,
    max_s: int = 4,
    ratio_num: int = 3,
    ratio_den: int = 4,
) -> Optional[tuple[str, int, int]]:
    """Exact 0.3.0 sm90_dense_splitk_route rule -> (kname, block_w=64, splits) or None."""
    if mode == "off" or (mode == "rule" and swap_overridden):
        return None
    if not (1 <= M <= 64 and (K & 127) == 0 and (N & 7) == 0):
        return None
    if forced_s == 1:
        return None

    kb = K >> 7
    tiles = (N + 63) // 64
    s = (
        forced_s
        if forced_s >= 2
        else _splitk1_preferred_slices(N, K, sms, min_kb=min_kb, max_s=max_s, ratio_num=ratio_num, ratio_den=ratio_den)
    )
    if s == 0 and mode == "force":
        s = 2
    if s < 2:
        return None

    bt = _bucket_t_splitk1(M)
    while s >= 2:
        if mode != "force" and M > _splitk1_max_m(s, K):
            return None
        if s > kb:
            if forced_s >= 2:
                return None
            s -= 1
            continue
        kb_slice = (kb + s - 1) // s
        if kb_slice > 64:
            if forced_s >= 2:
                return None
            s -= 1
            continue
        two_cta = False
        ok = tiles <= cap1.get(s, 0)
        if not ok and forced_s == 0 and bt <= 24 and s == 3 and tiles <= cap2.get(s, 0):
            two_cta = True
            ok = True
        if ok:
            kname = _SPLITK1_MAP.get((bt, s, two_cta))
            if kname is not None:
                return kname, 64, s
        if forced_s >= 2 or s <= 2:
            return None
        s -= 1
    return None


def _pick_swapab_c1(
    M: int, N: int, K: int, sms: int, swap_max_m: int, swap_bn: int, smallm_m_max: int = 128
) -> Optional[tuple[str, int, int]]:
    """Non-split-K persistent Swap-AB selector -> (kname, block_w, block_t) or None."""
    kb = K >> 7
    if (K & 127) != 0 or (N & 7) != 0:
        return None

    use = False
    if swap_max_m > 0:
        use = M <= swap_max_m
    elif M < 32 or (M == 32 and N < 16384):
        use = True
    elif 32 < M <= 64 and N <= 4224 and M <= 48:
        use = True
    elif 64 < M <= 96 and N <= 4224:
        use = True
    elif smallm_m_max < M <= smallm_m_max + 16 and N <= 4224 and K >= 4096:
        use = True

    if not use:
        return None

    # Choose weight rows (64 when 1-wave on SMs, matching 0.3.0 FH3 lever)
    tiles64 = (N + 63) // 64
    if swap_max_m > 0 and swap_bn in (16, 24, 32, 40, 48, 64):
        bw = 64
        bt = swap_bn
    elif M <= 32 and tiles64 <= sms:
        bw = 64
        bt = 16 if M <= 16 else (24 if M <= 24 else 32)
    elif M <= 32 and N <= 16384:
        bw = 128
        bt = 32
    elif tiles64 <= sms:
        bw = 64
        if swap_bn in (16, 24, 32, 40, 48, 64):
            bt = swap_bn
        else:
            bt = 0
            cands = (16, 24, 32, 40, 48, 64) if M > 96 else (16, 24, 32, 48, 64)
            for cand in cands:
                if tiles64 * ((M + cand - 1) // cand) <= sms:
                    bt = cand
                    break
            if bt == 0:
                return None
            if 2 * tiles64 * ((M + bt - 1) // bt) < sms and M > 32:
                return None
    elif swap_max_m > 0:
        bw = 64
        bt = 32
    else:
        return None

    entry = _SWAPAB_C1_MAP.get((bw, bt))
    if entry is None:
        return None
    kname, max_sl = entry
    if kb > max_sl:
        kname = _sxtma_twin(kname, kb)
        if kname is None:
            return None
    return kname, bw, bt


@functools.lru_cache(maxsize=4096)
def _pick_normal_cached(M: int, N: int, K: int, sms: int) -> tuple[str, int, int, int, int]:
    """DeepGEMM v2 L1/L2 + wave-efficiency cost model evaluated over compiled sm_90a tiles."""
    l2_bw = min(64 * sms, int(8e6 / 1.3e3))
    l1_bw = 128 * sms
    blocks_128x64 = ((M + 127) // 128) * ((N + 63) // 64)
    empty_128 = (128 - (M % 128)) % 128
    partial_128_heavy = (M < 1024) and (empty_128 >= 48)

    candidates: list[tuple[str, int, int, int, int, bool, int, int, float, bool]] = []
    min_2wg_waves = 1 << 30
    has_full_2wg_1wave = False

    for kname, bm, bn, cm, cn, _stages, two_sets in _NORMAL_TILES:
        # Narrow-M tiles (BM < 64) require M <= BM (single M tile, tm == 0)
        if bm < 64 and M > bm:
            continue
        # 2-WG 128x32 targets narrow-N shapes where 128x64 under-fills >= 75% of 1 wave
        if bm == 128 and bn == 32 and (M < 256 or 4 * blocks_128x64 >= 3 * sms):
            continue
        csize = cm * cn
        if csize > 1 and (sms % csize) != 0:
            continue
        tm_raw = (M + bm - 1) // bm
        tn_raw = (N + bn - 1) // bn
        tm = ((tm_raw + cm - 1) // cm) * cm
        tn = ((tn_raw + cn - 1) // cn) * cn
        # Never pad an odd 2-WG M-tile count up to cm=2 (wastes an entire row of tn dummy CTAs)
        if bm >= 128 and cm > 1 and tm > tm_raw:
            continue
        num_blocks = tm * tn
        num_waves = (num_blocks + sms - 1) // sms

        # Never cluster a 1-wave launch except:
        # 1) proven 64x128 c2x1 narrow-N mid-M rule (256 < M <= 384, K >= 4096)
        # 2) 0.3.0 jit_utils.cuh:427 128x64 c1x2 (multicast on A) at M >= 1024
        proven_c2x1_midm = (
            bm == 64 and bn == 128 and cm == 2 and 256 < M <= 384 and K >= 4096 and 4 * num_blocks >= 3 * sms
        )
        proven_1wave_128x64_c1x2 = (
            bm == 128
            and bn == 64
            and cn == 2
            and M >= 1024
            and tm == tm_raw
            and tn == tn_raw
            and 4 * num_blocks >= 3 * sms
        )
        if csize > 1 and num_waves <= 1 and not (proven_c2x1_midm or proven_1wave_128x64_c1x2):
            continue

        # On ultra-short K (< 1024, <= 7 k-blocks), multi-wave cluster DSMEM barrier & non-uniform wide-BN
        # epilogue overhead outweigh multicast/wide-N savings; unclustered UNIFORM_SB (128x128_c1x1_s5) wins.
        if K < 1024 and (csize > 1 or (bm >= 128 and (128 % bn) != 0 and (N % 128) == 0)):
            continue
        # On short K (<= 1280, <= 10 k-blocks) below M=1024, cluster launch/barrier overhead outweighs TMA multicast
        if csize > 1 and K <= 1280 and M < 1024:
            continue
        # At M > 512, 1-WG wide-N tiles (64x160/192) lose to 2-WG 128x* tiles (2x TC throughput/SM)
        if bm == 64 and bn >= 160 and M > 512:
            continue

        wave_eff = float(num_blocks) / float(num_waves * sms)
        # Gate 256x128_c1x2_s3 on M >= 1024 and high wave fill (wave_eff >= 0.85) or K >= 3072
        # so short-K mid-fill shapes stay on 5-stage 128x* tiles.
        if bm == 256 and (M < 1024 or (wave_eff < 0.85 and K < 3072)):
            continue

        if bm == 128 and M <= 64 and bn >= 160:
            # 16/32/64x160/192 avoids wasting WG1 on empty rows and gives 7-10 pipeline stages
            continue

        if bm >= 128:
            if num_waves < min_2wg_waves:
                min_2wg_waves = num_waves
            # bb8a72c rule (>= 75 % of one wave). cb8feed also counted 80..96-CTA 1-wave 128x64 launches
            # (5 * num_blocks >= 3 * sms), which moved qwen3-4b wo/down M=256 and wqkv / qwen3-30a3 wqkv M=128 from
            # 64x80 / 64x96 2s to 128x64_s8: 10-18 % slower on H200 (runs/perf/revert_sm90).
            if num_waves == 1 and 4 * num_blocks >= 3 * sms:
                has_full_2wg_1wave = True
        candidates.append((kname, bm, bn, cm, cn, two_sets, num_blocks, num_waves, wave_eff, proven_c2x1_midm))

    best_key = (1 << 62, 1)
    best = ("dense_bsfp8_gemm_128x128_c1x1_s5_sm90", 128, 128, 1, 1)

    for kname, bm, bn, cm, cn, two_sets, num_blocks, num_waves, wave_eff, proven_c2x1_midm in candidates:
        # When a 2-WG (bm >= 128) tile fills >= 75% of SMs in 1 wave (>= 1.5x active WGs vs 1-WG),
        # prefer 2-WG over 1-WG (bm == 64) unless 128-row tiling suffers heavy tail padding (>= 48 empty rows,
        # e.g. Audio Tower M=533, exact 0.3.0 Rule 5 use_dg2_dense_partial_block).
        allow_partial_64 = partial_128_heavy and two_sets and (4 * num_blocks >= 3 * sms)
        prefer_2wg_1wave = has_full_2wg_1wave and (
            M >= 256 or (96 < M <= 128 and empty_128 < 24 and K < 4096)
        )
        if bm == 64 and prefer_2wg_1wave and not (proven_c2x1_midm or allow_partial_64):
            continue

        l2_ab = K * (bm // cn + bn // cm)
        l1_ab = K * (bm + bn)
        l1_tc = K * (max(64, bm) + bn) + bm * bn * 2
        cd = bm * bn * 2
        l2_cycles = (l2_ab + cd) * num_blocks // l2_bw
        l1_cycles = (l1_ab + l1_tc + cd) * num_blocks // l1_bw
        cycles = int(float(max(l1_cycles, l2_cycles)) / wave_eff)

        if bm < 64 and num_waves == 1:
            # Exact 0.3.0 dg2_one_wave_tile priority: 16x160_s10 / 32x160_s8 for wide-N M<=32
            cycles = int(cycles * 0.85)
        elif bm == 64 and two_sets and (
            M <= 64 or (128 < M < 256) or allow_partial_64 or (M == 128 and K >= 8192)
        ):
            cycles = int(cycles * 0.94)

        # Prefer 2-WG (bm >= 128) over 1-WG (bm == 64) on equal-cycle / equal-wave ties
        key = (cycles, 0 if bm >= 128 else 1)
        if key < best_key:
            best_key = key
            best = (kname, bm, bn, cm, cn)

    # At 1024 <= M < 2048 on 128x160 s5 (8 M-tiles giving full L2 weight swizzle reuse),
    # unclustered c1x1 avoids <2-wave cross-CTA DSMEM empty-barrier skew & GPC cluster jitter
    # while preserving c2x1 TMA B-multicast at M >= 2048 (e.g. down 2048x2560x9728).
    _, bm_b, bn_b, cm_b, cn_b = best
    if bm_b == 128 and bn_b == 160 and (cm_b * cn_b) > 1 and 1024 <= M < 2048:
        best = ("dense_bsfp8_gemm_128x160_c1x1_s5_sm90", 128, 160, 1, 1)

    return best


@cached_planner(maxsize=4096)
def _plan_sm90_dense_cached(
    M: int,
    N: int,
    K: int,
    has_bias: bool,
    has_res: bool,
    act_code: int,
    mode: str,
    forced_s: int,
    sm90_swap_max_m: int,
    sm90_swap_bn: int,
    static_cfg: tuple,
) -> LaunchPlan:
    """Pure scalar-keyed cached SM90 LaunchPlan builder (single source of truth)."""
    (
        sms,
        cap1_items,
        cap2_items,
        smallm_m_max,
        bsfp8_min_kb,
        bsfp8_max_s,
        bsfp8_swz_log2,
        smallm_min_kb,
        smallm_max_s,
        smallm_ratio_num,
        smallm_ratio_den,
        pdl_smallm,
        pdl_bsfp8,
    ) = static_cfg
    cap1 = dict(cap1_items)
    cap2 = dict(cap2_items)
    swap_overridden = (sm90_swap_max_m > 0) or (sm90_swap_bn > 0)
    epi = epilogue_label(has_bias, has_res, act_code, quantized=False)

    # 1) 2-WG in-cluster DSMEM split-K (56 < M <= smallm_m_max, kb >= dense_bsfp8.splitk_min_k_blocks)
    pick2 = _pick_splitk2(
        M,
        N,
        K,
        sms,
        cap1,
        mode,
        forced_s,
        swap_overridden,
        smallm_m_max=smallm_m_max,
        min_kb=bsfp8_min_kb,
        max_s=bsfp8_max_s,
    )
    if pick2 is not None:
        kname, bw, splits = pick2
        tiles_w = (N + bw - 1) // bw
        grid_x = tiles_w * splits
        return LaunchPlan(
            arch="sm_90a",
            op_family="sm90.splitk2",
            kernel_id=kname,
            grid=(grid_x, 1, 1),
            cluster=(1, splits, 1),
            tile=(128, bw, 128),
            split_k=splits,
            input_layout="bsfp8_1x128_fp32_mfastest",
            output_layout="bf16_row_major",
            workspace=ZERO_WORKSPACE,
            pdl=bool(pdl_smallm),
            weights_ready=True,
            epilogue=epi,
            extra=(
                ("route", "splitk2"),
                ("pdl_flag", pdl_smallm),
            ),
        )

    # 2) 1-WG in-cluster DSMEM split-K (M <= 64)
    pick1 = _pick_splitk1(
        M,
        N,
        K,
        sms,
        cap1,
        cap2,
        mode,
        forced_s,
        swap_overridden,
        min_kb=smallm_min_kb,
        max_s=smallm_max_s,
        ratio_num=smallm_ratio_num,
        ratio_den=smallm_ratio_den,
    )
    if pick1 is not None:
        kname, bw, splits = pick1
        tiles_w = (N + bw - 1) // bw
        grid_x = tiles_w * splits
        return LaunchPlan(
            arch="sm_90a",
            op_family="sm90.splitk1",
            kernel_id=kname,
            grid=(grid_x, 1, 1),
            cluster=(1, splits, 1),
            tile=(64, bw, 128),
            split_k=splits,
            input_layout="bsfp8_1x128_fp32_mfastest",
            output_layout="bf16_row_major",
            workspace=ZERO_WORKSPACE,
            pdl=bool(pdl_smallm),
            weights_ready=True,
            epilogue=epi,
            extra=(
                ("route", "splitk1"),
                ("pdl_flag", pdl_smallm),
            ),
        )

    # 3) Non-split-K persistent multi-tile Swap-AB (C=1; bitwise identical to Normal WGMMA)
    pick_sw = _pick_swapab_c1(
        M, N, K, sms, sm90_swap_max_m, sm90_swap_bn, smallm_m_max=smallm_m_max
    )
    if pick_sw is not None:
        kname, bw, bt = pick_sw
        tiles_w = (N + bw - 1) // bw
        tiles_t = (M + bt - 1) // bt
        total_tiles = tiles_w * tiles_t
        max_ctas = (sms * 2) if (bw == 64 and bt <= 32) else sms
        grid_x = min(total_tiles, max_ctas)
        tt_mul, tt_sh1, tt_sh2 = fast_divmod_u32_params(tiles_t)
        return LaunchPlan(
            arch="sm_90a",
            op_family="sm90.swapab",
            kernel_id=kname,
            grid=(grid_x, 1, 1),
            cluster=(1, 1, 1),
            tile=(bt, bw, 128),
            split_k=1,
            input_layout="bsfp8_1x128_fp32_mfastest",
            output_layout="bf16_row_major",
            workspace=ZERO_WORKSPACE,
            pdl=bool(pdl_smallm),
            weights_ready=True,
            epilogue=epi,
            extra=(
                ("route", "swapab"),
                ("pdl_flag", pdl_smallm),
                ("tiles_t", tiles_t),
                ("tt_mul", tt_mul),
                ("tt_sh1", tt_sh1),
                ("tt_sh2", tt_sh2),
            ),
        )

    # 4) Normal persistent warp-specialized WGMMA
    kname, bm, bn, cm, cn = _pick_normal_cached(M, N, K, sms)
    if not (has_bias or has_res or act_code):
        kname = _NOEPI_MAP.get(kname, kname)
    elif (not has_res) and act_code != 0:
        kname = _BGELU_MAP.get(kname, kname)
    csize = cm * cn
    tiles_m_raw = (M + bm - 1) // bm
    tiles_n_raw = (N + bn - 1) // bn
    tiles_m = ((tiles_m_raw + cm - 1) // cm) * cm
    tiles_n = ((tiles_n_raw + cn - 1) // cn) * cn
    c_tiles_m = tiles_m // cm
    c_tiles_n = tiles_n // cn
    total_clusters = c_tiles_m * c_tiles_n
    max_clusters = cap1.get(csize, sms // csize) if csize > 1 else sms
    grid_x = min(total_clusters, max_clusters) * csize

    group_on_n = cn > 1
    primary = c_tiles_n if group_on_n else c_tiles_m
    secondary = c_tiles_m if group_on_n else c_tiles_n
    if primary <= 1:
        swz_log2 = 0
        swz_w = 1
    else:
        # Exact DeepGEMM v2 scheduler/gemm.cuh get_num_1d_blocks_per_group():
        # pick 8 or 16 blocks along the grouped axis to minimize L2 working set.
        base_swz = 1 << max(0, bsfp8_swz_log2)
        if group_on_n:
            u8 = base_swz * bn + ((sms + base_swz - 1) // base_swz) * bm
            u16 = (2 * base_swz) * bn + ((sms + 2 * base_swz - 1) // (2 * base_swz)) * bm
            c_div = cn
        else:
            u8 = base_swz * bm + ((sms + base_swz - 1) // base_swz) * bn
            u16 = (2 * base_swz) * bm + ((sms + 2 * base_swz - 1) // (2 * base_swz)) * bn
            c_div = cm
        cand_blocks = base_swz if u8 <= u16 else (2 * base_swz)
        swz_w = max(1, cand_blocks // c_div)
        if primary < swz_w and (primary & (primary - 1)) == 0:
            swz_w = primary
        swz_log2 = swz_w.bit_length() - 1
    grp_tiles = swz_w * secondary
    last_w = (primary % swz_w) or swz_w
    grp_mul, grp_sh1, grp_sh2 = fast_divmod_u32_params(grp_tiles)
    last_mul, last_sh1, last_sh2 = fast_divmod_u32_params(last_w)

    return LaunchPlan(
        arch="sm_90a",
        op_family="sm90.normal",
        kernel_id=kname,
        grid=(grid_x, 1, 1),
        cluster=(cm, cn, 1),
        tile=(bm, bn, 128),
        split_k=1,
        input_layout="bsfp8_1x128_fp32_mfastest",
        output_layout="bf16_row_major",
        workspace=ZERO_WORKSPACE,
        pdl=bool(pdl_bsfp8),
        weights_ready=True,
        epilogue=epi,
        extra=(
            ("route", "normal"),
            ("pdl_flag", pdl_bsfp8),
            ("swz_log2", swz_log2),
            ("grp_tiles", grp_tiles),
            ("grp_mul", grp_mul),
            ("grp_sh1", grp_sh1),
            ("grp_sh2", grp_sh2),
            ("last_w", last_w),
            ("last_mul", last_mul),
            ("last_sh1", last_sh1),
            ("last_sh2", last_sh2),
        ),
    )


def plan_sm90_dense(
    M: int,
    N: int,
    K: int,
    *,
    ctx: DeviceContext,
    has_bias: bool = False,
    has_res: bool = False,
    act_code: int = 0,
) -> LaunchPlan:
    """Return the cached SM90 LaunchPlan for (M, N, K, epilogue)."""
    cfg = get_config()
    tuning = get_tuning_table(9)
    smallm_m_max = int(tuning["host_family_select"]["smallm_m_max"])
    smallm_cfg = tuning["families"]["dense_smallm"]
    bsfp8_cfg = tuning["families"]["dense_bsfp8"]
    cap1, cap2 = ctx.sm90_cluster_caps()
    static_cfg = (
        max(1, int(ctx.sm_count)),
        tuple(sorted(cap1.items())),
        tuple(sorted(cap2.items())),
        smallm_m_max,
        int(bsfp8_cfg["splitk_min_k_blocks"]),
        int(bsfp8_cfg["splitk_max_s"]),
        int(bsfp8_cfg.get("raster_swizzle_log2", 3)),
        int(smallm_cfg["splitk_min_k_blocks"]),
        int(smallm_cfg["splitk_max_s"]),
        int(smallm_cfg["splitk_tile_ratio_num"]),
        max(1, int(smallm_cfg["splitk_tile_ratio_den"])),
        dense_pdl_flag(smallm_cfg),
        dense_pdl_flag(bsfp8_cfg),
    )
    return _plan_sm90_dense_cached(
        int(M),
        int(N),
        int(K),
        bool(has_bias),
        bool(has_res),
        int(act_code),
        _sm90_splitk_mode(),
        _sm90_splitk_s_override(),
        int(cfg.sm90_swap_max_m),
        int(cfg.sm90_swap_bn),
        static_cfg,
    )


def launch_sm90_dense_fp8(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    has_bias: int,
    has_res: int,
    act_code: int,
    M: int,
    N: int,
    K: int,
    ctx: DeviceContext,
) -> torch.Tensor:
    if (N & 7) != 0:
        raise ValueError(
            f"fish_scales_ops::linear_fp8 (sm_90): N = {N} must be a multiple of 8 "
            "(16-byte TMA output row stride alignment)"
        )
    dev = x_fp8.device
    m_pad = (M + 3) & ~3
    kb = K >> 7

    sa_col, sx_flat = _sm90_sa_views(sx, m_pad, kb)
    sw_flat = sw.contiguous().view(-1)
    b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else dummy_u16(dev)
    r_u16 = residual.view(torch.uint16).view(-1) if residual is not None else dummy_u16(dev)
    y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)

    lp = plan_sm90_dense(
        M,
        N,
        K,
        ctx=ctx,
        has_bias=(has_bias != 0),
        has_res=(has_res != 0),
        act_code=act_code,
    )
    kname = lp.kernel_id
    grid_x = lp.grid[0]
    route = lp.extra[0][1]
    pdl_flag = lp.extra[1][1]

    if route in ("splitk2", "splitk1"):
        log_stderr(f"sm90.dense route={route} k={kname} M={M} N={N} K={K} grid={grid_x}")
        with device_guard(dev):
            get_kernel(kname, 9)(
                w_fp8, x_fp8, sw_flat, _swapab_sx_arg(kname, sa_col, sx_flat), b_u16, r_u16, y,
                M, N, K, m_pad, grid_x,
                1, 0, 0, 0,
                has_bias, has_res, act_code, pdl_flag,
            )
        return y

    if route == "swapab":
        tiles_t = lp.extra[2][1]
        tt_mul = lp.extra[3][1]
        tt_sh1 = lp.extra[4][1]
        tt_sh2 = lp.extra[5][1]
        log_stderr(f"sm90.dense route=swapab k={kname} M={M} N={N} K={K} grid={grid_x}")
        with device_guard(dev):
            get_kernel(kname, 9)(
                w_fp8, x_fp8, sw_flat, _swapab_sx_arg(kname, sa_col, sx_flat), b_u16, r_u16, y,
                M, N, K, m_pad, grid_x,
                tiles_t, tt_mul, tt_sh1, tt_sh2,
                has_bias, has_res, act_code, pdl_flag,
            )
        return y

    swz_log2 = lp.extra[2][1]
    grp_tiles = lp.extra[3][1]
    grp_mul = lp.extra[4][1]
    grp_sh1 = lp.extra[5][1]
    grp_sh2 = lp.extra[6][1]
    last_w = lp.extra[7][1]
    last_mul = lp.extra[8][1]
    last_sh1 = lp.extra[9][1]
    last_sh2 = lp.extra[10][1]
    log_stderr(f"sm90.dense route=normal k={kname} M={M} N={N} K={K} grid={grid_x} swz={swz_log2}")
    with device_guard(dev):
        get_kernel(kname, 9)(
            x_fp8, w_fp8, sa_col, sw_flat, b_u16, r_u16, y,
            M, N, K, grid_x, swz_log2,
            grp_tiles, grp_mul, grp_sh1, grp_sh2,
            last_w, last_mul, last_sh1, last_sh2,
            has_bias, has_res, act_code, pdl_flag,
        )
    return y


class DenseSM90(DenseBase):
    """Hopper (sm_90a) dense block-FP8 GEMM launcher."""

    def __init__(self, ctx: DeviceContext) -> None:
        super().__init__(ctx)
        tuning = get_tuning_table(9)
        smallm_m_max = int(tuning["host_family_select"]["smallm_m_max"])
        smallm_cfg = tuning["families"]["dense_smallm"]
        bsfp8_cfg = tuning["families"]["dense_bsfp8"]
        cap1, cap2 = ctx.sm90_cluster_caps()
        pdl_sm = 1 if int(smallm_cfg.get("pdl_enabled", 1)) != 0 else 0
        pdl_bs = 1 if int(bsfp8_cfg.get("pdl_enabled", 1)) != 0 else 0
        base_fields = (
            max(1, int(ctx.sm_count)),
            tuple(sorted(cap1.items())),
            tuple(sorted(cap2.items())),
            smallm_m_max,
            int(bsfp8_cfg["splitk_min_k_blocks"]),
            int(bsfp8_cfg["splitk_max_s"]),
            int(bsfp8_cfg.get("raster_swizzle_log2", 3)),
            int(smallm_cfg["splitk_min_k_blocks"]),
            int(smallm_cfg["splitk_max_s"]),
            int(smallm_cfg["splitk_tile_ratio_num"]),
            max(1, int(smallm_cfg["splitk_tile_ratio_den"])),
        )
        self._static_pdl_on = base_fields + (pdl_sm, pdl_bs)
        self._static_pdl_off = base_fields + (0, 0)

    def plan(
        self,
        M: int,
        N: int,
        K: int,
        *,
        dtype: str = "bsfp8",
        has_bias: bool = False,
        has_res: bool = False,
        act_code: int = 0,
        quantized: bool = False,
        bf16x: bool = False,
        weights_ready: bool = True,
    ) -> LaunchPlan:
        del dtype, quantized, bf16x, weights_ready
        cfg = get_config()
        return _plan_sm90_dense_cached(
            M,
            N,
            K,
            has_bias,
            has_res,
            act_code,
            _sm90_splitk_mode(),
            _sm90_splitk_s_override(),
            cfg.sm90_swap_max_m,
            cfg.sm90_swap_bn,
            self._static_pdl_on if cfg.pdl_enabled else self._static_pdl_off,
        )

    def linear_fp8(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sx: torch.Tensor,
        sw: torch.Tensor,
        bias: Optional[torch.Tensor],
        residual: Optional[torch.Tensor],
        has_bias: int,
        has_res: int,
        act_code: int,
        M: int,
        N: int,
        K: int,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_fp8"
        dev = x_fp8.device
        if sx.dtype != torch.float32 or sw.dtype != torch.float32:
            raise ValueError(
                "linear_fp8 on sm_90 takes FP32 scales from quantize_1x128_fp8 / quantize_128x128_fp8; "
                f"got sx {sx.dtype} and sw {sw.dtype}. The int32 pre-packed scales are the Blackwell "
                "(sm_100/103, sm_120/121) layout."
            )
        if w_fp8.device != dev or sx.device != dev or sw.device != dev:
            raise RuntimeError(f"{op}: all tensors must be on {dev}")
        if (N & 7) != 0:
            raise ValueError(
                f"fish_scales_ops::linear_fp8 (sm_90): N = {N} must be a multiple of 8 "
                "(16-byte TMA output row stride alignment)"
            )
        m_pad = ((M + 3) // 4) * 4
        n_blocks = (N + 127) // 128
        k_blocks = K // 128
        _validate_sm90_scale_2d(sx, m_pad, k_blocks, op, "sx")
        _validate_sm90_scale_2d(sw, n_blocks, k_blocks, op, "sw")
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if K == 0:
            return _zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
        return launch_sm90_dense_fp8(
            x_fp8, w_fp8, sx, sw, bias, residual, has_bias, has_res, act_code, M, N, K, self.ctx
        )

    def linear_qx(
        self,
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        sw: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        act: int = 0,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_qx"
        M, N, K, has_bias, has_res, act_code = self._validate_linear_qx_operands(
            op, x_bf16, w_fp8, sw, bias, residual, act
        )
        dev = x_bf16.device
        if w_fp8.device != dev or sw.device != dev:
            raise RuntimeError(f"{op}: all tensors must be on {dev}")
        if (N & 7) != 0:
            raise ValueError(
                f"fish_scales_ops::linear_qx (sm_90): N = {N} must be a multiple of 8 "
                "(16-byte TMA output row stride alignment)"
            )
        n_blocks = (N + 127) // 128
        k_blocks = K // 128
        _validate_sm90_scale_2d(sw, n_blocks, k_blocks, op, "sw")
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if K == 0:
            return _zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
        x_q, sx = quantize_1x128_contract(x_bf16)
        return launch_sm90_dense_fp8(
            x_q, w_fp8, sx, sw, bias, residual, has_bias, has_res, act_code, M, N, K, self.ctx
        )

    def linear_bf16(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        M: int,
        N: int,
        K: int,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_bf16"
        require_bf16_vector_aligned(x, M, K, 4, op, "x")
        dev = x.device
        if w.device != dev:
            raise RuntimeError(f"{op}: x and w must be on {dev}")
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if K == 0:
            return torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
        if K % 128 != 0:
            raise RuntimeError(f"{op}: K must be a multiple of 128 on sm_90; got K={K}")
        x_q, sx = quantize_1x128_contract(x)
        w_q, sw = quantize_128x128(w, False)
        return launch_sm90_dense_fp8(x_q, w_q, sx, sw, None, None, 0, 0, 0, M, N, K, self.ctx)


# =============================================================================
# S2 (H200 dense SwiGLU; spec ~/fso-work/opt/specs/S2-h200-fused-swiglu.md r3, sections 2.5, 6.1):
#   - select_dense_swiglu_route: does the fused dual-box gate/up + SiLU * up + 1x128 FP8 kernel take (M, I, K)?
#   - launch_sm90_dense_swiglu: that kernel (or its bf16 "pair" debug variant) on a pre-quantized x;
#   - launch_sm90_silu_mul_quantize_1x128: the standalone SiLU * up + 1x128 FP8 quantize with the same numerics.
# keel's C++ port (kernels/fso/v2/fso_v2_sm90.cc) mirrors every function here line by line (fso_v2_check enforces it).
# =============================================================================

# BLOCK_N -> kernel (4 stages: the fastest of 2..6 on H200 for both BLOCK_N, runs/perf/s2a/dev/stage_dev4.jsonl)
_SWIGLU_KERNELS: dict[int, str] = {
    16: "dense_bsfp8_gemm_swapab_swiglu_128x16_s4_sm90",
    32: "dense_bsfp8_gemm_swapab_swiglu_128x32_s4_sm90",
}
_SWIGLU_PAIR_KERNELS: dict[int, str] = {
    16: "dense_bsfp8_gemm_swapab_pair_128x16_s4_sm90",
    32: "dense_bsfp8_gemm_swapab_pair_128x32_s4_sm90",
}
# TMA L2 hint of the streamed weights: EVICT_FIRST (the MoE swap-AB value for BLOCK_N <= 32).
_SWIGLU_W_CACHE_POLICY = 0x12F0000000000000
# keel run_silu_mul_quantize_internal (kernels/fso/fso_api.cu): the tanh form and the half-warp mapping from m >= 32,
# streaming gu loads from m >= 512. silu_form changes the result (it must equal keel's); the other two are speed only.
_SILU_TANH_MIN_M = 32
_SILU_HALF_WARP_MIN_M = 32
_SILU_STREAM_MIN_M = 512
_SILU_THREADS = 256
_SWIGLU_TRIGGER_RESOLVED: Optional[int] = None


def silu_form_for_m(M: int) -> int:
    """keel's SiLU form at this M: 0 = exp form (M < 32), 1 = tanh form (M >= 32)."""
    return 0 if M < _SILU_TANH_MIN_M else 1


def swiglu_trigger_mode() -> int:
    """PDL trigger of the fused kernel: FSO_SM90_SWIGLU_TRIGGER = 0 never (default), 1 right after the wait, 2 after
    the producer's last TMA load; any other value is 0 with a one-time stderr line. FSO_SM90_SWIGLU_WPREF=1 adds bit 2
    (the producer issues its first stages' weight tiles before its wait). Resolved once per process."""
    global _SWIGLU_TRIGGER_RESOLVED
    if _SWIGLU_TRIGGER_RESOLVED is not None:
        return _SWIGLU_TRIGGER_RESOLVED
    raw = os.environ.get("FSO_SM90_SWIGLU_TRIGGER")
    mode = 0
    if raw:
        if raw in ("0", "1", "2"):
            mode = int(raw)
        else:
            print(
                f"[fish_scales_ops] FSO_SM90_SWIGLU_TRIGGER={raw} is not 0, 1 or 2; using 0",
                file=sys.stderr,
                flush=True,
            )
    if os.environ.get("FSO_SM90_SWIGLU_WPREF") == "1":
        mode |= 4  # trigger bit 2: W prefetch before the producer's wait (A/B option, spec section 2.3)
    _SWIGLU_TRIGGER_RESOLVED = mode
    return mode


def select_dense_swiglu_route(sm_count: int, M: int, I: int, K: int, tuned: dict) -> tuple[bool, int, int]:
    """(fused, block_n, silu_form) for gate_up [2I, K] at M tokens (spec section 6.1, pure, zero GPU syncs).

    Fused iff I % 128 == 0, K % 128 == 0, and the tile count (I/128) * ceil(M / BLOCK_N) (BLOCK_N = 16 for M <= 16,
    32 above) is at most one wave (one tile per CTA) and at least tuned dense_bsfp8.swiglu_min_tiles_pct % of the SMs.
    silu_form is keel's for this M either way (the standalone SiLU kernel of the unfused path uses it too)."""
    silu_form = silu_form_for_m(M)
    if M <= 0 or I <= 0 or K <= 0 or (I & 127) != 0 or (K & 127) != 0:
        return False, 0, silu_form
    block_n = 16 if M <= 16 else 32
    tiles = (I >> 7) * ((M + block_n - 1) // block_n)
    sms = max(1, int(sm_count))
    min_pct = int(tuned.get("swiglu_min_tiles_pct", 50))
    if tiles > sms or 100 * tiles < min_pct * sms:
        return False, 0, silu_form
    return True, block_n, silu_form


def launch_sm90_dense_swiglu(
    x_fp8: torch.Tensor,
    sx: torch.Tensor,
    w_fp8: torch.Tensor,
    sw: torch.Tensor,
    M: int,
    I: int,
    K: int,
    ctx: DeviceContext,
    block_n: int,
    silu_form: int,
    trigger: int,
    fused: bool = True,
):
    """Fused: (hq [M, I] e4m3, hs [m_pad, I/128] f32 with strides (1, m_pad) over the [I/128][m_pad] scale storage,
    the M-fastest view fso.dense.quantize_activation returns (activation contract v1: hs[m, j] is the scale of row m,
    group j; fso.dense.linear(hq, w, x_scale=hs) accepts it). fused=False: the bf16 gate | up [M, 2I] of the same
    mainloop (debug)."""
    dev = x_fp8.device
    m_pad = (M + 3) & ~3
    kb = K >> 7
    n_blocks = I >> 7
    sa_col, _sx_flat = _sm90_sa_views(sx, m_pad, kb)
    sw_flat = sw.contiguous().view(-1)
    total = n_blocks * ((M + block_n - 1) // block_n)
    grid_x = max(1, min(max(1, ctx.sm_count), total))
    pdl = dense_pdl_flag(get_tuning_table(9)["families"]["dense_bsfp8"])
    if fused:
        kname = _SWIGLU_KERNELS[block_n]
        out = torch.empty((M, I), dtype=torch.float8_e4m3fn, device=dev)
        sd = torch.empty((n_blocks * m_pad,), dtype=torch.float32, device=dev)
        hs = sd.view(n_blocks, m_pad).t()
    else:
        kname = _SWIGLU_PAIR_KERNELS[block_n]
        out = torch.empty((M, 2 * I), dtype=torch.bfloat16, device=dev)
        hs = None
        sd = torch.empty((1,), dtype=torch.float32, device=dev)
    log_stderr(f"sm90.dense route=swiglu k={kname} M={M} I={I} K={K} grid={grid_x} silu_form={silu_form} "
               f"trigger={trigger}")
    with device_guard(dev):
        get_kernel(kname, 9)(
            w_fp8, x_fp8, sw_flat, sa_col, out, sd,
            M, I, K, m_pad, grid_x, silu_form, trigger, _SWIGLU_W_CACHE_POLICY, pdl,
        )
    return (out, hs) if fused else out


def launch_sm90_silu_mul_quantize_1x128(
    gu: torch.Tensor,
    M: int,
    I: int,
    silu_form: int,
    ctx: DeviceContext,
) -> tuple[torch.Tensor, torch.Tensor]:
    """gu [M, 2I] bf16 (gate | up) -> (xq [M, I] e4m3, sx [m_pad, I/128] f32 with strides (1, m_pad) over the
    [I/128][m_pad] storage: the M-fastest view of activation contract v1, as fso.dense.quantize_activation returns)."""
    dev = gu.device
    m_pad = (M + 3) & ~3
    k_groups = I >> 7
    xq = torch.empty((M, I), dtype=torch.float8_e4m3fn, device=dev)
    sx_flat = torch.empty((k_groups * m_pad,), dtype=torch.float32, device=dev)
    sx = sx_flat.view(k_groups, m_pad).t()
    if M == 0:
        return xq, sx
    groups = m_pad * k_groups
    half_warp = 1 if M >= _SILU_HALF_WARP_MIN_M else 0
    if half_warp:
        grid_x = min(2048, (groups + 15) // 16)
    else:
        grid_x = (groups + 7) // 8
    stream_ld = 1 if M >= _SILU_STREAM_MIN_M else 0
    kg_mul, kg_slo, kg_shi = fast_divmod_u32_params(k_groups)
    pdl = quant_pdl_flag(9)
    with device_guard(dev):
        get_kernel("silu_mul_quantize_1x128_sm90", 9)(
            gu.view(-1).view(torch.uint32),
            xq.view(-1).view(torch.uint32),
            sx_flat,
            M, I, m_pad, silu_form, half_warp, stream_ld, kg_mul, kg_slo, kg_shi, grid_x, pdl,
        )
    return xq, sx
