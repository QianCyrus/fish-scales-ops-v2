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
import sys
from typing import Optional

import torch

from ..._core.buffers import dummy_u16
from ..._core.config import get_config, log_stderr
from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.fast_divmod import fast_divmod_u32_params
from ..._core.loader import get_kernel, get_tuning_table
from .._align import require_bf16_vector_aligned
from ..quant import quantize_1x128_contract, quantize_128x128
from .base import DenseBase

_SPLITK_MODE_RESOLVED: Optional[str] = None
_SPLITK_S_RESOLVED: Optional[int] = None


def _sm90_splitk_mode() -> str:
    """Resolve sm_90 split-K mode once per process with exact 0.3.0 precedence & stderr line."""
    global _SPLITK_MODE_RESOLVED
    if _SPLITK_MODE_RESOLVED is not None:
        return _SPLITK_MODE_RESOLVED

    cfg = get_config()
    raw = cfg.sm90_dense_splitk_raw
    fam_cfg = get_tuning_table(9)["families"]["dense_smallm"]
    bi = cfg.batch_invariant or (int(fam_cfg.get("batch_invariant", 0)) != 0)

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
    """Zero-copy (sa_col [m_pad, kb] stride (1, m_pad), sx_flat [kb*m_pad]) from either sm_90 layout."""
    if sx.dim() == 2 and sx.stride(0) == 1 and (kb == 1 or sx.stride(1) == m_pad):
        sx_flat = sx.t().reshape(-1)
    else:
        sx_flat = sx.contiguous().view(-1)
    sa_col = sx_flat.view(kb, m_pad).t()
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
    (128, 5): ("dense_bsfp8_gemm_swapab_splitk2_th_t128_c5_s6_sm90", 28),
    (64, 6):  ("dense_bsfp8_gemm_swapab_splitk2_th_t64_c6_s8_sm90", 32),
    (80, 6):  ("dense_bsfp8_gemm_swapab_splitk2_th_t80_c6_s8_sm90", 32),
    (96, 6):  ("dense_bsfp8_gemm_swapab_splitk2_th_t96_c6_s8_sm90", 32),
    (112, 6): ("dense_bsfp8_gemm_swapab_splitk2_th_t112_c6_s7_sm90", 28),
    (128, 6): ("dense_bsfp8_gemm_swapab_splitk2_th_t128_c6_s6_sm90", 28),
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
    (64, 48):  ("dense_bsfp8_gemm_swapab_64x48_s6_sm90", 96),
    (64, 64):  ("dense_bsfp8_gemm_swapab_64x64_s6_sm90", 96),
    (128, 32): ("dense_bsfp8_gemm_swapab_128x32_s6_sm90", 96),
}


# -----------------------------------------------------------------------------
# Pure-Python Route Selection (cached per shape, zero GPU syncs)
# -----------------------------------------------------------------------------

def _splitk1_preferred_slices(N: int, K: int, sms: int) -> int:
    if sms <= 0 or N <= 0 or K <= 0 or (K & 127) != 0:
        return 0
    tiles = (N + 63) // 64
    kb = K >> 7
    for s in (4, 3):
        if 4 * s * tiles <= 3 * sms and 2 * s <= kb:
            return s
    if K > 4096 and 3 * tiles <= sms and kb >= 6:
        return 3
    if 2 * tiles <= sms and kb >= 4:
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
    M: int, N: int, K: int, sms: int, cap1: dict[int, int], mode: str, forced_s: int, swap_overridden: bool
) -> Optional[tuple[str, int, int]]:
    """Exact 0.3.0 get_dense_splitk2_config rule -> (kname, block_w, splits) or None."""
    if mode != "rule" or swap_overridden:
        return None
    if not (56 < M <= 128 and K >= 4096 and (K & 127) == 0 and (N & 7) == 0):
        return None
    kb = K >> 7
    best = None  # (wh, s, ctas)
    for wh in (False, True):
        bw = 128 if wh else 64
        tiles = (N + bw - 1) // bw
        for s in range(8, 1, -1):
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
        s = forced_s

    if wh:
        c = min(max(s, 4), 5) if s >= 4 else 0
        if c == 0:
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
            return None
        return kname, 128, c

    # Token halves
    c = min(s, 6)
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
        return None
    return kname, 64, c


def _pick_splitk1(
    M: int, N: int, K: int, sms: int, cap1: dict[int, int], cap2: dict[int, int],
    mode: str, forced_s: int, swap_overridden: bool,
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
    s = forced_s if forced_s >= 2 else _splitk1_preferred_slices(N, K, sms)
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
    M: int, N: int, K: int, sms: int, swap_max_m: int, swap_bn: int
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

    if not use:
        return None

    # Choose weight rows (64 when 1-wave on SMs, matching 0.3.0 FH3 lever)
    tiles64 = (N + 63) // 64
    if swap_max_m > 0 and swap_bn in (16, 24, 32, 48, 64):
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
        if swap_bn in (16, 24, 32, 48, 64):
            bt = swap_bn
        else:
            bt = 0
            for cand in (16, 24, 32, 48, 64):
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
        return None
    return kname, bw, bt


@functools.lru_cache(maxsize=4096)
def _pick_normal_cached(M: int, N: int, K: int, sms: int) -> tuple[str, int, int, int, int]:
    """DeepGEMM v2 L1/L2 + wave-efficiency cost model evaluated over compiled sm_90a tiles."""
    l2_bw = min(64 * sms, int(8e6 / 1.3e3))
    l1_bw = 128 * sms
    blocks_128x64 = ((M + 127) // 128) * ((N + 63) // 64)

    candidates: list[tuple[str, int, int, int, int, bool, int, int, float, bool]] = []
    min_2wg_waves = 1 << 30
    has_full_2wg_1wave = False

    for kname, bm, bn, cm, cn, _stages, two_sets in _NORMAL_TILES:
        # Narrow-M tiles (BM < 64) require M <= BM (single M tile, tm == 0)
        if bm < 64 and M > bm:
            continue
        # 2-WG 128x32 targets M >= 256 narrow-N where 128x64 under-fills >= 75% of 1 wave
        if bm == 128 and bn == 32 and (M < 256 or 4 * blocks_128x64 >= 3 * sms):
            continue
        csize = cm * cn
        if csize > 1 and (sms % csize) != 0:
            continue
        tm_raw = (M + bm - 1) // bm
        tn_raw = (N + bn - 1) // bn
        tm = ((tm_raw + cm - 1) // cm) * cm
        tn = ((tn_raw + cn - 1) // cn) * cn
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
            if num_waves == 1 and 4 * num_blocks >= 3 * sms:
                has_full_2wg_1wave = True
        candidates.append((kname, bm, bn, cm, cn, two_sets, num_blocks, num_waves, wave_eff, proven_c2x1_midm))

    best_key = (1 << 62, 1)
    best = ("dense_bsfp8_gemm_128x128_c1x1_s5_sm90", 128, 128, 1, 1)

    for kname, bm, bn, cm, cn, two_sets, num_blocks, num_waves, wave_eff, proven_c2x1_midm in candidates:
        # At M >= 256, when a 2-WG (bm >= 128) tile fills >= 75% of SMs in 1 wave (>= 1.5x active WGs vs 1-WG),
        # prefer 2-WG over 1-WG (bm == 64) tiles that leave half of each SM's Tensor Cores idle.
        if M >= 256 and bm == 64 and has_full_2wg_1wave and not proven_c2x1_midm:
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
        elif bm == 64 and two_sets and M < 512:
            cycles = int(cycles * 0.94)

        # Prefer 2-WG (bm >= 128) over 1-WG (bm == 64) on equal-cycle / equal-wave ties
        key = (cycles, 0 if bm >= 128 else 1)
        if key < best_key:
            best_key = key
            best = (kname, bm, bn, cm, cn)

    # On 2-WG non-uniform wide-N tiles (128x160 s5 / 128x192 s4), shallow 4-5 stage rings
    # pay cross-CTA DSMEM empty-barrier skew on every K-block while swz_w=16 already gives
    # 16x L2 weight reuse; unclustered c1x1 consistently outperforms c2x1/c1x2 up to M<=4096.
    _, bm_b, bn_b, cm_b, cn_b = best
    if bm_b == 128 and (cm_b * cn_b) > 1 and M <= 4096:
        if bn_b == 160:
            best = ("dense_bsfp8_gemm_128x160_c1x1_s5_sm90", 128, 160, 1, 1)
        elif bn_b == 192:
            best = ("dense_bsfp8_gemm_128x192_c1x1_s4_sm90", 128, 192, 1, 1)

    return best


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
    sms = max(1, ctx.sm_count)
    m_pad = (M + 3) & ~3
    kb = K >> 7

    sa_col, sx_flat = _sm90_sa_views(sx, m_pad, kb)
    sw_flat = sw.contiguous().view(-1)
    b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else dummy_u16(dev)
    r_u16 = residual.view(torch.uint16).view(-1) if residual is not None else dummy_u16(dev)
    y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)

    cfg = get_config()
    mode = _sm90_splitk_mode()
    forced_s = _sm90_splitk_s_override()
    swap_overridden = (cfg.sm90_swap_max_m > 0) or (cfg.sm90_swap_bn > 0)
    cap1, cap2 = ctx.sm90_cluster_caps()

    # 1) 2-WG in-cluster DSMEM split-K (56 < M <= 128, K >= 4096)
    pick2 = _pick_splitk2(M, N, K, sms, cap1, mode, forced_s, swap_overridden)
    if pick2 is not None:
        kname, bw, splits = pick2
        tiles_w = (N + bw - 1) // bw
        grid_x = tiles_w * splits
        log_stderr(f"sm90.dense route=splitk2 k={kname} M={M} N={N} K={K} grid={grid_x}")
        with device_guard(dev):
            get_kernel(kname, 9)(
                w_fp8, x_fp8, sw_flat, sx_flat, b_u16, r_u16, y,
                M, N, K, m_pad, grid_x,
                1, 0, 0, 0,
                has_bias, has_res, act_code,
            )
        return y

    # 2) 1-WG in-cluster DSMEM split-K (M <= 64)
    pick1 = _pick_splitk1(M, N, K, sms, cap1, cap2, mode, forced_s, swap_overridden)
    if pick1 is not None:
        kname, bw, splits = pick1
        tiles_w = (N + bw - 1) // bw
        grid_x = tiles_w * splits
        log_stderr(f"sm90.dense route=splitk1 k={kname} M={M} N={N} K={K} grid={grid_x}")
        with device_guard(dev):
            get_kernel(kname, 9)(
                w_fp8, x_fp8, sw_flat, sx_flat, b_u16, r_u16, y,
                M, N, K, m_pad, grid_x,
                1, 0, 0, 0,
                has_bias, has_res, act_code,
            )
        return y

    # 3) Non-split-K persistent multi-tile Swap-AB (C=1; bitwise identical to Normal WGMMA)
    pick_sw = _pick_swapab_c1(M, N, K, sms, cfg.sm90_swap_max_m, cfg.sm90_swap_bn)
    if pick_sw is not None:
        kname, bw, bt = pick_sw
        tiles_w = (N + bw - 1) // bw
        tiles_t = (M + bt - 1) // bt
        total_tiles = tiles_w * tiles_t
        max_ctas = (sms * 2) if (bw == 64 and bt <= 32) else sms
        grid_x = min(total_tiles, max_ctas)
        tt_mul, tt_sh1, tt_sh2 = fast_divmod_u32_params(tiles_t)
        log_stderr(f"sm90.dense route=swapab k={kname} M={M} N={N} K={K} grid={grid_x}")
        with device_guard(dev):
            get_kernel(kname, 9)(
                w_fp8, x_fp8, sw_flat, sx_flat, b_u16, r_u16, y,
                M, N, K, m_pad, grid_x,
                tiles_t, tt_mul, tt_sh1, tt_sh2,
                has_bias, has_res, act_code,
            )
        return y

    # 4) Normal persistent warp-specialized WGMMA
    kname, bm, bn, cm, cn = _pick_normal_cached(M, N, K, sms)
    if (has_bias | has_res | act_code) == 0:
        kname = _NOEPI_MAP.get(kname, kname)
    elif has_res == 0 and act_code != 0:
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
        if group_on_n:
            u8 = 8 * bn + ((sms + 7) // 8) * bm
            u16 = 16 * bn + ((sms + 15) // 16) * bm
            c_div = cn
        else:
            u8 = 8 * bm + ((sms + 7) // 8) * bn
            u16 = 16 * bm + ((sms + 15) // 16) * bn
            c_div = cm
        cand_blocks = 8 if u8 <= u16 else 16
        swz_w = max(1, cand_blocks // c_div)
        if primary < swz_w and (primary & (primary - 1)) == 0:
            swz_w = primary
        swz_log2 = swz_w.bit_length() - 1
    grp_tiles = swz_w * secondary
    last_w = (primary % swz_w) or swz_w
    grp_mul, grp_sh1, grp_sh2 = fast_divmod_u32_params(grp_tiles)
    last_mul, last_sh1, last_sh2 = fast_divmod_u32_params(last_w)

    log_stderr(f"sm90.dense route=normal k={kname} M={M} N={N} K={K} grid={grid_x} swz={swz_log2}")
    with device_guard(dev):
        get_kernel(kname, 9)(
            x_fp8, w_fp8, sa_col, sw_flat, b_u16, r_u16, y,
            M, N, K, grid_x, swz_log2,
            grp_tiles, grp_mul, grp_sh1, grp_sh2,
            last_w, last_mul, last_sh1, last_sh2,
            has_bias, has_res, act_code,
        )
    return y


class DenseSM90(DenseBase):
    """Hopper (sm_90a) dense block-FP8 GEMM launcher."""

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
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        m_pad = ((M + 3) // 4) * 4
        n_blocks = (N + 127) // 128
        k_blocks_in = int(sx.shape[1]) if sx.dim() == 2 else -1
        if sx.dim() != 2 or int(sx.shape[0]) != m_pad or k_blocks_in != K // 128:
            raise RuntimeError(f"sx must have shape [{m_pad}, {K // 128}]; got {list(sx.shape)}")
        if sw.dim() != 2 or int(sw.shape[0]) != n_blocks or int(sw.shape[1]) != k_blocks_in:
            raise RuntimeError(f"sw must have shape [{n_blocks}, {k_blocks_in}]; got {list(sw.shape)}")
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
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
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
