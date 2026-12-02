"""Dense GEMM raw ops & host query ops (exact 0.3.0 sm120 small-M rules; Phase 3 GEMM kernels)."""
from __future__ import annotations

import math
from typing import Optional

import torch

from .._core.config import get_config
from .._core.device_ctx import current_device_ctx

# Exact sm_120 small-M route constants from 0.3.0 smallm_route.h
_K_MAX_M = 64
_K_SMEM_MAX = 101376
_K_SMEM_MARGIN = 1024
_K_RING = 8
_K_RED_STRIDE = 20
_K_BUDGET_R1 = 73728.0
_K_N0_R1 = 16384.0
_K_R1_NC_MAX = 5
_K_R1_DRAM_TGS = 128
_K_BUDGET_R2 = 65536.0
_K_N0_R2 = 24576.0
_K_R2_TGS0 = 96.0


def _smallm_smem_total(nc: int, rt: int, wk: int, k: int, cj: int) -> int:
    nb = k // 32
    cb = nb if cj == 0 else min(nb, cj * wk)
    rs = cb * 32 + 32
    xq_bytes = 8 * nc * rs
    xb_bytes = (8 * nc * cb + 15) // 16 * 16
    red_bytes = wk * rt * 8 * nc * _K_RED_STRIDE * 4
    x = xq_bytes + xb_bytes
    return (x + red_bytes) if cj == 0 else max(x, red_bytes)


def _smallm_fits(nc: int, rt: int, wk: int, k: int, cj: int) -> bool:
    return _smallm_smem_total(nc, rt, wk, k, cj) <= _K_SMEM_MAX - _K_SMEM_MARGIN


def _smallm_config(m: int, n: int, k: int) -> tuple[int, int, int, int, int]:
    """Return (nc, rt, wk, cj, smem)."""
    nc0 = (m + 7) // 8
    nb = k // 32
    short_k = (nb // 8) <= 4
    nc = 2 if (nc0 == 1 and n >= 4096) else nc0
    order = ((8, 2), (4, 2), (8, 1), (4, 1)) if short_k else ((8, 1), (4, 1))
    wk = rt = cj = 0
    for c_wk, c_rt in order:
        if _smallm_fits(nc, c_rt, c_wk, k, 0):
            wk, rt, cj = c_wk, c_rt, 0
            break
    if wk == 0:
        wk = 8
        rt = 2 if short_k else 1
        if nc > nc0 and _smallm_fits(nc0, rt, wk, k, 0):
            nc = nc0
            cj = 0
        else:
            nbw = (nb + wk - 1) // wk
            cj = 0
            for cand in range(1, nbw + 1):
                if _smallm_fits(nc, rt, wk, k, cand):
                    cj = cand
            if cj == 0:
                return nc, rt, wk, 0, _K_SMEM_MAX + 1
    return nc, rt, wk, cj, _smallm_smem_total(nc, rt, wk, k, cj)


def _smallm_rule_r1(m: int, n: int, k: int, sms: int) -> bool:
    if m < 1 or m > _K_MAX_M:
        return False
    nc, rt, wk, cj, _ = _smallm_config(m, n, k)
    if cj != 0 or nc > _K_R1_NC_MAX or (n // (16 * rt)) > sms:
        return False
    if (n // (16 * rt)) < _K_R1_DRAM_TGS:
        fill = 1.0
    else:
        steps = (k / 32.0) / float(wk) * float(rt)
        fill = (steps / float(_K_RING)) if steps < float(_K_RING) else 1.0
    s = float(((m + 7) // 8) * 8) * float(k)
    return s * (1.0 + float(n) / _K_N0_R1) <= _K_BUDGET_R1 * fill


def _smallm_rule_r2(m: int, n: int, k: int, sms: int) -> bool:
    if m < 1 or m > _K_MAX_M:
        return False
    _, rt, _, _, _ = _smallm_config(m, n, k)
    t = float(n // (16 * rt))
    budget = _K_BUDGET_R2 * (t / _K_R2_TGS0) if t > _K_R2_TGS0 else _K_BUDGET_R2
    kq = math.sqrt(math.sqrt(float(k) / 2048.0))

    def cost(rows: int) -> float:
        return float(rows) * float(k) * (1.0 + float(n) / _K_N0_R2) * kq

    if cost(m) > budget:
        return False
    if m > 8 and cost(((m + 7) // 8) * 8) > budget:
        return False
    return _smallm_rule_r1(m, n, k, sms)


def _smallm_shape_served(m: int, n: int, k: int) -> bool:
    return 1 <= m <= _K_MAX_M and k > 0 and k % 128 == 0 and n > 0 and n % 32 == 0


def sm120_smallm_rules_impl(M: int, N: int, K: int, sms: int) -> list[int]:
    if M < 0 or N < 0 or K < 0 or M > (1 << 30) or N > (1 << 30) or K > (1 << 30):
        raise RuntimeError(f"sm120_smallm_rules: M, N, K must be in [0, 2^30], got {M}, {N}, {K}")
    if sms < 1 or sms > (1 << 16):
        raise RuntimeError(f"sm120_smallm_rules: sms must be in [1, 65536], got {sms}")
    if not _smallm_shape_served(M, N, K):
        return [0] * 9
    nc, rt, wk, cj, smem = _smallm_config(M, N, K)
    cfg = get_config()
    r1 = _smallm_rule_r1(M, N, K, sms)
    r2 = _smallm_rule_r2(M, N, K, sms)
    legal = smem <= _K_SMEM_MAX - _K_SMEM_MARGIN and (N % (16 * rt) == 0)
    if not legal or cfg.has_cascade_force or cfg.smallm_route == "off":
        takes_2b = False
        takes_bf16x = False
    elif cfg.smallm_route == "on":
        takes_2b = True
        takes_bf16x = True
    else:
        takes_2b = r1
        takes_bf16x = r2
    return [1 if takes_2b else 0, 1 if takes_bf16x else 0, 1 if r1 else 0, 1 if r2 else 0, nc, rt, wk, cj, smem]


def mxfp8_dense_smallm_route_sm120(M: int, N: int, K: int, bf16x: bool) -> list[int]:
    ctx = current_device_ctx()
    if ctx.sm_major != 12:
        raise RuntimeError("mxfp8_dense_smallm_route_sm120: the current device is not sm_120/sm_121")
    if M < 0 or N <= 0 or K <= 0:
        raise RuntimeError(f"mxfp8_dense_smallm_route_sm120: M >= 0, N > 0, K > 0, got {M}, {N}, {K}")
    r = sm120_smallm_rules_impl(M, N, K, max(1, ctx.sm_count))
    use = r[1] if bf16x else r[0]
    nc, rt, wk, cj, layout_smem = r[4], r[5], r[6], r[7], r[8]
    if rt > 0:
        ntg = N // (16 * rt)
        g0 = min(ntg, max(1, ctx.sm_count))
        per = (ntg + g0 - 1) // max(1, g0)
        grid = (ntg + per - 1) // max(1, per) if g0 > 0 else 1
        half = ctx.smem_per_sm // 2 + 1
        launch_smem = min(max(layout_smem, half), _K_SMEM_MAX)
    else:
        grid = 0
        launch_smem = 0
    return [use, nc, rt, wk, cj, layout_smem, launch_smem, grid, r[2], r[3]]


def mxfp8_dense_route_sm120(M: int, N: int, K: int) -> list[int]:
    ctx = current_device_ctx()
    if ctx.sm_major != 12:
        raise RuntimeError("mxfp8_dense_route_sm120: the current device is not sm_120/sm_121")
    # 8-element diagnostic tuple [tile_m, tile_n, tile_k, k_split, min_blocks, sched, smallm, streamk]
    return [128, 128, 128, 1, 1, 0, 0, 0]


def jit_compiler_sm90() -> str:
    raise RuntimeError("sm_90 JIT compiler is not built in fso_v2 (Phase 1 targets sm_120/sm_121 AOT only)")


# -----------------------------------------------------------------------------
# Dense GEMM raw ops (Phase 3 implementations will replace these stubs)
# -----------------------------------------------------------------------------

def linear_mxfp8_raw(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx_int32: torch.Tensor,
    sw_int32: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    act: int = 0,
) -> torch.Tensor:
    raise NotImplementedError("linear_mxfp8_raw AOT kernel is scheduled for Phase 3")


def linear_mxfp8_bf16x(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    sw_int32: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    act: int = 0,
) -> torch.Tensor:
    raise NotImplementedError("linear_mxfp8_bf16x AOT kernel is scheduled for Phase 3")


def linear_mxfp8_quantized_raw(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx_int32: torch.Tensor,
    sw_int32: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    act: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("linear_mxfp8_quantized_raw AOT kernel is scheduled for Phase 3")


def linear_fp8(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    act: int = 0,
) -> torch.Tensor:
    raise NotImplementedError("linear_fp8 AOT kernel is scheduled for Phase 3")


def linear_qx(
    x_bf16: torch.Tensor,
    w_fp8: torch.Tensor,
    sw: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    act: int = 0,
) -> torch.Tensor:
    raise NotImplementedError("linear_qx AOT kernel is scheduled for Phase 3")


def linear_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("linear_bf16 AOT kernel is scheduled for Phase 3")
