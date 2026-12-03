"""Dense GEMM raw ops & host query ops (SM120 / RTX 5090 AOT CuTe-DSL kernels)."""
from __future__ import annotations

import math
from typing import Optional

import torch

from .._core.config import get_config, log_stderr
from .._core.device_ctx import DeviceContext, current_device_ctx, device_guard, get_device_ctx
from .._core.loader import get_kernel, get_tuning_table
from .._core.routing import resolve_force_and_bi, select_dense_family
from .._core.workspace import alloc_workspace
from ._align import require_bf16_vector_aligned, require_tma_aligned
from ._dense_sm90 import launch_sm90_dense_fp8
from ._quant_ops import (
    quantize_128x128,
    quantize_1x128_contract,
    quantize_1x128_packed,
    quantize_1x32_packed,
    repack_fp8_act_scales,
    repack_fp8_wgt_scales,
)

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

_KERNEL_CACHE: dict[str, object] = {}
_DUMMY_U16_CACHE: dict[int, torch.Tensor] = {}
_DUMMY_BF16_1D_CACHE: dict[int, torch.Tensor] = {}
_DUMMY_BF16_2D_CACHE: dict[int, torch.Tensor] = {}
_DUMMY_F32_CACHE: dict[int, torch.Tensor] = {}
_DUMMY_I32_CACHE: dict[int, torch.Tensor] = {}
_SK_FLAGS_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _cached_kernel(name: str):
    fn = _KERNEL_CACHE.get(name)
    if fn is None:
        fn = get_kernel(name)
        _KERNEL_CACHE[name] = fn
    return fn


def _dummy_u16(device: torch.device) -> torch.Tensor:
    """Per-device cached 1-element uint16 dummy tensor (CUDA-Graph capture safe)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _DUMMY_U16_CACHE.get(idx)
    if t is not None:
        return t
    with device_guard(device):
        if torch.cuda.is_current_stream_capturing():
            # Never cache a graph-private allocation across captures.
            return torch.empty((1,), dtype=torch.uint16, device=device)
        t = torch.empty((1,), dtype=torch.uint16, device=device)
    _DUMMY_U16_CACHE[idx] = t
    return t


def _dummy_bf16_1d(device: torch.device) -> torch.Tensor:
    """Per-device cached [1] bf16 dummy tensor for unused bias (CUDA-Graph capture safe)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _DUMMY_BF16_1D_CACHE.get(idx)
    if t is not None:
        return t
    with device_guard(device):
        if torch.cuda.is_current_stream_capturing():
            return torch.empty((1,), dtype=torch.bfloat16, device=device)
        t = torch.empty((1,), dtype=torch.bfloat16, device=device)
    _DUMMY_BF16_1D_CACHE[idx] = t
    return t


def _dummy_bf16_2d(device: torch.device) -> torch.Tensor:
    """Per-device cached [1, 1] bf16 dummy tensor for unused residual (CUDA-Graph capture safe)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _DUMMY_BF16_2D_CACHE.get(idx)
    if t is not None:
        return t
    with device_guard(device):
        if torch.cuda.is_current_stream_capturing():
            return torch.empty((1, 1), dtype=torch.bfloat16, device=device)
        t = torch.empty((1, 1), dtype=torch.bfloat16, device=device)
    _DUMMY_BF16_2D_CACHE[idx] = t
    return t


def _dummy_f32(device: torch.device) -> torch.Tensor:
    """Per-device cached 1-element float32 dummy tensor (CUDA-Graph capture safe)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _DUMMY_F32_CACHE.get(idx)
    if t is not None:
        return t
    with device_guard(device):
        if torch.cuda.is_current_stream_capturing():
            return torch.empty((1,), dtype=torch.float32, device=device)
        t = torch.empty((1,), dtype=torch.float32, device=device)
    _DUMMY_F32_CACHE[idx] = t
    return t


def _dummy_i32(device: torch.device) -> torch.Tensor:
    """Per-device cached 1-element int32 dummy tensor (CUDA-Graph capture safe)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _DUMMY_I32_CACHE.get(idx)
    if t is not None:
        return t
    with device_guard(device):
        if torch.cuda.is_current_stream_capturing():
            return torch.empty((1,), dtype=torch.int32, device=device)
        t = torch.empty((1,), dtype=torch.int32, device=device)
    _DUMMY_I32_CACHE[idx] = t
    return t


def _sk_flags_i32(device: torch.device, grid_x: int) -> torch.Tensor:
    """Per-(device, stream) zero-initialized Stream-K flags (self-reset to 0 by owner CTAs).

    During CUDA Graph capture, always allocates a fresh graph-private zeroed buffer so
    two graphs captured on the same stream never alias global flags when replayed
    concurrently on different streams (R4-C2).
    """
    with device_guard(device):
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros((grid_x,), dtype=torch.int32, device=device)
        idx = device.index if device.index is not None else torch.cuda.current_device()
        stream_id = int(torch.cuda.current_stream(device).cuda_stream)
        key = (idx, stream_id)
        t = _SK_FLAGS_CACHE.get(key)
        if t is not None and int(t.numel()) >= grid_x:
            return t
        t = torch.zeros((max(512, grid_x),), dtype=torch.int32, device=device)
        _SK_FLAGS_CACHE[key] = t
        return t
def _raw_flat_i32(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy 1-D int32 view in exact underlying memory order starting at t.data_ptr()."""
    if t.is_contiguous():
        return t.view(-1)
    if t.dim() == 2:
        tt = t.t()
        if tt.is_contiguous():
            return tt.view(-1)
    return t.contiguous().view(-1)


def _dense_pdl_flag(fam_cfg: dict) -> int:
    cfg = get_config()
    return 1 if (cfg.pdl_enabled and int(fam_cfg.get("pdl_enabled", 1)) != 0) else 0


def _parse_force_ksplit() -> int:
    raw = get_config().force_ksplit
    if raw is None:
        return -1
    try:
        v = int(raw)
        return v if v >= 1 else -1
    except ValueError:
        return -1


def _compute_split_k(
    M: int,
    N: int,
    K: int,
    tile_m: int,
    tile_n: int,
    tuning_family: str,
    ctx: DeviceContext,
) -> tuple[int, int, int]:
    """Parameterized split-K + raster swizzle + PDL from tuned/sm120a.json.

    Honors precedence: batch_invariant > force_route / FSO_FORCE_KSPLIT.
    Returns (split_k, swizzle_log2, pdl).
    """
    cfg = get_config()
    fam_cfg = get_tuning_table()["families"][tuning_family]
    swizzle_log2 = max(0, int(fam_cfg.get("raster_swizzle_log2", 0)))
    pdl = _dense_pdl_flag(fam_cfg)

    force_override = _parse_force_ksplit()
    bi, force = resolve_force_and_bi(fam_cfg, force_override=force_override, arch_major=ctx.sm_major)

    k_blocks = K // 128
    if bi != 0 or cfg.disable_streamk or k_blocks <= 1:
        return 1, swizzle_log2, pdl

    if force >= 1:
        split_k = min(force, k_blocks)
        return max(1, split_k), swizzle_log2, pdl

    min_kb = int(fam_cfg["splitk_min_k_blocks"])
    max_s = int(fam_cfg["splitk_max_s"])
    ratio_num = int(fam_cfg["splitk_tile_ratio_num"])
    ratio_den = max(1, int(fam_cfg["splitk_tile_ratio_den"]))
    sm_count = max(1, ctx.sm_count)

    tiles_m = (M + tile_m - 1) // tile_m
    tiles_n = (N + tile_n - 1) // tile_n
    num_tiles = max(1, tiles_m * tiles_n)

    if k_blocks >= min_kb and num_tiles * ratio_den < sm_count * ratio_num:
        target_s = (sm_count + num_tiles - 1) // num_tiles
        split_k = min(max_s, target_s, max(1, k_blocks // 2))
        split_k = max(1, split_k)
        if split_k > 1:
            log_stderr(
                f"{tuning_family} route=splitk s={split_k} M={M} N={N} K={K} tiles={num_tiles} sm={sm_count}"
            )
        return split_k, swizzle_log2, pdl

    return 1, swizzle_log2, pdl


def _validate_dense_epilogue(
    op: str,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    act: int,
    M: int,
    N: int,
    device: torch.device,
) -> tuple[int, int, int]:
    """Validate bias/residual/act from metadata only (exact 0.3.0 dense_epilogue_args.h)."""
    has_bias = 0
    if bias is not None:
        if bias.dtype != torch.bfloat16:
            raise ValueError(f"{op}: bias must be bf16, got {bias.dtype}")
        if bias.dim() != 1 or int(bias.shape[0]) != N:
            raise ValueError(f"{op}: bias must be [N] = [{N}], got {list(bias.shape)}")
        if bias.device != device:
            raise ValueError(f"{op}: bias is on {bias.device} and the operands on {device}")
        if not bias.is_contiguous():
            raise ValueError(f"{op}: bias must be contiguous, got strides {tuple(bias.stride())}")
        has_bias = 1

    has_res = 0
    if residual is not None:
        if residual.dtype != torch.bfloat16:
            raise ValueError(f"{op}: residual must be bf16, got {residual.dtype}")
        if residual.dim() != 2 or int(residual.shape[0]) != M or int(residual.shape[1]) != N:
            raise ValueError(
                f"{op}: residual must be the output's shape [M, N] = [{M}, {N}], got {list(residual.shape)}"
            )
        if residual.device != device:
            raise ValueError(f"{op}: residual is on {residual.device} and the operands on {device}")
        if not residual.is_contiguous():
            raise ValueError(f"{op}: residual must be contiguous, got strides {tuple(residual.stride())}")
        has_res = 1

    act_i = int(act)
    if act_i not in (0, 1):
        raise ValueError(f"{op}: act must be 0 (no activation) or 1 (gelu_erf), got {act_i}")
    return has_bias, has_res, act_i


def _require_sm120_dense(op: str, device: torch.device) -> DeviceContext:
    ctx = get_device_ctx(device)
    if ctx.sm_major != 12:
        raise NotImplementedError(
            f"{op}: MXFP8/BSFP8/BF16 AOT dense kernels require sm_120/sm_121; this device is {ctx.arch_label}"
        )
    return ctx


def _require_blackwell_dense(op: str, device: torch.device) -> DeviceContext:
    ctx = get_device_ctx(device)
    if ctx.sm_major not in (10, 12):
        raise NotImplementedError(
            f"{op}: MXFP8/BSFP8 AOT dense kernels require sm_100/sm_103 or sm_120/sm_121; "
            f"this device is {ctx.arch_label}"
        )
    return ctx


# =============================================================================
# Host Query Ops (exact 0.3.0 sm120 small-M rules & route queries)
# =============================================================================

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


def _smallm_config(m: int, n: int, k: int, sms: int = 170) -> tuple[int, int, int, int, int]:
    """Return (nc, rt, wk, cj, smem)."""
    nc0 = (m + 7) // 8
    nb = k // 32
    short_k = (nb // 8) <= 4
    # Wide-N M<=8 decode (e.g. wqkv 4608x2048, gdn_in 6144x2048):
    # K<=1024 uses RT=2 (single-wave 2 CTAs/SM); K>1024 uses balanced-wave RT=1 (matches _launch_smallm_*).
    wide_n = (
        n > 16 * sms
        and (n // 32) <= (sms * 6) // 5
        and (m <= 8 and k <= 4096)
    )
    wide_n_rt2 = wide_n and (k <= 1024)
    nc = 2 if (nc0 == 1 and n >= 4096 and not wide_n) else nc0
    if short_k or wide_n_rt2:
        order = ((8, 2), (4, 2), (8, 1), (4, 1))
    else:
        order = ((8, 1), (4, 1))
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
    nc, rt, wk, cj, _ = _smallm_config(m, n, k, sms)
    if cj != 0 or nc > _K_R1_NC_MAX:
        return False
    ntg = n // (16 * rt)
    # RT=1 runs balanced-wave M<=8 up to 2.4x sms (same N cap as RT=2: n//32 <= 1.2*sms); M>8 caps at 1 wave.
    if rt == 1 and m <= 8 and k <= 4096:
        max_tgs = (sms * 12) // 5
    elif rt == 1:
        max_tgs = sms
    else:
        max_tgs = (sms * 6) // 5
    if ntg > max_tgs:
        return False
    if ntg < _K_R1_DRAM_TGS:
        fill = 1.0
    else:
        steps = (k / 32.0) / float(wk) * float(rt)
        fill = (steps / float(_K_RING)) if steps < float(_K_RING) else 1.0
    s = float(((m + 7) // 8) * 8) * float(k)
    return s * (1.0 + float(n) / _K_N0_R1) <= _K_BUDGET_R1 * fill


def _smallm_rule_r2(m: int, n: int, k: int, sms: int) -> bool:
    if m < 1 or m > _K_MAX_M:
        return False
    _, rt, _, _, _ = _smallm_config(m, n, k, sms)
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
    nc, rt, wk, cj, smem = _smallm_config(M, N, K, sms)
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


def _plan_hybrid_sk(
    tiles: int,
    total_kp: int,
    sm_count: int,
    bi: int,
    disable_sk: bool,
) -> tuple[int, int, int]:
    """Return (dp_tiles, sk_tiles, grid_x) for persistent Hybrid Stream-K."""
    if bi != 0 or disable_sk or tiles <= sm_count or total_kp < 4:
        return tiles, 0, min(tiles, sm_count)
    full_waves = tiles // sm_count
    rem = tiles - full_waves * sm_count
    if rem == 0:
        return tiles, 0, sm_count
    dp_eff = float(tiles) / float((full_waves + 1) * sm_count)
    # 2-wave Stream-K (sk = sm + rem -> at most 2 CTAs/tile, zero multi-peer serial wait):
    # For full_waves == 1 (170 < tiles < 340), require K >= 1024 (total_kp >= 8) so partials stay amortized.
    if (full_waves >= 2 and dp_eff < 0.94) or (full_waves == 1 and total_kp >= 8 and dp_eff < 0.80):
        return (full_waves - 1) * sm_count, sm_count + rem, sm_count
    return tiles, 0, sm_count


def _plan_mxfp8_dense(M: int, N: int, K: int, ctx: DeviceContext) -> tuple[int, int, int, int, int, int, int]:
    """Parameterized SM120 MXFP8 dense tile & split-K planner reading tuned/sm120a.json.

    Returns (tile_m, tile_n, stages, min_blocks, split_k, swizzle_log2, pdl).
    Every DP tile (256x128, 128x128, 128x64, 64x64, 32x64) accumulates along k=0,32,64,... identically.
    """
    cfg = get_config()
    fam_cfg = get_tuning_table()["families"]["dense_mxfp8"]
    swizzle_log2 = max(0, int(fam_cfg.get("raster_swizzle_log2", 0)))
    pdl = _dense_pdl_flag(fam_cfg)

    force_override = _parse_force_ksplit()
    bi, force = resolve_force_and_bi(fam_cfg, force_override=force_override, arch_major=ctx.sm_major)

    sm_count = max(1, ctx.sm_count)
    k_blocks = K // 128
    min_kb = int(fam_cfg["splitk_min_k_blocks"])
    max_s = int(fam_cfg["splitk_max_s"])
    ratio_num = int(fam_cfg["splitk_tile_ratio_num"])
    ratio_den = max(1, int(fam_cfg["splitk_tile_ratio_den"]))

    tiles_256 = ((M + 255) // 256) * max(1, N // 128)
    tiles_128 = ((M + 127) // 128) * max(1, N // 128)
    tiles_128x64 = ((M + 127) // 128) * max(1, N // 64)
    tiles_64 = ((M + 63) // 64) * max(1, N // 64)
    tiles_32 = ((M + 31) // 32) * max(1, N // 64)

    if bi == 0 and not cfg.disable_streamk and k_blocks > 1 and force >= 1:
        split_k = min(force, k_blocks)
        if split_k > 1:
            return 64, 64, 4, 2, split_k, swizzle_log2, pdl

    # Single-launch tile selection (using tuned ratio_num / ratio_den and sm_count wave-fill):
    if M >= 2048 and tiles_256 * 2 >= 3 * sm_count:
        return 256, 128, 3, 1, 1, swizzle_log2, pdl
    if (M >= 256 and tiles_128 * ratio_den >= sm_count * ratio_num) or (M >= 128 and tiles_128 >= sm_count):
        return 128, 128, 2, 1, 1, swizzle_log2, pdl
    if (M >= 256 and tiles_128x64 * ratio_den >= sm_count * ratio_num) or (M >= 128 and tiles_64 > sm_count):
        return 128, 64, 2, 1, 1, swizzle_log2, pdl
    if (M >= 128 and tiles_64 * ratio_den >= sm_count * ratio_num) or (M >= 64 and tiles_32 > sm_count):
        return 64, 64, 4, 2, 1, swizzle_log2, pdl

    # Under-filled mid/small M: prefer zero-reduce single-launch 32x64 (6-stage, 2 CTAs/SM) once grid fills >= 64 CTAs
    if (
        bi != 0
        or cfg.disable_streamk
        or force == 1
        or k_blocks < min_kb
        or tiles_32 * ratio_den >= sm_count * ratio_num
        or (M >= 16 and tiles_32 >= 64)
    ):
        if M <= 128 or tiles_64 * ratio_den < sm_count * ratio_num:
            return 32, 64, 6, 2, 1, swizzle_log2, pdl
        return 64, 64, 4, 2, 1, swizzle_log2, pdl

    # Tiny tile count with sufficient K (e.g. narrow-N M<=64): 64x64 WS-TMA split-K + vectorized ldg128 reduce
    target_s = (sm_count + tiles_64 - 1) // max(1, tiles_64)
    split_k = max(1, min(max_s, target_s, max(1, k_blocks // 2)))
    if split_k > 1:
        log_stderr(
            f"dense_mxfp8 route=splitk s={split_k} M={M} N={N} K={K} tiles={tiles_64} sm={sm_count}"
        )
        return 64, 64, 4, 2, split_k, swizzle_log2, pdl
    return 32, 64, 6, 2, 1, swizzle_log2, pdl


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
        sm = max(1, ctx.sm_count)
        passes = (ntg + sm - 1) // sm if ntg > 0 else 1
        grid = (ntg + passes - 1) // passes if ntg > 0 else 1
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
    if M < 0 or N <= 0 or K <= 0:
        raise RuntimeError(f"mxfp8_dense_route_sm120: M >= 0, N > 0, K > 0, got {M}, {N}, {K}")
    if M == 0 or K < 128:
        return [64, 64, 4, 2, 0, 1, 0, 0]
    tm, tn, stages, min_blocks, split_k, _, _ = _plan_mxfp8_dense(M, N, K, ctx)
    if split_k > 1:
        scratch = split_k * M * N * 4
    elif tm in (256, 128) and tn == 128:
        cfg = get_config()
        fam_cfg = get_tuning_table()["families"]["dense_mxfp8"]
        bi, force = resolve_force_and_bi(fam_cfg, force_override=_parse_force_ksplit(), arch_major=ctx.sm_major)
        tiles = ((M + tm - 1) // tm) * max(1, N // tn)
        _, sk_tiles, grid_x = _plan_hybrid_sk(tiles, K // 128, max(1, ctx.sm_count), bi, cfg.disable_streamk or (force == 1))
        scratch = grid_x * (131072 if tm == 256 else 65536) if sk_tiles > 0 else 0
    else:
        scratch = 0
    # [tile_m, tile_n, stages, min_blocks, sched_group, k_split, smallm, scratch_bytes]
    return [tm, tn, stages, min_blocks, 0, split_k, 0, scratch]


def jit_compiler_sm90() -> str:
    from .._core.loader import has_aot_library

    if current_device_ctx().sm_major == 9 or has_aot_library(9):
        return "CuTe-DSL AOT (sm_90a, TVM-FFI; zero runtime JIT)"
    raise RuntimeError("sm_90 AOT kernel library is not built in this copy of fish_scales_ops")


# =============================================================================
# Internal Launch Helpers
# =============================================================================

def _launch_smallm_prequant(
    x_fp8: torch.Tensor,
    sx_int32: torch.Tensor,
    w_fp8: torch.Tensor,
    sw_int32: torch.Tensor,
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
    dev = x_fp8.device
    m_pad = (M + 3) & ~3
    y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else _dummy_u16(dev)
    r_u16 = residual.view(torch.uint16).view(-1) if residual is not None else _dummy_u16(dev)
    pdl = _dense_pdl_flag(get_tuning_table()["families"]["dense_smallm"])
    sm_count = max(1, ctx.sm_count)

    with device_guard(dev):
        if M <= 8:
            use_rt2 = (N % 32 == 0) and (K <= 1024)
            if not use_rt2:
                ntg_rt1 = N // 16
                passes = (ntg_rt1 + sm_count - 1) // sm_count
                grid_x = (ntg_rt1 + passes - 1) // passes
                _cached_kernel("dense_smallm_prequant_m8_rt1_sm120")(
                    x_fp8.view(torch.uint8).view(-1),
                    _raw_flat_i32(sx_int32),
                    w_fp8.view(torch.uint8).view(-1),
                    _raw_flat_i32(sw_int32),
                    b_u16,
                    r_u16,
                    y.view(torch.uint16).view(-1),
                    M,
                    N,
                    K,
                    m_pad,
                    has_bias,
                    has_res,
                    act_code,
                    grid_x,
                    pdl,
                )
            else:
                ntg = N // 32
                grid_x = min(ntg, sm_count * 2)
                _cached_kernel("dense_smallm_prequant_m8_sm120")(
                    x_fp8.view(torch.uint8).view(-1),
                    _raw_flat_i32(sx_int32),
                    w_fp8.view(torch.uint8).view(-1),
                    _raw_flat_i32(sw_int32),
                    b_u16,
                    r_u16,
                    y.view(torch.uint16).view(-1),
                    M,
                    N,
                    K,
                    m_pad,
                    has_bias,
                    has_res,
                    act_code,
                    grid_x,
                    pdl,
                )
        elif M <= 16 and (N % 32 == 0) and K <= 2048 and (K <= 1024 or (N // 16) > sm_count):
            ntg = N // 32
            grid_x = min(ntg, sm_count * 2)
            _cached_kernel("dense_smallm_prequant_m16_rt2_sm120")(
                x_fp8.view(torch.uint8).view(-1),
                _raw_flat_i32(sx_int32),
                w_fp8.view(torch.uint8).view(-1),
                _raw_flat_i32(sw_int32),
                b_u16,
                r_u16,
                y.view(torch.uint16).view(-1),
                M,
                N,
                K,
                m_pad,
                has_bias,
                has_res,
                act_code,
                grid_x,
                pdl,
            )
        else:
            ntg = N // 16
            grid_y = 1 if M <= 32 else 2
            grid_x = min(ntg, max(1, sm_count // grid_y))
            _cached_kernel("dense_smallm_prequant_sm120")(
                x_fp8.view(torch.uint8).view(-1),
                _raw_flat_i32(sx_int32),
                w_fp8.view(torch.uint8).view(-1),
                _raw_flat_i32(sw_int32),
                b_u16,
                r_u16,
                y.view(torch.uint16).view(-1),
                M,
                N,
                K,
                m_pad,
                has_bias,
                has_res,
                act_code,
                grid_x,
                grid_y,
                pdl,
            )
    return y


def _launch_smallm_bf16x(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    sw_int32: torch.Tensor,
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
    dev = x.device
    y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else _dummy_u16(dev)
    r_u16 = residual.view(torch.uint16).view(-1) if residual is not None else _dummy_u16(dev)
    pdl = _dense_pdl_flag(get_tuning_table()["families"]["dense_smallm"])
    sm_count = max(1, ctx.sm_count)

    with device_guard(dev):
        if M <= 8:
            use_rt2 = (N % 32 == 0) and (K <= 1024)
            if not use_rt2:
                ntg_rt1 = N // 16
                passes = (ntg_rt1 + sm_count - 1) // sm_count
                grid_x = (ntg_rt1 + passes - 1) // passes
                _cached_kernel("dense_smallm_bf16x_m8_rt1_sm120")(
                    x.view(-1).view(torch.int64),
                    w_fp8.view(torch.uint8).view(-1),
                    _raw_flat_i32(sw_int32),
                    b_u16,
                    r_u16,
                    y.view(torch.uint16).view(-1),
                    M,
                    N,
                    K,
                    has_bias,
                    has_res,
                    act_code,
                    grid_x,
                    pdl,
                )
            else:
                ntg = N // 32
                grid_x = min(ntg, sm_count * 2)
                _cached_kernel("dense_smallm_bf16x_m8_sm120")(
                    x.view(-1).view(torch.int64),
                    w_fp8.view(torch.uint8).view(-1),
                    _raw_flat_i32(sw_int32),
                    b_u16,
                    r_u16,
                    y.view(torch.uint16).view(-1),
                    M,
                    N,
                    K,
                    has_bias,
                    has_res,
                    act_code,
                    grid_x,
                    pdl,
                )
        elif M <= 16 and (N % 32 == 0) and K <= 2048 and (K <= 1024 or (N // 16) > sm_count):
            ntg = N // 32
            grid_x = min(ntg, sm_count * 2)
            _cached_kernel("dense_smallm_bf16x_m16_rt2_sm120")(
                x.view(-1).view(torch.int64),
                w_fp8.view(torch.uint8).view(-1),
                _raw_flat_i32(sw_int32),
                b_u16,
                r_u16,
                y.view(torch.uint16).view(-1),
                M,
                N,
                K,
                has_bias,
                has_res,
                act_code,
                grid_x,
                pdl,
            )
        else:
            ntg = N // 16
            grid_y = 1 if M <= 32 else 2
            grid_x = min(ntg, max(1, sm_count // grid_y))
            _cached_kernel("dense_smallm_bf16x_sm120")(
                x.view(-1).view(torch.int64),
                w_fp8.view(torch.uint8).view(-1),
                _raw_flat_i32(sw_int32),
                b_u16,
                r_u16,
                y.view(torch.uint16).view(-1),
                M,
                N,
                K,
                has_bias,
                has_res,
                act_code,
                grid_x,
                grid_y,
                pdl,
            )
    return y


def _launch_bsfp8_gemm(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx_i32: torch.Tensor,
    sw_i32: torch.Tensor,
    M: int,
    N: int,
    K: int,
    ctx: DeviceContext,
) -> torch.Tensor:
    dev = x_fp8.device
    y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    sx_stride = int(sx_i32.shape[0])
    sw_stride = int(sw_i32.shape[0])
    split_k, swizzle_log2, pdl = _compute_split_k(M, N, K, 64, 128, "dense_bsfp8", ctx)
    tiles_m = (M + 63) // 64
    tiles_n = (N + 127) // 128
    grid_x = tiles_m * tiles_n

    with device_guard(dev):
        if split_k == 1:
            _cached_kernel("dense_bsfp8_sm120")(
                x_fp8.view(torch.uint8).view(-1),
                w_fp8.view(torch.uint8).view(-1),
                _raw_flat_i32(sx_i32),
                _raw_flat_i32(sw_i32),
                y.view(torch.uint16).view(-1),
                M,
                N,
                K,
                sx_stride,
                sw_stride,
                swizzle_log2,
                grid_x,
                pdl,
            )
        else:
            partials = alloc_workspace(split_k * M * N * 4, dev).view(torch.float32)
            _cached_kernel("dense_bsfp8_splitk_sm120")(
                x_fp8.view(torch.uint8).view(-1),
                w_fp8.view(torch.uint8).view(-1),
                _raw_flat_i32(sx_i32),
                _raw_flat_i32(sw_i32),
                partials,
                M,
                N,
                K,
                sx_stride,
                sw_stride,
                split_k,
                swizzle_log2,
                grid_x,
                pdl,
            )
            red_ctas = min(max(1, (M * N + 255) // 256), max(1, ctx.sm_count) * 16)
            dummy = _dummy_u16(dev)
            _cached_kernel("dense_splitk_reduce_bf16_sm120")(
                partials,
                dummy,
                dummy,
                y.view(torch.uint16).view(-1),
                M,
                N,
                split_k,
                0,
                0,
                0,
                red_ctas,
                pdl,
            )
    return y


# =============================================================================
# SM100/SM103 (B200 / B300) CuTe-DSL AOT Dense MXFP8 & Quantized-Out Dispatch
# =============================================================================

def _sm100_clc_clusters(M: int, N: int, tm: int, tn: int, cm: int, cn: int, sw: int) -> int:
    """Upper bound on CLC gridDim.z clusters (must be <= 65535 for CUDA launch)."""
    m_ctas = (M + tm - 1) // tm
    n_ctas = (N + tn - 1) // tn
    m_cl = (m_ctas + cm - 1) // cm
    n_cl = (n_ctas + cn - 1) // cn
    if sw > 1:
        n_cl = ((n_cl + sw - 1) // sw) * sw
    return m_cl * n_cl


def _sm100_pick_dense_kernel(
    M: int,
    N: int,
    K: int,
    has_epi: bool,
    ctx: DeviceContext,
) -> tuple[str, str, int]:
    """Select empirically optimal B300 CuTe-DSL AOT dense kernel.

    Returns (kernel_name, kind, extra) where:
      - kind == 'sk': Swap-AB in-cluster DSMEM Split-K (extra = wf_stages)
      - kind == 'sp': Swap-AB persistent (extra = wf_stages)
      - kind == 'peak': Non-swap-AB Peak-MFU (extra = max_active_clusters)
    """
    sm_count = max(1, ctx.sm_count)
    mac_1x1 = sm_count
    mac_2x1 = max(1, sm_count // 2)
    suf = "_epi" if has_epi else "_id"

    # Non-128-multiple N (e.g. linear_fp8 with N=64) -> non-swap-AB 1-SM 128x64
    if N % 128 != 0:
        return f"sm100_peak_128x64_c1x1{suf}", "peak", mac_1x1

    tuning = get_tuning_table(10)
    sm_cfg = tuning["families"]["dense_smallm"]
    pdl = _dense_pdl_flag(sm_cfg)
    decode_m_max = int(tuning["host_family_select"].get("smallm_m_max", 128))
    wf_min_k = int(sm_cfg.get("splitk_min_k_blocks", 8))
    wf_1 = 2 if pdl else 0

    tiles_n = N // 128
    k_blks = K // 128
    wf = wf_1 if k_blks >= wf_min_k else 0

    # Tier 0: Decode & narrow-N Swap-AB band (M <= 128)
    if M <= decode_m_max:
        if M <= 8:
            if tiles_n * 4 <= sm_count and k_blks >= 16:
                return f"sm100_sk_128x8_s4{suf}", "sk", wf
            if tiles_n * 2 <= sm_count and k_blks >= 8:
                return f"sm100_sk_128x8_s2{suf}", "sk", wf
            return f"sm100_sp_128x8{suf}", "sp", wf
        if M <= 16:
            if tiles_n * 4 <= sm_count and k_blks >= 32:
                return f"sm100_sk_128x16_s4{suf}", "sk", wf
            if tiles_n * 2 <= sm_count and k_blks >= 10:
                return f"sm100_sk_128x16_s2{suf}", "sk", wf
            return f"sm100_sp_128x16{suf}", "sp", wf
        if M <= 32:
            if tiles_n * 4 <= sm_count and k_blks >= 40:
                return f"sm100_sk_128x32_s4{suf}", "sk", wf
            if tiles_n * 2 <= sm_count and k_blks >= 16:
                return f"sm100_sk_128x32_s2{suf}", "sk", wf
            return f"sm100_sp_128x32{suf}", "sp", wf
        if M <= 64:
            if tiles_n * 4 <= sm_count and k_blks >= 32:
                return f"sm100_sk_128x64_s4{suf}", "sk", wf
            if tiles_n * 2 <= sm_count and k_blks >= 16:
                return f"sm100_sk_128x64_s2{suf}", "sk", wf
            return f"sm100_sp_128x64{suf}", "sp", wf
        # 64 < M <= 128: narrow-N Split-K / 1-wave short-K Swap-AB
        if tiles_n * 8 <= sm_count and k_blks >= 32:
            return f"sm100_sk_128x64_s4{suf}", "sk", wf
        if tiles_n * 4 <= sm_count and k_blks >= 16:
            return f"sm100_sk_128x64_s2{suf}", "sk", wf
        if tiles_n * 2 <= sm_count and K <= 2560:
            return f"sm100_sp_128x64{suf}", "sp", wf

    # Tier 1: Mid-M & Large-M Peak-MFU Non-Swap-AB kernels
    if has_epi:
        if M <= 512 and N <= 2048:
            return "sm100_peak_128x64_c1x1_epi", "peak", mac_1x1
        if M >= 1024 and N >= 2048 and K % 256 == 0:
            return "sm100_peak_256x192_k256_c2x1_epi", "peak", mac_2x1
        if M >= 512 and N >= 1280:
            return "sm100_peak_256x192_c2x1_epi", "peak", mac_2x1
        if M >= 256 and N >= 1280:
            return "sm100_peak_128x192_c1x1_epi", "peak", mac_1x1
        return "sm100_peak_128x64_c1x1_epi", "peak", mac_1x1

    # Identity peak routing
    if (M <= 512 and N <= 2048) or (((M + 127) // 128) * ((N + 63) // 64) <= sm_count):
        return "sm100_peak_128x64_c1x1_id", "peak", mac_1x1
    if M >= 8192 and N >= 8192 and K >= 4096 and _sm100_clc_clusters(M, N, 128, 256, 2, 1, 8) <= 65535:
        return "sm100_peak_256x256_c2x1_ns_clc_sw8_id", "peak", mac_2x1
    if M >= 2048 and N >= 8192 and _sm100_clc_clusters(M, N, 128, 256, 2, 1, 4) <= 65535:
        return "sm100_peak_256x256_c2x1_clc_sw4_id", "peak", mac_2x1
    if M >= 2048 and N >= 3072 and N <= 4096 and K % 256 == 0 and K >= 2048:
        return "sm100_peak_256x192_k256_c2x1_id", "peak", mac_2x1
    if M >= 1024 and N == 2048 and K <= 2560:
        return "sm100_peak_128x256_c1x1_id", "peak", mac_1x1
    if M >= 256 and N >= 1280:
        return "sm100_peak_256x192_c2x1_id", "peak", mac_2x1
    return "sm100_peak_256x256_c2x1_st_sw8_id", "peak", mac_2x1


def _launch_sm100_dense_mxfp8(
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
    ctx: DeviceContext,
) -> torch.Tensor:
    dev = x_fp8.device
    y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    has_epi = (has_bias != 0) or (has_res != 0) or (act_code != 0)
    kname, kind, extra = _sm100_pick_dense_kernel(M, N, K, has_epi, ctx)
    sfx_u8 = _raw_flat_i32(sx_int32).view(torch.uint8)
    sfw_u8 = _raw_flat_i32(sw_int32).view(torch.uint8)
    b_t = bias if bias is not None else _dummy_bf16_1d(dev)
    r_t = residual if residual is not None else _dummy_bf16_2d(dev)
    fn = _cached_kernel(kname)
    log_stderr(f"sm100 dense route={kname} kind={kind} M={M} N={N} K={K} epi={int(has_epi)}")

    with device_guard(dev):
        if kind == "sk":
            fn(w_fp8, x_fp8, y, sfw_u8, sfx_u8, b_t, r_t, has_bias, has_res, act_code, extra)
        elif kind == "sp":
            mac = max(1, ctx.sm_count // 2) if "_c2x1_" in kname else max(1, ctx.sm_count)
            fn(w_fp8, x_fp8, y, sfw_u8, sfx_u8, b_t, r_t, has_bias, has_res, act_code, extra, mac)
        else:
            fn(x_fp8, w_fp8, y, sfx_u8, sfw_u8, b_t, r_t, has_bias, has_res, act_code, extra)
    return y


def _launch_sm100_dense_mxfp8_qout(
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
    ctx: DeviceContext,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = x_fp8.device
    m_pad = ((M + 127) // 128) * 128
    xq = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=dev)
    sq = torch.empty((m_pad * (N >> 7),), dtype=torch.int32, device=dev)
    if M == 0 or N == 0:
        return xq, sq

    fam_cfg = get_tuning_table(10)["families"]["dense_mxfp8"]
    use_2sm = (
        M >= int(fam_cfg.get("qout_2sm_min_m", 4096))
        and N >= int(fam_cfg.get("qout_2sm_min_n", 8192))
    )
    kname = "sm100_qout_256x128_c2x1" if use_2sm else "sm100_qout_128x128_c1x1"
    mac = max(1, ctx.sm_count // 2) if use_2sm else max(1, ctx.sm_count)
    sfx_u8 = _raw_flat_i32(sx_int32).view(torch.uint8)
    sfw_u8 = _raw_flat_i32(sw_int32).view(torch.uint8)
    b_t = bias if bias is not None else _dummy_bf16_1d(dev)
    fn = _cached_kernel(kname)
    log_stderr(f"sm100 dense_qout route={kname} M={M} N={N} K={K}")

    with device_guard(dev):
        fn(x_fp8, w_fp8, xq.view(torch.uint32).reshape(-1), sq, sfx_u8, sfw_u8, b_t, has_bias, act_code, mac)
    return xq, sq


# =============================================================================
# Dense GEMM Raw Ops (exact 0.3.0 signatures, schemas, checks, and semantics)
# =============================================================================

def linear_mxfp8_raw(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx_int32: torch.Tensor,
    sw_int32: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    act: int = 0,
) -> torch.Tensor:
    op = "fish_scales_ops::linear_mxfp8_raw"
    if not (x_fp8.is_cuda and w_fp8.is_cuda):
        raise RuntimeError("x/w must be on CUDA")
    if x_fp8.dtype != torch.float8_e4m3fn or w_fp8.dtype != torch.float8_e4m3fn:
        raise RuntimeError("x_fp8 / w_fp8 must be float8_e4m3fn")
    if sx_int32.dtype != torch.int32 or sw_int32.dtype != torch.int32:
        raise RuntimeError("sx / sw must be int32 (packed UE8M0)")
    if x_fp8.dim() != 2 or w_fp8.dim() != 2:
        raise RuntimeError("x_fp8 / w_fp8 must be 2D")

    M, K = int(x_fp8.shape[0]), int(x_fp8.shape[1])
    N = int(w_fp8.shape[0])
    if int(w_fp8.shape[1]) != K:
        raise RuntimeError("w.size(1) must match x.size(1)")
    if K % 128 != 0:
        raise RuntimeError("K must be a multiple of 128")
    if N % 128 != 0:
        raise RuntimeError("N must be a multiple of 128 (BlockScaled atom requires it)")

    require_tma_aligned(x_fp8, op, "x_fp8")
    require_tma_aligned(sx_int32, op, "sx_int32")
    if M > 0:
        require_tma_aligned(w_fp8, op, "w_fp8")
        require_tma_aligned(sw_int32, op, "sw_int32")

    has_bias, has_res, act_code = _validate_dense_epilogue(op, bias, residual, act, M, N, x_fp8.device)
    ctx = _require_blackwell_dense(op, x_fp8.device)

    dev = x_fp8.device
    if w_fp8.device != dev or sx_int32.device != dev or sw_int32.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")
    if ctx.sm_major == 10 and residual is not None and (residual.data_ptr() % 16 != 0 or (M > 1 and (N * 2) % 16 != 0)):
        raise NotImplementedError(
            f"{op} ({ctx.arch_label}): residual rows must be 16-byte aligned (got ptr%16={residual.data_ptr() % 16})"
        )
    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=torch.bfloat16, device=dev)

    x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
    w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()

    if ctx.sm_major == 10:
        return _launch_sm100_dense_mxfp8(
            x_c, w_c, sx_int32, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K, ctx
        )

    if select_dense_family(M, N, K, bf16x=False, quantized=False, ctx=ctx) == "sm120.smallm":
        return _launch_smallm_prequant(
            x_c, sx_int32, w_c, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K, ctx
        )

    m_pad = (M + 3) & ~3
    y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else _dummy_u16(dev)
    r_u16 = residual.view(torch.uint16).view(-1) if residual is not None else _dummy_u16(dev)

    tm, tn, _, _, split_k, swizzle_log2, pdl = _plan_mxfp8_dense(M, N, K, ctx)

    with device_guard(dev):
        if split_k == 1:
            tiles_m = (M + tm - 1) // tm
            tiles_n = N // tn
            if tm in (256, 128) and tn == 128:
                cfg = get_config()
                fam_cfg = get_tuning_table()["families"]["dense_mxfp8"]
                bi, force = resolve_force_and_bi(
                    fam_cfg, force_override=_parse_force_ksplit(), arch_major=ctx.sm_major
                )
                dp_tiles, sk_tiles, grid_x = _plan_hybrid_sk(
                    tiles_m * tiles_n, K // 128, max(1, ctx.sm_count), bi, cfg.disable_streamk or (force == 1)
                )
                if tm == 256:
                    kname = "dense_mxfp8_bf16_256x128_sm120"
                    slot_bytes = 131072
                else:
                    kname = "dense_mxfp8_bf16_sm120"
                    slot_bytes = 65536
                if sk_tiles > 0:
                    partials = alloc_workspace(grid_x * slot_bytes, dev).view(torch.float32)
                    flags = _sk_flags_i32(dev, grid_x)
                else:
                    partials = _dummy_f32(dev)
                    flags = _dummy_i32(dev)
                _cached_kernel(kname)(
                    x_c.view(torch.uint8).view(M, K),
                    w_c.view(torch.uint8).view(N, K),
                    _raw_flat_i32(sx_int32),
                    _raw_flat_i32(sw_int32),
                    b_u16,
                    r_u16,
                    y.view(torch.uint16).view(-1),
                    partials,
                    flags,
                    M,
                    N,
                    K,
                    m_pad,
                    has_bias,
                    has_res,
                    act_code,
                    swizzle_log2,
                    dp_tiles,
                    sk_tiles,
                    grid_x,
                    pdl,
                )
            else:
                grid_x = tiles_m * tiles_n
                if tm == 128 and tn == 64:
                    kname = "dense_mxfp8_bf16_128x64_sm120"
                elif tm == 64 and tn == 64:
                    kname = "dense_mxfp8_bf16_64x64_sm120"
                else:
                    kname = "dense_mxfp8_bf16_32x64_sm120"
                _cached_kernel(kname)(
                    x_c.view(torch.uint8).view(M, K),
                    w_c.view(torch.uint8).view(N, K),
                    _raw_flat_i32(sx_int32),
                    _raw_flat_i32(sw_int32),
                    b_u16,
                    r_u16,
                    y.view(torch.uint16).view(-1),
                    M,
                    N,
                    K,
                    m_pad,
                    has_bias,
                    has_res,
                    act_code,
                    swizzle_log2,
                    grid_x,
                    pdl,
                )
        else:
            tiles_m = (M + 63) // 64
            tiles_n = N // 64
            grid_x = tiles_m * tiles_n
            partials = alloc_workspace(split_k * M * N * 4, dev).view(torch.float32)
            _cached_kernel("dense_mxfp8_splitk_sm120")(
                x_c.view(torch.uint8).view(M, K),
                w_c.view(torch.uint8).view(N, K),
                _raw_flat_i32(sx_int32),
                _raw_flat_i32(sw_int32),
                partials,
                M,
                N,
                K,
                m_pad,
                split_k,
                swizzle_log2,
                grid_x,
                pdl,
            )
            elems_per_thread = 8 if (N % 8 == 0) else (2 if (N % 2 == 0) else 1)
            red_work = (M * N + elems_per_thread - 1) // elems_per_thread
            red_ctas = min(max(1, (red_work + 255) // 256), max(1, ctx.sm_count) * 16)
            _cached_kernel("dense_splitk_reduce_bf16_sm120")(
                partials,
                b_u16,
                r_u16,
                y.view(torch.uint16).view(-1),
                M,
                N,
                split_k,
                has_bias,
                has_res,
                act_code,
                red_ctas,
                pdl,
            )
    return y


def linear_mxfp8_bf16x(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    sw_int32: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    act: int = 0,
) -> torch.Tensor:
    op = "fish_scales_ops::linear_mxfp8_bf16x"
    if not (x.is_cuda and w_fp8.is_cuda):
        raise RuntimeError("linear_mxfp8_bf16x: x / w must be on CUDA")
    ctx = get_device_ctx(x.device)
    if ctx.sm_major != 12:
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

    w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
    x_vec16 = (x.data_ptr() % 16 == 0)
    if x_vec16 and select_dense_family(M, N, K, bf16x=True, quantized=False, ctx=ctx) == "sm120.smallm":
        return _launch_smallm_bf16x(
            x, w_c, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K, ctx
        )

    # Quantize x (enforces 8B alignment contract via quantize_1x32_packed), then run linear_mxfp8_raw.
    x_q, sx = quantize_1x32_packed(x, True)
    return linear_mxfp8_raw(x_q, w_c, sx, sw_int32, bias, residual, act)


def linear_mxfp8_quantized_raw(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx_int32: torch.Tensor,
    sw_int32: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    act: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    op = "fish_scales_ops::linear_mxfp8_quantized_raw"
    if not (x_fp8.is_cuda and w_fp8.is_cuda):
        raise RuntimeError(f"{op}: x/w must be on CUDA")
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

    require_tma_aligned(x_fp8, op, "x_fp8")
    require_tma_aligned(sx_int32, op, "sx_int32")
    if M > 0:
        require_tma_aligned(w_fp8, op, "w_fp8")
        require_tma_aligned(sw_int32, op, "sw_int32")

    has_bias, _, act_code = _validate_dense_epilogue(op, bias, None, act, M, N, x_fp8.device)
    ctx = _require_blackwell_dense(op, x_fp8.device)

    dev = x_fp8.device
    if w_fp8.device != dev or sx_int32.device != dev or sw_int32.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")

    if ctx.sm_major == 10:
        x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
        w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        return _launch_sm100_dense_mxfp8_qout(
            x_c, w_c, sx_int32, sw_int32, bias, has_bias, act_code, M, N, K, ctx
        )
    m_pad = (M + 3) & ~3
    kb_out = N >> 7
    xq = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=dev)
    sq_km = torch.empty((kb_out, m_pad), dtype=torch.int32, device=dev)
    if M == 0 or N == 0:
        return xq, sq_km.t()

    x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
    w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
    b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else _dummy_u16(dev)

    _, _, _, _, split_k, swizzle_log2, pdl = _plan_mxfp8_dense(M, N, K, ctx)

    with device_guard(dev):
        if split_k == 1:
            tiles_m = (M + 127) // 128
            tiles_n = N // 128
            grid_x = tiles_m * tiles_n
            _cached_kernel("dense_mxfp8_quant_sm120")(
                x_c.view(torch.uint8).view(M, K),
                w_c.view(torch.uint8).view(N, K),
                _raw_flat_i32(sx_int32),
                _raw_flat_i32(sw_int32),
                b_u16,
                xq.view(torch.uint8).view(-1),
                sq_km.view(-1),
                M,
                N,
                K,
                m_pad,
                has_bias,
                act_code,
                swizzle_log2,
                grid_x,
                pdl,
            )
        else:
            tiles_m = (M + 63) // 64
            tiles_n = N // 64
            grid_x = tiles_m * tiles_n
            partials = alloc_workspace(split_k * M * N * 4, dev).view(torch.float32)
            _cached_kernel("dense_mxfp8_splitk_sm120")(
                x_c.view(torch.uint8).view(M, K),
                w_c.view(torch.uint8).view(N, K),
                _raw_flat_i32(sx_int32),
                _raw_flat_i32(sw_int32),
                partials,
                M,
                N,
                K,
                m_pad,
                split_k,
                swizzle_log2,
                grid_x,
                pdl,
            )
            total_chunks = m_pad * (N >> 3)
            red_ctas = min(max(1, (total_chunks + 255) // 256), max(1, ctx.sm_count) * 16)
            _cached_kernel("dense_splitk_reduce_quant_sm120")(
                partials,
                b_u16,
                xq.view(torch.uint8).view(-1),
                sq_km.view(-1),
                M,
                N,
                m_pad,
                split_k,
                has_bias,
                act_code,
                red_ctas,
                pdl,
            )
    return xq, sq_km.t()


def linear_fp8(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    act: int = 0,
) -> torch.Tensor:
    op = "fish_scales_ops::linear_fp8"
    if not (x_fp8.is_cuda and w_fp8.is_cuda):
        raise RuntimeError("x_fp8 / w_fp8 must be on CUDA")
    if x_fp8.dtype != torch.float8_e4m3fn or w_fp8.dtype != torch.float8_e4m3fn:
        raise RuntimeError("x_fp8 / w_fp8 must be fp8_e4m3")
    if not (x_fp8.is_contiguous() and w_fp8.is_contiguous()):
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

    ctx = get_device_ctx(x_fp8.device)
    require_tma_aligned(x_fp8, op, "x_fp8")
    if sx.dtype == torch.int32 or ctx.sm_major == 9:
        require_tma_aligned(sx, op, "sx")
    if M > 0:
        require_tma_aligned(w_fp8, op, "w_fp8")
        if sw.dtype == torch.int32:
            require_tma_aligned(sw, op, "sw")

    has_bias, has_res, act_code = _validate_dense_epilogue(op, bias, residual, act, M, N, x_fp8.device)
    ctx = get_device_ctx(x_fp8.device)
    dev = x_fp8.device

    if ctx.sm_major == 9:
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
            x_fp8, w_fp8, sx, sw, bias, residual, has_bias, has_res, act_code, M, N, K, ctx
        )

    ctx = _require_blackwell_dense(op, x_fp8.device)
    if w_fp8.device != dev or sx.device != dev or sw.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")

    if ctx.sm_major == 10:
        if N % 16 != 0:
            raise RuntimeError(f"{op}: N must be a multiple of 16 on sm_100/sm_103, got N={N}")
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if sx.dtype == torch.float32:
            if int(sx.shape[1]) != K // 128:
                raise RuntimeError(f"sx.size(1) must be K/128; got {int(sx.shape[1])} for K={K}")
            sx_use = repack_fp8_act_scales(sx, check=False)
        elif sx.dtype == torch.int32:
            sx_use = sx
        else:
            raise RuntimeError(
                "sm_100/sm_103 FP8 scales must be FP32 (quantize_1x128_fp8) or int32 (quantize_1x128_fp8_packed / repack_fp8_act_scales)"
            )
        if sw.dtype == torch.float32:
            if int(sw.shape[1]) != K // 128:
                raise RuntimeError(f"sw.size(1) must be K/128; got {int(sw.shape[1])} for K={K}")
            sw_use = repack_fp8_wgt_scales(sw, check=False)
        elif sw.dtype == torch.int32:
            sw_use = sw
        else:
            raise RuntimeError(
                "sm_100/sm_103 FP8 weight scales must be FP32 (quantize_128x128_fp8) or int32 (repack_fp8_wgt_scales)"
            )
        return _launch_sm100_dense_mxfp8(
            x_fp8, w_fp8, sx_use, sw_use, bias, residual, has_bias, has_res, act_code, M, N, K, ctx
        )

    if has_bias or has_res or act_code != 0:
        raise NotImplementedError(
            f"{op} (sm_120/sm_121, the block-FP8 1x128 dense kernel): the dense epilogue is not "
            "implemented on the sm_120 block-FP8 route; call without bias/residual/activation and "
            "apply it to the bf16 result"
        )

    sx_packed_in = sx.dtype == torch.int32
    sw_packed_in = sw.dtype == torch.int32
    if sx_packed_in != sw_packed_in:
        raise RuntimeError(
            "sx and sw must both be FP32 (auto-pack each call) or both be int32 (pre-packed); got mixed dtypes"
        )

    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=torch.bfloat16, device=dev)

    if not sx_packed_in:
        if sx.dtype != torch.float32 or sw.dtype != torch.float32:
            raise RuntimeError(
                "sm_120 FP8 scales must be FP32 (use quantize_1x128(use_ue8m0=True)) "
                "or int32 (pre-packed via repack_fp8_act_scales / repack_fp8_wgt_scales)"
            )
        k_blocks_in = int(sx.shape[1])
        if k_blocks_in != K // 128:
            raise RuntimeError(f"sx.size(1) must be K/128; got {k_blocks_in} for K={K}")
        if int(sw.shape[1]) != k_blocks_in:
            raise RuntimeError(f"sw must have same K/128 as sx; got {int(sw.shape[1])}")
        # check=False avoids host sync so linear_fp8 stays CUDA-Graph capturable.
        sx_use = repack_fp8_act_scales(sx, check=False)
        sw_use = repack_fp8_wgt_scales(sw, check=False)
    else:
        sx_use = sx
        sw_use = sw

    return _launch_bsfp8_gemm(x_fp8, w_fp8, sx_use, sw_use, M, N, K, ctx)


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
    ctx_early = get_device_ctx(x_bf16.device)
    if ctx_early.sm_major == 10:
        raise RuntimeError(
            "linear_qx (runner path) is not available on sm_100/sm_103; use quantize_1x128_fp8_packed + "
            "linear_fp8 with UE8M0 weight scales (repack_fp8_wgt_scales) instead"
        )
    if not (w_fp8.is_cuda and w_fp8.dtype == torch.float8_e4m3fn and w_fp8.is_contiguous()):
        raise RuntimeError("w_fp8 must be contiguous CUDA fp8_e4m3")
    if x_bf16.dim() != 2 or w_fp8.dim() != 2:
        raise RuntimeError("x and w must be 2D")
    if not (sw.is_cuda and sw.dtype == torch.float32):
        raise RuntimeError("sw must be CUDA float32")

    M, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    N = int(w_fp8.shape[0])
    if int(w_fp8.shape[1]) != K:
        raise RuntimeError("w.size(1) must match x.size(1)")
    if K % 128 != 0:
        raise RuntimeError(f"K must be a multiple of 128 (1x128 activation scale blocks); got K={K}")

    require_bf16_vector_aligned(x_bf16, M, K, 4, op, "x_bf16")
    if M > 0:
        require_tma_aligned(w_fp8, op, "w_fp8")

    has_bias, has_res, act_code = _validate_dense_epilogue(op, bias, residual, act, M, N, x_bf16.device)
    ctx = get_device_ctx(x_bf16.device)
    if ctx.sm_major == 9:
        dev = x_bf16.device
        if w_fp8.device != dev or sw.device != dev:
            raise RuntimeError(f"{op}: all tensors must be on {dev}")
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        x_q, sx = quantize_1x128_contract(x_bf16)
        return launch_sm90_dense_fp8(
            x_q, w_fp8, sx, sw, bias, residual, has_bias, has_res, act_code, M, N, K, ctx
        )

    ctx = _require_sm120_dense(op, x_bf16.device)

    if has_bias or has_res or act_code != 0:
        raise NotImplementedError(
            f"{op} (sm_120/sm_121, the block-FP8 1x128 dense kernel): the dense epilogue is not "
            "implemented on the sm_120 block-FP8 route; call without bias/residual/activation and "
            "apply it to the bf16 result"
        )

    dev = x_bf16.device
    if w_fp8.device != dev or sw.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")
    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=torch.bfloat16, device=dev)

    # 4-byte aligned x_bf16 (e.g. offset 4 or 12 when K % 512 == 0) is accepted by linear_qx;
    # clone once into 16B-aligned storage before quantize_1x128_packed (LDG.64).
    x_use = x_bf16 if (x_bf16.data_ptr() % 8 == 0) else x_bf16.clone()
    x_q, sx_p = quantize_1x128_packed(x_use, True)
    sw_p = repack_fp8_wgt_scales(sw, check=False)
    return _launch_bsfp8_gemm(x_q, w_fp8, sx_p, sw_p, M, N, K, ctx)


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

    ctx = get_device_ctx(x.device)
    if ctx.sm_major == 9:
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
        return launch_sm90_dense_fp8(x_q, w_q, sx, sw, None, None, 0, 0, 0, M, N, K, ctx)

    ctx = _require_blackwell_dense(op, x.device)
    req_align = (8 if (K % 512 == 0) else 4) if ctx.sm_major == 10 else 4
    require_bf16_vector_aligned(x, M, K, req_align, op, "x")

    dev = x.device
    if w.device != dev:
        raise RuntimeError(f"{op}: x and w must be on {dev}")
    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    if K == 0:
        return torch.zeros((M, N), dtype=torch.bfloat16, device=dev)

    if ctx.sm_major == 10:
        x_q, sx = quantize_1x128_packed(x, True)
        w_q, sw_f32 = quantize_128x128(w, True)
        sw = repack_fp8_wgt_scales(sw_f32, check=False)
        return linear_fp8(x_q, w_q, sx, sw, None, None, 0)

    y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    fam_cfg = get_tuning_table()["families"]["dense_bsfp8"]
    swizzle_log2 = max(0, int(fam_cfg.get("raster_swizzle_log2", 0)))
    pdl = _dense_pdl_flag(fam_cfg)
    aligned16 = 1 if (x.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0 and K % 32 == 0) else 0
    tiles_m = (M + 63) // 64
    tiles_n = (N + 127) // 128
    grid_x = tiles_m * tiles_n

    with device_guard(dev):
        _cached_kernel("dense_bf16_sm120")(
            x.view(torch.uint16).view(-1),
            w.view(torch.uint16).view(-1),
            y.view(torch.uint16).view(-1),
            M,
            N,
            K,
            aligned16,
            swizzle_log2,
            grid_x,
            pdl,
        )
    return y
