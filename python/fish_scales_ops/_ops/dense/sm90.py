"""Isolated sm_90 (H200) dense block-FP8 GEMM launcher, router facade, and S2 SwiGLU ops."""
from __future__ import annotations
import os
import sys
from typing import Optional
import torch
from ..._core.buffers import dummy_u16
from ..._core.config import get_config, log_stderr
from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.fast_divmod import fast_divmod_u32_params
from ..._core.loader import get_kernel, get_tuning_table
from ..._core.plan import LaunchPlan
from ..._core.routing import quant_pdl_flag
from .._align import require_bf16_vector_aligned
from ..quant import quantize_128x128, quantize_1x128_contract
from .base import DenseBase, dense_pdl_flag
from .sm90_plan import (
    _BGELU_MAP,
    _NOEPI_MAP,
    _NORMAL_TILES,
    _SPLITK1_MAP,
    _SPLITK2_TH_MAP,
    _SPLITK2_WH_MAP,
    _SWAPAB_C1_MAP,
    _SXTMA_SWAPAB_NAMES,
    _SXTMA_TWINS,
    _bucket_t_splitk1,
    _pick_normal_cached,
    _pick_splitk1,
    _pick_splitk2,
    _pick_swapab_c1,
    _plan_sm90_dense_cached,
    _splitk1_max_m,
    _splitk1_preferred_slices,
    _swapab_sx_arg,
    _sxtma_twin,
)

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
