"""Shared DenseBase class, validation, split-K math, host queries, and lazy ArchDispatcher."""
from __future__ import annotations

import functools
import math
from typing import NamedTuple, Optional

import torch

from ..._core.config import get_config, log_stderr
from ..._core.device_ctx import ArchDispatcher, DeviceContext, current_device_ctx, device_guard
from ..._core.loader import get_tuning_table, has_aot_library
from ..._core.routing import resolve_force_and_bi
from .._align import require_bf16_vector_aligned, require_tma_aligned

# Exact sm_120 small-M route constants from 0.3.0 smallm_route.h
_K_MAX_M = 64
_K_SMEM_MAX = 101376
_K_SMEM_MARGIN = 1024
_K_RING = 8
_K_BUDGET_R1 = 73728.0
_K_N0_R1 = 16384.0
_K_R1_NC_MAX = 5
_K_R1_DRAM_TGS = 128
_K_BUDGET_R2 = 65536.0
_K_N0_R2 = 24576.0
_K_R2_TGS0 = 96.0


class SmallMLaunchPlan(NamedTuple):
    variant: str
    nc: int
    rt: int
    wk: int
    cj: int
    smem: int
    grid_x: int
    grid_y: int


def raw_flat_i32(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy 1-D int32 view in exact underlying memory order starting at t.data_ptr().

    Accepts either a contiguous tensor or a 2-D M/N-fastest tensor whose transpose is contiguous.
    Refuses non-contiguous / row-sliced views where ``.contiguous()`` would silently transpose
    and corrupt the block-scale memory layout.
    """
    if t.is_contiguous():
        return t.view(-1)
    if t.dim() == 2:
        tt = t.t()
        if tt.is_contiguous():
            return tt.view(-1)
    raise ValueError(
        f"scale tensor with shape {list(t.shape)} and strides {tuple(t.stride())} is not a contiguous "
        "or N/M-fastest 2-D block-scale buffer; calling .contiguous() on a strided or row-sliced view "
        "would transpose/corrupt the packed scale layout"
    )


def zero_k_dense_bf16(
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


def dense_pdl_flag(fam_cfg: dict) -> int:
    cfg = get_config()
    return 1 if (cfg.pdl_enabled and int(fam_cfg.get("pdl_enabled", 1)) != 0) else 0


def parse_force_ksplit() -> int:
    raw = get_config().force_ksplit
    if raw is None:
        return -1
    try:
        v = int(raw)
        return v if v >= 1 else -1
    except ValueError:
        return -1


def compute_split_k(
    M: int,
    N: int,
    K: int,
    tile_m: int,
    tile_n: int,
    tuning_family: str,
    ctx: DeviceContext,
) -> tuple[int, int, int]:
    """Parameterized split-K + raster swizzle + PDL from tuned/<arch>.json.

    Honors precedence: batch_invariant > force_route / FSO_FORCE_KSPLIT.
    Returns (split_k, swizzle_log2, pdl).
    """
    cfg = get_config()
    fam_cfg = get_tuning_table(ctx.sm_major)["families"][tuning_family]
    swizzle_log2 = max(0, int(fam_cfg.get("raster_swizzle_log2", 0)))
    pdl = dense_pdl_flag(fam_cfg)

    force_override = parse_force_ksplit()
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
        if num_tiles >= 32:
            target_s = sm_count // num_tiles
        else:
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


# =============================================================================
# Host Query Helpers (exact 0.3.0 sm120 small-M rules & route queries)
# =============================================================================

def _smallm_m16_tiled_ok(m: int, n: int, k: int, sms: int) -> bool:
    """Grid-Y M-tiled m16_rt2/m16_rt1: wins when grid fits 1 wave and L2 activation traffic <= 16 MiB."""
    grid_y = (m + 15) // 16
    if 9 <= m <= 32 and k <= 1024 and (n % 32 == 0):
        ntg2 = n // 32
        if ntg2 * grid_y <= sms and (ntg2 * m * k) <= 8_388_608:
            return True
    ntg = n // 16
    return 9 <= m <= _K_MAX_M and k <= 2048 and ntg <= sms and (ntg * grid_y) <= (sms * 2) and (ntg * m * k) <= 8_388_608


@functools.lru_cache(maxsize=4096)
def _plan_smallm_launch(M: int, N: int, K: int, sm_count: int = 170) -> SmallMLaunchPlan:
    """Single source of truth for SM120 small-M kernel variant, SMEM, and (grid_x, grid_y)."""
    sm = max(1, int(sm_count))
    nb = K // 32
    if M <= 8:
        if (N % 32 == 0) and (K <= 1024):
            ntg = max(1, N // 32)
            passes = (ntg + sm - 1) // sm
            grid_x = (ntg + passes - 1) // passes
            return SmallMLaunchPlan("m8_rt2", 1, 2, 8, 0, 52224, grid_x, 1)
        ntg = max(1, N // 16)
        passes = (ntg + sm - 1) // sm
        grid_x = (ntg + passes - 1) // passes
        cj = 0 if nb <= 160 else 20
        return SmallMLaunchPlan("m8_rt1", 1, 1, 8, cj, 52224, grid_x, 1)
    if M <= 32 and (N % 32 == 0) and (K <= 1024):
        ntg2 = max(1, N // 32)
        grid_y = (M + 15) // 16
        if ntg2 * grid_y <= sm:
            return SmallMLaunchPlan("m16_rt2", 2, 2, 8, 0, 52224, ntg2, grid_y)
    if K <= 2048 and (M > 16 or K <= 512 or N < 1024):
        ntg = max(1, N // 16)
        grid_y = (M + 15) // 16
        max_gx = max(1, (sm * 2) // grid_y)
        passes = (ntg + max_gx - 1) // max_gx
        grid_x = (ntg + passes - 1) // passes
        return SmallMLaunchPlan("m16_rt1", 2, 1, 8, 0, 44544, grid_x, grid_y)
    ntg = max(1, N // 16)
    grid_y = 1 if M <= 32 else 2
    max_gx = max(1, sm // grid_y)
    passes = (ntg + max_gx - 1) // max_gx
    grid_x = (ntg + passes - 1) // passes
    if M <= 16:
        nc, cj = 2, (0 if nb <= 128 else 16)
    else:
        nc, cj = 4, (0 if nb <= 64 else 8)
    return SmallMLaunchPlan("m64", nc, 1, 8, cj, 89088, grid_x, grid_y)


@functools.lru_cache(maxsize=4096)
def _smallm_config(m: int, n: int, k: int, sms: int = 170) -> tuple[int, int, int, int, int]:
    """Return (nc, rt, wk, cj, smem) synchronized with _plan_smallm_launch."""
    plan = _plan_smallm_launch(m, n, k, sms)
    return plan.nc, plan.rt, plan.wk, plan.cj, plan.smem


def _smallm_rule_r1(m: int, n: int, k: int, sms: int) -> bool:
    if m < 1 or m > _K_MAX_M:
        return False
    if _smallm_m16_tiled_ok(m, n, k, sms):
        return True
    nc, rt, wk, cj, _ = _smallm_config(m, n, k, sms)
    if cj != 0 or nc > _K_R1_NC_MAX:
        return False
    ntg = n // (16 * rt)
    # RT=1 runs balanced-wave up to 2x sms for M<=8 (K<=4096) and M<=16 (K<=2048); larger M / RT=2 caps at 1 wave.
    if rt == 1 and ((m <= 8 and k <= 4096) or (m <= 16 and k <= 2048)):
        max_tgs = sms * 2
    else:
        max_tgs = sms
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
    if _smallm_m16_tiled_ok(m, n, k, sms):
        return True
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


@functools.lru_cache(maxsize=4096)
def _sm120_smallm_rules_cached(
    M: int,
    N: int,
    K: int,
    sms: int,
    has_cascade_force: bool,
    smallm_route: str,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    if not _smallm_shape_served(M, N, K):
        return (0, 0, 0, 0, 0, 0, 0, 0, 0)
    nc, rt, wk, cj, smem = _smallm_config(M, N, K, sms)
    r1 = _smallm_rule_r1(M, N, K, sms)
    r2 = _smallm_rule_r2(M, N, K, sms)
    legal = smem <= _K_SMEM_MAX - _K_SMEM_MARGIN and (N % (16 * rt) == 0)
    if not legal or has_cascade_force or smallm_route == "off":
        takes_2b = False
        takes_bf16x = False
    elif smallm_route == "on":
        takes_2b = True
        takes_bf16x = True
    else:
        takes_2b = r1
        takes_bf16x = r2
    return (1 if takes_2b else 0, 1 if takes_bf16x else 0, 1 if r1 else 0, 1 if r2 else 0, nc, rt, wk, cj, smem)


def sm120_smallm_rules_impl(M: int, N: int, K: int, sms: int) -> list[int]:
    if M < 0 or N < 0 or K < 0 or M > (1 << 30) or N > (1 << 30) or K > (1 << 30):
        raise RuntimeError(f"sm120_smallm_rules: M, N, K must be in [0, 2^30], got {M}, {N}, {K}")
    if sms < 1 or sms > (1 << 16):
        raise RuntimeError(f"sm120_smallm_rules: sms must be in [1, 65536], got {sms}")
    cfg = get_config()
    return list(
        _sm120_smallm_rules_cached(
            int(M), int(N), int(K), int(sms), bool(cfg.has_cascade_force), str(cfg.smallm_route)
        )
    )


def mxfp8_dense_smallm_route_sm120(M: int, N: int, K: int, bf16x: bool) -> list[int]:
    ctx = current_device_ctx()
    if ctx.sm_major != 12:
        raise RuntimeError("mxfp8_dense_smallm_route_sm120: the current device is not sm_120/sm_121")
    if M < 0 or N <= 0 or K <= 0:
        raise RuntimeError(f"mxfp8_dense_smallm_route_sm120: M >= 0, N > 0, K > 0, got {M}, {N}, {K}")
    sm = max(1, ctx.sm_count)
    r = sm120_smallm_rules_impl(M, N, K, sm)
    use = r[1] if bf16x else r[0]
    nc, rt, wk, cj, layout_smem = r[4], r[5], r[6], r[7], r[8]
    if rt > 0:
        plan = _plan_smallm_launch(M, N, K, sm)
        grid = plan.grid_x * plan.grid_y
        launch_smem = plan.smem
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
    from .sm120 import plan_hybrid_sk, plan_mxfp8_dense

    tm, tn, stages, min_blocks, split_k, _, _ = plan_mxfp8_dense(M, N, K, ctx)
    if split_k > 1:
        scratch = split_k * M * N * 4
    elif tm in (256, 128) and tn == 128:
        cfg = get_config()
        fam_cfg = get_tuning_table(ctx.sm_major)["families"]["dense_mxfp8"]
        bi, force = resolve_force_and_bi(fam_cfg, force_override=parse_force_ksplit(), arch_major=ctx.sm_major)
        tiles = ((M + tm - 1) // tm) * max(1, N // tn)
        _, sk_tiles, grid_x = plan_hybrid_sk(
            tiles, K // 128, max(1, ctx.sm_count), bi, cfg.disable_streamk or (force == 1)
        )
        scratch = grid_x * (131072 if tm == 256 else 65536) if sk_tiles > 0 else 0
    else:
        scratch = 0
    # [tile_m, tile_n, stages, min_blocks, sched_group, k_split, smallm, scratch_bytes]
    return [tm, tn, stages, min_blocks, 0, split_k, 0, scratch]


def jit_compiler_sm90() -> str:
    if current_device_ctx().sm_major == 9 or has_aot_library(9):
        return "CuTe-DSL AOT (sm_90a, TVM-FFI; zero runtime JIT)"
    raise RuntimeError("sm_90 AOT kernel library is not built in this copy of fish_scales_ops")


class DenseBase:
    """Base class for per-architecture dense GEMM launchers and lazy ArchDispatcher."""

    _DISPATCHER: Optional[ArchDispatcher] = None

    def __init__(self, ctx: DeviceContext) -> None:
        self.ctx = ctx
        self.sm_major = ctx.sm_major
        self.sm_count = max(1, ctx.sm_count)

    @classmethod
    def for_device(cls, device: torch.device, op: str) -> "DenseBase":
        dispatcher = cls._DISPATCHER
        if dispatcher is None:
            from .sm90 import DenseSM90
            from .sm100 import DenseSM100
            from .sm120 import DenseSM120

            dispatcher = ArchDispatcher(
                "dense",
                {9: DenseSM90, 10: DenseSM100, 12: DenseSM120},
            )
            cls._DISPATCHER = dispatcher
        return dispatcher.get(device, op_name=op)

    def _require_blackwell_error(self, op: str) -> NotImplementedError:
        return NotImplementedError(
            f"{op}: MXFP8/BSFP8 AOT dense kernels require sm_100/sm_103 or sm_120/sm_121; "
            f"this device is {self.ctx.arch_label}"
        )

    @staticmethod
    def _validate_linear_qx_operands(
        op: str,
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        sw: torch.Tensor,
        bias: Optional[torch.Tensor],
        residual: Optional[torch.Tensor],
        act: int,
    ) -> tuple[int, int, int, int, int, int]:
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
        if M > 0 and N > 0 and K > 0:
            n_blocks = (N + 127) // 128
            k_blocks = K // 128
            if sw.dim() != 2 or int(sw.shape[0]) < n_blocks or int(sw.shape[1]) != k_blocks:
                raise RuntimeError(
                    f"{op}: sw must be 2D with shape >= [{n_blocks}, {k_blocks}]; got {list(sw.shape)}"
                )
            if not sw.is_contiguous():
                raise ValueError(
                    f"{op}: sw with shape {list(sw.shape)} and strides {tuple(sw.stride())} must be contiguous"
                )

        has_bias, has_res, act_code = _validate_dense_epilogue(op, bias, residual, act, M, N, x_bf16.device)
        return M, N, K, has_bias, has_res, act_code

    def linear_mxfp8_raw(
        self,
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
    ) -> torch.Tensor:
        raise self._require_blackwell_error("fish_scales_ops::linear_mxfp8_raw")

    def linear_mxfp8_bf16x(
        self,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        act: int = 0,
    ) -> torch.Tensor:
        raise RuntimeError(
            "linear_mxfp8_bf16x: the current device is not sm_120/sm_121 (it is the bf16-x entry of the sm_120 dense "
            "MXFP8 GEMM; other architectures quantize with quantize_1x32_packed and call linear_mxfp8_raw)"
        )

    def linear_mxfp8_quantized_raw(
        self,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise self._require_blackwell_error("fish_scales_ops::linear_mxfp8_quantized_raw")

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
        raise self._require_blackwell_error("fish_scales_ops::linear_fp8")

    def linear_qx(
        self,
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        sw: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        act: int = 0,
    ) -> torch.Tensor:
        raise NotImplementedError(
            f"fish_scales_ops::linear_qx: MXFP8/BSFP8 AOT dense kernels require sm_120/sm_121; "
            f"this device is {self.ctx.arch_label}"
        )

    def linear_bf16(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        M: int,
        N: int,
        K: int,
    ) -> torch.Tensor:
        raise self._require_blackwell_error("fish_scales_ops::linear_bf16")
