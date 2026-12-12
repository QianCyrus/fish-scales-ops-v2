"""Single-point architecture registration & host queries for dense GEMM backends.

Wires `DenseBase._DISPATCHER` and registers arch-aware dense family selectors into
`_core.routing` without creating `_core -> _ops` or `base -> subclass` imports.
"""
from __future__ import annotations

from ..._core.device_ctx import ArchDispatcher, DeviceContext, current_device_ctx
from ..._core.loader import has_aot_library
from ..._core.plan import LaunchPlan
from ..._core.routing import register_dense_family_selector
from .base import DenseBase
from .sm90 import DenseSM90, plan_sm90_dense
from .sm100 import DenseSM100, plan_sm100_dense
from .sm120 import DenseSM120, plan_sm120_dense

DENSE_DISPATCHER = ArchDispatcher(
    "dense",
    {9: DenseSM90, 10: DenseSM100, 12: DenseSM120},
)
DenseBase._DISPATCHER = DENSE_DISPATCHER


def plan_dense(
    M: int,
    N: int,
    K: int,
    *,
    ctx: DeviceContext,
    dtype: str = "mxfp8",
    has_bias: bool = False,
    has_res: bool = False,
    act_code: int = 0,
    quantized: bool = False,
    bf16x: bool = False,
    weights_ready: bool = True,
    allow_smallm: bool = True,
    tma_align_ok: bool = True,
) -> LaunchPlan:
    """Arch-aware single-source LaunchPlan query across sm_90 / sm_100 / sm_120."""
    if ctx.sm_major == 9:
        return plan_sm90_dense(
            M, N, K, ctx=ctx, has_bias=has_bias, has_res=has_res, act_code=act_code
        )
    if ctx.sm_major == 10:
        return plan_sm100_dense(
            M,
            N,
            K,
            ctx=ctx,
            dtype=dtype,
            has_bias=has_bias,
            has_res=has_res,
            act_code=act_code,
            quantized=quantized,
            weights_ready=weights_ready,
        )
    if ctx.sm_major == 12:
        return plan_sm120_dense(
            M,
            N,
            K,
            ctx=ctx,
            dtype=dtype,
            has_bias=has_bias,
            has_res=has_res,
            act_code=act_code,
            quantized=quantized,
            bf16x=bf16x,
            weights_ready=weights_ready,
            allow_smallm=allow_smallm,
            tma_align_ok=tma_align_ok,
        )
    raise NotImplementedError(f"dense.plan: unsupported architecture {ctx.arch_label}")


def _select_sm90_family(m: int, n: int, k: int, bf16x: bool, quantized: bool, ctx: DeviceContext) -> str:
    del bf16x, quantized
    if m <= 0 or n <= 0 or k < 128:
        return "sm90.normal"
    return plan_sm90_dense(m, n, k, ctx=ctx).op_family


def _select_sm100_family(m: int, n: int, k: int, bf16x: bool, quantized: bool, ctx: DeviceContext) -> str:
    del bf16x
    if m <= 0 or n <= 0 or k < 128:
        return "sm100.cascade"
    return plan_sm100_dense(m, n, k, quantized=quantized, ctx=ctx).op_family


def _select_sm120_family(m: int, n: int, k: int, bf16x: bool, quantized: bool, ctx: DeviceContext) -> str:
    if quantized or m <= 0 or n <= 0 or k < 128:
        return "sm120.mxfp8"
    return plan_sm120_dense(m, n, k, bf16x=bf16x, quantized=False, ctx=ctx).op_family


register_dense_family_selector(9, _select_sm90_family)
register_dense_family_selector(10, _select_sm100_family)
register_dense_family_selector(12, _select_sm120_family)


def mxfp8_dense_route_sm120(M: int, N: int, K: int) -> list[int]:
    """Host route query consuming `plan_sm120_dense(...)` directly (single source of truth)."""
    ctx = current_device_ctx()
    if ctx.sm_major != 12:
        raise RuntimeError("mxfp8_dense_route_sm120: the current device is not sm_120/sm_121")
    if M < 0 or N <= 0 or K <= 0:
        raise RuntimeError(f"mxfp8_dense_route_sm120: M >= 0, N > 0, K > 0, got {M}, {N}, {K}")
    if M == 0 or K < 128:
        return [64, 64, 4, 2, 0, 1, 0, 0]
    lp = plan_sm120_dense(M, N, K, ctx=ctx, allow_smallm=False)
    tm, tn = int(lp.tile[0]), int(lp.tile[1])
    stages = int(lp.get_extra("stages", 2))
    min_blocks = int(lp.get_extra("min_blocks", 1))
    # [tile_m, tile_n, stages, min_blocks, sched_group, k_split, smallm, scratch_bytes]
    return [tm, tn, stages, min_blocks, 0, int(lp.split_k), 0, int(lp.workspace.size_bytes)]


def jit_compiler_sm90() -> str:
    if current_device_ctx().sm_major == 9 or has_aot_library(9):
        return "CuTe-DSL AOT (sm_90a, TVM-FFI; zero runtime JIT)"
    raise RuntimeError("sm_90 AOT kernel library is not built in this copy of fish_scales_ops")


__all__ = [
    "DENSE_DISPATCHER",
    "DenseSM90",
    "DenseSM100",
    "DenseSM120",
    "jit_compiler_sm90",
    "mxfp8_dense_route_sm120",
    "plan_dense",
]
