"""Single-source sm_100/sm_103 dense route query backed by `plan_sm100_dense()` (zero cutlass/JIT imports)."""
from __future__ import annotations

from .._core.device_ctx import DeviceContext, current_device_ctx, get_device_ctx
from .._core.plan import LaunchPlan
from .._ops.dense.sm100 import plan_sm100_dense
from . import _epilogue as E


class PlannedRoute(str):
    """Logical route label (`'sm100.decode'` or `'sm100.cascade'`) carrying its canonical `LaunchPlan`.

    Subclasses `str` so legacy callers comparing `plan(...) == 'sm100.decode'`,
    using it as a dict key, or JSON-serializing it work seamlessly while new
    callers can read `.kernel_id` and `.launch_plan` directly without drift.
    """

    __slots__ = ("launch_plan",)
    launch_plan: LaunchPlan

    def __new__(cls, tier: str, launch_plan: LaunchPlan) -> "PlannedRoute":
        obj = super().__new__(cls, tier)
        obj.launch_plan = launch_plan
        return obj

    @property
    def kernel_id(self) -> str:
        return self.launch_plan.kernel_id


def _resolve_sm100_ctx(device) -> DeviceContext:
    if isinstance(device, DeviceContext):
        return device
    if device is not None:
        return get_device_ctx(device)
    return current_device_ctx()


def served_fields(M: int, N: int, K: int) -> frozenset[str]:
    """Epilogue fields served by fish-scales-ops's unified AOT CuTe-DSL sm_100/sm_103 dense kernels."""
    del M, N, K
    return E.SERVED["sm100.mxfp8"]


def launch_plan(
    M: int,
    N: int,
    K: int,
    epilogue=None,
    device=None,
    *,
    weights_ready: bool = True,
) -> LaunchPlan:
    """Return the exact `LaunchPlan` that `DenseSM100` launches for `(M, N, K, epilogue)`."""
    ctx = _resolve_sm100_ctx(device)
    has_bias = bool(getattr(epilogue, "bias", None) is not None)
    has_res = bool(getattr(epilogue, "residual", None) is not None)
    act_code = int(getattr(epilogue, "act_code", 0))
    quantized = bool(getattr(epilogue, "quantized", False) or getattr(epilogue, "quantized_out", False))
    return plan_sm100_dense(
        M,
        N,
        K,
        ctx=ctx,
        has_bias=has_bias,
        has_res=has_res,
        act_code=act_code,
        quantized=quantized,
        weights_ready=weights_ready,
    )


def plan(
    M: int,
    N: int,
    K: int,
    epilogue=None,
    device=None,
    *,
    weights_ready: bool = True,
) -> PlannedRoute:
    """Return the logical sm_100 route label + canonical `LaunchPlan` for `(M, N, K, epilogue)`."""
    lp = launch_plan(M, N, K, epilogue=epilogue, device=device, weights_ready=weights_ready)
    return PlannedRoute(lp.op_family, lp)
