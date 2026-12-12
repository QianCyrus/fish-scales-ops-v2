"""Unified immutable LaunchPlan & WorkspaceSpec types and bounded LRU planner cache.

Pure stdlib + DeviceContext module (zero torch / _ops / cutlass / tvm_ffi imports).
All per-architecture backend planners (`Backend.plan(...)`) return `LaunchPlan`
instances cached via `@cached_planner(maxsize=4096)` keyed strictly on immutable
scalars/tuples so decode hot paths incur zero per-call object allocation.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from .device_ctx import DeviceContext

_F = TypeVar("_F", bound=Callable[..., Any])
_REGISTERED_PLAN_CACHES: list[Any] = []


@dataclass(frozen=True, slots=True)
class WorkspaceSpec:
    """Immutable scratch-workspace contract for a planned kernel launch."""

    bytes_expr_or_size: int = 0
    alignment: int = 256
    needs_zero_init: bool = False
    self_resetting: bool = True
    allow_concurrent_reuse: bool = True

    @property
    def size_bytes(self) -> int:
        return int(self.bytes_expr_or_size)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bytes": int(self.bytes_expr_or_size),
            "alignment": int(self.alignment),
            "needs_zero_init": bool(self.needs_zero_init),
            "self_resetting": bool(self.self_resetting),
            "allow_concurrent_reuse": bool(self.allow_concurrent_reuse),
        }


ZERO_WORKSPACE = WorkspaceSpec(
    bytes_expr_or_size=0,
    alignment=256,
    needs_zero_init=False,
    self_resetting=True,
    allow_concurrent_reuse=True,
)


@dataclass(frozen=True, slots=True)
class LaunchPlan:
    """Single-source-of-truth immutable kernel launch plan across all architectures."""

    arch: str
    op_family: str
    kernel_id: str
    grid: tuple[int, int, int]
    cluster: tuple[int, int, int]
    tile: tuple[int, int, int]
    split_k: int
    input_layout: str
    output_layout: str
    workspace: WorkspaceSpec
    pdl: bool
    weights_ready: bool
    epilogue: str
    extra: tuple[tuple[str, Any], ...] = ()

    def get_extra(self, key: str, default: Any = None) -> Any:
        for k, v in self.extra:
            if k == key:
                return v
        return default

    def extra_dict(self) -> dict[str, Any]:
        return dict(self.extra)

    def to_vector_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "op_family": self.op_family,
            "kernel_id": self.kernel_id,
            "grid": [int(self.grid[0]), int(self.grid[1]), int(self.grid[2])],
            "cluster": [int(self.cluster[0]), int(self.cluster[1]), int(self.cluster[2])],
            "tile": [int(self.tile[0]), int(self.tile[1]), int(self.tile[2])],
            "split_k": int(self.split_k),
            "input_layout": self.input_layout,
            "output_layout": self.output_layout,
            "workspace": self.workspace.to_dict(),
            "pdl": bool(self.pdl),
            "weights_ready": bool(self.weights_ready),
            "epilogue": self.epilogue,
            "extra": {k: v for k, v in self.extra},
        }


def arch_tag(ctx: DeviceContext) -> str:
    """Return canonical architecture tag (`sm_90a`, `sm_100f`, `sm_103a`, `sm_120a`, `sm_121a`)."""
    if ctx.sm_major == 9:
        return "sm_90a"
    if ctx.sm_major == 10:
        return "sm_103a" if ctx.sm_minor >= 3 else "sm_100f"
    if ctx.sm_major == 12:
        return "sm_121a" if ctx.sm_minor >= 1 else "sm_120a"
    return ctx.arch_label


def epilogue_label(
    has_bias: int | bool = 0,
    has_res: int | bool = 0,
    act_code: int = 0,
    quantized: bool = False,
) -> str:
    """Return canonical immutable epilogue tag string."""
    b = bool(has_bias)
    r = bool(has_res)
    a = int(act_code) != 0
    q = bool(quantized)
    if not (b or r or a or q):
        return "identity"
    parts: list[str] = []
    if b:
        parts.append("bias")
    if a:
        parts.append("gelu_erf")
    if r:
        parts.append("residual")
    if q:
        parts.append("quantized")
    return "+".join(parts)


def cached_planner(maxsize: int = 4096) -> Callable[[_F], _F]:
    """Bounded LRU cache decorator for pure scalar-keyed LaunchPlan builders."""

    def _decorator(fn: _F) -> _F:
        wrapped = functools.lru_cache(maxsize=maxsize)(fn)
        _REGISTERED_PLAN_CACHES.append(wrapped)
        return wrapped  # type: ignore[return-value]

    return _decorator


def clear_plan_caches() -> None:
    """Clear all registered LaunchPlan LRU caches (used in tests or after config mutations)."""
    for fn in _REGISTERED_PLAN_CACHES:
        fn.cache_clear()


__all__ = [
    "LaunchPlan",
    "WorkspaceSpec",
    "ZERO_WORKSPACE",
    "arch_tag",
    "cached_planner",
    "clear_plan_caches",
    "epilogue_label",
]
