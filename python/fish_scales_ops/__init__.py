"""fish-scales-ops — CuTe-DSL + AOT block-scaled FP8 / MXFP8 dense GEMM, MoE layer
and Flash Attention (Phase 1: RTX 5090 / sm_120).

Public surface matches fish-scales-ops 0.3.0 verbatim:
    fso.__all__ == ["dense", "moe", "attention", "compat", "build_info"]
"""
from __future__ import annotations

import copy

import torch  # noqa: F401

from . import _build_info

_BUILD_INFO = _build_info.read()
_build_info.check_torch(_BUILD_INFO)

# Register all 55 raw ops in pure Python via torch.library ("Combination B").
# Zero C++ libtorch extension, zero `import cutlass`, zero `import tvm_ffi` at import time.
from ._ops import register as _register_ops  # noqa: E402

_register_ops.register_all()

from . import attention, compat, dense, gemm, moe  # noqa: E402

__all__ = ["dense", "moe", "attention", "compat", "build_info"]

__version__ = "0.4.0"  # keep in step with python/pyproject.toml


def _detected_arch_list() -> list[str]:
    import os
    lib_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_lib")
    arches = []
    if os.path.isdir(lib_dir):
        for fn in sorted(os.listdir(lib_dir)):
            if fn.startswith("libfso_kernels_") and fn.endswith(".so"):
                arches.append(fn[len("libfso_kernels_"):-len(".so")])
    return arches or ["sm_120a"]


def build_info() -> dict:
    """How this copy of fish_scales_ops was built, as a new dict on every call."""
    if _BUILD_INFO is None:
        return {
            "source_build": True,
            "version": __version__,
            "torch": str(torch.__version__),
            "backend": "cutedsl_aot_tvm_ffi",
            "arch_list": _detected_arch_list(),
        }
    return copy.deepcopy(_BUILD_INFO)


def __getattr__(name: str):
    if name in ("comm", "gdn", "moe_shared", "quant"):
        import importlib

        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
