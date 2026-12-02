"""Lazy TVM-FFI AOT kernel loader.

Key invariants:
- Never imported or executed during `import fish_scales_ops`.
- Never imports `cutlass` at runtime (loads bundled libcute_dsl_runtime.so with
  RTLD_GLOBAL, then calls tvm_ffi.load_module on libfso_kernels_sm120a.so).
- Safe to call directly inside first-call CUDA Graph capture with zero eager
  warmup (verified in Phase 0 PoC 7).
"""
from __future__ import annotations

import ctypes
import json
import pathlib
from typing import Any, Callable, Optional

_PKG_DIR = pathlib.Path(__file__).resolve().parent.parent
_LIB_DIR = _PKG_DIR / "_lib"
_REPO_TUNED = _PKG_DIR.parent.parent / "tuned" / "sm120a.json"

_MODULE: Any = None
_META: Optional[dict[str, Any]] = None
_TUNING: Optional[dict[str, Any]] = None
_RT_HANDLE: Optional[ctypes.CDLL] = None
_FN_CACHE: dict[str, Callable[..., Any]] = {}


def _load_runtime_library() -> None:
    global _RT_HANDLE
    if _RT_HANDLE is not None:
        return
    # Prefer bundled libcute_dsl_runtime.so next to libfso_kernels_sm120a.so
    cand = _LIB_DIR / "libcute_dsl_runtime.so"
    if cand.exists():
        _RT_HANDLE = ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
        return
    # Fallback: search standard loader paths without importing cutlass
    try:
        _RT_HANDLE = ctypes.CDLL("libcute_dsl_runtime.so", mode=ctypes.RTLD_GLOBAL)
    except OSError as exc:
        raise RuntimeError(
            f"fish_scales_ops: cannot find libcute_dsl_runtime.so under {_LIB_DIR}. "
            "Run `CUDA_VISIBLE_DEVICES='' python3 build/aot_build.py` to build AOT kernels."
        ) from exc


def get_kernels_meta() -> dict[str, Any]:
    global _META
    if _META is None:
        meta_path = _LIB_DIR / "kernels_meta.json"
        if not meta_path.exists():
            raise RuntimeError(
                f"fish_scales_ops: AOT metadata {meta_path} is missing. "
                "Run `CUDA_VISIBLE_DEVICES='' python3 build/aot_build.py` first."
            )
        _META = json.loads(meta_path.read_text(encoding="utf-8"))
    return _META


def get_tuning_table() -> dict[str, Any]:
    global _TUNING
    if _TUNING is None:
        packaged = _LIB_DIR / "tuned_sm120a.json"
        path = packaged if packaged.exists() else _REPO_TUNED
        if not path.exists():
            raise RuntimeError(f"fish_scales_ops: tuning table not found at {packaged} or {_REPO_TUNED}")
        _TUNING = json.loads(path.read_text(encoding="utf-8"))
    return _TUNING


def _ensure_module() -> Any:
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    so_path = _LIB_DIR / "libfso_kernels_sm120a.so"
    if not so_path.exists():
        raise RuntimeError(
            f"fish_scales_ops: AOT kernel library {so_path} is missing. "
            "Run `CUDA_VISIBLE_DEVICES='' python3 build/aot_build.py` first."
        )
    _load_runtime_library()
    import tvm_ffi

    _MODULE = tvm_ffi.load_module(str(so_path))
    return _MODULE


def get_kernel(name: str) -> Callable[..., Any]:
    """Return cached TVM-FFI callable for AOT kernel `name`."""
    fn = _FN_CACHE.get(name)
    if fn is not None:
        return fn
    mod = _ensure_module()
    fn = mod.get_function(name)
    if fn is None:
        raise RuntimeError(f"fish_scales_ops: AOT kernel symbol {name!r} not found in libfso_kernels_sm120a.so")
    _FN_CACHE[name] = fn
    return fn


def has_aot_library() -> bool:
    return (_LIB_DIR / "libfso_kernels_sm120a.so").exists()
