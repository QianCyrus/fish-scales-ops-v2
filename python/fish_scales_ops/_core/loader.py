"""Lazy multi-arch TVM-FFI AOT kernel loader (sm_90a / sm_100f / sm_103a / sm_120a).

Key invariants:
- Never imported or executed during `import fish_scales_ops`.
- Never imports `cutlass` at runtime (loads bundled libcute_dsl_runtime.so with
  RTLD_GLOBAL, then calls tvm_ffi.load_module on libfso_kernels_<arch>.so).
- Automatically routes to the active GPU's isolated AOT .so by compute
  capability (`sm_major`: 9 -> sm_90a, 10 -> sm_100, 12 -> sm_120a) or symbol suffix.
- Safe to call directly inside first-call CUDA Graph capture with zero eager
  warmup (verified in Phase 0, Stage B0, & Stage H0 PoCs).
"""
from __future__ import annotations

import ctypes
import json
import pathlib
from typing import Any, Callable, Optional

_PKG_DIR = pathlib.Path(__file__).resolve().parent.parent
_LIB_DIR = _PKG_DIR / "_lib"
_REPO_TUNED_DIR = _PKG_DIR.parent.parent / "tuned"

_ARCH_FILES: dict[int, dict[str, str]] = {
    12: {
        "so": "libfso_kernels_sm120a.so",
        "meta": "kernels_meta.json",
        "tuned_pkg": "tuned_sm120a.json",
        "tuned_repo": "sm120a.json",
        "build_flag": "--arch sm_120a",
    },
    10: {
        "so": "libfso_kernels_sm100.so",
        "meta": "kernels_meta_sm100.json",
        "tuned_pkg": "tuned_sm100.json",
        "tuned_repo": "sm100.json",
        "build_flag": "--arch sm_100f",
    },
    9: {
        "so": "libfso_kernels_sm90a.so",
        "meta": "kernels_meta_sm90a.json",
        "tuned_pkg": "tuned_sm90a.json",
        "tuned_repo": "sm90a.json",
        "build_flag": "--arch sm_90a",
    },
}

_MODULES: dict[int, Any] = {}
_METAS: dict[int, dict[str, Any]] = {}
_TUNINGS: dict[int, dict[str, Any]] = {}
_RT_HANDLE: Optional[ctypes.CDLL] = None
_FN_CACHE: dict[tuple[int, str], Callable[..., Any]] = {}


def _resolve_arch_major(arch_major: Optional[int], name_hint: str = "") -> int:
    if arch_major is not None:
        return int(arch_major)
    if name_hint.endswith("_sm90") or "_sm90_" in name_hint:
        return 9
    if name_hint.endswith("_sm100") or "_sm100_" in name_hint or name_hint.startswith("sm100_"):
        return 10
    if name_hint.endswith("_sm120") or "_sm120_" in name_hint:
        return 12
    from .._arch import sm_major

    maj = sm_major()
    return maj if maj in _ARCH_FILES else 12


def _arch_spec(arch_major: int) -> dict[str, str]:
    spec = _ARCH_FILES.get(arch_major)
    if spec is None:
        raise NotImplementedError(f"fish_scales_ops: no AOT kernel library registered for sm_{arch_major}x")
    return spec


def _load_runtime_library() -> None:
    global _RT_HANDLE
    if _RT_HANDLE is not None:
        return
    cand = _LIB_DIR / "libcute_dsl_runtime.so"
    if cand.exists():
        _RT_HANDLE = ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
        return
    try:
        _RT_HANDLE = ctypes.CDLL("libcute_dsl_runtime.so", mode=ctypes.RTLD_GLOBAL)
    except OSError as exc:
        raise RuntimeError(
            f"fish_scales_ops: cannot find libcute_dsl_runtime.so under {_LIB_DIR}. "
            "Run `CUDA_VISIBLE_DEVICES='' python3 build/aot_build.py` to build AOT kernels."
        ) from exc


def _resolve_sm100_artifact(spec: dict[str, str], key: str) -> pathlib.Path:
    """Prefer dedicated sm_103a build artifacts on B300 when present; fall back to sm_100f."""
    default_path = _LIB_DIR / spec[key]
    if key not in ("so", "meta"):
        return default_path
    alt_name = "libfso_kernels_sm103a.so" if key == "so" else "kernels_meta_sm103a.json"
    alt_path = _LIB_DIR / alt_name
    if not alt_path.exists():
        return default_path
    try:
        from .._arch import sm_version

        if sm_version() == (10, 3):
            return alt_path
    except Exception:
        pass
    return default_path


def get_kernels_meta(arch_major: Optional[int] = None) -> dict[str, Any]:
    maj = _resolve_arch_major(arch_major)
    meta = _METAS.get(maj)
    if meta is None:
        spec = _arch_spec(maj)
        meta_path = _resolve_sm100_artifact(spec, "meta") if maj == 10 else (_LIB_DIR / spec["meta"])
        if not meta_path.exists():
            raise RuntimeError(
                f"fish_scales_ops: AOT metadata {meta_path} is missing. "
                f"Run `CUDA_VISIBLE_DEVICES='' python3 build/aot_build.py {spec['build_flag']}` first."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        _METAS[maj] = meta
    return meta


def get_tuning_table(arch_major: Optional[int] = None) -> dict[str, Any]:
    maj = _resolve_arch_major(arch_major)
    tuning = _TUNINGS.get(maj)
    if tuning is None:
        spec = _arch_spec(maj)
        repo_path = _REPO_TUNED_DIR / spec["tuned_repo"]
        packaged = _LIB_DIR / spec["tuned_pkg"]
        path = repo_path if repo_path.exists() else packaged
        if not path.exists():
            raise RuntimeError(f"fish_scales_ops: tuning table not found at {repo_path} or {packaged}")
        tuning = json.loads(path.read_text(encoding="utf-8"))
        _TUNINGS[maj] = tuning
    return tuning


def _ensure_module(arch_major: int) -> Any:
    mod = _MODULES.get(arch_major)
    if mod is not None:
        return mod
    spec = _arch_spec(arch_major)
    so_path = _resolve_sm100_artifact(spec, "so") if arch_major == 10 else (_LIB_DIR / spec["so"])
    if not so_path.exists():
        raise RuntimeError(
            f"fish_scales_ops: AOT kernel library {so_path} is missing. "
            f"Run `CUDA_VISIBLE_DEVICES='' python3 build/aot_build.py {spec['build_flag']}` first."
        )
    _load_runtime_library()
    import tvm_ffi

    mod = tvm_ffi.load_module(str(so_path))
    _MODULES[arch_major] = mod
    return mod


def get_kernel(name: str, arch_major: Optional[int] = None) -> Callable[..., Any]:
    """Return cached TVM-FFI callable for AOT kernel `name`."""
    maj = arch_major if arch_major is not None else _resolve_arch_major(None, name)
    key = (maj, name)
    fn = _FN_CACHE.get(key)
    if fn is not None:
        return fn
    mod = _ensure_module(maj)
    fn = mod.get_function(name)
    if fn is None:
        so_name = _arch_spec(maj)["so"]
        raise RuntimeError(f"fish_scales_ops: AOT kernel symbol {name!r} not found in {so_name}")
    _FN_CACHE[key] = fn
    return fn


def has_aot_library(arch_major: Optional[int] = None) -> bool:
    maj = _resolve_arch_major(arch_major)
    spec = _ARCH_FILES.get(maj)
    if spec is None:
        return False
    so_path = _resolve_sm100_artifact(spec, "so") if maj == 10 else (_LIB_DIR / spec["so"])
    return so_path.exists()
