#!/usr/bin/env python3
"""Offline CPU-only multi-arch AOT builder for fish-scales-ops V2 (sm_90a / sm_100f / sm_103a / sm_120a).

Compiles every kernel declared in the target arch manifest in parallel into its
own PIC object file (.o) + .cubin + .ptx using content-hash caching, links them
into python/fish_scales_ops/_lib/libfso_kernels_<family>.so, bundles
libcute_dsl_runtime.so (zero `import cutlass` at runtime), emits
kernels_meta*.json, copies tuned/<family>.json, and generates
python/fish_scales_ops/include/fso/activation_contract.h.

Usage:
    CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py [--arch sm_90a|sm_100f|sm_103a|sm_120a] [--jobs 8] [--force] [--family quant]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib
import json
import multiprocessing as mp
import os
import pathlib
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spec.quant_contract import write_activation_contract_h  # noqa: E402

ARCH = "sm_120a"
LIB_DIR = ROOT / "python" / "fish_scales_ops" / "_lib"
HEADER_PATH = ROOT / "python" / "fish_scales_ops" / "include" / "fso" / "activation_contract.h"

_ARCH_CONFIGS: dict[str, dict[str, Any]] = {
    "sm_120a": {
        "manifest_mod": "build.manifest",
        "manifest_attr": "SM120_KERNELS",
        "so_name": "libfso_kernels_sm120a.so",
        "meta_name": "kernels_meta.json",
        "tuned_src": ROOT / "tuned" / "sm120a.json",
        "tuned_dst": "tuned_sm120a.json",
        "common_dirs": (ROOT / "kernels" / "common",),
    },
    "sm_90a": {
        "manifest_mod": "build.manifest_sm90",
        "manifest_attr": "SM90_KERNELS",
        "so_name": "libfso_kernels_sm90a.so",
        "meta_name": "kernels_meta_sm90a.json",
        "tuned_src": ROOT / "tuned" / "sm90a.json",
        "tuned_dst": "tuned_sm90a.json",
        "common_dirs": (ROOT / "kernels" / "sm90",),
    },
    "sm_100f": {
        "manifest_mod": "build.manifest_sm100",
        "manifest_attr": "SM100_KERNELS",
        "so_name": "libfso_kernels_sm100.so",
        "meta_name": "kernels_meta_sm100.json",
        "tuned_src": ROOT / "tuned" / "sm100.json",
        "tuned_dst": "tuned_sm100.json",
        "common_dirs": (ROOT / "kernels" / "common", ROOT / "kernels" / "sm100"),
    },
    "sm_103a": {
        "manifest_mod": "build.manifest_sm100",
        "manifest_attr": "SM100_KERNELS",
        "so_name": "libfso_kernels_sm100.so",
        "meta_name": "kernels_meta_sm100.json",
        "tuned_src": ROOT / "tuned" / "sm100.json",
        "tuned_dst": "tuned_sm100.json",
        "common_dirs": (ROOT / "kernels" / "common", ROOT / "kernels" / "sm100"),
    },
}


def _load_arch_kernels(arch: str):
    cfg = _ARCH_CONFIGS[arch]
    mod = importlib.import_module(cfg["manifest_mod"])
    return getattr(mod, cfg["manifest_attr"])


def _source_hash(arch: str, spec_name: str, module_name: str, extra_files: list[pathlib.Path]) -> str:
    cfg = _ARCH_CONFIGS[arch]
    h = hashlib.sha256()
    h.update(f"{arch}:{spec_name}:{module_name}".encode())
    files = list(extra_files)
    mod_path = ROOT / (module_name.replace(".", "/") + ".py")
    if mod_path.exists():
        files.append(mod_path)
    for cdir in cfg["common_dirs"]:
        if cdir.exists():
            for common in sorted(cdir.glob("common*.py")):
                files.append(common)
            if cdir.name == "common":
                for common in sorted(cdir.glob("*.py")):
                    files.append(common)
    # Cross-module kernel dependencies imported by sm_100 manifests/kernels.
    if arch in ("sm_100f", "sm_103a"):
        for dep in (
            ROOT / "kernels" / "sm120" / "moe_glue.py",
            ROOT / "kernels" / "sm100" / "epi_math_f32x2.py",
            ROOT / "kernels" / "sm100" / "quant.py",
        ):
            if dep.exists():
                files.append(dep)
        vendor_dir = ROOT / "kernels" / "sm100" / "_vendor"
        if vendor_dir.exists():
            for vp in sorted(vendor_dir.rglob("*.py")):
                files.append(vp)
    for manifest_file in sorted((ROOT / "build").glob("manifest*.py")):
        files.append(manifest_file)
    for spec_file in sorted((ROOT / "spec").glob("*.py")):
        files.append(spec_file)
    for p in sorted(set(files)):
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _compile_one_worker(args_tuple: tuple[str, str, str, bool]) -> dict[str, Any]:
    """Subprocess worker: compile a single kernel on CPU with full dump/cache isolation."""
    arch, spec_name, out_dir_str, force = args_tuple
    out_dir = pathlib.Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / ".work" / spec_name
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    cache_dir = work_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # CRITICAL: set ALL CuTe-DSL env vars and chdir BEFORE importing cutlass!
    # CUTLASS 4.8.x caches Path.cwd() via @lru_cache in get_default_file_dump_root();
    # running inside a fresh spawn worker (max_tasks_per_child=1) guarantees zero
    # cross-kernel .cubin/.ptx or in-process cache collisions.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUTE_DSL_ARCH"] = arch
    os.environ["CUTE_DSL_NO_CACHE"] = "1"
    os.environ["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"
    os.environ["CUTE_DSL_DUMP_DIR"] = str(work_dir)
    os.environ["CUTE_DSL_CACHE_DIR"] = str(cache_dir)
    prev_cwd = os.getcwd()
    os.chdir(work_dir)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    try:
        import cutlass
        import cutlass.cute as cute

        pool = _load_arch_kernels(arch)
        spec = next(k for k in pool if k.name == spec_name)

        obj_path = out_dir / f"{spec.name}.o"
        cubin_path = out_dir / f"{spec.name}.cubin"
        ptx_path = out_dir / f"{spec.name}.ptx"
        hash_path = out_dir / f"{spec.name}.sha256"

        src_hash = _source_hash(arch, spec.name, spec.module, []) + f":dsl={cutlass.__version__}:iso=2"
        if not force and obj_path.exists() and cubin_path.exists() and hash_path.exists():
            if hash_path.read_text(encoding="utf-8").strip() == src_hash:
                return {
                    "name": spec.name,
                    "cached": True,
                    "elapsed_s": 0.0,
                    "obj": str(obj_path),
                    "cubin": str(cubin_path),
                    "hash": src_hash,
                }

        t0 = time.perf_counter()
        mod = importlib.import_module(spec.module)
        fn = getattr(mod, spec.fn)
        # Ensure unique entry symbol/dump basename even for closure factories.
        if hasattr(fn, "_func") and getattr(fn._func, "__name__", None) == "entry":
            fn._func.__name__ = spec.name
            fn._func.__qualname__ = spec.name
        elif getattr(fn, "__name__", None) == "entry":
            fn.__name__ = spec.name
            fn.__qualname__ = spec.name
        fake_args = spec.make_fake_args(cute, cutlass)
        opts = f"--gpu-arch {arch} --enable-tvm-ffi --keep-ptx --keep-cubin"
        compiled = cute.compile(fn, *fake_args, options=opts)
        compiled.export_to_c(str(obj_path), function_name=spec.name, enable_pic=True)

        cubin_bytes = getattr(compiled, "__cubin__", None)
        if cubin_bytes is None:
            raise RuntimeError(f"Kernel {spec.name} did not expose __cubin__ after --keep-cubin")
        if isinstance(cubin_bytes, (str, pathlib.Path)):
            cubin_bytes = pathlib.Path(cubin_bytes).read_bytes()
        cubin_path.write_bytes(cubin_bytes)

        ptx_text = getattr(compiled, "__ptx__", None)
        if ptx_text is not None:
            if isinstance(ptx_text, bytes):
                ptx_path.write_bytes(ptx_text)
            else:
                ptx_path.write_text(str(ptx_text), encoding="utf-8")

        hash_path.write_text(src_hash + "\n", encoding="utf-8")
        elapsed = time.perf_counter() - t0
        return {
            "name": spec.name,
            "cached": False,
            "elapsed_s": round(elapsed, 3),
            "obj": str(obj_path),
            "cubin": str(cubin_path),
            "hash": src_hash,
        }
    except Exception as exc:
        raise RuntimeError(f"Failed compiling {spec_name}: {exc}\n{traceback.format_exc()}") from None
    finally:
        os.chdir(prev_cwd)
        shutil.rmtree(work_dir, ignore_errors=True)


def _run_link(arch: str, obj_paths: list[str], so_path: pathlib.Path, lib_dir: pathlib.Path) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUTE_DSL_ARCH"] = arch
    os.environ["CUTE_DSL_NO_CACHE"] = "1"
    import cutlass
    import cutlass.cute as cute

    runtime_libs = cute.runtime.find_runtime_libraries(enable_tvm_ffi=True)
    bundled: list[str] = []
    link_libs: list[str] = []
    lib_dir.mkdir(parents=True, exist_ok=True)
    for lib_str in runtime_libs:
        p = pathlib.Path(lib_str)
        if p.name.startswith("libcute_dsl_runtime"):
            dst = lib_dir / p.name
            if not dst.exists() or dst.stat().st_size != p.stat().st_size:
                shutil.copy2(p, dst)
            bundled.append(dst.name)
            link_libs.append(str(dst))
        else:
            link_libs.append(str(p))

    rpaths = ["-Wl,-rpath,$ORIGIN"]
    seen_dirs = {str(lib_dir)}
    for lib_str in link_libs:
        d = str(pathlib.Path(lib_str).parent)
        if d not in seen_dirs:
            rpaths.append(f"-Wl,-rpath,{d}")
            seen_dirs.add(d)

    cmd = ["gcc", "-shared", "-o", str(so_path)] + obj_paths + link_libs + rpaths
    subprocess.run(cmd, check=True)
    return {
        "so_path": str(so_path),
        "so_bytes": so_path.stat().st_size,
        "bundled_libs": bundled,
        "cutlass_dsl_version": str(cutlass.__version__),
    }


def build_all(arch: str = ARCH, jobs: int = 8, force: bool = False, family: str | None = None) -> int:
    if arch not in _ARCH_CONFIGS:
        print(f"Unsupported arch={arch!r}; expected one of {sorted(_ARCH_CONFIGS)}")
        return 1
    cfg = _ARCH_CONFIGS[arch]
    t_total = time.perf_counter()
    write_activation_contract_h(HEADER_PATH)

    all_specs = _load_arch_kernels(arch)
    specs = [s for s in all_specs if family is None or s.family == family]
    if not specs:
        print(f"No kernels matched arch={arch!r} family={family!r}")
        return 1

    build_dir = ROOT / "build_artifacts" / arch
    build_dir.mkdir(parents=True, exist_ok=True)
    LIB_DIR.mkdir(parents=True, exist_ok=True)

    os.environ["CUTE_DSL_NO_CACHE"] = "1"
    work = [(arch, s.name, str(build_dir), force) for s in specs]
    results: list[dict[str, Any]] = []
    n_workers = min(max(1, jobs), len(work))
    print(f"[aot_build] Compiling {len(work)} {arch} kernels with {n_workers} isolated spawn worker(s) (CPU-only)...")
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers, mp_context=ctx, max_tasks_per_child=1
    ) as pool:
        futs = {pool.submit(_compile_one_worker, item): item[1] for item in work}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            tag = "CACHED" if r["cached"] else f"{r['elapsed_s']:.2f}s"
            print(f"  {r['name']:44s} [{tag}]", flush=True)

    shutil.rmtree(build_dir / ".work", ignore_errors=True)
    results.sort(key=lambda r: r["name"])
    obj_paths = [r["obj"] for r in results]
    so_path = LIB_DIR / cfg["so_name"]
    link_info = _run_link(arch, obj_paths, so_path, LIB_DIR)

    # Copy tuned/<arch>.json into _lib/ for wheel packaging
    shutil.copy2(cfg["tuned_src"], LIB_DIR / cfg["tuned_dst"])

    # Emit kernels_meta*.json
    by_name = {r["name"]: r for r in results}
    meta = {
        "schema_version": 1,
        "arch": arch,
        "so_file": so_path.name,
        "so_bytes": link_info["so_bytes"],
        "bundled_libs": link_info["bundled_libs"],
        "cutlass_dsl_version": link_info["cutlass_dsl_version"],
        "kernels": {
            s.name: {
                "module": s.module,
                "fn": s.fn,
                "family": s.family,
                "tuning_family": s.tuning_family,
                "route_fields": list(s.route_fields),
                "reg_cap": s.reg_cap,
                "workspace_formula": s.workspace_formula,
                "obj": str(pathlib.Path(by_name[s.name]["obj"]).relative_to(ROOT)),
                "cubin": str(pathlib.Path(by_name[s.name]["cubin"]).relative_to(ROOT)),
                "hash": by_name[s.name]["hash"],
            }
            for s in specs
        },
    }
    meta_path = LIB_DIR / cfg["meta_name"]
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    elapsed_total = time.perf_counter() - t_total
    print(
        f"[aot_build] Linked {so_path.relative_to(ROOT)} "
        f"({link_info['so_bytes'] / 1024:.1f} KiB, {len(specs)} kernels) in {elapsed_total:.2f}s"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(_ARCH_CONFIGS), default=ARCH)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--family", type=str, default=None)
    args = ap.parse_args()
    return build_all(arch=args.arch, jobs=args.jobs, force=args.force, family=args.family)


if __name__ == "__main__":
    raise SystemExit(main())
