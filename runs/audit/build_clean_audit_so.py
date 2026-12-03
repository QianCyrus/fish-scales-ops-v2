"""CPU-only isolated AOT builder for clean uncorrupted SM100 dense audit kernels.

STRICTLY READ-ONLY on kernels/, build/, python/. Writes ONLY under runs/audit/clean_build/.
Avoids the CuTe-DSL dump_dir / file-cache collision on closure `def entry(...)` by setting
unique CUTE_DSL_DUMP_DIR, CUTE_DSL_CACHE_DIR, CUTE_DSL_NO_CACHE=1, CUTE_DSL_DISABLE_FILE_CACHING=1
and chdir'ing BEFORE importing cutlass in each worker subprocess!

Verifies pairwise-distinct SHA256 hashes across ALL compiled cubins and reports cuobjdump -res-usage.

Usage (CPU-only, NO GPU lock!):
  CUDA_VISIBLE_DEVICES="" CUDA_HOME=$HOME/opt/cuda-13.0 PATH=$HOME/opt/cuda-13.0/bin:$PATH \
    /home/aniya/venvs/fso-extreme/bin/python -u runs/audit/build_clean_audit_so.py --jobs 8
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "runs" / "audit" / "clean_build"
SO_PATH = OUT_DIR / "libaudit_clean_sm100.so"
MANIFEST_JSON = OUT_DIR / "clean_manifest.json"


def _compile_one(item: tuple[str, str, str, str, str]) -> dict:
    spec_name, module_name, fn_name, kind, out_dir_str = item
    out_dir = pathlib.Path(out_dir_str)
    work_dir = out_dir / ".work" / spec_name
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = work_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # CRITICAL: set ALL CuTe-DSL env vars and chdir BEFORE importing cutlass!
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUTE_DSL_ARCH"] = "sm_100f"
    os.environ["CUTE_DSL_NO_CACHE"] = "1"
    os.environ["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"
    os.environ["CUTE_DSL_DUMP_DIR"] = str(work_dir)
    os.environ["CUTE_DSL_CACHE_DIR"] = str(cache_dir)
    os.chdir(work_dir)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import cutlass
    import cutlass.cute as cute
    from build.manifest_sm100 import (
        _sm100_peak_args,
        _sm100_qout_args,
        _sm100_swapab_pers_args,
        _sm100_swapab_splitk_args,
    )

    arg_fn = {
        "splitk": _sm100_swapab_splitk_args,
        "pers": _sm100_swapab_pers_args,
        "peak": _sm100_peak_args,
        "qout": _sm100_qout_args,
    }[kind]

    mod = importlib.import_module(module_name)
    fn = getattr(mod, fn_name)
    fake_args = arg_fn(cute, cutlass)

    t0 = time.perf_counter()
    opts = "--opt-level 2 --gpu-arch sm_100f --enable-tvm-ffi --keep-cubin"
    compiled = cute.compile(fn, *fake_args, options=opts)
    obj_path = out_dir / f"{spec_name}.o"
    cubin_path = out_dir / f"{spec_name}.cubin"
    compiled.export_to_c(str(obj_path), function_name=spec_name, enable_pic=True)
    cubin_bytes = compiled.__cubin__
    if isinstance(cubin_bytes, (str, pathlib.Path)):
        cubin_bytes = pathlib.Path(cubin_bytes).read_bytes()
    cubin_path.write_bytes(cubin_bytes)
    sha = hashlib.sha256(cubin_bytes).hexdigest()

    res_line = ""
    try:
        ru = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin_path)], text=True)
        lines = [l.strip() for l in ru.splitlines() if "REG:" in l]
        res_line = " | ".join(lines)
    except Exception as e:
        res_line = f"(cuobjdump err: {e})"

    shutil.rmtree(work_dir, ignore_errors=True)
    return {
        "name": spec_name,
        "kind": kind,
        "obj": str(obj_path),
        "cubin": str(cubin_path),
        "sha256": sha,
        "bytes": len(cubin_bytes),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "res": res_line,
    }


def _get_specs() -> list[tuple[str, str, str, str]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from build.manifest_sm100 import SM100_DENSE_SPECS

    out = []
    for s in SM100_DENSE_SPECS:
        if s.name.startswith("sm100_sk_"):
            kind = "splitk"
        elif s.name.startswith("sm100_sp_"):
            kind = "pers"
        elif s.name.startswith("sm100_peak_"):
            kind = "peak"
        elif s.name.startswith("sm100_qout_"):
            kind = "qout"
        else:
            raise ValueError(f"Unknown dense spec: {s.name}")
        out.append((s.name, s.module, s.fn, kind))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = _get_specs()

    if not args.force and SO_PATH.exists() and MANIFEST_JSON.exists():
        meta = json.loads(MANIFEST_JSON.read_text())
        if len(meta.get("kernels", {})) == len(specs):
            print(f"[build_clean] Reusing existing {SO_PATH} ({len(specs)} kernels)", flush=True)
            return

    t_all = time.perf_counter()
    work = [(n, m, f, k, str(OUT_DIR)) for (n, m, f, k) in specs]
    print(f"[build_clean] Compiling {len(work)} SM100 dense kernels cleanly (CPU-only, jobs={args.jobs})...", flush=True)

    results = []
    failed = []
    # Spawn a brand-new subprocess per kernel (max_tasks_per_child=1) so cutlass NEVER reuses
    # cached dump_dir/in-memory JIT state across kernels!
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx, max_tasks_per_child=1) as ex:
        futs = {ex.submit(_compile_one, item): item[0] for item in work}
        for fut in concurrent.futures.as_completed(futs):
            nm = futs[fut]
            try:
                r = fut.result()
                results.append(r)
                print(f"  OK   {r['name']:38s} [{r['elapsed_s']:5.2f}s] {r['sha256'][:12]} {r['res']}", flush=True)
            except Exception as e:
                print(f"  FAIL {nm:38s}: {type(e).__name__}: {e}", flush=True)
                failed.append((nm, str(e)))

    if failed:
        print(f"[build_clean] FAILED {len(failed)} kernels: {failed}", flush=True)
        sys.exit(1)

    results.sort(key=lambda r: r["name"])

    # Check SHA256 uniqueness
    by_sha: dict[str, list[str]] = {}
    for r in results:
        by_sha.setdefault(r["sha256"], []).append(r["name"])
    dups = {s: ns for s, ns in by_sha.items() if len(ns) > 1}
    print(f"\n[build_clean] Unique cubin SHA256s: {len(by_sha)}/{len(results)}", flush=True)
    if dups:
        print(f"[build_clean] WARNING: Duplicate cubin SHA256s found: {dups}", flush=True)

    # Link into libaudit_clean_sm100.so
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import cutlass.cute as cute
    link_libs = cute.runtime.find_runtime_libraries(enable_tvm_ffi=True)
    rpaths = [f"-Wl,-rpath,{pathlib.Path(l).parent}" for l in link_libs]
    objs = [r["obj"] for r in results]
    subprocess.check_call(["gcc", "-shared", "-o", str(SO_PATH), *objs, *link_libs, *rpaths])
    MANIFEST_JSON.write_text(json.dumps({
        "so_path": str(SO_PATH),
        "unique_hashes": len(by_sha),
        "total_kernels": len(results),
        "duplicate_groups": dups,
        "kernels": {r["name"]: r for r in results},
    }, indent=2) + "\n")
    print(f"[build_clean] Linked {SO_PATH} ({SO_PATH.stat().st_size/1024:.1f} KiB) in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
