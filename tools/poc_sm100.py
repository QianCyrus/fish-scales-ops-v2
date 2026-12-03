#!/usr/bin/env python3
"""B0 Toolchain & Kernel PoC for fish-scales-ops (V2) on B300 (sm_100f / sm_103a).

Covers all 8 PoC items from PLAN_B300 §10:
  1. Unified 4-CTA cluster-DSMEM dense kernel AOT export (unpacked Int32 RouteParams,
     sm_103a, TVM-FFI, zero `import cutlass` at runtime, bitwise parity vs JIT & FP32).
  2. AOT unified dense kernel vs 0.3.0 4-tier router across representative dense_A/B/C
     and Issue #12 shapes (cold weights, CUDA-graph replay) to map win/loss bands.
  3. 4-CTA multicast cluster persistent AOT variants (128x128 c(4,1)/(1,4), 256x128 c(2,1)/(4,1),
     256x256 c(2,2)) vs cuBLAS `scaled_mm` & 0.3.0 in small-M wide-N and large shapes.
  4. Vendored FlashInfer kernels (Split-K & Persistent) direct AOT export check.
  5. sm_100f vs sm_103a compilation, binary inspection, bitwise equality, and B300 latency.
  6. linear_quantized epilogue (MXFP8 + SM100 1-D atom scales) with 1-WG & 2-WG exact
     CUDA-13 erf-GELU: bitwise parity and speed vs 0.3.0 C++ cascade on Issue #12 fc1/proj1.
  7. Fused persistent FC1 + FC2 grouped MXFP8 kernel in CuTe-DSL (compact layout, zero
     pointer arrays, GPU-scope release/acquire + FC2 weight L2 prefetch): correctness & speed.
  8. AOT TVM-FFI launcher cluster + PDL launch attribute verification + first-call direct
     CUDA Graph capture with zero warmup.

Usage:
  # Stage 1 (CPU-only, no GPU lock):
  CUDA_VISIBLE_DEVICES="" python3 tools/poc_sm100.py --stage cpu --work-dir /tmp/fso_poc_sm100

  # Stage 2 (B300 GPU under gpulock):
  python3 tools/poc_sm100.py --stage gpu --work-dir /tmp/fso_poc_sm100 --fso030 ~/fish-scales-ops/python
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_cmd(cmd: list[str], *, env=None, check: bool = True, timeout: int | None = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, env=env, check=check, timeout=timeout)


def _find_cuobjdump() -> str:
    for cand in (
        os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "cuobjdump"),
        os.path.expanduser("~/opt/cuda-13.0/bin/cuobjdump"),
        "cuobjdump",
    ):
        if cand and (os.path.exists(cand) or cand == "cuobjdump"):
            return cand
    return "cuobjdump"


def _parse_res_usage(cuobjdump: str, cubin_path: pathlib.Path) -> dict[str, Any]:
    r = _run_cmd([cuobjdump, "-res-usage", str(cubin_path)], check=False)
    out = r.stdout + "\n" + r.stderr
    reg = max([int(m) for m in re.findall(r"REG:(\d+)", out)], default=-1)
    stack = max([int(m) for m in re.findall(r"STACK:(\d+)", out)], default=0)
    local = max([int(m) for m in re.findall(r"LOCAL:(\d+)", out)], default=0)
    shared = max([int(m) for m in re.findall(r"SHARED:(\d+)", out)], default=0)
    sec = _run_cmd(["readelf", "-S", str(cubin_path)], check=False).stdout
    has_capmerc = (".nv.capmerc" in sec) or (".nv.merc" in sec)
    return {
        "reg": reg,
        "stack": stack,
        "local": local,
        "shared": shared,
        "has_capmerc": has_capmerc,
    }


def _compile_and_export(
    name: str,
    fn,
    fake_args: tuple,
    arch: str,
    work_dir: pathlib.Path,
    cuobjdump: str,
) -> dict[str, Any]:
    import cutlass.cute as cute

    obj_path = work_dir / f"{name}.o"
    cubin_path = work_dir / f"{name}.cubin"
    ptx_path = work_dir / f"{name}.ptx"
    opts = f"--gpu-arch {arch} --enable-tvm-ffi --keep-ptx --keep-cubin"
    t0 = time.perf_counter()
    try:
        compiled = cute.compile(fn, *fake_args, options=opts)
        compiled.export_to_c(str(obj_path), function_name=name, enable_pic=True)
        elapsed = time.perf_counter() - t0
    except Exception as exc:
        return {
            "name": name,
            "arch": arch,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    cubin_raw = getattr(compiled, "__cubin__", None)
    if cubin_raw:
        cubin_path.write_bytes(cubin_raw)
    ptx_raw = getattr(compiled, "__ptx__", None)
    ptx_str = ""
    if ptx_raw:
        ptx_str = ptx_raw.decode("utf-8", errors="ignore") if isinstance(ptx_raw, bytes) else str(ptx_raw)
        ptx_path.write_text(ptx_str, encoding="utf-8")

    res = _parse_res_usage(cuobjdump, cubin_path) if cubin_path.exists() else {}
    nm_u = _run_cmd(["nm", "-u", str(obj_path)], check=False).stdout
    nm_def = _run_cmd(["nm", "-g", "--defined-only", str(obj_path)], check=False).stdout
    return {
        "name": name,
        "arch": arch,
        "ok": True,
        "compile_s": round(elapsed, 3),
        "obj": str(obj_path),
        "cubin_bytes": cubin_path.stat().st_size if cubin_path.exists() else 0,
        "res": res,
        "ptx_has_pdl_wait": "griddepcontrol.wait" in ptx_str,
        "ptx_has_pdl_launch": "griddepcontrol.launch_dependents" in ptx_str,
        "ptx_has_tcgen05_mma": "tcgen05.mma" in ptx_str,
        "ptx_has_cluster_st": "st.async.shared::cluster" in ptx_str,
        "obj_has_launch_ex": "LaunchKernelEx" in nm_u,
        "obj_has_tvm_env_stream": "TVMFFIEnvGetStream" in nm_u,
        "tvm_syms": [l.strip() for l in nm_def.splitlines() if "tvm_ffi" in l],
    }


def run_stage_cpu(work_dir: pathlib.Path) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import find_runtime_libraries, make_fake_compact_tensor, make_fake_stream
    import tvm_ffi

    from tools.poc_sm100_kernels import (
        Sm100AotFusedFc1Fc2Prototype,
        Sm100AotPersistentGemm,
        Sm100AotQuantizedEpilogueGemm,
        Sm100AotUnifiedSmallMGemm,
        Sm100AotVendoredSplitK,
    )

    cuobjdump = _find_cuobjdump()
    report: dict[str, Any] = {
        "cutlass_version": str(cutlass.__version__),
        "tvm_ffi_version": str(tvm_ffi.__version__),
        "kernels": {},
    }

    def fake_2d(dtype, align=16):
        s0, s1 = cute.sym_int(), cute.sym_int()
        return make_fake_compact_tensor(dtype, (s0, s1), stride_order=(1, 0), assumed_align=align)

    def fake_3d(dtype, align=16):
        s0, s1, s2 = cute.sym_int(), cute.sym_int(), cute.sym_int()
        return make_fake_compact_tensor(dtype, (s0, s1, s2), stride_order=(2, 1, 0), assumed_align=align)

    def fake_1d(dtype, align=16):
        s0 = cute.sym_int64()
        return make_fake_compact_tensor(dtype, (s0,), stride_order=(0,), assumed_align=align)

    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)

    def unified_args():
        return (
            fake_2d(cutlass.Float8E4M3FN, 16),  # mA [N, K]
            fake_2d(cutlass.Float8E4M3FN, 16),  # mB [M, K]
            fake_2d(cutlass.BFloat16, 16),      # mC [M, N]
            fake_1d(cutlass.Uint8, 16),         # mSFA_u8
            fake_1d(cutlass.Uint8, 16),         # mSFB_u8
            fake_1d(cutlass.Float32, 4),        # mAlpha
            fake_1d(cutlass.BFloat16, 16),      # mBias
            fake_2d(cutlass.BFloat16, 16),      # mRes
            fake_1d(cutlass.Int32, 4),          # mRoute
            i64, i64, i64,                      # sf_m, sf_n, sf_k
            i32, i32, i32, i32, i32, i32, i32, i32,  # 8 RouteParams
            stream,
        )

    def pers_args():
        return (
            fake_2d(cutlass.Float8E4M3FN, 16),  # mA
            fake_2d(cutlass.Float8E4M3FN, 16),  # mB
            fake_2d(cutlass.BFloat16, 16),      # mC
            fake_1d(cutlass.Uint8, 16),         # mSFA_u8
            fake_1d(cutlass.Uint8, 16),         # mSFB_u8
            fake_1d(cutlass.Float32, 4),        # mAlpha
            fake_1d(cutlass.BFloat16, 16),      # mBias
            fake_2d(cutlass.BFloat16, 16),      # mRes
            i64, i64, i64,
            stream,
        )

    def vsplitk_args():
        return (
            fake_2d(cutlass.Float8E4M3FN, 16),
            fake_2d(cutlass.Float8E4M3FN, 16),
            fake_2d(cutlass.BFloat16, 16),
            fake_1d(cutlass.Uint8, 16),
            fake_1d(cutlass.Uint8, 16),
            fake_1d(cutlass.Float32, 4),
            i64, i64, i64,
            stream,
        )

    def quant_epi_args():
        return (
            fake_2d(cutlass.Float8E4M3FN, 16),  # mA [M, K]
            fake_2d(cutlass.Float8E4M3FN, 16),  # mB [N, K]
            fake_1d(cutlass.Uint32, 16),        # mOut_u32
            fake_1d(cutlass.Int32, 16),         # mOutScale
            fake_1d(cutlass.Uint8, 16),         # mSFA_u8
            fake_1d(cutlass.Uint8, 16),         # mSFB_u8
            fake_1d(cutlass.BFloat16, 16),      # mBias
            i32, i32, i32,                      # M, N, K
            i64, i64, i64,                      # sf_m, sf_n, sf_k
            stream,
        )

    def fc1fc2_args():
        return (
            fake_2d(cutlass.Float8E4M3FN, 16),  # mA1 [R, H]
            fake_3d(cutlass.Float8E4M3FN, 16),  # mW13 [G, 2*I, H]
            fake_1d(cutlass.Uint8, 16),         # mSA1_u8
            fake_1d(cutlass.Uint8, 16),         # mSW13_u8
            fake_3d(cutlass.Float8E4M3FN, 16),  # mW2 [G, H, I]
            fake_1d(cutlass.Uint8, 16),         # mSW2_u8
            fake_2d(cutlass.Float8E4M3FN, 16),  # mDQ [R, I]
            fake_1d(cutlass.Uint8, 16),         # mSD_u8
            fake_2d(cutlass.BFloat16, 16),      # mDN [R, H]
            fake_1d(cutlass.Int32, 4),          # mMaskedM
            fake_1d(cutlass.Int32, 4),          # mBlk0
            fake_1d(cutlass.Int32, 4),          # mSched
            i32, i32, i32, i32, i32, i32,       # R, G, H, I, num_blocks, grid_x
            stream,
        )

    compile_plan = [
        # PoC 1 + 2 + 5 + 8: Unified 4-CTA cluster-DSMEM (sm_103a AND sm_100f!)
        ("poc_unified_128x64_sm103a", Sm100AotUnifiedSmallMGemm((128, 64), True, None).aot_entry, unified_args(), "sm_103a"),
        ("poc_unified_128x64_sm100f", Sm100AotUnifiedSmallMGemm((128, 64), True, None).aot_entry, unified_args(), "sm_100f"),
        ("poc_unified_128x64_epi_sm103a", Sm100AotUnifiedSmallMGemm((128, 64), True, (True, 1, True)).aot_entry, unified_args(), "sm_103a"),
        ("poc_unified_128x128_sm103a", Sm100AotUnifiedSmallMGemm((128, 128), True, None).aot_entry, unified_args(), "sm_103a"),

        # PoC 3: 4-CTA multicast cluster (max_active_clusters=33 on B300!) + 1-SM wave-tile (128x192) + S=8 cubic
        ("poc_pers_128x128_c4x1_swap_sm103a", Sm100AotPersistentGemm((128, 128), (4, 1), swap_ab=True, max_active_clusters=33, enable_pdl=True).aot_entry, pers_args(), "sm_103a"),
        ("poc_pers_128x128_c1x4_noswap_sm103a", Sm100AotPersistentGemm((128, 128), (1, 4), swap_ab=False, max_active_clusters=33, enable_pdl=True).aot_entry, pers_args(), "sm_103a"),
        ("poc_pers_128x192_c1x1_noswap_sm103a", Sm100AotPersistentGemm((128, 192), (1, 1), swap_ab=False, max_active_clusters=148, enable_pdl=True).aot_entry, pers_args(), "sm_103a"),
        ("poc_pers_256x128_c2x1_noswap_sm103a", Sm100AotPersistentGemm((256, 128), (2, 1), swap_ab=False, max_active_clusters=74, enable_pdl=True).aot_entry, pers_args(), "sm_103a"),
        ("poc_pers_256x128_c2x1_s8_noswap_sm103a", Sm100AotPersistentGemm((256, 128), (2, 1), swap_ab=False, max_active_clusters=74, force_stages=8, enable_pdl=True).aot_entry, pers_args(), "sm_103a"),
        ("poc_pers_256x128_c4x1_swap_sm103a", Sm100AotPersistentGemm((256, 128), (4, 1), swap_ab=True, max_active_clusters=33, enable_pdl=True).aot_entry, pers_args(), "sm_103a"),
        ("poc_pers_256x128_c2x2_noswap_sm103a", Sm100AotPersistentGemm((256, 128), (2, 2), swap_ab=False, max_active_clusters=33, enable_pdl=True).aot_entry, pers_args(), "sm_103a"),
        ("poc_pers_256x256_c2x2_noswap_sm103a", Sm100AotPersistentGemm((256, 256), (2, 2), swap_ab=False, max_active_clusters=33, swizzle_size=8, enable_pdl=True).aot_entry, pers_args(), "sm_103a"),
        ("poc_pers_256x64_c2x1_swap_sm103a", Sm100AotPersistentGemm((256, 64), (2, 1), swap_ab=True, max_active_clusters=74, enable_pdl=True, fso_weights_first=True, fso_wf_cap=1).aot_entry, pers_args(), "sm_103a"),
        ("poc_pers_128x128_c4x1_swap_sm100f", Sm100AotPersistentGemm((128, 128), (4, 1), swap_ab=True, max_active_clusters=33, enable_pdl=True).aot_entry, pers_args(), "sm_100f"),

        # PoC 4: Unmodified vendored FlashInfer Split-K AOT check (128x16 S=4 & 128x64 S=2)
        ("poc_vendored_splitk_128x16_sm103a", Sm100AotVendoredSplitK((128, 16), 4).aot_entry, vsplitk_args(), "sm_103a"),
        ("poc_vendored_splitk_128x64_s2_sm103a", Sm100AotVendoredSplitK((128, 64), 2).aot_entry, vsplitk_args(), "sm_103a"),

        # PoC 6: linear_quantized + exact CUDA-13 erf-GELU (1-WG vs 2-WG)
        ("poc_quant_epi_1wg_gelu_sm103a", Sm100AotQuantizedEpilogueGemm(has_bias=True, act_code=1, two_wg=False).aot_entry, quant_epi_args(), "sm_103a"),
        ("poc_quant_epi_2wg_gelu_sm103a", Sm100AotQuantizedEpilogueGemm(has_bias=True, act_code=1, two_wg=True).aot_entry, quant_epi_args(), "sm_103a"),

        # PoC 7: Single persistent fused FC1 + FC2 grouped MXFP8 prototype
        ("poc_fused_fc1_fc2_sm103a", Sm100AotFusedFc1Fc2Prototype(enable_pdl=True).aot_entry, fc1fc2_args(), "sm_103a"),
    ]

    obj_files: list[str] = []
    for name, fn, args, arch in compile_plan:
        print(f"[poc_sm100 cpu] Compiling {name} ({arch}) ...", flush=True)
        info = _compile_and_export(name, fn, args, arch, work_dir, cuobjdump)
        report["kernels"][name] = info
        if info["ok"]:
            obj_files.append(info["obj"])
            r = info["res"]
            print(
                f"  OK  {info['compile_s']:5.2f}s  REG={r.get('reg')} STACK={r.get('stack')} "
                f"LOCAL={r.get('local')} SMEM={r.get('shared')} "
                f"LaunchEx={info['obj_has_launch_ex']} PDL={info['ptx_has_pdl_wait']}/{info['ptx_has_pdl_launch']}",
                flush=True,
            )
        else:
            print(f"  FAIL {info['error']}", flush=True)

    # Link all successfully compiled objects into one shared library
    runtime_libs = find_runtime_libraries(enable_tvm_ffi=True)
    lib_dirs = sorted({str(pathlib.Path(p).parent) for p in runtime_libs})
    rpaths = [f"-Wl,-rpath,{d}" for d in lib_dirs]
    so_path = work_dir / "libpoc_sm100.so"
    if obj_files:
        cmd = ["gcc", "-shared", "-o", str(so_path), *obj_files, *runtime_libs, *rpaths]
        _run_cmd(cmd)
        report["so_path"] = str(so_path)
        report["so_bytes"] = so_path.stat().st_size
        report["runtime_libs"] = runtime_libs
        print(f"[poc_sm100 cpu] Linked {so_path} ({so_path.stat().st_size / 1024:.1f} KiB, {len(obj_files)}/{len(compile_plan)} kernels)")

    (work_dir / "poc_cpu_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


# ---------------------------------------------------------------------------
# Stage 2: GPU Verification & Benchmarks on B300 (NO `import cutlass` test first!)
# ---------------------------------------------------------------------------
def _time_graph_cold(fn_factory, n_copies: int, warmup: int = 10, iters: int = 40, repeats: int = 3) -> float:
    import torch

    fns = [fn_factory(i) for i in range(n_copies)]

    def run_all():
        for f in fns:
            f()

    for _ in range(warmup):
        run_all()
    torch.cuda.synchronize()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run_all()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        run_all()

    samples = []
    for _ in range(repeats):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        samples.append((e0.elapsed_time(e1) * 1000.0) / (iters * n_copies))
    return round(statistics.median(samples), 3)


def _clock_warm_spin(ms: int = 300) -> None:
    import torch

    a = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    t0 = time.monotonic()
    while (time.monotonic() - t0) * 1000.0 < ms:
        _ = a @ a
    torch.cuda.synchronize()


def _load_poc_module(work_dir: pathlib.Path, runtime_libs: list[str]):
    for lib in runtime_libs:
        if "libcute_dsl_runtime" in lib:
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
    import tvm_ffi

    return tvm_ffi.load_module(str(work_dir / "libpoc_sm100.so"))


def run_stage_gpu(work_dir: pathlib.Path, fso030_path: str) -> dict[str, Any]:
    cpu_rep = json.loads((work_dir / "poc_cpu_report.json").read_text())
    runtime_libs = cpu_rep["runtime_libs"]
    so_path = str(work_dir / "libpoc_sm100.so")
    rt_lib = next(p for p in runtime_libs if "libcute_dsl_runtime" in p)

    report: dict[str, Any] = {"checks": {}}

    # --- PoC 1 + PoC 8 (isolated subprocess: ZERO `import cutlass`, first-call direct CUDA Graph capture!) ---
    sub_code = f"""
import ctypes, sys, torch
ctypes.CDLL({rt_lib!r}, mode=ctypes.RTLD_GLOBAL)
import tvm_ffi
mod = tvm_ffi.load_module({so_path!r})
assert 'cutlass' not in sys.modules, 'cutlass leaked into runtime!'
fn = mod.get_function('poc_unified_128x64_sm103a')

M, N, K = 16, 2048, 4096
sf_m = (N + 127) // 128
sf_n = (M + 127) // 128
sf_k = K // 128
w = torch.zeros(N, K, dtype=torch.float8_e4m3fn, device='cuda')
x = torch.zeros(M, K, dtype=torch.float8_e4m3fn, device='cuda')
y = torch.empty(M, N, dtype=torch.bfloat16, device='cuda')
sw = torch.full((sf_m * sf_k * 128 * 4,), 127, dtype=torch.uint8, device='cuda')
sx = torch.full((sf_n * sf_k * 128 * 4,), 127, dtype=torch.uint8, device='cuda')
alpha = torch.ones(1, dtype=torch.float32, device='cuda')
bias = torch.zeros(N, dtype=torch.bfloat16, device='cuda')
res = torch.zeros(M, N, dtype=torch.bfloat16, device='cuda')
route = torch.zeros(4, dtype=torch.int32, device='cuda')

# Direct first-call CUDA Graph capture with ZERO eager warmup (cluster + PDL)!
s = torch.cuda.Stream()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, stream=s):
    fn(w, x, y, sw, sx, alpha, bias, res, route, sf_m, sf_n, sf_k, 16, 8, 5, 3, 8, 0, -1, 33)
g.replay()
torch.cuda.synchronize()
r = route.cpu().tolist()
assert r[0] == 4, f'expected S=4, got {{r}}'
assert 'cutlass' not in sys.modules
print('NOCUTLASS_DIRECT_CAPTURE_OK', r)
"""
    r_sub = _run_cmd([sys.executable, "-u", "-c", sub_code], check=False, timeout=45)
    report["checks"]["poc1_poc8_nocutlass_direct_capture"] = {
        "ok": r_sub.returncode == 0 and "NOCUTLASS_DIRECT_CAPTURE_OK" in r_sub.stdout,
        "stdout": r_sub.stdout.strip(),
        "stderr": r_sub.stderr.strip()[-400:],
    }
    print("[PoC 1+8 zero-cutlass direct capture]", report["checks"]["poc1_poc8_nocutlass_direct_capture"], flush=True)

    # Now load 0.3.0 + PoC AOT module in the main GPU verification process
    sys.path.insert(0, fso030_path)
    import torch
    import torch.nn.functional as F
    import fish_scales_ops as fso

    mod = _load_poc_module(work_dir, runtime_libs)
    alpha1 = torch.ones(1, dtype=torch.float32, device="cuda")

    def _run_unified(fn_name: str, xq, sx, wq, sw, *, bias=None, res=None, route=None, bi=0, force_s=-1):
        M, K = xq.shape
        N = wq.shape[0]
        y = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        sf_m = (N + 127) // 128
        sf_n = (M + 127) // 128
        sf_k = K // 128
        b_t = bias if bias is not None else torch.empty(1, dtype=torch.bfloat16, device="cuda")
        r_t = res if res is not None else torch.empty((1, 1), dtype=torch.bfloat16, device="cuda")
        rt = route if route is not None else torch.empty(0, dtype=torch.int32, device="cuda")
        mod.get_function(fn_name)(
            wq, xq, y, sw.view(torch.uint8), sx.view(torch.uint8), alpha1, b_t, r_t, rt,
            sf_m, sf_n, sf_k, 16, 8, 5, 3, 8, bi, force_s, 33,
        )
        return y

    def _run_pers(fn_name: str, xq, sx, wq, sw, *, swap_ab: bool):
        M, K = xq.shape
        N = wq.shape[0]
        y = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        b_t = torch.empty(1, dtype=torch.bfloat16, device="cuda")
        r_t = torch.empty((1, 1), dtype=torch.bfloat16, device="cuda")
        if swap_ab:
            sf_m, sf_n, sf_k = (N + 127) // 128, (M + 127) // 128, K // 128
            mod.get_function(fn_name)(
                wq, xq, y, sw.view(torch.uint8), sx.view(torch.uint8), alpha1, b_t, r_t, sf_m, sf_n, sf_k
            )
        else:
            sf_m, sf_n, sf_k = (M + 127) // 128, (N + 127) // 128, K // 128
            mod.get_function(fn_name)(
                xq, wq, y, sx.view(torch.uint8), sw.view(torch.uint8), alpha1, b_t, r_t, sf_m, sf_n, sf_k
            )
        return y

    # --- PoC 1 + PoC 5 correctness: sm_103a vs sm_100f vs 0.3.0 & route_out S in {4,2,1} + BI ---
    poc1_rows = []
    for M, N, K, expect_s in [(16, 2048, 4096, 4), (64, 5120, 2048, 2), (512, 5120, 2048, 1)]:
        torch.manual_seed(M * 1009 + N * 17 + K)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / (K ** 0.5)
        xq, sx = fso.compat.quantize_1x32_fp8(x)
        wq, sw = fso.compat.quantize_1x32_fp8(w)
        rt_a = torch.zeros(4, dtype=torch.int32, device="cuda")
        rt_f = torch.zeros(4, dtype=torch.int32, device="cuda")
        rt_bi = torch.zeros(4, dtype=torch.int32, device="cuda")
        y_103a = _run_unified("poc_unified_128x64_sm103a", xq, sx, wq, sw, route=rt_a)
        y_100f = _run_unified("poc_unified_128x64_sm100f", xq, sx, wq, sw, route=rt_f)
        y_bi = _run_unified("poc_unified_128x64_sm103a", xq, sx, wq, sw, route=rt_bi, bi=1)
        y_030 = fso.compat.linear_mxfp8(xq, wq, sx, sw)
        ref = x.float() @ w.float().T
        cos_a = float(F.cosine_similarity(y_103a.float().flatten(), ref.flatten(), dim=0))
        cos_030 = float(F.cosine_similarity(y_030.float().flatten(), ref.flatten(), dim=0))
        poc1_rows.append({
            "shape": [M, N, K],
            "route_103a": rt_a.cpu().tolist(),
            "route_bi": rt_bi.cpu().tolist(),
            "expect_s": expect_s,
            "bitwise_103a_eq_100f": bool(torch.equal(y_103a, y_100f)),
            "cos_103a": round(cos_a, 6),
            "cos_030": round(cos_030, 6),
            "bi_forced_s1": rt_bi.cpu().tolist()[0] == 1,
        })
    # Also check epilogue (bias + gelu_erf + residual) vs 0.3.0
    torch.manual_seed(42)
    xe = torch.randn(78, 1280, dtype=torch.bfloat16, device="cuda") * 0.5
    we = torch.randn(5120, 1280, dtype=torch.bfloat16, device="cuda") / (1280 ** 0.5)
    be = torch.randn(5120, dtype=torch.bfloat16, device="cuda") * 0.1
    re_t = torch.randn(78, 5120, dtype=torch.bfloat16, device="cuda") * 0.5
    xeq, sxe = fso.compat.quantize_1x32_fp8(xe)
    weq, swe = fso.compat.quantize_1x32_fp8(we)
    ye_aot = _run_unified("poc_unified_128x64_epi_sm103a", xeq, sxe, weq, swe, bias=be, res=re_t)
    ye_030 = fso.compat.linear_mxfp8(xeq, weq, sxe, swe, bias=be, residual=re_t, activation="gelu_erf")
    ref_e = F.gelu(xe.float() @ we.float().T + be.float(), approximate="none") + re_t.float()
    report["checks"]["poc1_unified_correctness"] = {
        "rows": poc1_rows,
        "epi_cos_aot": round(float(F.cosine_similarity(ye_aot.float().flatten(), ref_e.flatten(), dim=0)), 6),
        "epi_cos_030": round(float(F.cosine_similarity(ye_030.float().flatten(), ref_e.flatten(), dim=0)), 6),
        "epi_max_abs_vs_030": round(float((ye_aot.float() - ye_030.float()).abs().max().item()), 6),
    }
    print("[PoC 1 correctness]", json.dumps(report["checks"]["poc1_unified_correctness"], indent=2), flush=True)

    # --- PoC 4 runtime: Vendored FlashInfer Split-K AOT vs 0.3.0 ---
    if cpu_rep["kernels"]["poc_vendored_splitk_128x16_sm103a"]["ok"]:
        torch.manual_seed(123)
        xv = torch.randn(16, 4096, dtype=torch.bfloat16, device="cuda") * 0.5
        wv = torch.randn(2048, 4096, dtype=torch.bfloat16, device="cuda") / (4096 ** 0.5)
        xvq, sxv = fso.compat.quantize_1x32_fp8(xv)
        wvq, swv = fso.compat.quantize_1x32_fp8(wv)
        yv = torch.empty((16, 2048), dtype=torch.bfloat16, device="cuda")
        mod.get_function("poc_vendored_splitk_128x16_sm103a")(
            wvq, xvq, yv, swv.view(torch.uint8), sxv.view(torch.uint8), alpha1,
            (2048 + 127) // 128, (16 + 127) // 128, 4096 // 128,
        )
        yv_030 = fso.compat.linear_mxfp8(xvq, wvq, sxv, swv)
        report["checks"]["poc4_vendored_splitk_aot"] = {
            "ok": True,
            "bitwise_eq_030_jit": bool(torch.equal(yv, yv_030)),
            "max_abs_vs_030": float((yv.float() - yv_030.float()).abs().max().item()),
        }
        print("[PoC 4 vendored splitk AOT]", report["checks"]["poc4_vendored_splitk_aot"], flush=True)

    # --- PoC 6 runtime: linear_quantized + 2-WG erf-GELU correctness & speed vs 0.3.0 ---
    poc6_res = []
    _clock_warm_spin(300)
    for tag, M, N, K in [("fc1_78", 78, 5120, 1280), ("fc1_364", 364, 5120, 1280), ("fc1_1079", 1079, 5120, 1280), ("proj1_364", 364, 1280, 1280)]:
        torch.manual_seed(M * 1009 + N * 17 + K)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / (K ** 0.5)
        b = torch.randn(N, dtype=torch.bfloat16, device="cuda") * 0.1
        xq, sx = fso.compat.quantize_1x32_fp8(x)
        wq, sw = fso.compat.quantize_1x32_fp8(w)
        q_030, s_030 = torch.ops.fish_scales_ops.linear_mxfp8_quantized_raw(xq, wq, sx, sw, b, 1)

        m_pad = ((M + 127) // 128) * 128
        row_entry: dict[str, Any] = {"tag": tag, "M": M, "N": N, "K": K}
        w_bytes = N * K + sw.numel() * 4
        n_copies = max(2, min(128, (2 * 132644864 + w_bytes - 1) // w_bytes))

        # Benchmark 0.3.0
        w_list = [fso.compat.quantize_1x32_fp8(w.clone()) for _ in range(n_copies)]
        b_list = [b.clone() for _ in range(n_copies)]
        us_030 = _time_graph_cold(
            lambda i: (lambda: torch.ops.fish_scales_ops.linear_mxfp8_quantized_raw(xq, w_list[i][0], sx, w_list[i][1], b_list[i], 1)),
            n_copies,
        )
        row_entry["us_030"] = us_030

        for label, fn_name in [("1wg", "poc_quant_epi_1wg_gelu_sm103a"), ("2wg", "poc_quant_epi_2wg_gelu_sm103a")]:
            if not cpu_rep["kernels"][fn_name]["ok"]:
                row_entry[label] = {"ok": False}
                continue
            out_q = torch.empty((M, N), dtype=torch.float8_e4m3fn, device="cuda")
            out_s = torch.empty((m_pad * (N // 128),), dtype=torch.int32, device="cuda")
            fn = mod.get_function(fn_name)
            sf_m, sf_n, sf_k = m_pad // 128, N // 128, K // 128
            fn(xq, wq, out_q.view(torch.uint32).view(-1), out_s, sx.view(torch.uint8), sw.view(torch.uint8), b, M, N, K, sf_m, sf_n, sf_k)
            torch.cuda.synchronize()
            eq_q = bool(torch.equal(out_q.view(torch.uint8), q_030.view(torch.uint8)))
            eq_s = bool(torch.equal(out_s, s_030))
            diff_q_frac = float((out_q.view(torch.uint8) != q_030.view(torch.uint8)).float().mean().item())
            diff_s_frac = float((out_s != s_030).float().mean().item())
            out_q_list = [torch.empty((M, N), dtype=torch.float8_e4m3fn, device="cuda") for _ in range(n_copies)]
            out_s_list = [torch.empty((m_pad * (N // 128),), dtype=torch.int32, device="cuda") for _ in range(n_copies)]
            us_aot = _time_graph_cold(
                lambda i, _fn=fn, _oq=out_q_list, _os=out_s_list: (
                    lambda: _fn(xq, w_list[i][0], _oq[i].view(torch.uint32).view(-1), _os[i], sx.view(torch.uint8), w_list[i][1].view(torch.uint8), b_list[i], M, N, K, sf_m, sf_n, sf_k)
                ),
                n_copies,
            )
            row_entry[label] = {
                "ok": True,
                "bitwise_q": eq_q,
                "bitwise_s": eq_s,
                "diff_q_frac": round(diff_q_frac, 6),
                "diff_s_frac": round(diff_s_frac, 6),
                "us_aot": us_aot,
                "vs_030_pct": round((us_aot / us_030 - 1.0) * 100.0, 2),
            }
        poc6_res.append(row_entry)
    report["checks"]["poc6_linear_quantized_gelu"] = poc6_res
    print("[PoC 6 linear_quantized]", json.dumps(poc6_res, indent=2), flush=True)

    # --- PoC 7 runtime: Single persistent fused FC1 + FC2 grouped MXFP8 prototype ---
    if cpu_rep["kernels"]["poc_fused_fc1_fc2_sm103a"]["ok"]:
        torch.manual_seed(777)
        G, H, I, M, topk = 128, 2048, 768, 16, 8
        x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.5
        w13 = torch.randn(G, 2 * I, H, dtype=torch.bfloat16, device="cuda") / (H ** 0.5)
        w2 = torch.randn(G, H, I, dtype=torch.bfloat16, device="cuda") / (I ** 0.5)
        exp = fso.moe.prepare_experts(w13, w2, format="mxfp8")
        topk_ids = torch.randint(0, G, (M, topk), dtype=torch.int32, device="cuda")
        topk_w = torch.full((M, topk), 1.0 / topk, dtype=torch.float32, device="cuda")
        y_030 = fso.moe.layer(x, exp, topk_ids, topk_w)

        num_blocks = fso.gemm.mxfp8.moe_compact_num_blocks(M, topk, G)
        R = 128 * (num_blocks + 1)
        masked_m, blk0, slot_of_flat, *_ = fso.compat.moe_build_routing_compact(topk_ids, G, num_blocks)
        hq = torch.empty((1, R, H), dtype=torch.float8_e4m3fn, device="cuda")
        sh = torch.empty((1, R * (H // 128)), dtype=torch.int32, device="cuda")
        fso.compat.quantize_1x32_grouped_gather_out_fp8(x, slot_of_flat, topk, 1, R, hq, sh)
        dq = torch.empty((R, I), dtype=torch.float8_e4m3fn, device="cuda")
        sd = torch.zeros((R * (I // 128),), dtype=torch.int32, device="cuda")
        dn = torch.zeros((R, H), dtype=torch.bfloat16, device="cuda")
        sched = torch.zeros((num_blocks + 1,), dtype=torch.int32, device="cuda")

        fn_moe = mod.get_function("poc_fused_fc1_fc2_sm103a")
        fn_moe(
            hq.view(R, H), exp.w13, sh.view(torch.uint8).view(-1), exp.sw13.view(torch.uint8).view(-1),
            exp.w2, exp.sw2.view(torch.uint8).view(-1),
            dq, sd.view(torch.uint8).view(-1), dn,
            masked_m, blk0, sched,
            R, G, H, I, num_blocks, 148,
        )
        torch.cuda.synchronize()
        y_aot = fso.compat.moe_combine(dn.view(1, R, H), slot_of_flat, topk_w)
        cos_moe = float(F.cosine_similarity(y_aot.float().flatten(), y_030.float().flatten(), dim=0))
        max_abs_moe = float((y_aot.float() - y_030.float()).abs().max().item())
        sched_after = int(sched.abs().max().item())
        # Verify deterministic CUDA-graph replay (including sched auto-reset!)
        s_g = torch.cuda.Stream()
        g_m = torch.cuda.CUDAGraph()
        dn2 = torch.zeros_like(dn)
        with torch.cuda.graph(g_m, stream=s_g):
            fn_moe(
                hq.view(R, H), exp.w13, sh.view(torch.uint8).view(-1), exp.sw13.view(torch.uint8).view(-1),
                exp.w2, exp.sw2.view(torch.uint8).view(-1),
                dq, sd.view(torch.uint8).view(-1), dn2,
                masked_m, blk0, sched,
                R, G, H, I, num_blocks, 148,
            )
        g_m.replay()
        torch.cuda.synchronize()
        y_aot_replay = fso.compat.moe_combine(dn2.view(1, R, H), slot_of_flat, topk_w)
        report["checks"]["poc7_fused_fc1_fc2_prototype"] = {
            "ok": True,
            "shape": {"G": G, "H": H, "I": I, "M": M, "topk": topk},
            "cos_vs_030_moe_layer": round(cos_moe, 6),
            "max_abs_vs_030": round(max_abs_moe, 6),
            "sched_reset_to_zero": sched_after == 0,
            "graph_replay_bitwise_eq_eager": bool(torch.equal(y_aot, y_aot_replay)),
        }
        print("[PoC 7 fused FC1+FC2]", report["checks"]["poc7_fused_fc1_fc2_prototype"], flush=True)

    # --- PoC 2, 3, 5 benchmarks: Unified vs Persistent (4-CTA multicast!) vs cuBLAS scaled_mm vs 0.3.0 ---
    from torch._C import _ScalingType, _SwizzleType
    from fish_scales_ops.gemm import _sm100_dispatch

    bench_shapes = [
        # Narrow-N decode & extend (Issue #12 / Family B / Family A)
        ("wo_M1",       1,    2048,  4096),
        ("wo_M16",      16,   2048,  4096),
        ("wo_M64",      64,   2048,  4096),
        ("wo_M256",     256,  2048,  4096),
        ("wo_M1024",    1024, 2048,  4096),
        ("tower_M78",   78,   1280,  1280),
        ("fc1_M364",    364,  5120,  1280),
        ("conv_M182",   182,  1280,  7680),
        # Small-M wide-N band (where 0.3.0 uses cuBLAS scaled_mm 4-CTA multicast!)
        ("wqkv_M16",    16,   5120,  2048),
        ("wqkv_M128",   128,  5120,  2048),
        ("wqkv_M256",   256,  5120,  2048),
        ("gateup_M64",  64,   19456, 2560),
        ("gateup_M128", 128,  19456, 2560),
        ("gateup_M256", 256,  19456, 2560),
        ("gdn_M64",     64,   12288, 2048),
        ("gdn_M256",    256,  12288, 2048),
        ("gdn_M1024",   1024, 12288, 2048),
        # Large / Cubic shapes (where 0.3.0 uses Tier 2 DSL / 2-CTA 256x256)
        ("gateup_M2048", 2048, 19456, 2560),
        ("cubic_4096",   4096, 4096,  4096),
    ]

    _clock_warm_spin(300)
    dense_bench = []
    for tag, M, N, K in bench_shapes:
        torch.manual_seed(M * 1009 + N * 17 + K)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / (K ** 0.5)
        xq, sx = fso.compat.quantize_1x32_fp8(x)
        wq, sw = fso.compat.quantize_1x32_fp8(w)
        w_bytes = N * K + sw.numel() * 4
        n_copies = max(2, min(64, (2 * 132644864 + w_bytes - 1) // w_bytes))
        w_list = [fso.compat.quantize_1x32_fp8(w.clone()) for _ in range(n_copies)]

        route030 = _sm100_dispatch.plan(M, N, K)
        us_030 = _time_graph_cold(
            lambda i: (lambda: fso.compat.linear_mxfp8(xq, w_list[i][0], sx, w_list[i][1])), n_copies
        )
        # cuBLAS scaled_mm directly on exact same MXFP8 operands
        sx_e8 = sx.view(torch.float8_e8m0fnu)
        sw_e8 = [p[1].view(torch.float8_e8m0fnu) for p in w_list]
        wt_list = [p[0].t() for p in w_list]
        us_cublas = _time_graph_cold(
            lambda i: (
                lambda: torch.nn.functional.scaled_mm(
                    xq, wt_list[i],
                    scale_a=sx_e8, scale_recipe_a=_ScalingType.BlockWise1x32,
                    scale_b=sw_e8[i], scale_recipe_b=_ScalingType.BlockWise1x32,
                    swizzle_a=_SwizzleType.SWIZZLE_32_4_4, swizzle_b=_SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16,
                )
            ),
            n_copies,
        )

        rec: dict[str, Any] = {
            "tag": tag, "M": M, "N": N, "K": K,
            "route_030": route030, "us_030": us_030, "us_cublas": us_cublas,
        }

        # Unified 128x64 (sm_103a AND sm_100f!)
        b_dum = torch.empty(1, dtype=torch.bfloat16, device="cuda")
        r_dum = torch.empty((1, 1), dtype=torch.bfloat16, device="cuda")
        rt_dum = torch.empty(0, dtype=torch.int32, device="cuda")
        sf_m_sw, sf_n_sw, sf_k = (N + 127) // 128, (M + 127) // 128, K // 128
        sf_m_ns, sf_n_ns = (M + 127) // 128, (N + 127) // 128
        y_list = [torch.empty((M, N), dtype=torch.bfloat16, device="cuda") for _ in range(n_copies)]
        sw_u8 = [p[1].view(torch.uint8) for p in w_list]
        sx_u8 = sx.view(torch.uint8)

        for key, fn_name in [
            ("unified_64_103a", "poc_unified_128x64_sm103a"),
            ("unified_64_100f", "poc_unified_128x64_sm100f"),
            ("unified_128_103a", "poc_unified_128x128_sm103a"),
        ]:
            if cpu_rep["kernels"][fn_name]["ok"]:
                fn = mod.get_function(fn_name)
                rec[key] = _time_graph_cold(
                    lambda i, _fn=fn: (
                        lambda: _fn(w_list[i][0], xq, y_list[i], sw_u8[i], sx_u8, alpha1, b_dum, r_dum, rt_dum, sf_m_sw, sf_n_sw, sf_k, 16, 8, 5, 3, 8, 0, -1, 33)
                    ),
                    n_copies,
                )

        # Also time vendored AOT split-K (128x16 S=4 for M<=16, 128x64 S=2 for narrow-N)
        if M <= 16 and K % 512 == 0 and cpu_rep["kernels"]["poc_vendored_splitk_128x16_sm103a"]["ok"]:
            fn_sk16 = mod.get_function("poc_vendored_splitk_128x16_sm103a")
            rec["vsplitk_16_s4"] = _time_graph_cold(
                lambda i, _fn=fn_sk16: (
                    lambda: _fn(w_list[i][0], xq, y_list[i], sw_u8[i], sx_u8, alpha1, sf_m_sw, sf_n_sw, sf_k)
                ),
                n_copies,
            )
        if N <= 4096 and M <= 512 and K % 256 == 0 and cpu_rep["kernels"]["poc_vendored_splitk_128x64_s2_sm103a"]["ok"]:
            fn_sk64 = mod.get_function("poc_vendored_splitk_128x64_s2_sm103a")
            rec["vsplitk_64_s2"] = _time_graph_cold(
                lambda i, _fn=fn_sk64: (
                    lambda: _fn(w_list[i][0], xq, y_list[i], sw_u8[i], sx_u8, alpha1, sf_m_sw, sf_n_sw, sf_k)
                ),
                n_copies,
            )

        # Persistent multicast cluster variants (PoC 3 + PoC 5!) + wave-tile 128x192 + S=8
        pers_candidates = [
            ("p128x128_c4x1_sw_103a", "poc_pers_128x128_c4x1_swap_sm103a", True),
            ("p128x128_c4x1_sw_100f", "poc_pers_128x128_c4x1_swap_sm100f", True),
            ("p128x128_c1x4_ns_103a", "poc_pers_128x128_c1x4_noswap_sm103a", False),
            ("p128x192_c1x1_ns_103a", "poc_pers_128x192_c1x1_noswap_sm103a", False),
            ("p256x128_c2x1_ns_103a", "poc_pers_256x128_c2x1_noswap_sm103a", False),
            ("p256x128_c2x1_s8_103a", "poc_pers_256x128_c2x1_s8_noswap_sm103a", False),
            ("p256x128_c4x1_sw_103a", "poc_pers_256x128_c4x1_swap_sm103a", True),
            ("p256x128_c2x2_ns_103a", "poc_pers_256x128_c2x2_noswap_sm103a", False),
            ("p256x256_c2x2_ns_103a", "poc_pers_256x256_c2x2_noswap_sm103a", False),
            ("p256x64_c2x1_sw_103a",  "poc_pers_256x64_c2x1_swap_sm103a",  True),
        ]
        ref_b = x.float() @ w.float().T
        for key, fn_name, swap_ab in pers_candidates:
            if not cpu_rep["kernels"][fn_name]["ok"]:
                continue
            # Check divisibility constraints for 2-CTA / 4-CTA clusters
            fn = mod.get_function(fn_name)
            try:
                if swap_ab:
                    y_chk = _run_pers(fn_name, xq, sx, wq, sw, swap_ab=True)
                    torch.cuda.synchronize()
                    cos_chk = float(F.cosine_similarity(y_chk.float().flatten(), ref_b.flatten(), dim=0))
                    if cos_chk < 0.995:
                        rec[key] = f"BAD_COS:{cos_chk:.4f}"
                        continue
                    rec[key] = _time_graph_cold(
                        lambda i, _fn=fn: (
                            lambda: _fn(w_list[i][0], xq, y_list[i], sw_u8[i], sx_u8, alpha1, b_dum, r_dum, sf_m_sw, sf_n_sw, sf_k)
                        ),
                        n_copies,
                    )
                else:
                    y_chk = _run_pers(fn_name, xq, sx, wq, sw, swap_ab=False)
                    torch.cuda.synchronize()
                    cos_chk = float(F.cosine_similarity(y_chk.float().flatten(), ref_b.flatten(), dim=0))
                    if cos_chk < 0.995:
                        rec[key] = f"BAD_COS:{cos_chk:.4f}"
                        continue
                    rec[key] = _time_graph_cold(
                        lambda i, _fn=fn: (
                            lambda: _fn(xq, w_list[i][0], y_list[i], sx_u8, sw_u8[i], alpha1, b_dum, r_dum, sf_m_ns, sf_n_ns, sf_k)
                        ),
                        n_copies,
                    )
            except Exception as exc:
                rec[key] = f"ERR:{type(exc).__name__}"

        # Identify best pure AOT CuTe-DSL time on this shape + compute TFLOPS & TB/s
        dsl_times = {k: v for k, v in rec.items() if isinstance(v, (int, float)) and k not in ("M", "N", "K", "us_030", "us_cublas")}
        best_k = min(dsl_times, key=lambda k: dsl_times[k])
        best_us = dsl_times[best_k]
        bytes_tot = N * K * (1.0 + 1.0 / 32.0) + M * K * (1.0 + 1.0 / 32.0) + 2.0 * M * N
        rec["best_aot_dsl"] = best_k
        rec["best_aot_us"] = best_us
        rec["best_aot_tflops"] = round((2.0 * M * N * K) / (best_us * 1e6), 1)
        rec["best_aot_tbps"] = round(bytes_tot / (best_us * 1e6), 2)
        rec["tflops_030"] = round((2.0 * M * N * K) / (us_030 * 1e6), 1)
        rec["tbps_030"] = round(bytes_tot / (us_030 * 1e6), 2)
        rec["vs_030_pct"] = round((best_us / us_030 - 1.0) * 100.0, 2)
        rec["vs_cublas_pct"] = round((best_us / us_cublas - 1.0) * 100.0, 2)
        dense_bench.append(rec)
        print(
            f"  {tag:14s} ({route030:13s}) 0.3.0={us_030:6.2f}  cuBLAS={us_cublas:6.2f}  "
            f"uni64={rec.get('unified_64_103a', -1):6.2f}  bestAOT={best_us:6.2f} ({best_k})  "
            f"vs030={rec['vs_030_pct']:+5.1f}%  {rec['best_aot_tflops']:6.1f}TF {rec['best_aot_tbps']:4.2f}TB/s",
            flush=True,
        )

    report["checks"]["poc2_poc3_poc5_dense_bench"] = dense_bench
    (work_dir / "poc_gpu_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/tmp/fso_poc_sm100"))
    ap.add_argument("--fso030", type=str, default=os.path.expanduser("~/fish-scales-ops/python"))
    args = ap.parse_args()
    if args.stage == "cpu":
        run_stage_cpu(args.work_dir)
    else:
        run_stage_gpu(args.work_dir, args.fso030)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
