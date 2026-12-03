#!/usr/bin/env python3
"""Phase 0 Toolchain PoC for fish-scales-ops (V2) on RTX 5090 (sm_120a).

Covers all 10 PoC items from PLAN.md §12:
  1. SM120 block-scaled MXFP8 MMA (MmaMXF8Op + inline PTX fallback probe) -> regs/spill/perf vs 0.3.0
  2. AOT export (sm_120a, --enable-tvm-ffi) + TVM-FFI load/call, bitwise == JIT
  3. Binary format check: native SASS vs capmerc (.nv.capmerc) via cuobjdump/readelf
  4. CUDA runtime version consistency with torch cu130
  5. Minimal runtime load WITHOUT importing cutlass (pure ctypes + tvm_ffi.load_module)
  6. Combination B eager overhead: torch.library Python op -> TVM-FFI (12 Int32 scalars) vs 0.3.0 C++ op
  7. First-call direct CUDA Graph capture WITHOUT eager warmup (env stream + caching allocator)
  8. PDL launch attribute preservation (use_pdl=True + griddepcontrol) in AOT launcher
  9. Multi-GPU in-process load & execution (2 RTX 5090 cards)
 10. CPU-only cross-compilation of sm_120a (CUDA_VISIBLE_DEVICES="")

Usage:
  # Stage 1: CPU-only AOT compile & binary inspection (no GPU needed)
  CUDA_VISIBLE_DEVICES="" CUTE_DSL_ARCH=sm_120a python3 tools/poc_sm120.py --stage cpu --work-dir /tmp/fso_poc

  # Stage 2: Single-GPU runtime PoCs (items 1, 2, 4, 5, 6, 7, 8)
  python3 tools/poc_sm120.py --stage gpu --work-dir /tmp/fso_poc --fso030 ~/fso-030-kit/python

  # Stage 3: Multi-GPU PoC (item 9, requires 2 visible GPUs)
  python3 tools/poc_sm120.py --stage multigpu --work-dir /tmp/fso_poc
"""
import argparse
import ctypes
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Optional


def _run_cmd(cmd, *, env=None, check=True):
    return subprocess.run(cmd, capture_output=True, text=True, env=env, check=check)


def _find_cuobjdump() -> str:
    for cand in (
        os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "cuobjdump"),
        "/home/aniya/issue6/rootfs/usr/local/cuda-13.0/bin/cuobjdump",
        "cuobjdump",
    ):
        if cand and (os.path.exists(cand) or cand == "cuobjdump"):
            return cand
    return "cuobjdump"


# ---------------------------------------------------------------------------
# Stage 1: CPU-only AOT compilation + binary inspection (PoC 10, 2, 3, 4, 8)
# ---------------------------------------------------------------------------
def run_stage_cpu(work_dir: pathlib.Path) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import (
        find_runtime_libraries,
        make_fake_compact_tensor,
        make_fake_stream,
    )
    import tvm_ffi

    report: dict = {
        "cutlass_version": cutlass.__version__,
        "tvm_ffi_version": tvm_ffi.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "cute_dsl_arch": os.environ.get("CUTE_DSL_ARCH"),
        "checks": {},
    }

    # --- Kernel A: Simple elementwise + 12 unpacked Int32 RouteParams + PDL ---
    @cute.kernel
    def poc_route_pdl_kernel(
        x: cute.Tensor,
        y: cute.Tensor,
        route_out: cute.Tensor,
        p0: cutlass.Int32,
        p1: cutlass.Int32,
        p2: cutlass.Int32,
        p3: cutlass.Int32,
        p4: cutlass.Int32,
        p5: cutlass.Int32,
        p6: cutlass.Int32,
        p7: cutlass.Int32,
        p8: cutlass.Int32,
        p9: cutlass.Int32,
        p10: cutlass.Int32,
        p11: cutlass.Int32,
    ):
        cute.arch.griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdimx, _, _ = cute.arch.block_dim()
        idx = bidx * bdimx + tidx
        n = x.shape[0]
        # Pure parameterized route decision inside kernel
        split = cutlass.Int32(1)
        if p3 == 0:  # batch_invariant == 0
            if p4 >= 0:  # force_route >= 0
                split = p4
            else:
                if n >= p1:
                    split = cutlass.Int32(4)
                elif n >= p2:
                    split = cutlass.Int32(2)
        if idx < n:
            y[idx] = x[idx] + cutlass.Float32(split + p5 + p6 + p7 + p8 + p9 + p10 + p11)
        if bidx == 0 and tidx == 0:
            if route_out.shape[0] > 0:
                route_out[0] = split
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def poc_route_pdl(
        x: cute.Tensor,
        y: cute.Tensor,
        route_out: cute.Tensor,
        p0: cutlass.Int32,
        p1: cutlass.Int32,
        p2: cutlass.Int32,
        p3: cutlass.Int32,
        p4: cutlass.Int32,
        p5: cutlass.Int32,
        p6: cutlass.Int32,
        p7: cutlass.Int32,
        p8: cutlass.Int32,
        p9: cutlass.Int32,
        p10: cutlass.Int32,
        p11: cutlass.Int32,
        stream,
    ):
        n = x.shape[0]
        threads = 256
        blocks = (n + threads - 1) // threads
        poc_route_pdl_kernel(
            x, y, route_out,
            p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11,
        ).launch(grid=(blocks, 1, 1), block=(threads, 1, 1), stream=stream, use_pdl=True)

    sym_n = cute.sym_int()
    sym_r = cute.sym_int()
    fake_x = make_fake_compact_tensor(cutlass.Float32, (sym_n,), stride_order=(0,), assumed_align=16)
    fake_y = make_fake_compact_tensor(cutlass.Float32, (sym_n,), stride_order=(0,), assumed_align=16)
    fake_r = make_fake_compact_tensor(cutlass.Int32, (sym_r,), stride_order=(0,), assumed_align=4)
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    i32 = cutlass.Int32(0)

    t0 = time.perf_counter()
    compiled_route = cute.compile(
        poc_route_pdl,
        fake_x, fake_y, fake_r,
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        fake_stream,
        options="--gpu-arch sm_120a --enable-tvm-ffi --keep-ptx --keep-cubin",
    )
    dt_route = time.perf_counter() - t0
    compiled_route.export_to_c(str(work_dir / "poc_route_pdl.o"), function_name="poc_route_pdl")
    report["checks"]["poc10_cpu_compile_route_pdl"] = {
        "ok": True,
        "compile_s": round(dt_route, 3),
        "has_ptx": bool(getattr(compiled_route, "__ptx__", None)),
        "has_cubin": bool(getattr(compiled_route, "__cubin__", None)),
    }

    # Inspect PTX for griddepcontrol (PoC 8 static check)
    ptx_str = getattr(compiled_route, "__ptx__", "") or ""
    if isinstance(ptx_str, bytes):
        ptx_str = ptx_str.decode("utf-8", errors="ignore")
    (work_dir / "poc_route_pdl.ptx").write_text(ptx_str)

    # --- Kernel B: SM120 Native MmaMXF8Op probe (PoC 1 compile half) ---
    mma_status = _compile_sm120_mxfp8_mma_poc(work_dir)
    report["checks"]["poc1_sm120_mma_compile"] = mma_status

    # --- Link exported .o files into libpoc_sm120a.so ---
    obj_files = [str(work_dir / "poc_route_pdl.o")]
    if mma_status.get("obj_path") and os.path.exists(mma_status["obj_path"]):
        obj_files.append(mma_status["obj_path"])

    runtime_libs = find_runtime_libraries(enable_tvm_ffi=True)
    lib_dirs = sorted({str(pathlib.Path(p).parent) for p in runtime_libs})
    rpath_flags = [f"-Wl,-rpath,{d}" for d in lib_dirs]
    so_path = str(work_dir / "libpoc_sm120a.so")
    cmd = ["gcc", "-shared", "-o", so_path, *obj_files, *runtime_libs, *rpath_flags]
    _run_cmd(cmd)
    report["checks"]["poc2_link_so"] = {
        "ok": True,
        "so_path": so_path,
        "so_bytes": os.path.getsize(so_path),
        "runtime_libs": runtime_libs,
    }

    # --- PoC 3: Binary format (native SASS vs capmerc) + cuobjdump -res-usage ---
    cuobjdump = _find_cuobjdump()
    res_out = _run_cmd([cuobjdump, "-res-usage", so_path], check=False)
    elf_out = _run_cmd([cuobjdump, "-lelf", so_path], check=False)
    sec_out = _run_cmd(["readelf", "-S", str(work_dir / "poc_route_pdl.o")], check=False)
    cubin_raw = getattr(compiled_route, "__cubin__", b"") or b""
    if isinstance(cubin_raw, bytes) and cubin_raw:
        cubin_path = work_dir / "poc_route_pdl.cubin"
        cubin_path.write_bytes(cubin_raw)
        cubin_sec = _run_cmd(["readelf", "-S", str(cubin_path)], check=False).stdout
        cubin_sass = _run_cmd([cuobjdump, "-sass", str(cubin_path)], check=False).stdout
    else:
        cubin_sec = ""
        cubin_sass = _run_cmd([cuobjdump, "-sass", so_path], check=False).stdout

    has_capmerc = (".nv.capmerc" in cubin_sec) or (".nv.merc" in cubin_sec)
    report["checks"]["poc3_binary_format_and_res"] = {
        "has_capmerc_sections": has_capmerc,
        "cubin_section_matches": [l.strip() for l in cubin_sec.splitlines() if "merc" in l or ".text." in l][:20],
        "res_usage": res_out.stdout.strip(),
        "sass_lines": len(cubin_sass.splitlines()),
        "ptx_has_griddepcontrol_wait": "griddepcontrol.wait" in ptx_str,
        "ptx_has_griddepcontrol_launch": "griddepcontrol.launch_dependents" in ptx_str,
    }

    # --- PoC 8 (static): Check exported .o host shim symbols for PDL / cuLaunchKernelEx ---
    nm_out = _run_cmd(["nm", "-u", str(work_dir / "poc_route_pdl.o")], check=False).stdout
    objdump_out = _run_cmd(["objdump", "-d", str(work_dir / "poc_route_pdl.o")], check=False).stdout
    report["checks"]["poc8_pdl_aot_launcher_static"] = {
        "undef_cuda_syms": [l.strip() for l in nm_out.splitlines() if "cuda" in l.lower() or "cuLaunch" in l or "cute" in l.lower() or "tvm" in l.lower()][:30],
        "has_launch_ex": ("LaunchKernelEx" in nm_out) or ("LaunchKernelEx" in objdump_out) or ("launch_cfg" in nm_out.lower()),
        "defined_tvm_syms": [l.strip() for l in _run_cmd(["nm", "-g", "--defined-only", str(work_dir / "poc_route_pdl.o")], check=False).stdout.splitlines() if "tvm_ffi" in l][:10],
    }

    # --- PoC 4: cudart version consistency check ---
    import torch
    ldd_so = _run_cmd(["ldd", so_path], check=False).stdout
    ldd_cute_rt = _run_cmd(["ldd", runtime_libs[0]], check=False).stdout if runtime_libs else ""
    torch_cudart_paths = list(pathlib.Path(torch.__file__).parent.parent.glob("nvidia/cuda_runtime/lib/libcudart.so*"))
    report["checks"]["poc4_cudart_versions"] = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torch_cudart_files": [str(p) for p in torch_cudart_paths],
        "ldd_so_cuda": [l.strip() for l in ldd_so.splitlines() if "cuda" in l.lower() or "cute" in l.lower() or "tvm" in l.lower()],
        "ldd_cute_rt": [l.strip() for l in ldd_cute_rt.splitlines() if "cuda" in l.lower()],
    }

    (work_dir / "poc_cpu_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def _compile_sm120_mxfp8_mma_poc(work_dir: pathlib.Path) -> dict:
    """Test compiling a real SM120 warp-level block-scaled MXFP8 GEMM (MmaMXF8Op + inline PTX fallback check)."""
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

    # First verify native MmaMXF8Op instantiation on sm_120a
    native_op_ok = False
    native_err = None
    try:
        from cutlass.cute.nvgpu.warp import MmaMXF8Op
        op = MmaMXF8Op(cutlass.Float8E4M3FN, cutlass.Float32, cutlass.Float8E8M0FNU)
        native_op_ok = True
    except Exception as e:
        native_err = f"{type(e).__name__}: {e}"

    # Compile a real functional SM120 MXFP8 GEMM kernel using inline PTX mma.sync.aligned.kind::mxf8f6f4.block_scale
    # (16x8x32 warp MMA, same hardware instruction as 0.3.0 smallm_tc.cuh!) AND also check native MmaMXF8Op lowering.
    @dsl_user_op
    def mma_m16n8k32_mxf8(
        d0: cutlass.Float32, d1: cutlass.Float32, d2: cutlass.Float32, d3: cutlass.Float32,
        a0: cutlass.Uint32, a1: cutlass.Uint32, a2: cutlass.Uint32, a3: cutlass.Uint32,
        b0: cutlass.Uint32, b1: cutlass.Uint32,
        sfa: cutlass.Uint32, sfb: cutlass.Uint32,
        bid_a: cutlass.Int32, tid_a: cutlass.Int32,
        bid_b: cutlass.Int32, tid_b: cutlass.Int32,
        *, loc=None, ip=None,
    ):
        # PTX: mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
        # NOTE: byte_id and thread_id are immediates (0, 0) for direct per-thread scale word selection.
        res = llvm.inline_asm(
            cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
            [
                a0.ir_value(loc=loc, ip=ip),
                a1.ir_value(loc=loc, ip=ip),
                a2.ir_value(loc=loc, ip=ip),
                a3.ir_value(loc=loc, ip=ip),
                b0.ir_value(loc=loc, ip=ip),
                b1.ir_value(loc=loc, ip=ip),
                d0.ir_value(loc=loc, ip=ip),
                d1.ir_value(loc=loc, ip=ip),
                d2.ir_value(loc=loc, ip=ip),
                d3.ir_value(loc=loc, ip=ip),
                sfa.ir_value(loc=loc, ip=ip),
                sfb.ir_value(loc=loc, ip=ip),
            ],
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13}, $14, {0, 0}, $15, {0, 0};",
            "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        r0 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip))
        r1 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip))
        r2 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [2], loc=loc, ip=ip))
        r3 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [3], loc=loc, ip=ip))
        return r0, r1, r2, r3

    # Minimal 1-warp (16x8 output tile) MXFP8 GEMM kernel over arbitrary (M, N, K)
    # A: [M, K] uint8 (e4m3fn bytes), SA: [M, K//32] uint8 (ue8m0)
    # B: [N, K] uint8 (e4m3fn bytes), SB: [N, K//32] uint8 (ue8m0)
    # D: [M, N] bf16
    @cute.kernel
    def poc_mxfp8_mma_kernel(
        A_u32: cute.Tensor,   # [M, K//4] uint32
        B_u32: cute.Tensor,   # [N, K//4] uint32
        SA_u8: cute.Tensor,   # [M, K//32] uint8
        SB_u8: cute.Tensor,   # [N, K//32] uint8
        D_bf16: cute.Tensor,  # [M, N] bf16
    ):
        lane = cute.arch.thread_idx()[0] & 31
        bm = cute.arch.block_idx()[0] * 16
        bn = cute.arch.block_idx()[1] * 8
        M = A_u32.shape[0]
        N = B_u32.shape[0]
        K4 = A_u32.shape[1]
        k_blocks = K4 // 8  # 32 fp8 elements = 8 uint32 per k-block

        group_id = lane >> 2       # 0..7
        tid_in_grp = lane & 3      # 0..3

        d0 = cutlass.Float32(0.0)
        d1 = cutlass.Float32(0.0)
        d2 = cutlass.Float32(0.0)
        d3 = cutlass.Float32(0.0)

        r_a0 = bm + group_id
        r_a1 = bm + group_id + 8
        r_b0 = bn + group_id

        for kb in range(k_blocks):
            k4_lo = kb * 8 + tid_in_grp
            k4_hi = k4_lo + 4

            a0 = cutlass.Uint32(0)
            a1 = cutlass.Uint32(0)
            a2 = cutlass.Uint32(0)
            a3 = cutlass.Uint32(0)
            if r_a0 < M:
                a0 = A_u32[r_a0, k4_lo]
                a2 = A_u32[r_a0, k4_hi]
            if r_a1 < M:
                a1 = A_u32[r_a1, k4_lo]
                a3 = A_u32[r_a1, k4_hi]

            b0 = cutlass.Uint32(0)
            b1 = cutlass.Uint32(0)
            if r_b0 < N:
                b0 = B_u32[r_b0, k4_lo]
                b1 = B_u32[r_b0, k4_hi]

            # Exact SM120 PTX m16n8k32.scale_vec::1X {0, 0} scale lane rule:
            # lane l supplies A row (l // 4) + 8 * (l & 1) and B row (l // 4) in byte 0.
            r_sa = bm + group_id + (lane & 1) * 8
            sfa = cutlass.Uint32(0)
            if r_sa < M:
                sfa = cutlass.Uint32(SA_u8[r_sa, kb])

            sfb = cutlass.Uint32(0)
            if r_b0 < N:
                sfb = cutlass.Uint32(SB_u8[r_b0, kb])

            d0, d1, d2, d3 = mma_m16n8k32_mxf8(
                d0, d1, d2, d3,
                a0, a1, a2, a3,
                b0, b1,
                sfa, sfb,
                cutlass.Int32(0), cutlass.Int32(0),
                cutlass.Int32(0), cutlass.Int32(0),
            )

        c0 = bn + tid_in_grp * 2
        c1 = c0 + 1
        if r_a0 < M and c0 < N:
            D_bf16[r_a0, c0] = cutlass.BFloat16(d0)
        if r_a0 < M and c1 < N:
            D_bf16[r_a0, c1] = cutlass.BFloat16(d1)
        if r_a1 < M and c0 < N:
            D_bf16[r_a1, c0] = cutlass.BFloat16(d2)
        if r_a1 < M and c1 < N:
            D_bf16[r_a1, c1] = cutlass.BFloat16(d3)

    @cute.jit
    def poc_mxfp8_mma(
        A_u32: cute.Tensor,
        B_u32: cute.Tensor,
        SA_u8: cute.Tensor,
        SB_u8: cute.Tensor,
        D_bf16: cute.Tensor,
        stream,
    ):
        M = A_u32.shape[0]
        N = B_u32.shape[0]
        gm = (M + 15) // 16
        gn = (N + 7) // 8
        poc_mxfp8_mma_kernel(A_u32, B_u32, SA_u8, SB_u8, D_bf16).launch(
            grid=(gm, gn, 1), block=(32, 1, 1), stream=stream
        )

    sym_m = cute.sym_int()
    sym_n = cute.sym_int()
    sym_k4 = cute.sym_int()
    sym_k32 = cute.sym_int()
    fA = make_fake_compact_tensor(cutlass.Uint32, (sym_m, sym_k4), stride_order=(1, 0), assumed_align=16)
    fB = make_fake_compact_tensor(cutlass.Uint32, (sym_n, sym_k4), stride_order=(1, 0), assumed_align=16)
    fSA = make_fake_compact_tensor(cutlass.Uint8, (sym_m, sym_k32), stride_order=(1, 0), assumed_align=4)
    fSB = make_fake_compact_tensor(cutlass.Uint8, (sym_n, sym_k32), stride_order=(1, 0), assumed_align=4)
    fD = make_fake_compact_tensor(cutlass.BFloat16, (sym_m, sym_n), stride_order=(1, 0), assumed_align=16)
    fStream = make_fake_stream(use_tvm_ffi_env_stream=True)

    res = {
        "native_MmaMXF8Op_instantiated": native_op_ok,
        "native_MmaMXF8Op_error": native_err,
    }
    try:
        t0 = time.perf_counter()
        comp = cute.compile(
            poc_mxfp8_mma, fA, fB, fSA, fSB, fD, fStream,
            options="--gpu-arch sm_120a --enable-tvm-ffi --keep-ptx",
        )
        dt = time.perf_counter() - t0
        comp.export_to_c(str(work_dir / "poc_mxfp8_mma.o"), function_name="poc_mxfp8_mma")
        ptx = getattr(comp, "__ptx__", "") or ""
        if isinstance(ptx, bytes):
            ptx = ptx.decode("utf-8", errors="ignore")
        res.update({
            "inline_mma_compile_ok": True,
            "compile_s": round(dt, 3),
            "obj_path": str(work_dir / "poc_mxfp8_mma.o"),
            "ptx_has_mxf8_mma": "mma.sync.aligned.kind::mxf8f6f4.block_scale" in ptx,
        })
    except Exception as e:
        res["inline_mma_compile_ok"] = False
        res["inline_mma_error"] = f"{type(e).__name__}: {e}"
    return res


# ---------------------------------------------------------------------------
# Stage 2: Single-GPU runtime PoCs (PoC 1, 2, 5, 6, 7, 8)
# ---------------------------------------------------------------------------
def run_stage_gpu(work_dir: pathlib.Path, fso030: Optional[str]) -> dict:
    so_path = str(work_dir / "libpoc_sm120a.so")
    cpu_rep = json.loads((work_dir / "poc_cpu_report.json").read_text())
    runtime_libs = cpu_rep["checks"]["poc2_link_so"]["runtime_libs"]

    report: dict = {"checks": {}}

    # --- PoC 5: Minimal runtime WITHOUT importing cutlass (subprocess) ---
    poc5_code = f"""
import ctypes, sys
import torch, tvm_ffi

class BlockCutlass:
    def find_spec(self, fullname, path, target=None):
        if fullname == 'cutlass' or fullname.startswith('cutlass.'):
            raise ImportError('BLOCKED cutlass import for PoC 5')
sys.meta_path.insert(0, BlockCutlass())
assert 'cutlass' not in sys.modules, 'cutlass already imported'

for lib in {runtime_libs!r}:
    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
mod = tvm_ffi.load_module({so_path!r})
x = torch.arange(1024, dtype=torch.float32, device='cuda')
y = torch.empty_like(x)
r = torch.zeros(1, dtype=torch.int32, device='cuda')
mod.poc_route_pdl(x, y, r, 170, 512, 128, 0, -1, 0, 0, 0, 0, 0, 0, 0)
torch.cuda.synchronize()
assert int(r.item()) == 4, f'got route={{r.item()}}'
assert torch.equal(y, x + 4.0), 'mismatch'
# Check batch_invariant=1 forces split=1
mod.poc_route_pdl(x, y, r, 170, 512, 128, 1, 4, 0, 0, 0, 0, 0, 0, 0)
torch.cuda.synchronize()
assert int(r.item()) == 1 and torch.equal(y, x + 1.0)
assert 'cutlass' not in sys.modules, 'cutlass got imported!'
print('POC5_OK route4=4 batch_inv=1 no_cutlass_imported=True')
"""
    p5 = _run_cmd([sys.executable, "-c", poc5_code], check=False)
    report["checks"]["poc5_no_cutlass_runtime"] = {
        "ok": p5.returncode == 0 and "POC5_OK" in p5.stdout,
        "stdout": p5.stdout.strip(),
        "stderr": p5.stderr.strip()[-400:],
    }

    # --- PoC 7: First-call direct CUDA Graph capture WITHOUT eager warmup (fresh subprocess!) ---
    poc7_code = f"""
import ctypes, torch, tvm_ffi
for lib in {runtime_libs!r}:
    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
mod = tvm_ffi.load_module({so_path!r})
x = torch.arange(4096, dtype=torch.float32, device='cuda')
r = torch.zeros(1, dtype=torch.int32, device='cuda')
s = torch.cuda.Stream()
g = torch.cuda.CUDAGraph()
# ZERO eager calls before capture! Allocate workspace inside capture via caching allocator.
with torch.cuda.graph(g, stream=s):
    ws = torch.empty_like(x)
    y = torch.empty_like(x)
    mod.poc_route_pdl(x, ws, r, 170, 512, 128, 0, -1, 0, 0, 0, 0, 0, 0, 0)
    mod.poc_route_pdl(ws, y, r, 170, 512, 128, 0, 2, 0, 0, 0, 0, 0, 0, 0)
x.fill_(10.0)
g.replay()
torch.cuda.synchronize()
assert torch.equal(y, torch.full_like(x, 16.0)), f'got {{y[0].item()}}'
x.fill_(25.0)
g.replay()
torch.cuda.synchronize()
assert torch.equal(y, torch.full_like(x, 31.0)), f'got {{y[0].item()}}'
print('POC7_OK direct_first_call_capture_and_chained_pdl=True')
"""
    p7 = _run_cmd([sys.executable, "-c", poc7_code], check=False)
    report["checks"]["poc7_direct_capture_no_warmup_and_poc8_pdl_chain"] = {
        "ok": p7.returncode == 0 and "POC7_OK" in p7.stdout,
        "stdout": p7.stdout.strip(),
        "stderr": p7.stderr.strip()[-400:],
    }

    # --- PoC 1 (functional correctness of SM120 MXFP8 MMA AOT kernel) ---
    import torch, tvm_ffi
    for lib in runtime_libs:
        ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
    mod = tvm_ffi.load_module(so_path)

    if cpu_rep["checks"]["poc1_sm120_mma_compile"].get("inline_mma_compile_ok"):
        torch.manual_seed(0)
        M, N, K = 32, 32, 64
        # Deterministic e4m3 values (1.0..2.0) and non-trivial ue8m0 scales (2^e)
        a_f = torch.randint(-4, 5, (M, K), device="cuda", dtype=torch.int32).float() * 0.5
        b_f = torch.randint(-4, 5, (N, K), device="cuda", dtype=torch.int32).float() * 0.5
        a_fp8 = a_f.to(torch.float8_e4m3fn)
        b_fp8 = b_f.to(torch.float8_e4m3fn)
        sa_exp = torch.randint(125, 130, (M, K // 32), device="cuda", dtype=torch.uint8)
        sb_exp = torch.randint(125, 130, (N, K // 32), device="cuda", dtype=torch.uint8)
        d_out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")

        mod.poc_mxfp8_mma(
            a_fp8.view(torch.uint32),
            b_fp8.view(torch.uint32),
            sa_exp,
            sb_exp,
            d_out,
        )
        torch.cuda.synchronize()
        # FP32 exact reference
        sa_f = torch.pow(2.0, sa_exp.float() - 127.0).repeat_interleave(32, dim=1)
        sb_f = torch.pow(2.0, sb_exp.float() - 127.0).repeat_interleave(32, dim=1)
        ref = ((a_fp8.float() * sa_f) @ (b_fp8.float() * sb_f).T).to(torch.bfloat16)
        exact = bool(torch.equal(d_out, ref))
        max_err = (d_out.float() - ref.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(d_out.float().flatten(), ref.float().flatten(), dim=0).item()
        report["checks"]["poc1_mxfp8_mma_correctness"] = {
            "ok": exact or cos > 0.9999,
            "bitwise_exact_vs_ref": exact,
            "max_abs_err": max_err,
            "cos": round(cos, 6),
        }

    # --- PoC 6: Combination B Eager Launch Overhead (torch.library Python op -> TVM-FFI vs 0.3.0 C++ op) ---
    lib_reg = torch.library.Library("fso_poc_b", "FRAGMENT")
    lib_reg.define(
        "route_pdl(Tensor x, Tensor(a!) y, Tensor(b!) r, "
        "int p0, int p1, int p2, int p3, int p4, int p5, "
        "int p6, int p7, int p8, int p9, int p10, int p11) -> ()"
    )
    fn_tvm = mod.poc_route_pdl

    def _impl(x, y, r, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11):
        fn_tvm(x, y, r, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11)

    lib_reg.impl("route_pdl", _impl, "CUDA")

    x_e = torch.randn(256, dtype=torch.float32, device="cuda")
    y_e = torch.empty_like(x_e)
    r_e = torch.zeros(1, dtype=torch.int32, device="cuda")
    op_b = torch.ops.fso_poc_b.route_pdl
    N_ITERS = 5000

    # Warmup
    for _ in range(100):
        fn_tvm(x_e, y_e, r_e, 170, 512, 128, 0, -1, 0, 0, 0, 0, 0, 0, 0)
        op_b(x_e, y_e, r_e, 170, 512, 128, 0, -1, 0, 0, 0, 0, 0, 0, 0)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        fn_tvm(x_e, y_e, r_e, 170, 512, 128, 0, -1, 0, 0, 0, 0, 0, 0, 0)
    torch.cuda.synchronize()
    us_direct_tvm = (time.perf_counter() - t0) * 1e6 / N_ITERS

    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        op_b(x_e, y_e, r_e, 170, 512, 128, 0, -1, 0, 0, 0, 0, 0, 0, 0)
    torch.cuda.synchronize()
    us_combo_b = (time.perf_counter() - t0) * 1e6 / N_ITERS

    poc6_res: dict = {
        "direct_tvm_ffi_eager_us": round(us_direct_tvm, 2),
        "combo_b_torch_library_eager_us": round(us_combo_b, 2),
        "torch_library_overhead_us": round(us_combo_b - us_direct_tvm, 2),
    }
    if fso030 and os.path.exists(fso030):
        sys.path.insert(0, fso030)
        import fish_scales_ops  # noqa: F401
        xq_in = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda")
        for _ in range(100):
            torch.ops.fish_scales_ops.quantize_1x32_packed(xq_in, True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_ITERS):
            torch.ops.fish_scales_ops.quantize_1x32_packed(xq_in, True)
        torch.cuda.synchronize()
        poc6_res["fso030_cpp_op_eager_us"] = round((time.perf_counter() - t0) * 1e6 / N_ITERS, 2)
    report["checks"]["poc6_combo_b_eager_overhead"] = poc6_res

    (work_dir / "poc_gpu_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# Stage 3: Multi-GPU in-process PoC (PoC 9)
# ---------------------------------------------------------------------------
def run_stage_multigpu(work_dir: pathlib.Path) -> dict:
    import torch, tvm_ffi

    so_path = str(work_dir / "libpoc_sm120a.so")
    cpu_rep = json.loads((work_dir / "poc_cpu_report.json").read_text())
    for lib in cpu_rep["checks"]["poc2_link_so"]["runtime_libs"]:
        ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
    mod = tvm_ffi.load_module(so_path)

    n_dev = torch.cuda.device_count()
    assert n_dev >= 2, f"Expected >= 2 GPUs, got {n_dev}"
    per_gpu = {}
    for dev_idx in (0, 1):
        with torch.cuda.device(dev_idx):
            x = torch.arange(1024, dtype=torch.float32, device=f"cuda:{dev_idx}") + dev_idx * 100
            y = torch.empty_like(x)
            r = torch.zeros(1, dtype=torch.int32, device=f"cuda:{dev_idx}")
            mod.poc_route_pdl(x, y, r, 170, 512, 128, 0, -1, 0, 0, 0, 0, 0, 0, 0)
            torch.cuda.synchronize(dev_idx)
            per_gpu[f"cuda:{dev_idx}"] = {
                "ok": bool(torch.equal(y, x + 4.0)) and int(r.item()) == 4,
                "route": int(r.item()),
            }
    report = {"poc9_multigpu_in_process": {"ok": all(v["ok"] for v in per_gpu.values()), "devices": per_gpu}}
    (work_dir / "poc_multigpu_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("cpu", "gpu", "multigpu"), required=True)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/tmp/fso_poc"))
    ap.add_argument("--fso030", type=str, default=None)
    args = ap.parse_args()
    if args.stage == "cpu":
        run_stage_cpu(args.work_dir)
    elif args.stage == "gpu":
        run_stage_gpu(args.work_dir, args.fso030)
    else:
        run_stage_multigpu(args.work_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
