#!/usr/bin/env python3
"""H0 Toolchain & Performance PoC for fish-scales-ops (V2) on NVIDIA H200 (sm_90a).

Covers all 8 PoC items from Stage 2 Plan §10:
  1. CuTe-DSL FP8 WGMMA (MmaF8Op) + TMA + DeepGEMM promotion (1x128 act, 128x128 wgt,
     FP32 scales) benchmarked cold-L2 CUDA-graph vs 0.3.0 on decode / mid-M / large-M.
  2. Swap-AB + in-cluster split-K (1-WG decode and 2-WG mid-M) with DSMEM st.async
     mailbox reduction in rank order and runtime K-slice decision (S <= C, BI -> S=1).
  3. Plan A (runtime N, K) vs Plan B (compile-time specialized N, K): perf delta,
     compile time, and .o/.cubin/.so footprint.
  4. Bitwise parity (torch.equal) between normal bs_gemm_sm90 and swap-AB smallm_gemm_sm90
     (S=1) across M, and vs 0.3.0 with FSO_BATCH_INVARIANT=1.
  5. AOT export (--gpu-arch sm_90a --enable-tvm-ffi) loaded via tvm_ffi WITHOUT
     importing cutlass; verify setmaxnreg (40/232) and TMA multicast in AOT binaries.
  6. AOT launcher cluster attribute & PDL (use_pdl=True / griddepcontrol.wait)
     preservation + impact of cluster=(1,1,1) vs cluster=None on 64-row tiles.
  7. Parameterized in-kernel routing register usage (cuobjdump -res-usage: STACK=0,
     LOCAL=0, REG<=cap) + 0.3.0 stage-release SASS audit (zero unwaited LDS before arrive).
  8. Outside-capture cuOccupancyMaxActiveClusters cache (DeviceContext) + zero-warmup
     first-call direct CUDA graph capture on H200.

Never add `from __future__ import annotations` in this file (CuTe-DSL inspects annotations).
"""
import argparse
import ctypes
import json
import math
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time
from typing import Optional

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_cmd(cmd, *, env=None, check=True, timeout=None):
    return subprocess.run(cmd, capture_output=True, text=True, env=env, check=check, timeout=timeout)


def _find_cuobjdump() -> str:
    for cand in (
        os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "cuobjdump"),
        "/usr/local/cuda-13.0/bin/cuobjdump",
        "/usr/local/cuda/bin/cuobjdump",
        "cuobjdump",
    ):
        if cand and (os.path.exists(cand) or cand == "cuobjdump"):
            return cand
    return "cuobjdump"


# Exact SASS stage-release audit from 0.3.0 tests/gemm/unit/test_stage_release_audit_sm90.py
_INS_RE = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?);\s*/\* (0x[0-9a-f]+) \*/")
_HI_RE = re.compile(r"^\s+/\* (0x[0-9a-f]+) \*/")
_FN_RE = re.compile(r"Function : (\S+)")


def audit_unwaited_releases(sass_text: str) -> list:
    """Return list of (function, arrive_offset, pending_loads) for unwaited LDS before SYNCS.ARRIVE."""
    funcs = {}
    cur = None
    pend = None
    for line in sass_text.splitlines():
        m = _FN_RE.search(line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            pend = None
            continue
        if cur is None:
            continue
        m = _INS_RE.search(line)
        if m:
            pend = (int(m.group(1), 16), m.group(2).strip())
            continue
        m = _HI_RE.match(line)
        if m and pend is not None:
            hi = int(m.group(1), 16)
            funcs[cur].append((pend[0], pend[1], (hi >> 46) & 7, (hi >> 52) & 0x3F))
            pend = None
    bad = []
    for name, ins in funcs.items():
        for i, (off, txt, _, wait) in enumerate(ins):
            if "SYNCS.ARRIVE.TRANS64.A1T0" not in txt or ".RED" in txt:
                continue
            out = {}
            for _, t2, wbar, wt2 in ins[max(0, i - 80):i]:
                op = t2.split()[1] if t2.startswith("@") else t2.split()[0]
                for b in range(6):
                    if (wt2 >> b) & 1:
                        out.pop(b, None)
                if op.startswith(("MEMBAR", "FENCE.VIEW.ASYNC", "EXIT")):
                    out.clear()
                if op.startswith("LDS") and wbar != 7:
                    out[wbar] = t2
            left = [t for b, t in out.items() if not ((wait >> b) & 1)]
            if left:
                bad.append((name, hex(off), left))
    return bad


# ---------------------------------------------------------------------------
# CuTe-DSL SM90a Kernel Definitions (imported lazily in Stage CPU only!)
# ---------------------------------------------------------------------------

def _build_sm90_dsl_kernels():
    """Define and return all SM90a PoC kernel factories (requires cutlass in CPU stage)."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.cute.nvgpu import cpasync, warpgroup
    from cutlass.cute.nvgpu.common import OperandMajorMode
    from cutlass.utils import LayoutEnum, SmemAllocator, hopper_helpers as hh
    import cutlass.pipeline as pipeline

    # --- Inline PTX primitives (minimal, matching 0.3.0 exact semantics) ---

    @dsl_user_op
    def pdl_wait_fence(*, loc=None, ip=None):
        llvm.inline_asm(
            None, [], "griddepcontrol.wait;", "~{memory}",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def ld_global_f32_coherent(ptr_u64: cutlass.Int64, *, loc=None, ip=None) -> cutlass.Float32:
        """Coherent ld.global.f32 volatile so compiler cannot hoist above PDL wait."""
        res = llvm.inline_asm(
            T.f32(), [cutlass.Int64(ptr_u64).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];", "=f,l",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return cutlass.Float32(res)

    @dsl_user_op
    def smem_ptr_to_u32(ptr: cute.Pointer, *, loc=None, ip=None) -> cutlass.Uint32:
        p_int = cute.arch.cvta_generic_to_shared(ptr, loc=loc, ip=ip) if hasattr(cute.arch, "cvta_generic_to_shared") else ptr.toint(loc=loc, ip=ip)
        return cutlass.Uint32(p_int)

    @dsl_user_op
    def mapa_cluster_u32(smem_u32: cutlass.Uint32, rank: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
        res = llvm.inline_asm(
            T.i32(),
            [cutlass.Uint32(smem_u32).ir_value(loc=loc, ip=ip), cutlass.Uint32(rank).ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return cutlass.Uint32(res)

    @dsl_user_op
    def st_async_dsmem_v4_f32(
        remote_addr: cutlass.Uint32,
        a: cutlass.Float32, b: cutlass.Float32, c: cutlass.Float32, d: cutlass.Float32,
        remote_mbar: cutlass.Uint32,
        *, loc=None, ip=None,
    ):
        llvm.inline_asm(
            None,
            [
                cutlass.Uint32(remote_addr).ir_value(loc=loc, ip=ip),
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                cutlass.Float32(c).ir_value(loc=loc, ip=ip),
                cutlass.Float32(d).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(remote_mbar).ir_value(loc=loc, ip=ip),
            ],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$1, $2, $3, $4}, [$5];",
            "r,f,f,f,f,r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def lds_v2_f32(addr: cutlass.Uint32, *, loc=None, ip=None):
        res = llvm.inline_asm(
            cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32)>"),
            [cutlass.Uint32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v2.f32 {$0, $1}, [$2];", "=f,=f,r",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return (
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def lds_v4_f32(addr: cutlass.Uint32, *, loc=None, ip=None):
        res = llvm.inline_asm(
            cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
            [cutlass.Uint32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return (
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [2], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [3], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def fence_proxy_async_cta(*, loc=None, ip=None):
        llvm.inline_asm(
            None, [], "fence.proxy.async.shared::cta;", "~{memory}",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def bar_arrive_256(bar_id: cutlass.Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None, [cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip)],
            "bar.arrive $0, 256;", "r,~{memory}",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def bar_arrive_pin2_256(
        bar_id: cutlass.Int32, a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None
    ):
        # Ties a, b in-place ("=f,=f,r,0,1") so ptxas CANNOT hoist FFMA promotion above BAR.ARV (0 extra MOVs!).
        res = llvm.inline_asm(
            cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32)>"),
            [
                cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip),
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "bar.arrive $2, 256;", "=f,=f,r,0,1,~{memory}",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return (
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def bar_arrive_pin4_256(
        bar_id: cutlass.Int32,
        a: cutlass.Float32, b: cutlass.Float32, c: cutlass.Float32, d: cutlass.Float32,
        *, loc=None, ip=None,
    ):
        res = llvm.inline_asm(
            cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
            [
                cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip),
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                cutlass.Float32(c).ir_value(loc=loc, ip=ip),
                cutlass.Float32(d).ir_value(loc=loc, ip=ip),
            ],
            "bar.arrive $4, 256;", "=f,=f,=f,=f,r,0,1,2,3,~{memory}",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return (
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [2], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [3], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def bar_sync_256(bar_id: cutlass.Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None, [cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip)],
            "bar.sync $0, 256;", "r,~{memory}",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def f32_fma_rn(a: cutlass.Float32, b: cutlass.Float32, c: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
        res = llvm.inline_asm(
            T.f32(),
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                cutlass.Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return cutlass.Float32(res)

    @dsl_user_op
    def f32_mul_rn(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
        res = llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;", "=f,f,f",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return cutlass.Float32(res)

    @dsl_user_op
    def f32_add_rn(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
        res = llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;", "=f,f,f",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return cutlass.Float32(res)

    @dsl_user_op
    def f32_neg_zero(*, loc=None, ip=None) -> cutlass.Float32:
        res = llvm.inline_asm(
            T.f32(), [], "mov.b32 $0, 0x80000000;", "=f",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return cutlass.Float32(res)

    @dsl_user_op
    def cvt_f32_to_bf16_u16(val: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint16:
        res = llvm.inline_asm(
            T.i16(), [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16.f32 $0, $1;", "=h,f",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return cutlass.Uint16(res)

    @dsl_user_op
    def cvt_f32x2_to_bf16x2(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint32:
        res = llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f",
            has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return cutlass.Uint32(res)

    @dsl_user_op
    def stmatrix_x4_trans_b16(
        smem_u32: cutlass.Uint32,
        r0: cutlass.Uint32, r1: cutlass.Uint32, r2: cutlass.Uint32, r3: cutlass.Uint32,
        *, loc=None, ip=None,
    ):
        llvm.inline_asm(
            None,
            [
                cutlass.Uint32(smem_u32).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(r0).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(r1).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(r2).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(r3).ir_value(loc=loc, ip=ip),
            ],
            "stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def sync_warp(*, loc=None, ip=None):
        llvm.inline_asm(
            None, [], "bar.warp.sync 0xffffffff;", "~{memory}",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def stg_u32(ptr_u64: cutlass.Int64, val: cutlass.Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [cutlass.Int64(ptr_u64).ir_value(loc=loc, ip=ip), cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
            "st.global.u32 [$0], $1;", "l,r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def mbar_arrive_cta(mbar_u32: cutlass.Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            None, [cutlass.Uint32(mbar_u32).ir_value(loc=loc, ip=ip)],
            "mbarrier.arrive.shared::cta.b64 _, [$0];", "r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def mbar_arrive_cluster(remote_mbar_u32: cutlass.Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            None, [cutlass.Uint32(remote_mbar_u32).ir_value(loc=loc, ip=ip)],
            "mbarrier.arrive.shared::cluster.b64 _, [$0];", "r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def mbar_init(mbar_u32: cutlass.Uint32, count: cutlass.Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [cutlass.Uint32(mbar_u32).ir_value(loc=loc, ip=ip), cutlass.Int32(count).ir_value(loc=loc, ip=ip)],
            "mbarrier.init.shared::cta.b64 [$0], $1;", "r,r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def mbar_arrive_expect_tx(mbar_u32: cutlass.Uint32, tx_bytes: cutlass.Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [cutlass.Uint32(mbar_u32).ir_value(loc=loc, ip=ip), cutlass.Int32(tx_bytes).ir_value(loc=loc, ip=ip)],
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def mbar_wait(mbar_u32: cutlass.Uint32, phase: cutlass.Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [cutlass.Uint32(mbar_u32).ir_value(loc=loc, ip=ip), cutlass.Int32(phase).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred P1; LAB_WAIT: mbarrier.try_wait.parity.shared::cta.b64 P1, [$0], $1; @!P1 bra LAB_WAIT; }",
            "r,r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def fence_mbar_init_cluster(*, loc=None, ip=None):
        llvm.inline_asm(
            None, [], "fence.mbarrier_init.release.cluster;", "~{memory}",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    # =========================================================================
    # Family 1: bs_gemm_sm90 (Normal orientation, persistent warp-specialized,
    #           setmaxnreg 40/232, TMA A/B/sFA + optional TMA multicast + SMEM sFB
    #           + full sD deferred TMA store; supports BM in {64,128,256},
    #           BN in {64,80,128,160,192}, 1-set or 2-set)
    # =========================================================================

    def make_bs_gemm_sm90(
        BM: int = 128,
        BN: int = 128,
        BK: int = 128,
        NUM_STAGES: int = 5,
        CLUSTER_M: int = 1,
        CLUSTER_N: int = 1,
        STATIC_N: Optional[int] = None,
        STATIC_K: Optional[int] = None,
        USE_PDL: bool = True,
        TWO_SETS: bool = False,
        SPLIT_N: bool = False,
        USE_SMEM_SFB: bool = True,
    ):
        assert BM in (64, 128, 256) and BK == 128 and BN in (48, 64, 80, 96, 128, 160, 192)
        assert CLUSTER_M in (1, 2) and CLUSTER_N in (1, 2)
        assert not (CLUSTER_M > 1 and CLUSTER_N > 1)
        assert not (SPLIT_N and TWO_SETS)
        assert not (SPLIT_N and BN not in (128, 160, 192))
        NUM_MATH_WGS = 1 if BM == 64 else 2
        BM_WAVE = 64 if BM == 64 else 128
        M_WAVES = BM // BM_WAVE  # 1 for BM=64/128, 2 for BM=256
        assert not (TWO_SETS and M_WAVES > 1)
        MMA_BN = (BN // 2) if SPLIT_N else BN
        NUM_MATH_THREADS = NUM_MATH_WGS * 128
        NUM_THREADS = NUM_MATH_THREADS + 128
        USE_MCAST_B = CLUSTER_M > 1  # 2 CTAs in M share B
        USE_MCAST_A = CLUSTER_N > 1  # 2 CTAs in N share A + sFA
        CLUSTER_SIZE = CLUSTER_M * CLUSTER_N
        UNIFORM_SB = (128 % BN == 0)
        MAX_KB = 128  # supports K up to 16384
        SFB_FLOATS = (MAX_KB if UNIFORM_SB else (MAX_KB * 2)) if USE_SMEM_SFB else 4
        EPI_BN = 64 if (BN % 64 == 0) else (32 if (BN % 32 == 0) else 16)
        EPI_SUBTILES = BN // EPI_BN
        EPI_GROUPS_PER_SUB = EPI_BN // 8
        FULL_SD = not (BM == 256 and NUM_STAGES >= 4)
        SD_SLOTS = (EPI_SUBTILES * M_WAVES) if FULL_SD else 1
        EPI_TILE = (BM_WAVE, EPI_BN)
        USE_SETREG = (NUM_MATH_WGS == 2 and (BN >= 128 or TWO_SETS))
        HIGH_REGS = (M_WAVES == 2 and SPLIT_N) or (NUM_MATH_WGS == 2 and TWO_SETS and BN >= 96)
        PRODUCER_REGS = 24 if HIGH_REGS else 40
        MATH_REGS = 240 if HIGH_REGS else (248 if NUM_MATH_WGS == 1 else 232)
        MIN_CTA = 1 if USE_SETREG else 0

        class BsGemmSm90:
            @cute.jit
            def __call__(
                self,
                A: cute.Tensor,          # [M, K] fp8
                B: cute.Tensor,          # [N, K] fp8
                SA: cute.Tensor,         # [m_pad, K//128] fp32 col-major (M fastest)
                SB: cute.Tensor,         # [ceil(N/128) * K//128] fp32
                D: cute.Tensor,          # [M, N] bf16
                route_out: cute.Tensor,  # [4] int32
                M: cutlass.Int32,
                N: cutlass.Int32,
                K: cutlass.Int32,
                m_pad: cutlass.Int32,
                grid_x: cutlass.Int32,
                swizzle_log2: cutlass.Int32,
                batch_invariant: cutlass.Int32,
                force_route: cutlass.Int32,
                pdl_enabled: cutlass.Int32,
                stream: cuda.CUstream,
            ):
                tiled_mma = hh.make_trivial_tiled_mma(
                    cutlass.Float8E4M3FN,
                    cutlass.Float8E4M3FN,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                    cutlass.Float32,
                    (NUM_MATH_WGS, 1, 1),
                    (64, MMA_BN),
                )
                sA_layout = hh.make_smem_layout_a(
                    LayoutEnum.ROW_MAJOR, (BM, BN, BK), cutlass.Float8E4M3FN, NUM_STAGES
                )
                sB_layout = hh.make_smem_layout_b(
                    LayoutEnum.ROW_MAJOR, (BM, BN, BK), cutlass.Float8E4M3FN, NUM_STAGES
                )
                sSFA_layout = cute.make_layout((BM, 1, NUM_STAGES), stride=(1, BM, BM))
                sD_layout = hh.make_smem_layout_epi(
                    cutlass.BFloat16, LayoutEnum.ROW_MAJOR, EPI_TILE, SD_SLOTS
                )

                tma_op_a = (
                    cpasync.CopyBulkTensorTileG2SMulticastOp()
                    if USE_MCAST_A
                    else cpasync.CopyBulkTensorTileG2SOp()
                )
                tma_op_b = (
                    cpasync.CopyBulkTensorTileG2SMulticastOp()
                    if USE_MCAST_B
                    else cpasync.CopyBulkTensorTileG2SOp()
                )
                tma_a, gA_tma = cpasync.make_tiled_tma_atom(
                    tma_op_a, A, cute.select(sA_layout, mode=[0, 1]), (BM, BK), num_multicast=CLUSTER_N
                )
                tma_b, gB_tma = cpasync.make_tiled_tma_atom(
                    tma_op_b, B, cute.select(sB_layout, mode=[0, 1]), (BN, BK), num_multicast=CLUSTER_M
                )
                tma_sfa, gSFA_tma = cpasync.make_tiled_tma_atom(
                    tma_op_a, SA, cute.select(sSFA_layout, mode=[0, 1]), (BM, 1), num_multicast=CLUSTER_N
                )
                tma_d, gD_tma = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    D,
                    cute.select(sD_layout, mode=[0, 1]),
                    EPI_TILE,
                    num_multicast=1,
                )

                @cute.struct
                class SharedStorage:
                    sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                    sA: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sA_layout)], 1024]
                    sB: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sB_layout)], 1024]
                    sSFA: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(sSFA_layout)], 128]
                    sSFB: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SFB_FLOATS], 128]
                    mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

                smem_bytes = SharedStorage.size_in_bytes()
                if cutlass.const_expr(CLUSTER_SIZE > 1):
                    self._kernel(
                        tma_a, gA_tma,
                        tma_b, gB_tma,
                        tma_sfa, gSFA_tma,
                        tma_d, gD_tma,
                        SB,
                        route_out,
                        M, N, K, m_pad,
                        swizzle_log2, batch_invariant, force_route, pdl_enabled,
                        tiled_mma, sA_layout, sB_layout, sSFA_layout, sD_layout,
                    ).launch(
                        grid=[grid_x, 1, 1],
                        block=[NUM_THREADS, 1, 1],
                        cluster=[CLUSTER_SIZE, 1, 1],
                        smem=smem_bytes,
                        stream=stream,
                        use_pdl=USE_PDL,
                        min_blocks_per_mp=MIN_CTA,
                    )
                else:
                    self._kernel(
                        tma_a, gA_tma,
                        tma_b, gB_tma,
                        tma_sfa, gSFA_tma,
                        tma_d, gD_tma,
                        SB,
                        route_out,
                        M, N, K, m_pad,
                        swizzle_log2, batch_invariant, force_route, pdl_enabled,
                        tiled_mma, sA_layout, sB_layout, sSFA_layout, sD_layout,
                    ).launch(
                        grid=[grid_x, 1, 1],
                        block=[NUM_THREADS, 1, 1],
                        smem=smem_bytes,
                        stream=stream,
                        use_pdl=USE_PDL,
                        min_blocks_per_mp=MIN_CTA,
                    )

            @cute.kernel
            def _kernel(
                self,
                tma_a: cute.CopyAtom, gA_tma: cute.Tensor,
                tma_b: cute.CopyAtom, gB_tma: cute.Tensor,
                tma_sfa: cute.CopyAtom, gSFA_tma: cute.Tensor,
                tma_d: cute.CopyAtom, gD_tma: cute.Tensor,
                SB: cute.Tensor,
                route_out: cute.Tensor,
                M: cutlass.Int32,
                N: cutlass.Int32,
                K: cutlass.Int32,
                m_pad: cutlass.Int32,
                swizzle_log2: cutlass.Int32,
                batch_invariant: cutlass.Int32,
                force_route: cutlass.Int32,
                pdl_enabled: cutlass.Int32,
                tiled_mma: cute.TiledMma,
                sA_layout: cute.ComposedLayout,
                sB_layout: cute.ComposedLayout,
                sSFA_layout: cute.Layout,
                sD_layout: cute.ComposedLayout,
            ):
                tidx, _, _ = cute.arch.thread_idx()
                bidx, _, _ = cute.arch.block_idx()
                gdimx, _, _ = cute.arch.grid_dim()
                warp_idx = cute.arch.warp_idx()
                warp_idx = cute.arch.make_warp_uniform(warp_idx)
                lane_idx = tidx & cutlass.Int32(31)

                @cute.struct
                class SharedStorage:
                    sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                    sA: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sA_layout)], 1024]
                    sB: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sB_layout)], 1024]
                    sSFA: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(sSFA_layout)], 128]
                    sSFB: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SFB_FLOATS], 128]
                    mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

                smem = SmemAllocator()
                storage = smem.allocate(SharedStorage)
                sD = storage.sD.get_tensor(sD_layout.outer, swizzle=sD_layout.inner)
                sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
                sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
                sSFA = storage.sSFA.get_tensor(sSFA_layout)
                sSFB = storage.sSFB.get_tensor(cute.make_layout(SFB_FLOATS))

                if warp_idx == cutlass.Int32(NUM_MATH_WGS * 4):
                    cpasync.prefetch_descriptor(tma_a)
                    cpasync.prefetch_descriptor(tma_b)
                    cpasync.prefetch_descriptor(tma_sfa)
                    cpasync.prefetch_descriptor(tma_d)

                tma_tx_bytes = BM * BK + BN * BK + BM * 4
                cta_layout_vmnk = cute.make_layout((1, CLUSTER_M, CLUSTER_N, 1))
                producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
                consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, NUM_MATH_THREADS)
                mcast_mn = (1, 1) if (CLUSTER_SIZE == 1) else (1 if USE_MCAST_A else 0, 1 if USE_MCAST_B else 0)
                pipe = pipeline.PipelineTmaAsync.create(
                    barrier_storage=storage.mbar_arr.data_ptr(),
                    num_stages=NUM_STAGES,
                    producer_group=producer_group,
                    consumer_group=consumer_group,
                    tx_count=tma_tx_bytes,
                    cta_layout_vmnk=cta_layout_vmnk,
                    mcast_mode_mn=mcast_mn,
                    enable_multicast_signaling=True,
                    defer_sync=True,
                )

                cute.arch.mbarrier_init_fence()
                if cutlass.const_expr(CLUSTER_SIZE > 1):
                    pipeline.pipeline_init_arrive(cluster_shape_mn=(CLUSTER_M, CLUSTER_N), is_relaxed=True)
                    pipeline.pipeline_init_wait(cluster_shape_mn=(CLUSTER_M, CLUSTER_N))
                else:
                    cute.arch.sync_threads()

                if cutlass.const_expr(USE_PDL):
                    pdl_wait_fence()

                n_val = cutlass.Int32(STATIC_N) if cutlass.const_expr(STATIC_N is not None) else N
                k_val = cutlass.Int32(STATIC_K) if cutlass.const_expr(STATIC_K is not None) else K
                kb_total = cutlass.Int32(STATIC_K // BK) if cutlass.const_expr(STATIC_K is not None) else (k_val >> cutlass.Int32(7))

                tiles_m_raw = (M + cutlass.Int32(BM - 1)) // cutlass.Int32(BM)
                tiles_n_raw = (n_val + cutlass.Int32(BN - 1)) // cutlass.Int32(BN)
                tiles_m = ((tiles_m_raw + cutlass.Int32(CLUSTER_M - 1)) // cutlass.Int32(CLUSTER_M)) * cutlass.Int32(CLUSTER_M)
                tiles_n = ((tiles_n_raw + cutlass.Int32(CLUSTER_N - 1)) // cutlass.Int32(CLUSTER_N)) * cutlass.Int32(CLUSTER_N)

                c_tiles_m = tiles_m // cutlass.Int32(CLUSTER_M)
                c_tiles_n = tiles_n // cutlass.Int32(CLUSTER_N)
                total_clusters = c_tiles_m * c_tiles_n
                num_launch_clusters = gdimx // cutlass.Int32(CLUSTER_SIZE)
                cluster_id = bidx // cutlass.Int32(CLUSTER_SIZE)
                rank_in_cluster = (
                    cute.arch.block_idx_in_cluster()
                    if cutlass.const_expr(CLUSTER_SIZE > 1)
                    else cutlass.Int32(0)
                )
                rank_m = rank_in_cluster if cutlass.const_expr(CLUSTER_M > 1) else cutlass.Int32(0)
                rank_n = rank_in_cluster if cutlass.const_expr(CLUSTER_N > 1) else cutlass.Int32(0)

                if bidx == cutlass.Int32(0) and tidx == cutlass.Int32(0):
                    if route_out.shape[0] >= 4:
                        route_out[0] = cutlass.Int32(1)
                        route_out[1] = cutlass.Int32(CLUSTER_SIZE)
                        route_out[2] = batch_invariant
                        route_out[3] = swizzle_log2

                gA_tiled = cute.local_tile(gA_tma, (BM, BK), (None, None))
                gB_tiled = cute.local_tile(gB_tma, (BN, BK), (None, None))
                gSFA_tiled = cute.local_tile(gSFA_tma, (BM, 1), (None, None))
                gD_tiled = cute.local_tile(gD_tma, EPI_TILE, (None, None))

                tAsA, tAgA = cpasync.tma_partition(
                    tma_a, rank_n, cute.make_layout(CLUSTER_N),
                    cute.group_modes(sA, 0, 2), cute.group_modes(gA_tiled, 0, 2),
                )
                tBsB, tBgB = cpasync.tma_partition(
                    tma_b, rank_m, cute.make_layout(CLUSTER_M),
                    cute.group_modes(sB, 0, 2), cute.group_modes(gB_tiled, 0, 2),
                )
                tSAsSA, tSAgSA = cpasync.tma_partition(
                    tma_sfa, rank_n, cute.make_layout(CLUSTER_N),
                    cute.group_modes(sSFA, 0, 2), cute.group_modes(gSFA_tiled, 0, 2),
                )
                tDsD, tDgD = cpasync.tma_partition(
                    tma_d, cutlass.Int32(0), cute.make_layout(1),
                    cute.group_modes(sD, 0, 2), cute.group_modes(gD_tiled, 0, 2),
                )

                mcast_mask_a = (
                    cpasync.create_tma_multicast_mask(cta_layout_vmnk, (0, rank_m, rank_n, 0), mcast_mode=2)
                    if cutlass.const_expr(USE_MCAST_A)
                    else None
                )
                mcast_mask_b = (
                    cpasync.create_tma_multicast_mask(cta_layout_vmnk, (0, rank_m, rank_n, 0), mcast_mode=1)
                    if cutlass.const_expr(USE_MCAST_B)
                    else None
                )

                swz_w = cutlass.Int32(1) << swizzle_log2

                if warp_idx >= cutlass.Int32(NUM_MATH_WGS * 4):
                    # ---------------- PRODUCER WARPGROUP ----------------
                    if cutlass.const_expr(USE_SETREG):
                        cute.arch.setmaxregister_decrease(PRODUCER_REGS)
                    if warp_idx == cutlass.Int32(NUM_MATH_WGS * 4):
                        prod_state = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer, NUM_STAGES
                        )
                        cid = cluster_id
                        while cid < total_clusters:
                            grp_tiles = swz_w * c_tiles_m
                            grp_id = cid // grp_tiles
                            in_grp = cid - grp_id * grp_tiles
                            first_cn = grp_id * swz_w
                            cur_w = c_tiles_n - first_cn
                            if cur_w > swz_w:
                                cur_w = swz_w
                            cm = in_grp // cur_w
                            cn = first_cn + (in_grp - cm * cur_w)
                            tm = cm * cutlass.Int32(CLUSTER_M) + rank_m
                            tn = cn * cutlass.Int32(CLUSTER_N) + rank_n

                            tAgA_tile = tAgA[(None, tm, None)]
                            tBgB_tile = tBgB[(None, tn, None)]
                            tSAgSA_tile = tSAgSA[(None, tm, None)]

                            if cutlass.const_expr(STATIC_K is not None):
                                for kb in cutlass.range_constexpr(STATIC_K // BK):
                                    pipe.producer_acquire(prod_state)
                                    mbar_ptr = pipe.producer_get_barrier(prod_state)
                                    cute.copy(
                                        tma_a, tAgA_tile[(None, kb)], tAsA[(None, prod_state.index)],
                                        tma_bar_ptr=mbar_ptr, mcast_mask=mcast_mask_a,
                                    )
                                    cute.copy(
                                        tma_b, tBgB_tile[(None, kb)], tBsB[(None, prod_state.index)],
                                        tma_bar_ptr=mbar_ptr, mcast_mask=mcast_mask_b,
                                    )
                                    cute.copy(
                                        tma_sfa, tSAgSA_tile[(None, kb)], tSAsSA[(None, prod_state.index)],
                                        tma_bar_ptr=mbar_ptr, mcast_mask=mcast_mask_a,
                                    )
                                    pipe.producer_commit(prod_state)
                                    prod_state.advance()
                            else:
                                for kb in cutlass.range(kb_total, unroll=4):
                                    pipe.producer_acquire(prod_state)
                                    mbar_ptr = pipe.producer_get_barrier(prod_state)
                                    cute.copy(
                                        tma_a, tAgA_tile[(None, kb)], tAsA[(None, prod_state.index)],
                                        tma_bar_ptr=mbar_ptr, mcast_mask=mcast_mask_a,
                                    )
                                    cute.copy(
                                        tma_b, tBgB_tile[(None, kb)], tBsB[(None, prod_state.index)],
                                        tma_bar_ptr=mbar_ptr, mcast_mask=mcast_mask_b,
                                    )
                                    cute.copy(
                                        tma_sfa, tSAgSA_tile[(None, kb)], tSAsSA[(None, prod_state.index)],
                                        tma_bar_ptr=mbar_ptr, mcast_mask=mcast_mask_a,
                                    )
                                    pipe.producer_commit(prod_state)
                                    prod_state.advance()
                            cid = cid + num_launch_clusters
                        if cluster_id < total_clusters:
                            pipe.producer_tail(prod_state)
                else:
                    # ---------------- CONSUMER WARPGROUPS ----------------
                    if cutlass.const_expr(USE_SETREG):
                        cute.arch.setmaxregister_increase(MATH_REGS)
                    # Warp-uniform slice for WGMMA A/B SMEM descriptors -> eliminates R2UR stalls!
                    wg_u = cute.arch.make_warp_uniform(warp_idx >> cutlass.Int32(2))
                    thr_mma_u = tiled_mma.get_slice(wg_u * cutlass.Int32(128))
                    if cutlass.const_expr(M_WAVES == 2):
                        sA_w0 = cute.local_tile(sA, (BM_WAVE, BK, NUM_STAGES), (0, 0, 0))
                        sA_w1 = cute.local_tile(sA, (BM_WAVE, BK, NUM_STAGES), (1, 0, 0))
                        tCrA0 = tiled_mma.make_fragment_A(thr_mma_u.partition_A(sA_w0))
                        tCrA1 = tiled_mma.make_fragment_A(thr_mma_u.partition_A(sA_w1))
                    else:
                        tCrA0 = tiled_mma.make_fragment_A(thr_mma_u.partition_A(sA))
                        tCrA1 = tCrA0
                    tCrA = tCrA0
                    if cutlass.const_expr(SPLIT_N):
                        sB_L = cute.local_tile(sB, (MMA_BN, BK, NUM_STAGES), (0, 0, 0))
                        sB_R = cute.local_tile(sB, (MMA_BN, BK, NUM_STAGES), (1, 0, 0))
                        tCrB0 = tiled_mma.make_fragment_B(thr_mma_u.partition_B(sB_L))
                        tCrB1 = tiled_mma.make_fragment_B(thr_mma_u.partition_B(sB_R))
                    else:
                        tCrB0 = tiled_mma.make_fragment_B(thr_mma_u.partition_B(sB))
                        tCrB1 = tCrB0
                    tCrB = tCrB0

                    acc_wave_shape = tiled_mma.partition_shape_C((BM_WAVE, MMA_BN))
                    acc0 = cute.make_rmem_tensor(acc_wave_shape, cutlass.Float32)
                    acc1 = cute.make_rmem_tensor(acc_wave_shape, cutlass.Float32) if cutlass.const_expr(TWO_SETS or SPLIT_N) else acc0
                    final_acc0 = cute.make_rmem_tensor(acc_wave_shape, cutlass.Float32)
                    final_acc0_R = cute.make_rmem_tensor(acc_wave_shape, cutlass.Float32) if cutlass.const_expr(SPLIT_N) else final_acc0
                    final_acc1 = cute.make_rmem_tensor(acc_wave_shape, cutlass.Float32) if cutlass.const_expr(M_WAVES == 2) else final_acc0
                    final_acc1_R = cute.make_rmem_tensor(acc_wave_shape, cutlass.Float32) if cutlass.const_expr(M_WAVES == 2 and SPLIT_N) else final_acc1

                    tiled_mma_epi = hh.make_trivial_tiled_mma(
                        cutlass.Float8E4M3FN,
                        cutlass.Float8E4M3FN,
                        OperandMajorMode.K,
                        OperandMajorMode.K,
                        cutlass.Float32,
                        (NUM_MATH_WGS, 1, 1),
                        (64, EPI_BN),
                    )
                    smem_store_atom = hh.get_smem_store_op(
                        LayoutEnum.ROW_MAJOR, cutlass.BFloat16, cutlass.Float32
                    )
                    tiled_copy_r2s = cute.make_tiled_copy_C(smem_store_atom, tiled_mma_epi)
                    thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                    tRS_sD_all = thr_copy_r2s.partition_D(sD)
                    rD_bf16 = cute.make_rmem_tensor(tiled_mma_epi.partition_shape_C((BM_WAVE, EPI_BN)), cutlass.BFloat16)
                    tRS_rD = thr_copy_r2s.retile(rD_bf16)

                    wg_idx = tidx >> cutlass.Int32(7)
                    w_in_wg = (tidx >> cutlass.Int32(5)) & cutlass.Int32(3)
                    r0_local = wg_idx * cutlass.Int32(64) + w_in_wg * cutlass.Int32(16) + (lane_idx >> cutlass.Int32(2))
                    r1_local = r0_local + cutlass.Int32(8)

                    num_k_sub = BK // 32
                    num_groups = BN // 8
                    sb_rows_total = (n_val + cutlass.Int32(127)) >> cutlass.Int32(7)

                    cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)
                    release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)
                    epi_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NUM_MATH_THREADS)

                    cid = cluster_id
                    while cid < total_clusters:
                        grp_tiles = swz_w * c_tiles_m
                        grp_id = cid // grp_tiles
                        in_grp = cid - grp_id * grp_tiles
                        first_cn = grp_id * swz_w
                        cur_w = c_tiles_n - first_cn
                        if cur_w > swz_w:
                            cur_w = swz_w
                        cm = in_grp // cur_w
                        cn = first_cn + (in_grp - cm * cur_w)
                        tm = cm * cutlass.Int32(CLUSTER_M) + rank_m
                        tn = cn * cutlass.Int32(CLUSTER_N) + rank_n

                        n0 = tn * cutlass.Int32(BN)
                        sb_idx0 = n0 >> cutlass.Int32(7)
                        sb_idx1 = sb_idx0 + cutlass.Int32(1)
                        num_former = (cutlass.Int32(128) - (n0 & cutlass.Int32(127))) >> cutlass.Int32(3)

                        sb_row0 = sb_idx0 * kb_total
                        sb_row1 = sb_idx1 * kb_total
                        if cutlass.const_expr(USE_SMEM_SFB):
                            # Cooperatively pre-load SB scales for this N-tile into sSFB (ZERO LDG in mainloop!)
                            if tidx < kb_total:
                                sSFB[tidx] = SB[sb_row0 + tidx] if sb_idx0 < sb_rows_total else cutlass.Float32(0.0)
                                if cutlass.const_expr(not UNIFORM_SB):
                                    sSFB[cutlass.Int32(MAX_KB) + tidx] = (
                                        SB[sb_row1 + tidx] if sb_idx1 < sb_rows_total else cutlass.Float32(0.0)
                                    )
                            epi_bar.arrive_and_wait()

                        final_acc0.fill(0.0)
                        if cutlass.const_expr(SPLIT_N):
                            final_acc0_R.fill(0.0)
                        if cutlass.const_expr(M_WAVES == 2):
                            final_acc1.fill(0.0)
                            if cutlass.const_expr(SPLIT_N):
                                final_acc1_R.fill(0.0)

                        if cutlass.const_expr(TWO_SETS):
                            # Chunk-of-4 unrolled TWO_SETS (ZERO WGMMA across loop back-edge -> ZERO ptxas C7514!)
                            # + compile-time FORMER_CASES (ZERO SEL!)
                            K_CHUNK_2S = 4
                            FORMER_2S = (6, 4, 2) if (BN == 48) else ((10, 8, 6, 4, 2) if (BN == 80) else ((12, 8, 4) if (BN == 96) else (0,)))
                            n_full_2s = (kb_total // cutlass.Int32(K_CHUNK_2S)) * cutlass.Int32(K_CHUNK_2S)
                            nf_clamped_2s = num_former if num_former < cutlass.Int32(num_groups) else cutlass.Int32(num_groups)
                            if cutlass.const_expr(UNIFORM_SB):
                                kb_base = cutlass.Int32(0)
                                while kb_base < n_full_2s:
                                    p_s0 = cutlass.Float32(0.0)
                                    p_s1 = cutlass.Float32(0.0)
                                    for c in cutlass.range_constexpr(K_CHUNK_2S):
                                        cur_kb = kb_base + cutlass.Int32(c)
                                        acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                        acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                        pipe.consumer_wait(cons_state)
                                        st = cute.arch.make_warp_uniform(cons_state.index)
                                        warpgroup.fence()
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                        for k_sub in cutlass.range_constexpr(num_k_sub):
                                            cute.gemm(tiled_mma, acc_cur, tCrA[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc_cur)
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                        warpgroup.commit_group()
                                        sa0 = sSFA[(r0_local, 0, st)]
                                        sa1 = sSFA[(r1_local, 0, st)]
                                        sb0 = sSFB[cur_kb] if cutlass.const_expr(USE_SMEM_SFB) else (SB[sb_row0 + cur_kb] if sb_idx0 < sb_rows_total else cutlass.Float32(0.0))
                                        sc0 = f32_mul_rn(sa0, sb0)
                                        sc1 = f32_mul_rn(sa1, sb0)
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        if cutlass.const_expr(c > 0):
                                            warpgroup.wait_group(1)
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                            for g in cutlass.range_constexpr(num_groups):
                                                final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(p_s0, acc_prev[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(p_s0, acc_prev[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(p_s1, acc_prev[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(p_s1, acc_prev[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                        p_s0 = sc0
                                        p_s1 = sc1
                                        cons_state.advance()
                                    warpgroup.wait_group(0)
                                    pipe.consumer_release(release_state)
                                    release_state.advance()
                                    for g in cutlass.range_constexpr(num_groups):
                                        final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(p_s0, acc1[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                        final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(p_s0, acc1[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                        final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(p_s1, acc1[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                        final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(p_s1, acc1[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                    kb_base = kb_base + cutlass.Int32(K_CHUNK_2S)
                                while kb_base < kb_total:
                                    pipe.consumer_wait(cons_state)
                                    st = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc0, tCrA[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc0)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    sa0 = sSFA[(r0_local, 0, st)]
                                    sa1 = sSFA[(r1_local, 0, st)]
                                    sb0 = sSFB[kb_base] if cutlass.const_expr(USE_SMEM_SFB) else (SB[sb_row0 + kb_base] if sb_idx0 < sb_rows_total else cutlass.Float32(0.0))
                                    sc0 = f32_mul_rn(sa0, sb0)
                                    sc1 = f32_mul_rn(sa1, sb0)
                                    fence_proxy_async_cta()
                                    sync_warp()
                                    warpgroup.wait_group(0)
                                    pipe.consumer_release(release_state)
                                    release_state.advance()
                                    for g in cutlass.range_constexpr(num_groups):
                                        final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(sc0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                        final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(sc0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                        final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(sc1, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                        final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(sc1, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                    cons_state.advance()
                                    kb_base = kb_base + cutlass.Int32(1)
                            else:
                                for fc in cutlass.range_constexpr(len(FORMER_2S)):
                                    if nf_clamped_2s == cutlass.Int32(FORMER_2S[fc]):
                                        kb_base = cutlass.Int32(0)
                                        while kb_base < n_full_2s:
                                            p_s00 = cutlass.Float32(0.0)
                                            p_s10 = cutlass.Float32(0.0)
                                            p_s01 = cutlass.Float32(0.0)
                                            p_s11 = cutlass.Float32(0.0)
                                            for c in cutlass.range_constexpr(K_CHUNK_2S):
                                                cur_kb = kb_base + cutlass.Int32(c)
                                                acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                                acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                                pipe.consumer_wait(cons_state)
                                                st = cute.arch.make_warp_uniform(cons_state.index)
                                                warpgroup.fence()
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                                    cute.gemm(tiled_mma, acc_cur, tCrA[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc_cur)
                                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                                warpgroup.commit_group()
                                                sa0 = sSFA[(r0_local, 0, st)]
                                                sa1 = sSFA[(r1_local, 0, st)]
                                                sb0 = sSFB[cur_kb] if cutlass.const_expr(USE_SMEM_SFB) else (SB[sb_row0 + cur_kb] if sb_idx0 < sb_rows_total else cutlass.Float32(0.0))
                                                sb1 = (
                                                    (sSFB[cutlass.Int32(MAX_KB) + cur_kb] if cutlass.const_expr(USE_SMEM_SFB) else (SB[sb_row1 + cur_kb] if sb_idx1 < sb_rows_total else cutlass.Float32(0.0)))
                                                    if cutlass.const_expr(FORMER_2S[fc] < num_groups)
                                                    else sb0
                                                )
                                                sc00 = f32_mul_rn(sa0, sb0)
                                                sc10 = f32_mul_rn(sa1, sb0)
                                                sc01 = f32_mul_rn(sa0, sb1) if cutlass.const_expr(FORMER_2S[fc] < num_groups) else sc00
                                                sc11 = f32_mul_rn(sa1, sb1) if cutlass.const_expr(FORMER_2S[fc] < num_groups) else sc10
                                                fence_proxy_async_cta()
                                                sync_warp()
                                                if cutlass.const_expr(c > 0):
                                                    warpgroup.wait_group(1)
                                                    pipe.consumer_release(release_state)
                                                    release_state.advance()
                                                    for g in cutlass.range_constexpr(num_groups):
                                                        s0 = p_s00 if cutlass.const_expr(g < FORMER_2S[fc]) else p_s01
                                                        s1 = p_s10 if cutlass.const_expr(g < FORMER_2S[fc]) else p_s11
                                                        final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(s0, acc_prev[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                        final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(s0, acc_prev[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                        final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(s1, acc_prev[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                        final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(s1, acc_prev[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                                p_s00 = sc00
                                                p_s10 = sc10
                                                p_s01 = sc01
                                                p_s11 = sc11
                                                cons_state.advance()
                                            warpgroup.wait_group(0)
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                            for g in cutlass.range_constexpr(num_groups):
                                                s0 = p_s00 if cutlass.const_expr(g < FORMER_2S[fc]) else p_s01
                                                s1 = p_s10 if cutlass.const_expr(g < FORMER_2S[fc]) else p_s11
                                                final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(s0, acc1[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(s0, acc1[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(s1, acc1[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(s1, acc1[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                            kb_base = kb_base + cutlass.Int32(K_CHUNK_2S)
                                        while kb_base < kb_total:
                                            pipe.consumer_wait(cons_state)
                                            st = cute.arch.make_warp_uniform(cons_state.index)
                                            warpgroup.fence()
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                                cute.gemm(tiled_mma, acc0, tCrA[(None, None, k_sub, st)], tCrB[(None, None, k_sub, st)], acc0)
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                            warpgroup.commit_group()
                                            sa0 = sSFA[(r0_local, 0, st)]
                                            sa1 = sSFA[(r1_local, 0, st)]
                                            sb0 = sSFB[kb_base] if cutlass.const_expr(USE_SMEM_SFB) else (SB[sb_row0 + kb_base] if sb_idx0 < sb_rows_total else cutlass.Float32(0.0))
                                            sb1 = (
                                                (sSFB[cutlass.Int32(MAX_KB) + kb_base] if cutlass.const_expr(USE_SMEM_SFB) else (SB[sb_row1 + kb_base] if sb_idx1 < sb_rows_total else cutlass.Float32(0.0)))
                                                if cutlass.const_expr(FORMER_2S[fc] < num_groups)
                                                else sb0
                                            )
                                            sc00 = f32_mul_rn(sa0, sb0)
                                            sc10 = f32_mul_rn(sa1, sb0)
                                            sc01 = f32_mul_rn(sa0, sb1) if cutlass.const_expr(FORMER_2S[fc] < num_groups) else sc00
                                            sc11 = f32_mul_rn(sa1, sb1) if cutlass.const_expr(FORMER_2S[fc] < num_groups) else sc10
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            warpgroup.wait_group(0)
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                            for g in cutlass.range_constexpr(num_groups):
                                                s0 = sc00 if cutlass.const_expr(g < FORMER_2S[fc]) else sc01
                                                s1 = sc10 if cutlass.const_expr(g < FORMER_2S[fc]) else sc11
                                                final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(s0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(s0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(s1, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(s1, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                            cons_state.advance()
                                            kb_base = kb_base + cutlass.Int32(1)
                        elif cutlass.const_expr(SPLIT_N):
                            # CHUNKED SPLIT-N OVERLAPPED PROMOTION:
                            # Splits BN into Left (acc0) + Right (acc1) half-width WGMMAs (64, BN//2).
                            # Zero extra regs (STACK=0!), zero barriers, 75-87.5% FP32 promotions 100% hidden
                            # behind QGMMA via DEPBAR 1, ZERO WGMMA across back-edge (ZERO C7514), ZERO UNWAITED!
                            num_groups_h = MMA_BN // 8
                            K_CHUNK_SN = 4
                            FORMER_CASES = (16, 12, 8, 4) if (BN == 160) else ((16, 8) if (BN == 192) else (0,))
                            if cutlass.const_expr(M_WAVES == 2):
                                # 256x128: 4 half-width WGMMAs per K-block (w0L, w0R, w1L, w1R) -> 3/4 (75%) overlapped,
                                # ZERO release_state / remainder loop -> compact live range & ZERO spills!
                                for kb in cutlass.range(kb_total, unroll=2):
                                    sb0 = sSFB[kb]
                                    pipe.consumer_wait(cons_state)
                                    st = cute.arch.make_warp_uniform(cons_state.index)
                                    # 1) Wave 0 Left -> acc0
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc0, tCrA0[(None, None, k_sub, st)], tCrB0[(None, None, k_sub, st)], acc0)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    sa0_0 = sSFA[(r0_local, 0, st)]
                                    sa1_0 = sSFA[(r1_local, 0, st)]
                                    sc00_0 = f32_mul_rn(sa0_0, sb0)
                                    sc10_0 = f32_mul_rn(sa1_0, sb0)
                                    # 2) Wave 0 Right -> acc1; promote Wave 0 Left (acc0) in parallel!
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc1, tCrA0[(None, None, k_sub, st)], tCrB1[(None, None, k_sub, st)], acc1)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    warpgroup.wait_group(1)
                                    for g in cutlass.range_constexpr(num_groups_h):
                                        final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(sc00_0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                        final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(sc00_0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                        final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(sc10_0, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                        final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(sc10_0, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                    # 3) Wave 1 Left -> acc0; promote Wave 0 Right (acc1) in parallel!
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc0, tCrA1[(None, None, k_sub, st)], tCrB0[(None, None, k_sub, st)], acc0)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    sa0_1 = sSFA[(r0_local + cutlass.Int32(128), 0, st)]
                                    sa1_1 = sSFA[(r1_local + cutlass.Int32(128), 0, st)]
                                    sc00_1 = f32_mul_rn(sa0_1, sb0)
                                    sc10_1 = f32_mul_rn(sa1_1, sb0)
                                    warpgroup.wait_group(1)
                                    for g in cutlass.range_constexpr(num_groups_h):
                                        final_acc0_R[((0, 0, g), 0, 0)] = f32_fma_rn(sc00_0, acc1[((0, 0, g), 0, 0)], final_acc0_R[((0, 0, g), 0, 0)])
                                        final_acc0_R[((1, 0, g), 0, 0)] = f32_fma_rn(sc00_0, acc1[((1, 0, g), 0, 0)], final_acc0_R[((1, 0, g), 0, 0)])
                                        final_acc0_R[((0, 1, g), 0, 0)] = f32_fma_rn(sc10_0, acc1[((0, 1, g), 0, 0)], final_acc0_R[((0, 1, g), 0, 0)])
                                        final_acc0_R[((1, 1, g), 0, 0)] = f32_fma_rn(sc10_0, acc1[((1, 1, g), 0, 0)], final_acc0_R[((1, 1, g), 0, 0)])
                                    # 4) Wave 1 Right -> acc1; promote Wave 1 Left (acc0), then drain Wave 1 Right (acc1) & release!
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc1, tCrA1[(None, None, k_sub, st)], tCrB1[(None, None, k_sub, st)], acc1)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    fence_proxy_async_cta()
                                    sync_warp()
                                    warpgroup.wait_group(1)
                                    for g in cutlass.range_constexpr(num_groups_h):
                                        final_acc1[((0, 0, g), 0, 0)] = f32_fma_rn(sc00_1, acc0[((0, 0, g), 0, 0)], final_acc1[((0, 0, g), 0, 0)])
                                        final_acc1[((1, 0, g), 0, 0)] = f32_fma_rn(sc00_1, acc0[((1, 0, g), 0, 0)], final_acc1[((1, 0, g), 0, 0)])
                                        final_acc1[((0, 1, g), 0, 0)] = f32_fma_rn(sc10_1, acc0[((0, 1, g), 0, 0)], final_acc1[((0, 1, g), 0, 0)])
                                        final_acc1[((1, 1, g), 0, 0)] = f32_fma_rn(sc10_1, acc0[((1, 1, g), 0, 0)], final_acc1[((1, 1, g), 0, 0)])
                                    warpgroup.wait_group(0)
                                    pipe.consumer_release(cons_state)
                                    for g in cutlass.range_constexpr(num_groups_h):
                                        final_acc1_R[((0, 0, g), 0, 0)] = f32_fma_rn(sc00_1, acc1[((0, 0, g), 0, 0)], final_acc1_R[((0, 0, g), 0, 0)])
                                        final_acc1_R[((1, 0, g), 0, 0)] = f32_fma_rn(sc00_1, acc1[((1, 0, g), 0, 0)], final_acc1_R[((1, 0, g), 0, 0)])
                                        final_acc1_R[((0, 1, g), 0, 0)] = f32_fma_rn(sc10_1, acc1[((0, 1, g), 0, 0)], final_acc1_R[((0, 1, g), 0, 0)])
                                        final_acc1_R[((1, 1, g), 0, 0)] = f32_fma_rn(sc10_1, acc1[((1, 1, g), 0, 0)], final_acc1_R[((1, 1, g), 0, 0)])
                                    cons_state.advance()
                            elif cutlass.const_expr(UNIFORM_SB):
                                n_full_sn = (kb_total // cutlass.Int32(K_CHUNK_SN)) * cutlass.Int32(K_CHUNK_SN)
                                kb_base = cutlass.Int32(0)
                                while kb_base < n_full_sn:
                                    p_sc0 = cutlass.Float32(0.0)
                                    p_sc1 = cutlass.Float32(0.0)
                                    for c in cutlass.range_constexpr(K_CHUNK_SN):
                                        cur_kb = kb_base + cutlass.Int32(c)
                                        pipe.consumer_wait(cons_state)
                                        st = cute.arch.make_warp_uniform(cons_state.index)
                                        warpgroup.fence()
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                        for k_sub in cutlass.range_constexpr(num_k_sub):
                                            cute.gemm(tiled_mma, acc0, tCrA0[(None, None, k_sub, st)], tCrB0[(None, None, k_sub, st)], acc0)
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                        warpgroup.commit_group()
                                        if cutlass.const_expr(c > 0):
                                            warpgroup.wait_group(1)
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                            for g in cutlass.range_constexpr(num_groups_h):
                                                final_acc0_R[((0, 0, g), 0, 0)] = f32_fma_rn(p_sc0, acc1[((0, 0, g), 0, 0)], final_acc0_R[((0, 0, g), 0, 0)])
                                                final_acc0_R[((1, 0, g), 0, 0)] = f32_fma_rn(p_sc0, acc1[((1, 0, g), 0, 0)], final_acc0_R[((1, 0, g), 0, 0)])
                                                final_acc0_R[((0, 1, g), 0, 0)] = f32_fma_rn(p_sc1, acc1[((0, 1, g), 0, 0)], final_acc0_R[((0, 1, g), 0, 0)])
                                                final_acc0_R[((1, 1, g), 0, 0)] = f32_fma_rn(p_sc1, acc1[((1, 1, g), 0, 0)], final_acc0_R[((1, 1, g), 0, 0)])
                                        sb0 = sSFB[cur_kb]
                                        sa0_0 = sSFA[(r0_local, 0, st)]
                                        sa1_0 = sSFA[(r1_local, 0, st)]
                                        sc00_0 = f32_mul_rn(sa0_0, sb0)
                                        sc10_0 = f32_mul_rn(sa1_0, sb0)
                                        warpgroup.fence()
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                        for k_sub in cutlass.range_constexpr(num_k_sub):
                                            cute.gemm(tiled_mma, acc1, tCrA0[(None, None, k_sub, st)], tCrB1[(None, None, k_sub, st)], acc1)
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                        warpgroup.commit_group()
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        warpgroup.wait_group(1)
                                        for g in cutlass.range_constexpr(num_groups_h):
                                            final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(sc00_0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                            final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(sc00_0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                            final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(sc10_0, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                            final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(sc10_0, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                        p_sc0 = sc00_0
                                        p_sc1 = sc10_0
                                        cons_state.advance()
                                    warpgroup.wait_group(0)
                                    pipe.consumer_release(release_state)
                                    release_state.advance()
                                    for g in cutlass.range_constexpr(num_groups_h):
                                        final_acc0_R[((0, 0, g), 0, 0)] = f32_fma_rn(p_sc0, acc1[((0, 0, g), 0, 0)], final_acc0_R[((0, 0, g), 0, 0)])
                                        final_acc0_R[((1, 0, g), 0, 0)] = f32_fma_rn(p_sc0, acc1[((1, 0, g), 0, 0)], final_acc0_R[((1, 0, g), 0, 0)])
                                        final_acc0_R[((0, 1, g), 0, 0)] = f32_fma_rn(p_sc1, acc1[((0, 1, g), 0, 0)], final_acc0_R[((0, 1, g), 0, 0)])
                                        final_acc0_R[((1, 1, g), 0, 0)] = f32_fma_rn(p_sc1, acc1[((1, 1, g), 0, 0)], final_acc0_R[((1, 1, g), 0, 0)])
                                    kb_base = kb_base + cutlass.Int32(K_CHUNK_SN)
                                while kb_base < kb_total:
                                    pipe.consumer_wait(cons_state)
                                    st = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc0, tCrA0[(None, None, k_sub, st)], tCrB0[(None, None, k_sub, st)], acc0)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    sb0 = sSFB[kb_base]
                                    sa0_0 = sSFA[(r0_local, 0, st)]
                                    sa1_0 = sSFA[(r1_local, 0, st)]
                                    sc00_0 = f32_mul_rn(sa0_0, sb0)
                                    sc10_0 = f32_mul_rn(sa1_0, sb0)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(tiled_mma, acc1, tCrA0[(None, None, k_sub, st)], tCrB1[(None, None, k_sub, st)], acc1)
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    fence_proxy_async_cta()
                                    sync_warp()
                                    warpgroup.wait_group(1)
                                    for g in cutlass.range_constexpr(num_groups_h):
                                        final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(sc00_0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                        final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(sc00_0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                        final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(sc10_0, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                        final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(sc10_0, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                    warpgroup.wait_group(0)
                                    pipe.consumer_release(release_state)
                                    release_state.advance()
                                    for g in cutlass.range_constexpr(num_groups_h):
                                        final_acc0_R[((0, 0, g), 0, 0)] = f32_fma_rn(sc00_0, acc1[((0, 0, g), 0, 0)], final_acc0_R[((0, 0, g), 0, 0)])
                                        final_acc0_R[((1, 0, g), 0, 0)] = f32_fma_rn(sc00_0, acc1[((1, 0, g), 0, 0)], final_acc0_R[((1, 0, g), 0, 0)])
                                        final_acc0_R[((0, 1, g), 0, 0)] = f32_fma_rn(sc10_0, acc1[((0, 1, g), 0, 0)], final_acc0_R[((0, 1, g), 0, 0)])
                                        final_acc0_R[((1, 1, g), 0, 0)] = f32_fma_rn(sc10_0, acc1[((1, 1, g), 0, 0)], final_acc0_R[((1, 1, g), 0, 0)])
                                    cons_state.advance()
                                    kb_base = kb_base + cutlass.Int32(1)
                            else:
                                # Non-uniform SB (BN=160, BN=192) chunked SPLIT_N with FORMER_CASES (ZERO SEL, ZERO C7514, ZERO UNWAITED!)
                                n_full_sn = (kb_total // cutlass.Int32(K_CHUNK_SN)) * cutlass.Int32(K_CHUNK_SN)
                                nf_clamped = num_former if num_former < cutlass.Int32(num_groups) else cutlass.Int32(num_groups)
                                for fc in cutlass.range_constexpr(len(FORMER_CASES)):
                                    if nf_clamped == cutlass.Int32(FORMER_CASES[fc]):
                                        kb_base = cutlass.Int32(0)
                                        while kb_base < n_full_sn:
                                            p_sc00 = cutlass.Float32(0.0)
                                            p_sc10 = cutlass.Float32(0.0)
                                            p_sc01 = cutlass.Float32(0.0)
                                            p_sc11 = cutlass.Float32(0.0)
                                            for c in cutlass.range_constexpr(K_CHUNK_SN):
                                                cur_kb = kb_base + cutlass.Int32(c)
                                                pipe.consumer_wait(cons_state)
                                                st = cute.arch.make_warp_uniform(cons_state.index)
                                                # Left WGMMA immediately after consumer_wait!
                                                warpgroup.fence()
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                                    cute.gemm(tiled_mma, acc0, tCrA0[(None, None, k_sub, st)], tCrB0[(None, None, k_sub, st)], acc0)
                                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                                warpgroup.commit_group()
                                                # Release prev stage BEFORE loading current stage's scales -> ZERO UNWAITED!
                                                if cutlass.const_expr(c > 0):
                                                    warpgroup.wait_group(1)
                                                    pipe.consumer_release(release_state)
                                                    release_state.advance()
                                                    for g in cutlass.range_constexpr(num_groups_h):
                                                        s0 = p_sc00 if cutlass.const_expr((num_groups_h + g) < FORMER_CASES[fc]) else p_sc01
                                                        s1 = p_sc10 if cutlass.const_expr((num_groups_h + g) < FORMER_CASES[fc]) else p_sc11
                                                        final_acc0_R[((0, 0, g), 0, 0)] = f32_fma_rn(s0, acc1[((0, 0, g), 0, 0)], final_acc0_R[((0, 0, g), 0, 0)])
                                                        final_acc0_R[((1, 0, g), 0, 0)] = f32_fma_rn(s0, acc1[((1, 0, g), 0, 0)], final_acc0_R[((1, 0, g), 0, 0)])
                                                        final_acc0_R[((0, 1, g), 0, 0)] = f32_fma_rn(s1, acc1[((0, 1, g), 0, 0)], final_acc0_R[((0, 1, g), 0, 0)])
                                                        final_acc0_R[((1, 1, g), 0, 0)] = f32_fma_rn(s1, acc1[((1, 1, g), 0, 0)], final_acc0_R[((1, 1, g), 0, 0)])
                                                sb0 = sSFB[cur_kb]
                                                sb1 = sSFB[cutlass.Int32(MAX_KB) + cur_kb]
                                                sa0_0 = sSFA[(r0_local, 0, st)]
                                                sa1_0 = sSFA[(r1_local, 0, st)]
                                                sc00 = f32_mul_rn(sa0_0, sb0)
                                                sc10 = f32_mul_rn(sa1_0, sb0)
                                                sc01 = f32_mul_rn(sa0_0, sb1)
                                                sc11 = f32_mul_rn(sa1_0, sb1)
                                                # Right WGMMA
                                                warpgroup.fence()
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                                for k_sub in cutlass.range_constexpr(num_k_sub):
                                                    cute.gemm(tiled_mma, acc1, tCrA0[(None, None, k_sub, st)], tCrB1[(None, None, k_sub, st)], acc1)
                                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                                warpgroup.commit_group()
                                                fence_proxy_async_cta()
                                                sync_warp()
                                                warpgroup.wait_group(1)
                                                for g in cutlass.range_constexpr(num_groups_h):
                                                    s0 = sc00 if cutlass.const_expr(g < FORMER_CASES[fc]) else sc01
                                                    s1 = sc10 if cutlass.const_expr(g < FORMER_CASES[fc]) else sc11
                                                    final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(s0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                    final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(s0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                    final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(s1, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                    final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(s1, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                                p_sc00 = sc00
                                                p_sc10 = sc10
                                                p_sc01 = sc01
                                                p_sc11 = sc11
                                                cons_state.advance()
                                            warpgroup.wait_group(0)
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                            for g in cutlass.range_constexpr(num_groups_h):
                                                s0 = p_sc00 if cutlass.const_expr((num_groups_h + g) < FORMER_CASES[fc]) else p_sc01
                                                s1 = p_sc10 if cutlass.const_expr((num_groups_h + g) < FORMER_CASES[fc]) else p_sc11
                                                final_acc0_R[((0, 0, g), 0, 0)] = f32_fma_rn(s0, acc1[((0, 0, g), 0, 0)], final_acc0_R[((0, 0, g), 0, 0)])
                                                final_acc0_R[((1, 0, g), 0, 0)] = f32_fma_rn(s0, acc1[((1, 0, g), 0, 0)], final_acc0_R[((1, 0, g), 0, 0)])
                                                final_acc0_R[((0, 1, g), 0, 0)] = f32_fma_rn(s1, acc1[((0, 1, g), 0, 0)], final_acc0_R[((0, 1, g), 0, 0)])
                                                final_acc0_R[((1, 1, g), 0, 0)] = f32_fma_rn(s1, acc1[((1, 1, g), 0, 0)], final_acc0_R[((1, 1, g), 0, 0)])
                                            kb_base = kb_base + cutlass.Int32(K_CHUNK_SN)
                                        while kb_base < kb_total:
                                            pipe.consumer_wait(cons_state)
                                            st = cute.arch.make_warp_uniform(cons_state.index)
                                            warpgroup.fence()
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                                cute.gemm(tiled_mma, acc0, tCrA0[(None, None, k_sub, st)], tCrB0[(None, None, k_sub, st)], acc0)
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                            warpgroup.commit_group()
                                            sb0 = sSFB[kb_base]
                                            sb1 = sSFB[cutlass.Int32(MAX_KB) + kb_base]
                                            sa0_0 = sSFA[(r0_local, 0, st)]
                                            sa1_0 = sSFA[(r1_local, 0, st)]
                                            sc00 = f32_mul_rn(sa0_0, sb0)
                                            sc10 = f32_mul_rn(sa1_0, sb0)
                                            sc01 = f32_mul_rn(sa0_0, sb1)
                                            sc11 = f32_mul_rn(sa1_0, sb1)
                                            warpgroup.fence()
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                                cute.gemm(tiled_mma, acc1, tCrA0[(None, None, k_sub, st)], tCrB1[(None, None, k_sub, st)], acc1)
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                            warpgroup.commit_group()
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            warpgroup.wait_group(1)
                                            for g in cutlass.range_constexpr(num_groups_h):
                                                s0 = sc00 if cutlass.const_expr(g < FORMER_CASES[fc]) else sc01
                                                s1 = sc10 if cutlass.const_expr(g < FORMER_CASES[fc]) else sc11
                                                final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(s0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(s0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(s1, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(s1, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                            warpgroup.wait_group(0)
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                            for g in cutlass.range_constexpr(num_groups_h):
                                                s0 = sc00 if cutlass.const_expr((num_groups_h + g) < FORMER_CASES[fc]) else sc01
                                                s1 = sc10 if cutlass.const_expr((num_groups_h + g) < FORMER_CASES[fc]) else sc11
                                                final_acc0_R[((0, 0, g), 0, 0)] = f32_fma_rn(s0, acc1[((0, 0, g), 0, 0)], final_acc0_R[((0, 0, g), 0, 0)])
                                                final_acc0_R[((1, 0, g), 0, 0)] = f32_fma_rn(s0, acc1[((1, 0, g), 0, 0)], final_acc0_R[((1, 0, g), 0, 0)])
                                                final_acc0_R[((0, 1, g), 0, 0)] = f32_fma_rn(s1, acc1[((0, 1, g), 0, 0)], final_acc0_R[((0, 1, g), 0, 0)])
                                                final_acc0_R[((1, 1, g), 0, 0)] = f32_fma_rn(s1, acc1[((1, 1, g), 0, 0)], final_acc0_R[((1, 1, g), 0, 0)])
                                            cons_state.advance()
                                            kb_base = kb_base + cutlass.Int32(1)
                        else:
                            # 1-set DeepGEMM v2 mainloop (supports M_WAVES=1 or 2, BN up to 192 with ZERO spills!)
                            UNROLL_K = 2 if (M_WAVES == 2) else (4 if (BN in (80, 160)) else 8)
                            FORMER_CASES = (16, 12, 8, 4) if (BN == 160) else ((16, 8) if (BN == 192) else ((10, 8, 6, 4, 2) if (BN == 80) else (0,)))
                            if cutlass.const_expr(UNIFORM_SB):
                                for kb in cutlass.range(kb_total, unroll=UNROLL_K):
                                    sb0 = sSFB[kb] if cutlass.const_expr(USE_SMEM_SFB) else (SB[sb_row0 + kb] if sb_idx0 < sb_rows_total else cutlass.Float32(0.0))
                                    pipe.consumer_wait(cons_state)
                                    st = cute.arch.make_warp_uniform(cons_state.index)

                                    sa0_0 = sSFA[(r0_local, 0, st)]
                                    sa1_0 = sSFA[(r1_local, 0, st)]
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(
                                            tiled_mma, acc0,
                                            tCrA0[(None, None, k_sub, st)],
                                            tCrB[(None, None, k_sub, st)],
                                            acc0,
                                        )
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    if cutlass.const_expr(M_WAVES == 1):
                                        fence_proxy_async_cta()
                                        sync_warp()
                                    sc00 = f32_mul_rn(sa0_0, sb0)
                                    sc10 = f32_mul_rn(sa1_0, sb0)
                                    warpgroup.wait_group(0)
                                    if cutlass.const_expr(M_WAVES == 1):
                                        pipe.consumer_release(cons_state)
                                    for g in cutlass.range_constexpr(num_groups):
                                        final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(sc00, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                        final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(sc00, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                        final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(sc10, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                        final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(sc10, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])

                                    if cutlass.const_expr(M_WAVES == 2):
                                        sa0_1 = sSFA[(r0_local + cutlass.Int32(128), 0, st)]
                                        sa1_1 = sSFA[(r1_local + cutlass.Int32(128), 0, st)]
                                        warpgroup.fence()
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                        for k_sub in cutlass.range_constexpr(num_k_sub):
                                            cute.gemm(
                                                tiled_mma, acc0,
                                                tCrA1[(None, None, k_sub, st)],
                                                tCrB[(None, None, k_sub, st)],
                                                acc0,
                                            )
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                        warpgroup.commit_group()
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        sc00_1 = f32_mul_rn(sa0_1, sb0)
                                        sc10_1 = f32_mul_rn(sa1_1, sb0)
                                        warpgroup.wait_group(0)
                                        pipe.consumer_release(cons_state)
                                        for g in cutlass.range_constexpr(num_groups):
                                            final_acc1[((0, 0, g), 0, 0)] = f32_fma_rn(sc00_1, acc0[((0, 0, g), 0, 0)], final_acc1[((0, 0, g), 0, 0)])
                                            final_acc1[((1, 0, g), 0, 0)] = f32_fma_rn(sc00_1, acc0[((1, 0, g), 0, 0)], final_acc1[((1, 0, g), 0, 0)])
                                            final_acc1[((0, 1, g), 0, 0)] = f32_fma_rn(sc10_1, acc0[((0, 1, g), 0, 0)], final_acc1[((0, 1, g), 0, 0)])
                                            final_acc1[((1, 1, g), 0, 0)] = f32_fma_rn(sc10_1, acc0[((1, 1, g), 0, 0)], final_acc1[((1, 1, g), 0, 0)])

                                    cons_state.advance()
                            else:
                                nf_clamped = num_former if num_former < cutlass.Int32(num_groups) else cutlass.Int32(num_groups)
                                for fc in cutlass.range_constexpr(len(FORMER_CASES)):
                                    if nf_clamped == cutlass.Int32(FORMER_CASES[fc]):
                                        for kb in cutlass.range(kb_total, unroll=UNROLL_K):
                                            sb0 = sSFB[kb] if cutlass.const_expr(USE_SMEM_SFB) else (SB[sb_row0 + kb] if sb_idx0 < sb_rows_total else cutlass.Float32(0.0))
                                            sb1 = (
                                                (sSFB[cutlass.Int32(MAX_KB) + kb] if cutlass.const_expr(USE_SMEM_SFB) else (SB[sb_row1 + kb] if sb_idx1 < sb_rows_total else cutlass.Float32(0.0)))
                                                if cutlass.const_expr(FORMER_CASES[fc] < num_groups)
                                                else sb0
                                            )
                                            pipe.consumer_wait(cons_state)
                                            st = cute.arch.make_warp_uniform(cons_state.index)

                                            sa0_0 = sSFA[(r0_local, 0, st)]
                                            sa1_0 = sSFA[(r1_local, 0, st)]
                                            warpgroup.fence()
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                                cute.gemm(
                                                    tiled_mma, acc0,
                                                    tCrA0[(None, None, k_sub, st)],
                                                    tCrB[(None, None, k_sub, st)],
                                                    acc0,
                                                )
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                            warpgroup.commit_group()
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            sc00 = f32_mul_rn(sa0_0, sb0)
                                            sc10 = f32_mul_rn(sa1_0, sb0)
                                            sc01 = f32_mul_rn(sa0_0, sb1) if cutlass.const_expr(FORMER_CASES[fc] < num_groups) else sc00
                                            sc11 = f32_mul_rn(sa1_0, sb1) if cutlass.const_expr(FORMER_CASES[fc] < num_groups) else sc10
                                            warpgroup.wait_group(0)
                                            pipe.consumer_release(cons_state)
                                            for g in cutlass.range_constexpr(num_groups):
                                                s0 = sc00 if cutlass.const_expr(g < FORMER_CASES[fc]) else sc01
                                                s1 = sc10 if cutlass.const_expr(g < FORMER_CASES[fc]) else sc11
                                                final_acc0[((0, 0, g), 0, 0)] = f32_fma_rn(s0, acc0[((0, 0, g), 0, 0)], final_acc0[((0, 0, g), 0, 0)])
                                                final_acc0[((1, 0, g), 0, 0)] = f32_fma_rn(s0, acc0[((1, 0, g), 0, 0)], final_acc0[((1, 0, g), 0, 0)])
                                                final_acc0[((0, 1, g), 0, 0)] = f32_fma_rn(s1, acc0[((0, 1, g), 0, 0)], final_acc0[((0, 1, g), 0, 0)])
                                                final_acc0[((1, 1, g), 0, 0)] = f32_fma_rn(s1, acc0[((1, 1, g), 0, 0)], final_acc0[((1, 1, g), 0, 0)])
                                            cons_state.advance()

                        # Epilogue: deferred TMA store (FULL_SD writes ALL waves + subtiles with 1 single wait!)
                        if tm < tiles_m_raw and tn < tiles_n_raw:
                            if cutlass.const_expr(FULL_SD):
                                if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                                epi_bar.arrive_and_wait()
                                for mw in cutlass.range_constexpr(M_WAVES):
                                    cur_facc_L = final_acc0 if cutlass.const_expr(mw == 0) else final_acc1
                                    cur_facc_R = final_acc0_R if cutlass.const_expr(mw == 0) else final_acc1_R
                                    for sub in cutlass.range_constexpr(EPI_SUBTILES):
                                        for g_loc in cutlass.range_constexpr(EPI_GROUPS_PER_SUB):
                                            g_abs = sub * EPI_GROUPS_PER_SUB + g_loc
                                            if cutlass.const_expr(SPLIT_N and g_abs >= (MMA_BN // 8)):
                                                g_src = g_abs - (MMA_BN // 8)
                                                rD_bf16[((0, 0, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc_R[((0, 0, g_src), 0, 0)])
                                                rD_bf16[((1, 0, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc_R[((1, 0, g_src), 0, 0)])
                                                rD_bf16[((0, 1, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc_R[((0, 1, g_src), 0, 0)])
                                                rD_bf16[((1, 1, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc_R[((1, 1, g_src), 0, 0)])
                                            else:
                                                rD_bf16[((0, 0, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc_L[((0, 0, g_abs), 0, 0)])
                                                rD_bf16[((1, 0, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc_L[((1, 0, g_abs), 0, 0)])
                                                rD_bf16[((0, 1, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc_L[((0, 1, g_abs), 0, 0)])
                                                rD_bf16[((1, 1, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc_L[((1, 1, g_abs), 0, 0)])
                                        cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD_all[(None, None, None, mw * EPI_SUBTILES + sub)])
                                cute.arch.fence_view_async_shared()
                                epi_bar.arrive_and_wait()
                                if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                    for mw in cutlass.range_constexpr(M_WAVES):
                                        for sub in cutlass.range_constexpr(EPI_SUBTILES):
                                            cute.copy(
                                                tma_d,
                                                tDsD[(None, mw * EPI_SUBTILES + sub)],
                                                tDgD[(None, tm * cutlass.Int32(M_WAVES) + cutlass.Int32(mw), tn * cutlass.Int32(EPI_SUBTILES) + cutlass.Int32(sub))],
                                            )
                                    cute.arch.cp_async_bulk_commit_group()
                            else:
                                for mw in cutlass.range_constexpr(M_WAVES):
                                    cur_facc = final_acc0 if cutlass.const_expr(mw == 0) else final_acc1
                                    for sub in cutlass.range_constexpr(EPI_SUBTILES):
                                        if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                                        epi_bar.arrive_and_wait()
                                        for g_loc in cutlass.range_constexpr(EPI_GROUPS_PER_SUB):
                                            g_abs = sub * EPI_GROUPS_PER_SUB + g_loc
                                            rD_bf16[((0, 0, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((0, 0, g_abs), 0, 0)])
                                            rD_bf16[((1, 0, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((1, 0, g_abs), 0, 0)])
                                            rD_bf16[((0, 1, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((0, 1, g_abs), 0, 0)])
                                            rD_bf16[((1, 1, g_loc), 0, 0)] = cutlass.BFloat16(cur_facc[((1, 1, g_abs), 0, 0)])
                                        cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD_all[(None, None, None, 0)])
                                        cute.arch.fence_view_async_shared()
                                        epi_bar.arrive_and_wait()
                                        if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                                            cute.copy(
                                                tma_d,
                                                tDsD[(None, 0)],
                                                tDgD[(None, tm * cutlass.Int32(M_WAVES) + cutlass.Int32(mw), tn * cutlass.Int32(EPI_SUBTILES) + cutlass.Int32(sub))],
                                            )
                                            cute.arch.cp_async_bulk_commit_group()

                        cid = cid + num_launch_clusters

                    if warp_idx == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    epi_bar.arrive_and_wait()
                if cutlass.const_expr(CLUSTER_SIZE > 1):
                    cute.arch.cluster_arrive_relaxed()
                    cute.arch.cluster_wait()

        return BsGemmSm90()

    # =========================================================================
    # Family 2: smallm_gemm_sm90 (Swap-AB + In-Cluster Split-K with DSMEM st.async)
    #   - 1-WG (NUM_MATH_WGS=1, BLOCK_W=64, BLOCK_T in {16,32,64}, C in {1..4})
    #   - 2-WG token-halves (BLOCK_W=64, BLOCK_T=128 -> 64/WG, C in {1..8})
    #   - 2-WG weight-halves (WEIGHT_HALVES=True, BLOCK_W=128, WG_T=BLOCK_T, C in {2..8})
    #   - SMEM-staged SW & SX overlapped with K-block 0 WGMMA (ZERO LDG in mainloop!)
    # =========================================================================

    def make_smallm_swapab_splitk_sm90(
        BLOCK_T: int = 16,
        NUM_MATH_WGS: int = 1,
        CLUSTER_C: int = 1,
        WITH_CLUSTER_ATTR: bool = False,
        NUM_STAGES: int = 6,
        STATIC_K: Optional[int] = None,
        USE_PDL: bool = True,
        WEIGHT_HALVES: bool = False,
        ONE_CTA_PER_SM: bool = False,
    ):
        assert not (WEIGHT_HALVES and NUM_MATH_WGS != 2)
        BLOCK_W = 128 if WEIGHT_HALVES else 64
        BK = 128
        WG_T = BLOCK_T if WEIGHT_HALVES else (BLOCK_T // NUM_MATH_WGS)
        assert WG_T in (16, 24, 32, 48, 64, 128)
        assert CLUSTER_C >= 1 and CLUSTER_C <= NUM_MATH_WGS * 4
        TWO_SETS = WG_T <= 64  # exact fso_dense_splitk2.cuh line 153 (128-wide uses 1 set to avoid spills!)
        NUM_MATH_WARPS = NUM_MATH_WGS * 4
        NUM_MATH_THREADS = NUM_MATH_WARPS * 32
        NUM_THREADS = NUM_MATH_THREADS + 32  # 1 producer warp (160 for 1-WG, 288 for 2-WG)
        QUADS = WG_T // 8
        assert QUADS % 2 == 0
        FRAG_BYTES = QUADS * 32 * 16
        MAX_OWNED = (NUM_MATH_WARPS + 1) // 2 if CLUSTER_C > 1 else 1
        # When WEIGHT_HALVES=True with C>=4, keep sD sized to MAX_OWNED (saves 24 KB SMEM!)
        SD_STRIPS = MAX_OWNED if (WEIGHT_HALVES and CLUSTER_C >= 4) else NUM_MATH_WARPS
        MAILBOX_SLOTS = (
            max(((NUM_MATH_WARPS + s - 1) // s) * (s - 1) for s in range(2, CLUSTER_C + 1))
            if CLUSTER_C > 1
            else 1
        )
        MAILBOX_FLOATS = max(4, (MAILBOX_SLOTS * FRAG_BYTES) // 4)
        # Scale SMEM budget: fits K <= 10240 (80 k-blocks) for C==1, K <= 5120 for C==4 T=128 (40), C>=5 T=128 (16, <=232KB SMEM!)
        MAX_SLICE = 80 if CLUSTER_C == 1 else (16 if (CLUSTER_C >= 5 and BLOCK_T >= 128) else (24 if WEIGHT_HALVES else 40))
        SW_PER_THR = (MAX_SLICE + NUM_MATH_THREADS - 1) // NUM_MATH_THREADS
        SX_PER_THR = (MAX_SLICE * BLOCK_T + NUM_MATH_THREADS - 1) // NUM_MATH_THREADS
        SMEM_SW_FLOATS = MAX_SLICE
        SMEM_SX_FLOATS = MAX_SLICE * BLOCK_T
        USE_CLUSTER_LAUNCH = (CLUSTER_C > 1) or WITH_CLUSTER_ATTR

        class SmallMSwapABSplitK:
            @cute.jit
            def __call__(
                self,
                W: cute.Tensor,          # [N, K] fp8 (WGMMA A!)
                X: cute.Tensor,          # [M, K] fp8 (WGMMA B!)
                SW: cute.Tensor,         # [ceil(N/128) * K//128] fp32
                SX: cute.Tensor,         # [K//128 * m_pad] fp32
                D: cute.Tensor,          # [M, N] bf16 (TMA store output!)
                route_out: cute.Tensor,  # [4] int32
                M: cutlass.Int32,
                N: cutlass.Int32,
                K: cutlass.Int32,
                m_pad: cutlass.Int32,
                grid_x: cutlass.Int32,
                active_splits_in: cutlass.Int32,
                batch_invariant: cutlass.Int32,
                force_route: cutlass.Int32,
                pdl_enabled: cutlass.Int32,
                stream: cuda.CUstream,
            ):
                mma_grid = (2, 1, 1) if WEIGHT_HALVES else (1, NUM_MATH_WGS, 1)
                tiled_mma = hh.make_trivial_tiled_mma(
                    cutlass.Float8E4M3FN,
                    cutlass.Float8E4M3FN,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                    cutlass.Float32,
                    mma_grid,
                    (64, WG_T),
                )
                sW_layout = hh.make_smem_layout_a(
                    LayoutEnum.ROW_MAJOR, (BLOCK_W, BLOCK_T, BK), cutlass.Float8E4M3FN, NUM_STAGES
                )
                sX_layout = hh.make_smem_layout_b(
                    LayoutEnum.ROW_MAJOR, (BLOCK_W, BLOCK_T, BK), cutlass.Float8E4M3FN, NUM_STAGES
                )
                sD_layout = cute.make_layout((WG_T, 16, SD_STRIPS), stride=(16, 1, WG_T * 16))

                tma_w, gW_tma = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileG2SOp(),
                    W, cute.select(sW_layout, mode=[0, 1]), (BLOCK_W, BK), num_multicast=1,
                )
                tma_x, gX_tma = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileG2SOp(),
                    X, cute.select(sX_layout, mode=[0, 1]), (BLOCK_T, BK), num_multicast=1,
                )
                tma_d, gD_tma = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    D, cute.select(sD_layout, mode=[0, 1]), (WG_T, 16), num_multicast=1,
                )

                @cute.struct
                class SharedStorage:
                    sW: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                    sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                    sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                    mailbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, MAILBOX_FLOATS], 128]
                    sSW: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SW_FLOATS], 128]
                    sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SX_FLOATS], 128]
                    mbar_pipe: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]
                    mbar_mail: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, MAX_OWNED], 8]

                smem_bytes = SharedStorage.size_in_bytes()
                if cutlass.const_expr(ONE_CTA_PER_SM and CLUSTER_C > 1):
                    smem_bytes = max(smem_bytes, 114 * 1024)
                if cutlass.const_expr(USE_CLUSTER_LAUNCH):
                    self._kernel(
                        tma_w, gW_tma, tma_x, gX_tma, tma_d, gD_tma,
                        SW, SX, route_out,
                        M, N, K, m_pad,
                        active_splits_in, batch_invariant, force_route, pdl_enabled,
                        tiled_mma, sW_layout, sX_layout, sD_layout,
                    ).launch(
                        grid=[grid_x, 1, 1],
                        block=[NUM_THREADS, 1, 1],
                        cluster=[CLUSTER_C, 1, 1],
                        smem=smem_bytes,
                        stream=stream,
                        use_pdl=USE_PDL,
                    )
                else:
                    self._kernel(
                        tma_w, gW_tma, tma_x, gX_tma, tma_d, gD_tma,
                        SW, SX, route_out,
                        M, N, K, m_pad,
                        active_splits_in, batch_invariant, force_route, pdl_enabled,
                        tiled_mma, sW_layout, sX_layout, sD_layout,
                    ).launch(
                        grid=[grid_x, 1, 1],
                        block=[NUM_THREADS, 1, 1],
                        smem=smem_bytes,
                        stream=stream,
                        use_pdl=USE_PDL,
                    )

            @cute.kernel
            def _kernel(
                self,
                tma_w: cute.CopyAtom, gW_tma: cute.Tensor,
                tma_x: cute.CopyAtom, gX_tma: cute.Tensor,
                tma_d: cute.CopyAtom, gD_tma: cute.Tensor,
                SW: cute.Tensor,
                SX: cute.Tensor,
                route_out: cute.Tensor,
                M: cutlass.Int32,
                N: cutlass.Int32,
                K: cutlass.Int32,
                m_pad: cutlass.Int32,
                active_splits_in: cutlass.Int32,
                batch_invariant: cutlass.Int32,
                force_route: cutlass.Int32,
                pdl_enabled: cutlass.Int32,
                tiled_mma: cute.TiledMma,
                sW_layout: cute.ComposedLayout,
                sX_layout: cute.ComposedLayout,
                sD_layout: cute.Layout,
            ):
                tidx, _, _ = cute.arch.thread_idx()
                bidx, _, _ = cute.arch.block_idx()
                warp_idx = cute.arch.warp_idx()
                warp_idx = cute.arch.make_warp_uniform(warp_idx)
                lane_idx = tidx & cutlass.Int32(31)

                @cute.struct
                class SharedStorage:
                    sW: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                    sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                    sD: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sD_layout)], 1024]
                    mailbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, MAILBOX_FLOATS], 128]
                    sSW: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SW_FLOATS], 128]
                    sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, SMEM_SX_FLOATS], 128]
                    mbar_pipe: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]
                    mbar_mail: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, MAX_OWNED], 8]

                smem = SmemAllocator()
                storage = smem.allocate(SharedStorage)
                sW = storage.sW.get_tensor(sW_layout.outer, swizzle=sW_layout.inner)
                sX = storage.sX.get_tensor(sX_layout.outer, swizzle=sX_layout.inner)
                sD = storage.sD.get_tensor(sD_layout)
                sSW = storage.sSW.get_tensor(cute.make_layout(SMEM_SW_FLOATS))
                sSX = storage.sSX.get_tensor(cute.make_layout(SMEM_SX_FLOATS))
                sSX_base = smem_ptr_to_u32(storage.sSX.data_ptr())

                kb_total = cutlass.Int32(STATIC_K // BK) if cutlass.const_expr(STATIC_K is not None) else (K >> cutlass.Int32(7))
                S = cutlass.Int32(1)
                if batch_invariant == cutlass.Int32(0):
                    S = force_route if force_route >= cutlass.Int32(1) else active_splits_in
                    if S > cutlass.Int32(CLUSTER_C):
                        S = cutlass.Int32(CLUSTER_C)
                    if S > kb_total:
                        S = kb_total
                    if S < cutlass.Int32(1):
                        S = cutlass.Int32(1)

                rank = cute.arch.block_idx_in_cluster() if cutlass.const_expr(CLUSTER_C > 1) else cutlass.Int32(0)
                tile_w = bidx // cutlass.Int32(CLUSTER_C)
                row0 = tile_w * cutlass.Int32(BLOCK_W)

                if bidx == cutlass.Int32(0) and tidx == cutlass.Int32(0):
                    if route_out.shape[0] >= 4:
                        route_out[0] = S
                        route_out[1] = cutlass.Int32(CLUSTER_C)
                        route_out[2] = batch_invariant
                        route_out[3] = cutlass.Int32(BLOCK_T)

                if warp_idx == cutlass.Int32(NUM_MATH_WARPS):
                    cpasync.prefetch_descriptor(tma_w)
                    cpasync.prefetch_descriptor(tma_x)
                    cpasync.prefetch_descriptor(tma_d)

                tma_tx_bytes = BLOCK_W * BK + BLOCK_T * BK
                pipe = pipeline.PipelineTmaAsync.create(
                    barrier_storage=storage.mbar_pipe.data_ptr(),
                    num_stages=NUM_STAGES,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, NUM_MATH_THREADS),
                    tx_count=tma_tx_bytes,
                    cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                    mcast_mode_mn=(1, 1),
                    enable_multicast_signaling=True,
                    defer_sync=True,
                )

                mail_bar_base = smem_ptr_to_u32(storage.mbar_mail.data_ptr())
                mail_data_base = smem_ptr_to_u32(storage.mailbox.data_ptr())
                if cutlass.const_expr(CLUSTER_C > 1):
                    if tidx == cutlass.Int32(NUM_MATH_THREADS):
                        if S > cutlass.Int32(1) and rank < S:
                            expect_bytes = (S - cutlass.Int32(1)) * cutlass.Int32(FRAG_BYTES)
                            for j in cutlass.range_constexpr(MAX_OWNED):
                                mbar_u = mail_bar_base + cutlass.Uint32(j * 8)
                                mbar_init(mbar_u, cutlass.Int32(1))
                                if cutlass.Int32(j) * S + rank < cutlass.Int32(NUM_MATH_WARPS):
                                    mbar_arrive_expect_tx(mbar_u, expect_bytes)
                        cute.arch.fence_view_async_shared()
                        fence_mbar_init_cluster()
                else:
                    cute.arch.mbarrier_init_fence()

                cute.arch.sync_threads()
                if cutlass.const_expr(CLUSTER_C > 1):
                    cute.arch.cluster_arrive_relaxed()

                if rank >= S:
                    if cutlass.const_expr(CLUSTER_C > 1):
                        cute.arch.cluster_wait()
                else:
                    if cutlass.const_expr(USE_PDL):
                        pdl_wait_fence()

                    base_k = cutlass.Int32(0)
                    rem_k = cutlass.Int32(0)
                    if S == cutlass.Int32(CLUSTER_C):
                        base_k = kb_total // cutlass.Int32(CLUSTER_C)
                        rem_k = kb_total - base_k * cutlass.Int32(CLUSTER_C)
                    else:
                        base_k = kb_total // S
                        rem_k = kb_total - base_k * S
                    extra = cutlass.Int32(1) if rank < rem_k else cutlass.Int32(0)
                    kb_begin = rank * base_k + (rank if rank < rem_k else rem_k)
                    kb_count = base_k + extra

                    gW_tiled = cute.local_tile(gW_tma, (BLOCK_W, BK), (None, None))
                    gX_tiled = cute.local_tile(gX_tma, (BLOCK_T, BK), (None, None))
                    tWsW, tWgW = cpasync.tma_partition(
                        tma_w, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sW, 0, 2), cute.group_modes(gW_tiled, 0, 2),
                    )
                    tXsX, tXgX = cpasync.tma_partition(
                        tma_x, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sX, 0, 2), cute.group_modes(gX_tiled, 0, 2),
                    )

                    if warp_idx >= cutlass.Int32(NUM_MATH_WARPS):
                        if warp_idx == cutlass.Int32(NUM_MATH_WARPS):
                            prod_state = pipeline.make_pipeline_state(
                                pipeline.PipelineUserType.Producer, NUM_STAGES
                            )
                            tWgW_tile = tWgW[(None, tile_w, None)]
                            tXgX_tile = tXgX[(None, 0, None)]
                            for kb in cutlass.range(kb_count, unroll=4):
                                pipe.producer_acquire(prod_state)
                                mbar_ptr = pipe.producer_get_barrier(prod_state)
                                gk = kb_begin + kb
                                cute.copy(tma_w, tWgW_tile[(None, gk)], tWsW[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_x, tXgX_tile[(None, gk)], tXsX[(None, prod_state.index)], tma_bar_ptr=mbar_ptr)
                                pipe.producer_commit(prod_state)
                                prod_state.advance()
                        if cutlass.const_expr(CLUSTER_C > 1):
                            cute.arch.cluster_wait()
                    else:
                        # ---------------- MATH WARPGROUP(S) ----------------
                        wg_u = cute.arch.make_warp_uniform(warp_idx >> cutlass.Int32(2))
                        thr_mma_u = tiled_mma.get_slice(wg_u * cutlass.Int32(128))
                        tCsW = thr_mma_u.partition_A(sW)
                        tCsX = thr_mma_u.partition_B(sX)
                        tCrW = tiled_mma.make_fragment_A(tCsW)
                        tCrX = tiled_mma.make_fragment_B(tCsX)

                        acc_shape = tiled_mma.partition_shape_C((BLOCK_W, BLOCK_T))
                        acc0 = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                        acc1 = cute.make_rmem_tensor(acc_shape, cutlass.Float32) if cutlass.const_expr(TWO_SETS) else acc0
                        final_acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                        final_acc.fill(0.0)
                        r_sc = cute.make_rmem_tensor((QUADS * 2,), cutlass.Float32)

                        wg_idx = tidx >> cutlass.Int32(7)
                        w_in_wg = (tidx >> cutlass.Int32(5)) & cutlass.Int32(3)
                        tok_base = cutlass.Int32(0) if cutlass.const_expr(WEIGHT_HALVES) else (wg_idx * cutlass.Int32(WG_T))
                        tok_off = (lane_idx & cutlass.Int32(3)) * cutlass.Int32(2)
                        sw_row_base = (row0 >> cutlass.Int32(7)) * kb_total
                        num_k_sub = BK // 32

                        math_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NUM_MATH_THREADS)
                        cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)
                        release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)

                        if kb_count > cutlass.Int32(0):
                            # Register-staged global scale loads fired BEFORE consumer_wait(0) (ZERO barrier!):
                            # HBM latency flies in parallel with TMA K-block 0; SMEM write + bar.sync runs
                            # AFTER issuing K-block 0 WGMMA (100% hidden behind K-block 0 on Tensor Cores!).
                            r_sw = cute.make_rmem_tensor((SW_PER_THR,), cutlass.Float32)
                            r_sx = cute.make_rmem_tensor((SX_PER_THR,), cutlass.Float32)
                            for j in cutlass.range_constexpr(SW_PER_THR):
                                idx_sw = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                r_sw[j] = SW[sw_row_base + kb_begin + idx_sw] if idx_sw < kb_count else cutlass.Float32(0.0)
                            total_sx = kb_count * cutlass.Int32(BLOCK_T)
                            for j in cutlass.range_constexpr(SX_PER_THR):
                                idx_sx = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                k_loc = idx_sx // cutlass.Int32(BLOCK_T)
                                t_loc = idx_sx - k_loc * cutlass.Int32(BLOCK_T)
                                r_sx[j] = SX[(kb_begin + k_loc) * m_pad + t_loc] if (idx_sx < total_sx and t_loc < M) else cutlass.Float32(0.0)

                            # Issue K-block 0 WGMMA IMMEDIATELY!
                            pipe.consumer_wait(cons_state)
                            st0 = cute.arch.make_warp_uniform(cons_state.index)
                            warpgroup.fence()
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                cute.gemm(
                                    tiled_mma, acc0,
                                    tCrW[(None, None, k_sub, st0)],
                                    tCrX[(None, None, k_sub, st0)],
                                    acc0,
                                )
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                            warpgroup.commit_group()
                            cons_state.advance()

                            # Stage scales into SMEM WHILE K-block 0 WGMMA executes on Tensor Cores!
                            for j in cutlass.range_constexpr(SW_PER_THR):
                                idx_sw = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                if idx_sw < kb_count:
                                    sSW[idx_sw] = r_sw[j]
                            for j in cutlass.range_constexpr(SX_PER_THR):
                                idx_sx = tidx + cutlass.Int32(j * NUM_MATH_THREADS)
                                if idx_sx < total_sx:
                                    sSX[idx_sx] = r_sx[j]
                            math_bar.arrive_and_wait()

                            ring_wraps = kb_count > cutlass.Int32(NUM_STAGES)
                            if cutlass.const_expr(TWO_SETS):
                                # Chunk-of-8 (or 4) unrolled TWO_SETS: ZERO WGMMA across back-edge -> ZERO ptxas C7514,
                                # 7/8 (87.5%) overlapped on wo_m16/down_m16/conv_out_m117, 0 loop overhead on shared_gu_m16!
                                kb_base = cutlass.Int32(0)
                                if kb_count >= cutlass.Int32(8):
                                    for c in cutlass.range_constexpr(1, 8):
                                        acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                        acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                        pipe.consumer_wait(cons_state)
                                        st = cute.arch.make_warp_uniform(cons_state.index)
                                        warpgroup.fence()
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                        for k_sub in cutlass.range_constexpr(num_k_sub):
                                            cute.gemm(tiled_mma, acc_cur, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_cur)
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                        warpgroup.commit_group()
                                        cons_state.advance()
                                        p_sw = sSW[c - 1]
                                        sx_b = sSX_base + cutlass.Uint32(((c - 1) * BLOCK_T) * 4) + cutlass.Uint32((tok_base + tok_off) * cutlass.Int32(4))
                                        for q in cutlass.range_constexpr(QUADS):
                                            sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            r_sc[q * 2] = f32_mul_rn(p_sw, sx0)
                                            r_sc[q * 2 + 1] = f32_mul_rn(p_sw, sx1)
                                        warpgroup.wait_group(1)
                                        if ring_wraps:
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = r_sc[q * 2]
                                            s1 = r_sc[q * 2 + 1]
                                            final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc_prev[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc_prev[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc_prev[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc_prev[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    p_sw = sSW[7]
                                    sx_b = sSX_base + cutlass.Uint32((7 * BLOCK_T) * 4) + cutlass.Uint32((tok_base + tok_off) * cutlass.Int32(4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        r_sc[q * 2] = f32_mul_rn(p_sw, sx0)
                                        r_sc[q * 2 + 1] = f32_mul_rn(p_sw, sx1)
                                    warpgroup.wait_group(0)
                                    if ring_wraps:
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                        release_state.advance()
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = r_sc[q * 2]
                                        s1 = r_sc[q * 2 + 1]
                                        final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    kb_base = cutlass.Int32(8)

                                    while kb_base + cutlass.Int32(8) <= kb_count:
                                        for c in cutlass.range_constexpr(8):
                                            acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                            acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                            pipe.consumer_wait(cons_state)
                                            st = cute.arch.make_warp_uniform(cons_state.index)
                                            warpgroup.fence()
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                                cute.gemm(tiled_mma, acc_cur, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_cur)
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                            warpgroup.commit_group()
                                            cons_state.advance()
                                            if cutlass.const_expr(c > 0):
                                                p_k = kb_base + cutlass.Int32(c - 1)
                                                p_sw = sSW[p_k]
                                                sx_b = sSX_base + cutlass.Uint32((p_k * cutlass.Int32(BLOCK_T) + tok_base + tok_off) * cutlass.Int32(4))
                                                for q in cutlass.range_constexpr(QUADS):
                                                    sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                                    r_sc[q * 2] = f32_mul_rn(p_sw, sx0)
                                                    r_sc[q * 2 + 1] = f32_mul_rn(p_sw, sx1)
                                                warpgroup.wait_group(1)
                                                if ring_wraps:
                                                    fence_proxy_async_cta()
                                                    sync_warp()
                                                    pipe.consumer_release(release_state)
                                                    release_state.advance()
                                                for q in cutlass.range_constexpr(QUADS):
                                                    s0 = r_sc[q * 2]
                                                    s1 = r_sc[q * 2 + 1]
                                                    final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc_prev[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                                    final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc_prev[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                                    final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc_prev[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                                    final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc_prev[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                        p_k = kb_base + cutlass.Int32(7)
                                        p_sw = sSW[p_k]
                                        sx_b = sSX_base + cutlass.Uint32((p_k * cutlass.Int32(BLOCK_T) + tok_base + tok_off) * cutlass.Int32(4))
                                        for q in cutlass.range_constexpr(QUADS):
                                            sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            r_sc[q * 2] = f32_mul_rn(p_sw, sx0)
                                            r_sc[q * 2 + 1] = f32_mul_rn(p_sw, sx1)
                                        warpgroup.wait_group(0)
                                        if ring_wraps:
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = r_sc[q * 2]
                                            s1 = r_sc[q * 2 + 1]
                                            final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                        kb_base = kb_base + cutlass.Int32(8)

                                    if kb_base + cutlass.Int32(4) <= kb_count:
                                        for c in cutlass.range_constexpr(4):
                                            acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                            acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                            pipe.consumer_wait(cons_state)
                                            st = cute.arch.make_warp_uniform(cons_state.index)
                                            warpgroup.fence()
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                            for k_sub in cutlass.range_constexpr(num_k_sub):
                                                cute.gemm(tiled_mma, acc_cur, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_cur)
                                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                            warpgroup.commit_group()
                                            cons_state.advance()
                                            if cutlass.const_expr(c > 0):
                                                p_k = kb_base + cutlass.Int32(c - 1)
                                                p_sw = sSW[p_k]
                                                sx_b = sSX_base + cutlass.Uint32((p_k * cutlass.Int32(BLOCK_T) + tok_base + tok_off) * cutlass.Int32(4))
                                                for q in cutlass.range_constexpr(QUADS):
                                                    sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                                    r_sc[q * 2] = f32_mul_rn(p_sw, sx0)
                                                    r_sc[q * 2 + 1] = f32_mul_rn(p_sw, sx1)
                                                warpgroup.wait_group(1)
                                                if ring_wraps:
                                                    fence_proxy_async_cta()
                                                    sync_warp()
                                                    pipe.consumer_release(release_state)
                                                    release_state.advance()
                                                for q in cutlass.range_constexpr(QUADS):
                                                    s0 = r_sc[q * 2]
                                                    s1 = r_sc[q * 2 + 1]
                                                    final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc_prev[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                                    final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc_prev[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                                    final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc_prev[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                                    final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc_prev[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                        p_k = kb_base + cutlass.Int32(3)
                                        p_sw = sSW[p_k]
                                        sx_b = sSX_base + cutlass.Uint32((p_k * cutlass.Int32(BLOCK_T) + tok_base + tok_off) * cutlass.Int32(4))
                                        for q in cutlass.range_constexpr(QUADS):
                                            sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            r_sc[q * 2] = f32_mul_rn(p_sw, sx0)
                                            r_sc[q * 2 + 1] = f32_mul_rn(p_sw, sx1)
                                        warpgroup.wait_group(0)
                                        if ring_wraps:
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = r_sc[q * 2]
                                            s1 = r_sc[q * 2 + 1]
                                            final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                        kb_base = kb_base + cutlass.Int32(4)
                                elif kb_count >= cutlass.Int32(4):
                                    for c in cutlass.range_constexpr(1, 4):
                                        acc_cur = acc0 if cutlass.const_expr(c % 2 == 0) else acc1
                                        acc_prev = acc1 if cutlass.const_expr(c % 2 == 0) else acc0
                                        pipe.consumer_wait(cons_state)
                                        st = cute.arch.make_warp_uniform(cons_state.index)
                                        warpgroup.fence()
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                        for k_sub in cutlass.range_constexpr(num_k_sub):
                                            cute.gemm(tiled_mma, acc_cur, tCrW[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_cur)
                                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                        warpgroup.commit_group()
                                        cons_state.advance()
                                        p_sw = sSW[c - 1]
                                        sx_b = sSX_base + cutlass.Uint32(((c - 1) * BLOCK_T) * 4) + cutlass.Uint32((tok_base + tok_off) * cutlass.Int32(4))
                                        for q in cutlass.range_constexpr(QUADS):
                                            sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                            r_sc[q * 2] = f32_mul_rn(p_sw, sx0)
                                            r_sc[q * 2 + 1] = f32_mul_rn(p_sw, sx1)
                                        warpgroup.wait_group(1)
                                        if ring_wraps:
                                            fence_proxy_async_cta()
                                            sync_warp()
                                            pipe.consumer_release(release_state)
                                            release_state.advance()
                                        for q in cutlass.range_constexpr(QUADS):
                                            s0 = r_sc[q * 2]
                                            s1 = r_sc[q * 2 + 1]
                                            final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc_prev[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                            final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc_prev[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                            final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc_prev[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                            final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc_prev[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    p_sw = sSW[3]
                                    sx_b = sSX_base + cutlass.Uint32((3 * BLOCK_T) * 4) + cutlass.Uint32((tok_base + tok_off) * cutlass.Int32(4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        r_sc[q * 2] = f32_mul_rn(p_sw, sx0)
                                        r_sc[q * 2 + 1] = f32_mul_rn(p_sw, sx1)
                                    warpgroup.wait_group(0)
                                    if ring_wraps:
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                        release_state.advance()
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = r_sc[q * 2]
                                        s1 = r_sc[q * 2 + 1]
                                        final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc1[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc1[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc1[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc1[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    kb_base = cutlass.Int32(4)
                                else:
                                    # kb_count in {1, 2, 3}: drain kb = 0
                                    p_sw = sSW[0]
                                    sx_b = sSX_base + cutlass.Uint32((tok_base + tok_off) * cutlass.Int32(4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        r_sc[q * 2] = f32_mul_rn(p_sw, sx0)
                                        r_sc[q * 2 + 1] = f32_mul_rn(p_sw, sx1)
                                    warpgroup.wait_group(0)
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = r_sc[q * 2]
                                        s1 = r_sc[q * 2 + 1]
                                        final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    kb_base = cutlass.Int32(1)

                                # Remainder blocks (0..3 iters)
                                while kb_base < kb_count:
                                    pipe.consumer_wait(cons_state)
                                    st = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(
                                            tiled_mma, acc0,
                                            tCrW[(None, None, k_sub, st)],
                                            tCrX[(None, None, k_sub, st)],
                                            acc0,
                                        )
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    cons_state.advance()
                                    p_sw = sSW[kb_base]
                                    sx_b = sSX_base + cutlass.Uint32((kb_base * cutlass.Int32(BLOCK_T) + tok_base + tok_off) * cutlass.Int32(4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        r_sc[q * 2] = f32_mul_rn(p_sw, sx0)
                                        r_sc[q * 2 + 1] = f32_mul_rn(p_sw, sx1)
                                    warpgroup.wait_group(0)
                                    if ring_wraps:
                                        fence_proxy_async_cta()
                                        sync_warp()
                                        pipe.consumer_release(release_state)
                                        release_state.advance()
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = r_sc[q * 2]
                                        s1 = r_sc[q * 2 + 1]
                                        final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    kb_base = kb_base + cutlass.Int32(1)
                            else:
                                # 1-set mainloop for WG_T=128 weight-halves (ZERO spills, preloaded scales!)
                                p_sw0 = sSW[0]
                                sx_b0 = sSX_base + cutlass.Uint32((tok_base + tok_off) * cutlass.Int32(4))
                                for q in cutlass.range_constexpr(QUADS):
                                    sx0, sx1 = lds_v2_f32(sx_b0 + cutlass.Uint32(q * 32))
                                    r_sc[q * 2] = f32_mul_rn(p_sw0, sx0)
                                    r_sc[q * 2 + 1] = f32_mul_rn(p_sw0, sx1)
                                warpgroup.wait_group(0)
                                if ring_wraps:
                                    pipe.consumer_release(release_state)
                                    release_state.advance()
                                for q in cutlass.range_constexpr(QUADS):
                                    s0 = r_sc[q * 2]
                                    s1 = r_sc[q * 2 + 1]
                                    final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                    final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                    final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                    final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                kb = cutlass.Int32(1)
                                while kb < kb_count:
                                    pipe.consumer_wait(cons_state)
                                    st = cute.arch.make_warp_uniform(cons_state.index)
                                    warpgroup.fence()
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                    for k_sub in cutlass.range_constexpr(num_k_sub):
                                        cute.gemm(
                                            tiled_mma, acc0,
                                            tCrW[(None, None, k_sub, st)],
                                            tCrX[(None, None, k_sub, st)],
                                            acc0,
                                        )
                                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                                    warpgroup.commit_group()
                                    p_sw = sSW[kb]
                                    sx_b = sSX_base + cutlass.Uint32((kb * cutlass.Int32(BLOCK_T) + tok_base + tok_off) * cutlass.Int32(4))
                                    for q in cutlass.range_constexpr(QUADS):
                                        sx0, sx1 = lds_v2_f32(sx_b + cutlass.Uint32(q * 32))
                                        r_sc[q * 2] = f32_mul_rn(p_sw, sx0)
                                        r_sc[q * 2 + 1] = f32_mul_rn(p_sw, sx1)
                                    warpgroup.wait_group(0)
                                    if ring_wraps:
                                        pipe.consumer_release(cons_state)
                                    cons_state.advance()
                                    for q in cutlass.range_constexpr(QUADS):
                                        s0 = r_sc[q * 2]
                                        s1 = r_sc[q * 2 + 1]
                                        final_acc[((0, 0, q), 0, 0)] = f32_fma_rn(s0, acc0[((0, 0, q), 0, 0)], final_acc[((0, 0, q), 0, 0)])
                                        final_acc[((1, 0, q), 0, 0)] = f32_fma_rn(s1, acc0[((1, 0, q), 0, 0)], final_acc[((1, 0, q), 0, 0)])
                                        final_acc[((0, 1, q), 0, 0)] = f32_fma_rn(s0, acc0[((0, 1, q), 0, 0)], final_acc[((0, 1, q), 0, 0)])
                                        final_acc[((1, 1, q), 0, 0)] = f32_fma_rn(s1, acc0[((1, 1, q), 0, 0)], final_acc[((1, 1, q), 0, 0)])
                                    kb = kb + cutlass.Int32(1)

                        # ---------------- DSMEM SPLIT-K REDUCTION (when S > 1) ----------------
                        owner = cutlass.Int32(0)
                        local_slab = cutlass.Int32(0)
                        if S == cutlass.Int32(CLUSTER_C):
                            owner = warp_idx % cutlass.Int32(CLUSTER_C)
                            local_slab = warp_idx // cutlass.Int32(CLUSTER_C)
                        else:
                            owner = warp_idx % S
                            local_slab = warp_idx // S
                        is_owner = (S == cutlass.Int32(1)) or (rank == owner)

                        if cutlass.const_expr(CLUSTER_C > 1):
                            cute.arch.cluster_wait()
                            if S > cutlass.Int32(1):
                                if rank != owner:
                                    peer_slot = rank if rank < owner else (rank - cutlass.Int32(1))
                                    slot_idx = local_slab * (S - cutlass.Int32(1)) + peer_slot
                                    slot_off = cutlass.Uint32(slot_idx * cutlass.Int32(FRAG_BYTES))
                                    rem_mbar = mapa_cluster_u32(
                                        mail_bar_base + cutlass.Uint32(local_slab * cutlass.Int32(8)),
                                        cutlass.Uint32(owner),
                                    )
                                    rem_slot = mapa_cluster_u32(mail_data_base + slot_off, cutlass.Uint32(owner))
                                    for q in cutlass.range_constexpr(QUADS):
                                        vec_off = cutlass.Uint32((q * 32) * 16) + cutlass.Uint32(lane_idx * cutlass.Int32(16))
                                        st_async_dsmem_v4_f32(
                                            rem_slot + vec_off,
                                            final_acc[((0, 0, q), 0, 0)],
                                            final_acc[((1, 0, q), 0, 0)],
                                            final_acc[((0, 1, q), 0, 0)],
                                            final_acc[((1, 1, q), 0, 0)],
                                            rem_mbar,
                                        )
                                else:
                                    mbar_u = mail_bar_base + cutlass.Uint32(local_slab * cutlass.Int32(8))
                                    mbar_wait(mbar_u, cutlass.Int32(0))
                                    slab_mail_base = mail_data_base + cutlass.Uint32(local_slab * (S - cutlass.Int32(1)) * cutlass.Int32(FRAG_BYTES))
                                    for q in cutlass.range_constexpr(QUADS):
                                        s00 = f32_neg_zero()
                                        s10 = f32_neg_zero()
                                        s01 = f32_neg_zero()
                                        s11 = f32_neg_zero()
                                        vec_off = cutlass.Uint32((q * 32) * 16) + cutlass.Uint32(lane_idx * cutlass.Int32(16))
                                        # Branchless rank-order sum: lower ranks -> self -> higher ranks (exact fso_dense_splitk2.cuh)
                                        r_lo = cutlass.Int32(0)
                                        while r_lo < rank:
                                            addr = slab_mail_base + cutlass.Uint32(r_lo * cutlass.Int32(FRAG_BYTES)) + vec_off
                                            v00, v10, v01, v11 = lds_v4_f32(addr)
                                            s00 = f32_add_rn(s00, v00)
                                            s10 = f32_add_rn(s10, v10)
                                            s01 = f32_add_rn(s01, v01)
                                            s11 = f32_add_rn(s11, v11)
                                            r_lo = r_lo + cutlass.Int32(1)
                                        s00 = f32_add_rn(s00, final_acc[((0, 0, q), 0, 0)])
                                        s10 = f32_add_rn(s10, final_acc[((1, 0, q), 0, 0)])
                                        s01 = f32_add_rn(s01, final_acc[((0, 1, q), 0, 0)])
                                        s11 = f32_add_rn(s11, final_acc[((1, 1, q), 0, 0)])
                                        r_hi = rank
                                        s_m1 = S - cutlass.Int32(1)
                                        while r_hi < s_m1:
                                            addr = slab_mail_base + cutlass.Uint32(r_hi * cutlass.Int32(FRAG_BYTES)) + vec_off
                                            v00, v10, v01, v11 = lds_v4_f32(addr)
                                            s00 = f32_add_rn(s00, v00)
                                            s10 = f32_add_rn(s10, v10)
                                            s01 = f32_add_rn(s01, v01)
                                            s11 = f32_add_rn(s11, v11)
                                            r_hi = r_hi + cutlass.Int32(1)
                                        final_acc[((0, 0, q), 0, 0)] = s00
                                        final_acc[((1, 0, q), 0, 0)] = s10
                                        final_acc[((0, 1, q), 0, 0)] = s01
                                        final_acc[((1, 1, q), 0, 0)] = s11

                        # ---------------- OWNER STORES BF16 OUTPUT D[token, weight_row] via STSM_T + TMA ----------------
                        if is_owner:
                            gD_tiled = cute.local_tile(gD_tma, (WG_T, 16), (None, None))
                            tDsD, tDgD = cpasync.tma_partition(
                                tma_d, cutlass.Int32(0), cute.make_layout(1),
                                cute.group_modes(sD, 0, 2), cute.group_modes(gD_tiled, 0, 2),
                            )
                            sD_base = smem_ptr_to_u32(storage.sD.data_ptr())
                            strip_base = sD_base + cutlass.Uint32(local_slab * cutlass.Int32(WG_T * 16 * 2))
                            tid_off = cutlass.Int32(0)
                            if lane_idx < cutlass.Int32(8):
                                tid_off = lane_idx * cutlass.Int32(16)
                            elif lane_idx < cutlass.Int32(16):
                                tid_off = (lane_idx - cutlass.Int32(8)) * cutlass.Int32(16) + cutlass.Int32(8)
                            elif lane_idx < cutlass.Int32(24):
                                tid_off = (lane_idx - cutlass.Int32(8)) * cutlass.Int32(16)
                            else:
                                tid_off = (lane_idx - cutlass.Int32(16)) * cutlass.Int32(16) + cutlass.Int32(8)
                            lane_bytes = cutlass.Uint32(tid_off * cutlass.Int32(2))
                            for i in cutlass.range_constexpr(QUADS // 2):
                                q0 = i * 2
                                q1 = q0 + 1
                                r0 = cvt_f32x2_to_bf16x2(final_acc[((0, 0, q0), 0, 0)], final_acc[((1, 0, q0), 0, 0)])
                                r1 = cvt_f32x2_to_bf16x2(final_acc[((0, 1, q0), 0, 0)], final_acc[((1, 1, q0), 0, 0)])
                                r2 = cvt_f32x2_to_bf16x2(final_acc[((0, 0, q1), 0, 0)], final_acc[((1, 0, q1), 0, 0)])
                                r3 = cvt_f32x2_to_bf16x2(final_acc[((0, 1, q1), 0, 0)], final_acc[((1, 1, q1), 0, 0)])
                                stmatrix_x4_trans_b16(
                                    strip_base + cutlass.Uint32(i * 16 * 16 * 2) + lane_bytes,
                                    r0, r1, r2, r3,
                                )
                            cute.arch.fence_view_async_shared()
                            sync_warp()
                            if lane_idx == cutlass.Int32(0):
                                d_row_tile = cutlass.Int32(0) if cutlass.const_expr(WEIGHT_HALVES) else wg_idx
                                d_col_tile = (
                                    tile_w * cutlass.Int32(8) + warp_idx
                                    if cutlass.const_expr(WEIGHT_HALVES)
                                    else (tile_w * cutlass.Int32(4) + w_in_wg)
                                )
                                cute.copy(tma_d, tDsD[(None, local_slab)], tDgD[(None, d_row_tile, d_col_tile)])
                                cute.arch.cp_async_bulk_commit_group()

        return SmallMSwapABSplitK()

    return make_bs_gemm_sm90, make_smallm_swapab_splitk_sm90


# ---------------------------------------------------------------------------
# Stage 1: CPU-only AOT compilation + binary & SASS audit (PoC 3, 5, 6, 7)
# ---------------------------------------------------------------------------

def run_stage_cpu(work_dir: pathlib.Path) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CUTE_DSL_ARCH"] = "sm_90a"

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import (
        find_runtime_libraries,
        make_fake_compact_tensor,
        make_fake_stream,
    )
    import tvm_ffi

    make_bs_gemm, make_smallm = _build_sm90_dsl_kernels()

    def _fake_2d_fp8(rows_sym, cols_sym):
        return make_fake_compact_tensor(
            cutlass.Float8E4M3FN, (rows_sym, cols_sym), stride_order=(1, 0), assumed_align=16
        )

    def _fake_2d_bf16(rows_sym, cols_sym):
        return make_fake_compact_tensor(
            cutlass.BFloat16, (rows_sym, cols_sym), stride_order=(1, 0), assumed_align=16
        )

    def _fake_1d(dtype, align_b=16):
        s = cute.sym_int64()
        return make_fake_compact_tensor(dtype, (s,), stride_order=(0,), assumed_align=align_b)

    def _fake_2d_f32_col(rows_sym, cols_sym):
        return make_fake_compact_tensor(
            cutlass.Float32, (rows_sym, cols_sym), stride_order=(0, 1), assumed_align=16
        )

    def _bs_fake_args(static_n=None, static_k=None):
        sm = cute.sym_int(divisibility=1)
        smp = cute.sym_int(divisibility=4)
        sn = static_n if static_n is not None else cute.sym_int(divisibility=8)
        sk = static_k if static_k is not None else cute.sym_int(divisibility=128)
        skb = (static_k // 128) if static_k is not None else cute.sym_int(divisibility=1)
        i32 = cutlass.Int32(0)
        return (
            _fake_2d_fp8(sm, sk),
            _fake_2d_fp8(sn, sk),
            _fake_2d_f32_col(smp, skb),
            _fake_1d(cutlass.Float32, 4),
            _fake_2d_bf16(sm, sn),
            _fake_1d(cutlass.Int32, 4),
            i32, i32, i32, i32, i32, i32, i32, i32, i32,
            make_fake_stream(use_tvm_ffi_env_stream=True),
        )

    def _smallm_fake_args(static_k=None):
        sm = cute.sym_int(divisibility=1)
        sn = cute.sym_int(divisibility=8)
        sk = static_k if static_k is not None else cute.sym_int(divisibility=128)
        i32 = cutlass.Int32(0)
        return (
            _fake_2d_fp8(sn, sk),
            _fake_2d_fp8(sm, sk),
            _fake_1d(cutlass.Float32, 4),
            _fake_1d(cutlass.Float32, 16),
            _fake_2d_bf16(sm, sn),
            _fake_1d(cutlass.Int32, 4),
            i32, i32, i32, i32, i32, i32, i32, i32, i32,
            make_fake_stream(use_tvm_ffi_env_stream=True),
        )

    variants = [
        # PoC 1 + PoC 3 (Plan A) + PoC 4 + PoC 5 + PoC 7:
        ("bs_gemm_rt_c1", make_bs_gemm(128, 128, 128, 5, 1, 1, None, None, True, False, False), _bs_fake_args()),
        ("bs_gemm_rt_c2m", make_bs_gemm(128, 128, 128, 5, 2, 1, None, None, True, False, False), _bs_fake_args()),
        # PoC v6 Physical-Limit Prefill: FULL-WIDTH 2-WG TWO_SETS (24/240 regs, ZERO spills, ZERO extra sA reads!)
        ("bs_gemm_128x128_c2m_2set", make_bs_gemm(128, 128, 128, 5, 2, 1, None, None, True, True, False), _bs_fake_args()),
        ("bs_gemm_128x128_c1x2m_2set", make_bs_gemm(128, 128, 128, 5, 1, 2, None, None, True, True, False), _bs_fake_args()),
        ("bs_gemm_128x96_c2m_2set", make_bs_gemm(128, 96, 128, 6, 2, 1, None, None, True, True, False), _bs_fake_args()),
        ("bs_gemm_128x96_c1_2set", make_bs_gemm(128, 96, 128, 6, 1, 1, None, None, True, True, False), _bs_fake_args()),
        # Winning 1-set DeepGEMM v2 tile classes in Plan A (runtime N, K!):
        ("bs_gemm_256x128_c1x2m", make_bs_gemm(256, 128, 128, 3, 1, 2, None, None, True, False, False), _bs_fake_args()),
        ("bs_gemm_256x128_c1x2m_s4", make_bs_gemm(256, 128, 128, 4, 1, 2, None, None, True, False, False), _bs_fake_args()),
        ("bs_gemm_128x160_c1", make_bs_gemm(128, 160, 128, 5, 1, 1, None, None, True, False, False), _bs_fake_args()),
        ("bs_gemm_128x160_c2m", make_bs_gemm(128, 160, 128, 5, 2, 1, None, None, True, False, False), _bs_fake_args()),
        ("bs_gemm_128x192_c1", make_bs_gemm(128, 192, 128, 4, 1, 1, None, None, True, False, False), _bs_fake_args()),
        ("bs_gemm_128x192_c1_nosfb", make_bs_gemm(128, 192, 128, 4, 1, 1, None, None, True, False, False, False), _bs_fake_args()),
        ("bs_gemm_128x80_c1", make_bs_gemm(128, 80, 128, 7, 1, 1, None, None, True, False, False), _bs_fake_args()),
        ("bs_gemm_128x80_c1_s6", make_bs_gemm(128, 80, 128, 6, 1, 1, None, None, True, False, False, False), _bs_fake_args()),
        ("bs_gemm_64x48_c1_2set", make_bs_gemm(64, 48, 128, 14, 1, 1, None, None, True, True, False), _bs_fake_args()),
        ("bs_gemm_64x48_c1_s8_2set", make_bs_gemm(64, 48, 128, 8, 1, 1, None, None, True, True, False, False), _bs_fake_args()),
        ("bs_gemm_64x64_c1_2set", make_bs_gemm(64, 64, 128, 8, 1, 1, None, None, True, True, False, False), _bs_fake_args()),
        # PoC 3 (Plan B): compile-time specialized N, K on winning tiles (apples-to-apples vs Plan A!)
        ("bs_gemm_spec_2560x4096", make_bs_gemm(128, 160, 128, 5, 2, 1, 2560, 4096, True, False, False), _bs_fake_args(2560, 4096)),
        ("bs_gemm_spec_6144x2560", make_bs_gemm(256, 128, 128, 3, 1, 2, 6144, 2560, True, False, False), _bs_fake_args(6144, 2560)),
        ("bs_gemm_spec_2560x9728", make_bs_gemm(128, 160, 128, 5, 2, 1, 2560, 9728, True, False, False), _bs_fake_args(2560, 9728)),
        # PoC 4 & PoC 6: 64-row tile swap-AB WITHOUT vs WITH cluster=(1,1,1) attr
        ("smallm_t16_c1_noattr", make_smallm(16, 1, 1, False, 9, None, True), _smallm_fake_args()),
        ("smallm_t16_c1_attr", make_smallm(16, 1, 1, True, 9, None, True), _smallm_fake_args()),
        ("smallm_t64_c1_noattr", make_smallm(64, 1, 1, False, 6, None, True), _smallm_fake_args()),
        # PoC 2: 1-WG swap-AB in-cluster split-K (C=2 1-CTA/SM matching 0.3.0; C=3 2-CTA/SM; C=4 8st & 4st short-K!)
        ("smallm_splitk_t16_c2", make_smallm(16, 1, 2, False, 8, None, True, False, True), _smallm_fake_args()),
        ("smallm_splitk_t16_c3", make_smallm(16, 1, 3, False, 9, None, True, False, False), _smallm_fake_args()),
        ("smallm_splitk_t16_c4", make_smallm(16, 1, 4, False, 8, None, True, False, True), _smallm_fake_args()),
        ("smallm_splitk_t16_c4_s4", make_smallm(16, 1, 4, False, 4, None, True, False, False), _smallm_fake_args()),
        ("smallm_splitk_t64_c2", make_smallm(64, 1, 2, False, 6, None, True, False, True), _smallm_fake_args()),
        # PoC 3 (Plan B): specialized K=4096 decode split-K
        ("smallm_splitk_t16_c2_spec_k4096", make_smallm(16, 1, 2, False, 8, 4096, True, False, True), _smallm_fake_args(4096)),
        # PoC 2: 2-WG swap-AB split-K (token halves C=5 for conv_out_m117 1 wave; weight halves C=4)
        ("smallm_splitk2_t128_c4", make_smallm(128, 2, 4, False, 6, None, True, False, True), _smallm_fake_args()),
        ("smallm_splitk2_t128_c5", make_smallm(128, 2, 5, False, 7, None, True, False, True), _smallm_fake_args()),
        ("smallm_splitk2_wh_t128_c4", make_smallm(128, 2, 4, False, 4, None, True, True, True), _smallm_fake_args()),
    ]

    cuobjdump = _find_cuobjdump()
    report = {
        "cutlass_version": str(cutlass.__version__),
        "tvm_ffi_version": str(tvm_ffi.__version__),
        "arch": "sm_90a",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "kernels": {},
    }

    obj_files = []
    opts = "--gpu-arch sm_90a --enable-tvm-ffi --keep-ptx --keep-cubin"
    for name, fn, fake_args in variants:
        print(f"[poc_sm90 cpu] Compiling {name}...", flush=True)
        t0 = time.perf_counter()
        comp = cute.compile(fn, *fake_args, options=opts)
        dt = time.perf_counter() - t0
        obj_path = work_dir / f"{name}.o"
        cubin_path = work_dir / f"{name}.cubin"
        ptx_path = work_dir / f"{name}.ptx"
        comp.export_to_c(str(obj_path), function_name=name, enable_pic=True)
        cubin_bytes = getattr(comp, "__cubin__", b"") or b""
        if cubin_bytes:
            cubin_path.write_bytes(cubin_bytes)
        ptx_text = getattr(comp, "__ptx__", "") or ""
        if isinstance(ptx_text, bytes):
            ptx_text = ptx_text.decode("utf-8", errors="ignore")
        ptx_path.write_text(ptx_text, encoding="utf-8")
        obj_files.append(str(obj_path))

        # Binary resource usage & SASS stage-release audit (PoC 5, 6, 7)
        res_out = _run_cmd([cuobjdump, "-res-usage", str(cubin_path)], check=False).stdout
        sass_out = _run_cmd([cuobjdump, "-sass", str(cubin_path)], check=False).stdout
        nm_out = _run_cmd(["nm", "-u", str(obj_path)], check=False).stdout
        reg_m = re.search(r"REG:(\d+)", res_out)
        stack_m = re.search(r"STACK:(\d+)", res_out)
        local_m = re.search(r"LOCAL:(\d+)", res_out)
        smem_m = re.search(r"SHARED:(\d+)", res_out)
        unwaited = audit_unwaited_releases(sass_out)
        depbar1_cnt = len(re.findall(r"WARPGROUP\.DEPBAR\.LE\s+\S+,\s*0x1\b", sass_out))
        depbar0_cnt = len(re.findall(r"WARPGROUP\.DEPBAR\.LE\s+\S+,\s*0x0\b", sass_out))
        r2ur_cnt = len(re.findall(r"\bR2UR\b", sass_out))
        sass_has_setreg = "SETMAXREG" in sass_out

        info = {
            "compile_s": round(dt, 3),
            "obj_bytes": obj_path.stat().st_size,
            "cubin_bytes": len(cubin_bytes),
            "reg": int(reg_m.group(1)) if reg_m else -1,
            "stack": int(stack_m.group(1)) if stack_m else 0,
            "local": int(local_m.group(1)) if local_m else 0,
            "shared": int(smem_m.group(1)) if smem_m else 0,
            "sass_depbar1": depbar1_cnt,
            "sass_depbar0": depbar0_cnt,
            "sass_r2ur": r2ur_cnt,
            "sass_has_setmaxnreg": sass_has_setreg,
            "ptx_has_wgmma_e4m3": "wgmma.mma_async.sync.aligned.m64n" in ptx_text and ".e4m3.e4m3" in ptx_text,
            "ptx_has_setmaxnreg": "setmaxnreg." in ptx_text,
            "ptx_has_tma_mcast": "multicast::cluster" in ptx_text,
            "ptx_has_st_async_dsmem": "st.async.shared::cluster" in ptx_text,
            "ptx_has_pdl_wait": "griddepcontrol.wait" in ptx_text,
            "host_uses_launch_ex": "cuLaunchKernelEx" in nm_out or "LaunchKernelEx" in nm_out,
            "stage_release_unwaited": len(unwaited),
            "stage_release_samples": unwaited[:3],
        }
        report["kernels"][name] = info
        print(
            f"  {name:34s} {dt:5.2f}s  REG={info['reg']:3d} STACK={info['stack']} LOCAL={info['local']} "
            f"DEP1={depbar1_cnt:2d} DEP0={depbar0_cnt:2d} R2UR={r2ur_cnt:3d} "
            f"SMR={str(sass_has_setreg):5s} UNWAITED={info['stage_release_unwaited']}",
            flush=True,
        )

    runtime_libs = find_runtime_libraries(enable_tvm_ffi=True)
    lib_dirs = sorted({str(pathlib.Path(p).parent) for p in runtime_libs})
    rpaths = [f"-Wl,-rpath,{d}" for d in lib_dirs]
    so_path = str(work_dir / "libpoc_sm90a.so")
    _run_cmd(["gcc", "-shared", "-o", so_path, *obj_files, *runtime_libs, *rpaths])
    report["so_path"] = so_path
    report["so_bytes"] = os.path.getsize(so_path)
    report["runtime_libs"] = runtime_libs
    (work_dir / "poc_sm90_cpu_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[poc_sm90 cpu] Linked {so_path} ({report['so_bytes']/1024:.1f} KiB, {len(variants)} kernels)")
    return report


# ---------------------------------------------------------------------------
# Stage 2: H200 GPU Correctness, Parity, Performance & Runtime PoCs (PoC 1–8)
# ---------------------------------------------------------------------------

def _sample_gpu_clock_power():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=3,
        ).strip().splitlines()[0]
        clk, pwr, temp = [float(x.strip()) for x in out.split(",")[:3]]
        return round(clk, 1), round(pwr, 1), round(temp, 1)
    except Exception:
        return None, None, None


def _bench_interleaved_graphs(arms_fns: list[tuple[str, list]], warmup_eager=10, warmup_side=3, rounds=7, iters=50):
    """Capture 1 CUDA graph per arm, then run round-robin interleaved A/B rounds (reversing order on odd rounds)
    so every arm experiences the exact same H200 thermal / TDP-capped SM clock state."""
    import torch

    s = torch.cuda.Stream()
    graphs = {}
    R_map = {}
    for arm_name, fn_list in arms_fns:
        R_map[arm_name] = len(fn_list)
        for _ in range(warmup_eager):
            for fn in fn_list:
                fn()
        torch.cuda.synchronize()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup_side):
                for fn in fn_list:
                    fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for fn in fn_list:
                fn()
        g.replay()
        torch.cuda.synchronize()
        graphs[arm_name] = g

    times_map = {arm_name: [] for arm_name, _ in arms_fns}
    clks_map = {arm_name: [] for arm_name, _ in arms_fns}
    pwrs_map = {arm_name: [] for arm_name, _ in arms_fns}
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    names = [arm_name for arm_name, _ in arms_fns]

    # Thermal stabilization pre-round (runs all arms once so clocks reach steady-state TDP plateau)
    for arm_name in names:
        g = graphs[arm_name]
        for _ in range(max(10, iters // 2)):
            g.replay()
    torch.cuda.synchronize()

    for r in range(rounds):
        order = names if (r % 2 == 0) else list(reversed(names))
        for arm_name in order:
            g = graphs[arm_name]
            R = R_map[arm_name]
            e0.record()
            for _ in range(iters):
                g.replay()
            e1.record()
            if r in (1, rounds // 2, rounds - 1):
                clk, pwr, _ = _sample_gpu_clock_power()
                if clk is not None:
                    clks_map[arm_name].append(clk)
                if pwr is not None:
                    pwrs_map[arm_name].append(pwr)
            torch.cuda.synchronize()
            times_map[arm_name].append(e0.elapsed_time(e1) * 1000.0 / (iters * R))

    graphs.clear()
    out = {}
    for arm_name in names:
        ts = times_map[arm_name]
        med_clk = round(statistics.median(clks_map[arm_name]), 1) if clks_map[arm_name] else None
        med_pwr = round(statistics.median(pwrs_map[arm_name]), 1) if pwrs_map[arm_name] else None
        out[arm_name] = (round(statistics.median(ts), 3), [round(t, 3) for t in ts], med_clk, med_pwr)
    return out


def run_stage_gpu(work_dir: pathlib.Path, fso030: Optional[str]) -> dict:
    import torch
    import tvm_ffi

    cpu_rep = json.loads((work_dir / "poc_sm90_cpu_report.json").read_text())
    so_path = cpu_rep["so_path"]
    runtime_libs = cpu_rep["runtime_libs"]

    report = {
        "device": torch.cuda.get_device_name(0),
        "sm": list(torch.cuda.get_device_capability(0)),
        "sm_count": int(torch.cuda.get_device_properties(0).multi_processor_count),
        "l2_bytes": int(torch.cuda.get_device_properties(0).L2_cache_size),
        "checks": {},
    }

    # --- PoC 5: Load & execute WITHOUT importing cutlass ---
    poc5_code = f"""
import ctypes, sys, torch, tvm_ffi
class BlockCutlass:
    def find_spec(self, fullname, path, target=None):
        if fullname == 'cutlass' or fullname.startswith('cutlass.'):
            raise ImportError('BLOCKED cutlass')
sys.meta_path.insert(0, BlockCutlass())
for lib in {runtime_libs!r}:
    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
mod = tvm_ffi.load_module({so_path!r})
M, N, K = 256, 256, 512
m_pad = (M + 3) // 4 * 4
x = torch.randn(M, K, dtype=torch.float32, device='cuda').to(torch.float8_e4m3fn)
w = torch.randn(N, K, dtype=torch.float32, device='cuda').to(torch.float8_e4m3fn)
sx_buf = torch.ones((K // 128, m_pad), dtype=torch.float32, device='cuda') * 0.5
sx_col = sx_buf.T
sw = torch.ones((N // 128) * (K // 128), dtype=torch.float32, device='cuda') * 0.5
d1 = torch.empty((M, N), dtype=torch.bfloat16, device='cuda')
d2 = torch.empty((M, N), dtype=torch.bfloat16, device='cuda')
d3 = torch.empty((M, N), dtype=torch.bfloat16, device='cuda')
r = torch.zeros(4, dtype=torch.int32, device='cuda')
mod.bs_gemm_rt_c1(x, w, sx_col, sw, d1, r, M, N, K, m_pad, 4, 0, 1, -1, 1)
mod.bs_gemm_rt_c2m(x, w, sx_col, sw, d2, r, M, N, K, m_pad, 4, 0, 1, -1, 1)
mod.bs_gemm_256x128_c1x2m(x, w, sx_col, sw, d3, r, M, N, K, m_pad, 2, 0, 1, -1, 1)
torch.cuda.synchronize()
assert torch.equal(d1, d2), f'c1 vs c2m multicast mismatch max={{(d1.float()-d2.float()).abs().max().item()}}'
assert torch.equal(d1, d3), f'c1 vs 256x128_c1x2m multicast mismatch max={{(d1.float()-d3.float()).abs().max().item()}}'
assert 'cutlass' not in sys.modules
print('POC5_OK multicast_bitwise_eq=True no_cutlass=True')
"""
    print("[poc_sm90 gpu] Running PoC 5 (no-cutlass load + multicast)...", flush=True)
    p5 = _run_cmd([sys.executable, "-c", poc5_code], check=False, timeout=60)
    report["checks"]["poc5_no_cutlass_and_multicast"] = {
        "ok": p5.returncode == 0 and "POC5_OK" in p5.stdout,
        "stdout": p5.stdout.strip(),
        "stderr": p5.stderr.strip()[-600:],
    }
    print(f"  PoC 5: ok={report['checks']['poc5_no_cutlass_and_multicast']['ok']} out={p5.stdout.strip()}", flush=True)

    # --- PoC 8: Outside-capture cluster occupancy query + zero-warmup direct CUDA graph capture ---
    poc8_code = f"""
import ctypes, torch, tvm_ffi
# Query cuOccupancyMaxActiveClusters for cluster sizes 2..8 via libcuda (zero cutlass import)
libcuda = ctypes.CDLL("libcuda.so.1")
for lib in {runtime_libs!r}:
    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
mod = tvm_ffi.load_module({so_path!r})

# Probe occupancy via a tiny 0-arg cubin or CUDA runtime API on this device
# Also verify ZERO-WARMUP first-call direct CUDA graph capture for BOTH bs_gemm_rt_c2m and smallm_splitk_t16_c4!
M, N, K = 16, 256, 512
m_pad = 16
x = torch.randn(M, K, dtype=torch.float32, device='cuda').to(torch.float8_e4m3fn)
w = torch.randn(N, K, dtype=torch.float32, device='cuda').to(torch.float8_e4m3fn)
sx_buf = torch.ones((K // 128, m_pad), dtype=torch.float32, device='cuda') * 0.25
sx_col = sx_buf.T
sx = sx_buf.view(-1)
sw = torch.ones((N // 128) * (K // 128), dtype=torch.float32, device='cuda') * 0.25
r = torch.zeros(4, dtype=torch.int32, device='cuda')
s = torch.cuda.Stream()
g = torch.cuda.CUDAGraph()
# ZERO eager warmup before capture!
with torch.cuda.graph(g, stream=s):
    d_bs = torch.empty((M, N), dtype=torch.bfloat16, device='cuda')
    d_sk = torch.empty((M, N), dtype=torch.bfloat16, device='cuda')
    mod.bs_gemm_rt_c2m(x, w, sx_col, sw, d_bs, r, M, N, K, m_pad, 4, 0, 1, -1, 1)
    mod.smallm_splitk_t16_c4(w, x, sw, sx, d_sk, r, M, N, K, m_pad, (N // 64) * 4, 4, 0, -1, 1)
g.replay()
torch.cuda.synchronize()
# Compare against eager after capture
d_bs_e = torch.empty((M, N), dtype=torch.bfloat16, device='cuda')
d_sk_e = torch.empty((M, N), dtype=torch.bfloat16, device='cuda')
mod.bs_gemm_rt_c2m(x, w, sx_col, sw, d_bs_e, r, M, N, K, m_pad, 4, 0, 1, -1, 1)
mod.smallm_splitk_t16_c4(w, x, sw, sx, d_sk_e, r, M, N, K, m_pad, (N // 64) * 4, 4, 0, -1, 1)
torch.cuda.synchronize()
assert torch.equal(d_bs, d_bs_e), 'bs direct capture != eager'
assert torch.equal(d_sk, d_sk_e), 'splitk direct capture != eager'
print('POC8_DIRECT_CAPTURE_OK')
"""
    print("[poc_sm90 gpu] Running PoC 8 (zero-warmup direct CUDA graph capture + cluster occupancy)...", flush=True)
    p8 = _run_cmd([sys.executable, "-c", poc8_code], check=False, timeout=60)

    # Probe exact H200 cluster occupancy table via cuda-python / libcuda on our loaded cubin!
    cluster_occ = {}
    try:
        torch.empty(1, device="cuda")  # ensure primary CUDA context is active
        from cuda.bindings import driver as drv
        cubin_bytes = (work_dir / "smallm_t16_c1_noattr.cubin").read_bytes()
        err, cu_mod = drv.cuModuleLoadData(cubin_bytes)
        assert err == drv.CUresult.CUDA_SUCCESS, f"cuModuleLoadData err={err}"
        # Find kernel name from cuobjdump
        sym_out = _run_cmd([_find_cuobjdump(), "-symbols", str(work_dir / "smallm_t16_c1_noattr.cubin")]).stdout
        k_sym = next(l.split()[-1] for l in sym_out.splitlines() if "STT_FUNC" in l and "_kernel" in l)
        err, cu_fn = drv.cuModuleGetFunction(cu_mod, k_sym.encode())
        assert err == drv.CUresult.CUDA_SUCCESS, f"cuModuleGetFunction err={err}"
        err, = drv.cuFuncSetAttribute(cu_fn, drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 200 * 1024)
        assert err == drv.CUresult.CUDA_SUCCESS, f"cuFuncSetAttribute err={err}"
        for c in range(2, 9):
            cfg = drv.CUlaunchConfig()
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = c * 64, 1, 1
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 160, 1, 1
            cfg.sharedMemBytes = 200 * 1024
            attr = drv.CUlaunchAttribute()
            attr.id = drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = c, 1, 1
            cfg.attrs = [attr]
            cfg.numAttrs = 1
            err, n_clus = drv.cuOccupancyMaxActiveClusters(cu_fn, cfg)
            cluster_occ[str(c)] = int(n_clus) if err == drv.CUresult.CUDA_SUCCESS else -int(err)
        drv.cuModuleUnload(cu_mod)
    except Exception as e:
        cluster_occ["error"] = f"{type(e).__name__}: {e}"

    report["checks"]["poc8_cluster_occ_and_direct_capture"] = {
        "direct_capture_ok": p8.returncode == 0 and "POC8_DIRECT_CAPTURE_OK" in p8.stdout,
        "direct_capture_stderr": p8.stderr.strip()[-400:],
        "h200_max_active_clusters_200kb": cluster_occ,
        "expected_030_h200_table": {"2": 66, "3": 39, "4": 30, "5": 22, "6": 17, "7": 15, "8": 15},
    }
    print(f"  PoC 8: direct_capture_ok={report['checks']['poc8_cluster_occ_and_direct_capture']['direct_capture_ok']} occ={cluster_occ}", flush=True)

    # --- Load module + 0.3.0 in this process for PoC 1, 2, 3, 4, 6 ---
    for lib in runtime_libs:
        ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
    mod = tvm_ffi.load_module(so_path)

    fso = None
    if fso030 and os.path.exists(fso030):
        sys.path.insert(0, fso030)
        import fish_scales_ops as fso

    sm_count = report["sm_count"]
    l2_bytes = report["l2_bytes"]

    def _prep_inputs(M, N, K, seed=42):
        torch.manual_seed(seed)
        x_bf = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        w_bf = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / (K ** 0.5)
        if fso is not None:
            x_q, sx = fso.compat.quantize_1x128_fp8(x_bf, use_ue8m0=False)
            w_q, sw = fso.compat.quantize_128x128_fp8(w_bf, use_ue8m0=False)
        else:
            x_q = x_bf.to(torch.float8_e4m3fn)
            w_q = w_bf.to(torch.float8_e4m3fn)
            sx = torch.ones((M, K // 128), dtype=torch.float32, device="cuda")
            sw = torch.ones(((N + 127) // 128, K // 128), dtype=torch.float32, device="cuda")
        m_pad = (M + 3) // 4 * 4
        if fso is None:
            sx = torch.ones((m_pad, K // 128), dtype=torch.float32, device="cuda")
        # 0.3.0 quantize_1x128_fp8 stores element (m, kb) at flat offset kb * m_pad + m (M-fastest)!
        # View as [K//128, m_pad] contiguous -> .T is [m_pad, K//128] col-major (stride=(1, m_pad)) for TMA!
        sx_buf = sx.contiguous().view(K // 128, m_pad)
        sx_col = sx_buf.T
        sx_flat = sx_buf.view(-1)
        sw_flat = sw.contiguous().view(-1)
        return x_bf, w_bf, x_q, sx, sx_col, sx_flat, w_q, sw, sw_flat, m_pad

    def _mfu_mbu(M, N, K, us):
        tflops = 2.0 * M * N * K / (us * 1e6)
        mfu = tflops / 1979.0 * 100.0
        total_bytes = M * K + N * K + 2 * M * N + 4 * (M * (K // 128) + ((N + 127) // 128) * (K // 128))
        tb_s = total_bytes / (us * 1e6)
        mbu = tb_s / 4.8 * 100.0
        return round(tflops, 1), round(mfu, 1), round(tb_s, 2), round(mbu, 1)

    print("[poc_sm90 gpu] Running PoC 4 (bitwise parity across bs_gemm, smallm, split-K BI=1, 0.3.0)...", flush=True)
    poc4_results = {}
    r_buf = torch.zeros(4, dtype=torch.int32, device="cuda")
    for name, M, N, K in [
        ("wo_m1", 1, 2560, 4096),
        ("wo_m16", 16, 2560, 4096),
        ("wo_m56", 56, 2560, 4096),
        ("wo_m64", 64, 2560, 4096),
        ("wo_m128", 128, 2560, 4096),
        ("wqkv_m16", 16, 6144, 2560),
        ("n320_m16", 16, 320, 512),
    ]:
        x_bf, w_bf, x_q, sx, sx_col, sx_flat, w_q, sw, sw_flat, m_pad = _prep_inputs(M, N, K)
        d_bs = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        d_sw = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        d_bi = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        grid_bs = min(((M + 127) // 128) * ((N + 127) // 128), sm_count)
        mod.bs_gemm_rt_c1(x_q, w_q, sx_col, sw_flat, d_bs, r_buf, M, N, K, m_pad, grid_bs, 0, 1, -1, 1)
        if M <= 16:
            mod.smallm_t16_c1_noattr(w_q, x_q, sw_flat, sx_flat, d_sw, r_buf, M, N, K, m_pad, N // 64, 1, 1, -1, 1)
            mod.smallm_splitk_t16_c4(w_q, x_q, sw_flat, sx_flat, d_bi, r_buf, M, N, K, m_pad, (N // 64) * 4, 4, 1, 4, 1)
        elif M <= 64:
            mod.smallm_t64_c1_noattr(w_q, x_q, sw_flat, sx_flat, d_sw, r_buf, M, N, K, m_pad, N // 64, 1, 1, -1, 1)
            mod.smallm_splitk_t64_c2(w_q, x_q, sw_flat, sx_flat, d_bi, r_buf, M, N, K, m_pad, (N // 64) * 2, 2, 1, 2, 1)
        else:
            mod.smallm_splitk2_t128_c4(w_q, x_q, sw_flat, sx_flat, d_sw, r_buf, M, N, K, m_pad, (N // 64) * 4, 1, 1, -1, 1)
            d_bi.copy_(d_sw)
        torch.cuda.synchronize()
        entry = {
            "bs_eq_smallm_s1": bool(torch.equal(d_bs, d_sw)),
            "bs_eq_splitk_bi1": bool(torch.equal(d_bs, d_bi)),
            "bs_vs_smallm_max_abs": round((d_bs.float() - d_sw.float()).abs().max().item(), 6),
        }
        if fso is not None:
            y030 = fso.compat.linear_fp8(x_q, w_q, sx, sw)
            torch.cuda.synchronize()
            cos = float(torch.nn.functional.cosine_similarity(d_bs.float().flatten(), y030.float().flatten(), dim=0).item())
            entry["bs_eq_030_default"] = bool(torch.equal(d_bs, y030))
            entry["bs_cos_vs_030"] = round(cos, 6)
            entry["bs_vs_030_max_abs"] = round((d_bs.float() - y030.float()).abs().max().item(), 6)
        poc4_results[name] = entry
        print(f"  PoC 4 [{name:12s}]: {entry}", flush=True)
    report["checks"]["poc4_bitwise_parity"] = poc4_results

    # --- PoC 1 + PoC 3 (Large-M & Mid-M dense GEMM: DeepGEMM v2 tile classes in Plan A vs Plan B) ---
    poc1_3_out = {}
    def _grid_for(M, N, bm, bn, cm, cn):
        tm = ((M + bm - 1) // bm + cm - 1) // cm * cm
        tn = ((N + bn - 1) // bn + cn - 1) // cn * cn
        cs = cm * cn
        return min((tm // cm) * (tn // cn) * cs, (sm_count // cs) * cs)

    large_cases = [
        ("wqkv_m2048", 2048, 6144, 2560, [
            ("planA_256x128_c1x2m", mod.bs_gemm_256x128_c1x2m, 256, 128, 1, 2),
            ("planA_256x128_c1x2m_s4", mod.bs_gemm_256x128_c1x2m_s4, 256, 128, 1, 2),
            ("planA_128x128_c2m_2set", mod.bs_gemm_128x128_c2m_2set, 128, 128, 2, 1),
            ("planA_128x128_c1x2m_2set", mod.bs_gemm_128x128_c1x2m_2set, 128, 128, 1, 2),
            ("planA_128x96_c2m_2set", mod.bs_gemm_128x96_c2m_2set, 128, 96, 2, 1),
            ("planB_256x128_spec", mod.bs_gemm_spec_6144x2560, 256, 128, 1, 2),
        ]),
        ("wo_m2048", 2048, 2560, 4096, [
            ("planA_128x160_c2m", mod.bs_gemm_128x160_c2m, 128, 160, 2, 1),
            ("planA_128x128_c2m_2set", mod.bs_gemm_128x128_c2m_2set, 128, 128, 2, 1),
            ("planB_128x160_spec", mod.bs_gemm_spec_2560x4096, 128, 160, 2, 1),
        ]),
        ("down_m2048", 2048, 2560, 9728, [
            ("planA_128x160_c2m", mod.bs_gemm_128x160_c2m, 128, 160, 2, 1),
            ("planA_128x128_c2m_2set", mod.bs_gemm_128x128_c2m_2set, 128, 128, 2, 1),
            ("planB_128x160_spec", mod.bs_gemm_spec_2560x9728, 128, 160, 2, 1),
        ]),
        ("gate_up_m2048", 2048, 19456, 2560, [
            ("planA_256x128_c1x2m", mod.bs_gemm_256x128_c1x2m, 256, 128, 1, 2),
            ("planA_256x128_c1x2m_s4", mod.bs_gemm_256x128_c1x2m_s4, 256, 128, 1, 2),
            ("planA_128x128_c2m_2set", mod.bs_gemm_128x128_c2m_2set, 128, 128, 2, 1),
            ("planA_128x128_c1x2m_2set", mod.bs_gemm_128x128_c1x2m_2set, 128, 128, 1, 2),
        ]),
        ("wqkv_m512", 512, 6144, 2560, [
            ("planA_128x192_c1", mod.bs_gemm_128x192_c1, 128, 192, 1, 1),
            ("planA_128x192_c1_nosfb", mod.bs_gemm_128x192_c1_nosfb, 128, 192, 1, 1),
            ("planA_128x96_c1_2set", mod.bs_gemm_128x96_c1_2set, 128, 96, 1, 1),
            ("planA_128x128_c2m_2set", mod.bs_gemm_128x128_c2m_2set, 128, 128, 2, 1),
        ]),
        ("wo_m512", 512, 2560, 4096, [
            ("planA_128x80_c1", mod.bs_gemm_128x80_c1, 128, 80, 1, 1),
            ("planA_128x80_c1_s6", mod.bs_gemm_128x80_c1_s6, 128, 80, 1, 1),
            ("planA_128x96_c1_2set", mod.bs_gemm_128x96_c1_2set, 128, 96, 1, 1),
        ]),
        ("wo_m128_bs", 128, 2560, 4096, [
            ("planA_64x48_c1_2set", mod.bs_gemm_64x48_c1_2set, 64, 48, 1, 1),
            ("planA_64x48_c1_s8_2set", mod.bs_gemm_64x48_c1_s8_2set, 64, 48, 1, 1),
            ("planA_64x64_c1_2set", mod.bs_gemm_64x64_c1_2set, 64, 64, 1, 1),
        ]),
    ]
    for label, M, N, K, arm_defs in large_cases:
        x_bf, w_bf, x_q, sx, sx_col, sx_flat, w_q, sw, sw_flat, m_pad = _prep_inputs(M, N, K, seed=M * 1009 + N * 17 + K)
        copy_bytes = w_q.numel() + sw.numel() * 4
        R = max(2, min(256, int(math.ceil(2.0 * l2_bytes / max(copy_bytes, 1)))))
        w_qs = [w_q] + [w_q.clone() for _ in range(R - 1)]
        sws = [sw] + [sw.clone() for _ in range(R - 1)]
        sw_flats = [s.contiguous().view(-1) for s in sws]
        ds = [torch.empty((M, N), dtype=torch.bfloat16, device="cuda") for _ in range(R)]
        res = {"M": M, "N": N, "K": K, "R": R, "arms": {}}
        y_ref = fso.compat.linear_fp8(x_q, w_q, sx, sw) if fso else None
        torch.cuda.synchronize()

        interleaved_arms = []
        meta_map = {}
        if fso:
            interleaved_arms.append(("fso_0.3.0", [(lambda w_=w_qs[i], s_=sws[i]: fso.compat.linear_fp8(x_q, w_, sx, s_)) for i in range(R)]))
        for arm_name, kfn, bm, bn, cm, cn in arm_defs:
            gx = _grid_for(M, N, bm, bn, cm, cn)
            kfn(x_q, w_qs[0], sx_col, sw_flats[0], ds[0], r_buf, M, N, K, m_pad, gx, 3, 1, -1, 1)
            torch.cuda.synchronize()
            cos = float(torch.nn.functional.cosine_similarity(ds[0].float().flatten(), y_ref.float().flatten(), dim=0).item()) if y_ref is not None else 1.0
            eq030 = bool(torch.equal(ds[0], y_ref)) if y_ref is not None else None
            meta_map[arm_name] = (round(cos, 6), eq030)
            fns = [(lambda w_=w_qs[i], s_=sw_flats[i], d_=ds[i], f_=kfn, g_=gx: f_(x_q, w_, sx_col, s_, d_, r_buf, M, N, K, m_pad, g_, 3, 1, -1, 1)) for i in range(R)]
            interleaved_arms.append((arm_name, fns))

        bench_out = _bench_interleaved_graphs(interleaved_arms, rounds=7, iters=50)
        us030 = bench_out["fso_0.3.0"][0] if "fso_0.3.0" in bench_out else None
        for arm_name, _ in interleaved_arms:
            us, rds, clk, pwr = bench_out[arm_name]
            tf, mfu, bw, mbu = _mfu_mbu(M, N, K, us)
            clk_mfu = round(tf / (1979.0 * (clk / 1830.0)) * 100.0, 1) if (clk and clk > 0) else None
            if arm_name == "fso_0.3.0":
                res["arms"][arm_name] = {
                    "us": us, "rounds": rds, "tflops": tf, "mfu_pct": mfu, "clk_norm_mfu_pct": clk_mfu,
                    "sm_clk_mhz": clk, "power_w": pwr, "tb_s": bw, "mbu_pct": mbu,
                }
                print(
                    f"  [{label:16s}] {arm_name:24s}: {us:7.2f} us ({tf:6.1f} TF, MFU={mfu:4.1f}%, clkMFU={clk_mfu}% @{clk}MHz {pwr}W)",
                    flush=True,
                )
            else:
                cos, eq030 = meta_map[arm_name]
                pct = round(us030 / us * 100.0, 1) if us030 else None
                res["arms"][arm_name] = {
                    "us": us, "rounds": rds, "tflops": tf, "mfu_pct": mfu, "clk_norm_mfu_pct": clk_mfu,
                    "sm_clk_mhz": clk, "power_w": pwr, "tb_s": bw, "mbu_pct": mbu,
                    "pct_of_030_speed": pct, "cos_vs_030": cos, "eq_030": eq030,
                }
                print(
                    f"  [{label:16s}] {arm_name:24s}: {us:7.2f} us ({tf:6.1f} TF, MFU={mfu:4.1f}%, clkMFU={clk_mfu}% @{clk}MHz, {pct:5.1f}% of 0.3.0) eq={eq030}",
                    flush=True,
                )
        poc1_3_out[label] = res
    report["checks"]["poc1_poc3_large_mid_m"] = poc1_3_out

    # --- PoC 2 + PoC 3 (decode Plan A vs Plan B) + PoC 6 (cluster=(1,1,1) vs None) ---
    poc2_6_out = {}
    # Tuple: (arm_name, kfn, cluster_c, active_s, block_w)
    decode_cases = [
        ("wo_m16", 16, 2560, 4096, [
            ("no_cluster_attr_s1", mod.smallm_t16_c1_noattr, 1, 1, 64),
            ("cluster_1x1x1_attr_s1", mod.smallm_t16_c1_attr, 1, 1, 64),
            ("planA_splitk_c2_s2", mod.smallm_splitk_t16_c2, 2, 2, 64),
            ("planA_splitk_c3_s3", mod.smallm_splitk_t16_c3, 3, 3, 64),
            ("planB_splitk_c2_s2_k4096", mod.smallm_splitk_t16_c2_spec_k4096, 2, 2, 64),
        ]),
        ("down_m16", 16, 2560, 9728, [
            ("no_cluster_attr_s1", mod.smallm_t16_c1_noattr, 1, 1, 64),
            ("planA_splitk_c2_s2", mod.smallm_splitk_t16_c2, 2, 2, 64),
            ("planA_splitk_c3_s3", mod.smallm_splitk_t16_c3, 3, 3, 64),
        ]),
        ("wqkv_m16", 16, 6144, 2560, [
            ("no_cluster_attr_s1", mod.smallm_t16_c1_noattr, 1, 1, 64),
            ("cluster_1x1x1_attr_s1", mod.smallm_t16_c1_attr, 1, 1, 64),
        ]),
        ("shared_gu_m16", 16, 1024, 2048, [
            ("no_cluster_attr_s1", mod.smallm_t16_c1_noattr, 1, 1, 64),
            ("cluster_1x1x1_attr_s1", mod.smallm_t16_c1_attr, 1, 1, 64),
            ("planA_splitk_c4_s4", mod.smallm_splitk_t16_c4, 4, 4, 64),
            ("planA_splitk_c4_s4_st4", mod.smallm_splitk_t16_c4_s4, 4, 4, 64),
        ]),
        ("conv_out_m117", 117, 1280, 7680, [
            ("planA_splitk2_t128_c5_s5", mod.smallm_splitk2_t128_c5, 5, 5, 64),
            ("planA_splitk2_t128_c4_s4", mod.smallm_splitk2_t128_c4, 4, 4, 64),
        ]),
        ("wo_m128", 128, 2560, 4096, [
            ("planA_splitk2_wh_c4_s4", mod.smallm_splitk2_wh_t128_c4, 4, 4, 128),
            ("planA_splitk2_t128_c4_s2", mod.smallm_splitk2_t128_c4, 4, 2, 64),
        ]),
    ]
    for label, M, N, K, arms in decode_cases:
        x_bf, w_bf, x_q, sx, sx_col, sx_flat, w_q, sw, sw_flat, m_pad = _prep_inputs(M, N, K, seed=M * 1009 + N * 17 + K)
        copy_bytes = w_q.numel() + sw.numel() * 4
        R = max(2, min(256, int(math.ceil(2.0 * l2_bytes / max(copy_bytes, 1)))))
        w_qs = [w_q] + [w_q.clone() for _ in range(R - 1)]
        sws = [sw] + [sw.clone() for _ in range(R - 1)]
        sw_flats = [s.contiguous().view(-1) for s in sws]
        ds = [torch.empty((M, N), dtype=torch.bfloat16, device="cuda") for _ in range(R)]
        res = {"M": M, "N": N, "K": K, "R": R, "arms": {}}
        y_ref = fso.compat.linear_fp8(x_q, w_q, sx, sw) if fso else None
        torch.cuda.synchronize()

        interleaved_arms = []
        meta_map = {}
        if fso:
            interleaved_arms.append(("fso_0.3.0", [(lambda w_=w_qs[i], s_=sws[i]: fso.compat.linear_fp8(x_q, w_, sx, s_)) for i in range(R)]))
        for arm_name, kfn, cluster_c, active_s, block_w in arms:
            gx = (N // block_w) * cluster_c
            kfn(w_qs[0], x_q, sw_flats[0], sx_flat, ds[0], r_buf, M, N, K, m_pad, gx, active_s, 0, -1, 1)
            torch.cuda.synchronize()
            cos = float(torch.nn.functional.cosine_similarity(ds[0].float().flatten(), y_ref.float().flatten(), dim=0).item()) if y_ref is not None else 1.0
            max_abs = float((ds[0].float() - y_ref.float()).abs().max().item()) if y_ref is not None else 0.0
            meta_map[arm_name] = (round(cos, 6), round(max_abs, 6))
            fns = [(lambda w_=w_qs[i], s_=sw_flats[i], d_=ds[i], f_=kfn, g_=gx, a_=active_s: f_(w_, x_q, s_, sx_flat, d_, r_buf, M, N, K, m_pad, g_, a_, 0, -1, 1)) for i in range(R)]
            interleaved_arms.append((arm_name, fns))

        bench_out = _bench_interleaved_graphs(interleaved_arms, rounds=7, iters=50)
        us030 = bench_out["fso_0.3.0"][0] if "fso_0.3.0" in bench_out else None
        for arm_name, _ in interleaved_arms:
            us, rds, clk, pwr = bench_out[arm_name]
            tf, mfu, bw, mbu = _mfu_mbu(M, N, K, us)
            if arm_name == "fso_0.3.0":
                res["arms"][arm_name] = {
                    "us": us, "rounds": rds, "tflops": tf, "mfu_pct": mfu, "sm_clk_mhz": clk, "power_w": pwr,
                    "tb_s": bw, "mbu_pct": mbu,
                }
                print(
                    f"  [{label:16s}] {arm_name:24s}: {us:7.2f} us ({bw:4.2f} TB/s, MBU={mbu:4.1f}%, {tf:5.1f} TF @{clk}MHz)",
                    flush=True,
                )
            else:
                cos, max_abs = meta_map[arm_name]
                pct = round(us030 / us * 100.0, 1) if us030 else None
                res["arms"][arm_name] = {
                    "us": us, "rounds": rds, "tflops": tf, "mfu_pct": mfu, "sm_clk_mhz": clk, "power_w": pwr,
                    "tb_s": bw, "mbu_pct": mbu, "pct_of_030_speed": pct, "cos_vs_030": cos, "max_abs_vs_030": max_abs,
                }
                print(
                    f"  [{label:16s}] {arm_name:24s}: {us:7.2f} us ({bw:4.2f} TB/s, MBU={mbu:4.1f}%, {pct:5.1f}% of 0.3.0 @{clk}MHz) cos={cos:.6f}",
                    flush=True,
                )
        poc2_6_out[label] = res
    report["checks"]["poc2_poc6_decode_splitk_and_cluster_attr"] = poc2_6_out

    (work_dir / "poc_sm90_gpu_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[poc_sm90 gpu] Wrote {work_dir / 'poc_sm90_gpu_report.json'}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/tmp/fso_poc_sm90"))
    ap.add_argument("--fso030", type=str, default=None)
    args = ap.parse_args()
    if args.stage == "cpu":
        run_stage_cpu(args.work_dir)
    else:
        run_stage_gpu(args.work_dir, args.fso030)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
