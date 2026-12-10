"""SM120 (RTX 5090 / sm_120a) CuTe-DSL MXFP8 contiguous prefill FlashAttention kernels (Round 2).

AOT-compiled to .o/.cubin with --enable-tvm-ffi and use_tvm_ffi_env_stream=True.
Supports head_dim D in {32, 64, 128, 256}, native GQA, causal and non-causal masks:
  - D=32  : Br=64, Bc=128, stages=3, 24 KiB smem (3 CTAs/SM)
  - D=64  : Br=64, Bc=64,  stages=3, 24 KiB smem (4 CTAs/SM)
  - D=128 : Br=64, Bc=64,  stages=3, 48 KiB smem (2 CTAs/SM)
  - D=256 : Br=64, Bc=32,  stages=2, 48 KiB smem (2 CTAs/SM, 1 barrier/tile!)

Round-2 SM120 optimizations (100% lossless):
  - Row-major rmem fragment layouts (stride=(4, 1))
  - Outer-kb QK MMA ordering (eliminates accumulator RAW hazards & maximizes A-frag reuse)
  - Hoisted K/V/Ks/Vs global pointers + 32-bit SMEM stage ring rotation + vectorized ld.global.nc scales
  - True warp-uniform branch skip on pv_acc rescale (prevents ptxas if-conversion of 64/128 FMULs)
  - 2-phase interleaved Softmax(kb=1) + PV(kb=0) overlapping MUFU.EX2 with QMMA on Bc=64
  - 2-stage 1-barrier/tile pipeline for D=256 doubling occupancy from 1 -> 2 CTAs/SM
  - LPT (longest-first) causal tile order + GQA-grouped L2 non-causal order + cluster=[1,1,1]

Never add `from __future__ import annotations` in this module.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    fence_mbarrier_init_release,
    ldg32_nc,
    ldmatrix_x4,
    lds128,
    lds_f32,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    sts32,
    sts_f32,
)
from kernels.common.mma_sm120 import (
    ex2_approx_f32,
    f32x2_to_bf16x2,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import (
    add_rn_f32x2,
    byte_perm,
    div_rn_f32,
    fma_rn_f32x2,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32,
    mul_rn_f32x2,
    shfl_bfly_f32,
    u32_as_float,
)
from kernels.common.sync import (
    fence_proxy_async_cta,
    pdl_launch_dependents_fence,
    pdl_wait_fence,
)

_BR = 64
_NUM_WARPS = 4
_THREADS = _NUM_WARPS * 32
_THREADS_D256 = 256  # 8 warps = 2 warpgroups (4M x 2KV) for D=256 fat CTA
_P_SCALE_F32 = 256.0
_P_EXP_BIAS_F32 = 8.0
_P_SCALE_UE8M0 = 119  # 2^(119 - 127) = 2^-8 = 1/256


@dsl_user_op
def _zero_shared_16_u32(smem_addr: cutlass.Uint32, *, loc=None, ip=None):
    """Zero-fill 16 bytes in shared memory (used only on odd-Sk tail)."""
    llvm.inline_asm(
        None,
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "st.shared.v4.u32 [$0], {0, 0, 0, 0};",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts64_f32(smem_addr: cutlass.Uint32, v0: cutlass.Float32, v1: cutlass.Float32, *, loc=None, ip=None):
    """Store 2 float32 (v2.f32) to 8-byte aligned shared memory address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds64_f32(smem_addr: cutlass.Uint32, *, loc=None, ip=None):
    """Load 2 float32 (v2.f32) from 8-byte aligned shared memory address."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _wg_barrier_128(bar_id: cutlass.Int32, *, loc=None, ip=None):
    """Warpgroup-scoped named barrier (bar.sync bar_id, 128)."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip)],
        "bar.sync $0, 128;",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_arrive_3_256(*, loc=None, ip=None):
    """Non-blocking arrival on named barrier 3 (256 threads) to wake staggered WG1."""
    llvm.inline_asm(
        None,
        [],
        "bar.arrive 3, 256;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync_3_256(*, loc=None, ip=None):
    """Blocking wait on named barrier 3 (256 threads) for one-shot WG0/WG1 ping-pong stagger."""
    llvm.inline_asm(
        None,
        [],
        "bar.sync 3, 256;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _syncwarp(*, loc=None, ip=None):
    """Warp-local synchronization (bar.warp.sync 0xffffffff) for per-warp SMEM epilogue staging."""
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _live_u32(x: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Zero-cost scheduler pin preventing LICM from hoisting derived SMEM offsets across the mainloop."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _live_i32(x: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """Zero-cost scheduler pin preventing LICM from hoisting epilogue tidx math above the mainloop."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _stg128_cs_u32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    v2: cutlass.Uint32,
    v3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Streaming coalesced 128-bit (v4.u32) global store bypassing L2 cache pollution (.cs)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_cg_16_u32(smem_addr: cutlass.Uint32, gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """Issue 16-byte global -> shared async copy bypassing L1 (.cg) using precomputed Uint32/Uint64 addresses."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_nc_u8(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    """Non-coherent cached 8-bit global load zero-extended to uint32."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u16 t;\n"
        "  ld.global.nc.u8 t, [$1];\n"
        "  cvt.u32.u16 $0, t;\n"
        "}",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _ldg_nc_u16(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    """Non-coherent cached 16-bit global load zero-extended to uint32."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u16 t;\n"
        "  ld.global.nc.u16 t, [$1];\n"
        "  cvt.u32.u16 $0, t;\n"
        "}",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _no_ifcvt_fence(*, loc=None, ip=None):
    """Non-predicable CTA fence preventing ptxas from if-converting warp-uniform skip branches.

    Executed ONLY on the cold taken path (~0-10% of tiles); completely skipped by BRA/BRA.U on the hot path.
    """
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.cta;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _swizzle_off(r: cutlass.Int32, c: cutlass.Int32, cols: cutlass.Constexpr[int]) -> cutlass.Int32:
    """Bank-conflict-free exact-bijection byte offset for [R, cols] FP8 slabs."""
    if cutlass.const_expr(cols == 32):
        return ((r << cutlass.Int32(5)) + c) ^ (((r >> cutlass.Int32(2)) & cutlass.Int32(1)) << cutlass.Int32(4))
    if cutlass.const_expr(cols == 64):
        return ((r << cutlass.Int32(6)) + c) ^ (((r >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4))
    if cutlass.const_expr(cols == 128):
        return ((r << cutlass.Int32(7)) + c) ^ ((r & cutlass.Int32(7)) << cutlass.Int32(4))
    return ((r << cutlass.Int32(8)) + c) ^ ((r & cutlass.Int32(7)) << cutlass.Int32(4))


@dsl_user_op
def _shfl_idx_u32_sync(val: cutlass.Uint32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Warp-ordered indexed shuffle (has_side_effects=True prevents hoisting into softmax)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _ex2_approx_f32_ord(x: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Ordered ex2.approx.ftz.f32 (prevents scheduler from keeping 64+ live MUFU outputs on Bc=128)."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _fp8x4_from_floats_ord(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Ordered pack of 4 fp32 -> 4 e4m3fn bytes (retires ex2 temps promptly on Bc=128)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
        "  mov.b32 $0, {lo, hi};\n"
        "}",
        "=r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@cute.jit
def _softmax_pair_f32x2_to_fp8_ord(
    s00: cutlass.Float32,
    s01: cutlass.Float32,
    s10: cutlass.Float32,
    s11: cutlass.Float32,
    neg_m: cutlass.Float32,
    eff_scale: cutlass.Float32,
    p_bias: cutlass.Float32,
    lsum0: cutlass.Float32,
    lsum1: cutlass.Float32,
):
    """SIMD FADD2 + FFMA2 unfolded softmax for 2 adjacent pairs (zero per-elem setp/selp)."""
    d00, d01 = add_rn_f32x2(s00, s01, neg_m, neg_m)
    e00, e01 = fma_rn_f32x2(d00, d01, eff_scale, eff_scale, p_bias, p_bias)
    p00 = _ex2_approx_f32_ord(e00)
    p01 = _ex2_approx_f32_ord(e01)
    lsum0, lsum1 = add_rn_f32x2(lsum0, lsum1, p00, p01)
    d10, d11 = add_rn_f32x2(s10, s11, neg_m, neg_m)
    e10, e11 = fma_rn_f32x2(d10, d11, eff_scale, eff_scale, p_bias, p_bias)
    p10 = _ex2_approx_f32_ord(e10)
    p11 = _ex2_approx_f32_ord(e11)
    lsum0, lsum1 = add_rn_f32x2(lsum0, lsum1, p10, p11)
    u = _fp8x4_from_floats_ord(p00, p01, p10, p11)
    return u, lsum0, lsum1


@dsl_user_op
def _softmax_pair_to_fp8_ord(
    s00: cutlass.Float32,
    s01: cutlass.Float32,
    s10: cutlass.Float32,
    s11: cutlass.Float32,
    m: cutlass.Float32,
    scale: cutlass.Float32,
    lsum0: cutlass.Float32,
    lsum1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Ordered unfolded softmax for 2 adjacent pairs: p = ex2((s - m) * scale + 8.0),
    handling scale == 0.0 and masked s == -inf without extra live registers or .b64 pair pressure,
    accumulates into (lsum0, lsum1), and packs 4 e4m3fn bytes into 1 u32.
    """
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, f32, f32)>"),
        [
            cutlass.Float32(s00).ir_value(loc=loc, ip=ip),
            cutlass.Float32(s01).ir_value(loc=loc, ip=ip),
            cutlass.Float32(s10).ir_value(loc=loc, ip=ip),
            cutlass.Float32(s11).ir_value(loc=loc, ip=ip),
            cutlass.Float32(m).ir_value(loc=loc, ip=ip),
            cutlass.Float32(scale).ir_value(loc=loc, ip=ip),
            cutlass.Float32(lsum0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(lsum1).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred pz, pm;\n"
        "  .reg .f32 me, e0, e1, p0, p1, p2, p3;\n"
        "  .reg .b16 lo, hi;\n"
        "  setp.eq.f32 pz, $8, 0f00000000;\n"
        "  selp.f32 me, 0f00000000, $7, pz;\n"
        "  sub.rn.f32 e0, $3, me;\n"
        "  sub.rn.f32 e1, $4, me;\n"
        "  fma.rn.f32 e0, e0, $8, 0f41000000;\n"
        "  fma.rn.f32 e1, e1, $8, 0f41000000;\n"
        "  setp.eq.f32 pm, $3, 0fFF800000;\n"
        "  selp.f32 e0, 0fFF800000, e0, pm;\n"
        "  setp.eq.f32 pm, $4, 0fFF800000;\n"
        "  selp.f32 e1, 0fFF800000, e1, pm;\n"
        "  ex2.approx.ftz.f32 p0, e0;\n"
        "  ex2.approx.ftz.f32 p1, e1;\n"
        "  sub.rn.f32 e0, $5, me;\n"
        "  sub.rn.f32 e1, $6, me;\n"
        "  fma.rn.f32 e0, e0, $8, 0f41000000;\n"
        "  fma.rn.f32 e1, e1, $8, 0f41000000;\n"
        "  setp.eq.f32 pm, $5, 0fFF800000;\n"
        "  selp.f32 e0, 0fFF800000, e0, pm;\n"
        "  setp.eq.f32 pm, $6, 0fFF800000;\n"
        "  selp.f32 e1, 0fFF800000, e1, pm;\n"
        "  ex2.approx.ftz.f32 p2, e0;\n"
        "  ex2.approx.ftz.f32 p3, e1;\n"
        "  add.rn.f32 $1, $9, p0;\n"
        "  add.rn.f32 $2, $10, p1;\n"
        "  add.rn.f32 $1, $1, p2;\n"
        "  add.rn.f32 $2, $2, p3;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, p1, p0;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, p3, p2;\n"
        "  mov.b32 $0, {lo, hi};\n"
        "}",
        "=r,=f,=f,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
    )


@dsl_user_op
def _inv_l_p256_f32(l_val: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Branchless 256.0f / l_val when l_val > 0.0f or isnan(l_val), else 0.0f."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(l_val).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .pred p;\n"
        "  .reg .f32 q;\n"
        "  setp.gtu.f32 p, $1, 0f00000000;\n"
        "  div.rn.f32 q, 0f43800000, $1;\n"
        "  selp.f32 $0, q, 0f00000000, p;\n"
        "}",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _wg_merge_alpha_f32(
    l_val: cutlass.Float32,
    m_old: cutlass.Float32,
    m_new: cutlass.Float32,
    scale: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """Branchless WG merge rescale factor preserving NaN and zeroing l_val <= 0 rows."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(l_val).ir_value(loc=loc, ip=ip),
            cutlass.Float32(m_old).ir_value(loc=loc, ip=ip),
            cutlass.Float32(m_new).ir_value(loc=loc, ip=ip),
            cutlass.Float32(scale).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred pl, pm;\n"
        "  .reg .f32 d, e;\n"
        "  setp.gtu.f32 pl, $1, 0f00000000;\n"
        "  setp.lt.f32 pm, $2, $3;\n"
        "  sub.rn.f32 d, $2, $3;\n"
        "  mul.rn.f32 d, d, $4;\n"
        "  ex2.approx.ftz.f32 e, d;\n"
        "  selp.f32 e, e, 0f3f800000, pm;\n"
        "  selp.f32 $0, e, 0f00000000, pl;\n"
        "}",
        "=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _warp_any_ne_one_pair(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Int32:
    """Return uniform 1 if any lane in the warp has a != 1.0f or b != 1.0f, else 0."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred pa, pb, pab, p_any;\n"
        "  setp.neu.f32 pa, $1, 0f3F800000;\n"
        "  setp.neu.f32 pb, $2, 0f3F800000;\n"
        "  or.pred pab, pa, pb;\n"
        "  vote.sync.any.pred p_any, pab, 0xffffffff;\n"
        "  selp.s32 $0, 1, 0, p_any;\n"
        "}",
        "=r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _warp_any_gt_075_pair(
    d0: cutlass.Float32,
    d1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int32:
    """Return uniform 1 if any lane has d0 > 0.75f or d1 > 0.75f (ordered gt, NaN -> false)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(d0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d1).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred pa, pb, pab, p_any;\n"
        "  setp.gt.f32 pa, $1, 0f3F400000;\n"
        "  setp.gt.f32 pb, $2, 0f3F400000;\n"
        "  or.pred pab, pa, pb;\n"
        "  vote.sync.any.pred p_any, pab, 0xffffffff;\n"
        "  selp.s32 $0, 1, 0, p_any;\n"
        "}",
        "=r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.jit
def _pack_p_reg_to_a(
    u01_lo: cutlass.Uint32,
    u01_hi: cutlass.Uint32,
    u23_lo: cutlass.Uint32,
    u23_hi: cutlass.Uint32,
    lane: cutlass.Int32,
):
    """Zero-SMEM register-direct P -> PV MMA A-fragment via shfl.sync.idx + prmt.b32."""
    tid_g = lane & cutlass.Int32(3)
    p_s0 = (lane & cutlass.Int32(28)) + ((tid_g & cutlass.Int32(1)) << cutlass.Int32(1))
    p_s1 = p_s0 + cutlass.Int32(1)
    p_sel = cutlass.Uint32(0x5410) + cutlass.Uint32((tid_g >> cutlass.Int32(1)) * cutlass.Int32(0x2222))
    a0 = byte_perm(_shfl_idx_u32_sync(u01_lo, p_s0), _shfl_idx_u32_sync(u01_lo, p_s1), p_sel)
    a1 = byte_perm(_shfl_idx_u32_sync(u01_hi, p_s0), _shfl_idx_u32_sync(u01_hi, p_s1), p_sel)
    a2 = byte_perm(_shfl_idx_u32_sync(u23_lo, p_s0), _shfl_idx_u32_sync(u23_lo, p_s1), p_sel)
    a3 = byte_perm(_shfl_idx_u32_sync(u23_hi, p_s0), _shfl_idx_u32_sync(u23_hi, p_s1), p_sel)
    return a0, a1, a2, a3


@cute.jit
def _issue_kv_stage_ptrs(
    k_dst0: cutlass.Uint32,
    v_dst0: cutlass.Uint32,
    k_src0: cutlass.Uint64,
    v_src0: cutlass.Uint64,
    k_src_step: cutlass.Uint64,
    v_src_step: cutlass.Uint64,
    head_dim: cutlass.Constexpr[int],
    bc: cutlass.Constexpr[int],
):
    """Hoisted-pointer 16B cp.async.cg K+V tile load (zero IMAD/LEA per tile)."""
    k_chunks_per_row = head_dim // 16
    k_s_step = _THREADS // k_chunks_per_row
    k_iters = bc // k_s_step
    v_chunks_per_row = bc // 16
    v_d_step = _THREADS // v_chunks_per_row
    v_iters = head_dim // v_d_step

    k_dst = k_dst0
    k_src = k_src0
    for _ in cutlass.range_constexpr(k_iters):
        _cp_async_cg_16_u32(k_dst, k_src)
        k_dst = k_dst + cutlass.Uint32(2048)
        k_src = k_src + k_src_step

    v_dst = v_dst0
    v_src = v_src0
    for _ in cutlass.range_constexpr(v_iters):
        _cp_async_cg_16_u32(v_dst, v_src)
        v_dst = v_dst + cutlass.Uint32(2048)
        v_src = v_src + v_src_step


@cute.kernel
def _mxfp8_attn_fwd_kernel(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
    V_u8: cute.Tensor,
    Vs_u8: cute.Tensor,
    O_u32: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    causal: cutlass.Int32,
    total_work: cutlass.Int32,
    prefill_tile_order: cutlass.Int32,
    pdl: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
    bc: cutlass.Constexpr[int],
    stages: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    if pdl != cutlass.Int32(0):
        pdl_wait_fence()

    n_kblk = head_dim // 32
    n_v_kblk = bc // 32
    n_qk_tiles = bc // 8
    n_qk_pairs = n_qk_tiles // 2
    n_pv_tiles = head_dim // 8
    n_pv_pairs = n_pv_tiles // 2
    n_scale_words = (n_kblk + 3) // 4
    stage_k_bytes = bc * head_dim
    stage_v_bytes = head_dim * bc
    use_smem_q = head_dim == 256

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    row = lane >> cutlass.Int32(2)
    tid_g = lane & cutlass.Int32(3)

    # Zero-SMEM P:
    # D=32/64: stages=3 -> 24 KiB; D=128: stages=3 -> 48 KiB (2 CTAs/SM);
    # D=256: stages=2 + 16 KiB s_Q -> 48 KiB (2 CTAs/SM!).
    smem = cutlass.utils.SmemAllocator()
    s_K = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((stages * stage_k_bytes,)), byte_alignment=1024)
    s_V = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((stages * stage_v_bytes,)), byte_alignment=1024)
    s_Q = s_K
    if cutlass.const_expr(use_smem_q):
        s_Q = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_BR * head_dim,)), byte_alignment=1024)

    s_K_base = cutlass.Uint32(s_K.iterator.toint())
    s_V_base = cutlass.Uint32(s_V.iterator.toint())
    s_Q_base = cutlass.Uint32(s_Q.iterator.toint())
    v_k_delta = s_V_base - s_K_base

    # Loop-invariant ldmatrix.x4 coordinates
    b_r16 = (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c32 = (lane & cutlass.Int32(8)) << cutlass.Int32(1)
    k_base0 = _swizzle_off(b_r16, b_c32, head_dim)
    v_base0 = _swizzle_off(b_r16, b_c32, bc)

    # Loop-invariant cp.async thread coordinates & SMEM offsets
    k_chunks_per_row = head_dim // 16
    k_s_step = _THREADS // k_chunks_per_row
    v_chunks_per_row = bc // 16
    v_d_step = _THREADS // v_chunks_per_row
    k_s0 = tidx // cutlass.Int32(k_chunks_per_row)
    k_d0 = (tidx & cutlass.Int32(k_chunks_per_row - 1)) << cutlass.Int32(4)
    k_dst_rel = cutlass.Uint32(_swizzle_off(k_s0, k_d0, head_dim))
    v_d0 = tidx // cutlass.Int32(v_chunks_per_row)
    v_s0 = (tidx & cutlass.Int32(v_chunks_per_row - 1)) << cutlass.Int32(4)
    v_dst_rel = cutlass.Uint32(_swizzle_off(v_d0, v_s0, bc))

    q_tiles_per_head = seq_q >> cutlass.Int32(6)
    wu_per_batch = num_q_heads * q_tiles_per_head
    bh_count = batch * num_q_heads
    gqa_group = num_q_heads // num_kv_heads
    wu_per_kv = q_tiles_per_head * gqa_group
    kv_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(head_dim)
    H_kv_times_S = cutlass.Int64(num_kv_heads) * cutlass.Int64(seq_k)
    n_kv_tiles_full = seq_k // cutlass.Int32(bc)
    ks_tile_stride = cutlass.Uint32(num_kv_heads * cutlass.Int32(n_kblk))
    vs_tile_stride = cutlass.Uint32(num_kv_heads * cutlass.Int32(n_v_kblk))
    k_src_step = cutlass.Uint64(cutlass.Int64(k_s_step) * kv_row_stride)
    v_src_step = cutlass.Uint64(cutlass.Int64(v_d_step) * H_kv_times_S)
    k_tile_byte_step = cutlass.Uint32(cutlass.Int32(bc) * num_kv_heads * cutlass.Int32(head_dim))
    v_tile_byte_step = cutlass.Uint64(bc)

    K_gmem_base = cutlass.Uint64(K_u8.iterator.toint())
    V_gmem_base = cutlass.Uint64(V_u8.iterator.toint())
    Ks_gmem_base = cutlass.Uint64(Ks_u8.iterator.toint())
    Vs_gmem_base = cutlass.Uint64(Vs_u8.iterator.toint())
    Q_gmem_base = cutlass.Uint64(Q_u32.iterator.toint())

    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    eff_scale_log2 = softmax_scale_log2
    if cutlass.const_expr(head_dim == 128):
        if softmax_scale_log2 == cutlass.Float32(0.0):
            eff_scale_log2 = cutlass.Float32(1.0)
    p_sf_u32 = cutlass.Uint32(_P_SCALE_UE8M0)

    # Row-major rmem layouts (stride=(4, 1)): contiguous 4-word MMA fragments
    qfrag_k = 1 if use_smem_q else n_kblk
    qfrag = cute.make_rmem_tensor(cute.make_layout((qfrag_k, 4), stride=(4, 1)), cutlass.Uint32)
    qs_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    ks_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    s_frag = cute.make_rmem_tensor(cute.make_layout((n_qk_tiles, 4), stride=(4, 1)), cutlass.Float32)
    pv_acc = cute.make_rmem_tensor(cute.make_layout((n_pv_tiles, 4), stride=(4, 1)), cutlass.Float32)

    wu = bidx
    while wu < total_work:
        b = cutlass.Int32(0)
        h = cutlass.Int32(0)
        q_tile = cutlass.Int32(0)
        if prefill_tile_order != cutlass.Int32(0):
            b = wu // wu_per_batch
            rem = wu - b * wu_per_batch
            qt_raw = rem // num_q_heads
            h = rem - qt_raw * num_q_heads
            if causal != cutlass.Int32(0):
                q_tile = (q_tiles_per_head - cutlass.Int32(1)) - qt_raw
            else:
                q_tile = qt_raw
        else:
            if causal != cutlass.Int32(0):
                # LPT (longest causal q_tile first) with GQA-adjacent h for L2 KV sharing
                qt_rev = wu // bh_count
                bh = wu - qt_rev * bh_count
                b = bh // num_q_heads
                h = bh - b * num_q_heads
                q_tile = (q_tiles_per_head - cutlass.Int32(1)) - qt_rev
            else:
                # GQA-grouped order (b, h_kv, q_tile, h_in_group): all gqa_group Q-heads hit same K/V in L2
                b = wu // wu_per_batch
                rem = wu - b * wu_per_batch
                h_kv_ord = rem // wu_per_kv
                rem2 = rem - h_kv_ord * wu_per_kv
                q_tile = rem2 // gqa_group
                g_ord = rem2 - q_tile * gqa_group
                h = h_kv_ord * gqa_group + g_ord

        h_kv = h // gqa_group
        q_cta_min = q_tile << cutlass.Int32(6)
        q_row_base = q_cta_min + (warp << cutlass.Int32(4))

        # Load Q (register-resident for D<=128, swizzled smem for D=256)
        if cutlass.const_expr(use_smem_q):
            q_byte_stride = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim)
            Q_cta_addr = Q_gmem_base + cutlass.Uint64(
                (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_cta_min)) * q_byte_stride
                + cutlass.Int64(h * cutlass.Int32(head_dim))
            )
            q_ops = (_BR * head_dim) // 16
            q_chunks = head_dim // 16
            q_r_step = _THREADS // q_chunks  # 8 rows/iter
            q_iters = q_ops // _THREADS
            qr0 = tidx // cutlass.Int32(q_chunks)
            qc0 = (tidx & cutlass.Int32(q_chunks - 1)) << cutlass.Int32(4)
            q_dst_p = s_Q_base + cutlass.Uint32(_swizzle_off(qr0, qc0, head_dim))
            q_src_p = Q_cta_addr + cutlass.Uint64(cutlass.Int64(qr0) * q_byte_stride + cutlass.Int64(qc0))
            q_src_step = cutlass.Uint64(cutlass.Int64(q_r_step) * q_byte_stride)
            for _ in cutlass.range_constexpr(q_iters):
                _cp_async_cg_16_u32(q_dst_p, q_src_p)
                q_dst_p = q_dst_p + cutlass.Uint32(2048)
                q_src_p = q_src_p + q_src_step
        else:
            q_row_stride_u32 = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 4)
            Q_base_u32 = (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_row_base)) * q_row_stride_u32 + cutlass.Int64(h * cutlass.Int32(head_dim // 4))
            q_r0_off = Q_base_u32 + cutlass.Int64(row) * q_row_stride_u32
            q_r8_off = Q_base_u32 + cutlass.Int64(row + cutlass.Int32(8)) * q_row_stride_u32
            for kb in cutlass.range_constexpr(n_kblk):
                k4_lo = cutlass.Int64(kb * 8) + cutlass.Int64(tid_g)
                k4_hi = k4_lo + cutlass.Int64(4)
                qfrag[kb, 0] = Q_u32[q_r0_off + k4_lo]
                qfrag[kb, 1] = Q_u32[q_r8_off + k4_lo]
                qfrag[kb, 2] = Q_u32[q_r0_off + k4_hi]
                qfrag[kb, 3] = Q_u32[q_r8_off + k4_hi]

        # Vectorized Q UE8M0 scale load
        Qs_addr = cutlass.Uint64(Qs_u8.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(b) * cutlass.Int64(seq_q >> cutlass.Int32(4)) + cutlass.Int64((q_tile << cutlass.Int32(2)) + warp))
            * cutlass.Int64(num_q_heads * cutlass.Int32(n_kblk))
            + cutlass.Int64(h * cutlass.Int32(n_kblk))
        )
        if cutlass.const_expr(head_dim == 32):
            qs_w[0] = _ldg_nc_u8(Qs_addr)
        elif cutlass.const_expr(head_dim == 64):
            qs_w[0] = _ldg_nc_u16(Qs_addr)
        elif cutlass.const_expr(head_dim == 128):
            qs_w[0] = ldg32_nc(Qs_addr)
        else:
            qs_w[0] = ldg32_nc(Qs_addr)
            qs_w[1] = ldg32_nc(Qs_addr + cutlass.Uint64(4))

        # Hoisted per-work-unit K, V, Ks, Vs global pointers (tile 0)
        k_src_pf = K_gmem_base + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(seq_k) * kv_row_stride
            + cutlass.Int64(h_kv * cutlass.Int32(head_dim))
            + cutlass.Int64(k_s0) * kv_row_stride
            + cutlass.Int64(k_d0)
        )
        v_src_pf = V_gmem_base + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(head_dim) * H_kv_times_S
            + cutlass.Int64(h_kv) * cutlass.Int64(seq_k)
            + cutlass.Int64(v_d0) * H_kv_times_S
            + cutlass.Int64(v_s0)
        )
        ks_ptr = Ks_gmem_base + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(n_kv_tiles_full) * cutlass.Int64(num_kv_heads * cutlass.Int32(n_kblk))
            + cutlass.Int64(h_kv * cutlass.Int32(n_kblk))
        )
        vs_ptr = Vs_gmem_base + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(n_kv_tiles_full) * cutlass.Int64(num_kv_heads * cutlass.Int32(n_v_kblk))
            + cutlass.Int64(h_kv * cutlass.Int32(n_v_kblk))
        )

        m_lo = neg_inf
        m_hi = neg_inf
        l_lo = cutlass.Float32(0.0)
        l_hi = cutlass.Float32(0.0)
        for nt in cutlass.range_constexpr(n_pv_tiles):
            pv_acc[nt, 0] = cutlass.Float32(0.0)
            pv_acc[nt, 1] = cutlass.Float32(0.0)
            pv_acc[nt, 2] = cutlass.Float32(0.0)
            pv_acc[nt, 3] = cutlass.Float32(0.0)

        n_kv_tiles = n_kv_tiles_full
        if causal != cutlass.Int32(0):
            q_row_max_cta = q_cta_min + cutlass.Int32(_BR - 1)
            n_eff = (q_row_max_cta // cutlass.Int32(bc)) + cutlass.Int32(1)
            if n_eff < n_kv_tiles:
                n_kv_tiles = n_eff

        # 32-bit SMEM stage base addresses (ring-rotated; s_V stage = s_K stage + v_k_delta saves 3 regs)
        k_st_cur = s_K_base
        k_st_nxt = s_K_base + cutlass.Uint32(stage_k_bytes)
        k_st_pf = s_K_base + cutlass.Uint32(2 * stage_k_bytes)

        if cutlass.const_expr(stages == 2):
            # D=256 2-stage prologue: fuse s_Q + tile 0 + tile-0 Ks prefetch into 1 single wait+barrier!
            if n_kv_tiles > cutlass.Int32(0):
                _issue_kv_stage_ptrs(
                    k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                    k_src_pf, v_src_pf, k_src_step, v_src_step,
                    head_dim, bc,
                )
                k_src_pf = k_src_pf + cutlass.Uint64(k_tile_byte_step)
                v_src_pf = v_src_pf + v_tile_byte_step
                ks_w[0] = ldg32_nc(ks_ptr)
                ks_w[1] = ldg32_nc(ks_ptr + cutlass.Uint64(4))
                ks_ptr = ks_ptr + cutlass.Uint64(ks_tile_stride)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
        else:
            if cutlass.const_expr(use_smem_q):
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
            if n_kv_tiles > cutlass.Int32(0):
                _issue_kv_stage_ptrs(
                    k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                    k_src_pf, v_src_pf, k_src_step, v_src_step,
                    head_dim, bc,
                )
                k_src_pf = k_src_pf + cutlass.Uint64(k_tile_byte_step)
                v_src_pf = v_src_pf + v_tile_byte_step
                cute.arch.cp_async_commit_group()
                if cutlass.Int32(1) < n_kv_tiles:
                    _issue_kv_stage_ptrs(
                        k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                        k_src_pf, v_src_pf, k_src_step, v_src_step,
                        head_dim, bc,
                    )
                    k_src_pf = k_src_pf + cutlass.Uint64(k_tile_byte_step)
                    v_src_pf = v_src_pf + v_tile_byte_step
                cute.arch.cp_async_commit_group()
                # Software-pipeline tile-0 Ks load behind prologue wait+barrier (0 L2 stall on QK!)
                if cutlass.const_expr(head_dim == 32):
                    ks_w[0] = _ldg_nc_u8(ks_ptr)
                elif cutlass.const_expr(head_dim == 64):
                    ks_w[0] = _ldg_nc_u16(ks_ptr)
                else:
                    ks_w[0] = ldg32_nc(ks_ptr)
                ks_ptr = ks_ptr + cutlass.Uint64(ks_tile_stride)
                cute.arch.cp_async_wait_group(1)
                cute.arch.barrier()

        q_ldm_base0 = cutlass.Uint32(0)
        if cutlass.const_expr(use_smem_q):
            q_ldm_row = (warp << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
            q_ldm_base0 = cutlass.Uint32(_swizzle_off(q_ldm_row, lane & cutlass.Int32(16), head_dim))

        kv_tile = cutlass.Int32(0)
        while kv_tile < n_kv_tiles:
            if cutlass.const_expr(stages == 2):
                # 2-stage: s_curr is ready, s_next is free -> prefetch kv_tile + 1 into s_next
                if kv_tile + cutlass.Int32(1) < n_kv_tiles:
                    _issue_kv_stage_ptrs(
                        k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                        k_src_pf, v_src_pf, k_src_step, v_src_step,
                        head_dim, bc,
                    )
                    k_src_pf = k_src_pf + cutlass.Uint64(k_tile_byte_step)
                    v_src_pf = v_src_pf + v_tile_byte_step
                cute.arch.cp_async_commit_group()
            else:
                # 3-stage: prefetch kv_tile + 2 into free stage s_pf
                if kv_tile + cutlass.Int32(2) < n_kv_tiles:
                    _issue_kv_stage_ptrs(
                        k_st_pf + k_dst_rel, k_st_pf + v_k_delta + v_dst_rel,
                        k_src_pf, v_src_pf, k_src_step, v_src_step,
                        head_dim, bc,
                    )
                    k_src_pf = k_src_pf + cutlass.Uint64(k_tile_byte_step)
                    v_src_pf = v_src_pf + v_tile_byte_step
                cute.arch.cp_async_commit_group()

            # QK with OUTER-kb, INNER-np ordering (zero accumulator RAW stalls, max A-operand reuse)
            if cutlass.const_expr(use_smem_q):
                for kb in cutlass.range_constexpr(n_kblk):
                    q_off_kb = s_Q_base + (q_ldm_base0 ^ cutlass.Uint32((kb & 3) << 5)) + cutlass.Uint32((kb >> 2) * 128)
                    qa0, qa1, qa2, qa3 = ldmatrix_x4(q_off_kb)
                    k_off_kb = k_st_cur + cutlass.Uint32((k_base0 ^ cutlass.Int32((kb & 3) << 5)) + (kb >> 2) * 128)
                    for np in cutlass.range_constexpr(n_qk_pairs):
                        b00, b01, b10, b11 = ldmatrix_x4(k_off_kb + cutlass.Uint32(np * 16 * head_dim))
                        nt0 = np * 2
                        nt1 = nt0 + 1
                        if cutlass.const_expr(kb == 0):
                            z0 = cutlass.Float32(0.0)
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qs_w[0], ks_w[0],
                                0, 0,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qs_w[0], ks_w[0],
                                0, 0,
                            )
                        else:
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3],
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qs_w[kb // 4], ks_w[kb // 4],
                                kb & 3, kb & 3,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3],
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qs_w[kb // 4], ks_w[kb // 4],
                                kb & 3, kb & 3,
                            )
            else:
                for kb in cutlass.range_constexpr(n_kblk):
                    k_off_kb = k_st_cur + cutlass.Uint32(k_base0 ^ cutlass.Int32((kb & 3) << 5))
                    qa0 = qfrag[kb, 0]
                    qa1 = qfrag[kb, 1]
                    qa2 = qfrag[kb, 2]
                    qa3 = qfrag[kb, 3]
                    qsw = qs_w[kb // 4]
                    ksw = ks_w[kb // 4]
                    for np in cutlass.range_constexpr(n_qk_pairs):
                        b00, b01, b10, b11 = ldmatrix_x4(k_off_kb + cutlass.Uint32(np * 16 * head_dim))
                        nt0 = np * 2
                        nt1 = nt0 + 1
                        if cutlass.const_expr(kb == 0):
                            z0 = cutlass.Float32(0.0)
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qsw, ksw,
                                0, 0,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qsw, ksw,
                                0, 0,
                            )
                        else:
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3],
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qsw, ksw,
                                kb & 3, kb & 3,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3],
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qsw, ksw,
                                kb & 3, kb & 3,
                            )

            # Software-pipeline NEXT tile's Ks load right after QK (~700+ cycles latency hiding!)
            if kv_tile + cutlass.Int32(1) < n_kv_tiles:
                if cutlass.const_expr(head_dim == 32):
                    ks_w[0] = _ldg_nc_u8(ks_ptr)
                elif cutlass.const_expr(head_dim == 64):
                    ks_w[0] = _ldg_nc_u16(ks_ptr)
                elif cutlass.const_expr(head_dim == 128):
                    ks_w[0] = ldg32_nc(ks_ptr)
                else:
                    ks_w[0] = ldg32_nc(ks_ptr)
                    ks_w[1] = ldg32_nc(ks_ptr + cutlass.Uint64(4))
                ks_ptr = ks_ptr + cutlass.Uint64(ks_tile_stride)

            # True CTA-uniform branch skip on causal mask (zero mask instructions on non-causal & interior tiles!)
            if causal != cutlass.Int32(0):
                kv_col_start = kv_tile * cutlass.Int32(bc)
                if kv_col_start + cutlass.Int32(bc) > (q_row_base & cutlass.Int32(-64)):
                    _no_ifcvt_fence()
                    q0 = q_row_base + row
                    q8 = q0 + cutlass.Int32(8)
                    kc_base = kv_col_start + (tid_g << cutlass.Int32(1))
                    for nt in cutlass.range_constexpr(n_qk_tiles):
                        kc0 = kc_base + cutlass.Int32(nt * 8)
                        kc1 = kc0 + cutlass.Int32(1)
                        if kc0 > q0:
                            s_frag[nt, 0] = neg_inf
                        if kc1 > q0:
                            s_frag[nt, 1] = neg_inf
                        if kc0 > q8:
                            s_frag[nt, 2] = neg_inf
                        if kc1 > q8:
                            s_frag[nt, 3] = neg_inf

            if cutlass.const_expr(head_dim == 128):
                if softmax_scale_log2 == cutlass.Float32(0.0):
                    _no_ifcvt_fence()
                    for nt in cutlass.range_constexpr(n_qk_tiles):
                        for j in cutlass.range_constexpr(4):
                            if s_frag[nt, j] != neg_inf:
                                s_frag[nt, j] = mul_rn_f32(s_frag[nt, j], cutlass.Float32(0.0))

            # Vectorized L1/L2-cached V scales (overlapped with softmax: ~200+ cycles before PV!)
            vs_word = cutlass.Uint32(0)
            if cutlass.const_expr(n_v_kblk == 1):
                vs_word = _ldg_nc_u8(vs_ptr)
            elif cutlass.const_expr(n_v_kblk == 2):
                vs_word = _ldg_nc_u16(vs_ptr)
            else:
                vs_word = ldg32_nc(vs_ptr)
            vs_ptr = vs_ptr + cutlass.Uint64(vs_tile_stride)

            # Online softmax max reduction
            lmax_lo = neg_inf
            lmax_hi = neg_inf
            for nt in cutlass.range_constexpr(n_qk_tiles):
                lmax_lo = fmax_f32(lmax_lo, fmax_f32(s_frag[nt, 0], s_frag[nt, 1]))
                lmax_hi = fmax_f32(lmax_hi, fmax_f32(s_frag[nt, 2], s_frag[nt, 3]))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(2)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(2)))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(1)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(1)))

            v_st_cur_addr = k_st_cur + v_k_delta
            if cutlass.const_expr(head_dim == 128):
                # D=128 (Bc=64, min_blocks_per_mp=2): lazy FP8-headroom rescale + SIMD FADD2/FFMA2 softmax
                if m_lo == neg_inf:
                    m_lo = lmax_lo
                if m_hi == neg_inf:
                    m_hi = lmax_hi

                d_lo = (lmax_lo - m_lo) * eff_scale_log2
                d_hi = (lmax_hi - m_hi) * eff_scale_log2
                if _warp_any_gt_075_pair(d_lo, d_hi) != cutlass.Int32(0):
                    _no_ifcvt_fence()
                    alpha_lo = cutlass.Float32(1.0)
                    if d_lo > cutlass.Float32(0.75):
                        alpha_lo = ex2_approx_f32(cutlass.Float32(0.0) - d_lo)
                        m_lo = lmax_lo
                    alpha_hi = cutlass.Float32(1.0)
                    if d_hi > cutlass.Float32(0.75):
                        alpha_hi = ex2_approx_f32(cutlass.Float32(0.0) - d_hi)
                        m_hi = lmax_hi
                    l_lo = l_lo * alpha_lo
                    l_hi = l_hi * alpha_hi
                    for nt in cutlass.range_constexpr(n_pv_tiles):
                        pv_acc[nt, 0], pv_acc[nt, 1] = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], alpha_lo, alpha_lo)
                        pv_acc[nt, 2], pv_acc[nt, 3] = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], alpha_hi, alpha_hi)

                neg_m_lo = cutlass.Float32(0.0)
                if m_lo != neg_inf:
                    neg_m_lo = cutlass.Float32(0.0) - m_lo
                neg_m_hi = cutlass.Float32(0.0)
                if m_hi != neg_inf:
                    neg_m_hi = cutlass.Float32(0.0) - m_hi
                p_bias = cutlass.Float32(_P_EXP_BIAS_F32)

                lsum_lo0 = cutlass.Float32(0.0)
                lsum_lo1 = cutlass.Float32(0.0)
                lsum_hi0 = cutlass.Float32(0.0)
                lsum_hi1 = cutlass.Float32(0.0)
                u01_lo, lsum_lo0, lsum_lo1 = _softmax_pair_f32x2_to_fp8_ord(
                    s_frag[0, 0], s_frag[0, 1], s_frag[1, 0], s_frag[1, 1],
                    neg_m_lo, eff_scale_log2, p_bias, lsum_lo0, lsum_lo1,
                )
                u01_hi, lsum_hi0, lsum_hi1 = _softmax_pair_f32x2_to_fp8_ord(
                    s_frag[0, 2], s_frag[0, 3], s_frag[1, 2], s_frag[1, 3],
                    neg_m_hi, eff_scale_log2, p_bias, lsum_hi0, lsum_hi1,
                )
                u23_lo, lsum_lo0, lsum_lo1 = _softmax_pair_f32x2_to_fp8_ord(
                    s_frag[2, 0], s_frag[2, 1], s_frag[3, 0], s_frag[3, 1],
                    neg_m_lo, eff_scale_log2, p_bias, lsum_lo0, lsum_lo1,
                )
                u23_hi, lsum_hi0, lsum_hi1 = _softmax_pair_f32x2_to_fp8_ord(
                    s_frag[2, 2], s_frag[2, 3], s_frag[3, 2], s_frag[3, 3],
                    neg_m_hi, eff_scale_log2, p_bias, lsum_hi0, lsum_hi1,
                )

                a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo, u01_hi, u23_lo, u23_hi, lane)

                u01_lo1 = cutlass.Uint32(0)
                u01_hi1 = cutlass.Uint32(0)
                u23_lo1 = cutlass.Uint32(0)
                u23_hi1 = cutlass.Uint32(0)

                v_kb0 = v_st_cur_addr + cutlass.Uint32(v_base0)
                for np in cutlass.range_constexpr(n_pv_pairs):
                    b00, b01, b10, b11 = ldmatrix_x4(v_kb0 + cutlass.Uint32(np * 16 * bc))
                    p_nt0 = np * 2
                    p_nt1 = p_nt0 + 1
                    pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                        a0, a1, a2, a3,
                        b00, b01,
                        p_sf_u32, vs_word,
                        0, 0,
                    )
                    pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                        a0, a1, a2, a3,
                        b10, b11,
                        p_sf_u32, vs_word,
                        0, 0,
                    )
                    if cutlass.const_expr(np == 0):
                        u01_lo1, lsum_lo0, lsum_lo1 = _softmax_pair_f32x2_to_fp8_ord(
                            s_frag[4, 0], s_frag[4, 1], s_frag[5, 0], s_frag[5, 1],
                            neg_m_lo, eff_scale_log2, p_bias, lsum_lo0, lsum_lo1,
                        )
                        u01_hi1, lsum_hi0, lsum_hi1 = _softmax_pair_f32x2_to_fp8_ord(
                            s_frag[4, 2], s_frag[4, 3], s_frag[5, 2], s_frag[5, 3],
                            neg_m_hi, eff_scale_log2, p_bias, lsum_hi0, lsum_hi1,
                        )
                    if cutlass.const_expr(np == 2):
                        u23_lo1, lsum_lo0, lsum_lo1 = _softmax_pair_f32x2_to_fp8_ord(
                            s_frag[6, 0], s_frag[6, 1], s_frag[7, 0], s_frag[7, 1],
                            neg_m_lo, eff_scale_log2, p_bias, lsum_lo0, lsum_lo1,
                        )
                        u23_hi1, lsum_hi0, lsum_hi1 = _softmax_pair_f32x2_to_fp8_ord(
                            s_frag[6, 2], s_frag[6, 3], s_frag[7, 2], s_frag[7, 3],
                            neg_m_hi, eff_scale_log2, p_bias, lsum_hi0, lsum_hi1,
                        )

                a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo1, u01_hi1, u23_lo1, u23_hi1, lane)
                lsum_lo = lsum_lo0 + lsum_lo1
                lsum_hi = lsum_hi0 + lsum_hi1
                v_kb1 = v_st_cur_addr + cutlass.Uint32(v_base0 ^ cutlass.Int32(32))
                for np in cutlass.range_constexpr(n_pv_pairs):
                    b00, b01, b10, b11 = ldmatrix_x4(v_kb1 + cutlass.Uint32(np * 16 * bc))
                    p_nt0 = np * 2
                    p_nt1 = p_nt0 + 1
                    pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                        a0, a1, a2, a3,
                        b00, b01,
                        p_sf_u32, vs_word,
                        0, 1,
                    )
                    pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                        a0, a1, a2, a3,
                        b10, b11,
                        p_sf_u32, vs_word,
                        0, 1,
                    )
                    if cutlass.const_expr(np == 0):
                        lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
                        lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
                    if cutlass.const_expr(np == 1):
                        lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                        lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                        l_lo = l_lo + lsum_lo
                        l_hi = l_hi + lsum_hi
            else:
                # D=32/64 (min_blocks_per_mp=3/4, tight 128..168 reg budget): zero-spill inline PTX softmax
                new_m_lo = fmax_f32(m_lo, lmax_lo)
                new_m_hi = fmax_f32(m_hi, lmax_hi)
                alpha_lo = cutlass.Float32(1.0)
                if new_m_lo > m_lo:
                    if m_lo != neg_inf:
                        alpha_lo = ex2_approx_f32((m_lo - new_m_lo) * softmax_scale_log2)
                    m_lo = new_m_lo
                alpha_hi = cutlass.Float32(1.0)
                if new_m_hi > m_hi:
                    if m_hi != neg_inf:
                        alpha_hi = ex2_approx_f32((m_hi - new_m_hi) * softmax_scale_log2)
                    m_hi = new_m_hi

                if _warp_any_ne_one_pair(alpha_lo, alpha_hi) != cutlass.Int32(0):
                    _no_ifcvt_fence()
                    l_lo = l_lo * alpha_lo
                    l_hi = l_hi * alpha_hi
                    for nt in cutlass.range_constexpr(n_pv_tiles):
                        pv_acc[nt, 0], pv_acc[nt, 1] = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], alpha_lo, alpha_lo)
                        pv_acc[nt, 2], pv_acc[nt, 3] = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], alpha_hi, alpha_hi)

                if cutlass.const_expr(bc == 64):
                    lsum_lo0 = cutlass.Float32(0.0)
                    lsum_lo1 = cutlass.Float32(0.0)
                    lsum_hi0 = cutlass.Float32(0.0)
                    lsum_hi1 = cutlass.Float32(0.0)
                    u01_lo, lsum_lo0, lsum_lo1 = _softmax_pair_to_fp8_ord(
                        s_frag[0, 0], s_frag[0, 1], s_frag[1, 0], s_frag[1, 1],
                        m_lo, softmax_scale_log2, lsum_lo0, lsum_lo1,
                    )
                    u01_hi, lsum_hi0, lsum_hi1 = _softmax_pair_to_fp8_ord(
                        s_frag[0, 2], s_frag[0, 3], s_frag[1, 2], s_frag[1, 3],
                        m_hi, softmax_scale_log2, lsum_hi0, lsum_hi1,
                    )
                    u23_lo, lsum_lo0, lsum_lo1 = _softmax_pair_to_fp8_ord(
                        s_frag[2, 0], s_frag[2, 1], s_frag[3, 0], s_frag[3, 1],
                        m_lo, softmax_scale_log2, lsum_lo0, lsum_lo1,
                    )
                    u23_hi, lsum_hi0, lsum_hi1 = _softmax_pair_to_fp8_ord(
                        s_frag[2, 2], s_frag[2, 3], s_frag[3, 2], s_frag[3, 3],
                        m_hi, softmax_scale_log2, lsum_hi0, lsum_hi1,
                    )

                    a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo, u01_hi, u23_lo, u23_hi, lane)

                    u01_lo1 = cutlass.Uint32(0)
                    u01_hi1 = cutlass.Uint32(0)
                    u23_lo1 = cutlass.Uint32(0)
                    u23_hi1 = cutlass.Uint32(0)

                    v_kb0 = v_st_cur_addr + cutlass.Uint32(v_base0)
                    for np in cutlass.range_constexpr(n_pv_pairs):
                        b00, b01, b10, b11 = ldmatrix_x4(v_kb0 + cutlass.Uint32(np * 16 * bc))
                        p_nt0 = np * 2
                        p_nt1 = p_nt0 + 1
                        pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                            pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                            a0, a1, a2, a3,
                            b00, b01,
                            p_sf_u32, vs_word,
                            0, 0,
                        )
                        pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                            pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                            a0, a1, a2, a3,
                            b10, b11,
                            p_sf_u32, vs_word,
                            0, 0,
                        )
                        if cutlass.const_expr(np == 0):
                            u01_lo1, lsum_lo0, lsum_lo1 = _softmax_pair_to_fp8_ord(
                                s_frag[4, 0], s_frag[4, 1], s_frag[5, 0], s_frag[5, 1],
                                m_lo, softmax_scale_log2, lsum_lo0, lsum_lo1,
                            )
                            u01_hi1, lsum_hi0, lsum_hi1 = _softmax_pair_to_fp8_ord(
                                s_frag[4, 2], s_frag[4, 3], s_frag[5, 2], s_frag[5, 3],
                                m_hi, softmax_scale_log2, lsum_hi0, lsum_hi1,
                            )
                        if cutlass.const_expr(np == 1):
                            u23_lo1, lsum_lo0, lsum_lo1 = _softmax_pair_to_fp8_ord(
                                s_frag[6, 0], s_frag[6, 1], s_frag[7, 0], s_frag[7, 1],
                                m_lo, softmax_scale_log2, lsum_lo0, lsum_lo1,
                            )
                            u23_hi1, lsum_hi0, lsum_hi1 = _softmax_pair_to_fp8_ord(
                                s_frag[6, 2], s_frag[6, 3], s_frag[7, 2], s_frag[7, 3],
                                m_hi, softmax_scale_log2, lsum_hi0, lsum_hi1,
                            )

                    a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo1, u01_hi1, u23_lo1, u23_hi1, lane)
                    lsum_lo = lsum_lo0 + lsum_lo1
                    lsum_hi = lsum_hi0 + lsum_hi1
                    v_kb1 = v_st_cur_addr + cutlass.Uint32(v_base0 ^ cutlass.Int32(32))
                    for np in cutlass.range_constexpr(n_pv_pairs):
                        b00, b01, b10, b11 = ldmatrix_x4(v_kb1 + cutlass.Uint32(np * 16 * bc))
                        p_nt0 = np * 2
                        p_nt1 = p_nt0 + 1
                        pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                            pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                            a0, a1, a2, a3,
                            b00, b01,
                            p_sf_u32, vs_word,
                            0, 1,
                        )
                        pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                            pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                            a0, a1, a2, a3,
                            b10, b11,
                            p_sf_u32, vs_word,
                            0, 1,
                        )
                        if cutlass.const_expr(np == 0):
                            lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
                            lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
                        if cutlass.const_expr(np == 1):
                            lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                            lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                            l_lo = l_lo + lsum_lo
                            l_hi = l_hi + lsum_hi
                else:
                    # D=32 (Bc=128, n_v_kblk=4): fused per-kb softmax+PV eliminates p_u32 (16 regs) & keeps REG <= 168, STACK=0
                    lsum_lo0 = cutlass.Float32(0.0)
                    lsum_lo1 = cutlass.Float32(0.0)
                    lsum_hi0 = cutlass.Float32(0.0)
                    lsum_hi1 = cutlass.Float32(0.0)
                    for kb in cutlass.range_constexpr(n_v_kblk):
                        nt0 = kb * 4
                        nt1 = nt0 + 1
                        nt2 = nt0 + 2
                        nt3 = nt0 + 3

                        u01_lo, lsum_lo0, lsum_lo1 = _softmax_pair_to_fp8_ord(
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt1, 0], s_frag[nt1, 1],
                            m_lo, softmax_scale_log2, lsum_lo0, lsum_lo1,
                        )
                        u01_hi, lsum_hi0, lsum_hi1 = _softmax_pair_to_fp8_ord(
                            s_frag[nt0, 2], s_frag[nt0, 3], s_frag[nt1, 2], s_frag[nt1, 3],
                            m_hi, softmax_scale_log2, lsum_hi0, lsum_hi1,
                        )
                        u23_lo, lsum_lo0, lsum_lo1 = _softmax_pair_to_fp8_ord(
                            s_frag[nt2, 0], s_frag[nt2, 1], s_frag[nt3, 0], s_frag[nt3, 1],
                            m_lo, softmax_scale_log2, lsum_lo0, lsum_lo1,
                        )
                        u23_hi, lsum_hi0, lsum_hi1 = _softmax_pair_to_fp8_ord(
                            s_frag[nt2, 2], s_frag[nt2, 3], s_frag[nt3, 2], s_frag[nt3, 3],
                            m_hi, softmax_scale_log2, lsum_hi0, lsum_hi1,
                        )

                        a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo, u01_hi, u23_lo, u23_hi, lane)
                        v_kb_base = v_st_cur_addr + cutlass.Uint32(v_base0 ^ cutlass.Int32(kb << 5))
                        for np in cutlass.range_constexpr(n_pv_pairs):
                            b00, b01, b10, b11 = ldmatrix_x4(v_kb_base + cutlass.Uint32(np * 16 * bc))
                            p_nt0 = np * 2
                            p_nt1 = p_nt0 + 1
                            pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                                pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                                a0, a1, a2, a3,
                                b00, b01,
                                p_sf_u32, vs_word,
                                0, kb & 3,
                            )
                            pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                                pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                                a0, a1, a2, a3,
                                b10, b11,
                                p_sf_u32, vs_word,
                                0, kb & 3,
                            )

                    lsum_lo = lsum_lo0 + lsum_lo1
                    lsum_hi = lsum_hi0 + lsum_hi1
                    lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
                    lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
                    lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                    lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                    l_lo = l_lo + lsum_lo
                    l_hi = l_hi + lsum_hi

            # Single CTA barrier per KV tile: completes next stage AND releases curr stage
            if cutlass.const_expr(stages == 2):
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                k_tmp = k_st_cur
                k_st_cur = k_st_nxt
                k_st_nxt = k_tmp
            else:
                cute.arch.cp_async_wait_group(1)
                cute.arch.barrier()
                k_tmp = k_st_cur
                k_st_cur = k_st_nxt
                k_st_nxt = k_st_pf
                k_st_pf = k_tmp

            kv_tile = kv_tile + cutlass.Int32(1)

        if cutlass.const_expr(stages == 3):
            if n_kv_tiles > cutlass.Int32(0):
                cute.arch.cp_async_wait_group(0)

        # Epilogue: l_lo/l_hi hold 256*l while pv_acc already applied p_sf=2^-8 -> inv_l = 256 / l256
        inv_l_lo = _inv_l_p256_f32(l_lo)
        inv_l_hi = _inv_l_p256_f32(l_hi)

        if cutlass.const_expr(head_dim == 128):
            # Coalesced 128-bit streaming O store: 4 warps x 2 KiB swizzled slice of dead s_K
            ep_tidx = _live_i32(tidx)
            ep_warp = ep_tidx >> cutlass.Int32(5)
            ep_lane = ep_tidx & cutlass.Int32(31)
            ep_row = ep_lane >> cutlass.Int32(2)
            ep_tid_g = ep_lane & cutlass.Int32(3)
            r_in4 = ep_lane >> cutlass.Int32(3)
            c16_rd = ep_lane & cutlass.Int32(7)
            w_smem = _live_u32(s_K_base) + cutlass.Uint32(ep_warp << cutlass.Int32(11))
            w_row_off = cutlass.Uint32((ep_row << cutlass.Int32(7)) + (ep_tid_g << cutlass.Int32(2)))
            o_row_stride_u8 = cutlass.Int64(num_q_heads) * cutlass.Int64(256)
            O_warp_u8 = cutlass.Uint64(O_u32.iterator.toint()) + cutlass.Uint64(
                (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_row_base)) * o_row_stride_u8
                + cutlass.Int64(h << cutlass.Int32(8))
            )
            for ck in cutlass.range_constexpr(2):
                for lnt in cutlass.range_constexpr(8):
                    idx = ck * 8 + lnt
                    o0, o1 = mul_rn_f32x2(pv_acc[idx, 0], pv_acc[idx, 1], inv_l_lo, inv_l_lo)
                    o2, o3 = mul_rn_f32x2(pv_acc[idx, 2], pv_acc[idx, 3], inv_l_hi, inv_l_hi)
                    c16_sw = cutlass.Int32(lnt) ^ ep_row
                    s_off = w_smem + w_row_off + cutlass.Uint32(c16_sw << cutlass.Int32(4))
                    sts32(s_off, f32x2_to_bf16x2(o0, o1))
                    sts32(s_off + cutlass.Uint32(1024), f32x2_to_bf16x2(o2, o3))
                _syncwarp()
                g_ck = O_warp_u8 + cutlass.Uint64(ck * 128 + (c16_rd << cutlass.Int32(4)))
                for p in cutlass.range_constexpr(4):
                    r_p = cutlass.Int32(p * 4) + r_in4
                    c_sw = c16_rd ^ (r_p & cutlass.Int32(7))
                    v0, v1, v2, v3 = lds128(w_smem + cutlass.Uint32((r_p << cutlass.Int32(7)) + (c_sw << cutlass.Int32(4))))
                    _stg128_cs_u32(g_ck + cutlass.Uint64(cutlass.Int64(r_p) * o_row_stride_u8), v0, v1, v2, v3)
                if cutlass.const_expr(ck == 0):
                    _syncwarp()
        else:
            o_row_stride_u32 = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 2)
            O_base_u32 = (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_row_base)) * o_row_stride_u32 + cutlass.Int64(h * cutlass.Int32(head_dim // 2))
            o_r0_off = O_base_u32 + cutlass.Int64(row) * o_row_stride_u32
            o_r8_off = O_base_u32 + cutlass.Int64(row + cutlass.Int32(8)) * o_row_stride_u32
            for nt in cutlass.range_constexpr(n_pv_tiles):
                n_u32 = cutlass.Int64(nt * 4) + cutlass.Int64(tid_g)
                o0, o1 = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], inv_l_lo, inv_l_lo)
                o2, o3 = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], inv_l_hi, inv_l_hi)
                O_u32[o_r0_off + n_u32] = f32x2_to_bf16x2(o0, o1)
                O_u32[o_r8_off + n_u32] = f32x2_to_bf16x2(o2, o3)

        wu = wu + gdim
        if wu < total_work:
            cute.arch.barrier()

    if pdl != cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


@cute.jit
def mxfp8_attn_fwd_d32_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
    V_u8: cute.Tensor,
    Vs_u8: cute.Tensor,
    O_u32: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    causal: cutlass.Int32,
    total_work: cutlass.Int32,
    grid_x: cutlass.Int32,
    prefill_tile_order: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _mxfp8_attn_fwd_kernel(
            Q_u32, Qs_u8, K_u8, Ks_u8, V_u8, Vs_u8, O_u32,
            batch, num_q_heads, num_kv_heads, seq_q, seq_k,
            softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
            32, 128, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_attn_fwd_kernel(
            Q_u32, Qs_u8, K_u8, Ks_u8, V_u8, Vs_u8, O_u32,
            batch, num_q_heads, num_kv_heads, seq_q, seq_k,
            softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
            32, 128, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_attn_fwd_d64_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
    V_u8: cute.Tensor,
    Vs_u8: cute.Tensor,
    O_u32: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    causal: cutlass.Int32,
    total_work: cutlass.Int32,
    grid_x: cutlass.Int32,
    prefill_tile_order: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _mxfp8_attn_fwd_kernel(
            Q_u32, Qs_u8, K_u8, Ks_u8, V_u8, Vs_u8, O_u32,
            batch, num_q_heads, num_kv_heads, seq_q, seq_k,
            softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
            64, 64, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_attn_fwd_kernel(
            Q_u32, Qs_u8, K_u8, Ks_u8, V_u8, Vs_u8, O_u32,
            batch, num_q_heads, num_kv_heads, seq_q, seq_k,
            softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
            64, 64, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_attn_fwd_d128_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
    V_u8: cute.Tensor,
    Vs_u8: cute.Tensor,
    O_u32: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    causal: cutlass.Int32,
    total_work: cutlass.Int32,
    grid_x: cutlass.Int32,
    prefill_tile_order: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _mxfp8_attn_fwd_kernel(
            Q_u32, Qs_u8, K_u8, Ks_u8, V_u8, Vs_u8, O_u32,
            batch, num_q_heads, num_kv_heads, seq_q, seq_k,
            softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
            128, 64, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_attn_fwd_kernel(
            Q_u32, Qs_u8, K_u8, Ks_u8, V_u8, Vs_u8, O_u32,
            batch, num_q_heads, num_kv_heads, seq_q, seq_k,
            softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
            128, 64, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.jit
def _tma_load_k_d256(
    tma_k,
    mK_tma: cute.Tensor,
    sK_lo_g: cute.Tensor,
    sK_hi_g: cute.Tensor,
    mbar_ptr,
    mbar_u32: cutlass.Uint32,
    t64: cutlass.Int32,
    h_kv: cutlass.Int32,
    b: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Issue two 4D TMA (64x128 Swizzle<3,4,3>) copies for K[b, t64*64:(t64+1)*64, h_kv, 0:256].
    Must be called warp-uniformly by all 32 lanes (cute.copy elects lane 0 via elect.sync -1).
    """
    gK0 = cute.group_modes(
        cute.slice_(cute.local_tile(mK_tma, (64, 128, 1, 1), (t64, cutlass.Int32(0), h_kv, b)), (None, None, 0, 0)),
        0, 2,
    )
    gK1 = cute.group_modes(
        cute.slice_(cute.local_tile(mK_tma, (64, 128, 1, 1), (t64, cutlass.Int32(1), h_kv, b)), (None, None, 0, 0)),
        0, 2,
    )
    tKs0, tKg0 = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK_lo_g, gK0)
    tKs1, tKg1 = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK_hi_g, gK1)
    if lane == cutlass.Int32(0):
        mbarrier_arrive_expect_tx_u32(mbar_u32, cutlass.Uint32(16384))
    cute.copy(tma_k, tKg0, tKs0, tma_bar_ptr=mbar_ptr)
    cute.copy(tma_k, tKg1, tKs1, tma_bar_ptr=mbar_ptr)


@cute.jit
def _tma_load_v_d256(
    tma_v,
    mV_tma: cute.Tensor,
    sV_lo_g: cute.Tensor,
    sV_hi_g: cute.Tensor,
    mbar_ptr,
    mbar_u32: cutlass.Uint32,
    t64: cutlass.Int32,
    h_kv: cutlass.Int32,
    b: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Issue two 4D TMA (128x64 Swizzle<2,4,3>) copies for V[b, 0:256, h_kv, t64*64:(t64+1)*64].
    Must be called warp-uniformly by all 32 lanes (cute.copy elects lane 0 via elect.sync -1).
    """
    gV0 = cute.group_modes(
        cute.slice_(cute.local_tile(mV_tma, (128, 64, 1, 1), (cutlass.Int32(0), t64, h_kv, b)), (None, None, 0, 0)),
        0, 2,
    )
    gV1 = cute.group_modes(
        cute.slice_(cute.local_tile(mV_tma, (128, 64, 1, 1), (cutlass.Int32(1), t64, h_kv, b)), (None, None, 0, 0)),
        0, 2,
    )
    tVs0, tVg0 = cpasync.tma_partition(tma_v, cutlass.Int32(0), cute.make_layout(1), sV_lo_g, gV0)
    tVs1, tVg1 = cpasync.tma_partition(tma_v, cutlass.Int32(0), cute.make_layout(1), sV_hi_g, gV1)
    if lane == cutlass.Int32(0):
        mbarrier_arrive_expect_tx_u32(mbar_u32, cutlass.Uint32(16384))
    cute.copy(tma_v, tVg0, tVs0, tma_bar_ptr=mbar_ptr)
    cute.copy(tma_v, tVg1, tVs1, tma_bar_ptr=mbar_ptr)


@cute.kernel
def _mxfp8_attn_fwd_d256_kernel(
    tma_k,
    mK_tma: cute.Tensor,
    tma_v,
    mV_tma: cute.Tensor,
    sK_atom: cute.ComposedLayout,
    sV_atom: cute.ComposedLayout,
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
    Vs_u8: cute.Tensor,
    O_u32: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    causal: cutlass.Int32,
    total_work: cutlass.Int32,
    prefill_tile_order: cutlass.Int32,
    pdl: cutlass.Int32,
):
    """SM120 D=256 Round-4 4D-TMA fat-CTA kernel: 8 warps (2 warpgroups x 4M, strided Split-KV),
    Br=64, Bc=64, alternating K/V single-buffer 4D TMA pipeline (81 KiB SMEM, 1 CTA/SM, 2 warps/SP),
    early K-TMA issued before Softmax, 2-phase interleaved Softmax+PV, Issue #11 compliant fences,
    WG0/WG1 ping-pong stagger, and parallel 2-WG epilogue.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    if pdl != cutlass.Int32(0):
        pdl_wait_fence()

    wg = tidx >> cutlass.Int32(7)
    wg_tid = tidx & cutlass.Int32(127)
    warp = wg_tid >> cutlass.Int32(5)
    lane = wg_tid & cutlass.Int32(31)
    row = lane >> cutlass.Int32(2)
    tid_g = lane & cutlass.Int32(3)
    wg_bar = wg + cutlass.Int32(1)

    # 82 KiB SMEM: 16 KiB shared s_Q + 2 x (16 KiB s_K + 16 KiB s_V) + 4 mbarriers + 1 KiB s_ml.
    smem = cutlass.utils.SmemAllocator()
    s_Q = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_BR * 256,)), byte_alignment=1024)
    s_K0_lo = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_K0_hi = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_V0_lo = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    s_V0_hi = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    s_K1_lo = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_K1_hi = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_V1_lo = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    s_V1_hi = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    s_mbar = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((4,)), byte_alignment=128)
    s_ml = smem.allocate_tensor(cutlass.Float32, cute.make_layout((256,)), byte_alignment=128)

    s_K0_lo_g = cute.group_modes(s_K0_lo, 0, 2)
    s_K0_hi_g = cute.group_modes(s_K0_hi, 0, 2)
    s_V0_lo_g = cute.group_modes(s_V0_lo, 0, 2)
    s_V0_hi_g = cute.group_modes(s_V0_hi, 0, 2)
    s_K1_lo_g = cute.group_modes(s_K1_lo, 0, 2)
    s_K1_hi_g = cute.group_modes(s_K1_hi, 0, 2)
    s_V1_lo_g = cute.group_modes(s_V1_lo, 0, 2)
    s_V1_hi_g = cute.group_modes(s_V1_hi, 0, 2)

    s_Q_base = cutlass.Uint32(s_Q.iterator.toint())
    s_KV_base = cutlass.Uint32(s_K0_lo.iterator.toint())
    s_ml_base = cutlass.Uint32(s_ml.iterator.toint())
    wg_k_base = s_KV_base + cutlass.Uint32(wg << cutlass.Int32(15))
    wg_v_base = wg_k_base + cutlass.Uint32(16384)

    mbar_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_k0_u32 = mbar_base
    mbar_v0_u32 = mbar_base + cutlass.Uint32(8)
    mbar_k1_u32 = mbar_base + cutlass.Uint32(16)
    mbar_v1_u32 = mbar_base + cutlass.Uint32(24)
    my_mbar_k = mbar_base + cutlass.Uint32(wg << cutlass.Int32(4))
    my_mbar_v = my_mbar_k + cutlass.Uint32(8)

    # Loop-invariant ldmatrix.x4 coordinates:
    # - K uses Swizzle<3,4,3> on (64, 128) (two 8 KiB slabs for d=0..127 and d=128..255)
    # - V uses Swizzle<2,4,3> on (128, 64) (TMA SWIZZLE_64B: c16 ^ ((row >> 1) & 3))
    # - Q uses _swizzle_off(r, c, 256)
    b_r16 = (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    k_c16 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_r16 & cutlass.Int32(7))
    k_base0 = (b_r16 << cutlass.Int32(7)) + (k_c16 << cutlass.Int32(4))
    v_c16 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_r16 >> cutlass.Int32(1)) & cutlass.Int32(3))
    v_base0 = (b_r16 << cutlass.Int32(6)) + (v_c16 << cutlass.Int32(4))
    q_ldm_row = (warp << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
    q_ldm_addr = s_Q_base + cutlass.Uint32(_swizzle_off(q_ldm_row, lane & cutlass.Int32(16), 256))
    k_ldm_addr = wg_k_base + cutlass.Uint32(k_base0)
    v_ldm_addr = wg_v_base + cutlass.Uint32(v_base0)

    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    eff_scale_log2 = softmax_scale_log2
    if softmax_scale_log2 == cutlass.Float32(0.0):
        eff_scale_log2 = cutlass.Float32(1.0)
    p_sf_u32 = cutlass.Uint32(_P_SCALE_UE8M0)

    s_frag = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(4, 1)), cutlass.Float32)
    pv_acc = cute.make_rmem_tensor(cute.make_layout((32, 4), stride=(4, 1)), cutlass.Float32)

    wu = bidx
    while wu < total_work:
        if tidx == cutlass.Int32(0):
            mbarrier_init_u32(mbar_k0_u32, cutlass.Int32(1))
            mbarrier_init_u32(mbar_v0_u32, cutlass.Int32(1))
            mbarrier_init_u32(mbar_k1_u32, cutlass.Int32(1))
            mbarrier_init_u32(mbar_v1_u32, cutlass.Int32(1))
            fence_mbarrier_init_release()
        cute.arch.barrier()
        fence_proxy_async_cta()

        q_tiles_per_head = seq_q >> cutlass.Int32(6)
        wu_per_batch = num_q_heads * q_tiles_per_head
        gqa_group = num_q_heads // num_kv_heads
        n_kv32_full = seq_k >> cutlass.Int32(5)

        b = cutlass.Int32(0)
        h = cutlass.Int32(0)
        q_tile = cutlass.Int32(0)
        if prefill_tile_order != cutlass.Int32(0):
            b = wu // wu_per_batch
            rem = wu - b * wu_per_batch
            qt_raw = rem // num_q_heads
            h = rem - qt_raw * num_q_heads
            if causal != cutlass.Int32(0):
                q_tile = (q_tiles_per_head - cutlass.Int32(1)) - qt_raw
            else:
                q_tile = qt_raw
        else:
            if causal != cutlass.Int32(0):
                bh_count = batch * num_q_heads
                qt_rev = wu // bh_count
                bh = wu - qt_rev * bh_count
                b = bh // num_q_heads
                h = bh - b * num_q_heads
                q_tile = (q_tiles_per_head - cutlass.Int32(1)) - qt_rev
            else:
                wu_per_kv = q_tiles_per_head * gqa_group
                b = wu // wu_per_batch
                rem = wu - b * wu_per_batch
                h_kv_ord = rem // wu_per_kv
                rem2 = rem - h_kv_ord * wu_per_kv
                q_tile = rem2 // gqa_group
                g_ord = rem2 - q_tile * gqa_group
                h = h_kv_ord * gqa_group + g_ord

        h_kv = h // gqa_group
        q_cta_min = q_tile << cutlass.Int32(6)
        q_row_base = q_cta_min + (warp << cutlass.Int32(4))

        # Cooperative 256-thread s_Q load (4 cp.async/thread!)
        qr0 = tidx >> cutlass.Int32(4)
        qc0 = (tidx & cutlass.Int32(15)) << cutlass.Int32(4)
        q_dst_p = s_Q_base + cutlass.Uint32(_swizzle_off(qr0, qc0, 256))
        q_byte_stride = cutlass.Int64(num_q_heads) * cutlass.Int64(256)
        q_src_p = cutlass.Uint64(Q_u32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_cta_min) + cutlass.Int64(qr0)) * q_byte_stride
            + cutlass.Int64((h << cutlass.Int32(8)) + qc0)
        )
        q_src_step = cutlass.Uint64(cutlass.Int64(16) * q_byte_stride)
        for _ in cutlass.range_constexpr(4):
            _cp_async_cg_16_u32(q_dst_p, q_src_p)
            q_dst_p = q_dst_p + cutlass.Uint32(4096)
            q_src_p = q_src_p + q_src_step
        cute.arch.cp_async_commit_group()

        # Vectorized Q UE8M0 scales
        Qs_addr = cutlass.Uint64(Qs_u8.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(b) * cutlass.Int64(seq_q >> cutlass.Int32(4)) + cutlass.Int64((q_tile << cutlass.Int32(2)) + warp))
            * cutlass.Int64(num_q_heads << cutlass.Int32(3))
            + cutlass.Int64(h << cutlass.Int32(3))
        )
        qs0 = ldg32_nc(Qs_addr)
        qs1 = ldg32_nc(Qs_addr + cutlass.Uint64(4))

        # KV tile counts
        n_kv32 = n_kv32_full
        if causal != cutlass.Int32(0):
            n_eff32 = ((q_cta_min + cutlass.Int32(63)) >> cutlass.Int32(5)) + cutlass.Int32(1)
            if n_eff32 < n_kv32:
                n_kv32 = n_eff32
        n_kv64 = (n_kv32 + cutlass.Int32(1)) >> cutlass.Int32(1)

        wg_t32_start = cutlass.Uint64(wg << cutlass.Int32(1))
        hkv_s0 = _live_i32(num_kv_heads)
        ks_s0 = cutlass.Uint64(hkv_s0 << cutlass.Int32(3))
        vs_s0 = cutlass.Uint64(hkv_s0)
        ks_ptr = cutlass.Uint64(Ks_u8.iterator.toint()) + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(n_kv32_full) * cutlass.Int64(hkv_s0 << cutlass.Int32(3))
            + cutlass.Int64(h_kv << cutlass.Int32(3))
        ) + wg_t32_start * ks_s0
        vs_ptr = cutlass.Uint64(Vs_u8.iterator.toint()) + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(n_kv32_full) * cutlass.Int64(hkv_s0)
            + cutlass.Int64(h_kv)
        ) + wg_t32_start * vs_s0

        # Prologue 4D TMA for K[wg] + Ks[wg] scale preload (overlapped with s_Q load & pv_acc zeroing!)
        ks0_0 = cutlass.Uint32(0x7F7F7F7F)
        ks0_1 = cutlass.Uint32(0x7F7F7F7F)
        ks1_0 = cutlass.Uint32(0x7F7F7F7F)
        ks1_1 = cutlass.Uint32(0x7F7F7F7F)
        if wg < n_kv64:
            if warp == cutlass.Int32(0):
                if wg == cutlass.Int32(0):
                    _tma_load_k_d256(tma_k, mK_tma, s_K0_lo_g, s_K0_hi_g, s_mbar.iterator, mbar_k0_u32, wg, h_kv, b, lane)
                else:
                    _tma_load_k_d256(tma_k, mK_tma, s_K1_lo_g, s_K1_hi_g, s_mbar.iterator + 2, mbar_k1_u32, wg, h_kv, b, lane)
            t32_0 = wg << cutlass.Int32(1)
            ks0_0 = ldg32_nc(ks_ptr)
            ks0_1 = ldg32_nc(ks_ptr + cutlass.Uint64(4))
            if t32_0 + cutlass.Int32(1) < n_kv32:
                ks1_0 = ldg32_nc(ks_ptr + ks_s0)
                ks1_1 = ldg32_nc(ks_ptr + ks_s0 + cutlass.Uint64(4))
            ks_ptr = ks_ptr + (ks_s0 << cutlass.Uint64(2))

        m_lo = neg_inf
        m_hi = neg_inf
        l_lo = cutlass.Float32(0.0)
        l_hi = cutlass.Float32(0.0)
        for nt in cutlass.range_constexpr(32):
            pv_acc[nt, 0] = cutlass.Float32(0.0)
            pv_acc[nt, 1] = cutlass.Float32(0.0)
            pv_acc[nt, 2] = cutlass.Float32(0.0)
            pv_acc[nt, 3] = cutlass.Float32(0.0)

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        if wg < n_kv64:
            mbarrier_wait_u32(my_mbar_k, cutlass.Int32(0))

        # One-shot half-tile ping-pong stagger: WG1 starts QK right as WG0 enters Softmax!
        if n_kv64 >= cutlass.Int32(2):
            if wg == cutlass.Int32(1):
                _bar_sync_3_256()

        k_phase = cutlass.Int32(1)
        v_phase = cutlass.Int32(0)
        t64 = wg
        while t64 < n_kv64:
            t32 = t64 << cutlass.Int32(1)
            has_sub1 = cutlass.Int32(0)
            if t32 + cutlass.Int32(1) < n_kv32:
                has_sub1 = cutlass.Int32(1)

            # 1. Async 4D TMA for V[t64] into free wg_v_base (warp 0 elects lane 0 -> zero LSU contention!)
            if warp == cutlass.Int32(0):
                if wg == cutlass.Int32(0):
                    _tma_load_v_d256(tma_v, mV_tma, s_V0_lo_g, s_V0_hi_g, s_mbar.iterator + 1, mbar_v0_u32, t64, h_kv, b, lane)
                else:
                    _tma_load_v_d256(tma_v, mV_tma, s_V1_lo_g, s_V1_hi_g, s_mbar.iterator + 3, mbar_v1_u32, t64, h_kv, b, lane)

            # 2. QK (OUTER-kb, INNER-np=0..3: K in two 8 KiB Swizzle<3,4,3> slabs!)
            q_cur = _live_u32(q_ldm_addr)
            k_cur = _live_u32(k_ldm_addr)
            for kb in cutlass.range_constexpr(8):
                q_off_kb = (q_cur ^ cutlass.Uint32((kb & 3) << 5)) + cutlass.Uint32((kb >> 2) * 128)
                qa0, qa1, qa2, qa3 = ldmatrix_x4(q_off_kb)
                k_off_kb = (k_cur ^ cutlass.Uint32((kb & 3) << 5)) + cutlass.Uint32((kb >> 2) * 8192)
                qsw = qs0 if kb < 4 else qs1
                ksw0 = ks0_0 if kb < 4 else ks0_1
                ksw1 = ks1_0 if kb < 4 else ks1_1
                for np in cutlass.range_constexpr(4):
                    b00, b01, b10, b11 = ldmatrix_x4(k_off_kb + cutlass.Uint32(np * 2048))
                    nt0 = np * 2
                    nt1 = nt0 + 1
                    ksw = ksw0 if np < 2 else ksw1
                    if cutlass.const_expr(kb == 0):
                        z0 = cutlass.Float32(0.0)
                        s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                            z0, z0, z0, z0,
                            qa0, qa1, qa2, qa3,
                            b00, b01,
                            qsw, ksw,
                            0, 0,
                        )
                        s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                            z0, z0, z0, z0,
                            qa0, qa1, qa2, qa3,
                            b10, b11,
                            qsw, ksw,
                            0, 0,
                        )
                    else:
                        s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3],
                            qa0, qa1, qa2, qa3,
                            b00, b01,
                            qsw, ksw,
                            kb & 3, kb & 3,
                        )
                        s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3],
                            qa0, qa1, qa2, qa3,
                            b10, b11,
                            qsw, ksw,
                            kb & 3, kb & 3,
                        )

            # Release WG1 right as WG0 finishes iter-0 QK!
            if t64 == cutlass.Int32(0):
                if n_kv64 >= cutlass.Int32(2):
                    _bar_arrive_3_256()

            # 3. IMMEDIATELY release s_K (Issue #11 fence + WG barrier) and launch K[t64+2] TMA BEFORE Softmax!
            has_next = cutlass.Int32(0)
            next_has_sub1 = cutlass.Int32(0)
            t64_nxt = t64 + cutlass.Int32(2)
            if t64_nxt < n_kv64:
                has_next = cutlass.Int32(1)
                if t32 + cutlass.Int32(5) < n_kv32:
                    next_has_sub1 = cutlass.Int32(1)
                fence_proxy_async_cta()
                _wg_barrier_128(wg_bar)
                if warp == cutlass.Int32(0):
                    if wg == cutlass.Int32(0):
                        _tma_load_k_d256(tma_k, mK_tma, s_K0_lo_g, s_K0_hi_g, s_mbar.iterator, mbar_k0_u32, t64_nxt, h_kv, b, lane)
                    else:
                        _tma_load_k_d256(tma_k, mK_tma, s_K1_lo_g, s_K1_hi_g, s_mbar.iterator + 2, mbar_k1_u32, t64_nxt, h_kv, b, lane)

            # 4. Vectorized L1/L2-cached V scales
            hkv_vs = cutlass.Uint64(_live_i32(num_kv_heads))
            vs0 = _ldg_nc_u8(vs_ptr)
            vs1 = cutlass.Uint32(127)
            if has_sub1 != cutlass.Int32(0):
                vs1 = _ldg_nc_u8(vs_ptr + hkv_vs)
            vs_word = vs0 | (vs1 << cutlass.Uint32(8))
            vs_ptr = vs_ptr + (hkv_vs << cutlass.Uint64(2))

            # 5. Masking: odd-Sk sub1 tail + WG-uniform causal diagonal branch skip
            if has_sub1 == cutlass.Int32(0):
                _no_ifcvt_fence()
                for nt in cutlass.range_constexpr(4):
                    s_frag[nt + 4, 0] = neg_inf
                    s_frag[nt + 4, 1] = neg_inf
                    s_frag[nt + 4, 2] = neg_inf
                    s_frag[nt + 4, 3] = neg_inf
            if causal != cutlass.Int32(0):
                kv_col_start = t64 << cutlass.Int32(6)
                if kv_col_start + cutlass.Int32(64) > q_cta_min:
                    _no_ifcvt_fence()
                    q0 = q_row_base + row
                    q8 = q0 + cutlass.Int32(8)
                    kc_base = kv_col_start + (tid_g << cutlass.Int32(1))
                    for nt in cutlass.range_constexpr(8):
                        kc0 = kc_base + cutlass.Int32(nt * 8)
                        kc1 = kc0 + cutlass.Int32(1)
                        if kc0 > q0:
                            s_frag[nt, 0] = neg_inf
                        if kc1 > q0:
                            s_frag[nt, 1] = neg_inf
                        if kc0 > q8:
                            s_frag[nt, 2] = neg_inf
                        if kc1 > q8:
                            s_frag[nt, 3] = neg_inf

            if softmax_scale_log2 == cutlass.Float32(0.0):
                for nt in cutlass.range_constexpr(8):
                    for j in cutlass.range_constexpr(4):
                        if s_frag[nt, j] != neg_inf:
                            s_frag[nt, j] = s_frag[nt, j] * cutlass.Float32(0.0)

            # 6. Online softmax max reduction + alpha + warp-uniform pv_acc rescale skip
            lmax_lo = neg_inf
            lmax_hi = neg_inf
            for nt in cutlass.range_constexpr(8):
                lmax_lo = fmax_f32(lmax_lo, fmax_f32(s_frag[nt, 0], s_frag[nt, 1]))
                lmax_hi = fmax_f32(lmax_hi, fmax_f32(s_frag[nt, 2], s_frag[nt, 3]))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(2)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(2)))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(1)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(1)))

            # Lazy-rescale with exact FP8 headroom: 2^(8.0 + 0.75) = 430.5 < 448.0 (zero FP8 saturation!).
            # Skips BOTH alpha ex2s AND all 128 pv_acc FMULs whenever (lmax - m) * eff_scale_log2 <= 0.75.
            if m_lo == neg_inf:
                m_lo = lmax_lo
            if m_hi == neg_inf:
                m_hi = lmax_hi

            d_lo = (lmax_lo - m_lo) * eff_scale_log2
            d_hi = (lmax_hi - m_hi) * eff_scale_log2
            if _warp_any_gt_075_pair(d_lo, d_hi) != cutlass.Int32(0):
                _no_ifcvt_fence()
                alpha_lo = cutlass.Float32(1.0)
                if d_lo > cutlass.Float32(0.75):
                    alpha_lo = ex2_approx_f32(cutlass.Float32(0.0) - d_lo)
                    m_lo = lmax_lo
                alpha_hi = cutlass.Float32(1.0)
                if d_hi > cutlass.Float32(0.75):
                    alpha_hi = ex2_approx_f32(cutlass.Float32(0.0) - d_hi)
                    m_hi = lmax_hi
                l_lo = l_lo * alpha_lo
                l_hi = l_hi * alpha_hi
                for nt in cutlass.range_constexpr(32):
                    pv_acc[nt, 0], pv_acc[nt, 1] = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], alpha_lo, alpha_lo)
                    pv_acc[nt, 2], pv_acc[nt, 3] = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], alpha_hi, alpha_hi)

            # Unfolded (s - m) * eff_scale_log2 + 8.0 avoids R2-C1 FP32 cancellation at huge |m| & scale=0 NaNs (R4-C3b)
            neg_m_lo = cutlass.Float32(0.0)
            if m_lo != neg_inf:
                neg_m_lo = cutlass.Float32(0.0) - m_lo
            neg_m_hi = cutlass.Float32(0.0)
            if m_hi != neg_inf:
                neg_m_hi = cutlass.Float32(0.0) - m_hi
            p_bias = cutlass.Float32(_P_EXP_BIAS_F32)

            # 7. Softmax Phase 1 (kb=0: nt=0..3) directly preceding mbarrier_wait_v so ptxas hoists TRYWAIT into MUFU.EX2!
            d00, d01 = add_rn_f32x2(s_frag[0, 0], s_frag[0, 1], neg_m_lo, neg_m_lo)
            d02, d03 = add_rn_f32x2(s_frag[0, 2], s_frag[0, 3], neg_m_hi, neg_m_hi)
            e00, e01 = fma_rn_f32x2(d00, d01, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e02, e03 = fma_rn_f32x2(d02, d03, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p00 = ex2_approx_f32(e00)
            p01 = ex2_approx_f32(e01)
            p02 = ex2_approx_f32(e02)
            p03 = ex2_approx_f32(e03)

            d10, d11 = add_rn_f32x2(s_frag[1, 0], s_frag[1, 1], neg_m_lo, neg_m_lo)
            d12, d13 = add_rn_f32x2(s_frag[1, 2], s_frag[1, 3], neg_m_hi, neg_m_hi)
            e10, e11 = fma_rn_f32x2(d10, d11, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e12, e13 = fma_rn_f32x2(d12, d13, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p10 = ex2_approx_f32(e10)
            p11 = ex2_approx_f32(e11)
            p12 = ex2_approx_f32(e12)
            p13 = ex2_approx_f32(e13)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(p00, p01, p10, p11)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(p02, p03, p12, p13)
            u01_lo = fp8x4_from_floats(p00, p01, p10, p11)
            u01_hi = fp8x4_from_floats(p02, p03, p12, p13)

            d20, d21 = add_rn_f32x2(s_frag[2, 0], s_frag[2, 1], neg_m_lo, neg_m_lo)
            d22, d23 = add_rn_f32x2(s_frag[2, 2], s_frag[2, 3], neg_m_hi, neg_m_hi)
            e20, e21 = fma_rn_f32x2(d20, d21, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e22, e23 = fma_rn_f32x2(d22, d23, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p20 = ex2_approx_f32(e20)
            p21 = ex2_approx_f32(e21)
            p22 = ex2_approx_f32(e22)
            p23 = ex2_approx_f32(e23)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p20, p21)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p22, p23)

            d30, d31 = add_rn_f32x2(s_frag[3, 0], s_frag[3, 1], neg_m_lo, neg_m_lo)
            d32, d33 = add_rn_f32x2(s_frag[3, 2], s_frag[3, 3], neg_m_hi, neg_m_hi)
            e30, e31 = fma_rn_f32x2(d30, d31, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e32, e33 = fma_rn_f32x2(d32, d33, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p30 = ex2_approx_f32(e30)
            p31 = ex2_approx_f32(e31)
            p32 = ex2_approx_f32(e32)
            p33 = ex2_approx_f32(e33)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p30, p31)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p32, p33)
            u23_lo = fp8x4_from_floats(p20, p21, p30, p31)
            u23_hi = fp8x4_from_floats(p22, p23, p32, p33)

            a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo, u01_hi, u23_lo, u23_hi, lane)

            # 8. Wait for V[t64] TMA (zero CTA barrier needed — mbarrier orders async->generic!)
            mbarrier_wait_u32(my_mbar_v, v_phase)
            v_phase = v_phase ^ cutlass.Int32(1)

            # 9. PV kb=0 (32 QMMAs) interleaved with Softmax kb=1 (16 MUFU.EX2)!
            u01_lo1 = cutlass.Uint32(0)
            u01_hi1 = cutlass.Uint32(0)
            u23_lo1 = cutlass.Uint32(0)
            u23_hi1 = cutlass.Uint32(0)
            v_kb0 = _live_u32(v_ldm_addr)
            for np in cutlass.range_constexpr(16):
                b00, b01, b10, b11 = ldmatrix_x4(v_kb0 + cutlass.Uint32(np * 1024))
                p_nt0 = np * 2
                p_nt1 = p_nt0 + 1
                pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                    pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                    a0, a1, a2, a3,
                    b00, b01,
                    p_sf_u32, vs_word,
                    0, 0,
                )
                pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                    pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                    a0, a1, a2, a3,
                    b10, b11,
                    p_sf_u32, vs_word,
                    0, 0,
                )
                if cutlass.const_expr(np == 0):
                    d40, d41 = add_rn_f32x2(s_frag[4, 0], s_frag[4, 1], neg_m_lo, neg_m_lo)
                    d42, d43 = add_rn_f32x2(s_frag[4, 2], s_frag[4, 3], neg_m_hi, neg_m_hi)
                    e40, e41 = fma_rn_f32x2(d40, d41, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    e42, e43 = fma_rn_f32x2(d42, d43, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    p40 = _ex2_approx_f32_ord(e40)
                    p41 = _ex2_approx_f32_ord(e41)
                    p42 = _ex2_approx_f32_ord(e42)
                    p43 = _ex2_approx_f32_ord(e43)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p40, p41)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p42, p43)
                    d50, d51 = add_rn_f32x2(s_frag[5, 0], s_frag[5, 1], neg_m_lo, neg_m_lo)
                    d52, d53 = add_rn_f32x2(s_frag[5, 2], s_frag[5, 3], neg_m_hi, neg_m_hi)
                    e50, e51 = fma_rn_f32x2(d50, d51, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    e52, e53 = fma_rn_f32x2(d52, d53, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    p50 = _ex2_approx_f32_ord(e50)
                    p51 = _ex2_approx_f32_ord(e51)
                    p52 = _ex2_approx_f32_ord(e52)
                    p53 = _ex2_approx_f32_ord(e53)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p50, p51)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p52, p53)
                    u01_lo1 = _fp8x4_from_floats_ord(p40, p41, p50, p51)
                    u01_hi1 = _fp8x4_from_floats_ord(p42, p43, p52, p53)
                if cutlass.const_expr(np == 5):
                    d60, d61 = add_rn_f32x2(s_frag[6, 0], s_frag[6, 1], neg_m_lo, neg_m_lo)
                    d62, d63 = add_rn_f32x2(s_frag[6, 2], s_frag[6, 3], neg_m_hi, neg_m_hi)
                    e60, e61 = fma_rn_f32x2(d60, d61, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    e62, e63 = fma_rn_f32x2(d62, d63, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    p60 = _ex2_approx_f32_ord(e60)
                    p61 = _ex2_approx_f32_ord(e61)
                    p62 = _ex2_approx_f32_ord(e62)
                    p63 = _ex2_approx_f32_ord(e63)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p60, p61)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p62, p63)
                    d70, d71 = add_rn_f32x2(s_frag[7, 0], s_frag[7, 1], neg_m_lo, neg_m_lo)
                    d72, d73 = add_rn_f32x2(s_frag[7, 2], s_frag[7, 3], neg_m_hi, neg_m_hi)
                    e70, e71 = fma_rn_f32x2(d70, d71, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    e72, e73 = fma_rn_f32x2(d72, d73, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    p70 = _ex2_approx_f32_ord(e70)
                    p71 = _ex2_approx_f32_ord(e71)
                    p72 = _ex2_approx_f32_ord(e72)
                    p73 = _ex2_approx_f32_ord(e73)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p70, p71)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p72, p73)
                    u23_lo1 = _fp8x4_from_floats_ord(p60, p61, p70, p71)
                    u23_hi1 = _fp8x4_from_floats_ord(p62, p63, p72, p73)

            # 10. PV kb=1 (32 QMMAs) interleaved with lsum reduce + next Ks prefetch!
            a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo1, u01_hi1, u23_lo1, u23_hi1, lane)
            lsum_lo = lsum_lo0 + lsum_lo1
            lsum_hi = lsum_hi0 + lsum_hi1
            v_kb1 = _live_u32(v_ldm_addr ^ cutlass.Uint32(32))
            for np in cutlass.range_constexpr(16):
                b00, b01, b10, b11 = ldmatrix_x4(v_kb1 + cutlass.Uint32(np * 1024))
                p_nt0 = np * 2
                p_nt1 = p_nt0 + 1
                pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                    pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                    a0, a1, a2, a3,
                    b00, b01,
                    p_sf_u32, vs_word,
                    0, 1,
                )
                pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                    pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                    a0, a1, a2, a3,
                    b10, b11,
                    p_sf_u32, vs_word,
                    0, 1,
                )
                if cutlass.const_expr(np == 0):
                    lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
                    lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
                if cutlass.const_expr(np == 2):
                    lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                    lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                    l_lo = l_lo + lsum_lo
                    l_hi = l_hi + lsum_hi
                if cutlass.const_expr(np == 4):
                    if has_next != cutlass.Int32(0):
                        ks_s1 = cutlass.Uint64(_live_i32(num_kv_heads) << cutlass.Int32(3))
                        ks0_0 = ldg32_nc(ks_ptr)
                        ks0_1 = ldg32_nc(ks_ptr + cutlass.Uint64(4))
                        if next_has_sub1 != cutlass.Int32(0):
                            ks1_0 = ldg32_nc(ks_ptr + ks_s1)
                            ks1_1 = ldg32_nc(ks_ptr + ks_s1 + cutlass.Uint64(4))
                        else:
                            ks1_0 = cutlass.Uint32(0x7F7F7F7F)
                            ks1_1 = cutlass.Uint32(0x7F7F7F7F)
                        ks_ptr = ks_ptr + (ks_s1 << cutlass.Uint64(2))

            # 11. Release s_V (Issue #11 fence + WG barrier) & wait for K[t64+2] TMA (out-of-line NANOSLEEP!)
            if has_next != cutlass.Int32(0):
                fence_proxy_async_cta()
                _wg_barrier_128(wg_bar)
                mbarrier_wait_u32(my_mbar_k, k_phase)
                k_phase = k_phase ^ cutlass.Int32(1)

            t64 = t64_nxt

        # 12. Parallel 2-WG epilogue merge + coalesced 128-bit streaming O store (aliases s_KV + s_Q, 1 CTA barrier!)
        cute.arch.barrier()
        ep_tidx = _live_i32(tidx)
        ep_wg = ep_tidx >> cutlass.Int32(7)
        ep_warp = (ep_tidx >> cutlass.Int32(5)) & cutlass.Int32(3)
        ep_lane = ep_tidx & cutlass.Int32(31)
        ep_row = ep_lane >> cutlass.Int32(2)
        ep_tid_g = ep_lane & cutlass.Int32(3)
        ep_s_Q = _live_u32(s_Q_base)
        ep_s_KV = _live_u32(s_KV_base)
        ep_s_ml = _live_u32(s_ml_base)

        row_lo_cta = (ep_warp << cutlass.Int32(4)) + ep_row
        row_hi_cta = row_lo_cta + cutlass.Int32(8)
        my_ml_base = ep_s_ml + cutlass.Uint32(ep_wg << cutlass.Int32(9))
        if ep_tid_g == cutlass.Int32(0):
            sts_f32(my_ml_base + cutlass.Uint32(row_lo_cta << cutlass.Int32(2)), m_lo)
            sts_f32(my_ml_base + cutlass.Uint32(row_hi_cta << cutlass.Int32(2)), m_hi)
            sts_f32(my_ml_base + cutlass.Uint32(256 + (row_lo_cta << cutlass.Int32(2))), l_lo)
            sts_f32(my_ml_base + cutlass.Uint32(256 + (row_hi_cta << cutlass.Int32(2))), l_hi)

        ep_lane_off = cutlass.Uint32((ep_warp << cutlass.Int32(9)) + (ep_lane << cutlass.Int32(3)))
        if ep_wg == cutlass.Int32(0):
            ep_wr = ep_s_KV + cutlass.Uint32(32768) + ep_lane_off
            for lnt in cutlass.range_constexpr(16):
                off = ep_wr + cutlass.Uint32(lnt << 11)
                _sts64_f32(off, pv_acc[lnt + 16, 0], pv_acc[lnt + 16, 1])
                _sts64_f32(off + cutlass.Uint32(256), pv_acc[lnt + 16, 2], pv_acc[lnt + 16, 3])
        else:
            ep_wr = ep_s_KV + ep_lane_off
            for lnt in cutlass.range_constexpr(16):
                off = ep_wr + cutlass.Uint32(lnt << 11)
                _sts64_f32(off, pv_acc[lnt, 0], pv_acc[lnt, 1])
                _sts64_f32(off + cutlass.Uint32(256), pv_acc[lnt, 2], pv_acc[lnt, 3])
        cute.arch.barrier()

        peer_wg = cutlass.Int32(1) - ep_wg
        peer_ml_base = ep_s_ml + cutlass.Uint32(peer_wg << cutlass.Int32(9))
        m_p_lo = lds_f32(peer_ml_base + cutlass.Uint32(row_lo_cta << cutlass.Int32(2)))
        m_p_hi = lds_f32(peer_ml_base + cutlass.Uint32(row_hi_cta << cutlass.Int32(2)))
        l_p_lo = lds_f32(peer_ml_base + cutlass.Uint32(256 + (row_lo_cta << cutlass.Int32(2))))
        l_p_hi = lds_f32(peer_ml_base + cutlass.Uint32(256 + (row_hi_cta << cutlass.Int32(2))))

        m_new_lo = fmax_f32(m_lo, m_p_lo)
        a_my_lo = _wg_merge_alpha_f32(l_lo, m_lo, m_new_lo, eff_scale_log2)
        a_p_lo = _wg_merge_alpha_f32(l_p_lo, m_p_lo, m_new_lo, eff_scale_log2)
        l_tot_lo = l_lo * a_my_lo + l_p_lo * a_p_lo
        inv_l_lo = _inv_l_p256_f32(l_tot_lo)
        w_my_lo = a_my_lo * inv_l_lo
        w_p_lo = a_p_lo * inv_l_lo

        m_new_hi = fmax_f32(m_hi, m_p_hi)
        a_my_hi = _wg_merge_alpha_f32(l_hi, m_hi, m_new_hi, eff_scale_log2)
        a_p_hi = _wg_merge_alpha_f32(l_p_hi, m_p_hi, m_new_hi, eff_scale_log2)
        l_tot_hi = l_hi * a_my_hi + l_p_hi * a_p_hi
        inv_l_hi = _inv_l_p256_f32(l_tot_hi)
        w_my_hi = a_my_hi * inv_l_hi
        w_p_hi = a_p_hi * inv_l_hi

        # Coalesced 128-bit streaming O store: 8 warps x 2 KiB swizzled slice of dead s_Q (zero CTA barriers!)
        o_row_stride_u8 = cutlass.Int64(num_q_heads) * cutlass.Int64(512)
        O_warp_u8 = cutlass.Uint64(O_u32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_row_base)) * o_row_stride_u8
            + cutlass.Int64(h << cutlass.Int32(9))
        )
        w_smem = ep_s_Q + cutlass.Uint32((ep_tidx >> cutlass.Int32(5)) << cutlass.Int32(11))
        r_in4 = ep_lane >> cutlass.Int32(3)
        c16_rd = ep_lane & cutlass.Int32(7)
        w_row_off = cutlass.Uint32((ep_row << cutlass.Int32(7)) + (ep_tid_g << cutlass.Int32(2)))

        if ep_wg == cutlass.Int32(0):
            ep_rd = ep_s_KV + ep_lane_off
            for ck in cutlass.range_constexpr(2):
                for lnt in cutlass.range_constexpr(8):
                    idx = ck * 8 + lnt
                    off = ep_rd + cutlass.Uint32(idx << 11)
                    po0, po1 = _lds64_f32(off)
                    po2, po3 = _lds64_f32(off + cutlass.Uint32(256))
                    t0, t1 = mul_rn_f32x2(pv_acc[idx, 0], pv_acc[idx, 1], w_my_lo, w_my_lo)
                    t2, t3 = mul_rn_f32x2(pv_acc[idx, 2], pv_acc[idx, 3], w_my_hi, w_my_hi)
                    o0, o1 = fma_rn_f32x2(po0, po1, w_p_lo, w_p_lo, t0, t1)
                    o2, o3 = fma_rn_f32x2(po2, po3, w_p_hi, w_p_hi, t2, t3)
                    c16_sw = cutlass.Int32(lnt) ^ ep_row
                    s_off = w_smem + w_row_off + cutlass.Uint32(c16_sw << cutlass.Int32(4))
                    sts32(s_off, f32x2_to_bf16x2(o0, o1))
                    sts32(s_off + cutlass.Uint32(1024), f32x2_to_bf16x2(o2, o3))
                _syncwarp()
                g_ck = O_warp_u8 + cutlass.Uint64(ck * 128 + (c16_rd << cutlass.Int32(4)))
                for p in cutlass.range_constexpr(4):
                    r_p = cutlass.Int32(p * 4) + r_in4
                    c_sw = c16_rd ^ (r_p & cutlass.Int32(7))
                    v0, v1, v2, v3 = lds128(w_smem + cutlass.Uint32((r_p << cutlass.Int32(7)) + (c_sw << cutlass.Int32(4))))
                    _stg128_cs_u32(g_ck + cutlass.Uint64(cutlass.Int64(r_p) * o_row_stride_u8), v0, v1, v2, v3)
                if cutlass.const_expr(ck == 0):
                    _syncwarp()
        else:
            ep_rd = ep_s_KV + cutlass.Uint32(32768) + ep_lane_off
            for ck in cutlass.range_constexpr(2):
                for lnt in cutlass.range_constexpr(8):
                    idx = ck * 8 + lnt
                    off = ep_rd + cutlass.Uint32(idx << 11)
                    po0, po1 = _lds64_f32(off)
                    po2, po3 = _lds64_f32(off + cutlass.Uint32(256))
                    t0, t1 = mul_rn_f32x2(pv_acc[idx + 16, 0], pv_acc[idx + 16, 1], w_my_lo, w_my_lo)
                    t2, t3 = mul_rn_f32x2(pv_acc[idx + 16, 2], pv_acc[idx + 16, 3], w_my_hi, w_my_hi)
                    o0, o1 = fma_rn_f32x2(po0, po1, w_p_lo, w_p_lo, t0, t1)
                    o2, o3 = fma_rn_f32x2(po2, po3, w_p_hi, w_p_hi, t2, t3)
                    c16_sw = cutlass.Int32(lnt) ^ ep_row
                    s_off = w_smem + w_row_off + cutlass.Uint32(c16_sw << cutlass.Int32(4))
                    sts32(s_off, f32x2_to_bf16x2(o0, o1))
                    sts32(s_off + cutlass.Uint32(1024), f32x2_to_bf16x2(o2, o3))
                _syncwarp()
                g_ck = O_warp_u8 + cutlass.Uint64(256 + ck * 128 + (c16_rd << cutlass.Int32(4)))
                for p in cutlass.range_constexpr(4):
                    r_p = cutlass.Int32(p * 4) + r_in4
                    c_sw = c16_rd ^ (r_p & cutlass.Int32(7))
                    v0, v1, v2, v3 = lds128(w_smem + cutlass.Uint32((r_p << cutlass.Int32(7)) + (c_sw << cutlass.Int32(4))))
                    _stg128_cs_u32(g_ck + cutlass.Uint64(cutlass.Int64(r_p) * o_row_stride_u8), v0, v1, v2, v3)
                if cutlass.const_expr(ck == 0):
                    _syncwarp()

        wu = wu + gdim
        if wu < total_work:
            cute.arch.barrier()

    if pdl != cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


@cute.jit
def mxfp8_attn_fwd_d256_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
    V_u8: cute.Tensor,
    Vs_u8: cute.Tensor,
    O_u32: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    causal: cutlass.Int32,
    total_work: cutlass.Int32,
    grid_x: cutlass.Int32,
    prefill_tile_order: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sK_atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    sV_atom = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)),
    )
    k_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(256)
    k_batch_stride = cutlass.Int64(seq_k) * k_row_stride
    K_4d = cute.make_tensor(
        K_u8.iterator,
        cute.make_layout(
            (seq_k, 256, num_kv_heads, batch),
            stride=(k_row_stride, 1, 256, k_batch_stride),
        ),
    )
    v_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(seq_k)
    v_batch_stride = cutlass.Int64(256) * v_row_stride
    V_4d = cute.make_tensor(
        V_u8.iterator,
        cute.make_layout(
            (256, seq_k, num_kv_heads, batch),
            stride=(v_row_stride, 1, cutlass.Int64(seq_k), v_batch_stride),
        ),
    )
    tma_k, mK_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), K_4d, sK_atom, (64, 128),
    )
    tma_v, mV_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), V_4d, sV_atom, (128, 64),
    )
    if pdl != cutlass.Int32(0):
        _mxfp8_attn_fwd_d256_kernel(
            tma_k, mK_tma, tma_v, mV_tma, sK_atom, sV_atom,
            Q_u32, Qs_u8, Ks_u8, Vs_u8, O_u32,
            batch, num_q_heads, num_kv_heads, seq_q, seq_k,
            softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_D256, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_attn_fwd_d256_kernel(
            tma_k, mK_tma, tma_v, mV_tma, sK_atom, sV_atom,
            Q_u32, Qs_u8, Ks_u8, Vs_u8, O_u32,
            batch, num_q_heads, num_kv_heads, seq_q, seq_k,
            softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_D256, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
