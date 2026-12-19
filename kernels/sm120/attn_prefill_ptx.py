"""SM120 prefill attention PTX memory, barrier, and online-softmax helpers."""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.quant_math import (
    add_rn_f32x2,
    byte_perm,
    fma_rn_f32x2,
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
