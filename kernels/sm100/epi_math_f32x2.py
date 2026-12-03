"""Packed Blackwell (sm_100/sm_103) FP32x2 IEEE-RN Epilogue Math in CuTe-DSL.

Uses native Blackwell `fma.rn.f32x2`, `add.rn.f32x2`, `mul.rn.f32x2` PTX instructions
to compute TWO elements per instruction at 2x issue rate and half the instruction-cache
footprint, bit-for-bit identical to scalar IEEE round-to-nearest `__fmaf_rn` / `__fadd_rn`
/ `__fmul_rn` and CUDA 13.0 `libdevice __nv_erff`.

IMPORTANT IEEE CONTRACT:
  ptxas can contract `mul.rn.f32x2` feeding `add.rn.f32x2` into `fma.rn.f32x2`, which rounds
  once instead of twice. Therefore:
    - `gelu_erf_pair_f32x2` uses `add.rn.f32x2` ONLY for `1.0 + erf(...)` (not fed by a mul).
    - Residual addition AFTER GELU MUST use scalar `_fso_add_rn` (`add.rn.f32`), never packed
      `add.rn.f32x2`, to guarantee exact double-rounding parity with `0.3.0`.
"""
from __future__ import annotations

import cutlass
from cutlass import Float32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


@dsl_user_op
def _pack_f32x2(x: Float32, y: Float32, *, loc=None, ip=None):
    return llvm.inline_asm(
        T.i64(),
        [Float32(x).ir_value(loc=loc, ip=ip), Float32(y).ir_value(loc=loc, ip=ip)],
        "mov.b64 $0, {$1, $2};",
        "=l,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _unpack_f32x2(packed, *, loc=None, ip=None):
    ret_ty = llvm.StructType.get_literal([T.f32(), T.f32()])
    res = llvm.inline_asm(
        ret_ty,
        [packed],
        "mov.b64 {$0, $1}, $2;",
        "=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    x = llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)
    y = llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)
    return Float32(x), Float32(y)


@dsl_user_op
def add_rn_f32x2(
    ax: Float32, ay: Float32, bx: Float32, by: Float32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Packed (RN(ax + bx), RN(ay + by)) via Blackwell `add.rn.f32x2`."""
    ret_ty = llvm.StructType.get_literal([T.f32(), T.f32()])
    res = llvm.inline_asm(
        ret_ty,
        [
            Float32(ax).ir_value(loc=loc, ip=ip),
            Float32(ay).ir_value(loc=loc, ip=ip),
            Float32(bx).ir_value(loc=loc, ip=ip),
            Float32(by).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b64 pa, pb, pd;\n"
        "  mov.b64 pa, {$2, $3};\n"
        "  mov.b64 pb, {$4, $5};\n"
        "  add.rn.f32x2 pd, pa, pb;\n"
        "  mov.b64 {$0, $1}, pd;\n"
        "}",
        "=f,=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def mul_rn_f32x2(
    ax: Float32, ay: Float32, bx: Float32, by: Float32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Packed (RN(ax * bx), RN(ay * by)) via Blackwell `mul.rn.f32x2`."""
    ret_ty = llvm.StructType.get_literal([T.f32(), T.f32()])
    res = llvm.inline_asm(
        ret_ty,
        [
            Float32(ax).ir_value(loc=loc, ip=ip),
            Float32(ay).ir_value(loc=loc, ip=ip),
            Float32(bx).ir_value(loc=loc, ip=ip),
            Float32(by).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b64 pa, pb, pd;\n"
        "  mov.b64 pa, {$2, $3};\n"
        "  mov.b64 pb, {$4, $5};\n"
        "  mul.rn.f32x2 pd, pa, pb;\n"
        "  mov.b64 {$0, $1}, pd;\n"
        "}",
        "=f,=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def gelu_erf_pair_f32x2(
    vx: Float32, vy: Float32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Exact CUDA 13.0 erf-GELU on two FP32 values using packed Blackwell `f32x2` PTX.

    Computes 0.5 * v * (1.0 + erff(v * 0.7071067811865475)) lane-by-lane with exact IEEE RN
    rounding, evaluating both small (|a| < 1.00296) and large (|a| >= 1.00296) libdevice
    polynomial branches with constant packed f32x2 coefficients and selecting at the end.
    Bit-exact against CUDA 13.0 `erff` on every FP32 bit pattern.
    """
    ret_ty = llvm.StructType.get_literal([T.f32(), T.f32()])
    res = llvm.inline_asm(
        ret_ty,
        [
            Float32(vx).ir_value(loc=loc, ip=ip),
            Float32(vy).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b64 pv, pa, pxs, prs, pt, pnt, prl, pe, p1me, pk, phv, perf, pout;\n"
        "  .reg .f32 ax, ay, tx, ty, ntx, nty, rlx, rly, ex, ey, nex, ney;\n"
        "  .reg .f32 rsx, rsy, omex, omey, erfx, erfy;\n"
        "  .reg .pred lx, ly;\n"
        "  mov.b64 pv, {$2, $3};\n"
        "  // a = v * (1/sqrt(2)) = v * 0x3F3504F3\n"
        "  mov.b64 pk, 0x3F3504F33F3504F3;\n"
        "  mul.rn.f32x2 pa, pv, pk;\n"
        "  mov.b64 {ax, ay}, pa;\n"
        "  abs.f32 tx, ax;\n"
        "  abs.f32 ty, ay;\n"
        "  setp.ge.f32 lx, tx, 0f3F8060FE;\n"
        "  setp.ge.f32 ly, ty, 0f3F8060FE;\n"
        "  // Small path: xs = a * a, polynomial in xs, rs = fma(rs, a, a)\n"
        "  mul.rn.f32x2 pxs, pa, pa;\n"
        "  mov.b64 pk, 0x38B1E96A38B1E96A;\n"
        "  mov.b64 prs, 0xBA574D20BA574D20;\n"
        "  fma.rn.f32x2 prs, pk, pxs, prs;\n"
        "  mov.b64 pk, 0x3BAAD5EA3BAAD5EA;\n"
        "  fma.rn.f32x2 prs, prs, pxs, pk;\n"
        "  mov.b64 pk, 0xBCDC1BE7BCDC1BE7;\n"
        "  fma.rn.f32x2 prs, prs, pxs, pk;\n"
        "  mov.b64 pk, 0x3DE718AF3DE718AF;\n"
        "  fma.rn.f32x2 prs, prs, pxs, pk;\n"
        "  mov.b64 pk, 0xBEC093ACBEC093AC;\n"
        "  fma.rn.f32x2 prs, prs, pxs, pk;\n"
        "  mov.b64 pk, 0x3E0375D33E0375D3;\n"
        "  fma.rn.f32x2 prs, prs, pxs, pk;\n"
        "  fma.rn.f32x2 prs, prs, pa, pa;\n"
        "  mov.b64 {rsx, rsy}, prs;\n"
        "  // Large path: polynomial in t = |a|, rl = fma(rl, -t, -t), 1 - ex2.approx.ftz(rl)\n"
        "  mov.b64 pt, {tx, ty};\n"
        "  mov.b64 pk, 0x38EB4C3A38EB4C3A;\n"
        "  mov.b64 prl, 0xBAAE005BBAAE005B;\n"
        "  fma.rn.f32x2 prl, pk, pt, prl;\n"
        "  mov.b64 pk, 0x3C09919F3C09919F;\n"
        "  fma.rn.f32x2 prl, prl, pt, pk;\n"
        "  mov.b64 pk, 0xBD24D99ABD24D99A;\n"
        "  fma.rn.f32x2 prl, prl, pt, pk;\n"
        "  mov.b64 pk, 0x3E2355193E235519;\n"
        "  fma.rn.f32x2 prl, prl, pt, pk;\n"
        "  mov.b64 pk, 0x3F69B4F93F69B4F9;\n"
        "  fma.rn.f32x2 prl, prl, pt, pk;\n"
        "  mov.b64 pk, 0x3F210A143F210A14;\n"
        "  fma.rn.f32x2 prl, prl, pt, pk;\n"
        "  neg.f32 ntx, tx;\n"
        "  neg.f32 nty, ty;\n"
        "  mov.b64 pnt, {ntx, nty};\n"
        "  fma.rn.f32x2 prl, prl, pnt, pnt;\n"
        "  mov.b64 {rlx, rly}, prl;\n"
        "  ex2.approx.ftz.f32 ex, rlx;\n"
        "  ex2.approx.ftz.f32 ey, rly;\n"
        "  neg.f32 nex, ex;\n"
        "  neg.f32 ney, ey;\n"
        "  mov.b64 pe, {nex, ney};\n"
        "  mov.b64 pk, 0x3F8000003F800000;\n"
        "  add.rn.f32x2 p1me, pk, pe;\n"
        "  mov.b64 {omex, omey}, p1me;\n"
        "  // copysign(1 - e, a)\n"
        "  copysign.f32 omex, ax, omex;\n"
        "  copysign.f32 omey, ay, omey;\n"
        "  selp.f32 erfx, omex, rsx, lx;\n"
        "  selp.f32 erfy, omey, rsy, ly;\n"
        "  // out = (0.5 * v) * (1.0 + erf)\n"
        "  mov.b64 perf, {erfx, erfy};\n"
        "  mov.b64 pk, 0x3F8000003F800000;\n"
        "  add.rn.f32x2 perf, pk, perf;\n"
        "  mov.b64 pk, 0x3F0000003F000000;\n"
        "  mul.rn.f32x2 phv, pk, pv;\n"
        "  mul.rn.f32x2 pout, phv, perf;\n"
        "  mov.b64 {$0, $1}, pout;\n"
        "}",
        "=f,=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )
