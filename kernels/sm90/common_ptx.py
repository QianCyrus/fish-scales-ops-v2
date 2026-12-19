"""Hopper (sm_90a) IEEE scalar PTX, vectorized global memory, warp shuffle, and PDL primitives.

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

# =============================================================================
# Exact IEEE FP32 / BF16 / FP16 / FP8 Scalar Primitives (sm_90a legal)
# =============================================================================

@dsl_user_op
def float_as_u32(val: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def u32_as_float(val: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def div_rn_f32(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "div.rn.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def mul_rn_f32(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "mul.rn.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def add_rn_f32(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "add.rn.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def fma_rn_f32(
    a: cutlass.Float32, b: cutlass.Float32, c: cutlass.Float32, *, loc=None, ip=None
) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c).ir_value(loc=loc, ip=ip),
        ],
        "fma.rn.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def ex2_approx_f32(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def fmax_f32(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "max.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def fabs_f32(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "abs.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def bf16_u16_to_f32(u: cutlass.Uint16, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint16(u).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 tmp;\n"
        "  cvt.u32.u16 tmp, $1;\n"
        "  shl.b32 tmp, tmp, 16;\n"
        "  mov.b32 $0, tmp;\n"
        "}",
        "=f,h",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def f16_u16_to_f32(u: cutlass.Uint16, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint16(u).ir_value(loc=loc, ip=ip)],
        "cvt.f32.f16 $0, $1;",
        "=f,h",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def f32x2_to_bf16x2(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Pack two fp32 values into bf16x2 (a in low 16 bits, b in high 16 bits)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def fp8x4_from_floats(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Pack 4 fp32 values into 1 uint32 of 4 e4m3fn bytes (v0 in byte 0 .. v3 in byte 3)."""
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
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def fp8x2_from_floats(v0: cutlass.Float32, v1: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Pack 2 fp32 values into low 16 bits (v0 in byte 0, v1 in byte 1)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b16 lo;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
        "  cvt.u32.u16 $0, lo;\n"
        "}",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def fp8_from_float(v: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint8:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Float32(v).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b16 tmp;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 tmp, $1, $1;\n"
        "  cvt.u32.u16 $0, tmp;\n"
        "  and.b32 $0, $0, 255;\n"
        "}",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint8(res)


@dsl_user_op
def silu2_mul_bf16x2(g_u32: cutlass.Uint32, u_u32: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Exact 0.3.0 quant_kernels.cu silu2_mul (bf16x2 SIMD via tanh.approx.bf16x2, sm_90+)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(g_u32).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(u_u32).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 half2, xh, t, fma_r;\n"
        "  mov.b32 half2, 0x3f003f00;\n"
        "  mul.rn.bf16x2 xh, $1, half2;\n"
        "  tanh.approx.bf16x2 t, xh;\n"
        "  fma.rn.bf16x2 fma_r, xh, t, xh;\n"
        "  mul.rn.bf16x2 $0, fma_r, $2;\n"
        "}",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def unpack_bf16x2_to_f32_pair(pair_u32: cutlass.Uint32, *, loc=None, ip=None):
    lo_u32 = (pair_u32 & cutlass.Uint32(0xFFFF)) << cutlass.Uint32(16)
    hi_u32 = pair_u32 & cutlass.Uint32(0xFFFF0000)
    return u32_as_float(lo_u32, loc=loc, ip=ip), u32_as_float(hi_u32, loc=loc, ip=ip)


@dsl_user_op
def unpack_u64_to_u32_pair(w_i64: cutlass.Int64, *, loc=None, ip=None):
    w_u64 = cutlass.Uint64(w_i64)
    lo = cutlass.Uint32(w_u64 & cutlass.Uint64(0xFFFFFFFF))
    hi = cutlass.Uint32((w_u64 >> cutlass.Uint64(32)) & cutlass.Uint64(0xFFFFFFFF))
    return lo, hi


@dsl_user_op
def _e8m0_round_and_recip(
    d_raw: cutlass.Float32,
    q_raw: cutlass.Float32,
    use_ue8m0: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    b_u32 = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(d_raw).ir_value(loc=loc, ip=ip),
            cutlass.Int32(use_ue8m0).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .u32 bits, exp_f, mant, inc, b_ue;\n"
        "  .reg .pred p_mant, p_ue;\n"
        "  mov.b32 bits, $1;\n"
        "  shr.u32 exp_f, bits, 23;\n"
        "  and.b32 exp_f, exp_f, 255;\n"
        "  and.b32 mant, bits, 0x7fffff;\n"
        "  setp.ne.u32 p_mant, mant, 0;\n"
        "  selp.u32 inc, 1, 0, p_mant;\n"
        "  add.u32 b_ue, exp_f, inc;\n"
        "  min.u32 b_ue, b_ue, 254;\n"
        "  setp.ne.s32 p_ue, $2, 0;\n"
        "  selp.u32 $0, b_ue, exp_f, p_ue;\n"
        "}",
        "=r,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    ds_f32 = llvm.inline_asm(
        T.f32(),
        [
            b_u32,
            cutlass.Float32(d_raw).ir_value(loc=loc, ip=ip),
            cutlass.Int32(use_ue8m0).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .u32 ds_u;\n"
        "  .reg .f32 ds_ue;\n"
        "  .reg .pred p_ue;\n"
        "  shl.b32 ds_u, $1, 23;\n"
        "  mov.b32 ds_ue, ds_u;\n"
        "  setp.ne.s32 p_ue, $3, 0;\n"
        "  selp.f32 $0, ds_ue, $2, p_ue;\n"
        "}",
        "=f,r,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    qs_f32 = llvm.inline_asm(
        T.f32(),
        [
            b_u32,
            cutlass.Float32(q_raw).ir_value(loc=loc, ip=ip),
            cutlass.Int32(use_ue8m0).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .u32 inv_e, inv_u;\n"
        "  .reg .f32 qs_ue;\n"
        "  .reg .pred p_zero, p_max, p_ue;\n"
        "  sub.u32 inv_e, 254, $1;\n"
        "  shl.b32 inv_u, inv_e, 23;\n"
        "  setp.eq.u32 p_max, $1, 254;\n"
        "  selp.u32 inv_u, 0x00400000, inv_u, p_max;\n"
        "  setp.eq.u32 p_zero, $1, 0;\n"
        "  selp.u32 inv_u, 0x3f800000, inv_u, p_zero;\n"
        "  mov.b32 qs_ue, inv_u;\n"
        "  setp.ne.s32 p_ue, $3, 0;\n"
        "  selp.f32 $0, qs_ue, $2, p_ue;\n"
        "}",
        "=f,r,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(qs_f32), cutlass.Float32(ds_f32), cutlass.Uint32(b_u32)


@cute.jit
def e8m0_from_amax(amax: cutlass.Float32, use_ue8m0: cutlass.Int32):
    """Exact 0.3.0 amax -> (quant_scale, dequant_scale, e8m0_byte)."""
    q_raw = div_rn_f32(cutlass.Float32(448.0), amax)
    d_raw = div_rn_f32(cutlass.Float32(1.0), q_raw)
    return _e8m0_round_and_recip(d_raw, q_raw, use_ue8m0)


# =============================================================================
# Vectorized Global Load / Store Helpers (128-bit & 64-bit)
# =============================================================================

@dsl_user_op
def ldg128_nc_v4_u32(ptr: cute.Pointer, *, loc=None, ip=None):
    """128-bit read-only global load (ld.global.nc.v4.u32) returning 4 Uint32."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [addr],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def stg128_v4_u32(
    ptr: cute.Pointer,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """128-bit global store (st.global.v4.u32)."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [
            addr,
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ldg64_nc_v2_u32(ptr: cute.Pointer, *, loc=None, ip=None):
    """64-bit read-only global load (ld.global.nc.v2.u32) returning 2 Uint32."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [addr],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def stg64_v2_u32(
    ptr: cute.Pointer,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """64-bit global store (st.global.v2.u32)."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [
            addr,
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )



@dsl_user_op
def ptr_to_i64(ptr: cute.Pointer, *, loc=None, ip=None) -> cutlass.Int64:
    """Convert a global cute.Pointer to raw 64-bit address integer (for alignment checks)."""
    return cutlass.Int64(ptr.toint(loc=loc, ip=ip))


@dsl_user_op
def ldg32_nc_u32(ptr: cute.Pointer, *, loc=None, ip=None) -> cutlass.Uint32:
    """32-bit read-only global load (ld.global.nc.u32)."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.i32(),
        [addr],
        "ld.global.nc.u32 $0, [$1];",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def stg32_u32(ptr: cute.Pointer, w0: cutlass.Uint32, *, loc=None, ip=None) -> None:
    """32-bit global store (st.global.u32)."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [addr, cutlass.Uint32(w0).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg16_u16(ptr: cute.Pointer, w0: cutlass.Uint16, *, loc=None, ip=None) -> None:
    """16-bit global store (st.global.u16)."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [addr, cutlass.Uint16(w0).ir_value(loc=loc, ip=ip)],
        "st.global.u16 [$0], $1;",
        "l,h,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# =============================================================================
# Warp Shuffle & Reduction Helpers (Width 8 / 16 / 32)
# =============================================================================

@dsl_user_op
def shfl_bfly_f32(val: cutlass.Float32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        "=f,f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def shfl_bfly_f32_w8(
    val: cutlass.Float32, offset: cutlass.Int32, mask: cutlass.Uint32, *, loc=None, ip=None
) -> cutlass.Float32:
    """Width-8 sub-warp butterfly shuffle (segMask=24, maxLane=31 -> 0x181f)."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(mask).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.bfly.b32 $0, $1, $2, 0x181f, $3;",
        "=f,f,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def shfl_bfly_i32(val: cutlass.Int32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def shfl_up_i32(val: cutlass.Int32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def shfl_idx_i32(val: cutlass.Int32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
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
    return cutlass.Int32(res)


@dsl_user_op
def shfl_idx_u32(val: cutlass.Uint32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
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


@cute.jit
def reduce_max_8lanes_masked(val: cutlass.Float32, mask: cutlass.Uint32) -> cutlass.Float32:
    v = fmax_f32(val, shfl_bfly_f32_w8(val, cutlass.Int32(4), mask))
    v = fmax_f32(v, shfl_bfly_f32_w8(v, cutlass.Int32(2), mask))
    v = fmax_f32(v, shfl_bfly_f32_w8(v, cutlass.Int32(1), mask))
    return v


@cute.jit
def reduce_max_16lanes(val: cutlass.Float32) -> cutlass.Float32:
    v = fmax_f32(val, shfl_bfly_f32(val, cutlass.Int32(8)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(4)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(2)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(1)))
    return v


@cute.jit
def reduce_max_32lanes(val: cutlass.Float32) -> cutlass.Float32:
    v = fmax_f32(val, shfl_bfly_f32(val, cutlass.Int32(16)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(8)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(4)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(2)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(1)))
    return v


# =============================================================================
# Hopper PDL & Memory Fence Primitives
# =============================================================================

@dsl_user_op
def pdl_wait_fence(*, loc=None, ip=None):
    """griddepcontrol.wait with memory clobber so global loads cannot hoist above it."""
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.wait;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def pdl_launch_dependents_fence(*, loc=None, ip=None):
    """griddepcontrol.launch_dependents with memory clobber."""
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.launch_dependents;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_proxy_async_cta(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.shared::cta;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def keep_live_u32(val: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Zero-instruction barrier preventing ptxas from rematerializing a precomputed SMEM offset from SR_TID."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
        "",
        "=r,0",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def keep_live_i64(val: cutlass.Int64, *, loc=None, ip=None) -> cutlass.Int64:
    """Empty volatile asm fence keeping index arithmetic ahead of branch/conversion."""
    res = llvm.inline_asm(
        T.i64(),
        [cutlass.Int64(val).ir_value(loc=loc, ip=ip)],
        "",
        "=l,0",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int64(res)


@dsl_user_op
def fast_divmod_u32(
    n: cutlass.Int32,
    d: cutlass.Int32,
    mul_i32: cutlass.Int32,
    shift_lo: cutlass.Int32,
    shift_hi: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Zero-branch exact unsigned 32-bit divmod using host-precomputed magic multiplier."""
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [
            cutlass.Int32(n).ir_value(loc=loc, ip=ip),
            cutlass.Int32(d).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mul_i32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(shift_lo).ir_value(loc=loc, ip=ip),
            cutlass.Int32(shift_hi).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .u32 t, diff, sm;\n"
        "  mul.hi.u32 t, $2, $4;\n"
        "  sub.u32 diff, $2, t;\n"
        "  shr.u32 diff, diff, $5;\n"
        "  add.u32 sm, diff, t;\n"
        "  shr.u32 $0, sm, $6;\n"
        "  mul.lo.u32 t, $0, $3;\n"
        "  sub.u32 $1, $2, t;\n"
        "}",
        "=r,=r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def fast_div_u32(
    n: cutlass.Int32,
    mul_i32: cutlass.Int32,
    shift_lo: cutlass.Int32,
    shift_hi: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int32:
    """Zero-branch exact unsigned 32-bit quotient using host-precomputed magic multiplier."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(n).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mul_i32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(shift_lo).ir_value(loc=loc, ip=ip),
            cutlass.Int32(shift_hi).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .u32 t, diff, sm;\n"
        "  mul.hi.u32 t, $1, $2;\n"
        "  sub.u32 diff, $1, t;\n"
        "  shr.u32 diff, diff, $3;\n"
        "  add.u32 sm, diff, t;\n"
        "  shr.u32 $0, sm, $4;\n"
        "}",
        "=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.jit
def pdl_prologue(pdl: cutlass.Int32, tidx: cutlass.Int32, release_at_start: cutlass.Int32):
    """Runtime-gated griddepcontrol.wait + optional thread-0 launch_dependents."""
    if pdl != cutlass.Int32(0):
        pdl_wait_fence()
        if release_at_start != cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                pdl_launch_dependents_fence()


@cute.jit
def pdl_epilogue(pdl: cutlass.Int32, tidx: cutlass.Int32):
    """CTA-wide barrier + runtime-gated thread-0 launch_dependents strictly after stores."""
    if pdl != cutlass.Int32(0):
        cute.arch.barrier()
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()



@cute.jit
def pdl_epilogue_rethread(pdl: cutlass.Int32):
    """CTA-wide barrier + runtime-gated thread-0 launch_dependents re-reading tidx to avoid keeping it live."""
    if pdl != cutlass.Int32(0):
        cute.arch.barrier()
        tidx_end, _, _ = cute.arch.thread_idx()
        if tidx_end == cutlass.Int32(0):
            pdl_launch_dependents_fence()
