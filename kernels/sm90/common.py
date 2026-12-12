"""Self-contained Hopper (sm_90a) PTX & CuTe-DSL math/memory/sync primitives.

Strictly isolated from `kernels/sm120/` and `kernels/common/` so Blackwell-only
PTX optimizations (e.g. `f32x2` packed ops, `tcgen05`) can never break `sm_90a`.
Every arithmetic helper uses exact Hopper-legal PTX matching fish-scales-ops 0.3.0
bit for bit.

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


# =============================================================================
# Hopper Dense GEMM, Cluster / DSMEM / WGMMA & Coherent Epilogue Primitives
# =============================================================================

@dsl_user_op
def f32_neg_zero(*, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [],
        "mov.b32 $0, 0x80000000;",
        "=f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def ld_global_u16_coherent(ptr_u64: cutlass.Int64, *, loc=None, ip=None) -> cutlass.Uint16:
    """Coherent 2-byte global load (ld.global.u16, NEVER .nc; volatile so PDL-safe)."""
    res = llvm.inline_asm(
        T.i16(),
        [cutlass.Int64(ptr_u64).ir_value(loc=loc, ip=ip)],
        "ld.global.u16 $0, [$1];",
        "=h,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint16(res)


@dsl_user_op
def ld_global_u32_coherent(ptr_u64: cutlass.Int64, *, loc=None, ip=None) -> cutlass.Uint32:
    """Coherent 4-byte global load (ld.global.u32, NEVER .nc; volatile so PDL-safe)."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int64(ptr_u64).ir_value(loc=loc, ip=ip)],
        "ld.global.u32 $0, [$1];",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def ld_global_f32_coherent(ptr_u64: cutlass.Int64, *, loc=None, ip=None) -> cutlass.Float32:
    """Coherent 4-byte fp32 global load (ld.global.f32, volatile so PDL-safe)."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Int64(ptr_u64).ir_value(loc=loc, ip=ip)],
        "ld.global.f32 $0, [$1];",
        "=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def prefetch_l1(ptr_u64: cutlass.Int64, *, loc=None, ip=None) -> None:
    """Non-faulting L1 cache line prefetch (prefetch.L1, strictly after PDL wait)."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(ptr_u64).ir_value(loc=loc, ip=ip)],
        "prefetch.L1 [$0];",
        "l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def prefetch_l2(ptr_u64: cutlass.Int64, *, loc=None, ip=None) -> None:
    """Non-faulting L2 cache line prefetch (prefetch.L2, strictly after PDL wait)."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(ptr_u64).ir_value(loc=loc, ip=ip)],
        "prefetch.L2 [$0];",
        "l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def dense_bias_term_u16(b_u16: cutlass.Uint16, *, loc=None, ip=None) -> cutlass.Float32:
    """Exact 0.3.0 epilogue_device.cuh dense_bias_term: +0.0 -> -0.0, all else preserved."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint16(b_u16).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 tmp, mag;\n"
        "  .reg .pred p_zero;\n"
        "  cvt.u32.u16 tmp, $1;\n"
        "  and.b32 mag, tmp, 0x7fff;\n"
        "  setp.eq.u32 p_zero, mag, 0;\n"
        "  shl.b32 tmp, tmp, 16;\n"
        "  selp.u32 tmp, 0x80000000, tmp, p_zero;\n"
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
def dense_erff_f32(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Exact CUDA 13.0 libdevice __nv_erff sequence (0.3.0 dense_epi_math.cuh), bit-exact on every fp32."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .f32 t, nt, xs, rs, rl, e, ne, ome, large_v;\n"
        "  .reg .pred p_large;\n"
        "  abs.f32 t, $1;\n"
        "  setp.ge.f32 p_large, t, 0f3F8060FE;\n"
        "  mul.rn.f32 xs, $1, $1;\n"
        "  fma.rn.f32 rs, 0f38B1E96A, xs, 0fBA574D20;\n"
        "  fma.rn.f32 rs, rs, xs, 0f3BAAD5EA;\n"
        "  fma.rn.f32 rs, rs, xs, 0fBCDC1BE7;\n"
        "  fma.rn.f32 rs, rs, xs, 0f3DE718AF;\n"
        "  fma.rn.f32 rs, rs, xs, 0fBEC093AC;\n"
        "  fma.rn.f32 rs, rs, xs, 0f3E0375D3;\n"
        "  fma.rn.f32 rs, rs, $1, $1;\n"
        "  fma.rn.f32 rl, 0f38EB4C3A, t, 0fBAAE005B;\n"
        "  fma.rn.f32 rl, rl, t, 0f3C09919F;\n"
        "  fma.rn.f32 rl, rl, t, 0fBD24D99A;\n"
        "  fma.rn.f32 rl, rl, t, 0f3E235519;\n"
        "  fma.rn.f32 rl, rl, t, 0f3F69B4F9;\n"
        "  fma.rn.f32 rl, rl, t, 0f3F210A14;\n"
        "  neg.f32 nt, t;\n"
        "  fma.rn.f32 rl, rl, nt, nt;\n"
        "  ex2.approx.ftz.f32 e, rl;\n"
        "  neg.f32 ne, e;\n"
        "  add.rn.f32 ome, 0f3F800000, ne;\n"
        "  copysign.f32 large_v, $1, ome;\n"
        "  selp.f32 $0, large_v, rs, p_large;\n"
        "}",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@cute.jit
def dense_gelu_erf_f32(v: cutlass.Float32) -> cutlass.Float32:
    """Exact 0.3.0 epilogue_device.cuh dense_gelu_erf: RN(RN(0.5*v) * RN(1 + erff(RN(v * sqrt(0.5)))))."""
    x = mul_rn_f32(v, u32_as_float(cutlass.Uint32(0x3F3504F3)))
    e = dense_erff_f32(x)
    one_plus_e = add_rn_f32(cutlass.Float32(1.0), e)
    half_v = mul_rn_f32(cutlass.Float32(0.5), v)
    return mul_rn_f32(half_v, one_plus_e)


@dsl_user_op
def dense_erff_f32_x4(
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    a2: cutlass.Float32,
    a3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """4-wide interleaved exact CUDA 13.0 __nv_erff (bit-identical to 4x dense_erff_f32, 4x ILP)."""
    ret_ty = llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()])
    res = llvm.inline_asm(
        ret_ty,
        [
            cutlass.Float32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(a1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(a2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(a3).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .f32 t0, t1, t2, t3;\n"
        "  .reg .f32 xs0, xs1, xs2, xs3;\n"
        "  .reg .f32 rs0, rs1, rs2, rs3;\n"
        "  .reg .f32 rl0, rl1, rl2, rl3;\n"
        "  .reg .pred p0, p1, p2, p3;\n"
        "  abs.f32 t0, $4; abs.f32 t1, $5; abs.f32 t2, $6; abs.f32 t3, $7;\n"
        "  setp.ge.f32 p0, t0, 0f3F8060FE; setp.ge.f32 p1, t1, 0f3F8060FE;\n"
        "  setp.ge.f32 p2, t2, 0f3F8060FE; setp.ge.f32 p3, t3, 0f3F8060FE;\n"
        "  mul.rn.f32 xs0, $4, $4; mul.rn.f32 xs1, $5, $5; mul.rn.f32 xs2, $6, $6; mul.rn.f32 xs3, $7, $7;\n"
        "  fma.rn.f32 rs0, 0f38B1E96A, xs0, 0fBA574D20; fma.rn.f32 rs1, 0f38B1E96A, xs1, 0fBA574D20;\n"
        "  fma.rn.f32 rs2, 0f38B1E96A, xs2, 0fBA574D20; fma.rn.f32 rs3, 0f38B1E96A, xs3, 0fBA574D20;\n"
        "  fma.rn.f32 rs0, rs0, xs0, 0f3BAAD5EA; fma.rn.f32 rs1, rs1, xs1, 0f3BAAD5EA;\n"
        "  fma.rn.f32 rs2, rs2, xs2, 0f3BAAD5EA; fma.rn.f32 rs3, rs3, xs3, 0f3BAAD5EA;\n"
        "  fma.rn.f32 rs0, rs0, xs0, 0fBCDC1BE7; fma.rn.f32 rs1, rs1, xs1, 0fBCDC1BE7;\n"
        "  fma.rn.f32 rs2, rs2, xs2, 0fBCDC1BE7; fma.rn.f32 rs3, rs3, xs3, 0fBCDC1BE7;\n"
        "  fma.rn.f32 rs0, rs0, xs0, 0f3DE718AF; fma.rn.f32 rs1, rs1, xs1, 0f3DE718AF;\n"
        "  fma.rn.f32 rs2, rs2, xs2, 0f3DE718AF; fma.rn.f32 rs3, rs3, xs3, 0f3DE718AF;\n"
        "  fma.rn.f32 rs0, rs0, xs0, 0fBEC093AC; fma.rn.f32 rs1, rs1, xs1, 0fBEC093AC;\n"
        "  fma.rn.f32 rs2, rs2, xs2, 0fBEC093AC; fma.rn.f32 rs3, rs3, xs3, 0fBEC093AC;\n"
        "  fma.rn.f32 rs0, rs0, xs0, 0f3E0375D3; fma.rn.f32 rs1, rs1, xs1, 0f3E0375D3;\n"
        "  fma.rn.f32 rs2, rs2, xs2, 0f3E0375D3; fma.rn.f32 rs3, rs3, xs3, 0f3E0375D3;\n"
        "  fma.rn.f32 rs0, rs0, $4, $4; fma.rn.f32 rs1, rs1, $5, $5;\n"
        "  fma.rn.f32 rs2, rs2, $6, $6; fma.rn.f32 rs3, rs3, $7, $7;\n"
        "  fma.rn.f32 rl0, 0f38EB4C3A, t0, 0fBAAE005B; fma.rn.f32 rl1, 0f38EB4C3A, t1, 0fBAAE005B;\n"
        "  fma.rn.f32 rl2, 0f38EB4C3A, t2, 0fBAAE005B; fma.rn.f32 rl3, 0f38EB4C3A, t3, 0fBAAE005B;\n"
        "  fma.rn.f32 rl0, rl0, t0, 0f3C09919F; fma.rn.f32 rl1, rl1, t1, 0f3C09919F;\n"
        "  fma.rn.f32 rl2, rl2, t2, 0f3C09919F; fma.rn.f32 rl3, rl3, t3, 0f3C09919F;\n"
        "  fma.rn.f32 rl0, rl0, t0, 0fBD24D99A; fma.rn.f32 rl1, rl1, t1, 0fBD24D99A;\n"
        "  fma.rn.f32 rl2, rl2, t2, 0fBD24D99A; fma.rn.f32 rl3, rl3, t3, 0fBD24D99A;\n"
        "  fma.rn.f32 rl0, rl0, t0, 0f3E235519; fma.rn.f32 rl1, rl1, t1, 0f3E235519;\n"
        "  fma.rn.f32 rl2, rl2, t2, 0f3E235519; fma.rn.f32 rl3, rl3, t3, 0f3E235519;\n"
        "  fma.rn.f32 rl0, rl0, t0, 0f3F69B4F9; fma.rn.f32 rl1, rl1, t1, 0f3F69B4F9;\n"
        "  fma.rn.f32 rl2, rl2, t2, 0f3F69B4F9; fma.rn.f32 rl3, rl3, t3, 0f3F69B4F9;\n"
        "  fma.rn.f32 rl0, rl0, t0, 0f3F210A14; fma.rn.f32 rl1, rl1, t1, 0f3F210A14;\n"
        "  fma.rn.f32 rl2, rl2, t2, 0f3F210A14; fma.rn.f32 rl3, rl3, t3, 0f3F210A14;\n"
        "  neg.f32 t0, t0; neg.f32 t1, t1; neg.f32 t2, t2; neg.f32 t3, t3;\n"
        "  fma.rn.f32 rl0, rl0, t0, t0; fma.rn.f32 rl1, rl1, t1, t1;\n"
        "  fma.rn.f32 rl2, rl2, t2, t2; fma.rn.f32 rl3, rl3, t3, t3;\n"
        "  ex2.approx.ftz.f32 rl0, rl0; ex2.approx.ftz.f32 rl1, rl1;\n"
        "  ex2.approx.ftz.f32 rl2, rl2; ex2.approx.ftz.f32 rl3, rl3;\n"
        "  neg.f32 rl0, rl0; neg.f32 rl1, rl1; neg.f32 rl2, rl2; neg.f32 rl3, rl3;\n"
        "  add.rn.f32 rl0, 0f3F800000, rl0; add.rn.f32 rl1, 0f3F800000, rl1;\n"
        "  add.rn.f32 rl2, 0f3F800000, rl2; add.rn.f32 rl3, 0f3F800000, rl3;\n"
        "  copysign.f32 rl0, $4, rl0; copysign.f32 rl1, $5, rl1;\n"
        "  copysign.f32 rl2, $6, rl2; copysign.f32 rl3, $7, rl3;\n"
        "  selp.f32 $0, rl0, rs0, p0; selp.f32 $1, rl1, rs1, p1;\n"
        "  selp.f32 $2, rl2, rs2, p2; selp.f32 $3, rl3, rs3, p3;\n"
        "}",
        "=f,=f,=f,=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@cute.jit
def dense_gelu_erf_f32_x4(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
):
    """4-wide exact dense_gelu_erf: bit-identical to 4x dense_gelu_erf_f32."""
    inv_sqrt2 = u32_as_float(cutlass.Uint32(0x3F3504F3))
    half = cutlass.Float32(0.5)
    one = cutlass.Float32(1.0)
    x0 = mul_rn_f32(v0, inv_sqrt2)
    x1 = mul_rn_f32(v1, inv_sqrt2)
    x2 = mul_rn_f32(v2, inv_sqrt2)
    x3 = mul_rn_f32(v3, inv_sqrt2)
    e0, e1, e2, e3 = dense_erff_f32_x4(x0, x1, x2, x3)
    return (
        mul_rn_f32(mul_rn_f32(half, v0), add_rn_f32(one, e0)),
        mul_rn_f32(mul_rn_f32(half, v1), add_rn_f32(one, e1)),
        mul_rn_f32(mul_rn_f32(half, v2), add_rn_f32(one, e2)),
        mul_rn_f32(mul_rn_f32(half, v3), add_rn_f32(one, e3)),
    )


@cute.jit
def dense_epilogue_value_rt(
    acc: cutlass.Float32,
    has_bias: cutlass.Int32,
    bias_u16: cutlass.Uint16,
    act_code: cutlass.Int32,
    has_res: cutlass.Int32,
    res_u16: cutlass.Uint16,
) -> cutlass.Float32:
    """Exact 0.3.0 dense epilogue order: acc -> +bias_term -> act -> +residual (uncontracted IEEE fp32)."""
    v = acc
    if has_bias != cutlass.Int32(0):
        v = add_rn_f32(v, dense_bias_term_u16(bias_u16))
    if act_code != cutlass.Int32(0):
        v = dense_gelu_erf_f32(v)
    if has_res != cutlass.Int32(0):
        v = add_rn_f32(v, bf16_u16_to_f32(res_u16))
    return v


@cute.jit
def load_bf16_pair_coherent(
    base_u64: cutlass.Int64,
    elem_off: cutlass.Int64,
    aligned4: cutlass.Int32,
    valid0: cutlass.Boolean,
    valid1: cutlass.Boolean,
):
    """Coherent 2-element bf16 load with 4B fast path and 2B odd-offset scalar fallback."""
    u0 = cutlass.Uint16(0)
    u1 = cutlass.Uint16(0)
    if aligned4 != cutlass.Int32(0) and valid0 and valid1:
        w = ld_global_u32_coherent(base_u64 + (elem_off << cutlass.Int64(1)))
        u0 = cutlass.Uint16(w & cutlass.Uint32(0xFFFF))
        u1 = cutlass.Uint16((w >> cutlass.Uint32(16)) & cutlass.Uint32(0xFFFF))
    else:
        if valid0:
            u0 = ld_global_u16_coherent(base_u64 + (elem_off << cutlass.Int64(1)))
        if valid1:
            u1 = ld_global_u16_coherent(base_u64 + ((elem_off + cutlass.Int64(1)) << cutlass.Int64(1)))
    return u0, u1


@dsl_user_op
def smem_ptr_to_u32(ptr: cute.Pointer, *, loc=None, ip=None) -> cutlass.Uint32:
    p_int = (
        cute.arch.cvta_generic_to_shared(ptr, loc=loc, ip=ip)
        if hasattr(cute.arch, "cvta_generic_to_shared")
        else ptr.toint(loc=loc, ip=ip)
    )
    return cutlass.Uint32(p_int)


@dsl_user_op
def mapa_cluster_u32(smem_u32: cutlass.Uint32, rank: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(smem_u32).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(rank).ir_value(loc=loc, ip=ip),
        ],
        "mapa.shared::cluster.u32 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def st_async_dsmem_v4_f32(
    remote_addr: cutlass.Uint32,
    a: cutlass.Float32,
    b: cutlass.Float32,
    c: cutlass.Float32,
    d: cutlass.Float32,
    remote_mbar: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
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
        "r,f,f,f,f,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lds_f32(addr: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.f32 $0, [$1];",
        "=f,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def lds_v2_f32(addr: cutlass.Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [cutlass.Uint32(addr).ir_value(loc=loc, ip=ip)],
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
def lds_v4_f32(addr: cutlass.Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [cutlass.Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def sts_f32(
    addr: cutlass.Uint32,
    v0: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """32-bit shared store of 1 Float32 (st.shared.f32)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.f32 [$0], $1;",
        "r,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_v4_f32(
    addr: cutlass.Uint32,
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """128-bit shared store of 4 Float32 (st.shared.v4.f32)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stmatrix_x4_trans_b16(
    smem_u32: cutlass.Uint32,
    r0: cutlass.Uint32,
    r1: cutlass.Uint32,
    r2: cutlass.Uint32,
    r3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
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
        "r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stmatrix_x2_trans_b16(
    smem_u32: cutlass.Uint32,
    r0: cutlass.Uint32,
    r1: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_u32).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(r0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(r1).ir_value(loc=loc, ip=ip),
        ],
        "stmatrix.sync.aligned.x2.trans.m8n8.shared.b16 [$0], {$1, $2};",
        "r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sync_warp(*, loc=None, ip=None):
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
def mbar_init(mbar_u32: cutlass.Uint32, count: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(mbar_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(count).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_arrive_expect_tx(mbar_u32: cutlass.Uint32, tx_bytes: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(mbar_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(tx_bytes).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_bulk_g2s(
    smem_u32: cutlass.Uint32,
    gmem_u64: cutlass.Int64,
    size_bytes: cutlass.Int32,
    mbar_u32: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """1D TMA bulk copy global -> shared::cluster completing tx bytes on mbar."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gmem_u64).ir_value(loc=loc, ip=ip),
            cutlass.Int32(size_bytes).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(mbar_u32).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_mbar_init_cluster(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.mbarrier_init.release.cluster;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def pin_f32_2(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None):
    """Zero-instruction compiler barrier ensuring `a` and `b` are materialized before barrier release."""
    llvm.inline_asm(
        None,
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "",
        "f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# =============================================================================
# Stage H3: MoE Grouped SwiGLU / Cluster-Split Shared & Barrier Helpers (sm_90a)
# =============================================================================

@dsl_user_op
def sts_u16(addr: cutlass.Uint32, val: cutlass.Uint16, *, loc=None, ip=None) -> None:
    """16-bit shared store (st.shared.u16)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint16(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.u16 [$0], $1;",
        "r,h,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_u32(addr: cutlass.Uint32, val: cutlass.Uint32, *, loc=None, ip=None) -> None:
    """32-bit shared store (st.shared.u32)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.u32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lds_u32(addr: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """32-bit shared load (ld.shared.u32)."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.u32 $0, [$1];",
        "=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def sts_v2_f32(
    addr: cutlass.Uint32,
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """64-bit shared store of 2 Float32 (st.shared.v2.f32)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(addr).ir_value(loc=loc, ip=ip),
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
def sts_v4_u32(
    addr: cutlass.Uint32,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    v2: cutlass.Uint32,
    v3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """128-bit shared store of 4 Uint32 (st.shared.v4.u32)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lds_v4_u32(addr: cutlass.Uint32, *, loc=None, ip=None):
    """128-bit shared load of 4 Uint32 (ld.shared.v4.u32)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [cutlass.Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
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
def st_cluster_v2_f32(
    remote_addr: cutlass.Uint32,
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Cluster-scope DSMEM v2.f32 store (st.shared::cluster.v2.f32)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(remote_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared::cluster.v2.f32 [$0], {$1, $2};",
        "r,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_arrive_cluster(remote_mbar: cutlass.Uint32, *, loc=None, ip=None) -> None:
    """Release-cluster arrival on peer CTA mbarrier (mbarrier.arrive.release.cluster.shared::cluster.b64)."""
    llvm.inline_asm(
        None,
        [cutlass.Uint32(remote_mbar).ir_value(loc=loc, ip=ip)],
        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [$0];",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_wait_cluster(mbar_u32: cutlass.Uint32, phase: cutlass.Int32, *, loc=None, ip=None) -> None:
    """Acquire-cluster parity wait on local mbarrier (mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(mbar_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred P1; LAB_CWAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [$0], $1; @!P1 bra LAB_CWAIT; }",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def named_barrier_sync(bar_id: cutlass.Int32, num_threads: cutlass.Int32, *, loc=None, ip=None) -> None:
    """Named CTA barrier sync (bar.sync $0, $1)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip),
            cutlass.Int32(num_threads).ir_value(loc=loc, ip=ip),
        ],
        "bar.sync $0, $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def named_barrier_arrive(bar_id: cutlass.Int32, num_threads: cutlass.Int32, *, loc=None, ip=None) -> None:
    """Non-blocking named CTA barrier arrive (bar.arrive $0, $1)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip),
            cutlass.Int32(num_threads).ir_value(loc=loc, ip=ip),
        ],
        "bar.arrive $0, $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def shfl_bfly_u32(val: cutlass.Uint32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Warp butterfly XOR shuffle on Uint32."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def stg_v2_f32(ptr: cute.Pointer, v0: cutlass.Float32, v1: cutlass.Float32, *, loc=None, ip=None) -> None:
    """64-bit global store of 2 Float32 (st.global.v2.f32)."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [
            addr,
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# =============================================================================
# S2 (dense SwiGLU, H200): keel's V2-path SiLU(gate) * up numerics, step by step
# (appended at the end of the file so the line numbers of every existing helper stay the same)
# =============================================================================

@dsl_user_op
def silu_mul_keel_exp_f32(g: cutlass.Float32, u: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """keel sm90_silu_mul_quantize_1x128_kernel (M < 32): (g / (1 + __expf(-g))) * u in fp32, before the bf16 rounding.

    Same instruction sequence as keel's SASS: FMUL g * -log2(e) (0xBFB8AA3B, the __expf constant with the negation
    folded in), non-ftz ex2.approx, FADD 1, IEEE div.rn, FMUL u; every step separately rounded (no contraction).
    """
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(g).ir_value(loc=loc, ip=ip),
            cutlass.Float32(u).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .f32 t, e, d, q;\n"
        "  mul.rn.f32 t, $1, 0fBFB8AA3B;\n"
        "  ex2.approx.f32 e, t;\n"
        "  add.rn.f32 d, e, 0f3F800000;\n"
        "  div.rn.f32 q, $1, d;\n"
        "  mul.rn.f32 $0, q, $2;\n"
        "}",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def silu_mul_keel_tanh_f32(g: cutlass.Float32, u: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """keel silu_mul_quantize_hw_kernel<0> (M >= 32): ((0.5 g) * (1 + tanh.approx.f32(0.5 g))) * u in fp32.

    Same instruction sequence as keel's SASS: FMUL 0.5, MUFU.TANH, FADD 1, FMUL, FMUL u; every step separately rounded.
    """
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(g).ir_value(loc=loc, ip=ip),
            cutlass.Float32(u).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .f32 xh, t, d, p;\n"
        "  mul.rn.f32 xh, $1, 0f3F000000;\n"
        "  tanh.approx.f32 t, xh;\n"
        "  add.rn.f32 d, t, 0f3F800000;\n"
        "  mul.rn.f32 p, xh, d;\n"
        "  mul.rn.f32 $0, p, $2;\n"
        "}",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def ldg128_cs_v4_u32(ptr: cute.Pointer, *, loc=None, ip=None):
    """128-bit streaming global load (ld.global.cs.v4.u32, keel's __ldcs) returning 4 Uint32."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [addr],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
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


# S2: branch-free division fast path for the SwiGLU epilogues. Each div.rn.f32 there has inputs that are functions of ONE
# bf16 value (exp-form SiLU: q = div.rn(g, d(g)); quant: qs = div.rn(448, amax), dq = div.rn(1, qs)), so the fast path
# is used only where it was compared with div.rn.f32 for every bf16 value (runs/perf/s2a/tools/divfast_exhaustive.cu in
# the S2-A run directory: all agree): the SiLU callers fall back to div.rn.f32 outside the verified g range, the quant
# scales cover the whole amax domain without a call (quant_scales_keel). Bits are therefore exactly div.rn.f32's; the
# fast path only removes ptxas's per-division FCHK branch (a BSSY region / slow-path call that serializes the divisions
# of a thread and keeps registers live across calls).
_SILU_EXP_FAST_MAG_LO = 0x1F800000      # |g| >= 2^-64
_SILU_EXP_FAST_POS_HI = 0x5F800000      # g <= 2^64
_SILU_EXP_FAST_NEG_HI = 0x42800000      # g >= -64
_QUANT_FAST_AMAX_HI = 0x7E800000        # amax <= 2^126: direct fast path (amax >= the bf16(1e-10) floor always)


@dsl_user_op
def div_rn_f32_fastpath(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """ptxas's div.rn.f32 expansion without its FCHK range check / slow path: MUFU.RCP, one Newton step, residual
    correction (the same FFMA sequence). Equal to div.rn.f32 only on the verified input ranges (see above)."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .f32 r, nb, e, r1, q0, rr;\n"
        "  rcp.approx.ftz.f32 r, $2;\n"
        "  neg.f32 nb, $2;\n"
        "  fma.rn.f32 e, nb, r, 0f3F800000;\n"
        "  fma.rn.f32 r1, r, e, r;\n"
        "  fma.rn.f32 q0, $1, r1, 0f00000000;\n"
        "  fma.rn.f32 rr, nb, q0, $1;\n"
        "  fma.rn.f32 $0, r1, rr, q0;\n"
        "}",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def silu_keel_exp_den_f32(g: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """d = 1 + __expf(-g) exactly as keel's exp form computes it (FMUL g * -log2(e), non-ftz ex2.approx, FADD 1)."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(g).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .f32 t, e;\n"
        "  mul.rn.f32 t, $1, 0fBFB8AA3B;\n"
        "  ex2.approx.f32 e, t;\n"
        "  add.rn.f32 $0, e, 0f3F800000;\n"
        "}",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@cute.jit
def silu_exp_fast_ok(g: cutlass.Float32) -> cutlass.Int32:
    """1 when div_rn_f32_fastpath(g, silu_keel_exp_den_f32(g)) is verified equal to div.rn.f32, else 0."""
    b = float_as_u32(g)
    mag = b & cutlass.Uint32(0x7FFFFFFF)
    hi = cutlass.Uint32(_SILU_EXP_FAST_NEG_HI) if (b >> cutlass.Uint32(31)) != cutlass.Uint32(0) else cutlass.Uint32(_SILU_EXP_FAST_POS_HI)
    ok = cutlass.Int32(0)
    if mag >= cutlass.Uint32(_SILU_EXP_FAST_MAG_LO) and mag <= hi:
        ok = cutlass.Int32(1)
    return ok


@cute.jit
def quant_scales_keel(amax: cutlass.Float32):
    """(qs, dq) = (div.rn(448, amax), div.rn(1, qs)) for amax >= the bf16(1e-10) floor (keel's bsfp8_quant_scale), with
    no div.rn.f32 call: the verified fast path on [floor, 2^126]; on (2^126, max finite] the same quotient
    448 / amax = 1.75 / (amax * 2^-8) (both operands rescaled by an exact power of two) through the fast path;
    amax = +Inf -> (+0, +Inf). Compared with div.rn.f32 for every bf16 amax in [floor, +Inf] (divfast_exhaustive.cu)."""
    b = float_as_u32(amax)
    big = b > cutlass.Uint32(_QUANT_FAST_AMAX_HI)
    a2 = mul_rn_f32(amax, cutlass.Float32(0.00390625)) if big else amax
    num = cutlass.Float32(1.75) if big else cutlass.Float32(448.0)
    qs = div_rn_f32_fastpath(num, a2)
    dq = div_rn_f32_fastpath(cutlass.Float32(1.0), qs)
    is_inf = b == cutlass.Uint32(0x7F800000)
    qs = cutlass.Float32(0.0) if is_inf else qs
    dq = u32_as_float(cutlass.Uint32(0x7F800000)) if is_inf else dq
    return qs, dq


@cute.jit
def silu_mul_keel_exp_fast_f32(g: cutlass.Float32, u: cutlass.Float32) -> cutlass.Float32:
    """Exp-form h (fp32, before bf16 rounding) via the verified fast path; callers check silu_exp_fast_ok and use
    silu_mul_keel_exp_f32 (div.rn.f32) for the inputs outside the verified range."""
    return mul_rn_f32(div_rn_f32_fastpath(g, silu_keel_exp_den_f32(g)), u)


@dsl_user_op
def ldg128_v4_u32(ptr: cute.Pointer, *, loc=None, ip=None):
    """128-bit plain global load (ld.global.v4.u32, keel's float4 load) returning 4 Uint32."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [addr],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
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
