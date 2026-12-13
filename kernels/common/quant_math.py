"""Bit-exact CuTe-DSL device math primitives for Activation Contract v1 and FP8/MXFP8 quantization.

Every arithmetic instruction matches fish-scales-ops 0.3.0 bit for bit:
- Exact IEEE fp32 div.rn.f32 and mul.rn.f32 (immune to fast-math changes)
- Exact e8m0_from_amax (RCEIL via 448.f / amax -> 1.f / q_raw -> exp + (mant != 0), cap 254)
- Exact paired cvt.rn.satfinite.e4m3x2.f32
- Exact bf16x2 SiLU via mul.rn.bf16x2 + tanh.approx.bf16x2 + fma.rn.bf16x2 + mul.rn.bf16x2
- Exact warp shuffle reductions (sub-warp 8-lane and full-warp 32-lane)
"""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm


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
def mul_rn_f32x2(
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    b0: cutlass.Float32,
    b1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Blackwell sm_120a packed FP32x2 multiply (mul.rn.f32x2): 2x throughput, 0-ULP bit-exact."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [
            cutlass.Float32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(a1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b1).ir_value(loc=loc, ip=ip),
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
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def add_rn_f32x2(
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    b0: cutlass.Float32,
    b1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Blackwell sm_120a packed FP32x2 add (add.rn.f32x2): 2x throughput, 0-ULP bit-exact."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [
            cutlass.Float32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(a1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b1).ir_value(loc=loc, ip=ip),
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
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def fma_rn_f32x2(
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    b0: cutlass.Float32,
    b1: cutlass.Float32,
    c0: cutlass.Float32,
    c1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Blackwell sm_120a packed FP32x2 FMA (fma.rn.f32x2): 2x throughput, 0-ULP bit-exact."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [
            cutlass.Float32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(a1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c1).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b64 pa, pb, pc, pd;\n"
        "  mov.b64 pa, {$2, $3};\n"
        "  mov.b64 pb, {$4, $5};\n"
        "  mov.b64 pc, {$6, $7};\n"
        "  fma.rn.f32x2 pd, pa, pb, pc;\n"
        "  mov.b64 {$0, $1}, pd;\n"
        "}",
        "=f,=f,f,f,f,f,f,f",
        has_side_effects=False,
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
def abs_max_bf16x4_f32(lo32: cutlass.Uint32, hi32: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    """Zero-loss exact max(|x0|, |x1|, |x2|, |x3|) on 2 packed bf16x2 words using abs.bf16x2 + max.bf16x2."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Uint32(lo32).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(hi32).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 a0, a1, mx, u0, u1;\n"
        "  .reg .f32 f0, f1;\n"
        "  abs.bf16x2 a0, $1;\n"
        "  abs.bf16x2 a1, $2;\n"
        "  max.bf16x2 mx, a0, a1;\n"
        "  and.b32 u0, mx, 0xffff;\n"
        "  shl.b32 u0, u0, 16;\n"
        "  and.b32 u1, mx, 0xffff0000;\n"
        "  mov.b32 f0, u0;\n"
        "  mov.b32 f1, u1;\n"
        "  max.f32 $0, f0, f1;\n"
        "}",
        "=f,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def fp8x4_from_scaled_f32(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    qs: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Bit-exact quantize4 via Blackwell mul.rn.f32x2 + cvt.rn.satfinite.e4m3x2.f32."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
            cutlass.Float32(qs).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b64 p01, p23, pqs, r01, r23;\n"
        "  .reg .f32 s0, s1, s2, s3;\n"
        "  .reg .b16 lo, hi;\n"
        "  mov.b64 p01, {$1, $2};\n"
        "  mov.b64 p23, {$3, $4};\n"
        "  mov.b64 pqs, {$5, $5};\n"
        "  mul.rn.f32x2 r01, p01, pqs;\n"
        "  mul.rn.f32x2 r23, p23, pqs;\n"
        "  mov.b64 {s0, s1}, r01;\n"
        "  mov.b64 {s2, s3}, r23;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, s1, s0;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, s3, s2;\n"
        "  mov.b32 $0, {lo, hi};\n"
        "}",
        "=r,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def e8m0_from_amax_ue8m0(amax: cutlass.Float32, *, allow_min_scale: bool = False, loc=None, ip=None):
    """Division-free bit-exact UE8M0 scale + power-of-two reciprocal for amax >= 1e-10f.

    Exhaustively verified 0 mismatches across all 1,352,931,586 IEEE-754 fp32 patterns
    in [1e-10, +inf] against fso_e8m0_from_amax (2x div.rn.f32).
    For unfloored MXFP4 SwiGLU, allow_min_scale distinguishes a zero block
    from a nonzero block with byte 0 (scale 2**-127, reciprocal 2**127).
    Returns (quant_scale: Float32, e8m0_byte: Uint32, dequant_scale: Float32).
    """
    # The exponent subtraction already gives the exact reciprocal at byte 0.
    # Only an all-zero block needs the identity multiplier and zero dequant.
    zero_test = "  setp.eq.u32 p0, b_u, 0;\n"
    if allow_min_scale:
        zero_test = (
            "  setp.eq.f32 p0, $3, 0f00000000;\n"
            "  max.u32 ds_u, ds_u, 0x00400000;\n"
            "  selp.u32 ds_u, 0, ds_u, p0;\n"
        )
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, i32, f32)>"),
        [cutlass.Float32(amax).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 bits, e, f, sub_v, b_u, ds_u, inv_e, q_u;\n"
        "  .reg .s32 b_s;\n"
        "  .reg .pred p_le, p_inf, p0, p254;\n"
        "  mov.b32 bits, $3;\n"
        "  shr.u32 e, bits, 23;\n"
        "  and.b32 e, e, 255;\n"
        "  and.b32 f, bits, 0x7fffff;\n"
        "  setp.le.u32 p_le, f, 0x600000;\n"
        "  selp.u32 sub_v, 8, 7, p_le;\n"
        "  sub.s32 b_s, e, sub_v;\n"
        "  max.s32 b_s, b_s, 0;\n"
        "  min.s32 b_s, b_s, 254;\n"
        "  setp.eq.u32 p_inf, e, 255;\n"
        "  selp.u32 b_u, 254, b_s, p_inf;\n"
        "  shl.b32 ds_u, b_u, 23;\n"
        f"{zero_test}"
        "  mov.b32 $1, b_u;\n"
        "  mov.b32 $2, ds_u;\n"
        "  sub.u32 inv_e, 254, b_u;\n"
        "  shl.b32 q_u, inv_e, 23;\n"
        "  setp.eq.u32 p254, b_u, 254;\n"
        "  selp.u32 q_u, 0x3f800000, q_u, p0;\n"
        "  selp.u32 q_u, 0x00400000, q_u, p254;\n"
        "  mov.b32 $0, q_u;\n"
        "}",
        "=f,=r,=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
    )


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
def fp8x4_from_floats(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Pack 4 fp32 values into 1 uint32 of 4 e4m3fn bytes (v0 in byte 0 .. v3 in byte 3).

    In PTX `cvt.rn.satfinite.e4m3x2.f32 d, a, b`, `a` maps to upper byte [15:8] and
    `b` maps to lower byte [7:0].
    """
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
def fp8_from_float(v: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint8:
    """Convert 1 fp32 value to 1 e4m3fn byte (satfinite, round-to-nearest)."""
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
    """Exact match to 0.3.0 quant_kernels.cu silu2_mul (bf16x2 SIMD via tanh.approx.bf16x2)."""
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
def byte_perm(a: cutlass.Uint32, b: cutlass.Uint32, sel: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(a).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(sel).ir_value(loc=loc, ip=ip),
        ],
        "prmt.b32 $0, $1, $2, $3;",
        "=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def shfl_bfly_f32(val: cutlass.Float32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Float32:
    """Full-warp (mask=0xFFFFFFFF, width=32) butterfly shuffle for float32."""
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
def shfl_idx_u32(val: cutlass.Uint32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Full-warp (mask=0xFFFFFFFF, width=32) indexed shuffle for uint32."""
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
def shfl_idx_f32(val: cutlass.Float32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Float32:
    """Full-warp (mask=0xFFFFFFFF, width=32) indexed shuffle for float32."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=f,f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def unpack_bf16x2_to_f32_pair(pair_u32: cutlass.Uint32, *, loc=None, ip=None):
    """Exact unpack of packed bf16x2 uint32 into (f0, f1) float32 pair."""
    lo_u32 = (pair_u32 & cutlass.Uint32(0xFFFF)) << cutlass.Uint32(16)
    hi_u32 = pair_u32 & cutlass.Uint32(0xFFFF0000)
    return u32_as_float(lo_u32, loc=loc, ip=ip), u32_as_float(hi_u32, loc=loc, ip=ip)


@dsl_user_op
def unpack_u64_to_u32_pair(w_i64: cutlass.Int64, *, loc=None, ip=None):
    """Split 64-bit word into (lo_u32, hi_u32) via mov.b64."""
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
    """Branchless bit-exact Activation Contract v1 UE8M0 rounding + power-of-two reciprocal.

    Given q_raw = 448/amax and d_raw = 1/q_raw:
      exp = (bits(d_raw) >> 23) & 0xFF
      mant = bits(d_raw) & 0x7FFFFF
      if use_ue8m0 != 0:
          b = min(exp + (mant != 0), 254)
          dequant_scale = u32_as_float(b << 23)
          quant_scale = 1.0 if b==0 else (0x00400000 if b==254 else u32_as_float((254-b) << 23))
      else:
          b = exp
          dequant_scale = d_raw
          quant_scale = q_raw
    """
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
        "  .reg .u32 inv_e, q_u;\n"
        "  .reg .f32 q_ue;\n"
        "  .reg .pred p0, p254, p_ue;\n"
        "  sub.u32 inv_e, 254, $1;\n"
        "  shl.b32 q_u, inv_e, 23;\n"
        "  setp.eq.u32 p0, $1, 0;\n"
        "  setp.eq.u32 p254, $1, 254;\n"
        "  selp.u32 q_u, 0x3f800000, q_u, p0;\n"
        "  selp.u32 q_u, 0x00400000, q_u, p254;\n"
        "  mov.b32 q_ue, q_u;\n"
        "  setp.ne.s32 p_ue, $3, 0;\n"
        "  selp.f32 $0, q_ue, $2, p_ue;\n"
        "}",
        "=f,r,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(qs_f32), cutlass.Uint32(b_u32), cutlass.Float32(ds_f32)


@cute.jit
def e8m0_from_amax(amax: cutlass.Float32, use_ue8m0: cutlass.Int32):
    """Bit-exact Activation Contract v1 e8m0_from_amax (division-free on UE8M0 fast path).

    Returns (quant_scale: Float32, e8m0_byte: Uint32, dequant_scale: Float32).
    """
    qs = cutlass.Float32(0.0)
    byte_v = cutlass.Uint32(0)
    ds = cutlass.Float32(0.0)
    if use_ue8m0 != cutlass.Int32(0):
        qs, byte_v, ds = e8m0_from_amax_ue8m0(amax)
    else:
        q_raw = div_rn_f32(cutlass.Float32(448.0), amax)
        d_raw = div_rn_f32(cutlass.Float32(1.0), q_raw)
        qs, byte_v, ds = _e8m0_round_and_recip(d_raw, q_raw, cutlass.Int32(0))
    return qs, byte_v, ds


@cute.jit
def reduce_max_8lanes(val: cutlass.Float32) -> cutlass.Float32:
    """8-lane sub-warp exact max reduction (offsets 4, 2, 1 stay inside each 8-lane group)."""
    v = fmax_f32(val, shfl_bfly_f32(val, cutlass.Int32(4)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(2)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(1)))
    return v


@cute.jit
def reduce_max_32lanes(val: cutlass.Float32) -> cutlass.Float32:
    """Full 32-lane warp exact max reduction (offsets 16, 8, 4, 2, 1)."""
    v = fmax_f32(val, shfl_bfly_f32(val, cutlass.Int32(16)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(8)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(4)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(2)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(1)))
    return v


@cute.jit
def pack_4bytes_from_lanes(byte_v: cutlass.Uint32) -> cutlass.Int32:
    """Gather UE8M0 bytes from lanes 0, 8, 16, 24 into one int32 word at lane 0."""
    b0 = byte_v
    b1 = shfl_idx_u32(byte_v, cutlass.Int32(8))
    b2 = shfl_idx_u32(byte_v, cutlass.Int32(16))
    b3 = shfl_idx_u32(byte_v, cutlass.Int32(24))
    packed = b0 | (b1 << cutlass.Uint32(8)) | (b2 << cutlass.Uint32(16)) | (b3 << cutlass.Uint32(24))
    return cutlass.Int32(packed)
