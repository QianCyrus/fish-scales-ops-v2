"""SM100 quantization PTX helpers, fast UE8M0 rounding, and atom indexing."""
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from kernels.common.quant_math import (
    e8m0_from_amax,
    fmax_f32,
    shfl_bfly_f32,
    u32_as_float,
)

_THREADS = 256
_WARPS = _THREADS // 32

_FLOOR_F32_BITS = 0x2EDBE6FF      # float32(1e-10f)
_FLOOR_BF16_BITS = 0x2EDC0000     # float32(bf16(1e-10f))


# =============================================================================
# Local SM100 PTX helpers: non-clobbering 128-bit LDG.NC / STG, BF16x2/FP32x2
# =============================================================================

@dsl_user_op
def _ldg_v4_u32(ptr: cute.Pointer, *, loc=None, ip=None):
    """128-bit read-only global load (ld.global.nc.v4.u32) without memory clobber."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [addr],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    w0 = llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)
    w1 = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    w2 = llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)
    w3 = llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)
    return cutlass.Uint32(w0), cutlass.Uint32(w1), cutlass.Uint32(w2), cutlass.Uint32(w3)


@dsl_user_op
def _ldg_v4_u32_addr(addr: cutlass.Uint64, *, loc=None, ip=None):
    """128-bit read-only global load (ld.global.nc.v4.u32) from 64-bit byte address."""
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [cutlass.Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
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
def _ldg_v2_u32_addr(addr: cutlass.Uint64, *, loc=None, ip=None):
    """64-bit read-only global load (ld.global.nc.v2.u32) from 64-bit byte address."""
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [cutlass.Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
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
def _stg_v4_u32(
    ptr: cute.Pointer,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Single 128-bit global store (STG.E.128) of 4 Uint32 words."""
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
def _stg_v4_u32_addr(
    addr: cutlass.Uint64,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Single 128-bit global store (STG.E.128) to 64-bit byte address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(addr).ir_value(loc=loc, ip=ip),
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
def _ldg_nc_u32_off(
    addr: cutlass.Uint64,
    offset: cutlass.Constexpr[int] = 0,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """32-bit read-only global load (LDG.E.NC) with compile-time byte offset and side effects."""
    asm = (
        "ld.global.nc.u32 $0, [$1];"
        if offset == 0
        else f"ld.global.nc.u32 $0, [$1 + {int(offset)}];"
    )
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(addr).ir_value(loc=loc, ip=ip)],
        asm,
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _stg_cs_v4_u32_addr(
    addr: cutlass.Uint64,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Single 128-bit streaming global store (STG.E.CS.128) to 64-bit byte address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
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
def _pack_4exp_u32(
    u0: cutlass.Uint32,
    u1: cutlass.Uint32,
    u2: cutlass.Uint32,
    u3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Pack IEEE-754 exponent bytes (bits [30:23]) from 4 u32 words little-endian via add + prmt."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(u0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(u1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(u2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(u3).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 t0, t1, t2, t3, lo, hi;\n"
        "  add.u32 t0, $1, $1;\n"
        "  add.u32 t1, $2, $2;\n"
        "  add.u32 t2, $3, $3;\n"
        "  add.u32 t3, $4, $4;\n"
        "  prmt.b32 lo, t0, t1, 0x0073;\n"
        "  prmt.b32 hi, t2, t3, 0x0073;\n"
        "  prmt.b32 $0, lo, hi, 0x5410;\n"
        "}",
        "=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _abs_max_bf16x8_f32(
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """Exact max(|x0|..|x7|) on 4 packed bf16x2 words via sign-mask + max.bf16x2 + prmt."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 a0, a1, a2, a3, m0, m1, mx, u0, u1, z;\n"
        "  .reg .f32 f0, f1;\n"
        "  and.b32 a0, $1, 0x7fff7fff;\n"
        "  and.b32 a1, $2, 0x7fff7fff;\n"
        "  and.b32 a2, $3, 0x7fff7fff;\n"
        "  and.b32 a3, $4, 0x7fff7fff;\n"
        "  max.bf16x2 m0, a0, a1;\n"
        "  max.bf16x2 m1, a2, a3;\n"
        "  max.bf16x2 mx, m0, m1;\n"
        "  mov.b32 z, 0;\n"
        "  prmt.b32 u0, mx, z, 0x1044;\n"
        "  prmt.b32 u1, mx, z, 0x3244;\n"
        "  mov.b32 f0, u0;\n"
        "  mov.b32 f1, u1;\n"
        "  max.f32 $0, f0, f1;\n"
        "}",
        "=f,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _fp8x4_from_bf16x4_scaled(
    lo32: cutlass.Uint32,
    hi32: cutlass.Uint32,
    qs: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Bit-exact unpack 4 bf16 -> fp32, scale via Blackwell mul.rn.f32x2, pack to e4m3x4."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(lo32).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(hi32).ir_value(loc=loc, ip=ip),
            cutlass.Float32(qs).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 z, u0, u1, u2, u3;\n"
        "  .reg .b64 p01, p23, pqs, r01, r23;\n"
        "  .reg .f32 s0, s1, s2, s3;\n"
        "  .reg .b16 lo, hi;\n"
        "  mov.b32 z, 0;\n"
        "  prmt.b32 u0, $1, z, 0x1044;\n"
        "  prmt.b32 u1, $1, z, 0x3244;\n"
        "  prmt.b32 u2, $2, z, 0x1044;\n"
        "  prmt.b32 u3, $2, z, 0x3244;\n"
        "  mov.b64 p01, {u0, u1};\n"
        "  mov.b64 p23, {u2, u3};\n"
        "  mov.b64 pqs, {$3, $3};\n"
        "  mul.rn.f32x2 r01, p01, pqs;\n"
        "  mul.rn.f32x2 r23, p23, pqs;\n"
        "  mov.b64 {s0, s1}, r01;\n"
        "  mov.b64 {s2, s3}, r23;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, s1, s0;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, s3, s2;\n"
        "  mov.b32 $0, {lo, hi};\n"
        "}",
        "=r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _fp8x8_from_bf16x8_scaled(
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    qs: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Bit-exact unpack 8 bf16 -> fp32, scale via Blackwell mul.rn.f32x2, pack to (c0, c1) e4m3x8."""
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
            cutlass.Float32(qs).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 z, u0, u1, u2, u3;\n"
        "  .reg .b64 p01, p23, pqs, r01, r23;\n"
        "  .reg .f32 s0, s1, s2, s3;\n"
        "  .reg .b16 lo, hi;\n"
        "  mov.b32 z, 0;\n"
        "  mov.b64 pqs, {$6, $6};\n"
        "  prmt.b32 u0, $2, z, 0x1044;\n"
        "  prmt.b32 u1, $2, z, 0x3244;\n"
        "  prmt.b32 u2, $3, z, 0x1044;\n"
        "  prmt.b32 u3, $3, z, 0x3244;\n"
        "  mov.b64 p01, {u0, u1};\n"
        "  mov.b64 p23, {u2, u3};\n"
        "  mul.rn.f32x2 r01, p01, pqs;\n"
        "  mul.rn.f32x2 r23, p23, pqs;\n"
        "  mov.b64 {s0, s1}, r01;\n"
        "  mov.b64 {s2, s3}, r23;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, s1, s0;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, s3, s2;\n"
        "  mov.b32 $0, {lo, hi};\n"
        "  prmt.b32 u0, $4, z, 0x1044;\n"
        "  prmt.b32 u1, $4, z, 0x3244;\n"
        "  prmt.b32 u2, $5, z, 0x1044;\n"
        "  prmt.b32 u3, $5, z, 0x3244;\n"
        "  mov.b64 p01, {u0, u1};\n"
        "  mov.b64 p23, {u2, u3};\n"
        "  mul.rn.f32x2 r01, p01, pqs;\n"
        "  mul.rn.f32x2 r23, p23, pqs;\n"
        "  mov.b64 {s0, s1}, r01;\n"
        "  mov.b64 {s2, s3}, r23;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, s1, s0;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, s3, s2;\n"
        "  mov.b32 $1, {lo, hi};\n"
        "}",
        "=r,=r,r,r,r,r,f",
        has_side_effects=False,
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
def _fast_divmod_u32(
    n: cutlass.Int32,
    d: cutlass.Int32,
    mul_i32: cutlass.Int32,
    shift_lo: cutlass.Int32,
    shift_hi: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Zero-branch exact unsigned 32-bit divmod using host-precomputed Granlund-Montgomery params."""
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
def _shfl_bfly_f32_w8(
    val: cutlass.Float32,
    offset: cutlass.Int32,
    mask: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """Width-8 sub-warp butterfly shuffle for float32 (segMask=24, maxLane=31 -> 0x181f)."""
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
def _shfl_idx_u32_w8(
    val: cutlass.Uint32,
    src_lane: cutlass.Int32,
    mask: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Width-8 sub-warp indexed shuffle for uint32 (segMask=24, maxLane=31 -> 0x181f)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(mask).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 0x181f, $3;",
        "=r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@cute.jit
def _reduce_max_8lanes_w8(val: cutlass.Float32, group_mask: cutlass.Uint32) -> cutlass.Float32:
    """3-step width-8 butterfly max reduction across an 8-lane sub-warp."""
    v = fmax_f32(val, _shfl_bfly_f32_w8(val, cutlass.Int32(4), group_mask))
    v = fmax_f32(v, _shfl_bfly_f32_w8(v, cutlass.Int32(2), group_mask))
    v = fmax_f32(v, _shfl_bfly_f32_w8(v, cutlass.Int32(1), group_mask))
    return v


@cute.jit
def sm100_atom_word_index(m: cutlass.Int32, kp: cutlass.Int32, num_kp: cutlass.Int32) -> cutlass.Int64:
    """1-D int32 word offset in CUTLASS Sm1xxBlockScaledConfig<32> atom layout."""
    r = m & cutlass.Int32(127)
    blk = cutlass.Int64(m >> cutlass.Int32(7)) * cutlass.Int64(num_kp) + cutlass.Int64(kp)
    return blk * cutlass.Int64(128) + cutlass.Int64(((r & cutlass.Int32(31)) << cutlass.Int32(2)) + (r >> cutlass.Int32(5)))


@cute.jit
def _sm100_atom_word_index_u32(m: cutlass.Int32, kp: cutlass.Int32, num_kp: cutlass.Int32) -> cutlass.Uint32:
    """32-bit unsigned Sm1xxBlockScaledConfig<32> atom word index (valid for total_words < 2^31)."""
    mu = cutlass.Uint32(m)
    blk = (mu >> cutlass.Uint32(7)) * cutlass.Uint32(num_kp) + cutlass.Uint32(kp)
    in_blk = ((mu & cutlass.Uint32(31)) << cutlass.Uint32(2)) | ((mu >> cutlass.Uint32(5)) & cutlass.Uint32(3))
    return (blk << cutlass.Uint32(7)) | in_blk


@dsl_user_op
def _pack_4bytes_even_lanes_w8(sb0: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Int32:
    """Pack UE8M0 bytes from sub-warp lanes (0, 2, 4, 6) into little-endian int32 at sub-lane 0.

    Requires all 32 lanes of the warp to execute convergently (mask=0xffffffff).
    Eliminates variable sub-warp membermask BRA.DIV + 12x WARPSYNC.COLLECTIVE serialization.
    """
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(sb0).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 s2, p01, p23;\n"
        "  shfl.sync.bfly.b32 s2, $1, 2, 31, 0xffffffff;\n"
        "  prmt.b32 p01, $1, s2, 0x1140;\n"
        "  shfl.sync.bfly.b32 p23, p01, 4, 31, 0xffffffff;\n"
        "  prmt.b32 $0, p01, p23, 0x5410;\n"
        "}",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _fast_ue8m0_from_bf16_amax(amax: cutlass.Float32, *, loc=None, ip=None):
    """Provably bit-exact zero-division UE8M0 for BF16 amax >= 1e-10 (0/65280 diffs vs div.rn.f32).

    448.0 = 1.75 * 2^8 (mantissa 0x600000). For every finite BF16 amax >= 1e-10:
      b_ue = min((exp - 8) + (mant > 0x600000), 254), with exp==255 -> 254 (+Inf).
    Returns (quant_scale: Float32, e8m0_byte: Uint32).
    """
    ret_ty = llvm.StructType.get_literal([T.f32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [cutlass.Float32(amax).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 bits, exp_f, mant, inc, b_ue, inv_e, q_u;\n"
        "  .reg .pred p_gt, p_inf, p0, p254;\n"
        "  mov.b32 bits, $2;\n"
        "  shr.u32 exp_f, bits, 23;\n"
        "  and.b32 exp_f, exp_f, 255;\n"
        "  and.b32 mant, bits, 0x7fffff;\n"
        "  setp.gt.u32 p_gt, mant, 0x600000;\n"
        "  selp.u32 inc, 1, 0, p_gt;\n"
        "  sub.u32 b_ue, exp_f, 8;\n"
        "  add.u32 b_ue, b_ue, inc;\n"
        "  min.u32 b_ue, b_ue, 254;\n"
        "  setp.eq.u32 p_inf, exp_f, 255;\n"
        "  selp.u32 $1, 254, b_ue, p_inf;\n"
        "  sub.u32 inv_e, 254, $1;\n"
        "  shl.b32 q_u, inv_e, 23;\n"
        "  setp.eq.u32 p0, $1, 0;\n"
        "  setp.eq.u32 p254, $1, 254;\n"
        "  selp.u32 q_u, 0x3f800000, q_u, p0;\n"
        "  selp.u32 q_u, 0x00400000, q_u, p254;\n"
        "  mov.b32 $0, q_u;\n"
        "}",
        "=f,=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    qs = llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)
    bv = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    return cutlass.Float32(qs), cutlass.Uint32(bv)


@cute.jit
def _quantize16_packed_bf16_fast_ue8m0(
    a0: cutlass.Uint32, a1: cutlass.Uint32, a2: cutlass.Uint32, a3: cutlass.Uint32,
    b0: cutlass.Uint32, b1: cutlass.Uint32, b2: cutlass.Uint32, b3: cutlass.Uint32,
    group_mask: cutlass.Uint32,
):
    """Quantize 16 BF16 values kept packed in 8 u32 regs (half of a 1x32 MXFP8 block)."""
    ax = fmax_f32(_abs_max_bf16x8_f32(a0, a1, a2, a3), _abs_max_bf16x8_f32(b0, b1, b2, b3))
    ax = fmax_f32(ax, _shfl_bfly_f32_w8(ax, cutlass.Int32(1), group_mask))
    ax = fmax_f32(ax, u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))

    qs, sb0 = _fast_ue8m0_from_bf16_amax(ax)
    o0, o1 = _fp8x8_from_bf16x8_scaled(a0, a1, a2, a3, qs)
    o2, o3 = _fp8x8_from_bf16x8_scaled(b0, b1, b2, b3, qs)

    sb1 = _shfl_idx_u32_w8(sb0, cutlass.Int32(2), group_mask)
    sb2 = _shfl_idx_u32_w8(sb0, cutlass.Int32(4), group_mask)
    sb3 = _shfl_idx_u32_w8(sb0, cutlass.Int32(6), group_mask)
    packed_sf = cutlass.Int32(
        sb0 | (sb1 << cutlass.Uint32(8)) | (sb2 << cutlass.Uint32(16)) | (sb3 << cutlass.Uint32(24))
    )
    return o0, o1, o2, o3, packed_sf


@cute.jit
def _quantize16_packed_bf16_uniform_and_store(
    a0: cutlass.Uint32, a1: cutlass.Uint32, a2: cutlass.Uint32, a3: cutlass.Uint32,
    b0: cutlass.Uint32, b1: cutlass.Uint32, b2: cutlass.Uint32, b3: cutlass.Uint32,
    out_u32: cute.Tensor,
    word: cutlass.Int32,
    real_words: cutlass.Int32,
    total_words: cutlass.Int32,
    out_sf: cute.Tensor,
    sf_idx_u32: cutlass.Uint32,
    j: cutlass.Int32,
    fast_ue8m0: cutlass.Constexpr[bool],
):
    """Warp-convergent 16-BF16 MXFP8 quantize + 16B store (32 active lanes, 0xffffffff shuffles)."""
    ax = fmax_f32(_abs_max_bf16x8_f32(a0, a1, a2, a3), _abs_max_bf16x8_f32(b0, b1, b2, b3))
    ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(1)))
    ax = fmax_f32(ax, u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))

    qs = cutlass.Float32(0.0)
    sb0 = cutlass.Uint32(0)
    if cutlass.const_expr(fast_ue8m0):
        qs, sb0 = _fast_ue8m0_from_bf16_amax(ax)
    else:
        qs, sb0, _ = e8m0_from_amax(ax, cutlass.Int32(0))

    packed_sf = _pack_4bytes_even_lanes_w8(sb0)
    if word < real_words:
        o0, o1 = _fp8x8_from_bf16x8_scaled(a0, a1, a2, a3, qs)
        o2, o3 = _fp8x8_from_bf16x8_scaled(b0, b1, b2, b3, qs)
        out_u32_off = (cutlass.Int64(word) << cutlass.Int64(5)) + cutlass.Int64(j << cutlass.Int32(2))
        _stg_v4_u32(out_u32.iterator + out_u32_off, o0, o1, o2, o3)
        if j == cutlass.Int32(0):
            out_sf[cutlass.Int64(sf_idx_u32)] = packed_sf
    else:
        if j == cutlass.Int32(0) and word < total_words:
            out_sf[cutlass.Int64(sf_idx_u32)] = cutlass.Int32(0)
