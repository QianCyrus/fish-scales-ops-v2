"""SM100/SM103 (B200 / B300) CuTe-DSL quantization and scale-repack kernels.

All kernels are AOT-compiled to .o/.cubin with --enable-tvm-ffi and
use_tvm_ffi_env_stream=True (caller's active/captured CUDA stream).
Zero runtime compilation; bit-exact with fish-scales-ops 0.3.0:
  - SM100 1-D Sm1xxBlockScaledConfig<32> atom scale layout:
        sf_word_index(m, kp, num_kp) =
            ((m >> 7) * num_kp + kp) * 128 + (m & 31) * 4 + ((m & 127) >> 5)
    byte-identical to cuBLAS scaled_mm SWIZZLE_32_4_4.
  - Wide 16-byte vectorized LDG.NC.128 / STG.128 kernels for dense 1x128 FP32/UE8M0,
    1x128 packed atom, 1x32 MXFP8, SwiGLU+MXFP8, and grouped gather MXFP8
    (8 threads per 128-K block, packed BF16x2 amax + Blackwell mul.rn.f32x2
    keeping REG <= 64 for high SM occupancy, 32-bit Granlund-Montgomery
    fast_divmod_u32 with zero 64-bit div.s64, and runtime-gated PDL).
  - Narrow 8-byte aligned fallbacks for 8B-aligned views (test_misaligned_x.py).
"""
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from kernels.common.quant_math import (
    abs_max_bf16x4_f32,
    byte_perm,
    div_rn_f32,
    e8m0_from_amax,
    e8m0_from_amax_ue8m0,
    fabs_f32,
    float_as_u32,
    fmax_f32,
    fp8_from_float,
    fp8x4_from_floats,
    mul_rn_f32,
    pack_4bytes_from_lanes,
    reduce_max_8lanes,
    reduce_max_32lanes,
    shfl_bfly_f32,
    silu2_mul_bf16x2,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
    unpack_u64_to_u32_pair,
)
from kernels.common.sync import (
    pdl_launch_dependents_fence,
    pdl_prologue_gated,
    pdl_wait_fence,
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


# =============================================================================
# 1. quantize_1x32_fp32 (arbitrary K % 32 == 0, FP32 K-major scales)
# =============================================================================

@cute.kernel
def _quantize_1x32_fp32_kernel(
    x_u16: cute.Tensor,
    out_u8: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    k_blocks_u = cutlass.Uint32(K >> cutlass.Int32(5))
    total_u = cutlass.Uint32(m_pad) * k_blocks_u
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    while w_u < total_u:
        m_u = w_u // k_blocks_u
        kb = cutlass.Int32(w_u - m_u * k_blocks_u)
        m = cutlass.Int32(m_u)
        sf_idx = cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)
        if m >= M:
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = cutlass.Float32(0.0)
        else:
            elem_idx = (cutlass.Int64(w_u) << cutlass.Int64(5)) + cutlass.Int64(lane)
            h_u16 = x_u16[elem_idx]
            xv = u32_as_float(cutlass.Uint32(h_u16) << cutlass.Uint32(16))
            amax = fmax_f32(reduce_max_32lanes(fabs_f32(xv)), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
            qs, _, ds = e8m0_from_amax(amax, use_ue8m0)
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = ds
            out_u8[elem_idx] = fp8_from_float(mul_rn_f32(xv, qs))
        w_u = w_u + n_warps_u


@cute.jit
def quantize_1x32_fp32_sm100(
    x_u16: cute.Tensor,
    out_u8: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x32_fp32_kernel(x_u16, out_u8, out_sf, M, K, m_pad, use_ue8m0, pdl).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_fp32_kernel(x_u16, out_u8, out_sf, M, K, m_pad, use_ue8m0, pdl).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 2. quantize_1x32_packed_wide (16B LDG.NC.128 / STG.128, packed BF16x2, zero div)
# =============================================================================

@cute.kernel
def _quantize_1x32_packed_wide_kernel(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    kp_mul: cutlass.Int32,
    kp_slo: cutlass.Int32,
    kp_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    num_kp = K >> cutlass.Int32(7)
    if num_kp > cutlass.Int32(0):
        total_words = m_pad * num_kp
        loop_words = (total_words + cutlass.Int32(3)) & ~cutlass.Int32(3)
        real_words = M * num_kp
        word_stride = gdim << cutlass.Int32(5)
        word = (bidx << cutlass.Int32(5)) + (tidx >> cutlass.Int32(3))
        warp_word_base = word & ~cutlass.Int32(3)
        j = tidx & cutlass.Int32(7)

        if use_ue8m0 != cutlass.Int32(0):
            while warp_word_base < loop_words:
                if warp_word_base >= real_words:
                    if j == cutlass.Int32(0) and word < total_words:
                        m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
                        sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
                        out_sf[cutlass.Int64(sf_u32)] = cutlass.Int32(0)
                else:
                    a0 = cutlass.Uint32(0)
                    a1 = cutlass.Uint32(0)
                    a2 = cutlass.Uint32(0)
                    a3 = cutlass.Uint32(0)
                    b0 = cutlass.Uint32(0)
                    b1 = cutlass.Uint32(0)
                    b2 = cutlass.Uint32(0)
                    b3 = cutlass.Uint32(0)
                    if word < real_words:
                        in_u32_off = (cutlass.Int64(word) << cutlass.Int64(6)) + cutlass.Int64(j << cutlass.Int32(3))
                        a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                        b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))

                    # Overlap 32-bit fast-divmod + 32-bit atom index with the two LDG.128 loads in flight!
                    m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
                    sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
                    _quantize16_packed_bf16_uniform_and_store(
                        a0, a1, a2, a3, b0, b1, b2, b3,
                        out_u32, word, real_words, total_words, out_sf, sf_u32, j, True,
                    )
                word = word + word_stride
                warp_word_base = warp_word_base + word_stride
        else:
            while warp_word_base < loop_words:
                if warp_word_base >= real_words:
                    if j == cutlass.Int32(0) and word < total_words:
                        m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
                        sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
                        out_sf[cutlass.Int64(sf_u32)] = cutlass.Int32(0)
                else:
                    a0 = cutlass.Uint32(0)
                    a1 = cutlass.Uint32(0)
                    a2 = cutlass.Uint32(0)
                    a3 = cutlass.Uint32(0)
                    b0 = cutlass.Uint32(0)
                    b1 = cutlass.Uint32(0)
                    b2 = cutlass.Uint32(0)
                    b3 = cutlass.Uint32(0)
                    if word < real_words:
                        in_u32_off = (cutlass.Int64(word) << cutlass.Int64(6)) + cutlass.Int64(j << cutlass.Int32(3))
                        a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                        b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))

                    m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
                    sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
                    _quantize16_packed_bf16_uniform_and_store(
                        a0, a1, a2, a3, b0, b1, b2, b3,
                        out_u32, word, real_words, total_words, out_sf, sf_u32, j, False,
                    )
                word = word + word_stride
                warp_word_base = warp_word_base + word_stride


@cute.jit
def quantize_1x32_packed_wide_sm100(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    kp_mul: cutlass.Int32,
    kp_slo: cutlass.Int32,
    kp_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x32_packed_wide_kernel(
            x_u32, out_u32, out_sf, M, K, m_pad, use_ue8m0, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            min_blocks_per_mp=8,
            preferred_smem_carveout=0,
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_packed_wide_kernel(
            x_u32, out_u32, out_sf, M, K, m_pad, use_ue8m0, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            min_blocks_per_mp=8,
            preferred_smem_carveout=0,
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 3. quantize_1x32_packed_narrow (8B LDG.64 / STG.32 fallback, SM100 1-D atom)
# =============================================================================

@cute.kernel
def _quantize_1x32_packed_narrow_kernel(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = K >> cutlass.Int32(7)
    k_groups_u = cutlass.Uint32(num_kp // iters)
    k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
    total_u = cutlass.Uint32(m_pad) * k_groups_u
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    while w_u < total_u:
        m_u = w_u // k_groups_u
        kg = cutlass.Int32(w_u - m_u * k_groups_u)
        m = cutlass.Int32(m_u)
        kp_base = kg * iters

        if m >= M:
            if lane == cutlass.Int32(0):
                it = cutlass.Int32(0)
                while it < iters:
                    out_sf[sm100_atom_word_index(m, kp_base + it, num_kp)] = cutlass.Int32(0)
                    it = it + cutlass.Int32(1)
        else:
            row_base = cutlass.Int64(m) * k_i64
            it = cutlass.Int32(0)
            while it < iters:
                kp = kp_base + it
                idx = row_base + cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                lo32, hi32 = unpack_u64_to_u32_pair(x_i64[idx])
                my_ax = abs_max_bf16x4_f32(lo32, hi32)
                amax = fmax_f32(reduce_max_8lanes(my_ax), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                out_i32[idx] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[sm100_atom_word_index(m, kp, num_kp)] = packed_w
                it = it + cutlass.Int32(1)
        w_u = w_u + n_warps_u


@cute.jit
def quantize_1x32_packed_narrow_sm100(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x32_packed_narrow_kernel(x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, iters, pdl).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_packed_narrow_kernel(x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, iters, pdl).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 4. silu_chunk_mul_quantize_1x32_wide (non-persistent 4x LDG.NC.128 / 1x STG.128)
# =============================================================================

@dsl_user_op
def _silu_bf16x2(g_u32: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Bit-exact bf16x2 SiLU(g) = 0.5*g * tanh.approx(0.5*g) + 0.5*g (decoupled from up load)."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(g_u32).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 half2, xh, t;\n"
        "  mov.b32 half2, 0x3f003f00;\n"
        "  mul.rn.bf16x2 xh, $1, half2;\n"
        "  tanh.approx.bf16x2 t, xh;\n"
        "  fma.rn.bf16x2 $0, xh, t, xh;\n"
        "}",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _mul_bf16x2(a_u32: cutlass.Uint32, b_u32: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Bit-exact bf16x2 elementwise product (mul.rn.bf16x2)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(a_u32).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b_u32).ir_value(loc=loc, ip=ip),
        ],
        "mul.rn.bf16x2 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _decode_ue8m0(amax: cutlass.Float32, *, loc=None, ip=None):
    """Power-of-two quantization after max(amax, 1e-10), including +inf."""
    pair = llvm.StructType.get_literal([T.f32(), T.i32()])
    res = llvm.inline_asm(
        pair,
        [cutlass.Float32(amax).ir_value(loc=loc, ip=ip)],
        # 448 = 1.75 * 2^8. Adding 0x1fffff carries into the exponent iff
        # the mantissa exceeds 0x600000. A floored, finite amax always gives
        # a scale byte in [1,247]. +inf uses 254 and a subnormal reciprocal.
        "{\n"
        "  .reg .u32 x, b, r; .reg .pred finite;\n"
        "  mov.b32 x, $2;\n"
        "  setp.lt.u32 finite, x, 0x7f800000;\n"
        "  add.u32 b, x, 0x1fffff;\n"
        "  shr.u32 b, b, 23;\n"
        "  sub.u32 b, b, 8;\n"
        "  selp.u32 $1, b, 254, finite;\n"
        "  sub.u32 r, 254, b;\n"
        "  shl.b32 r, r, 23;\n"
        "  selp.b32 r, r, 0x00400000, finite;\n"
        "  mov.b32 $0, r;\n"
        "}",
        "=f,=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@cute.kernel
def _silu_chunk_mul_quantize_1x32_decode_kernel(
    gu: cute.Tensor,
    out: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    pdl: cutlass.Int32,
):
    """One 128-column block and eight rows per CTA, for the first column of an MX scale atom."""
    tid, _, _ = cute.arch.thread_idx()
    kp, tile, _ = cute.arch.block_idx()
    m = (tile << 3) + (tid >> 4)
    j = tid & 15
    # Each lane consumes eight consecutive BF16 pairs (gate, up). Keep address
    # arithmetic independent of the upstream GEMM, then wait before any loads.
    offset = cutlass.Int64(m) * cutlass.Int64(inter) + cutlass.Int64((kp << 6) + (j << 2))
    pdl_prologue_gated(pdl, tid, cutlass.Int32(1))

    g0, g1, g2, g3 = (cutlass.Uint32(0),) * 4
    u0, u1, u2, u3 = (cutlass.Uint32(0),) * 4
    if m < M:
        gu_u32 = cute.recast_ptr(gu.iterator, dtype=cutlass.Uint32)
        g0, g1, g2, g3 = _ldg_v4_u32(gu_u32 + offset)
        u0, u1, u2, u3 = _ldg_v4_u32(gu_u32 + offset + cutlass.Int64(inter >> 1))

    # The first CTA clears whole inactive rows while the two input loads are
    # outstanding. The other CTAs never touch any byte belonging to these rows.
    base = kp << 7
    if tile == 0 and (tid >> 2) >= M:
        out_sf[base + tid] = cutlass.Int32(0)

    # Both half-warps participate even when the final row is unpaired.
    if (m & ~1) < M:
        h0 = silu2_mul_bf16x2(g0, u0)
        h1 = silu2_mul_bf16x2(g1, u1)
        h2 = silu2_mul_bf16x2(g2, u2)
        h3 = silu2_mul_bf16x2(g3, u3)
        ax = _abs_max_bf16x8_f32(h0, h1, h2, h3)
        ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(1)))
        ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(2)))
        ax = fmax_f32(ax, u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
        qs, scale = _decode_ue8m0(ax)
        if m < M:
            lo, hi = _fp8x8_from_bf16x8_scaled(h0, h1, h2, h3, qs)
            dst = cute.make_tensor(
                cute.recast_ptr(out.iterator, dtype=cutlass.Uint64),
                cute.make_layout((cute.size(out) // 8,)),
            )
            dst[cutlass.Int64(m) * cutlass.Int64(inter >> 3) + cutlass.Int64((kp << 4) + j)] = (
                cutlass.Uint64(lo) | (cutlass.Uint64(hi) << cutlass.Uint64(32))
            )
            # A half-warp covers exactly one 16-byte row of the scale atom.
            # Map the four group leaders to the four live bytes, and siblings
            # to the three padding words. Each warp writes one complete sector.
            sf = cute.make_tensor(
                cute.recast_ptr(out_sf.iterator, dtype=cutlass.Uint8),
                cute.make_layout((cutlass.Int64(cute.size(out_sf)) * 4,)),
            )
            col = ((j & 3) << 2) + (j >> 2)
            v = scale if (j & 3) == 0 else cutlass.Uint32(0)
            sf[cutlass.Int64(base + (m << 2)) * 4 + col] = cutlass.Uint8(v)


@cute.jit
def silu_chunk_mul_quantize_1x32_decode_sm100(
    gu: cute.Tensor,
    out: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    grid = [inter >> 7, (M + 7) >> 3, 1]
    if pdl != cutlass.Int32(0):
        _silu_chunk_mul_quantize_1x32_decode_kernel(
            gu, out, out_sf, M, inter, pdl
        ).launch(grid=grid, block=[128, 1, 1], stream=stream, use_pdl=True)
    else:
        _silu_chunk_mul_quantize_1x32_decode_kernel(
            gu, out, out_sf, M, inter, pdl
        ).launch(grid=grid, block=[128, 1, 1], stream=stream, use_pdl=False)


@cute.kernel
def _silu_chunk_mul_quantize_1x32_wide_kernel(
    gu_u32: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    kp_mul: cutlass.Int32,
    kp_slo: cutlass.Int32,
    kp_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    num_kp = inter >> cutlass.Int32(7)
    if num_kp > cutlass.Int32(0):
        total_words = m_pad * num_kp
        real_words = M * num_kp
        full_real_words = real_words & ~cutlass.Int32(3)
        word = (bidx << cutlass.Int32(5)) + (tidx >> cutlass.Int32(3))
        warp_word_base = word & ~cutlass.Int32(3)
        j = tidx & cutlass.Int32(7)

        if warp_word_base < full_real_words:
            m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
            row_u32 = cutlass.Uint32(inter)
            col_u32 = (cutlass.Uint32(kp) << cutlass.Uint32(6)) | cutlass.Uint32(j << cutlass.Int32(3))
            in_u32_off = cutlass.Uint64(cutlass.Uint32(m)) * cutlass.Uint64(row_u32) + cutlass.Uint64(col_u32)
            gu_base = cutlass.Uint64(gu_u32.iterator.toint())
            gate_addr = gu_base + (in_u32_off << cutlass.Uint64(2))
            up_addr = gate_addr + (cutlass.Uint64(row_u32) << cutlass.Uint64(1))

            # Unpredicated 4x LDG.NC.128 in a single basic block with _silu_bf16x2(gate):
            # ptxas assigns separate dependency barriers to gate vs up so all 16 MUFU.TANH.BF16
            # execute while up is still in flight from HBM.
            g0, g1, g2, g3 = _ldg_v4_u32_addr(gate_addr)
            g4, g5, g6, g7 = _ldg_v4_u32_addr(gate_addr + cutlass.Uint64(16))
            u0, u1, u2, u3 = _ldg_v4_u32_addr(up_addr)
            u4, u5, u6, u7 = _ldg_v4_u32_addr(up_addr + cutlass.Uint64(16))

            sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
            out_base = cutlass.Uint64(out_u32.iterator.toint())
            out_addr = (
                out_base
                + (cutlass.Uint64(cutlass.Uint32(word)) << cutlass.Uint64(7))
                + cutlass.Uint64(cutlass.Uint32(j << cutlass.Int32(4)))
            )

            s0 = _silu_bf16x2(g0)
            s1 = _silu_bf16x2(g1)
            s2 = _silu_bf16x2(g2)
            s3 = _silu_bf16x2(g3)
            s4 = _silu_bf16x2(g4)
            s5 = _silu_bf16x2(g5)
            s6 = _silu_bf16x2(g6)
            s7 = _silu_bf16x2(g7)

            h0 = _mul_bf16x2(s0, u0)
            h1 = _mul_bf16x2(s1, u1)
            h2 = _mul_bf16x2(s2, u2)
            h3 = _mul_bf16x2(s3, u3)
            h4 = _mul_bf16x2(s4, u4)
            h5 = _mul_bf16x2(s5, u5)
            h6 = _mul_bf16x2(s6, u6)
            h7 = _mul_bf16x2(s7, u7)

            ax = fmax_f32(_abs_max_bf16x8_f32(h0, h1, h2, h3), _abs_max_bf16x8_f32(h4, h5, h6, h7))
            ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(1)))
            ax = fmax_f32(ax, u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))

            qs = cutlass.Float32(0.0)
            sb0 = cutlass.Uint32(0)
            if use_ue8m0 != cutlass.Int32(0):
                qs, sb0 = _fast_ue8m0_from_bf16_amax(ax)
            else:
                qs, sb0, _ = e8m0_from_amax(ax, cutlass.Int32(0))

            packed_sf = _pack_4bytes_even_lanes_w8(sb0)
            o0, o1 = _fp8x8_from_bf16x8_scaled(h0, h1, h2, h3, qs)
            o2, o3 = _fp8x8_from_bf16x8_scaled(h4, h5, h6, h7, qs)
            _stg_v4_u32_addr(out_addr, o0, o1, o2, o3)
            if j == cutlass.Int32(0):
                out_sf[cutlass.Int64(cutlass.Uint64(sf_u32))] = packed_sf
        elif warp_word_base < real_words:
            # Rare boundary warp when (M * num_kp) % 4 != 0 (at most 1 warp per grid).
            m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
            g0 = cutlass.Uint32(0)
            g1 = cutlass.Uint32(0)
            g2 = cutlass.Uint32(0)
            g3 = cutlass.Uint32(0)
            g4 = cutlass.Uint32(0)
            g5 = cutlass.Uint32(0)
            g6 = cutlass.Uint32(0)
            g7 = cutlass.Uint32(0)
            u0 = cutlass.Uint32(0)
            u1 = cutlass.Uint32(0)
            u2 = cutlass.Uint32(0)
            u3 = cutlass.Uint32(0)
            u4 = cutlass.Uint32(0)
            u5 = cutlass.Uint32(0)
            u6 = cutlass.Uint32(0)
            u7 = cutlass.Uint32(0)
            if word < real_words:
                row_u32 = cutlass.Uint32(inter)
                col_u32 = (cutlass.Uint32(kp) << cutlass.Uint32(6)) | cutlass.Uint32(j << cutlass.Int32(3))
                in_u32_off = cutlass.Uint64(cutlass.Uint32(m)) * cutlass.Uint64(row_u32) + cutlass.Uint64(col_u32)
                gu_base = cutlass.Uint64(gu_u32.iterator.toint())
                gate_addr = gu_base + (in_u32_off << cutlass.Uint64(2))
                up_addr = gate_addr + (cutlass.Uint64(row_u32) << cutlass.Uint64(1))
                g0, g1, g2, g3 = _ldg_v4_u32_addr(gate_addr)
                g4, g5, g6, g7 = _ldg_v4_u32_addr(gate_addr + cutlass.Uint64(16))
                u0, u1, u2, u3 = _ldg_v4_u32_addr(up_addr)
                u4, u5, u6, u7 = _ldg_v4_u32_addr(up_addr + cutlass.Uint64(16))

            sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
            h0 = silu2_mul_bf16x2(g0, u0)
            h1 = silu2_mul_bf16x2(g1, u1)
            h2 = silu2_mul_bf16x2(g2, u2)
            h3 = silu2_mul_bf16x2(g3, u3)
            h4 = silu2_mul_bf16x2(g4, u4)
            h5 = silu2_mul_bf16x2(g5, u5)
            h6 = silu2_mul_bf16x2(g6, u6)
            h7 = silu2_mul_bf16x2(g7, u7)
            if use_ue8m0 != cutlass.Int32(0):
                _quantize16_packed_bf16_uniform_and_store(
                    h0, h1, h2, h3, h4, h5, h6, h7,
                    out_u32, word, real_words, total_words, out_sf, sf_u32, j, True,
                )
            else:
                _quantize16_packed_bf16_uniform_and_store(
                    h0, h1, h2, h3, h4, h5, h6, h7,
                    out_u32, word, real_words, total_words, out_sf, sf_u32, j, False,
                )
        else:
            if j == cutlass.Int32(0) and word < total_words:
                m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
                sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
                out_sf[cutlass.Int64(cutlass.Uint64(sf_u32))] = cutlass.Int32(0)


@cute.jit
def silu_chunk_mul_quantize_1x32_wide_sm100(
    gu_u32: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    kp_mul: cutlass.Int32,
    kp_slo: cutlass.Int32,
    kp_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _silu_chunk_mul_quantize_1x32_wide_kernel(
            gu_u32, out_u32, out_sf, M, inter, m_pad, use_ue8m0, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            min_blocks_per_mp=6,
            preferred_smem_carveout=0,
            stream=stream,
            use_pdl=True,
        )
    else:
        _silu_chunk_mul_quantize_1x32_wide_kernel(
            gu_u32, out_u32, out_sf, M, inter, m_pad, use_ue8m0, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            min_blocks_per_mp=6,
            preferred_smem_carveout=0,
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 5. silu_chunk_mul_quantize_1x32_narrow (8B fallback, SM100 atom, PDL)
# =============================================================================

@cute.kernel
def _silu_chunk_mul_quantize_1x32_narrow_kernel(
    gu_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = inter >> cutlass.Int32(7)
    k_groups_u = cutlass.Uint32(num_kp // iters)
    inter_i64 = cutlass.Int64(inter >> cutlass.Int32(2))
    gu_stride_i64 = inter_i64 << cutlass.Int64(1)
    total_u = cutlass.Uint32(m_pad) * k_groups_u
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    while w_u < total_u:
        m_u = w_u // k_groups_u
        kg = cutlass.Int32(w_u - m_u * k_groups_u)
        m = cutlass.Int32(m_u)
        kp_base = kg * iters

        if m >= M:
            if lane == cutlass.Int32(0):
                it = cutlass.Int32(0)
                while it < iters:
                    out_sf[sm100_atom_word_index(m, kp_base + it, num_kp)] = cutlass.Int32(0)
                    it = it + cutlass.Int32(1)
        else:
            gu_row = cutlass.Int64(m) * gu_stride_i64
            out_row = cutlass.Int64(m) * inter_i64
            it = cutlass.Int32(0)
            while it < iters:
                kp = kp_base + it
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                g_lo, g_hi = unpack_u64_to_u32_pair(gu_i64[gu_row + col_i64])
                u_lo, u_hi = unpack_u64_to_u32_pair(gu_i64[gu_row + inter_i64 + col_i64])
                h_lo = silu2_mul_bf16x2(g_lo, u_lo)
                h_hi = silu2_mul_bf16x2(g_hi, u_hi)
                my_ax = abs_max_bf16x4_f32(h_lo, h_hi)
                amax = fmax_f32(reduce_max_8lanes(my_ax), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                out_i32[out_row + col_i64] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(h_lo, h_hi, qs))
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[sm100_atom_word_index(m, kp, num_kp)] = packed_w
                it = it + cutlass.Int32(1)
        w_u = w_u + n_warps_u


@cute.jit
def silu_chunk_mul_quantize_1x32_narrow_sm100(
    gu_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _silu_chunk_mul_quantize_1x32_narrow_kernel(
            gu_i64, out_i32, out_sf, M, inter, m_pad, use_ue8m0, iters, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _silu_chunk_mul_quantize_1x32_narrow_kernel(
            gu_i64, out_i32, out_sf, M, inter, m_pad, use_ue8m0, iters, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 6. quantize_1x128_lanes_sm100 & quantize_1x128_fp32_sm100 (BSFP8 1x128, FP32/UE8M0)
# =============================================================================

@cute.kernel
def _quantize_1x128_lanes_sm100_kernel(
    x_u32: cute.Tensor,       # [M * K // 2] uint32 (16B aligned)
    out_u32: cute.Tensor,     # [M * K // 4] uint32 (16B aligned)
    scales_f32: cute.Tensor,  # [k_groups * m_pad] float32 (K-major)
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    kg_mul: cutlass.Int32,
    kg_slo: cutlass.Int32,
    kg_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    k_groups = K >> cutlass.Int32(7)
    m_pad64 = cutlass.Int64(m_pad)
    real_groups = M * k_groups
    num_groups = (m_pad * k_groups) if zero_pad_rows != cutlass.Int32(0) else real_groups

    sub = tidx & cutlass.Int32(7)
    sub_in = cutlass.Int64(sub << cutlass.Int32(3))
    sub_out = cutlass.Int64(sub << cutlass.Int32(2))
    sub_mask = cutlass.Uint32(0xFF) << cutlass.Uint32(tidx & cutlass.Int32(24))
    floor_bits = (
        cutlass.Uint32(_FLOOR_BF16_BITS)
        if bf16_floor != cutlass.Int32(0)
        else cutlass.Uint32(_FLOOR_F32_BITS)
    )
    amax_floor = u32_as_float(floor_bits)

    stride = gdimx << cutlass.Int32(5)
    g = (bidx << cutlass.Int32(5)) + (tidx >> cutlass.Int32(3))

    if use_ue8m0 != cutlass.Int32(0):
        while g < num_groups:
            g64 = cutlass.Int64(g)
            u0 = cutlass.Uint32(0)
            u1 = cutlass.Uint32(0)
            u2 = cutlass.Uint32(0)
            u3 = cutlass.Uint32(0)
            v0 = cutlass.Uint32(0)
            v1 = cutlass.Uint32(0)
            v2 = cutlass.Uint32(0)
            v3 = cutlass.Uint32(0)
            if g < real_groups:
                in_u32_off = (g64 << cutlass.Int64(6)) + sub_in
                u0, u1, u2, u3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                v0, v1, v2, v3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))

            # Overlap 32-bit fast-divmod with the two LDG.128 loads in flight!
            m, kb = _fast_divmod_u32(g, k_groups, kg_mul, kg_slo, kg_shi)
            scale_index = cutlass.Int64(kb) * m_pad64 + cutlass.Int64(m)

            if g >= real_groups:
                if sub == cutlass.Int32(0):
                    scales_f32[scale_index] = cutlass.Float32(0.0)
            else:
                mx = fmax_f32(_abs_max_bf16x8_f32(u0, u1, u2, u3), _abs_max_bf16x8_f32(v0, v1, v2, v3))
                amax = fmax_f32(_reduce_max_8lanes_w8(mx, sub_mask), amax_floor)
                qs, _, ds = e8m0_from_amax_ue8m0(amax)
                o0, o1 = _fp8x8_from_bf16x8_scaled(u0, u1, u2, u3, qs)
                o2, o3 = _fp8x8_from_bf16x8_scaled(v0, v1, v2, v3, qs)
                out_u32_off = (g64 << cutlass.Int64(5)) + sub_out
                _stg_v4_u32(out_u32.iterator + out_u32_off, o0, o1, o2, o3)
                if sub == cutlass.Int32(0):
                    scales_f32[scale_index] = ds
            g = g + stride
    else:
        while g < num_groups:
            g64 = cutlass.Int64(g)
            u0 = cutlass.Uint32(0)
            u1 = cutlass.Uint32(0)
            u2 = cutlass.Uint32(0)
            u3 = cutlass.Uint32(0)
            v0 = cutlass.Uint32(0)
            v1 = cutlass.Uint32(0)
            v2 = cutlass.Uint32(0)
            v3 = cutlass.Uint32(0)
            if g < real_groups:
                in_u32_off = (g64 << cutlass.Int64(6)) + sub_in
                u0, u1, u2, u3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                v0, v1, v2, v3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))

            m, kb = _fast_divmod_u32(g, k_groups, kg_mul, kg_slo, kg_shi)
            scale_index = cutlass.Int64(kb) * m_pad64 + cutlass.Int64(m)

            if g >= real_groups:
                if sub == cutlass.Int32(0):
                    scales_f32[scale_index] = cutlass.Float32(0.0)
            else:
                mx = fmax_f32(_abs_max_bf16x8_f32(u0, u1, u2, u3), _abs_max_bf16x8_f32(v0, v1, v2, v3))
                amax = fmax_f32(_reduce_max_8lanes_w8(mx, sub_mask), amax_floor)
                qs = div_rn_f32(cutlass.Float32(448.0), amax)
                o0, o1 = _fp8x8_from_bf16x8_scaled(u0, u1, u2, u3, qs)
                o2, o3 = _fp8x8_from_bf16x8_scaled(v0, v1, v2, v3, qs)
                out_u32_off = (g64 << cutlass.Int64(5)) + sub_out
                _stg_v4_u32(out_u32.iterator + out_u32_off, o0, o1, o2, o3)
                if sub == cutlass.Int32(0):
                    scales_f32[scale_index] = div_rn_f32(cutlass.Float32(1.0), qs)
            g = g + stride


@cute.jit
def quantize_1x128_lanes_sm100(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    scales_f32: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    kg_mul: cutlass.Int32,
    kg_slo: cutlass.Int32,
    kg_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_lanes_sm100_kernel(
            x_u32, out_u32, scales_f32, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows,
            kg_mul, kg_slo, kg_shi, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x128_lanes_sm100_kernel(
            x_u32, out_u32, scales_f32, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows,
            kg_mul, kg_slo, kg_shi, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def _quantize_1x128_fp32_kernel(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    k_blocks_u = cutlass.Uint32(K >> cutlass.Int32(7))
    rows_to_run = m_pad if zero_pad_rows != cutlass.Int32(0) else M
    total_u = cutlass.Uint32(rows_to_run) * k_blocks_u
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    amax_floor = (
        u32_as_float(cutlass.Uint32(_FLOOR_BF16_BITS))
        if bf16_floor != cutlass.Int32(0)
        else u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
    )

    while w_u < total_u:
        m_u = w_u // k_blocks_u
        kb = cutlass.Int32(w_u - m_u * k_blocks_u)
        m = cutlass.Int32(m_u)
        sf_idx = cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)
        if m >= M:
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = cutlass.Float32(0.0)
        else:
            idx = (cutlass.Int64(w_u) << cutlass.Int64(5)) + cutlass.Int64(lane)
            lo32, hi32 = unpack_u64_to_u32_pair(x_i64[idx])
            my_ax = abs_max_bf16x4_f32(lo32, hi32)
            amax = fmax_f32(reduce_max_32lanes(my_ax), amax_floor)
            qs, _, ds = e8m0_from_amax(amax, use_ue8m0)
            out_i32[idx] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = ds
        w_u = w_u + n_warps_u


@cute.jit
def quantize_1x128_fp32_sm100(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_fp32_kernel(
            x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x128_fp32_kernel(
            x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 7. quantize_1x128_packed_sm100 (16B LDG.128/STG.128 + 8B fallback, SM100 atom)
# =============================================================================

@cute.kernel
def _quantize_1x128_packed_atom_kernel(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad128: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    kp_mul: cutlass.Int32,
    kp_slo: cutlass.Int32,
    kp_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    num_kp = K >> cutlass.Int32(7)
    if num_kp > cutlass.Int32(0):
        amax_floor = (
            u32_as_float(cutlass.Uint32(_FLOOR_BF16_BITS))
            if bf16_floor != cutlass.Int32(0)
            else u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
        )
        x_base = cutlass.Uint64(x_i64.iterator.toint())
        out_base = cutlass.Uint64(out_i32.iterator.toint())
        align_bad = (x_base & cutlass.Uint64(15)) | (out_base & cutlass.Uint64(15))

        if align_bad == cutlass.Uint64(0):
            # Fast 16B LDG.NC.128 / STG.128 path (8 lanes per 1x128 block = 32 blocks/CTA)
            total_groups = m_pad128 * num_kp
            real_groups = M * num_kp
            sub = tidx & cutlass.Int32(7)
            sub_in_bytes = cutlass.Uint64(sub << cutlass.Int32(5))
            sub_out_bytes = cutlass.Uint64(sub << cutlass.Int32(4))
            sub_mask = cutlass.Uint32(0xFF) << cutlass.Uint32(tidx & cutlass.Int32(24))
            stride = gdim << cutlass.Int32(5)
            g = (bidx << cutlass.Int32(5)) + (tidx >> cutlass.Int32(3))

            if use_ue8m0 != cutlass.Int32(0):
                while g < total_groups:
                    gu64 = cutlass.Uint64(g)
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    v0 = cutlass.Uint32(0)
                    v1 = cutlass.Uint32(0)
                    v2 = cutlass.Uint32(0)
                    v3 = cutlass.Uint32(0)
                    if g < real_groups:
                        in_addr = x_base + (gu64 << cutlass.Uint64(8)) + sub_in_bytes
                        u0, u1, u2, u3 = _ldg_v4_u32_addr(in_addr)
                        v0, v1, v2, v3 = _ldg_v4_u32_addr(in_addr + cutlass.Uint64(16))

                    m, kb = _fast_divmod_u32(g, num_kp, kp_mul, kp_slo, kp_shi)
                    sf_idx = sm100_atom_word_index(m, kb, num_kp)
                    if g >= real_groups:
                        if sub == cutlass.Int32(0):
                            out_sf[sf_idx] = cutlass.Int32(0)
                    else:
                        mx = fmax_f32(_abs_max_bf16x8_f32(u0, u1, u2, u3), _abs_max_bf16x8_f32(v0, v1, v2, v3))
                        amax = fmax_f32(_reduce_max_8lanes_w8(mx, sub_mask), amax_floor)
                        qs, byte_v, _ = e8m0_from_amax_ue8m0(amax)
                        o0, o1 = _fp8x8_from_bf16x8_scaled(u0, u1, u2, u3, qs)
                        o2, o3 = _fp8x8_from_bf16x8_scaled(v0, v1, v2, v3, qs)
                        out_addr = out_base + (gu64 << cutlass.Uint64(7)) + sub_out_bytes
                        _stg_v4_u32_addr(out_addr, o0, o1, o2, o3)
                        if sub == cutlass.Int32(0):
                            out_sf[sf_idx] = cutlass.Int32(byte_v * cutlass.Uint32(0x01010101))
                    g = g + stride
            else:
                while g < total_groups:
                    gu64 = cutlass.Uint64(g)
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    v0 = cutlass.Uint32(0)
                    v1 = cutlass.Uint32(0)
                    v2 = cutlass.Uint32(0)
                    v3 = cutlass.Uint32(0)
                    if g < real_groups:
                        in_addr = x_base + (gu64 << cutlass.Uint64(8)) + sub_in_bytes
                        u0, u1, u2, u3 = _ldg_v4_u32_addr(in_addr)
                        v0, v1, v2, v3 = _ldg_v4_u32_addr(in_addr + cutlass.Uint64(16))

                    m, kb = _fast_divmod_u32(g, num_kp, kp_mul, kp_slo, kp_shi)
                    sf_idx = sm100_atom_word_index(m, kb, num_kp)
                    if g >= real_groups:
                        if sub == cutlass.Int32(0):
                            out_sf[sf_idx] = cutlass.Int32(0)
                    else:
                        mx = fmax_f32(_abs_max_bf16x8_f32(u0, u1, u2, u3), _abs_max_bf16x8_f32(v0, v1, v2, v3))
                        amax = fmax_f32(_reduce_max_8lanes_w8(mx, sub_mask), amax_floor)
                        qs, byte_v, _ = e8m0_from_amax(amax, cutlass.Int32(0))
                        o0, o1 = _fp8x8_from_bf16x8_scaled(u0, u1, u2, u3, qs)
                        o2, o3 = _fp8x8_from_bf16x8_scaled(v0, v1, v2, v3, qs)
                        out_addr = out_base + (gu64 << cutlass.Uint64(7)) + sub_out_bytes
                        _stg_v4_u32_addr(out_addr, o0, o1, o2, o3)
                        if sub == cutlass.Int32(0):
                            out_sf[sf_idx] = cutlass.Int32(byte_v * cutlass.Uint32(0x01010101))
                    g = g + stride
        else:
            # 8B-aligned fallback (32 lanes per 1x128 block = 8 blocks/CTA)
            lane = tidx & cutlass.Int32(31)
            total_warps = m_pad128 * num_kp
            real_warps = M * num_kp
            n_warps = gdim * cutlass.Int32(_WARPS)
            w = bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5))

            while w < total_warps:
                m, kb = _fast_divmod_u32(w, num_kp, kp_mul, kp_slo, kp_shi)
                sf_idx = sm100_atom_word_index(m, kb, num_kp)
                if w >= real_warps:
                    if lane == cutlass.Int32(0):
                        out_sf[sf_idx] = cutlass.Int32(0)
                else:
                    idx = (cutlass.Int64(w) << cutlass.Int64(5)) + cutlass.Int64(lane)
                    lo32, hi32 = _ldg_v2_u32_addr(x_base + (cutlass.Uint64(idx) << cutlass.Uint64(3)))
                    my_ax = abs_max_bf16x4_f32(lo32, hi32)
                    amax = fmax_f32(reduce_max_32lanes(my_ax), amax_floor)
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    out_i32[idx] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                    if lane == cutlass.Int32(0):
                        out_sf[sf_idx] = cutlass.Int32(byte_v * cutlass.Uint32(0x01010101))
                w = w + n_warps


@cute.jit
def quantize_1x128_packed_sm100(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad128: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    kp_mul: cutlass.Int32,
    kp_slo: cutlass.Int32,
    kp_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_packed_atom_kernel(
            x_i64, out_i32, out_sf, M, K, m_pad128, use_ue8m0, bf16_floor, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x128_packed_atom_kernel(
            x_i64, out_i32, out_sf, M, K, m_pad128, use_ue8m0, bf16_floor, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 8. quantize_128x128 (arbitrary N, K; 1 CTA = 128 threads per 128x128 block)
# =============================================================================

@cute.kernel
def _quantize_128x128_kernel(
    w_u16: cute.Tensor,
    out_u8: cute.Tensor,
    out_sf: cute.Tensor,
    N: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    n_blocks = (N + cutlass.Int32(127)) >> cutlass.Int32(7)
    k_blocks = (K + cutlass.Int32(127)) >> cutlass.Int32(7)
    total_tiles = n_blocks * k_blocks
    bf16_floor = u32_as_float(cutlass.Uint32(_FLOOR_BF16_BITS))

    tile = bidx
    while tile < total_tiles:
        nb = tile // k_blocks
        kb = tile - nb * k_blocks
        r0 = nb << cutlass.Int32(7)
        c0 = kb << cutlass.Int32(7)

        my_max = cutlass.Float32(0.0)
        ri = warp_id
        while ri < cutlass.Int32(128):
            r = r0 + ri
            if r < N:
                row_off = cutlass.Int64(r) * cutlass.Int64(K)
                for j in cutlass.range_constexpr(4):
                    c = c0 + (cutlass.Int32(j) << cutlass.Int32(5)) + lane
                    if c < K:
                        hv = w_u16[row_off + cutlass.Int64(c)]
                        fv = u32_as_float(cutlass.Uint32(hv) << cutlass.Uint32(16))
                        my_max = fmax_f32(my_max, fabs_f32(fv))
            ri = ri + cutlass.Int32(4)

        w_max = reduce_max_32lanes(my_max)
        if lane == cutlass.Int32(0):
            s_buf[warp_id] = w_max
        cute.arch.barrier()

        if tidx == cutlass.Int32(0):
            bmax = fmax_f32(fmax_f32(s_buf[0], s_buf[1]), fmax_f32(s_buf[2], s_buf[3]))
            bmax = fmax_f32(bmax, bf16_floor)
            qs, _, ds = e8m0_from_amax(bmax, use_ue8m0)
            out_sf[cutlass.Int64(nb) * cutlass.Int64(k_blocks) + cutlass.Int64(kb)] = ds
            s_buf[0] = qs
        cute.arch.barrier()

        qs = s_buf[0]
        ri = warp_id
        while ri < cutlass.Int32(128):
            r = r0 + ri
            if r < N:
                row_off = cutlass.Int64(r) * cutlass.Int64(K)
                for j in cutlass.range_constexpr(4):
                    c = c0 + (cutlass.Int32(j) << cutlass.Int32(5)) + lane
                    if c < K:
                        hv = w_u16[row_off + cutlass.Int64(c)]
                        fv = u32_as_float(cutlass.Uint32(hv) << cutlass.Uint32(16))
                        out_u8[row_off + cutlass.Int64(c)] = fp8_from_float(mul_rn_f32(fv, qs))
            ri = ri + cutlass.Int32(4)
        cute.arch.barrier()
        tile = tile + gdim


@cute.jit
def quantize_128x128_sm100(
    w_u16: cute.Tensor,
    out_u8: cute.Tensor,
    out_sf: cute.Tensor,
    N: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    grid_x: cutlass.Int32,
    stream: cuda.CUstream,
):
    _quantize_128x128_kernel(w_u16, out_u8, out_sf, N, K, use_ue8m0).launch(
        grid=[grid_x, 1, 1],
        block=[128, 1, 1],
        stream=stream,
    )


# =============================================================================
# 9. Scale Repacks (SM100 128x4 MXFP8 atom + 1x128 & 128x128 FP8 atom)
# =============================================================================

_REPACK_ATOM_THREADS = 128  # 4 warps/CTA -> 4 atoms/CTA; 16 CTAs/SM = 64 warps/SM (100% occ, 50% CTA slots for PDL)
_REPACK_ATOM_WARPS = _REPACK_ATOM_THREADS // 32


@cute.kernel
def _repack_ue8m0_atom128x4_kernel(
    dst: cute.Tensor,
    src: cute.Tensor,
    m_in: cutlass.Int32,
    m_blocks: cutlass.Int32,
    k_blocks_in: cutlass.Int32,
    k_blocks_out: cutlass.Int32,
    mb_mul: cutlass.Int32,
    mb_slo: cutlass.Int32,
    mb_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    """Single-pass warp-per-atom MXFP8 scale repack into SM100 128x4 (SWIZZLE_32_4_4) layout.

    Each warp (32 lanes, lane = r32 in [0..31]) owns one 128x4 atom tile (m_blk, kp):
      - Reads 16 coalesced 128B warp segments from K-major src[kb * m_in + m] via LDG.E.NC.
      - Packs 4 consecutive K/32 IEEE-754 exponents into little-endian u32 via add+prmt.
      - Zero-pads any out-of-bounds m >= m_in or kb >= k_blocks_in slots in-kernel.
      - Writes 512 contiguous bytes (16 full 32B sectors) in a single STG.E.CS.128.
      - Zero SMEM, zero shuffles, zero IDIV (Granlund-Montgomery fast_divmod_u32), safe late PDL.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    if pdl != cutlass.Int32(0):
        pdl_wait_fence()

    if m_blocks > cutlass.Int32(0) and k_blocks_out > cutlass.Int32(0):
        lane = tidx & cutlass.Int32(31)
        warp = tidx >> cutlass.Int32(5)
        total_atoms_u = cutlass.Uint32(m_blocks) * cutlass.Uint32(k_blocks_out)
        stride_u = cutlass.Uint32(gdim * cutlass.Int32(_REPACK_ATOM_WARPS))
        atom_u = cutlass.Uint32(bidx * cutlass.Int32(_REPACK_ATOM_WARPS) + warp)

        src_base = cutlass.Uint64(src.iterator.toint())
        dst_base = cutlass.Uint64(dst.iterator.toint())
        m_in_64 = cutlass.Uint64(m_in)
        m_in_bytes = m_in_64 << cutlass.Uint64(2)
        k_out_64 = cutlass.Uint64(k_blocks_out)
        lane_16b = cutlass.Uint64(lane) << cutlass.Uint64(4)
        lane_64 = cutlass.Uint64(lane)

        while atom_u < total_atoms_u:
            # m_blk fastest -> adjacent warps stream contiguously across K-major src (80% of traffic).
            kp, m_blk = _fast_divmod_u32(
                cutlass.Int32(atom_u), m_blocks, mb_mul, mb_slo, mb_shi
            )
            m_base = m_blk << cutlass.Int32(7)
            kb_base = kp << cutlass.Int32(2)

            p0 = src_base + (
                (cutlass.Uint64(kb_base) * m_in_64 + cutlass.Uint64(m_base) + lane_64)
                << cutlass.Uint64(2)
            )
            p1 = p0 + m_in_bytes
            p2 = p1 + m_in_bytes
            p3 = p2 + m_in_bytes

            w0 = cutlass.Uint32(0)
            w1 = cutlass.Uint32(0)
            w2 = cutlass.Uint32(0)
            w3 = cutlass.Uint32(0)

            if (m_base + cutlass.Int32(128) <= m_in) and (kb_base + cutlass.Int32(4) <= k_blocks_in):
                # Interior fast path (warp-uniform): issue all 16 coalesced 128B loads for max MLP.
                a0 = _ldg_nc_u32_off(p0, 0)
                b0 = _ldg_nc_u32_off(p0, 128)
                c0 = _ldg_nc_u32_off(p0, 256)
                d0 = _ldg_nc_u32_off(p0, 384)

                a1 = _ldg_nc_u32_off(p1, 0)
                b1 = _ldg_nc_u32_off(p1, 128)
                c1 = _ldg_nc_u32_off(p1, 256)
                d1 = _ldg_nc_u32_off(p1, 384)

                a2 = _ldg_nc_u32_off(p2, 0)
                b2 = _ldg_nc_u32_off(p2, 128)
                c2 = _ldg_nc_u32_off(p2, 256)
                d2 = _ldg_nc_u32_off(p2, 384)

                a3 = _ldg_nc_u32_off(p3, 0)
                b3 = _ldg_nc_u32_off(p3, 128)
                c3 = _ldg_nc_u32_off(p3, 256)
                d3 = _ldg_nc_u32_off(p3, 384)

                w0 = _pack_4exp_u32(a0, a1, a2, a3)
                w1 = _pack_4exp_u32(b0, b1, b2, b3)
                w2 = _pack_4exp_u32(c0, c1, c2, c3)
                w3 = _pack_4exp_u32(d0, d1, d2, d3)
            else:
                # Boundary atom path: strictly guard every read and zero-pad OOB M/K_sf slots.
                k0_ok = kb_base < k_blocks_in
                k1_ok = (kb_base + cutlass.Int32(1)) < k_blocks_in
                k2_ok = (kb_base + cutlass.Int32(2)) < k_blocks_in
                k3_ok = (kb_base + cutlass.Int32(3)) < k_blocks_in
                m0 = m_base + lane

                if m0 < m_in:
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    if k0_ok:
                        u0 = _ldg_nc_u32_off(p0, 0)
                    if k1_ok:
                        u1 = _ldg_nc_u32_off(p1, 0)
                    if k2_ok:
                        u2 = _ldg_nc_u32_off(p2, 0)
                    if k3_ok:
                        u3 = _ldg_nc_u32_off(p3, 0)
                    w0 = _pack_4exp_u32(u0, u1, u2, u3)

                if (m0 + cutlass.Int32(32)) < m_in:
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    if k0_ok:
                        u0 = _ldg_nc_u32_off(p0, 128)
                    if k1_ok:
                        u1 = _ldg_nc_u32_off(p1, 128)
                    if k2_ok:
                        u2 = _ldg_nc_u32_off(p2, 128)
                    if k3_ok:
                        u3 = _ldg_nc_u32_off(p3, 128)
                    w1 = _pack_4exp_u32(u0, u1, u2, u3)

                if (m0 + cutlass.Int32(64)) < m_in:
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    if k0_ok:
                        u0 = _ldg_nc_u32_off(p0, 256)
                    if k1_ok:
                        u1 = _ldg_nc_u32_off(p1, 256)
                    if k2_ok:
                        u2 = _ldg_nc_u32_off(p2, 256)
                    if k3_ok:
                        u3 = _ldg_nc_u32_off(p3, 256)
                    w2 = _pack_4exp_u32(u0, u1, u2, u3)

                if (m0 + cutlass.Int32(96)) < m_in:
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    if k0_ok:
                        u0 = _ldg_nc_u32_off(p0, 384)
                    if k1_ok:
                        u1 = _ldg_nc_u32_off(p1, 384)
                    if k2_ok:
                        u2 = _ldg_nc_u32_off(p2, 384)
                    if k3_ok:
                        u3 = _ldg_nc_u32_off(p3, 384)
                    w3 = _pack_4exp_u32(u0, u1, u2, u3)

            dst_atom = cutlass.Uint64(m_blk) * k_out_64 + cutlass.Uint64(kp)
            dst_addr = dst_base + (dst_atom << cutlass.Uint64(9)) + lane_16b
            _stg_cs_v4_u32_addr(dst_addr, w0, w1, w2, w3)

            atom_u = atom_u + stride_u

    if pdl != cutlass.Int32(0):
        cute.arch.barrier()
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


@cute.jit
def repack_ue8m0_atom128x4_sm100(
    dst: cute.Tensor,
    src: cute.Tensor,
    m_in: cutlass.Int32,
    m_blocks: cutlass.Int32,
    k_blocks_in: cutlass.Int32,
    k_blocks_out: cutlass.Int32,
    mb_mul: cutlass.Int32,
    mb_slo: cutlass.Int32,
    mb_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _repack_ue8m0_atom128x4_kernel(
            dst, src, m_in, m_blocks, k_blocks_in, k_blocks_out,
            mb_mul, mb_slo, mb_shi, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_REPACK_ATOM_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _repack_ue8m0_atom128x4_kernel(
            dst, src, m_in, m_blocks, k_blocks_in, k_blocks_out,
            mb_mul, mb_slo, mb_shi, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_REPACK_ATOM_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def _repack_ue8m0_1x128_atom_kernel(
    dst: cute.Tensor,
    src: cute.Tensor,
    M: cutlass.Int32,
    m_pad4: cutlass.Int32,
    m_pad128: cutlass.Int32,
    k_blocks: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    m_pad128_u = cutlass.Uint32(m_pad128)
    total_u = m_pad128_u * cutlass.Uint32(k_blocks)
    stride_u = cutlass.Uint32(gdim * cutlass.Int32(_THREADS))
    idx_u = cutlass.Uint32(bidx * cutlass.Int32(_THREADS) + tidx)

    while idx_u < total_u:
        kb_u = idx_u // m_pad128_u
        m = cutlass.Int32(idx_u - kb_u * m_pad128_u)
        kb = cutlass.Int32(kb_u)
        word = cutlass.Uint32(0)
        if m < M:
            fb = float_as_u32(src[cutlass.Int64(kb) * cutlass.Int64(m_pad4) + cutlass.Int64(m)])
            word = ((fb >> cutlass.Uint32(23)) & cutlass.Uint32(0xFF)) * cutlass.Uint32(0x01010101)
        dst[sm100_atom_word_index(m, kb, k_blocks)] = cutlass.Int32(word)
        idx_u = idx_u + stride_u


@cute.jit
def repack_ue8m0_1x128_atom_sm100(
    dst: cute.Tensor,
    src: cute.Tensor,
    M: cutlass.Int32,
    m_pad4: cutlass.Int32,
    m_pad128: cutlass.Int32,
    k_blocks: cutlass.Int32,
    grid_x: cutlass.Int32,
    stream: cuda.CUstream,
):
    _repack_ue8m0_1x128_atom_kernel(dst, src, M, m_pad4, m_pad128, k_blocks).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
    )


@cute.kernel
def _repack_ue8m0_128x128_atom_kernel(
    dst: cute.Tensor,
    src: cute.Tensor,
    N: cutlass.Int32,
    n_blocks: cutlass.Int32,
    n_pad128: cutlass.Int32,
    k_blocks: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    n_pad128_u = cutlass.Uint32(n_pad128)
    total_u = n_pad128_u * cutlass.Uint32(k_blocks)
    stride_u = cutlass.Uint32(gdim * cutlass.Int32(_THREADS))
    idx_u = cutlass.Uint32(bidx * cutlass.Int32(_THREADS) + tidx)

    while idx_u < total_u:
        kb_u = idx_u // n_pad128_u
        n = cutlass.Int32(idx_u - kb_u * n_pad128_u)
        kb = cutlass.Int32(kb_u)
        word = cutlass.Uint32(0)
        nb = n >> cutlass.Int32(7)
        if n < N and nb < n_blocks:
            fb = float_as_u32(src[cutlass.Int64(nb) * cutlass.Int64(k_blocks) + cutlass.Int64(kb)])
            word = ((fb >> cutlass.Uint32(23)) & cutlass.Uint32(0xFF)) * cutlass.Uint32(0x01010101)
        dst[sm100_atom_word_index(n, kb, k_blocks)] = cutlass.Int32(word)
        idx_u = idx_u + stride_u


@cute.jit
def repack_ue8m0_128x128_atom_sm100(
    dst: cute.Tensor,
    src: cute.Tensor,
    N: cutlass.Int32,
    n_blocks: cutlass.Int32,
    n_pad128: cutlass.Int32,
    k_blocks: cutlass.Int32,
    grid_x: cutlass.Int32,
    stream: cuda.CUstream,
):
    _repack_ue8m0_128x128_atom_kernel(dst, src, N, n_blocks, n_pad128, k_blocks).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
    )


# =============================================================================
# 10. quantize_1x32_grouped_gather_sm100 (MoE masked + compact, SM100 atom slab)
# =============================================================================

@cute.kernel
def _quantize_1x32_grouped_gather_sm100_kernel(
    x_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    mBlk0: Optional[cute.Tensor],
    mMaskedM: Optional[cute.Tensor],
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    se_expert0: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    if cutlass.const_expr(enable_se):
        se_b0 = mBlk0[se_expert0]
        se_n_live = mMaskedM[se_expert0]
        se_nb = (se_n_live + cutlass.Int32(127)) >> cutlass.Int32(7)

    lane = tidx & cutlass.Int32(31)
    num_kp = K >> cutlass.Int32(7)
    k_groups_u = cutlass.Uint32(num_kp // iters)
    k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
    m_cap_pad128 = ((m_cap + cutlass.Int32(127)) >> cutlass.Int32(7)) << cutlass.Int32(7)
    slab_words = cutlass.Int64(m_cap_pad128) * cutlass.Int64(num_kp)
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    if scatter_mode != cutlass.Int32(0):
        total_u = cutlass.Uint32(num_tokens) * k_groups_u
        while w_u < total_u:
            src_u = w_u // k_groups_u
            kg = cutlass.Int32(w_u - src_u * k_groups_u)
            src = cutlass.Int32(src_u)
            pair_base = cutlass.Int64(src) * cutlass.Int64(topk)
            all_neg = cutlass.Int32(-1)
            t_chk = cutlass.Int32(0)
            while t_chk < topk:
                all_neg = all_neg & slot_of_flat[pair_base + cutlass.Int64(t_chk)]
                t_chk = t_chk + cutlass.Int32(1)

            if cutlass.const_expr(enable_se):
                has_se_tok = src < se_n_live
                should_run = (all_neg >= cutlass.Int32(0)) or has_se_tok
            else:
                should_run = all_neg >= cutlass.Int32(0)

            if should_run:
                kp_base = kg * iters
                src_row = cutlass.Int64(src) * k_i64
                it = cutlass.Int32(0)
                while it < iters:
                    kp = kp_base + it
                    col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                    lo32, hi32 = unpack_u64_to_u32_pair(x_i64[src_row + col_i64])
                    my_ax = abs_max_bf16x4_f32(lo32, hi32)
                    amax = fmax_f32(reduce_max_8lanes(my_ax), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    fp_word = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                    packed_w = pack_4bytes_from_lanes(byte_v)

                    t = cutlass.Int32(0)
                    while t < topk:
                        slot = slot_of_flat[pair_base + cutlass.Int64(t)]
                        if slot >= cutlass.Int32(0):
                            out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = fp_word
                            if lane == cutlass.Int32(0):
                                if cutlass.const_expr(enable_se):
                                    out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_w
                                else:
                                    g = slot // m_cap
                                    m_in = slot - g * m_cap
                                    sf_idx = cutlass.Int64(g) * slab_words + sm100_atom_word_index(m_in, kp, num_kp)
                                    out_sf[sf_idx] = packed_w
                        t = t + cutlass.Int32(1)
                    if cutlass.const_expr(enable_se):
                        if has_se_tok:
                            s_idx = cutlass.Int32(0)
                            while s_idx < num_se:
                                s_se = ((se_b0 + s_idx * se_nb) << cutlass.Int32(7)) + src
                                out_i32[cutlass.Int64(s_se) * k_i64 + col_i64] = fp_word
                                if lane == cutlass.Int32(0):
                                    out_sf[sm100_atom_word_index(s_se, kp, num_kp)] = packed_w
                                s_idx = s_idx + cutlass.Int32(1)
                    it = it + cutlass.Int32(1)
            w_u = w_u + n_warps_u
    else:
        total_u = cutlass.Uint32(n_pairs) * k_groups_u
        topk_u = cutlass.Uint32(topk)
        while w_u < total_u:
            pair_u = w_u // k_groups_u
            kg = cutlass.Int32(w_u - pair_u * k_groups_u)
            slot = slot_of_flat[cutlass.Int64(pair_u)]
            if cutlass.const_expr(enable_se):
                src_u = pair_u // topk_u
                src = cutlass.Int32(src_u)
                do_se = (pair_u == src_u * topk_u) and (src < se_n_live)
                if (slot >= cutlass.Int32(0)) or do_se:
                    kp_base = kg * iters
                    src_row = cutlass.Int64(src) * k_i64
                    it = cutlass.Int32(0)
                    while it < iters:
                        kp = kp_base + it
                        col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                        lo32, hi32 = unpack_u64_to_u32_pair(x_i64[src_row + col_i64])
                        my_ax = abs_max_bf16x4_f32(lo32, hi32)
                        amax = fmax_f32(reduce_max_8lanes(my_ax), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                        qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                        fp_word = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                        packed_w = pack_4bytes_from_lanes(byte_v)
                        if slot >= cutlass.Int32(0):
                            out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = fp_word
                            if lane == cutlass.Int32(0):
                                out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_w
                        if do_se:
                            s_idx = cutlass.Int32(0)
                            while s_idx < num_se:
                                s_se = ((se_b0 + s_idx * se_nb) << cutlass.Int32(7)) + src
                                out_i32[cutlass.Int64(s_se) * k_i64 + col_i64] = fp_word
                                if lane == cutlass.Int32(0):
                                    out_sf[sm100_atom_word_index(s_se, kp, num_kp)] = packed_w
                                s_idx = s_idx + cutlass.Int32(1)
                        it = it + cutlass.Int32(1)
            else:
                if slot >= cutlass.Int32(0):
                    src = cutlass.Int32(pair_u // topk_u)
                    g = slot // m_cap
                    m_in = slot - g * m_cap
                    kp_base = kg * iters
                    src_row = cutlass.Int64(src) * k_i64
                    dst_row = cutlass.Int64(slot) * k_i64
                    g_sf_base = cutlass.Int64(g) * slab_words

                    it = cutlass.Int32(0)
                    while it < iters:
                        kp = kp_base + it
                        col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                        lo32, hi32 = unpack_u64_to_u32_pair(x_i64[src_row + col_i64])
                        my_ax = abs_max_bf16x4_f32(lo32, hi32)
                        amax = fmax_f32(reduce_max_8lanes(my_ax), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                        qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                        out_i32[dst_row + col_i64] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                        packed_w = pack_4bytes_from_lanes(byte_v)
                        if lane == cutlass.Int32(0):
                            out_sf[g_sf_base + sm100_atom_word_index(m_in, kp, num_kp)] = packed_w
                        it = it + cutlass.Int32(1)
            w_u = w_u + n_warps_u


@cute.jit
def _scatter_slot_wide_store(
    slot: cutlass.Int32,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    o0: cutlass.Uint32,
    o1: cutlass.Uint32,
    o2: cutlass.Uint32,
    o3: cutlass.Uint32,
    packed_sf: cutlass.Int32,
    k_out_u32: cutlass.Int64,
    col_out_u32: cutlass.Int64,
    kp: cutlass.Int32,
    num_kp: cutlass.Int32,
    j: cutlass.Int32,
    is_single_group: cutlass.Constexpr[bool],
    m_cap: cutlass.Int32,
    slab_words: cutlass.Int64,
):
    if slot >= cutlass.Int32(0):
        _stg_v4_u32(out_u32.iterator + cutlass.Int64(slot) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
        if j == cutlass.Int32(0):
            if cutlass.const_expr(is_single_group):
                out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_sf
            else:
                g = slot // m_cap
                m_in = slot - g * m_cap
                out_sf[cutlass.Int64(g) * slab_words + sm100_atom_word_index(m_in, kp, num_kp)] = packed_sf


@cute.jit
def _store_se_slots_wide(
    src: cutlass.Int32,
    se_b0: cutlass.Int32,
    se_nb: cutlass.Int32,
    se_base: cutlass.Int32,
    num_se: cutlass.Int32,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    o0: cutlass.Uint32,
    o1: cutlass.Uint32,
    o2: cutlass.Uint32,
    o3: cutlass.Uint32,
    packed_sf: cutlass.Int32,
    k_out_u32: cutlass.Int64,
    col_out_u32: cutlass.Int64,
    kp: cutlass.Int32,
    num_kp: cutlass.Int32,
    j: cutlass.Int32,
):
    if num_se == cutlass.Int32(1):
        s_se = se_base + src
        _stg_v4_u32(out_u32.iterator + cutlass.Int64(s_se) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
        if j == cutlass.Int32(0):
            out_sf[sm100_atom_word_index(s_se, kp, num_kp)] = packed_sf
    else:
        s_idx = cutlass.Int32(0)
        while s_idx < num_se:
            s_se = ((se_b0 + s_idx * se_nb) << cutlass.Int32(7)) + src
            _stg_v4_u32(out_u32.iterator + cutlass.Int64(s_se) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
            if j == cutlass.Int32(0):
                out_sf[sm100_atom_word_index(s_se, kp, num_kp)] = packed_sf
            s_idx = s_idx + cutlass.Int32(1)


@cute.kernel
def _quantize_1x32_grouped_gather_wide_sm100_kernel(
    x_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    mBlk0: Optional[cute.Tensor],
    mMaskedM: Optional[cute.Tensor],
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    se_expert0: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    """Wide 16B LDG.NC.128 + STG.128 grouped MXFP8 gather-quantizer (UE8M0 fast path, SM100 atom)."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    if cutlass.const_expr(enable_se):
        se_b0 = mBlk0[se_expert0]
        se_n_live = mMaskedM[se_expert0]
        se_nb = (se_n_live + cutlass.Int32(127)) >> cutlass.Int32(7)
        se_base = se_b0 << cutlass.Int32(7)

    num_kp = K >> cutlass.Int32(7)
    if num_kp > cutlass.Int32(0):
        j = tidx & cutlass.Int32(7)
        j_in = cutlass.Int64(j << cutlass.Int32(3))
        group_mask = cutlass.Uint32(0xFF) << cutlass.Uint32(tidx & cutlass.Int32(24))
        k_in_u32 = cutlass.Int64(K >> cutlass.Int32(1))
        k_out_u32 = cutlass.Int64(K >> cutlass.Int32(2))
        if cutlass.const_expr(enable_se):
            slab_words = cutlass.Int64(0)
        else:
            m_cap_pad128 = ((m_cap + cutlass.Int32(127)) >> cutlass.Int32(7)) << cutlass.Int32(7)
            slab_words = cutlass.Int64(m_cap_pad128) * cutlass.Int64(num_kp)
        num_kp_u = cutlass.Uint32(num_kp)
        # 128 threads / CTA = 16 groups of 8 threads
        word_stride_u = cutlass.Uint32(gdim) << cutlass.Uint32(4)
        word_u = (cutlass.Uint32(bidx) << cutlass.Uint32(4)) + cutlass.Uint32(tidx >> cutlass.Int32(3))

        if scatter_mode != cutlass.Int32(0):
            total_u = cutlass.Uint32(num_tokens) * num_kp_u
            if topk == cutlass.Int32(8):
                if cutlass.const_expr(enable_se):
                    # Hot compact topk=8 + SE fast path (always single-group compact slab)
                    while word_u < total_u:
                        src_u = word_u // num_kp_u
                        kp = cutlass.Int32(word_u - src_u * num_kp_u)
                        pb = cutlass.Int64(src_u) << cutlass.Int64(3)
                        s0 = slot_of_flat[pb + cutlass.Int64(0)]
                        s1 = slot_of_flat[pb + cutlass.Int64(1)]
                        s2 = slot_of_flat[pb + cutlass.Int64(2)]
                        s3 = slot_of_flat[pb + cutlass.Int64(3)]
                        s4 = slot_of_flat[pb + cutlass.Int64(4)]
                        s5 = slot_of_flat[pb + cutlass.Int64(5)]
                        s6 = slot_of_flat[pb + cutlass.Int64(6)]
                        s7 = slot_of_flat[pb + cutlass.Int64(7)]
                        src = cutlass.Int32(src_u)
                        has_se_tok = src < se_n_live
                        if ((s0 & s1 & s2 & s3 & s4 & s5 & s6 & s7) >= cutlass.Int32(0)) or has_se_tok:
                            in_u32_off = (cutlass.Int64(word_u) << cutlass.Int64(6)) + j_in
                            a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                            b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                            o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                                a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                            )
                            col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                            _scatter_slot_wide_store(s0, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s1, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s2, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s3, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s4, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s5, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s6, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s7, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            if has_se_tok:
                                _store_se_slots_wide(
                                    src, se_b0, se_nb, se_base, num_se,
                                    out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                    k_out_u32, col_out_u32, kp, num_kp, j,
                                )
                        word_u = word_u + word_stride_u
                else:
                    if num_groups == cutlass.Int32(1):
                        # Hot compact topk=8 fast path: load s0..s7 FIRST and skip padded all--1 tokens!
                        while word_u < total_u:
                            src_u = word_u // num_kp_u
                            kp = cutlass.Int32(word_u - src_u * num_kp_u)
                            pb = cutlass.Int64(src_u) << cutlass.Int64(3)
                            s0 = slot_of_flat[pb + cutlass.Int64(0)]
                            s1 = slot_of_flat[pb + cutlass.Int64(1)]
                            s2 = slot_of_flat[pb + cutlass.Int64(2)]
                            s3 = slot_of_flat[pb + cutlass.Int64(3)]
                            s4 = slot_of_flat[pb + cutlass.Int64(4)]
                            s5 = slot_of_flat[pb + cutlass.Int64(5)]
                            s6 = slot_of_flat[pb + cutlass.Int64(6)]
                            s7 = slot_of_flat[pb + cutlass.Int64(7)]
                            if (s0 & s1 & s2 & s3 & s4 & s5 & s6 & s7) >= cutlass.Int32(0):
                                in_u32_off = (cutlass.Int64(word_u) << cutlass.Int64(6)) + j_in
                                a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                                b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                                o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                                    a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                                )
                                col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                                _scatter_slot_wide_store(s0, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s1, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s2, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s3, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s4, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s5, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s6, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s7, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            word_u = word_u + word_stride_u
                    else:
                        # Hot masked topk=8 fast path: load s0..s7 FIRST and skip padded all--1 tokens!
                        while word_u < total_u:
                            src_u = word_u // num_kp_u
                            kp = cutlass.Int32(word_u - src_u * num_kp_u)
                            pb = cutlass.Int64(src_u) << cutlass.Int64(3)
                            s0 = slot_of_flat[pb + cutlass.Int64(0)]
                            s1 = slot_of_flat[pb + cutlass.Int64(1)]
                            s2 = slot_of_flat[pb + cutlass.Int64(2)]
                            s3 = slot_of_flat[pb + cutlass.Int64(3)]
                            s4 = slot_of_flat[pb + cutlass.Int64(4)]
                            s5 = slot_of_flat[pb + cutlass.Int64(5)]
                            s6 = slot_of_flat[pb + cutlass.Int64(6)]
                            s7 = slot_of_flat[pb + cutlass.Int64(7)]
                            if (s0 & s1 & s2 & s3 & s4 & s5 & s6 & s7) >= cutlass.Int32(0):
                                in_u32_off = (cutlass.Int64(word_u) << cutlass.Int64(6)) + j_in
                                a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                                b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                                o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                                    a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                                )
                                col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                                _scatter_slot_wide_store(s0, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s1, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s2, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s3, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s4, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s5, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s6, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s7, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                            word_u = word_u + word_stride_u
            else:
                while word_u < total_u:
                    src_u = word_u // num_kp_u
                    kp = cutlass.Int32(word_u - src_u * num_kp_u)
                    pb = cutlass.Int64(src_u) * cutlass.Int64(topk)
                    all_neg = cutlass.Int32(-1)
                    tc = cutlass.Int32(0)
                    while tc < topk:
                        all_neg = all_neg & slot_of_flat[pb + cutlass.Int64(tc)]
                        tc = tc + cutlass.Int32(1)
                    if cutlass.const_expr(enable_se):
                        src = cutlass.Int32(src_u)
                        has_se_tok = src < se_n_live
                        should_run = (all_neg >= cutlass.Int32(0)) or has_se_tok
                    else:
                        should_run = all_neg >= cutlass.Int32(0)
                    if should_run:
                        in_u32_off = (cutlass.Int64(word_u) << cutlass.Int64(6)) + j_in
                        a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                        b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                        o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                            a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                        )
                        col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                        t = cutlass.Int32(0)
                        if cutlass.const_expr(enable_se):
                            while t < topk:
                                _scatter_slot_wide_store(
                                    slot_of_flat[pb + cutlass.Int64(t)], out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                    k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words,
                                )
                                t = t + cutlass.Int32(1)
                            if has_se_tok:
                                _store_se_slots_wide(
                                    src, se_b0, se_nb, se_base, num_se,
                                    out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                    k_out_u32, col_out_u32, kp, num_kp, j,
                                )
                        else:
                            if num_groups == cutlass.Int32(1):
                                while t < topk:
                                    _scatter_slot_wide_store(
                                        slot_of_flat[pb + cutlass.Int64(t)], out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                        k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words,
                                    )
                                    t = t + cutlass.Int32(1)
                            else:
                                while t < topk:
                                    _scatter_slot_wide_store(
                                        slot_of_flat[pb + cutlass.Int64(t)], out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                        k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words,
                                    )
                                    t = t + cutlass.Int32(1)
                    word_u = word_u + word_stride_u
        else:
            total_u = cutlass.Uint32(n_pairs) * num_kp_u
            topk_u = cutlass.Uint32(topk)
            if cutlass.const_expr(enable_se):
                while word_u < total_u:
                    pair_u = word_u // num_kp_u
                    kp = cutlass.Int32(word_u - pair_u * num_kp_u)
                    slot = slot_of_flat[cutlass.Int64(pair_u)]
                    src_u = pair_u // topk_u
                    src = cutlass.Int32(src_u)
                    do_se = (pair_u == src_u * topk_u) and (src < se_n_live)
                    if (slot >= cutlass.Int32(0)) or do_se:
                        in_u32_off = cutlass.Int64(src) * k_in_u32 + cutlass.Int64(kp << cutlass.Int32(6)) + j_in
                        a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                        b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                        o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                            a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                        )
                        col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                        if slot >= cutlass.Int32(0):
                            _stg_v4_u32(out_u32.iterator + cutlass.Int64(slot) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
                            if j == cutlass.Int32(0):
                                out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_sf
                        if do_se:
                            _store_se_slots_wide(
                                src, se_b0, se_nb, se_base, num_se,
                                out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                k_out_u32, col_out_u32, kp, num_kp, j,
                            )
                    word_u = word_u + word_stride_u
            else:
                if num_groups == cutlass.Int32(1):
                    while word_u < total_u:
                        pair_u = word_u // num_kp_u
                        kp = cutlass.Int32(word_u - pair_u * num_kp_u)
                        slot = slot_of_flat[cutlass.Int64(pair_u)]
                        if slot >= cutlass.Int32(0):
                            src = cutlass.Int32(pair_u // topk_u)
                            in_u32_off = cutlass.Int64(src) * k_in_u32 + cutlass.Int64(kp << cutlass.Int32(6)) + j_in
                            a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                            b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                            o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                                a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                            )
                            col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                            _stg_v4_u32(out_u32.iterator + cutlass.Int64(slot) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
                            if j == cutlass.Int32(0):
                                out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_sf
                        word_u = word_u + word_stride_u
                else:
                    while word_u < total_u:
                        pair_u = word_u // num_kp_u
                        kp = cutlass.Int32(word_u - pair_u * num_kp_u)
                        slot = slot_of_flat[cutlass.Int64(pair_u)]
                        if slot >= cutlass.Int32(0):
                            src = cutlass.Int32(pair_u // topk_u)
                            in_u32_off = cutlass.Int64(src) * k_in_u32 + cutlass.Int64(kp << cutlass.Int32(6)) + j_in
                            a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                            b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                            o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                                a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                            )
                            col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                            _stg_v4_u32(out_u32.iterator + cutlass.Int64(slot) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
                            if j == cutlass.Int32(0):
                                g = slot // m_cap
                                m_in = slot - g * m_cap
                                out_sf[cutlass.Int64(g) * slab_words + sm100_atom_word_index(m_in, kp, num_kp)] = packed_sf
                        word_u = word_u + word_stride_u


@cute.jit
def quantize_1x32_grouped_gather_wide_sm100(
    x_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    if pdl != cutlass.Int32(0):
        _quantize_1x32_grouped_gather_wide_sm100_kernel(
            x_u32, slot_of_flat, out_u32, out_sf, None, None,
            n_pairs, num_tokens, topk, num_groups, m_cap, K, scatter_mode,
            z32, z32, pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_grouped_gather_wide_sm100_kernel(
            x_u32, slot_of_flat, out_u32, out_sf, None, None,
            n_pairs, num_tokens, topk, num_groups, m_cap, K, scatter_mode,
            z32, z32, pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def quantize_1x32_grouped_gather_wide_se_sm100(
    x_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    mBlk0: cute.Tensor,
    mMaskedM: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    K: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    se_expert0: cutlass.Int32,
    num_se: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    if pdl != cutlass.Int32(0):
        _quantize_1x32_grouped_gather_wide_sm100_kernel(
            x_u32, slot_of_flat, out_u32, out_sf, mBlk0, mMaskedM,
            n_pairs, num_tokens, topk, cutlass.Int32(1), z32, K, scatter_mode,
            se_expert0, num_se, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_grouped_gather_wide_sm100_kernel(
            x_u32, slot_of_flat, out_u32, out_sf, mBlk0, mMaskedM,
            n_pairs, num_tokens, topk, cutlass.Int32(1), z32, K, scatter_mode,
            se_expert0, num_se, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def quantize_1x32_grouped_gather_sm100(
    x_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    if pdl != cutlass.Int32(0):
        _quantize_1x32_grouped_gather_sm100_kernel(
            x_i64, slot_of_flat, out_i32, out_sf, None, None,
            n_pairs, num_tokens, topk, m_cap, K, use_ue8m0, iters, scatter_mode,
            z32, z32, pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_grouped_gather_sm100_kernel(
            x_i64, slot_of_flat, out_i32, out_sf, None, None,
            n_pairs, num_tokens, topk, m_cap, K, use_ue8m0, iters, scatter_mode,
            z32, z32, pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def quantize_1x32_grouped_gather_se_sm100(
    x_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    mBlk0: cute.Tensor,
    mMaskedM: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    se_expert0: cutlass.Int32,
    num_se: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x32_grouped_gather_sm100_kernel(
            x_i64, slot_of_flat, out_i32, out_sf, mBlk0, mMaskedM,
            n_pairs, num_tokens, topk, m_cap, K, use_ue8m0, iters, scatter_mode,
            se_expert0, num_se, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_grouped_gather_sm100_kernel(
            x_i64, slot_of_flat, out_i32, out_sf, mBlk0, mMaskedM,
            n_pairs, num_tokens, topk, m_cap, K, use_ue8m0, iters, scatter_mode,
            se_expert0, num_se, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 11. silu_chunk_mul_quantize_1x32_grouped_sm100 (masked + compact, SM100 atom)
# =============================================================================

@cute.kernel
def _silu_chunk_mul_quantize_1x32_grouped_sm100_kernel(
    gu_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    m_cap: cutlass.Int32,
    inter: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    pairwise: cutlass.Int32,
    iters: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = inter >> cutlass.Int32(7)
    k_groups_u = cutlass.Uint32(num_kp // iters)
    inter_i64 = cutlass.Int64(inter >> cutlass.Int32(2))
    gu_stride_i64 = inter_i64 << cutlass.Int64(1)
    m_cap_pad128 = ((m_cap + cutlass.Int32(127)) >> cutlass.Int32(7)) << cutlass.Int32(7)
    slab_words = cutlass.Int64(m_cap_pad128) * cutlass.Int64(num_kp)
    total_u = cutlass.Uint32(n_pairs) * k_groups_u
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    while w_u < total_u:
        pair_u = w_u // k_groups_u
        kg = cutlass.Int32(w_u - pair_u * k_groups_u)
        slot = slot_of_flat[cutlass.Int64(pair_u)]
        if slot >= cutlass.Int32(0):
            g = slot // m_cap
            m_in = slot - g * m_cap
            kp_base = kg * iters
            gu_row = cutlass.Int64(slot) * gu_stride_i64
            out_row = cutlass.Int64(slot) * inter_i64
            g_sf_base = cutlass.Int64(g) * slab_words

            it = cutlass.Int32(0)
            while it < iters:
                kp = kp_base + it
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                g_lo = cutlass.Uint32(0)
                g_hi = cutlass.Uint32(0)
                u_lo = cutlass.Uint32(0)
                u_hi = cutlass.Uint32(0)
                if pairwise != cutlass.Int32(0):
                    p_idx = gu_row + (col_i64 << cutlass.Int64(1))
                    wx, wy = unpack_u64_to_u32_pair(gu_i64[p_idx])
                    wz, ww = unpack_u64_to_u32_pair(gu_i64[p_idx + cutlass.Int64(1)])
                    g_lo = byte_perm(wx, wy, cutlass.Uint32(0x5410))
                    u_lo = byte_perm(wx, wy, cutlass.Uint32(0x7632))
                    g_hi = byte_perm(wz, ww, cutlass.Uint32(0x5410))
                    u_hi = byte_perm(wz, ww, cutlass.Uint32(0x7632))
                else:
                    g_lo, g_hi = unpack_u64_to_u32_pair(gu_i64[gu_row + col_i64])
                    u_lo, u_hi = unpack_u64_to_u32_pair(gu_i64[gu_row + inter_i64 + col_i64])

                h_lo = silu2_mul_bf16x2(g_lo, u_lo)
                h_hi = silu2_mul_bf16x2(g_hi, u_hi)
                my_ax = abs_max_bf16x4_f32(h_lo, h_hi)
                ax = reduce_max_8lanes(my_ax)
                qs = cutlass.Float32(0.0)
                byte_v = cutlass.Uint32(0)
                if use_ue8m0 == cutlass.Int32(2):
                    # Match the MXFP4 fused FC1 epilogue down to UE8M0 byte zero.
                    qs, byte_v, _ = e8m0_from_amax_ue8m0(ax, allow_min_scale=True)
                else:
                    # Modes 0 and 1 retain the standard activation contract.
                    amax = fmax_f32(ax, u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                out_i32[out_row + col_i64] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(h_lo, h_hi, qs))
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[g_sf_base + sm100_atom_word_index(m_in, kp, num_kp)] = packed_w
                it = it + cutlass.Int32(1)
        w_u = w_u + n_warps_u


@cute.jit
def silu_chunk_mul_quantize_1x32_grouped_sm100(
    gu_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    m_cap: cutlass.Int32,
    inter: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    pairwise: cutlass.Int32,
    iters: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _silu_chunk_mul_quantize_1x32_grouped_sm100_kernel(
            gu_i64, slot_of_flat, out_i32, out_sf,
            n_pairs, m_cap, inter, use_ue8m0, pairwise, iters, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _silu_chunk_mul_quantize_1x32_grouped_sm100_kernel(
            gu_i64, slot_of_flat, out_i32, out_sf,
            n_pairs, m_cap, inter, use_ue8m0, pairwise, iters, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
