"""Shared SM120 device epilogue, memory-copy, and quantized-output primitives.

Matches fish-scales-ops 0.3.0 common/epilogue_device.cuh and dense_quant_epi.cuh
bit for bit:
- Exact non-contracted IEEE fp32 add.rn.f32 and mul.rn.f32
- Exact +0.0 -> -0.0 bias rule so bias=0 produces bit-identical bytes to bias=None
- Exact erf-GELU in fp32 via libdevice erff: 0.5 * v * (1 + erf(v * kDenseSqrt1_2))
- Exact single RN_bf16 rounding and bit-identical Activation Contract v1 1x32 quantization
- Shared SM120 PTX cp.async / ldmatrix / vectorized load-store helpers

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.mma_sm120 import f32_to_bf16_u16
from kernels.common.quant_math import (
    add_rn_f32x2,
    e8m0_from_amax_ue8m0,
    fabs_f32,
    fma_rn_f32x2,
    fmax_f32,
    fp8x4_from_floats,
    fp8x4_from_scaled_f32,
    mul_rn_f32,
    mul_rn_f32x2,
    shfl_bfly_f32,
    u32_as_float,
)


# =============================================================================
# Non-contracted IEEE fp32 arithmetic & dense epilogue math (0.3.0 exact)
# =============================================================================

@dsl_user_op
def min_i32(a: cutlass.Int32, b: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """Branchless signed 32-bit integer minimum (min.s32)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(a).ir_value(loc=loc, ip=ip),
            cutlass.Int32(b).ir_value(loc=loc, ip=ip),
        ],
        "min.s32 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def add_rn_f32(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """IEEE fp32 round-to-nearest-even addition (prevents FMA contraction)."""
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
def bf16_u16_to_f32(u: cutlass.Uint16, *, loc=None, ip=None) -> cutlass.Float32:
    """Exact conversion of bf16 bits (uint16) to float32 (shift left by 16)."""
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
def bias_term_f32(b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Apply 0.3.0 bias rule: +0.0 becomes -0.0 so bias=0 is bit-identical to bias=None."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 bits, mag;\n"
        "  .reg .pred p_zero;\n"
        "  mov.b32 bits, $1;\n"
        "  and.b32 mag, bits, 0x7fffffff;\n"
        "  setp.eq.u32 p_zero, mag, 0;\n"
        "  selp.u32 bits, 0x80000000, bits, p_zero;\n"
        "  mov.b32 $0, bits;\n"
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
def erff_libdevice_f32(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Exact CUDA 13.0 libdevice __nv_erff sequence (0-ULP bit-identical across all fp32 inputs).

    Matches fish-scales-ops 0.3.0 common/epilogue_device.cuh (erff) and
    dense_epi_math.cuh (dense_erff_pair) bit for bit without calling MLIR's
    approximate math.erf lowering.
    """
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .f32 t, xs, rs, rl, nt, e, ome, res_l;\n"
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
        "  neg.f32 e, e;\n"
        "  add.rn.f32 ome, 0f3F800000, e;\n"
        "  copysign.f32 res_l, $1, ome;\n"
        "  selp.f32 $0, res_l, rs, p_large;\n"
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
def gelu_erf_f32(v: cutlass.Float32) -> cutlass.Float32:
    """Exact 0.3.0 erf-GELU in fp32: 0.5 * v * (1 + erff(v * kDenseSqrt1_2)).

    Every add/mul uses explicit _rn instructions to prevent FMA contraction,
    matching common/epilogue_device.cuh dense_gelu_erf bit for bit.
    """
    sqrt1_2 = u32_as_float(cutlass.Uint32(0x3F3504F3))
    arg = mul_rn_f32(v, sqrt1_2)
    e = erff_libdevice_f32(arg)
    one_plus_e = add_rn_f32(cutlass.Float32(1.0), e)
    half_v = mul_rn_f32(cutlass.Float32(0.5), v)
    return mul_rn_f32(half_v, one_plus_e)


@dsl_user_op
def erff_libdevice_f32x2(a0: cutlass.Float32, a1: cutlass.Float32, *, loc=None, ip=None):
    """Blackwell sm_120a 2-wide packed CUDA 13.0 libdevice __nv_erff (0-ULP bit-exact, 2x throughput).

    Matches fish-scales-ops 0.3.0 dense_epi_math.cuh dense_erff_pair bit for bit across all fp32 inputs.
    """
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [
            cutlass.Float32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(a1).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .f32 t0, t1, nt0, nt1, e0, e1, ne0, ne1, r0s, r1s, r0l, r1l, o0, o1, c0, c1;\n"
        "  .reg .b64 pa, pt, pnt, pxs, prs, prl, pne, pone, pome, pk;\n"
        "  .reg .pred pl0, pl1;\n"
        "  abs.f32 t0, $2;\n"
        "  abs.f32 t1, $3;\n"
        "  setp.ge.f32 pl0, t0, 0f3F8060FE;\n"
        "  setp.ge.f32 pl1, t1, 0f3F8060FE;\n"
        "  mov.b64 pa, {$2, $3};\n"
        "  mov.b64 pt, {t0, t1};\n"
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
        "  mov.b64 {r0s, r1s}, prs;\n"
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
        "  neg.f32 nt0, t0;\n"
        "  neg.f32 nt1, t1;\n"
        "  mov.b64 pnt, {nt0, nt1};\n"
        "  fma.rn.f32x2 prl, prl, pnt, pnt;\n"
        "  mov.b64 {r0l, r1l}, prl;\n"
        "  ex2.approx.ftz.f32 e0, r0l;\n"
        "  ex2.approx.ftz.f32 e1, r1l;\n"
        "  neg.f32 ne0, e0;\n"
        "  neg.f32 ne1, e1;\n"
        "  mov.b64 pne, {ne0, ne1};\n"
        "  mov.b64 pone, 0x3F8000003F800000;\n"
        "  add.rn.f32x2 pome, pone, pne;\n"
        "  mov.b64 {o0, o1}, pome;\n"
        "  copysign.f32 c0, $2, o0;\n"
        "  copysign.f32 c1, $3, o1;\n"
        "  selp.f32 $0, c0, r0s, pl0;\n"
        "  selp.f32 $1, c1, r1s, pl1;\n"
        "}",
        "=f,=f,f,f",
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


@cute.jit
def gelu_erf_f32x2(v0: cutlass.Float32, v1: cutlass.Float32):
    """Blackwell sm_120a 2-wide packed erf-GELU (0-ULP bit-exact with dense_gelu_erf)."""
    s12 = u32_as_float(cutlass.Uint32(0x3F3504F3))
    arg0, arg1 = mul_rn_f32x2(v0, v1, s12, s12)
    e0, e1 = erff_libdevice_f32x2(arg0, arg1)
    one0, one1 = add_rn_f32x2(cutlass.Float32(1.0), cutlass.Float32(1.0), e0, e1)
    hv0, hv1 = mul_rn_f32x2(cutlass.Float32(0.5), cutlass.Float32(0.5), v0, v1)
    return mul_rn_f32x2(hv0, hv1, one0, one1)


@cute.jit
def apply_dense_epilogue_pair(
    acc0: cutlass.Float32,
    acc1: cutlass.Float32,
    has_bias: cutlass.Int32,
    bias0: cutlass.Float32,
    bias1: cutlass.Float32,
    has_res: cutlass.Int32,
    res0: cutlass.Float32,
    res1: cutlass.Float32,
    act_code: cutlass.Int32,
):
    """2-wide packed dense epilogue (0-ULP exact; scalar residual add avoids ptxas FFMA2 contraction)."""
    v0 = acc0
    v1 = acc1
    if has_bias != cutlass.Int32(0):
        v0, v1 = add_rn_f32x2(v0, v1, bias_term_f32(bias0), bias_term_f32(bias1))
    if act_code == cutlass.Int32(1):
        v0, v1 = gelu_erf_f32x2(v0, v1)
    if has_res != cutlass.Int32(0):
        # Scalar add.rn.f32 prevents ptxas from contracting mul.rn.f32x2 + add.rn.f32x2 into FFMA2!
        v0 = add_rn_f32(v0, res0)
        v1 = add_rn_f32(v1, res1)
    return v0, v1


@cute.jit
def apply_dense_epilogue(
    acc: cutlass.Float32,
    has_bias: cutlass.Int32,
    bias_val: cutlass.Float32,
    has_res: cutlass.Int32,
    res_val: cutlass.Float32,
    act_code: cutlass.Int32,
) -> cutlass.Float32:
    """Apply dense epilogue in exact 0.3.0 order: act(acc + bias_term(b)) + r."""
    v = acc
    if has_bias != cutlass.Int32(0):
        v = add_rn_f32(v, bias_term_f32(bias_val))
    if act_code == cutlass.Int32(1):
        v = gelu_erf_f32(v)
    if has_res != cutlass.Int32(0):
        v = add_rn_f32(v, res_val)
    return v


@cute.jit
def bf16_round_to_f32(v: cutlass.Float32) -> cutlass.Float32:
    """Round fp32 once to bf16 (RN) and unpack back to exact fp32."""
    return bf16_u16_to_f32(f32_to_bf16_u16(v))


# =============================================================================
# Warp shuffle & Activation Contract v1 8-col-per-lane quantized epilogue
# =============================================================================

@dsl_user_op
def shfl_down_u32(val: cutlass.Uint32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Full-warp (mask=0xFFFFFFFF, width=32) down shuffle for uint32."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.down.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@cute.jit
def quantize_8f32_to_fp8x8(
    f0: cutlass.Float32,
    f1: cutlass.Float32,
    f2: cutlass.Float32,
    f3: cutlass.Float32,
    f4: cutlass.Float32,
    f5: cutlass.Float32,
    f6: cutlass.Float32,
    f7: cutlass.Float32,
):
    """Quantize 8 consecutive elements of a 32-element MXFP8 block owned by 4 lanes.

    Lanes 4*j .. 4*j+3 cooperate via butterfly shuffles (offsets 1, 2) to find
    the exact 32-element block amax (floored at 1e-10f), compute UE8M0 byte via
    e8m0_from_amax, and pack 8 e4m3fn bytes into (c0, c1) uint32 pair.
    All 32 lanes of the warp must execute this function uniformly.
    """
    m01 = fmax_f32(fabs_f32(f0), fabs_f32(f1))
    m23 = fmax_f32(fabs_f32(f2), fabs_f32(f3))
    m45 = fmax_f32(fabs_f32(f4), fabs_f32(f5))
    m67 = fmax_f32(fabs_f32(f6), fabs_f32(f7))
    ax = fmax_f32(fmax_f32(m01, m23), fmax_f32(m45, m67))
    ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(1)))
    ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(2)))
    amax = fmax_f32(ax, cutlass.Float32(1e-10))
    qs, byte_v, _ = e8m0_from_amax_ue8m0(amax)
    c0 = fp8x4_from_scaled_f32(f0, f1, f2, f3, qs)
    c1 = fp8x4_from_scaled_f32(f4, f5, f6, f7, qs)
    return c0, c1, byte_v


@cute.jit
def gather_scale_word_16lanes(byte_v: cutlass.Uint32) -> cutlass.Uint32:
    """Pack 4 UE8M0 scale bytes from lanes +0, +4, +8, +12 into 1 uint32 word.

    Valid at lanes (lane & 15) == 0 (lanes 0 and 16 of each warp).
    All 32 lanes of the warp must execute this function uniformly.
    """
    b0 = byte_v
    b1 = shfl_down_u32(b0, cutlass.Int32(4))
    b2 = shfl_down_u32(b0, cutlass.Int32(8))
    b3 = shfl_down_u32(b0, cutlass.Int32(12))
    return b0 | (b1 << cutlass.Uint32(8)) | (b2 << cutlass.Uint32(16)) | (b3 << cutlass.Uint32(24))


# =============================================================================
# SM120 PTX memory helpers (all memory ops carry has_side_effects=True)
# =============================================================================

@dsl_user_op
def cp_async16(
    smem_addr: cutlass.Uint32,
    gmem_addr: cutlass.Uint64,
    src_bytes: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """16-byte async global->shared copy (zero-fills when src_bytes == 0)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async4_ca(
    smem_addr: cutlass.Uint32,
    gmem_addr: cutlass.Uint64,
    src_bytes: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """4-byte async global->shared copy cached in L1/L2 (zero-fills when src_bytes == 0), ideal for UE8M0 scales."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4, $2;",
        "r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ldg128_nc(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """128-bit cached non-coherent global load (ld.global.nc.v4.u32)."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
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
def ldg128_nc_noalloc(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """128-bit streaming global load bypassing L1 allocation (ld.global.nc.L1::no_allocate.v4.u32)."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def ldmatrix_x2(smem_addr: cutlass.Uint32, *, loc=None, ip=None):
    """ldmatrix.sync.aligned.m8n8.x2.shared.b16 -> (r0, r1) uint32."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r,~{memory}",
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
def ldmatrix_x4(smem_addr: cutlass.Uint32, *, loc=None, ip=None):
    """ldmatrix.sync.aligned.m8n8.x4.shared.b16 -> (r0, r1, r2, r3) uint32."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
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
def ldg64_nc_noalloc(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """Streaming 64-bit global load (ld.global.nc.L1::no_allocate.v2.u32) for small-M weights."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];",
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
def ldg32_nc(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    """Non-coherent 32-bit global load (ld.global.nc.u32) for static weight scales."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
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
def lds8(smem_addr: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Load 1 unsigned byte from 32-bit shared memory address."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.u8 $0, [$1];",
        "=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def lds32(smem_addr: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Load 32 bits (u32) from 32-bit shared memory address."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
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
def lds64(smem_addr: cutlass.Uint32, *, loc=None, ip=None):
    """Load 64 bits (v2.u32) from 32-bit shared memory address."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.u32 {$0, $1}, [$2];",
        "=r,=r,r,~{memory}",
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
def lds128(smem_addr: cutlass.Uint32, *, loc=None, ip=None):
    """Load 128 bits (v4.u32) from 32-bit shared memory address."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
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
def lds_f32(smem_addr: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    """Load 1 float32 from 32-bit shared memory address."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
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
def sts8(smem_addr: cutlass.Uint32, val: cutlass.Uint32, *, loc=None, ip=None):
    """Store low 8 bits to 32-bit shared memory address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.u8 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts16(smem_addr: cutlass.Uint32, val: cutlass.Uint16, *, loc=None, ip=None):
    """Store 16 bits (uint16) to 32-bit shared memory address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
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
def sts32(smem_addr: cutlass.Uint32, val: cutlass.Uint32, *, loc=None, ip=None):
    """Store 32 bits (uint32) to 32-bit shared memory address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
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
def sts_f32(smem_addr: cutlass.Uint32, val: cutlass.Float32, *, loc=None, ip=None):
    """Store 1 float32 to 32-bit shared memory address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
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
def stg64_u32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Coalesced 64-bit (v2.u32) global store."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v1).ir_value(loc=loc, ip=ip),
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
def stg64_f32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Coalesced 64-bit (v2.f32) global store for split-K partials."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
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


@dsl_user_op
def stg128_u32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    v2: cutlass.Uint32,
    v3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Coalesced 128-bit (v4.u32) global store."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def swizzle_tile_mn(
    tile_id: cutlass.Int32,
    tiles_m: cutlass.Int32,
    tiles_n: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
):
    """Map linear tile_id -> (tm, tn) with L2-friendly column-group swizzling."""
    tm = cutlass.Int32(0)
    tn = cutlass.Int32(0)
    if swizzle_log2 <= cutlass.Int32(0):
        tm = tile_id // tiles_n
        tn = tile_id - tm * tiles_n
    else:
        g_size = cutlass.Int32(1) << swizzle_log2
        tiles_per_g = tiles_m * g_size
        g_id = tile_id // tiles_per_g
        first_n = g_id * g_size
        rem_n = tiles_n - first_n
        g_w = g_size
        if rem_n < g_size:
            g_w = rem_n
        in_g = tile_id - g_id * tiles_per_g
        tm = in_g // g_w
        tn = first_n + (in_g - tm * g_w)
    return tm, tn


# =============================================================================
# SM120 (sm_120a) Warp-Specialized TMA, mbarrier, and Named Barrier Primitives
# =============================================================================

@dsl_user_op
def named_barrier_sync(bar_id: int, num_threads: int, *, loc=None, ip=None):
    """Named CTA barrier (bar.sync bar_id, num_threads) for warp-specialized math warps."""
    llvm.inline_asm(
        None,
        [],
        f"bar.sync {int(bar_id)}, {int(num_threads)};",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbarrier_init_u32(mbar_addr: cutlass.Uint32, count: cutlass.Int32, *, loc=None, ip=None):
    """Initialize a 64-bit shared-memory mbarrier at 32-bit SMEM address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(mbar_addr).ir_value(loc=loc, ip=ip),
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
def fence_mbarrier_init_release(*, loc=None, ip=None):
    """Release fence after mbarrier.init (PTX 8.x cluster/CTA visibility)."""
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
def mbarrier_arrive_u32(mbar_addr: cutlass.Uint32, *, loc=None, ip=None):
    """Signal 1 arrival on shared-memory mbarrier."""
    llvm.inline_asm(
        None,
        [cutlass.Uint32(mbar_addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b64 state;\n"
        "  mbarrier.arrive.shared::cta.b64 state, [$0];\n"
        "}",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbarrier_arrive_expect_tx_u32(
    mbar_addr: cutlass.Uint32,
    tx_bytes: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Arrive on mbarrier and add tx_bytes to expected TMA transaction count."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(mbar_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(tx_bytes).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b64 state;\n"
        "  mbarrier.arrive.expect_tx.shared::cta.b64 state, [$0], $1;\n"
        "}",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbarrier_expect_tx_u32(
    mbar_addr: cutlass.Uint32,
    tx_bytes: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Add tx_bytes to expected TMA transaction count without arriving."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(mbar_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(tx_bytes).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.expect_tx.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbarrier_try_wait_u32(
    mbar_addr: cutlass.Uint32,
    parity: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int32:
    """Single try_wait.parity poll on shared-memory mbarrier (returns 1 if complete, 0 otherwise)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(mbar_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(parity).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p;\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p, [$1], $2, 10000000;\n"
        "  selp.s32 $0, 1, 0, p;\n"
        "}",
        "=r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.jit
def mbarrier_wait_u32(mbar_addr: cutlass.Uint32, parity: cutlass.Int32):
    """Wait until shared-memory mbarrier completes the given phase parity (0 or 1)."""
    done = cutlass.Int32(0)
    while done == cutlass.Int32(0):
        done = mbarrier_try_wait_u32(mbar_addr, parity)


@dsl_user_op
def cp_async_bulk_1d(
    smem_addr: cutlass.Uint32,
    gmem_addr: cutlass.Uint64,
    nbytes: cutlass.Uint32,
    mbar_addr: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """1D TMA bulk async copy from global to shared memory tracked by mbarrier."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(nbytes).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(mbar_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def l2_evict_last_policy(*, loc=None, ip=None) -> cutlass.Int64:
    """Create L2::evict_last TMA cache policy (pins reused activations A in L2)."""
    res = llvm.inline_asm(
        T.i64(),
        [],
        "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;",
        "=l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int64(res)


@dsl_user_op
def l2_evict_first_policy(*, loc=None, ip=None) -> cutlass.Int64:
    """Create L2::evict_first TMA cache policy (streams single-use weights B without polluting L2)."""
    res = llvm.inline_asm(
        T.i64(),
        [],
        "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
        "=l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int64(res)
