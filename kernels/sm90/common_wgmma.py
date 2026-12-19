"""Hopper (sm_90a) Dense GEMM, Cluster / DSMEM / WGMMA, and coherent epilogue primitives.

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from .common_ptx import (
    add_rn_f32,
    bf16_u16_to_f32,
    mul_rn_f32,
    u32_as_float,
)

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
