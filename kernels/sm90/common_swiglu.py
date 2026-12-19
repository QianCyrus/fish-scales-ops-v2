"""Hopper (sm_90a) MoE Grouped SwiGLU / cluster-split shared helpers and S2 dense SwiGLU numerics.

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from .common_ptx import float_as_u32, mul_rn_f32, u32_as_float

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
