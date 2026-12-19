"""SM120 paged decode attention PTX loads/stores, softmax-FP8, and KV cursor helpers."""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import ldg32_nc
from kernels.common.quant_math import byte_perm

_BC = 32
_P_EXP_BIAS_F32 = 8.0
_INV_P_SCALE_F32 = 1.0 / 256.0


@dsl_user_op
def _cp_async_cg_16_u32(smem_addr: cutlass.Uint32, gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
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
def _ldg_nc_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.f32 $0, [$1];",
        "=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _ldg64_nc_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l,~{memory}",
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
def _ldg128_nc_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l,~{memory}",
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
def _ldg128_nc_u32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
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
def _stg128_u32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    v2: cutlass.Uint32,
    v3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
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


@dsl_user_op
def _shfl_bfly_i32(val: cutlass.Int32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _ldg_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Float32:
    """Weak coherent float32 load (ordered by prior atom.acq_rel.gpu + CCTL.IVALL)."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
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
def _ldg_noalloc_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Float32:
    """Weak streaming float32 load bypassing L1 allocation (LDG.E.EF, zero STRONG.GPU stall)."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.f32 $0, [$1];",
        "=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _ldg64_noalloc_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """Weak streaming v2.f32 load bypassing L1 allocation (LDG.E.64.EF)."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l,~{memory}",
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
def _ldg128_noalloc_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """Weak streaming v4.f32 load bypassing L1 allocation (LDG.E.128.EF, full L2 MLP)."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l,~{memory}",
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
def _stg64_noalloc_f32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Streaming 64-bit global store bypassing L1 (writes straight to L2 for split-K partials)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.L1::no_allocate.v2.f32 [$0], {$1, $2};",
        "l,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_noalloc_s32(gmem_ptr: cute.Pointer, val: cutlass.Int32, *, loc=None, ip=None):
    """Streaming 32-bit global store bypassing L1 (writes sync_counter reset straight to L2)."""
    llvm.inline_asm(
        None,
        [
            gmem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.L1::no_allocate.s32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts64_f32(smem_addr: cutlass.Uint32, v0: cutlass.Float32, v1: cutlass.Float32, *, loc=None, ip=None):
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
def _st_global_u32(gmem_ptr: cute.Pointer, val: cutlass.Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            gmem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_u32_addr(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _no_ifcvt_fence(*, loc=None, ip=None):
    """Non-predicable CTA fence preventing ptxas from if-converting warp-uniform skip branches."""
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


@dsl_user_op
def _warp_any_eq(a: cutlass.Int32, b: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """Warp-uniform vote.sync.any(a == b) proving warp uniformity to ptxas (eliminates BRA.DIV)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(a).ir_value(loc=loc, ip=ip),
            cutlass.Int32(b).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p, p_any;\n"
        "  setp.eq.s32 p, $1, $2;\n"
        "  vote.sync.any.pred p_any, p, 0xffffffff;\n"
        "  selp.s32 $0, 1, 0, p_any;\n"
        "}",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _warp_ballot_nz(val: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Full-warp ballot bitmask of lanes with val != 0."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, $1, 0;\n"
        "  vote.sync.ballot.b32 $0, p, 0xffffffff;\n"
        "}",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _ctz_u32(val: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Int32:
    """Index of lowest set bit in non-zero uint32 (brev + clz, 2 cycles)."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 rev;\n"
        "  brev.b32 rev, $1;\n"
        "  clz.b32 $0, rev;\n"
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
def _popc_u32(val: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
        "popc.b32 $0, $1;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _shfl_idx_u32_sync(val: cutlass.Uint32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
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
def _shfl_idx_f32_sync(val: cutlass.Float32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Float32:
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
def _inv_l_gtu_f32(num: cutlass.Float32, l_val: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Branchless num / l_val when l_val > 0.0f or isnan(l_val), else 0.0f."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(num).ir_value(loc=loc, ip=ip),
            cutlass.Float32(l_val).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p;\n"
        "  .reg .f32 q;\n"
        "  setp.gtu.f32 p, $2, 0f00000000;\n"
        "  div.rn.f32 q, $1, $2;\n"
        "  selp.f32 $0, q, 0f00000000, p;\n"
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
def _merge_alpha_gtu_f32(
    l_val: cutlass.Float32,
    m_old: cutlass.Float32,
    m_new: cutlass.Float32,
    scale: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """Branchless rescale factor preserving NaN and zeroing l_val <= 0 rows."""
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


@cute.jit
def _swizzle_off(r: cutlass.Int32, c: cutlass.Int32, cols: cutlass.Constexpr[int]) -> cutlass.Int32:
    if cutlass.const_expr(cols == 32):
        return ((r << cutlass.Int32(5)) + c) ^ (((r >> cutlass.Int32(2)) & cutlass.Int32(1)) << cutlass.Int32(4))
    if cutlass.const_expr(cols == 64):
        return ((r << cutlass.Int32(6)) + c) ^ (((r >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4))
    return ((r << cutlass.Int32(7)) + c) ^ ((r & cutlass.Int32(7)) << cutlass.Int32(4))


@cute.jit
def _pack_p_reg_to_a(
    u01_lo: cutlass.Uint32,
    u01_hi: cutlass.Uint32,
    u23_lo: cutlass.Uint32,
    u23_hi: cutlass.Uint32,
    lane: cutlass.Int32,
):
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
def _advance_page_cursor(
    pf_page: cutlass.Int32,
    pf_in_tile: cutlass.Int32,
    page_bc_ratio: cutlass.Int32,
    step: cutlass.Constexpr[int],
):
    """Division-free incremental page cursor supporting step=1 (Split-D) and step=2 (Split-KV)."""
    if cutlass.const_expr(step == 1):
        pf_in_tile = pf_in_tile + cutlass.Int32(1)
        if pf_in_tile == page_bc_ratio:
            pf_in_tile = cutlass.Int32(0)
            pf_page = pf_page + cutlass.Int32(1)
        return pf_page, pf_in_tile
    else:
        if page_bc_ratio == cutlass.Int32(1):
            pf_page = pf_page + cutlass.Int32(2)
        else:
            pf_in_tile = pf_in_tile + cutlass.Int32(2)
            if pf_in_tile >= page_bc_ratio:
                pf_in_tile = pf_in_tile - page_bc_ratio
                pf_page = pf_page + cutlass.Int32(1)
        return pf_page, pf_in_tile


@cute.jit
def _issue_decode_kv_stage_ptrs(
    k_dst0: cutlass.Uint32,
    v_dst0: cutlass.Uint32,
    k_thread_base: cutlass.Uint64,
    v_thread_base: cutlass.Uint64,
    bt_row_base: cutlass.Uint64,
    k_page_stride: cutlass.Int64,
    k_tile_stride: cutlass.Int64,
    v_page_stride: cutlass.Int64,
    k_src_step: cutlass.Uint64,
    v_src_step: cutlass.Uint64,
    page_outer: cutlass.Int32,
    page_inner: cutlass.Int32,
    d_warp: cutlass.Constexpr[int],
):
    """Hoisted-pointer 16B cp.async.cg K+V tile load for 1 warp (d_warp in {32, 64, 128})."""
    k_chunks_per_row = d_warp // 16
    k_s_step = 32 // k_chunks_per_row  # d_warp=32:16, 64:8, 128:4
    k_iters = _BC // k_s_step          # d_warp=32:2,  64:4, 128:8
    v_iters = d_warp // 16             # v_d_step = 16 -> +512 B/iter

    slot = cutlass.Int32(ldg32_nc(bt_row_base + cutlass.Uint64(cutlass.Int64(page_outer) << cutlass.Int64(2))))

    k_src = k_thread_base + cutlass.Uint64(
        cutlass.Int64(slot) * k_page_stride + cutlass.Int64(page_inner) * k_tile_stride
    )
    if cutlass.const_expr(d_warp <= 64):
        k_dst = k_dst0
        for _ in cutlass.range_constexpr(k_iters):
            _cp_async_cg_16_u32(k_dst, k_src)
            k_dst = k_dst + cutlass.Uint32(512)
            k_src = k_src + k_src_step
    else:
        # d_warp == 128: k_s0 in 0..3 (bit 2 == 0) and k_stage_base % 1024 == 0 -> XOR bit 6 + ki*512 is exact
        k_dst_odd = k_dst0 ^ cutlass.Uint32(64)
        for ki in cutlass.range_constexpr(k_iters):
            if cutlass.const_expr((ki & 1) == 0):
                _cp_async_cg_16_u32(k_dst0 + cutlass.Uint32(ki * 512), k_src)
            else:
                _cp_async_cg_16_u32(k_dst_odd + cutlass.Uint32(ki * 512), k_src)
            k_src = k_src + k_src_step

    v_src = v_thread_base + cutlass.Uint64(
        cutlass.Int64(slot) * v_page_stride + cutlass.Int64(page_inner << cutlass.Int32(5))
    )
    v_dst = v_dst0
    for _ in cutlass.range_constexpr(v_iters):
        _cp_async_cg_16_u32(v_dst, v_src)
        v_dst = v_dst + cutlass.Uint32(512)
        v_src = v_src + v_src_step


@dsl_user_op
def _softmax_pair_to_fp8_ord(
    s00: cutlass.Float32,
    s01: cutlass.Float32,
    s10: cutlass.Float32,
    s11: cutlass.Float32,
    m: cutlass.Float32,
    eff_scale: cutlass.Float32,
    lsum0: cutlass.Float32,
    lsum1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Ordered unfolded softmax for 2 adjacent pairs: p = ex2((s - m) * eff_scale + 8.0),
    accumulates into (lsum0, lsum1), and packs 4 e4m3fn bytes into 1 u32 with zero live d/e/p/neg_m/p_bias regs.
    """
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, f32, f32)>"),
        [
            cutlass.Float32(s00).ir_value(loc=loc, ip=ip),
            cutlass.Float32(s01).ir_value(loc=loc, ip=ip),
            cutlass.Float32(s10).ir_value(loc=loc, ip=ip),
            cutlass.Float32(s11).ir_value(loc=loc, ip=ip),
            cutlass.Float32(m).ir_value(loc=loc, ip=ip),
            cutlass.Float32(eff_scale).ir_value(loc=loc, ip=ip),
            cutlass.Float32(lsum0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(lsum1).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p_ninf;\n"
        "  .reg .f32 nm, e0, e1, p0, p1, p2, p3;\n"
        "  .reg .b16 lo, hi;\n"
        "  .reg .b64 pm, psc, pb, ps, pd, pe, pp, pl;\n"
        "  setp.eq.f32 p_ninf, $7, 0fFF800000;\n"
        "  neg.f32 nm, $7;\n"
        "  selp.f32 nm, 0f00000000, nm, p_ninf;\n"
        "  mov.b64 pm, {nm, nm};\n"
        "  mov.b64 psc, {$8, $8};\n"
        "  mov.b64 pb, 0x4100000041000000;\n"
        "  mov.b64 ps, {$3, $4};\n"
        "  add.rn.f32x2 pd, ps, pm;\n"
        "  fma.rn.f32x2 pe, pd, psc, pb;\n"
        "  mov.b64 {e0, e1}, pe;\n"
        "  ex2.approx.ftz.f32 p0, e0;\n"
        "  ex2.approx.ftz.f32 p1, e1;\n"
        "  mov.b64 ps, {$5, $6};\n"
        "  add.rn.f32x2 pd, ps, pm;\n"
        "  fma.rn.f32x2 pe, pd, psc, pb;\n"
        "  mov.b64 {e0, e1}, pe;\n"
        "  ex2.approx.ftz.f32 p2, e0;\n"
        "  ex2.approx.ftz.f32 p3, e1;\n"
        "  mov.b64 pl, {$9, $10};\n"
        "  mov.b64 pp, {p0, p1};\n"
        "  add.rn.f32x2 pl, pl, pp;\n"
        "  mov.b64 pp, {p2, p3};\n"
        "  add.rn.f32x2 pl, pl, pp;\n"
        "  mov.b64 {$1, $2}, pl;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, p1, p0;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, p3, p2;\n"
        "  mov.b32 $0, {lo, hi};\n"
        "}",
        "=r,=f,=f,f,f,f,f,f,f,f,f",
        has_side_effects=True,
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
def _mask_smem_16_u32(
    smem_addr: cutlass.Uint32,
    m0: cutlass.Uint32,
    m1: cutlass.Uint32,
    m2: cutlass.Uint32,
    m3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Mask 16 consecutive 16B-aligned SMEM bytes in-place (ld/and/st v4.u32)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(m0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(m1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(m2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(m3).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .u32 v0, v1, v2, v3;\n"
        "  ld.shared.v4.u32 {v0, v1, v2, v3}, [$0];\n"
        "  and.b32 v0, v0, $1;\n"
        "  and.b32 v1, v1, $2;\n"
        "  and.b32 v2, v2, $3;\n"
        "  and.b32 v3, v3, $4;\n"
        "  st.shared.v4.u32 [$0], {v0, v1, v2, v3};\n"
        "}",
        "r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _v_tail_mask_word(rem: cutlass.Int32) -> cutlass.Uint32:
    """Byte mask keeping valid FP8 lanes [0..rem-1] in a 4-byte MMA B-fragment word."""
    m = cutlass.Uint32(0xFFFFFFFF)
    if rem <= cutlass.Int32(0):
        m = cutlass.Uint32(0)
    elif rem == cutlass.Int32(1):
        m = cutlass.Uint32(0x000000FF)
    elif rem == cutlass.Int32(2):
        m = cutlass.Uint32(0x0000FFFF)
    elif rem == cutlass.Int32(3):
        m = cutlass.Uint32(0x00FFFFFF)
    return m


@cute.jit
def _zero_v_tile_tail_smem_warp(
    v_dst0: cutlass.Uint32,
    valid_kv: cutlass.Int32,
    lane: cutlass.Int32,
    d_warp: cutlass.Constexpr[int],
):
    """Zero out-of-range FP8 V tail bytes (col >= valid_kv) in a warp-private (d_warp, 32) swizzled SMEM tile."""
    k0 = (lane & cutlass.Int32(1)) << cutlass.Int32(4)
    m0 = _v_tail_mask_word(valid_kv - k0)
    m1 = _v_tail_mask_word(valid_kv - (k0 + cutlass.Int32(4)))
    m2 = _v_tail_mask_word(valid_kv - (k0 + cutlass.Int32(8)))
    m3 = _v_tail_mask_word(valid_kv - (k0 + cutlass.Int32(12)))
    v_iters = d_warp // 16
    for vi in cutlass.range(0, v_iters, 1, unroll=1):
        _mask_smem_16_u32(v_dst0 + cutlass.Uint32(vi << cutlass.Int32(9)), m0, m1, m2, m3)
