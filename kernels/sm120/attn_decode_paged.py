"""SM120 (RTX 5090 / sm_120a) CuTe-DSL MXFP8 paged-KV single-token decode kernels (Round 3).

AOT-compiled to .o/.cubin with --enable-tvm-ffi and use_tvm_ffi_env_stream=True.
CTA-Cooperative architecture (1 work unit per CTA -> 100% SM utilization across all 170 SMs):
  - D=32  : 2-warp strided Split-KV, Bc=32, stages=3, zero-SMEM P (12.0 KiB smem, 4+ CTAs/SM)
  - D=64  : 2-warp strided Split-KV, Bc=32, stages=3, zero-SMEM P (24.0 KiB smem, 4 CTAs/SM)
  - D=128 : 2-warp strided Split-KV, Bc=32, stages=3, zero-SMEM P (48.0 KiB smem, 2 CTAs/SM)
  - D=256 : 2-warp Split-D (d0..127 / d128..255), Bc=32, stages=3, register-resident Q (zero s_Q!),
            aliased zero-extra-SMEM S exchange (48.0 KiB smem, 2 CTAs/SM -> 4 warps/SM, 2x DRAM MLP)

Round-3 SM120 optimizations (100% lossless):
  - D=256 2-warp Split-D: halves Q/K/V/pv_acc per warp to D=128 footprint (REG 255 -> ~170,
    zero s_Q SMEM, zero Q ldmatrix, 3-stage pipeline with 1 CTA barrier/tile, 2x DRAM MLP,
    zero epilogue cross-warp KV reduction, parallel 2-warp O / O_partial stores)
  - Vectorized 2-warp parallel fused Split-K reduction:
      * Coalesced 64-bit st.global.v2.f32 O_partial writes (skip empty splits)
      * Parallel lane atomic_add across all GQA heads in 1 warp op + self-resetting sync_counter
        (has_sync == 2 eliminates per-call sync_counter.zero_() kernel in DecodePagedPlan)
      * 32-lane cooperative M_partial/L_partial warp-shuffle reduction + ballot active-split mask
      * 4-way (D=128/256) / 2-way (D=32/64) unrolled 128-bit ld.global.cg.v4.f32 O_partial
        accumulation with Blackwell fma.rn.f32x2 + hoisted V_chan_scale loads + stg64_u32 BF16 out

Never add `from __future__ import annotations` in this module.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    ldg32_nc,
    ldmatrix_x4,
    lds32,
    lds_f32,
    stg64_u32,
    sts32,
    sts_f32,
)
from kernels.common.mma_sm120 import (
    ex2_approx_f32,
    f32_to_bf16_u16,
    f32x2_to_bf16x2,
    mma_m16n8k32_fp8_f32,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import (
    add_rn_f32x2,
    byte_perm,
    div_rn_f32,
    fma_rn_f32x2,
    fmax_f32,
    mul_rn_f32,
    mul_rn_f32x2,
    shfl_bfly_f32,
    u32_as_float,
)
from kernels.common.sync import (
    pdl_launch_dependents_fence,
    pdl_wait_fence,
    sync_warp,
)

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


@cute.kernel
def _mxfp8_decode_paged_kernel(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    block_table: cute.Tensor,
    seq_lens: cute.Tensor,
    O_u16: cute.Tensor,
    M_partial: cute.Tensor,
    L_partial: cute.Tensor,
    O_partial: cute.Tensor,
    sync_counter: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    num_splits: cutlass.Int32,
    target_counter: cutlass.Int32,
    has_sync: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    pdl: cutlass.Int32,
    work_table: cute.Tensor,
    plan_header: cute.Tensor,
    partial_stride: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    stages: cutlass.Constexpr[int],
    use_plan: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    if pdl != cutlass.Int32(0):
        pdl_wait_fence()

    # D=256 uses 2-warp Split-D (each warp owns d_warp=128); D=32/64/128 use 2-warp strided Split-KV.
    split_d = head_dim == 256
    d_warp = head_dim // 2 if split_d else head_dim
    kv_step = 1 if split_d else num_warps

    n_kblk_total = head_dim // 32
    n_kblk_warp = d_warp // 32
    n_qk_tiles = _BC // 8
    n_qk_pairs = n_qk_tiles // 2
    n_pv_tiles_warp = d_warp // 8
    n_pv_pairs_warp = n_pv_tiles_warp // 2

    stage_k_bytes = _BC * d_warp
    stage_v_bytes = d_warp * _BC
    total_k_bytes = num_warps * stages * stage_k_bytes
    total_v_bytes = num_warps * stages * stage_v_bytes

    # Zero-SMEM Q & zero-SMEM P & aliased scratch in s_K:
    # D=32: 12 KiB; D=64: 24 KiB; D=128: 48 KiB (2 CTAs/SM); D=256: 48 KiB (stages=3, 2 CTAs/SM) or 32 KiB (stages=2, 3 CTAs/SM).
    smem = cutlass.utils.SmemAllocator()
    s_K = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((total_k_bytes,)), byte_alignment=1024)
    s_V = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((total_v_bytes,)), byte_alignment=1024)

    s_K_base = cutlass.Uint32(s_K.iterator.toint())
    s_V_base = cutlass.Uint32(s_V.iterator.toint())
    v_k_delta = s_V_base - s_K_base

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    row = lane >> cutlass.Int32(2)
    tid_g = lane & cutlass.Int32(3)

    gqa_group = num_q_heads // num_kv_heads
    page_bc_ratio = page_size >> cutlass.Int32(5)
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    eff_scale_log2 = softmax_scale_log2
    if softmax_scale_log2 == cutlass.Float32(0.0):
        eff_scale_log2 = cutlass.Float32(1.0)

    is_active_cta = cutlass.Int32(0)
    b = cutlass.Int32(0)
    h_kv = cutlass.Int32(0)
    g_base = cutlass.Int32(0)
    seq_len = cutlass.Int32(0)
    n_kv_tiles_total = cutlass.Int32(0)
    kv_tile_start = cutlass.Int32(0)
    kv_tile_end = cutlass.Int32(0)
    n_kv_tiles = cutlass.Int32(0)
    split_id = cutlass.Int32(0)
    active_splits = cutlass.Int32(1)

    if cutlass.const_expr(use_plan):
        total_ctas = plan_header[cutlass.Int32(0)]
        if bidx < total_ctas:
            wt_addr = cutlass.Uint64(work_table.iterator.toint()) + cutlass.Uint64(cutlass.Int64(bidx) << cutlass.Int64(4))
            w0, w1, w2, _w3 = _ldg128_nc_u32(wt_addr)
            b = cutlass.Int32(w0 & cutlass.Uint32(0xFFFF))
            h_kv = cutlass.Int32((w0 >> cutlass.Uint32(16)) & cutlass.Uint32(0xFF))
            q_grp = cutlass.Int32((w0 >> cutlass.Uint32(24)) & cutlass.Uint32(0xFF))
            g_base = q_grp << cutlass.Int32(4)
            kv_tile_start = cutlass.Int32(w1 & cutlass.Uint32(0xFFFF))
            kv_tile_end = cutlass.Int32((w1 >> cutlass.Uint32(16)) & cutlass.Uint32(0xFFFF))
            n_kv_tiles = kv_tile_end - kv_tile_start
            split_id = cutlass.Int32(w2 & cutlass.Uint32(0xFFFF))
            active_splits = cutlass.Int32((w2 >> cutlass.Uint32(16)) & cutlass.Uint32(0xFFFF))
            seq_len = seq_lens[b]
            if seq_len > cutlass.Int32(0):
                n_kv_tiles_total = (seq_len + cutlass.Int32(_BC - 1)) >> cutlass.Int32(5)
            is_active_cta = cutlass.Int32(1)
    else:
        q_groups_per_kv = (gqa_group + cutlass.Int32(15)) >> cutlass.Int32(4)
        total_wu = batch * num_kv_heads * q_groups_per_kv
        wu_id = bidx
        split_id = bidy
        if wu_id < total_wu and split_id < num_splits:
            bh = wu_id // q_groups_per_kv
            q_grp = wu_id - bh * q_groups_per_kv
            b = bh // num_kv_heads
            h_kv = bh - b * num_kv_heads
            g_base = q_grp << cutlass.Int32(4)
            seq_len = seq_lens[b]
            if seq_len > cutlass.Int32(0):
                n_kv_tiles_total = (seq_len + cutlass.Int32(_BC - 1)) >> cutlass.Int32(5)
            # Under self-resetting fused sync (has_sync == 2): enforce >= 4 KV tiles (128 tokens) per active split
            # so short requests (seq_len <= 224) and padded slots (seq_len == 0) collapse to 1 split (zero partials/atomics)
            # and empty splits >= active_splits exit immediately.
            active_splits = num_splits
            if has_sync == cutlass.Int32(2):
                max_useful = n_kv_tiles_total >> cutlass.Int32(2)
                if max_useful <= cutlass.Int32(1):
                    active_splits = cutlass.Int32(1)
                elif max_useful < num_splits:
                    active_splits = max_useful
            if has_sync != cutlass.Int32(2) or split_id < active_splits:
                is_active_cta = cutlass.Int32(1)
                if n_kv_tiles_total > cutlass.Int32(0):
                    if has_sync == cutlass.Int32(2):
                        q_tiles = n_kv_tiles_total // active_splits
                        r_tiles = n_kv_tiles_total - q_tiles * active_splits
                        if split_id < r_tiles:
                            n_kv_tiles = q_tiles + cutlass.Int32(1)
                            kv_tile_start = split_id * n_kv_tiles
                        else:
                            n_kv_tiles = q_tiles
                            kv_tile_start = r_tiles * (q_tiles + cutlass.Int32(1)) + (split_id - r_tiles) * q_tiles
                        kv_tile_end = kv_tile_start + n_kv_tiles
                    else:
                        tiles_per_split = (n_kv_tiles_total + num_splits - cutlass.Int32(1)) // num_splits
                        kv_tile_start = split_id * tiles_per_split
                        kv_tile_end = kv_tile_start + tiles_per_split
                        if kv_tile_end > n_kv_tiles_total:
                            kv_tile_end = n_kv_tiles_total
                        if kv_tile_start > n_kv_tiles_total:
                            kv_tile_start = n_kv_tiles_total
                        n_kv_tiles = kv_tile_end - kv_tile_start

    if True:
        if is_active_cta != cutlass.Int32(0):

            # Per-warp tile count: Split-D shares every tile (step=1); Split-KV strides (step=2)
            warp_tiles = n_kv_tiles
            my_first_tile = kv_tile_start
            if cutlass.const_expr(not split_d):
                my_first_tile = kv_tile_start + warp
                warp_tiles = cutlass.Int32(0)
                if n_kv_tiles > warp:
                    warp_tiles = (n_kv_tiles + cutlass.Int32(1) - warp) >> cutlass.Int32(1)

            # Stage ring base and stride (Split-D uses stage-major [stages, 2, 4096]; Split-KV uses warp-major [2, stages, stage_k_bytes])
            warp_k_base = s_K_base + cutlass.Uint32(warp * cutlass.Int32(stages * stage_k_bytes))
            stage_stride_u32 = cutlass.Uint32(stage_k_bytes)
            peer_delta = cutlass.Uint32(0)
            if cutlass.const_expr(split_d):
                warp_k_base = s_K_base + cutlass.Uint32(warp * cutlass.Int32(stage_k_bytes))
                stage_stride_u32 = cutlass.Uint32(num_warps * stage_k_bytes)
                peer_delta = cutlass.Uint32(stage_k_bytes)
                if warp != cutlass.Int32(0):
                    peer_delta = cutlass.Uint32(0x100000000 - stage_k_bytes)

            # Loop-invariant ldmatrix.x4 coordinates
            b_r16 = (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
            b_c32 = (lane & cutlass.Int32(8)) << cutlass.Int32(1)
            k_base0 = _swizzle_off(b_r16, b_c32, d_warp)
            v_base0 = _swizzle_off(b_r16, b_c32, _BC)

            # Register-resident Q fragment for all D in {32, 64, 128, 256} (max 16 u32 regs/thread)
            qfrag = cute.make_rmem_tensor(cute.make_layout((n_kblk_warp, 4), stride=(4, 1)), cutlass.Uint32)
            q_m_lo = g_base + row
            q_m_hi = q_m_lo + cutlass.Int32(8)
            q_hq_lo = h_kv * gqa_group + q_m_lo
            q_hq_hi = q_hq_lo + cutlass.Int32(8)
            Q_batch_u32 = cutlass.Int64(b) * cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 4)
            d_off_u32 = cutlass.Int64(0)
            if cutlass.const_expr(split_d):
                d_off_u32 = cutlass.Int64(warp * cutlass.Int32(d_warp // 4))
            q_lo_off = Q_batch_u32 + cutlass.Int64(q_hq_lo) * cutlass.Int64(head_dim // 4) + d_off_u32
            q_hi_off = Q_batch_u32 + cutlass.Int64(q_hq_hi) * cutlass.Int64(head_dim // 4) + d_off_u32
            for kb in cutlass.range_constexpr(n_kblk_warp):
                k4_lo = cutlass.Int64(kb * 8) + cutlass.Int64(tid_g)
                k4_hi = k4_lo + cutlass.Int64(4)
                q0 = cutlass.Uint32(0)
                q2 = cutlass.Uint32(0)
                if q_m_lo < gqa_group:
                    q0 = Q_u32[q_lo_off + k4_lo]
                    q2 = Q_u32[q_lo_off + k4_hi]
                q1 = cutlass.Uint32(0)
                q3 = cutlass.Uint32(0)
                if q_m_hi < gqa_group:
                    q1 = Q_u32[q_hi_off + k4_lo]
                    q3 = Q_u32[q_hi_off + k4_hi]
                qfrag[kb, 0] = q0
                qfrag[kb, 1] = q1
                qfrag[kb, 2] = q2
                qfrag[kb, 3] = q3

            # Vectorized Q scales [B, H_kv, D/32] and global K channel scales [H_kv, D/32] (1 word/warp for all D!)
            scale_warp_off = cutlass.Int64(0)
            if cutlass.const_expr(split_d):
                scale_warp_off = cutlass.Int64(warp * cutlass.Int32(n_kblk_warp))
            Qs_addr = cutlass.Uint64(Qs_u8.iterator.toint()) + cutlass.Uint64(
                (cutlass.Int64(b) * cutlass.Int64(num_kv_heads) + cutlass.Int64(h_kv)) * cutlass.Int64(n_kblk_total)
                + scale_warp_off
            )
            Ksc_addr = cutlass.Uint64(K_chan_scale_u8.iterator.toint()) + cutlass.Uint64(
                cutlass.Int64(h_kv) * cutlass.Int64(n_kblk_total) + scale_warp_off
            )
            if cutlass.const_expr(d_warp == 32):
                qs_word = _ldg_nc_u8(Qs_addr)
                ks_word = _ldg_nc_u8(Ksc_addr)
            elif cutlass.const_expr(d_warp == 64):
                qs_word = _ldg_nc_u16(Qs_addr)
                ks_word = _ldg_nc_u16(Ksc_addr)
            else:
                qs_word = ldg32_nc(Qs_addr)
                ks_word = ldg32_nc(Ksc_addr)

            # Hoisted K/V pool thread bases, strides, and block_table row pointer
            k_chunks_per_row = d_warp // 16
            k_s_step = 32 // k_chunks_per_row
            k_s0 = lane // cutlass.Int32(k_chunks_per_row)
            k_d0 = (lane & cutlass.Int32(k_chunks_per_row - 1)) << cutlass.Int32(4)
            k_dst_rel = cutlass.Uint32(_swizzle_off(k_s0, k_d0, d_warp))

            v_d0 = lane >> cutlass.Int32(1)
            v_s0 = (lane & cutlass.Int32(1)) << cutlass.Int32(4)
            v_dst_rel = cutlass.Uint32(_swizzle_off(v_d0, v_s0, _BC))

            d_off_warp = cutlass.Int32(0)
            if cutlass.const_expr(split_d):
                d_off_warp = warp * cutlass.Int32(d_warp)

            kv_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(head_dim)
            k_page_stride = cutlass.Int64(page_size) * kv_row_stride
            k_tile_stride = cutlass.Int64(_BC) * kv_row_stride
            k_src_step = cutlass.Uint64(cutlass.Int64(k_s_step) * kv_row_stride)
            k_thread_base = cutlass.Uint64(K_pool_u8.iterator.toint()) + cutlass.Uint64(
                cutlass.Int64(h_kv * cutlass.Int32(head_dim) + d_off_warp)
                + cutlass.Int64(k_s0) * kv_row_stride
                + cutlass.Int64(k_d0)
            )

            v_d_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(page_size)
            v_page_stride = cutlass.Int64(head_dim) * v_d_stride
            v_src_step = cutlass.Uint64(cutlass.Int64(16) * v_d_stride)
            v_thread_base = cutlass.Uint64(V_pool_u8.iterator.toint()) + cutlass.Uint64(
                cutlass.Int64(h_kv) * cutlass.Int64(page_size)
                + cutlass.Int64(d_off_warp + v_d0) * v_d_stride
                + cutlass.Int64(v_s0)
            )
            bt_row_base = cutlass.Uint64(block_table.iterator.toint()) + cutlass.Uint64(
                (cutlass.Int64(b) * cutlass.Int64(max_blocks)) << cutlass.Int64(2)
            )

            s_frag = cute.make_rmem_tensor(cute.make_layout((n_qk_tiles, 4), stride=(4, 1)), cutlass.Float32)
            pv_acc = cute.make_rmem_tensor(cute.make_layout((n_pv_tiles_warp, 4), stride=(4, 1)), cutlass.Float32)
            m_lo = neg_inf
            m_hi = neg_inf
            l_lo = cutlass.Float32(0.0)
            l_hi = cutlass.Float32(0.0)
            for nt in cutlass.range_constexpr(n_pv_tiles_warp):
                pv_acc[nt, 0] = cutlass.Float32(0.0)
                pv_acc[nt, 1] = cutlass.Float32(0.0)
                pv_acc[nt, 2] = cutlass.Float32(0.0)
                pv_acc[nt, 3] = cutlass.Float32(0.0)

            # Incremental division-free page cursor initialized once per warp
            pf_page = cutlass.Int32(0)
            pf_in_tile = cutlass.Int32(0)
            if warp_tiles > cutlass.Int32(0):
                pf_page = my_first_tile // page_bc_ratio
                pf_in_tile = my_first_tile - pf_page * page_bc_ratio

            # 32-bit SMEM stage ring pointers (s_V stage = s_K stage + v_k_delta saves 3 regs)
            k_st_cur = warp_k_base
            k_st_nxt = warp_k_base + stage_stride_u32
            k_st_pf = warp_k_base + stage_stride_u32 + stage_stride_u32

            if cutlass.const_expr(stages == 3):
                if warp_tiles > cutlass.Int32(0):
                    _issue_decode_kv_stage_ptrs(
                        k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, bt_row_base,
                        k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                        pf_page, pf_in_tile, d_warp,
                    )
                    cute.arch.cp_async_commit_group()
                    pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)

                    if cutlass.Int32(1) < warp_tiles:
                        _issue_decode_kv_stage_ptrs(
                            k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                            k_thread_base, v_thread_base, bt_row_base,
                            k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                            pf_page, pf_in_tile, d_warp,
                        )
                        pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_warp()
            else:
                if warp_tiles > cutlass.Int32(0):
                    _issue_decode_kv_stage_ptrs(
                        k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, bt_row_base,
                        k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                        pf_page, pf_in_tile, d_warp,
                    )
                    pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_warp()

            my_it = cutlass.Int32(0)
            kv_tile = my_first_tile
            while my_it < warp_tiles:
                # Prefetch placement:
                # - Split-KV (stages=3): issue pf before QK (warp-private buffers, 0 CTA barriers).
                # - Split-D  (stages=2): issue nxt before QK (barrier at end of prev iter freed nxt).
                # - Split-D  (stages=3): issue pf AFTER the single CTA barrier (guarantees peer done reading pf!).
                if cutlass.const_expr((not split_d) and stages == 3):
                    if my_it + cutlass.Int32(2) < warp_tiles:
                        _issue_decode_kv_stage_ptrs(
                            k_st_pf + k_dst_rel, k_st_pf + v_k_delta + v_dst_rel,
                            k_thread_base, v_thread_base, bt_row_base,
                            k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                            pf_page, pf_in_tile, d_warp,
                        )
                        pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)
                    cute.arch.cp_async_commit_group()
                elif cutlass.const_expr(stages == 2):
                    if my_it + cutlass.Int32(1) < warp_tiles:
                        _issue_decode_kv_stage_ptrs(
                            k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                            k_thread_base, v_thread_base, bt_row_base,
                            k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                            pf_page, pf_in_tile, d_warp,
                        )
                        pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)
                    cute.arch.cp_async_commit_group()

                # Cold-only tail V sanitization BEFORE QK MMA (s_frag dead -> zero register pressure impact!)
                if _warp_any_eq(kv_tile, n_kv_tiles_total - cutlass.Int32(1)) != cutlass.Int32(0):
                    _no_ifcvt_fence()
                    valid_kv = seq_len - (kv_tile << cutlass.Int32(5))
                    if valid_kv < cutlass.Int32(_BC):
                        _zero_v_tile_tail_smem_warp(
                            k_st_cur + v_k_delta + v_dst_rel,
                            valid_kv,
                            lane,
                            d_warp,
                        )
                        sync_warp()

                # QK with OUTER-kb, INNER-np ordering (eliminates accumulator RAW hazards)
                for kb in cutlass.range_constexpr(n_kblk_warp):
                    k_off_kb = k_st_cur + cutlass.Uint32(k_base0 ^ cutlass.Int32((kb & 3) << 5))
                    qa0 = qfrag[kb, 0]
                    qa1 = qfrag[kb, 1]
                    qa2 = qfrag[kb, 2]
                    qa3 = qfrag[kb, 3]
                    for np in cutlass.range_constexpr(n_qk_pairs):
                        b00, b01, b10, b11 = ldmatrix_x4(k_off_kb + cutlass.Uint32(np * 16 * d_warp))
                        nt0 = np * 2
                        nt1 = nt0 + 1
                        if cutlass.const_expr(kb == 0):
                            z0 = cutlass.Float32(0.0)
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qs_word, ks_word,
                                0, 0,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qs_word, ks_word,
                                0, 0,
                            )
                        else:
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3],
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qs_word, ks_word,
                                kb & 3, kb & 3,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3],
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qs_word, ks_word,
                                kb & 3, kb & 3,
                            )

                # Split-D: exchange partial QK logits S = S_0 + S_1 via dead s_K[cur] (zero extra SMEM, 0 bank conflicts)
                if cutlass.const_expr(split_d):
                    sync_warp()  # Order all lanes QK ldmatrix_x4 reads from s_K[cur] before overwriting s_K[cur] (ITS WAR safety)
                    s_lane_off = cutlass.Uint32(lane << cutlass.Int32(3))
                    my_s_base = k_st_cur + s_lane_off
                    for nt in cutlass.range_constexpr(n_qk_tiles):
                        _sts64_f32(my_s_base + cutlass.Uint32(nt * 512), s_frag[nt, 0], s_frag[nt, 1])
                        _sts64_f32(my_s_base + cutlass.Uint32(nt * 512 + 256), s_frag[nt, 2], s_frag[nt, 3])
                    cute.arch.barrier()

                    if cutlass.const_expr(stages == 3):
                        # Both warps finished prev-iter reads from k_st_pf before this barrier -> safe to prefetch now!
                        if my_it + cutlass.Int32(2) < warp_tiles:
                            _issue_decode_kv_stage_ptrs(
                                k_st_pf + k_dst_rel, k_st_pf + v_k_delta + v_dst_rel,
                                k_thread_base, v_thread_base, bt_row_base,
                                k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                                pf_page, pf_in_tile, d_warp,
                            )
                            pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)
                        cute.arch.cp_async_commit_group()

                    peer_s_base = k_st_cur + peer_delta + s_lane_off
                    for nt in cutlass.range_constexpr(n_qk_tiles):
                        ps0, ps1 = _lds64_f32(peer_s_base + cutlass.Uint32(nt * 512))
                        ps2, ps3 = _lds64_f32(peer_s_base + cutlass.Uint32(nt * 512 + 256))
                        s_frag[nt, 0], s_frag[nt, 1] = add_rn_f32x2(s_frag[nt, 0], s_frag[nt, 1], ps0, ps1)
                        s_frag[nt, 2], s_frag[nt, 3] = add_rn_f32x2(s_frag[nt, 2], s_frag[nt, 3], ps2, ps3)

                # Last KV tile tail masking (true warp-uniform branch, zero BRA.DIV: skipped on 98%+ of tiles)
                if _warp_any_eq(kv_tile, n_kv_tiles_total - cutlass.Int32(1)) != cutlass.Int32(0):
                    _no_ifcvt_fence()
                    kc_base = (kv_tile << cutlass.Int32(5)) + (tid_g << cutlass.Int32(1))
                    for nt in cutlass.range_constexpr(n_qk_tiles):
                        kc0 = kc_base + cutlass.Int32(nt * 8)
                        kc1 = kc0 + cutlass.Int32(1)
                        if kc0 >= seq_len:
                            s_frag[nt, 0] = neg_inf
                            s_frag[nt, 2] = neg_inf
                        if kc1 >= seq_len:
                            s_frag[nt, 1] = neg_inf
                            s_frag[nt, 3] = neg_inf

                if softmax_scale_log2 == cutlass.Float32(0.0):
                    _no_ifcvt_fence()
                    for nt in cutlass.range_constexpr(n_qk_tiles):
                        for j in cutlass.range_constexpr(4):
                            if s_frag[nt, j] != neg_inf:
                                s_frag[nt, j] = mul_rn_f32(s_frag[nt, j], cutlass.Float32(0.0))

                # Online softmax (warp-scoped) + true branch rescale skip
                lmax_lo = neg_inf
                lmax_hi = neg_inf
                for nt in cutlass.range_constexpr(n_qk_tiles):
                    lmax_lo = fmax_f32(lmax_lo, fmax_f32(s_frag[nt, 0], s_frag[nt, 1]))
                    lmax_hi = fmax_f32(lmax_hi, fmax_f32(s_frag[nt, 2], s_frag[nt, 3]))
                lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(2)))
                lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(2)))
                lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(1)))
                lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(1)))

                new_max_lo = fmax_f32(m_lo, lmax_lo)
                new_max_hi = fmax_f32(m_hi, lmax_hi)

                alpha_lo = cutlass.Float32(1.0)
                if m_lo != neg_inf and new_max_lo > m_lo:
                    alpha_lo = ex2_approx_f32((m_lo - new_max_lo) * eff_scale_log2)
                alpha_hi = cutlass.Float32(1.0)
                if m_hi != neg_inf and new_max_hi > m_hi:
                    alpha_hi = ex2_approx_f32((m_hi - new_max_hi) * eff_scale_log2)

                m_lo = new_max_lo
                m_hi = new_max_hi

                if _warp_any_ne_one_pair(alpha_lo, alpha_hi) != cutlass.Int32(0):
                    _no_ifcvt_fence()
                    l_lo = l_lo * alpha_lo
                    l_hi = l_hi * alpha_hi
                    for nt in cutlass.range_constexpr(n_pv_tiles_warp):
                        pv_acc[nt, 0], pv_acc[nt, 1] = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], alpha_lo, alpha_lo)
                        pv_acc[nt, 2], pv_acc[nt, 3] = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], alpha_hi, alpha_hi)

                # Unfolded (s - m) * eff_scale_log2 + 8.0 avoids R2-C1 FP32 cancellation at huge |m| & scale=0 NaNs
                lsum_lo0 = cutlass.Float32(0.0)
                lsum_lo1 = cutlass.Float32(0.0)
                lsum_hi0 = cutlass.Float32(0.0)
                lsum_hi1 = cutlass.Float32(0.0)
                u01_lo, lsum_lo0, lsum_lo1 = _softmax_pair_to_fp8_ord(
                    s_frag[0, 0], s_frag[0, 1], s_frag[1, 0], s_frag[1, 1],
                    m_lo, eff_scale_log2, lsum_lo0, lsum_lo1,
                )
                u01_hi, lsum_hi0, lsum_hi1 = _softmax_pair_to_fp8_ord(
                    s_frag[0, 2], s_frag[0, 3], s_frag[1, 2], s_frag[1, 3],
                    m_hi, eff_scale_log2, lsum_hi0, lsum_hi1,
                )
                u23_lo, lsum_lo0, lsum_lo1 = _softmax_pair_to_fp8_ord(
                    s_frag[2, 0], s_frag[2, 1], s_frag[3, 0], s_frag[3, 1],
                    m_lo, eff_scale_log2, lsum_lo0, lsum_lo1,
                )
                u23_hi, lsum_hi0, lsum_hi1 = _softmax_pair_to_fp8_ord(
                    s_frag[2, 2], s_frag[2, 3], s_frag[3, 2], s_frag[3, 3],
                    m_hi, eff_scale_log2, lsum_hi0, lsum_hi1,
                )

                # PV: zero-SMEM register-direct P + paired ldmatrix.x4 on s_V overlapped with lsum reduction
                a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo, u01_hi, u23_lo, u23_hi, lane)
                lsum_lo = lsum_lo0 + lsum_lo1
                lsum_hi = lsum_hi0 + lsum_hi1
                v_base_stage = k_st_cur + v_k_delta + cutlass.Uint32(v_base0)
                for np in cutlass.range_constexpr(n_pv_pairs_warp):
                    b00, b01, b10, b11 = ldmatrix_x4(v_base_stage + cutlass.Uint32(np * 16 * _BC))
                    nt0 = np * 2
                    nt1 = nt0 + 1
                    pv_acc[nt0, 0], pv_acc[nt0, 1], pv_acc[nt0, 2], pv_acc[nt0, 3] = mma_m16n8k32_fp8_f32(
                        pv_acc[nt0, 0], pv_acc[nt0, 1], pv_acc[nt0, 2], pv_acc[nt0, 3],
                        a0, a1, a2, a3,
                        b00, b01,
                    )
                    pv_acc[nt1, 0], pv_acc[nt1, 1], pv_acc[nt1, 2], pv_acc[nt1, 3] = mma_m16n8k32_fp8_f32(
                        pv_acc[nt1, 0], pv_acc[nt1, 1], pv_acc[nt1, 2], pv_acc[nt1, 3],
                        a0, a1, a2, a3,
                        b10, b11,
                    )
                    if cutlass.const_expr(np == 0):
                        lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
                        lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
                    if cutlass.const_expr(np == 1):
                        lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                        lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                        l_lo = l_lo + lsum_lo
                        l_hi = l_hi + lsum_hi

                if cutlass.const_expr(stages == 3):
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_warp()
                    k_tmp = k_st_cur
                    k_st_cur = k_st_nxt
                    k_st_nxt = k_st_pf
                    k_st_pf = k_tmp
                else:
                    cute.arch.cp_async_wait_group(0)
                    if cutlass.const_expr(split_d):
                        cute.arch.barrier()
                    else:
                        cute.arch.sync_warp()
                    k_tmp = k_st_cur
                    k_st_cur = k_st_nxt
                    k_st_nxt = k_tmp

                my_it = my_it + cutlass.Int32(1)
                kv_tile = kv_tile + cutlass.Int32(kv_step)

            if cutlass.const_expr(stages == 3):
                if warp_tiles > cutlass.Int32(0):
                    cute.arch.cp_async_wait_group(0)

            # CTA-cooperative 2-warp reduction in aliased s_K (ONLY for Split-KV D=32/64/128; Split-D needs none!)
            if cutlass.const_expr(not split_d):
                cute.arch.barrier()
                if warp == cutlass.Int32(1):
                    if tid_g == cutlass.Int32(0):
                        sts_f32(s_K_base + cutlass.Uint32(row << cutlass.Int32(2)), m_lo)
                        sts_f32(s_K_base + cutlass.Uint32((row + cutlass.Int32(8)) << cutlass.Int32(2)), m_hi)
                        sts_f32(s_K_base + cutlass.Uint32(64 + (row << cutlass.Int32(2))), l_lo)
                        sts_f32(s_K_base + cutlass.Uint32(64 + ((row + cutlass.Int32(8)) << cutlass.Int32(2))), l_hi)
                    lane_off = s_K_base + cutlass.Uint32(128) + cutlass.Uint32(lane << cutlass.Int32(2))
                    for nt in cutlass.range_constexpr(n_pv_tiles_warp):
                        off = lane_off + cutlass.Uint32(nt * 512)
                        sts_f32(off, pv_acc[nt, 0])
                        sts_f32(off + cutlass.Uint32(128), pv_acc[nt, 1])
                        sts_f32(off + cutlass.Uint32(256), pv_acc[nt, 2])
                        sts_f32(off + cutlass.Uint32(384), pv_acc[nt, 3])
                cute.arch.barrier()

                if warp == cutlass.Int32(0):
                    m1_lo = lds_f32(s_K_base + cutlass.Uint32(row << cutlass.Int32(2)))
                    m1_hi = lds_f32(s_K_base + cutlass.Uint32((row + cutlass.Int32(8)) << cutlass.Int32(2)))
                    l1_lo = lds_f32(s_K_base + cutlass.Uint32(64 + (row << cutlass.Int32(2))))
                    l1_hi = lds_f32(s_K_base + cutlass.Uint32(64 + ((row + cutlass.Int32(8)) << cutlass.Int32(2))))

                    m_new_lo = fmax_f32(m_lo, m1_lo)
                    a0_lo = _merge_alpha_gtu_f32(l_lo, m_lo, m_new_lo, eff_scale_log2)
                    a1_lo = _merge_alpha_gtu_f32(l1_lo, m1_lo, m_new_lo, eff_scale_log2)
                    m_lo = m_new_lo
                    l_lo = l_lo * a0_lo + l1_lo * a1_lo

                    m_new_hi = fmax_f32(m_hi, m1_hi)
                    a0_hi = _merge_alpha_gtu_f32(l_hi, m_hi, m_new_hi, eff_scale_log2)
                    a1_hi = _merge_alpha_gtu_f32(l1_hi, m1_hi, m_new_hi, eff_scale_log2)
                    m_hi = m_new_hi
                    l_hi = l_hi * a0_hi + l1_hi * a1_hi

                    lane_off = s_K_base + cutlass.Uint32(128) + cutlass.Uint32(lane << cutlass.Int32(2))
                    for nt in cutlass.range_constexpr(n_pv_tiles_warp):
                        off = lane_off + cutlass.Uint32(nt * 512)
                        o1_0 = lds_f32(off)
                        o1_1 = lds_f32(off + cutlass.Uint32(128))
                        o1_2 = lds_f32(off + cutlass.Uint32(256))
                        o1_3 = lds_f32(off + cutlass.Uint32(384))
                        pv_acc[nt, 0] = pv_acc[nt, 0] * a0_lo + o1_0 * a1_lo
                        pv_acc[nt, 1] = pv_acc[nt, 1] * a0_lo + o1_1 * a1_lo
                        pv_acc[nt, 2] = pv_acc[nt, 2] * a0_hi + o1_2 * a1_hi
                        pv_acc[nt, 3] = pv_acc[nt, 3] * a0_hi + o1_3 * a1_hi

            # Epilogue: Split-D writes O / O_partial with BOTH warps in parallel; Split-KV writes with warp 0.
            m_row_lo = g_base + row
            m_row_hi = m_row_lo + cutlass.Int32(8)
            h_q_lo = h_kv * gqa_group + m_row_lo
            h_q_hi = h_q_lo + cutlass.Int32(8)
            Vsc_base = cutlass.Int64(h_kv) * cutlass.Int64(head_dim)
            vsc_gmem_base = cutlass.Uint64(V_chan_scale_f32.iterator.toint()) + cutlass.Uint64(Vsc_base << cutlass.Int64(2))

            if active_splits == cutlass.Int32(1):
                do_write = cutlass.Int32(1)
                if cutlass.const_expr(not split_d):
                    if warp != cutlass.Int32(0):
                        do_write = cutlass.Int32(0)
                if do_write != cutlass.Int32(0):
                    inv_l_lo = _inv_l_gtu_f32(cutlass.Float32(1.0), l_lo)
                    inv_l_hi = _inv_l_gtu_f32(cutlass.Float32(1.0), l_hi)

                    o_lo_base = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_lo)) * cutlass.Int64(head_dim)
                    o_hi_base = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_hi)) * cutlass.Int64(head_dim)
                    for nt in cutlass.range_constexpr(n_pv_tiles_warp):
                        n_col = d_off_warp + cutlass.Int32(nt * 8) + (tid_g << cutlass.Int32(1))
                        vs0, vs1 = _ldg64_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(n_col) << cutlass.Int64(2)))
                        if m_row_lo < gqa_group:
                            s0, s1 = mul_rn_f32x2(inv_l_lo, inv_l_lo, vs0, vs1)
                            o0, o1 = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], s0, s1)
                            _st_global_u32(O_u16.iterator + o_lo_base + cutlass.Int64(n_col), f32x2_to_bf16x2(o0, o1))
                        if m_row_hi < gqa_group:
                            s2, s3 = mul_rn_f32x2(inv_l_hi, inv_l_hi, vs0, vs1)
                            o2, o3 = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], s2, s3)
                            _st_global_u32(O_u16.iterator + o_hi_base + cutlass.Int64(n_col), f32x2_to_bf16x2(o2, o3))
            else:
                split_base = cutlass.Int32(0)
                if cutlass.const_expr(use_plan):
                    split_base = work_table[(cutlass.Int64(bidx) << cutlass.Int64(2)) + cutlass.Int64(3)]
                    off_lo = cutlass.Int64(h_q_lo) * cutlass.Int64(partial_stride) + cutlass.Int64(split_base + split_id)
                    off_hi = cutlass.Int64(h_q_hi) * cutlass.Int64(partial_stride) + cutlass.Int64(split_base + split_id)
                else:
                    off_lo = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_lo)) * cutlass.Int64(num_splits) + cutlass.Int64(split_id)
                    off_hi = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_hi)) * cutlass.Int64(num_splits) + cutlass.Int64(split_id)
                if warp == cutlass.Int32(0):
                    if m_row_lo < gqa_group and tid_g == cutlass.Int32(0):
                        m_lo_out = m_lo
                        if has_sync == cutlass.Int32(0):
                            m_lo_out = neg_inf
                            if m_lo != neg_inf:
                                m_lo_out = m_lo * softmax_scale_log2
                        M_partial[off_lo] = m_lo_out
                        L_partial[off_lo] = l_lo * cutlass.Float32(_INV_P_SCALE_F32)
                    if m_row_hi < gqa_group and tid_g == cutlass.Int32(0):
                        m_hi_out = m_hi
                        if has_sync == cutlass.Int32(0):
                            m_hi_out = neg_inf
                            if m_hi != neg_inf:
                                m_hi_out = m_hi * softmax_scale_log2
                        M_partial[off_hi] = m_hi_out
                        L_partial[off_hi] = l_hi * cutlass.Float32(_INV_P_SCALE_F32)

                # Vectorized 64-bit st.global.v2.f32 O_partial writes (skip empty splits when fused sync active)
                do_op_write = cutlass.Int32(1)
                if n_kv_tiles == cutlass.Int32(0) and has_sync != cutlass.Int32(0):
                    do_op_write = cutlass.Int32(0)
                if cutlass.const_expr(not split_d):
                    if warp != cutlass.Int32(0):
                        do_op_write = cutlass.Int32(0)
                if do_op_write != cutlass.Int32(0):
                    op_gmem_base = cutlass.Uint64(O_partial.iterator.toint())
                    o_part_lo_addr = op_gmem_base + cutlass.Uint64((off_lo * cutlass.Int64(head_dim)) << cutlass.Int64(2))
                    o_part_hi_addr = op_gmem_base + cutlass.Uint64((off_hi * cutlass.Int64(head_dim)) << cutlass.Int64(2))
                    for nt in cutlass.range_constexpr(n_pv_tiles_warp):
                        n_col_b = cutlass.Uint64(cutlass.Int64(d_off_warp + cutlass.Int32(nt * 8) + (tid_g << cutlass.Int32(1))) << cutlass.Int64(2))
                        if m_row_lo < gqa_group:
                            _stg64_noalloc_f32(o_part_lo_addr + n_col_b, pv_acc[nt, 0], pv_acc[nt, 1])
                        if m_row_hi < gqa_group:
                            _stg64_noalloc_f32(o_part_hi_addr + n_col_b, pv_acc[nt, 2], pv_acc[nt, 3])

                # Fused 2-warp parallel last-CTA atomic reduction across all num_splits splits
                if has_sync != cutlass.Int32(0):
                    # CTA-scope barrier orders warp 1's partial writes before warp 0's atom.acq_rel.gpu
                    # (PTX cumulativity: atom.acq_rel.gpu emits MEMBAR.ALL.GPU release + CCTL.IVALL acquire).
                    cute.arch.barrier()

                    g_end = gqa_group - g_base
                    if g_end > cutlass.Int32(16):
                        g_end = cutlass.Int32(16)

                    # Single atomic_add per work-unit (b, h_kv, q_grp) on lane 0: 8x-16x less L2 atomic contention
                    # than per-head atomics (all g_end heads in this work-unit are produced together by the same CTA).
                    if tidx == cutlass.Int32(0):
                        h_q_base = h_kv * gqa_group + g_base
                        bhq_base = cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_base)
                        prev = cute.arch.atomic_add(
                            sync_counter.iterator + bhq_base,
                            cutlass.Int32(1),
                            sem="acq_rel",
                            scope="gpu",
                        )
                        sync_target = target_counter
                        if has_sync == cutlass.Int32(2):
                            sync_target = active_splits
                        is_winner = cutlass.Uint32(0)
                        if prev + cutlass.Int32(1) == sync_target:
                            is_winner = cutlass.Uint32(1)
                            if has_sync == cutlass.Int32(2):
                                _stg_noalloc_s32(sync_counter.iterator + bhq_base, cutlass.Int32(0))
                        sts32(s_K_base, is_winner)
                    cute.arch.barrier()
                    is_winner_cta = lds32(s_K_base)

                    if is_winner_cta != cutlass.Uint32(0):
                        eff_scale_red = softmax_scale_log2
                        if softmax_scale_log2 == cutlass.Float32(0.0):
                            eff_scale_red = cutlass.Float32(1.0)
                        mp_gmem_base = cutlass.Uint64(M_partial.iterator.toint())
                        lp_gmem_base = cutlass.Uint64(L_partial.iterator.toint())
                        op_gmem_base = cutlass.Uint64(O_partial.iterator.toint())
                        ou_gmem_base = cutlass.Uint64(O_u16.iterator.toint())

                        # Hoist V_chan_scale_f32 loads ONCE per warp (shared across all Q heads in GQA group)
                        vsc0 = cutlass.Float32(0.0)
                        vsc1 = cutlass.Float32(0.0)
                        vsc2 = cutlass.Float32(0.0)
                        vsc3 = cutlass.Float32(0.0)
                        vsc4 = cutlass.Float32(0.0)
                        vsc5 = cutlass.Float32(0.0)
                        vsc6 = cutlass.Float32(0.0)
                        vsc7 = cutlass.Float32(0.0)
                        if cutlass.const_expr(head_dim == 256):
                            vsc0, vsc1, vsc2, vsc3 = _ldg128_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(4)))
                            vsc4, vsc5, vsc6, vsc7 = _ldg128_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(512) + (cutlass.Int64(lane) << cutlass.Int64(4))))
                        elif cutlass.const_expr(head_dim == 128):
                            vsc0, vsc1, vsc2, vsc3 = _ldg128_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(4)))
                        elif cutlass.const_expr(head_dim == 64):
                            vsc0, vsc1 = _ldg64_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(3)))
                        else:
                            vsc0 = _ldg_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(2)))

                        # 2 warps reduce even/odd Q heads in parallel
                        g_off = warp
                        while g_off < g_end:
                            h_q = h_kv * gqa_group + g_base + g_off
                            bhq_idx = cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q)
                            if cutlass.const_expr(use_plan):
                                off_bhq = cutlass.Int64(h_q) * cutlass.Int64(partial_stride) + cutlass.Int64(split_base)
                            else:
                                off_bhq = bhq_idx * cutlass.Int64(num_splits)
                            m_row_addr = mp_gmem_base + cutlass.Uint64(off_bhq << cutlass.Int64(2))
                            l_row_addr = lp_gmem_base + cutlass.Uint64(off_bhq << cutlass.Int64(2))
                            o_row_part_addr = op_gmem_base + cutlass.Uint64((off_bhq * cutlass.Int64(head_dim)) << cutlass.Int64(2))

                            # Pass 1: 32-lane coalesced M_partial max + overlap first-32 L_partial load (1 round-trip for sp<=32!)
                            red_splits = active_splits
                            mk0 = neg_inf
                            lk0 = cutlass.Float32(0.0)
                            if lane < red_splits:
                                mk0 = _ldg_f32(m_row_addr + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(2)))
                                lk0 = _ldg_f32(l_row_addr + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(2)))
                            m_lane = mk0
                            sk_base = cutlass.Int32(32)
                            while sk_base < red_splits:
                                sk = sk_base + lane
                                if sk < red_splits:
                                    mk = _ldg_f32(m_row_addr + cutlass.Uint64(cutlass.Int64(sk) << cutlass.Int64(2)))
                                    m_lane = fmax_f32(m_lane, mk)
                                sk_base = sk_base + cutlass.Int32(32)
                            sync_warp()
                            m_final = fmax_f32(m_lane, shfl_bfly_f32(m_lane, cutlass.Int32(16)))
                            m_final = fmax_f32(m_final, shfl_bfly_f32(m_final, cutlass.Int32(8)))
                            m_final = fmax_f32(m_final, shfl_bfly_f32(m_final, cutlass.Int32(4)))
                            m_final = fmax_f32(m_final, shfl_bfly_f32(m_final, cutlass.Int32(2)))
                            m_final = fmax_f32(m_final, shfl_bfly_f32(m_final, cutlass.Int32(1)))

                            # Pass 2: Tiled-by-32 cooperative L_partial + unrolled weak LDG.E.NA.128 O_partial reduction
                            l_final = cutlass.Float32(0.0)
                            a0 = cutlass.Float32(0.0)
                            a1 = cutlass.Float32(0.0)
                            a2 = cutlass.Float32(0.0)
                            a3 = cutlass.Float32(0.0)
                            a4 = cutlass.Float32(0.0)
                            a5 = cutlass.Float32(0.0)
                            a6 = cutlass.Float32(0.0)
                            a7 = cutlass.Float32(0.0)

                            sk_base = cutlass.Int32(0)
                            while sk_base < red_splits:
                                sk = sk_base + lane
                                alpha_lane = cutlass.Float32(0.0)
                                contrib_lane = cutlass.Float32(0.0)
                                active_bit = cutlass.Int32(0)
                                if sk < red_splits:
                                    mk = mk0
                                    lk = lk0
                                    if sk_base != cutlass.Int32(0):
                                        mk = _ldg_f32(m_row_addr + cutlass.Uint64(cutlass.Int64(sk) << cutlass.Int64(2)))
                                        lk = _ldg_f32(l_row_addr + cutlass.Uint64(cutlass.Int64(sk) << cutlass.Int64(2)))
                                    if lk > cutlass.Float32(0.0):
                                        alpha_lane = ex2_approx_f32((mk - m_final) * eff_scale_red)
                                        contrib_lane = alpha_lane * lk
                                        active_bit = cutlass.Int32(1)
                                    elif lk != lk:
                                        contrib_lane = lk
                                sync_warp()
                                lc = contrib_lane + shfl_bfly_f32(contrib_lane, cutlass.Int32(16))
                                lc = lc + shfl_bfly_f32(lc, cutlass.Int32(8))
                                lc = lc + shfl_bfly_f32(lc, cutlass.Int32(4))
                                lc = lc + shfl_bfly_f32(lc, cutlass.Int32(2))
                                lc = lc + shfl_bfly_f32(lc, cutlass.Int32(1))
                                l_final = l_final + lc

                                active_mask = _warp_ballot_nz(active_bit)
                                if active_mask != cutlass.Uint32(0):
                                    if cutlass.const_expr(head_dim == 256):
                                        lane_off16 = cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(4))
                                        chunk_base_addr = o_row_part_addr + cutlass.Uint64(cutlass.Int64(sk_base) * cutlass.Int64(1024)) + lane_off16
                                        # 4-way batched weak LDG.E.NA.128 (8x 128b in flight/warp = 8 KiB/CTA!)
                                        while _popc_u32(active_mask) >= cutlass.Int32(4):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i1 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i2 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i3 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))

                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            al1 = _shfl_idx_f32_sync(alpha_lane, i1)
                                            al2 = _shfl_idx_f32_sync(alpha_lane, i2)
                                            al3 = _shfl_idx_f32_sync(alpha_lane, i3)

                                            p0_a = chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(10))
                                            p1_a = chunk_base_addr + cutlass.Uint64(cutlass.Int64(i1) << cutlass.Int64(10))
                                            p2_a = chunk_base_addr + cutlass.Uint64(cutlass.Int64(i2) << cutlass.Int64(10))
                                            p3_a = chunk_base_addr + cutlass.Uint64(cutlass.Int64(i3) << cutlass.Int64(10))

                                            x0, x1, x2, x3 = _ldg128_noalloc_f32(p0_a)
                                            x4, x5, x6, x7 = _ldg128_noalloc_f32(p0_a + cutlass.Uint64(512))
                                            y0, y1, y2, y3 = _ldg128_noalloc_f32(p1_a)
                                            y4, y5, y6, y7 = _ldg128_noalloc_f32(p1_a + cutlass.Uint64(512))
                                            z0, z1, z2, z3 = _ldg128_noalloc_f32(p2_a)
                                            z4, z5, z6, z7 = _ldg128_noalloc_f32(p2_a + cutlass.Uint64(512))
                                            w0, w1, w2, w3 = _ldg128_noalloc_f32(p3_a)
                                            w4, w5, w6, w7 = _ldg128_noalloc_f32(p3_a + cutlass.Uint64(512))

                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                            a2, a3 = fma_rn_f32x2(x2, x3, al0, al0, a2, a3)
                                            a4, a5 = fma_rn_f32x2(x4, x5, al0, al0, a4, a5)
                                            a6, a7 = fma_rn_f32x2(x6, x7, al0, al0, a6, a7)

                                            a0, a1 = fma_rn_f32x2(y0, y1, al1, al1, a0, a1)
                                            a2, a3 = fma_rn_f32x2(y2, y3, al1, al1, a2, a3)
                                            a4, a5 = fma_rn_f32x2(y4, y5, al1, al1, a4, a5)
                                            a6, a7 = fma_rn_f32x2(y6, y7, al1, al1, a6, a7)

                                            a0, a1 = fma_rn_f32x2(z0, z1, al2, al2, a0, a1)
                                            a2, a3 = fma_rn_f32x2(z2, z3, al2, al2, a2, a3)
                                            a4, a5 = fma_rn_f32x2(z4, z5, al2, al2, a4, a5)
                                            a6, a7 = fma_rn_f32x2(z6, z7, al2, al2, a6, a7)

                                            a0, a1 = fma_rn_f32x2(w0, w1, al3, al3, a0, a1)
                                            a2, a3 = fma_rn_f32x2(w2, w3, al3, al3, a2, a3)
                                            a4, a5 = fma_rn_f32x2(w4, w5, al3, al3, a4, a5)
                                            a6, a7 = fma_rn_f32x2(w6, w7, al3, al3, a6, a7)

                                        while active_mask != cutlass.Uint32(0):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            p0_a = chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(10))
                                            x0, x1, x2, x3 = _ldg128_noalloc_f32(p0_a)
                                            x4, x5, x6, x7 = _ldg128_noalloc_f32(p0_a + cutlass.Uint64(512))
                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                            a2, a3 = fma_rn_f32x2(x2, x3, al0, al0, a2, a3)
                                            a4, a5 = fma_rn_f32x2(x4, x5, al0, al0, a4, a5)
                                            a6, a7 = fma_rn_f32x2(x6, x7, al0, al0, a6, a7)
                                    elif cutlass.const_expr(head_dim == 128):
                                        lane_off16 = cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(4))
                                        chunk_base_addr = o_row_part_addr + cutlass.Uint64(cutlass.Int64(sk_base) * cutlass.Int64(512)) + lane_off16
                                        while _popc_u32(active_mask) >= cutlass.Int32(4):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i1 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i2 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i3 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))

                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            al1 = _shfl_idx_f32_sync(alpha_lane, i1)
                                            al2 = _shfl_idx_f32_sync(alpha_lane, i2)
                                            al3 = _shfl_idx_f32_sync(alpha_lane, i3)

                                            x0, x1, x2, x3 = _ldg128_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(9)))
                                            y0, y1, y2, y3 = _ldg128_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i1) << cutlass.Int64(9)))
                                            z0, z1, z2, z3 = _ldg128_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i2) << cutlass.Int64(9)))
                                            w0, w1, w2, w3 = _ldg128_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i3) << cutlass.Int64(9)))

                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                            a2, a3 = fma_rn_f32x2(x2, x3, al0, al0, a2, a3)
                                            a0, a1 = fma_rn_f32x2(y0, y1, al1, al1, a0, a1)
                                            a2, a3 = fma_rn_f32x2(y2, y3, al1, al1, a2, a3)
                                            a0, a1 = fma_rn_f32x2(z0, z1, al2, al2, a0, a1)
                                            a2, a3 = fma_rn_f32x2(z2, z3, al2, al2, a2, a3)
                                            a0, a1 = fma_rn_f32x2(w0, w1, al3, al3, a0, a1)
                                            a2, a3 = fma_rn_f32x2(w2, w3, al3, al3, a2, a3)

                                        while active_mask != cutlass.Uint32(0):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            x0, x1, x2, x3 = _ldg128_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(9)))
                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                            a2, a3 = fma_rn_f32x2(x2, x3, al0, al0, a2, a3)
                                    elif cutlass.const_expr(head_dim == 64):
                                        lane_off8 = cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(3))
                                        chunk_base_addr = o_row_part_addr + cutlass.Uint64(cutlass.Int64(sk_base) * cutlass.Int64(256)) + lane_off8
                                        while _popc_u32(active_mask) >= cutlass.Int32(2):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i1 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            al1 = _shfl_idx_f32_sync(alpha_lane, i1)
                                            x0, x1 = _ldg64_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(8)))
                                            y0, y1 = _ldg64_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i1) << cutlass.Int64(8)))
                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                            a0, a1 = fma_rn_f32x2(y0, y1, al1, al1, a0, a1)
                                        while active_mask != cutlass.Uint32(0):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            x0, x1 = _ldg64_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(8)))
                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                    else:
                                        lane_off4 = cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(2))
                                        chunk_base_addr = o_row_part_addr + cutlass.Uint64(cutlass.Int64(sk_base) * cutlass.Int64(128)) + lane_off4
                                        while _popc_u32(active_mask) >= cutlass.Int32(2):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i1 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            al1 = _shfl_idx_f32_sync(alpha_lane, i1)
                                            x0 = _ldg_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(7)))
                                            y0 = _ldg_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i1) << cutlass.Int64(7)))
                                            a0 = a0 + al0 * x0 + al1 * y0
                                        while active_mask != cutlass.Uint32(0):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            x0 = _ldg_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(7)))
                                            a0 = a0 + al0 * x0

                                sk_base = sk_base + cutlass.Int32(32)

                            inv_l = _inv_l_gtu_f32(cutlass.Float32(_INV_P_SCALE_F32), l_final)

                            o_out_addr = ou_gmem_base + cutlass.Uint64((bhq_idx * cutlass.Int64(head_dim)) << cutlass.Int64(1))
                            if cutlass.const_expr(head_dim == 256):
                                f0, f1 = mul_rn_f32x2(inv_l, inv_l, vsc0, vsc1)
                                f2, f3 = mul_rn_f32x2(inv_l, inv_l, vsc2, vsc3)
                                f4, f5 = mul_rn_f32x2(inv_l, inv_l, vsc4, vsc5)
                                f6, f7 = mul_rn_f32x2(inv_l, inv_l, vsc6, vsc7)
                                r0, r1 = mul_rn_f32x2(a0, a1, f0, f1)
                                r2, r3 = mul_rn_f32x2(a2, a3, f2, f3)
                                r4, r5 = mul_rn_f32x2(a4, a5, f4, f5)
                                r6, r7 = mul_rn_f32x2(a6, a7, f6, f7)
                                stg64_u32(
                                    o_out_addr + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(3)),
                                    f32x2_to_bf16x2(r0, r1),
                                    f32x2_to_bf16x2(r2, r3),
                                )
                                stg64_u32(
                                    o_out_addr + cutlass.Uint64(cutlass.Int64(256) + (cutlass.Int64(lane) << cutlass.Int64(3))),
                                    f32x2_to_bf16x2(r4, r5),
                                    f32x2_to_bf16x2(r6, r7),
                                )
                            elif cutlass.const_expr(head_dim == 128):
                                f0, f1 = mul_rn_f32x2(inv_l, inv_l, vsc0, vsc1)
                                f2, f3 = mul_rn_f32x2(inv_l, inv_l, vsc2, vsc3)
                                r0, r1 = mul_rn_f32x2(a0, a1, f0, f1)
                                r2, r3 = mul_rn_f32x2(a2, a3, f2, f3)
                                stg64_u32(
                                    o_out_addr + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(3)),
                                    f32x2_to_bf16x2(r0, r1),
                                    f32x2_to_bf16x2(r2, r3),
                                )
                            elif cutlass.const_expr(head_dim == 64):
                                f0, f1 = mul_rn_f32x2(inv_l, inv_l, vsc0, vsc1)
                                r0, r1 = mul_rn_f32x2(a0, a1, f0, f1)
                                _st_global_u32_addr(
                                    o_out_addr + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(2)),
                                    f32x2_to_bf16x2(r0, r1),
                                )
                            else:
                                O_u16[bhq_idx * cutlass.Int64(32) + cutlass.Int64(lane)] = f32_to_bf16_u16(a0 * (inv_l * vsc0))

                            g_off = g_off + cutlass.Int32(2)

    cute.arch.barrier()
    if pdl != cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


_MAX_1D_ELEMS = 1 << 40


@dsl_user_op
def _gmem_1d(ptr_i64: cutlass.Int64, dtype, align_bytes: int, *, loc=None, ip=None) -> cute.Tensor:
    t = cute.make_tensor(
        cute.make_ptr(dtype, ptr_i64, cute.AddressSpace.gmem, assumed_align=align_bytes, loc=loc, ip=ip),
        cute.make_layout((_MAX_1D_ELEMS,), loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    return type(t)(t, dtype=dtype, loc=loc, ip=ip)


@cute.jit
def mxfp8_decode_paged_d32_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    num_splits: cutlass.Int32,
    target_counter: cutlass.Int32,
    has_sync: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            32, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            32, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_d64_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    num_splits: cutlass.Int32,
    target_counter: cutlass.Int32,
    has_sync: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            64, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            64, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_d128_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    num_splits: cutlass.Int32,
    target_counter: cutlass.Int32,
    has_sync: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            128, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=6,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            128, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=6,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_d256_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    num_splits: cutlass.Int32,
    target_counter: cutlass.Int32,
    has_sync: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            256, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=4,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            256, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=4,
            preferred_smem_carveout=100,
        )



@cute.kernel
def _mxfp8_decode_plan_splits_kernel(
    seq_lens: cute.Tensor,
    work_table: cute.Tensor,
    plan_header: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    head_dim: cutlass.Int32,
    num_sms: cutlass.Int32,
    max_ctas: cutlass.Int32,
    partial_stride: cutlass.Int32,
    force_unsplit: cutlass.Int32,
):
    """Single-CTA GPU dynamic Split-K planner for SM120 MXFP8 paged decode.

    Reads live `seq_lens[0..batch-1]` directly on device (zero CPU-GPU sync, 100% CUDA Graph safe),
    minimizes global RTX 5090 makespan across candidate KV-tile chunk sizes, and writes:
      - plan_header[0..3] = [total_ctas, partial_stride, best_chunk, total_split_slots]
      - work_table[cta, 0..3] (packed 16B descriptor):
          w0 = b | (h_kv << 16) | (q_grp << 24)
          w1 = kv_tile_start | (kv_tile_end << 16)
          w2 = split_id | (req_num_splits << 16)
          w3 = split_base (request partial offset in [0, partial_stride))
    Split CTAs are emitted first [0, P_ctas), unsplit CTAs second [P_ctas, total_ctas).
    """
    tidx, _, _ = cute.arch.thread_idx()
    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    smem = cutlass.utils.SmemAllocator()
    s_nb = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4096,)), byte_alignment=16)
    s_sb = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4096,)), byte_alignment=16)
    s_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4096,)), byte_alignment=16)
    s_cand_cost = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), byte_alignment=16)
    s_cand_c = smem.allocate_tensor(cutlass.Int32, cute.make_layout((64,)), byte_alignment=16)
    s_red_sum = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
    s_red_max = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
    s_meta = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)

    gqa_group = num_q_heads // num_kv_heads
    q_groups = (gqa_group + cutlass.Int32(15)) >> cutlass.Int32(4)
    h_wu = num_kv_heads * q_groups
    g_end = gqa_group
    if g_end > cutlass.Int32(16):
        g_end = cutlass.Int32(16)

    wt_base = cutlass.Uint64(work_table.iterator.toint())
    min_ctas = batch * h_wu

    # Fast path: cannot split, forced unsplit, or batch > 4096 (already >> num_sms)
    do_fast_unsplit = cutlass.Int32(0)
    if (
        batch <= cutlass.Int32(0)
        or batch > cutlass.Int32(4096)
        or force_unsplit != cutlass.Int32(0)
        or min_ctas >= max_ctas
        or partial_stride < cutlass.Int32(2)
    ):
        do_fast_unsplit = cutlass.Int32(1)

    if do_fast_unsplit != cutlass.Int32(0):
        total_ctas = min_ctas
        if total_ctas > max_ctas:
            total_ctas = max_ctas
        idx = tidx
        while idx < total_ctas:
            b = idx // h_wu
            wu = idx - b * h_wu
            h_kv = wu // q_groups
            q_grp = wu - h_kv * q_groups
            sl = seq_lens[b]
            nb = cutlass.Int32(0)
            if sl > cutlass.Int32(0):
                nb = (sl + cutlass.Int32(_BC - 1)) >> cutlass.Int32(5)
            w0 = cutlass.Uint32(b) | (cutlass.Uint32(h_kv) << cutlass.Uint32(16)) | (cutlass.Uint32(q_grp) << cutlass.Uint32(24))
            w1 = cutlass.Uint32(nb) << cutlass.Uint32(16)
            w2 = cutlass.Uint32(1) << cutlass.Uint32(16)
            w3 = cutlass.Uint32(0)
            _stg128_u32(wt_base + cutlass.Uint64(cutlass.Int64(idx) << cutlass.Int64(4)), w0, w1, w2, w3)
            idx = idx + cutlass.Int32(256)
        if tidx == cutlass.Int32(0):
            plan_header[cutlass.Int32(0)] = total_ctas
            plan_header[cutlass.Int32(1)] = partial_stride
            plan_header[cutlass.Int32(2)] = cutlass.Int32(-1)
            plan_header[cutlass.Int32(3)] = cutlass.Int32(0)
    else:
        # Phase 1: Load seq_lens -> s_nb, compute sum_n and max_n
        l_sum = cutlass.Int32(0)
        l_max = cutlass.Int32(0)
        b_i = tidx
        while b_i < batch:
            sl = seq_lens[b_i]
            nb = cutlass.Int32(0)
            if sl > cutlass.Int32(0):
                nb = (sl + cutlass.Int32(_BC - 1)) >> cutlass.Int32(5)
            s_nb[b_i] = nb
            l_sum = l_sum + nb
            if nb > l_max:
                l_max = nb
            b_i = b_i + cutlass.Int32(256)

        l_sum = l_sum + _shfl_bfly_i32(l_sum, cutlass.Int32(16))
        l_sum = l_sum + _shfl_bfly_i32(l_sum, cutlass.Int32(8))
        l_sum = l_sum + _shfl_bfly_i32(l_sum, cutlass.Int32(4))
        l_sum = l_sum + _shfl_bfly_i32(l_sum, cutlass.Int32(2))
        l_sum = l_sum + _shfl_bfly_i32(l_sum, cutlass.Int32(1))

        m_peer = _shfl_bfly_i32(l_max, cutlass.Int32(16))
        if m_peer > l_max:
            l_max = m_peer
        m_peer = _shfl_bfly_i32(l_max, cutlass.Int32(8))
        if m_peer > l_max:
            l_max = m_peer
        m_peer = _shfl_bfly_i32(l_max, cutlass.Int32(4))
        if m_peer > l_max:
            l_max = m_peer
        m_peer = _shfl_bfly_i32(l_max, cutlass.Int32(2))
        if m_peer > l_max:
            l_max = m_peer
        m_peer = _shfl_bfly_i32(l_max, cutlass.Int32(1))
        if m_peer > l_max:
            l_max = m_peer

        if lane == cutlass.Int32(0):
            s_red_sum[warp] = l_sum
            s_red_max[warp] = l_max
        cute.arch.barrier()

        if tidx == cutlass.Int32(0):
            tot_n = cutlass.Int32(0)
            mx_n = cutlass.Int32(0)
            for wi in cutlass.range(0, 8, 1, unroll=1):
                tot_n = tot_n + s_red_sum[wi]
                wm = s_red_max[wi]
                if wm > mx_n:
                    mx_n = wm
            s_meta[cutlass.Int32(0)] = tot_n
            s_meta[cutlass.Int32(1)] = mx_n
            s_meta[cutlass.Int32(2)] = cutlass.Int32(0x7FFFFFFF)
        cute.arch.barrier()

        sum_n = s_meta[cutlass.Int32(0)]
        max_n = s_meta[cutlass.Int32(1)]

        # Phase 2: Parallel 48-candidate makespan evaluation (threads 0..47)
        s_per_req_cap = cutlass.Int32(64)
        if head_dim >= cutlass.Int32(128):
            s_per_req_cap = cutlass.Int32(32)

        if max_n > cutlass.Int32(4):
            if tidx < cutlass.Int32(48):
                c_val = cutlass.Int32(0x7FFFFFFF)
                if tidx > cutlass.Int32(0):
                    c_val = cutlass.Int32(4)
                    step = cutlass.Int32(1)
                    while step < tidx:
                        nxt = c_val + (c_val >> cutlass.Int32(2))
                        if nxt <= c_val:
                            nxt = c_val + cutlass.Int32(1)
                        c_val = nxt
                        step = step + cutlass.Int32(1)

                cost = cutlass.Float32(1e30)
                valid_c = cutlass.Int32(1)
                if tidx > cutlass.Int32(0) and c_val >= max_n:
                    valid_c = cutlass.Int32(0)

                if valid_c != cutlass.Int32(0):
                    alpha_cta = cutlass.Float32(1.5)
                    alpha_sync = cutlass.Float32(4.5)
                    beta_red = cutlass.Float32(0.10) * cutlass.Float32(g_end)
                    g_bw = cutlass.Float32(0.75) * cutlass.Float32(num_sms)
                    if g_bw < cutlass.Float32(16.0):
                        g_bw = cutlass.Float32(16.0)

                    tot_s = cutlass.Int32(0)
                    tot_active_s = cutlass.Int32(0)
                    tot_split_slots = cutlass.Int32(0)
                    max_req_t = cutlass.Float32(0.0)
                    max_red_t = cutlass.Float32(0.0)

                    bi = cutlass.Int32(0)
                    while bi < batch:
                        nb = s_nb[bi]
                        if nb == cutlass.Int32(0):
                            tot_s = tot_s + cutlass.Int32(1)
                        else:
                            sb = cutlass.Int32(1)
                            if nb > c_val:
                                sb = (nb + c_val - cutlass.Int32(1)) // c_val
                                if sb > s_per_req_cap:
                                    sb = s_per_req_cap
                            tot_s = tot_s + sb
                            tot_active_s = tot_active_s + sb
                            w = (nb + sb - cutlass.Int32(1)) // sb
                            t_b = cutlass.Float32(w)
                            if sb > cutlass.Int32(1):
                                tot_split_slots = tot_split_slots + sb
                                red = alpha_sync + beta_red * cutlass.Float32(sb)
                                if red > max_red_t:
                                    max_red_t = red
                                t_b = t_b + red
                            if t_b > max_req_t:
                                max_req_t = t_b
                        bi = bi + cutlass.Int32(1)

                    if tot_s * h_wu <= max_ctas and tot_split_slots <= partial_stride:
                        n_act = h_wu * tot_active_s
                        t_bw = (
                            cutlass.Float32(h_wu * sum_n) + alpha_cta * cutlass.Float32(n_act)
                        ) / g_bw + max_red_t
                        base_cost = max_req_t
                        if t_bw > base_cost:
                            base_cost = t_bw
                        waves = (n_act + num_sms - cutlass.Int32(1)) // num_sms
                        if waves > cutlass.Int32(1):
                            base_cost = base_cost + cutlass.Float32(0.5) * cutlass.Float32(waves - cutlass.Int32(1))
                        cost = base_cost

                s_cand_cost[tidx] = cost
                s_cand_c[tidx] = c_val
            cute.arch.barrier()

            if tidx == cutlass.Int32(0):
                best_cost = cutlass.Float32(1e30)
                best_c = cutlass.Int32(0x7FFFFFFF)
                ci = cutlass.Int32(0)
                while ci < cutlass.Int32(48):
                    cc = s_cand_cost[ci]
                    cv = s_cand_c[ci]
                    if cc < best_cost - cutlass.Float32(1e-4) or (
                        cc <= best_cost + cutlass.Float32(1e-4) and cv > best_c
                    ):
                        best_cost = cc
                        best_c = cv
                    ci = ci + cutlass.Int32(1)
                s_meta[cutlass.Int32(2)] = best_c
            cute.arch.barrier()

        best_c = s_meta[cutlass.Int32(2)]

        # Phase 3: Compute per-request s_b and exclusive offsets (split_off vs unsplit_off)
        b_i = tidx
        while b_i < batch:
            nb = s_nb[b_i]
            sb = cutlass.Int32(1)
            if nb > best_c:
                sb = (nb + best_c - cutlass.Int32(1)) // best_c
                if sb > s_per_req_cap:
                    sb = s_per_req_cap
            s_sb[b_i] = sb
            b_i = b_i + cutlass.Int32(256)
        cute.arch.barrier()

        if tidx == cutlass.Int32(0):
            run_spl = cutlass.Int32(0)
            run_uns = cutlass.Int32(0)
            bi = cutlass.Int32(0)
            while bi < batch:
                sb = s_sb[bi]
                if sb > cutlass.Int32(1):
                    s_off[bi] = run_spl
                    run_spl = run_spl + sb
                else:
                    s_off[bi] = run_uns
                    run_uns = run_uns + cutlass.Int32(1)
                bi = bi + cutlass.Int32(1)
            s_meta[cutlass.Int32(3)] = run_spl
            s_meta[cutlass.Int32(4)] = run_uns
            total_ctas_out = (run_spl + run_uns) * h_wu
            plan_header[cutlass.Int32(0)] = total_ctas_out
            plan_header[cutlass.Int32(1)] = partial_stride
            hdr_c = best_c
            if hdr_c == cutlass.Int32(0x7FFFFFFF):
                hdr_c = cutlass.Int32(-1)
            plan_header[cutlass.Int32(2)] = hdr_c
            plan_header[cutlass.Int32(3)] = run_spl
        cute.arch.barrier()

        total_split_slots = s_meta[cutlass.Int32(3)]

        # Phase 4: Warp-parallel coalesced 16B descriptor emission (split CTAs first, unsplit CTAs second)
        b_w = warp
        while b_w < batch:
            nb = s_nb[b_w]
            sb = s_sb[b_w]
            off_b = s_off[b_w]
            if sb > cutlass.Int32(1):
                q_t = nb // sb
                r_t = nb - q_t * sb
                n_rows = sb * h_wu
                base_row = off_b * h_wu
                idx = lane
                while idx < n_rows:
                    sp = idx // h_wu
                    wu = idx - sp * h_wu
                    h_kv = wu // q_groups
                    q_grp = wu - h_kv * q_groups
                    k_len = q_t
                    k_st = r_t * (q_t + cutlass.Int32(1)) + (sp - r_t) * q_t
                    if sp < r_t:
                        k_len = q_t + cutlass.Int32(1)
                        k_st = sp * k_len
                    k_en = k_st + k_len
                    w0 = cutlass.Uint32(b_w) | (cutlass.Uint32(h_kv) << cutlass.Uint32(16)) | (cutlass.Uint32(q_grp) << cutlass.Uint32(24))
                    w1 = cutlass.Uint32(k_st) | (cutlass.Uint32(k_en) << cutlass.Uint32(16))
                    w2 = cutlass.Uint32(sp) | (cutlass.Uint32(sb) << cutlass.Uint32(16))
                    w3 = cutlass.Uint32(off_b)
                    row = base_row + idx
                    _stg128_u32(wt_base + cutlass.Uint64(cutlass.Int64(row) << cutlass.Int64(4)), w0, w1, w2, w3)
                    idx = idx + cutlass.Int32(32)
            else:
                base_row = (total_split_slots + off_b) * h_wu
                idx = lane
                while idx < h_wu:
                    h_kv = idx // q_groups
                    q_grp = idx - h_kv * q_groups
                    w0 = cutlass.Uint32(b_w) | (cutlass.Uint32(h_kv) << cutlass.Uint32(16)) | (cutlass.Uint32(q_grp) << cutlass.Uint32(24))
                    w1 = cutlass.Uint32(nb) << cutlass.Uint32(16)
                    w2 = cutlass.Uint32(1) << cutlass.Uint32(16)
                    w3 = cutlass.Uint32(0)
                    row = base_row + idx
                    _stg128_u32(wt_base + cutlass.Uint64(cutlass.Int64(row) << cutlass.Int64(4)), w0, w1, w2, w3)
                    idx = idx + cutlass.Int32(32)
            b_w = b_w + cutlass.Int32(8)


@cute.jit
def mxfp8_decode_plan_splits_sm120(
    sl_ptr: cutlass.Int64,
    wt_ptr: cutlass.Int64,
    hdr_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    head_dim: cutlass.Int32,
    num_sms: cutlass.Int32,
    max_ctas: cutlass.Int32,
    partial_stride: cutlass.Int32,
    force_unsplit: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_decode_plan_splits_kernel(
        _gmem_1d(sl_ptr, cutlass.Int32, 4),
        _gmem_1d(wt_ptr, cutlass.Int32, 16),
        _gmem_1d(hdr_ptr, cutlass.Int32, 16),
        batch,
        num_q_heads,
        num_kv_heads,
        head_dim,
        num_sms,
        max_ctas,
        partial_stride,
        force_unsplit,
    ).launch(
        grid=[1, 1, 1],
        block=[256, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=False,
        preferred_smem_carveout=100,
    )


@cute.jit
def mxfp8_decode_paged_dyn_d32_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
    wt_ptr: cutlass.Int64,
    hdr_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    partial_stride: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            32, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            32, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_dyn_d64_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
    wt_ptr: cutlass.Int64,
    hdr_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    partial_stride: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            64, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            64, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_dyn_d128_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
    wt_ptr: cutlass.Int64,
    hdr_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    partial_stride: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            128, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=6,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            128, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=6,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_dyn_d256_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
    wt_ptr: cutlass.Int64,
    hdr_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    partial_stride: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            256, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=4,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            256, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=4,
            preferred_smem_carveout=100,
        )
