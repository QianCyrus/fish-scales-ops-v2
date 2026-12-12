"""SM120 (RTX 5090 / sm_120a) CuTe-DSL native grouped MXFP8 GEMM kernels (Phase 4, Round-3).

Uses verified warp-level `mma_m16n8k32_mxf8_f32` from `kernels/common/mma_sm120.py`,
bit-exact Activation Contract v1 math from `kernels/common/quant_math.py`,
hardware 2D/3D TMA + `cp_async_bulk_1d` + `mbarrier` + `ldmatrix_x4` + 4-shfl `STG.128` +
Blackwell dual-FP32 SIMD primitives from `kernels/common/epilogue.py`, and PDL/async-proxy
fences from `kernels/common/sync.py`.

All kernels are AOT-compiled to .o/.cubin with --enable-tvm-ffi and
use_tvm_ffi_env_stream=True (zero runtime compilation, first-call CUDA-Graph safe).

Three Warp-Specialized Hardware TMA tile architectures (ZERO pipeline drain across tiles):
  - Decode (`BM=16`, masked + compact via 3D TMA, 160 threads = 4 math + 1 TMA, 2 CTAs/SM):
      * Fused SwiGLU:  `BM=16, BN=64,  BK=128, STAGES=4` (~46.0 KiB SMEM, 2 CTAs/SM)
      * Plain/Combine: `BM=16, BN=128, BK=128, STAGES=2` (~41.4 KiB SMEM, 2 CTAs/SM, STG.128)
  - Mid-M (`BM=32`, masked + compact via 3D TMA, 160 threads = 4 math + 1 TMA, 2 CTAs/SM):
      * Plain/SwiGLU/Combine: `BM=32, BN=128, BK=128, STAGES=2` (~45.9 KiB SMEM, 2 CTAs/SM, STG.128)
  - Prefill (`BM=128`, masked 3D TMA + compact 2D TMA, 288 threads = 8 math + 1 TMA, 1 CTA/SM):
      * Plain/SwiGLU/Combine: `BM=128, BN=128, BK=128, STAGES=2` (~72-74 KiB SMEM, STG.128)

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    ldmatrix_x4,
    lds32,
    lds_f32,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_arrive_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    named_barrier_sync,
    stg64_u32,
    stg128_u32,
    sts_f32,
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2, mma_m16n8k32_mxf8_f32
from kernels.common.quant_math import (
    e8m0_from_amax_ue8m0,
    fabs_f32,
    fmax_f32,
    fp8x4_from_scaled_f32,
    mul_rn_f32x2,
    shfl_bfly_f32,
    shfl_idx_u32,
    silu2_mul_bf16x2,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import (
    fence_proxy_async_cta,
    pdl_launch_dependents_fence,
    pdl_wait_fence,
    sync_warp,
)

_MAX_GROUPS = 1024


# =============================================================================
# Local PTX primitives (red.v2.bf16x2, warp shuffles, 4x4 in-warp transpose)
# =============================================================================

@dsl_user_op
def _red_v2_bf16x2(gmem_ptr, lo: cutlass.Uint32, hi: cutlass.Uint32, *, loc=None, ip=None):
    """8-byte atomic bf16x2 vector reduction (4 bf16 columns in one L2 request on sm_120)."""
    gp = llvm.ptrtoint(T.i64(), gmem_ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [
            gp,
            cutlass.Uint32(lo).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(hi).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.noftz.v2.bf16x2 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _shfl_bfly_u32(val: cutlass.Uint32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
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
    return cutlass.Uint32(res)


@dsl_user_op
def _shfl_up_i32_g(val: cutlass.Int32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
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
def _shfl_idx_i32_g(val: cutlass.Int32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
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
def _transpose_4x4_bf16x2_u32(
    p0: cutlass.Uint32,
    p1: cutlass.Uint32,
    p2: cutlass.Uint32,
    p3: cutlass.Uint32,
    tid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Zero-SMEM 4-lane (tid=0..3) 4x4 transpose of packed bf16x2 words for coalesced STG.128.

    Input across lanes tid=0..3: lane tid holds (w[tid], w[4+tid], w[8+tid], w[12+tid]).
    Output across lanes tid=0..3: lane tid holds (w[4*tid+0..3]) -> 16 contiguous bytes/lane
    (64 bytes = 2 full 32B L2 sectors per row per warp, 4x fewer store ops, zero L2 RMW).
    Must be executed uniformly by all 32 lanes of a warp.
    """
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [
            cutlass.Uint32(p0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(p1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(p2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(p3).ir_value(loc=loc, ip=ip),
            cutlass.Int32(tid).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  bar.warp.sync 0xffffffff;\n"
        "  .reg .u32 sA, sB, rA, rB, a0, a1, b0, b1, t0, t1, u0, u1, m1, m2;\n"
        "  .reg .pred p_odd, p_hi;\n"
        "  and.b32 m1, $8, 1;\n"
        "  and.b32 m2, $8, 2;\n"
        "  setp.ne.u32 p_odd, m1, 0;\n"
        "  setp.ne.u32 p_hi,  m2, 0;\n"
        "  selp.b32 sA, $4, $5, p_odd;\n"
        "  selp.b32 sB, $6, $7, p_odd;\n"
        "  shfl.sync.bfly.b32 rA, sA, 1, 31, 0xffffffff;\n"
        "  shfl.sync.bfly.b32 rB, sB, 1, 31, 0xffffffff;\n"
        "  selp.b32 a0, rA, $4, p_odd;\n"
        "  selp.b32 a1, $5, rA, p_odd;\n"
        "  selp.b32 b0, rB, $6, p_odd;\n"
        "  selp.b32 b1, $7, rB, p_odd;\n"
        "  selp.b32 t0, a0, b0, p_hi;\n"
        "  selp.b32 t1, a1, b1, p_hi;\n"
        "  shfl.sync.bfly.b32 u0, t0, 2, 31, 0xffffffff;\n"
        "  shfl.sync.bfly.b32 u1, t1, 2, 31, 0xffffffff;\n"
        "  selp.b32 $0, u0, a0, p_hi;\n"
        "  selp.b32 $1, u1, a1, p_hi;\n"
        "  selp.b32 $2, b0, u0, p_hi;\n"
        "  selp.b32 $3, b1, u1, p_hi;\n"
        "}",
        "=r,=r,=r,=r,r,r,r,r,r",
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
def _bfind_u32_g(val: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
        "bfind.u32 $0, $1;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _l2_evict_normal_policy(*, loc=None, ip=None) -> cutlass.Int64:
    """Create default L2::evict_normal TMA cache policy handle."""
    res = llvm.inline_asm(
        T.i64(),
        [],
        "createpolicy.fractional.L2::evict_normal.b64 $0, 1.0;",
        "=l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int64(res)


@dsl_user_op
def _l2_evict_last_policy(*, loc=None, ip=None) -> cutlass.Int64:
    """Create L2::evict_last TMA cache policy (pins reused activations A in 96 MiB L2)."""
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
def _l2_evict_first_policy(*, loc=None, ip=None) -> cutlass.Int64:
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


@dsl_user_op
def _vote_any_nz_i32(val: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """Warp-wide vote.sync.any: returns 1 if any lane has val != 0, else 0."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .pred p0, p1;\n"
        "  setp.ne.s32 p0, $1, 0;\n"
        "  vote.sync.any.pred p1, p0, 0xffffffff;\n"
        "  selp.s32 $0, 1, 0, p1;\n"
        "}",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _transpose_2x4_bf16x2_u32(
    p0: cutlass.Uint32,
    p1: cutlass.Uint32,
    tid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Zero-SMEM 1-shuffle 4-lane (tid=0..3) transpose of 2 packed bf16x2 words for coalesced STG.64.

    Output across lanes tid=0,2,1,3 covers 32 contiguous bytes (1 full L2 sector) with zero RMW.
    """
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            cutlass.Uint32(p0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(p1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(tid).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  bar.warp.sync 0xffffffff;\n"
        "  .reg .u32 sA, rA, m1;\n"
        "  .reg .pred p_odd;\n"
        "  and.b32 m1, $4, 1;\n"
        "  setp.ne.u32 p_odd, m1, 0;\n"
        "  selp.b32 sA, $2, $3, p_odd;\n"
        "  shfl.sync.bfly.b32 rA, sA, 1, 31, 0xffffffff;\n"
        "  selp.b32 $0, rA, $2, p_odd;\n"
        "  selp.b32 $1, $3, rA, p_odd;\n"
        "}",
        "=r,=r,r,r,r",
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
def _stg64_cs_u32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Streaming coalesced 64-bit (v2.u32) global store bypassing L2 cache pollution (.cs)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v2.u32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg128_cs_u32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    v2: cutlass.Uint32,
    v3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Streaming coalesced 128-bit (v4.u32) global store bypassing L2 cache pollution (.cs)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _store_bf16_row_stg64(
    p0: cutlass.Uint32,
    p1: cutlass.Uint32,
    D_base: cutlass.Uint64,
    row_base: cutlass.Int64,
    r_in: cutlass.Int32,
    rows_valid: cutlass.Int32,
    N: cutlass.Int32,
    col_base: cutlass.Int32,
    tid: cutlass.Int32,
    use_cs: cutlass.Int32,
):
    """Transpose 16 bf16 cols across 4 lanes (1 shuffle) and write via 8-byte coalesced STG.64 (32B sector)."""
    o0, o1 = _transpose_2x4_bf16x2_u32(p0, p1, tid)
    if r_in < rows_valid:
        elem_off = (row_base + cutlass.Int64(r_in)) * cutlass.Int64(N) + cutlass.Int64(col_base)
        lane_byte = ((tid & cutlass.Int32(1)) << cutlass.Int32(4)) | ((tid & cutlass.Int32(2)) << cutlass.Int32(2))
        addr = D_base + cutlass.Uint64(elem_off << cutlass.Int64(1)) + cutlass.Uint64(lane_byte)
        if use_cs != cutlass.Int32(0):
            _stg64_cs_u32(addr, o0, o1)
        else:
            stg64_u32(addr, o0, o1)


@cute.jit
def _store_bf16_row_stg128(
    p0: cutlass.Uint32,
    p1: cutlass.Uint32,
    p2: cutlass.Uint32,
    p3: cutlass.Uint32,
    D_base: cutlass.Uint64,
    row_base: cutlass.Int64,
    r_in: cutlass.Int32,
    rows_valid: cutlass.Int32,
    N: cutlass.Int32,
    col_base: cutlass.Int32,
    tid: cutlass.Int32,
    use_cs: cutlass.Int32,
):
    """Transpose 32 bf16 cols across 4 lanes and write via 16-byte coalesced STG.128."""
    o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
    if r_in < rows_valid:
        elem_off = (row_base + cutlass.Int64(r_in)) * cutlass.Int64(N) + cutlass.Int64(col_base)
        addr = D_base + cutlass.Uint64(elem_off << cutlass.Int64(1)) + cutlass.Uint64(tid << cutlass.Int32(4))
        if use_cs != cutlass.Int32(0):
            _stg128_cs_u32(addr, o0, o1, o2, o3)
        else:
            stg128_u32(addr, o0, o1, o2, o3)


@dsl_user_op
def _sts128_u32(
    smem_u32: cutlass.Uint32,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    v2: cutlass.Uint32,
    v3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """128-bit shared memory store (st.shared.v4.u32)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_u32).ir_value(loc=loc, ip=ip),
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
def _cp_async_bulk_s2g_256(
    gmem_u64: cutlass.Uint64,
    smem_u32: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Issue 256-byte (128 bf16) 1D TMA S2G bulk store from SMEM to global memory."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_u64).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(smem_u32).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], 256;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_bulk_commit_group(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "cp.async.bulk.commit_group;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_bulk_wait_read0(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "cp.async.bulk.wait_group.read 0;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _store_mid32_tma_s2g(
    acc: cute.Tensor,
    sD_base: cutlass.Uint32,
    D_base: cutlass.Uint64,
    row_base: cutlass.Int64,
    m_tile_base: cutlass.Int32,
    rows_valid: cutlass.Int32,
    N: cutlass.Int32,
    n_tile_base: cutlass.Int32,
    wn: cutlass.Int32,
    lane: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    _cp_async_bulk_wait_read0()
    named_barrier_sync(1, 128)
    col_byte_off = (wn << cutlass.Int32(6)) + (tid << cutlass.Int32(4))
    for mi in cutlass.range_constexpr(2):
        r_loc0 = cutlass.Int32(mi * 16) + group
        o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
            f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
            f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
            f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
            tid,
        )
        sD_off0 = sD_base + cutlass.Uint32(r_loc0 * cutlass.Int32(320) + col_byte_off)
        _sts128_u32(sD_off0, o0, o1, o2, o3)
        o0_1, o1_1, o2_1, o3_1 = _transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
            f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
            f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
            f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
            tid,
        )
        _sts128_u32(sD_off0 + cutlass.Uint32(8 * 320), o0_1, o1_1, o2_1, o3_1)
    fence_proxy_async_cta()
    named_barrier_sync(1, 128)
    if lane == cutlass.Int32(0):
        r_start = wn << cutlass.Int32(3)
        for ri in cutlass.range_constexpr(8):
            r_loc = r_start + cutlass.Int32(ri)
            r_in = m_tile_base + r_loc
            if r_in < rows_valid:
                elem_off = (row_base + cutlass.Int64(r_in)) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
                g_addr = D_base + cutlass.Uint64(elem_off << cutlass.Int64(1))
                s_addr = sD_base + cutlass.Uint32(r_loc * cutlass.Int32(320))
                _cp_async_bulk_s2g_256(g_addr, s_addr)
        _cp_async_bulk_commit_group()


# =============================================================================
# Persistent Grouped Tile Prefix-Scan Scheduler (Prefill, Mid-M, Decode)
# =============================================================================

@cute.jit
def _fill_direct_group_slots(
    s_tile_off: cute.Tensor,
    base: cutlass.Int32,
    mt: cutlass.Int32,
    g: cutlass.Int32,
):
    t = cutlass.Int32(0)
    while t < mt:
        s_tile_off[cutlass.Int32(258) + base + t] = (t << cutlass.Int32(16)) | g
        t = t + cutlass.Int32(1)


@cute.jit
def _build_tile_prefix(
    s_tile_off: cute.Tensor,
    masked_m: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    perm_stride: cutlass.Int32,
    tidx: cutlass.Int32,
    bdim: cutlass.Constexpr[int],
    bm_shift: cutlass.Constexpr[int],
    bm_mask: cutlass.Constexpr[int],
):
    """Build exclusive prefix of ceil(masked_m[g_of_slot] / BM) in s_tile_off[0..G].

    Fast path for G <= 256: single warp (tidx < 32), up to 2 chunks of 4 contiguous groups/lane -> 5 shfl_up,
    ONLY 1 CTA barrier total (which simultaneously publishes mbarrier_init + s_tile_off!),
    plus O(1) direct SMEM table in s_tile_off[258..513] when max(mt) <= 1.
    General fallback covers G up to 1024.
    """
    if num_groups <= cutlass.Int32(256):
        if tidx < cutlass.Int32(32):
            lane = tidx
            idx0 = lane << cutlass.Int32(2)

            mt0 = cutlass.Int32(0)
            mt1 = cutlass.Int32(0)
            mt2 = cutlass.Int32(0)
            mt3 = cutlass.Int32(0)
            g0 = cutlass.Int32(0)
            g1 = cutlass.Int32(0)
            g2 = cutlass.Int32(0)
            g3 = cutlass.Int32(0)

            if idx0 < num_groups:
                g0 = idx0
                if perm_stride != cutlass.Int32(1):
                    g0 = (idx0 * perm_stride) % num_groups
                c0 = masked_m[g0]
                if c0 < cutlass.Int32(0):
                    c0 = cutlass.Int32(0)
                if c0 > m_cap:
                    c0 = m_cap
                mt0 = (c0 + cutlass.Int32(bm_mask)) >> cutlass.Int32(bm_shift)

            idx1 = idx0 + cutlass.Int32(1)
            if idx1 < num_groups:
                g1 = idx1
                if perm_stride != cutlass.Int32(1):
                    g1 = (idx1 * perm_stride) % num_groups
                c1 = masked_m[g1]
                if c1 < cutlass.Int32(0):
                    c1 = cutlass.Int32(0)
                if c1 > m_cap:
                    c1 = m_cap
                mt1 = (c1 + cutlass.Int32(bm_mask)) >> cutlass.Int32(bm_shift)

            idx2 = idx0 + cutlass.Int32(2)
            if idx2 < num_groups:
                g2 = idx2
                if perm_stride != cutlass.Int32(1):
                    g2 = (idx2 * perm_stride) % num_groups
                c2 = masked_m[g2]
                if c2 < cutlass.Int32(0):
                    c2 = cutlass.Int32(0)
                if c2 > m_cap:
                    c2 = m_cap
                mt2 = (c2 + cutlass.Int32(bm_mask)) >> cutlass.Int32(bm_shift)

            idx3 = idx0 + cutlass.Int32(3)
            if idx3 < num_groups:
                g3 = idx3
                if perm_stride != cutlass.Int32(1):
                    g3 = (idx3 * perm_stride) % num_groups
                c3 = masked_m[g3]
                if c3 < cutlass.Int32(0):
                    c3 = cutlass.Int32(0)
                if c3 > m_cap:
                    c3 = m_cap
                mt3 = (c3 + cutlass.Int32(bm_mask)) >> cutlass.Int32(bm_shift)

            own0 = mt0 + mt1 + mt2 + mt3
            incl0 = own0
            sync_warp()
            for sh in cutlass.range_constexpr(5):
                d = 1 << sh
                u = _shfl_up_i32_g(incl0, cutlass.Int32(d))
                if lane >= cutlass.Int32(d):
                    incl0 = incl0 + u
                sync_warp()

            base0 = incl0 - own0
            if idx0 < num_groups:
                s_tile_off[idx0] = base0
            if idx1 < num_groups:
                s_tile_off[idx1] = base0 + mt0
            if idx2 < num_groups:
                s_tile_off[idx2] = base0 + mt0 + mt1
            if idx3 < num_groups:
                s_tile_off[idx3] = base0 + mt0 + mt1 + mt2

            gt1 = cutlass.Int32(0)
            if mt0 > cutlass.Int32(1):
                gt1 = cutlass.Int32(1)
            if mt1 > cutlass.Int32(1):
                gt1 = cutlass.Int32(1)
            if mt2 > cutlass.Int32(1):
                gt1 = cutlass.Int32(1)
            if mt3 > cutlass.Int32(1):
                gt1 = cutlass.Int32(1)

            sync_warp()
            sum0 = _shfl_idx_i32_g(incl0, cutlass.Int32(31))
            total_sum = sum0
            mt4 = cutlass.Int32(0)
            mt5 = cutlass.Int32(0)
            mt6 = cutlass.Int32(0)
            mt7 = cutlass.Int32(0)
            g4 = cutlass.Int32(0)
            g5 = cutlass.Int32(0)
            g6 = cutlass.Int32(0)
            g7 = cutlass.Int32(0)
            base1 = sum0

            if num_groups > cutlass.Int32(128):
                j0 = cutlass.Int32(128) + idx0
                if j0 < num_groups:
                    g4 = j0
                    if perm_stride != cutlass.Int32(1):
                        g4 = (j0 * perm_stride) % num_groups
                    c4 = masked_m[g4]
                    if c4 < cutlass.Int32(0):
                        c4 = cutlass.Int32(0)
                    if c4 > m_cap:
                        c4 = m_cap
                    mt4 = (c4 + cutlass.Int32(bm_mask)) >> cutlass.Int32(bm_shift)

                j1 = j0 + cutlass.Int32(1)
                if j1 < num_groups:
                    g5 = j1
                    if perm_stride != cutlass.Int32(1):
                        g5 = (j1 * perm_stride) % num_groups
                    c5 = masked_m[g5]
                    if c5 < cutlass.Int32(0):
                        c5 = cutlass.Int32(0)
                    if c5 > m_cap:
                        c5 = m_cap
                    mt5 = (c5 + cutlass.Int32(bm_mask)) >> cutlass.Int32(bm_shift)

                j2 = j0 + cutlass.Int32(2)
                if j2 < num_groups:
                    g6 = j2
                    if perm_stride != cutlass.Int32(1):
                        g6 = (j2 * perm_stride) % num_groups
                    c6 = masked_m[g6]
                    if c6 < cutlass.Int32(0):
                        c6 = cutlass.Int32(0)
                    if c6 > m_cap:
                        c6 = m_cap
                    mt6 = (c6 + cutlass.Int32(bm_mask)) >> cutlass.Int32(bm_shift)

                j3 = j0 + cutlass.Int32(3)
                if j3 < num_groups:
                    g7 = j3
                    if perm_stride != cutlass.Int32(1):
                        g7 = (j3 * perm_stride) % num_groups
                    c7 = masked_m[g7]
                    if c7 < cutlass.Int32(0):
                        c7 = cutlass.Int32(0)
                    if c7 > m_cap:
                        c7 = m_cap
                    mt7 = (c7 + cutlass.Int32(bm_mask)) >> cutlass.Int32(bm_shift)

                own1 = mt4 + mt5 + mt6 + mt7
                incl1 = own1
                sync_warp()
                for sh in cutlass.range_constexpr(5):
                    d = 1 << sh
                    u = _shfl_up_i32_g(incl1, cutlass.Int32(d))
                    if lane >= cutlass.Int32(d):
                        incl1 = incl1 + u
                    sync_warp()

                base1 = sum0 + incl1 - own1
                if j0 < num_groups:
                    s_tile_off[j0] = base1
                if j1 < num_groups:
                    s_tile_off[j1] = base1 + mt4
                if j2 < num_groups:
                    s_tile_off[j2] = base1 + mt4 + mt5
                if j3 < num_groups:
                    s_tile_off[j3] = base1 + mt4 + mt5 + mt6

                if mt4 > cutlass.Int32(1):
                    gt1 = cutlass.Int32(1)
                if mt5 > cutlass.Int32(1):
                    gt1 = cutlass.Int32(1)
                if mt6 > cutlass.Int32(1):
                    gt1 = cutlass.Int32(1)
                if mt7 > cutlass.Int32(1):
                    gt1 = cutlass.Int32(1)
                sync_warp()
                total_sum = sum0 + _shfl_idx_i32_g(incl1, cutlass.Int32(31))

            sync_warp()
            any_gt1 = _vote_any_nz_i32(gt1)
            if any_gt1 == cutlass.Int32(0):
                if mt0 != cutlass.Int32(0):
                    s_tile_off[cutlass.Int32(258) + base0] = g0
                if mt1 != cutlass.Int32(0):
                    s_tile_off[cutlass.Int32(258) + base0 + mt0] = g1
                if mt2 != cutlass.Int32(0):
                    s_tile_off[cutlass.Int32(258) + base0 + mt0 + mt1] = g2
                if mt3 != cutlass.Int32(0):
                    s_tile_off[cutlass.Int32(258) + base0 + mt0 + mt1 + mt2] = g3
                if num_groups > cutlass.Int32(128):
                    if mt4 != cutlass.Int32(0):
                        s_tile_off[cutlass.Int32(258) + base1] = g4
                    if mt5 != cutlass.Int32(0):
                        s_tile_off[cutlass.Int32(258) + base1 + mt4] = g5
                    if mt6 != cutlass.Int32(0):
                        s_tile_off[cutlass.Int32(258) + base1 + mt4 + mt5] = g6
                    if mt7 != cutlass.Int32(0):
                        s_tile_off[cutlass.Int32(258) + base1 + mt4 + mt5 + mt6] = g7
            elif total_sum <= cutlass.Int32(767):
                _fill_direct_group_slots(s_tile_off, base0, mt0, g0)
                _fill_direct_group_slots(s_tile_off, base0 + mt0, mt1, g1)
                _fill_direct_group_slots(s_tile_off, base0 + mt0 + mt1, mt2, g2)
                _fill_direct_group_slots(s_tile_off, base0 + mt0 + mt1 + mt2, mt3, g3)
                if num_groups > cutlass.Int32(128):
                    _fill_direct_group_slots(s_tile_off, base1, mt4, g4)
                    _fill_direct_group_slots(s_tile_off, base1 + mt4, mt5, g5)
                    _fill_direct_group_slots(s_tile_off, base1 + mt4 + mt5, mt6, g6)
                    _fill_direct_group_slots(s_tile_off, base1 + mt4 + mt5 + mt6, mt7, g7)
            if lane == cutlass.Int32(31):
                s_tile_off[num_groups] = total_sum
                is_dir = cutlass.Int32(0)
                if total_sum <= cutlass.Int32(767):
                    is_dir = cutlass.Int32(1)
                s_tile_off[cutlass.Int32(257)] = is_dir
        cute.arch.barrier()
    else:
        s = tidx
        while s < num_groups:
            g = s
            if perm_stride != cutlass.Int32(1):
                g = (s * perm_stride) % num_groups
            c = masked_m[g]
            if c < cutlass.Int32(0):
                c = cutlass.Int32(0)
            if c > m_cap:
                c = m_cap
            mt = (c + cutlass.Int32(bm_mask)) >> cutlass.Int32(bm_shift)
            s_tile_off[s] = mt
            s = s + cutlass.Int32(bdim)
        cute.arch.barrier()

        if tidx < cutlass.Int32(32):
            lane = tidx
            base = cutlass.Int32(0)
            chunk = cutlass.Int32(0)
            while chunk < num_groups:
                idx = chunk + lane
                v = cutlass.Int32(0)
                if idx < num_groups:
                    v = s_tile_off[idx]
                incl = v
                sync_warp()
                for sh in cutlass.range_constexpr(5):
                    d = 1 << sh
                    u = _shfl_up_i32_g(incl, cutlass.Int32(d))
                    if lane >= cutlass.Int32(d):
                        incl = incl + u
                    sync_warp()
                if idx < num_groups:
                    s_tile_off[idx] = base + incl - v
                sync_warp()
                base = base + _shfl_idx_i32_g(incl, cutlass.Int32(31))
                chunk = chunk + cutlass.Int32(32)
            if lane == cutlass.Int32(0):
                s_tile_off[num_groups] = base
        cute.arch.barrier()


@cute.jit
def _decode_tile_id(
    tile_id: cutlass.Int32,
    num_n_tiles: cutlass.Int32,
    total_m_tiles: cutlass.Int32,
    group_block: cutlass.Int32,
    nt_pow2: cutlass.Int32,
    nt_shift: cutlass.Uint32,
    nt_mask: cutlass.Uint32,
):
    """Map linear tile_id -> (m_tile_global, n_tile) with pow2 fast path & optional 2D N-group blocking."""
    gb = group_block
    if gb < cutlass.Int32(1):
        gb = cutlass.Int32(1)
    m_glob = cutlass.Int32(0)
    n_tile = cutlass.Int32(0)
    if gb == cutlass.Int32(1):
        if nt_pow2 != cutlass.Int32(0):
            tu = cutlass.Uint32(tile_id)
            m_glob = cutlass.Int32(tu >> nt_shift)
            n_tile = cutlass.Int32(tu & nt_mask)
        else:
            m_glob = tile_id // num_n_tiles
            n_tile = tile_id - m_glob * num_n_tiles
    else:
        tiles_per_n_band = total_m_tiles * gb
        n_band = tile_id // tiles_per_n_band
        rem = tile_id - n_band * tiles_per_n_band
        n_start = n_band * gb
        n_width = num_n_tiles - n_start
        if n_width > gb:
            n_width = gb
        m_glob = rem // n_width
        n_tile = n_start + (rem - m_glob * n_width)
    return m_glob, n_tile


@cute.jit
def _lookup_group_from_m_tile(
    s_tile_off: cute.Tensor,
    m_glob: cutlass.Int32,
    num_groups: cutlass.Int32,
    perm_stride: cutlass.Int32,
):
    """Map m_glob -> (expert g, m_tile_in_g): O(1) direct SMEM read when every active expert <= 1 tile."""
    g = cutlass.Int32(0)
    m_tile_in_g = cutlass.Int32(0)
    use_direct = cutlass.Int32(0)
    if num_groups <= cutlass.Int32(256):
        if s_tile_off[cutlass.Int32(257)] != cutlass.Int32(0):
            use_direct = cutlass.Int32(1)
    if use_direct != cutlass.Int32(0):
        packed = s_tile_off[cutlass.Int32(258) + m_glob]
        g = packed & cutlass.Int32(0xFFFF)
        m_tile_in_g = packed >> cutlass.Int32(16)
    else:
        lo = cutlass.Int32(0)
        hi = num_groups - cutlass.Int32(1)
        while lo < hi:
            mid = (lo + hi + cutlass.Int32(1)) >> cutlass.Int32(1)
            if s_tile_off[mid] <= m_glob:
                lo = mid
            else:
                hi = mid - cutlass.Int32(1)
        m_tile_in_g = m_glob - s_tile_off[lo]
        g = lo
        if perm_stride != cutlass.Int32(1):
            g = (lo * perm_stride) % num_groups
    return g, m_tile_in_g


# =============================================================================
# Shared SwiGLU Epilogue Helpers (Prefill BM=128 & Mid-M BM=32 with BN=128)
# =============================================================================

@cute.jit
def _swiglu_quant_store_row_bn128(
    h0: cutlass.Float32,
    h1: cutlass.Float32,
    h2: cutlass.Float32,
    h3: cutlass.Float32,
    ax_self: cutlass.Float32,
    partner_ax: cutlass.Float32,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_base: cutlass.Int64,
    sd_base: cutlass.Int64,
    sd_stride: cutlass.Int64,
    r_in: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile_base: cutlass.Int32,
    wn: cutlass.Int32,
    inter: cutlass.Int32,
    lane: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Bit-exact quantize & coalesced store of 16 INTER cols (half of 32-col MXFP8 block)."""
    sync_warp()
    amax = fmax_f32(fmax_f32(ax_self, partner_ax), cutlass.Float32(1e-10))
    qs, byte_v, _ = e8m0_from_amax_ue8m0(amax)
    q_pack = fp8x4_from_scaled_f32(h0, h1, h2, h3, qs)

    base_lane = lane & cutlass.Int32(~3)
    sh = cutlass.Uint32(tid << cutlass.Int32(3))
    x0 = shfl_idx_u32(q_pack, base_lane)
    x1 = shfl_idx_u32(q_pack, base_lane + cutlass.Int32(1))
    x2 = shfl_idx_u32(q_pack, base_lane + cutlass.Int32(2))
    x3 = shfl_idx_u32(q_pack, base_lane + cutlass.Int32(3))
    out_w = (
        ((x0 >> sh) & cutlass.Uint32(0xFF))
        | (((x1 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
        | (((x2 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
        | (((x3 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
    )

    if r_in < rows_valid:
        j_base_u32 = (n_tile_base >> cutlass.Int32(3)) + (wn << cutlass.Int32(2))
        dq_off = (row_base + cutlass.Int64(r_in)) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64(j_base_u32 + tid)
        DQ_u32[dq_off] = out_w
        if (wn & cutlass.Int32(1)) == cutlass.Int32(0):
            if tid == cutlass.Int32(0):
                blk_idx = (n_tile_base >> cutlass.Int32(6)) + (wn >> cutlass.Int32(1))
                kp_out = blk_idx >> cutlass.Int32(2)
                byte_in_w = blk_idx & cutlass.Int32(3)
                word_idx = sd_base + cutlass.Int64(kp_out) * sd_stride + cutlass.Int64(r_in)
                SD_u8[(word_idx << cutlass.Int64(2)) + cutlass.Int64(byte_in_w)] = cutlass.Uint8(byte_v)


@cute.jit
def _swiglu_bn128_2mi_epilogue(
    acc: cute.Tensor,
    mi_base: cutlass.Constexpr[int],
    s_amax_base: cutlass.Uint32,
    D_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_base: cutlass.Int64,
    sd_base: cutlass.Int64,
    sd_stride: cutlass.Int64,
    m_tile_base: cutlass.Int32,
    m_w_base: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile_base: cutlass.Int32,
    wn: cutlass.Int32,
    inter: cutlass.Int32,
    lane: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
    sync_after_reads: cutlass.Constexpr[int],
    AMAX_SHIFT: cutlass.Constexpr[int],
    MATH_THREADS: cutlass.Constexpr[int],
):
    """Run SwiGLU + 32-col amax exchange + quantize + store for 2 mi tiles (32 rows/warp, BN=128)."""
    h_buf = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    ax_buf = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)

    for mi_loc in cutlass.range_constexpr(2):
        mi = mi_base + mi_loc
        r_loc0 = m_w_base + cutlass.Int32(mi * 16) + group
        r_loc1 = r_loc0 + cutlass.Int32(8)

        # Row A (slots 0=gate, 1=up)
        g01 = f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 1, 0])
        u01 = f32x2_to_bf16x2(acc[mi, 0, 1], acc[mi, 1, 1])
        ha0, ha1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g01, u01))
        g23 = f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 3, 0])
        u23 = f32x2_to_bf16x2(acc[mi, 2, 1], acc[mi, 3, 1])
        ha2, ha3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g23, u23))
        h_buf[2 * mi_loc, 0] = ha0
        h_buf[2 * mi_loc, 1] = ha1
        h_buf[2 * mi_loc, 2] = ha2
        h_buf[2 * mi_loc, 3] = ha3
        ax_a = fmax_f32(
            fmax_f32(fabs_f32(ha0), fabs_f32(ha1)),
            fmax_f32(fabs_f32(ha2), fabs_f32(ha3)),
        )
        ax_a = fmax_f32(ax_a, shfl_bfly_f32(ax_a, cutlass.Int32(2)))
        ax_a = fmax_f32(ax_a, shfl_bfly_f32(ax_a, cutlass.Int32(1)))
        ax_buf[2 * mi_loc] = ax_a

        # Row B (slots 2=gate, 3=up)
        g01_b = f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 1, 2])
        u01_b = f32x2_to_bf16x2(acc[mi, 0, 3], acc[mi, 1, 3])
        hb0, hb1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g01_b, u01_b))
        g23_b = f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 3, 2])
        u23_b = f32x2_to_bf16x2(acc[mi, 2, 3], acc[mi, 3, 3])
        hb2, hb3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g23_b, u23_b))
        h_buf[2 * mi_loc + 1, 0] = hb0
        h_buf[2 * mi_loc + 1, 1] = hb1
        h_buf[2 * mi_loc + 1, 2] = hb2
        h_buf[2 * mi_loc + 1, 3] = hb3
        ax_b = fmax_f32(
            fmax_f32(fabs_f32(hb0), fabs_f32(hb1)),
            fmax_f32(fabs_f32(hb2), fabs_f32(hb3)),
        )
        ax_b = fmax_f32(ax_b, shfl_bfly_f32(ax_b, cutlass.Int32(2)))
        ax_b = fmax_f32(ax_b, shfl_bfly_f32(ax_b, cutlass.Int32(1)))
        ax_buf[2 * mi_loc + 1] = ax_b

        if tid == cutlass.Int32(0):
            sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(AMAX_SHIFT)) + r_loc0) << cutlass.Int32(2)), ax_a)
            sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(AMAX_SHIFT)) + r_loc1) << cutlass.Int32(2)), ax_b)
        sync_warp()

    # Sync only the math warps; TMA producer warp is never blocked!
    named_barrier_sync(1, MATH_THREADS)
    partner_wn = wn ^ cutlass.Int32(1)
    r_loc_a0 = m_w_base + cutlass.Int32(mi_base * 16) + group
    r_loc_a1 = r_loc_a0 + cutlass.Int32(8)
    r_loc_b0 = r_loc_a0 + cutlass.Int32(16)
    r_loc_b1 = r_loc_b0 + cutlass.Int32(8)
    pax_a0 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(AMAX_SHIFT)) + r_loc_a0) << cutlass.Int32(2)))
    pax_a1 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(AMAX_SHIFT)) + r_loc_a1) << cutlass.Int32(2)))
    pax_b0 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(AMAX_SHIFT)) + r_loc_b0) << cutlass.Int32(2)))
    pax_b1 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(AMAX_SHIFT)) + r_loc_b1) << cutlass.Int32(2)))
    if cutlass.const_expr(sync_after_reads != 0):
        # Ensure all math warps finish reading s_amax before next persistent tile overwrites it
        named_barrier_sync(1, MATH_THREADS)

    _swiglu_quant_store_row_bn128(
        h_buf[0, 0], h_buf[0, 1], h_buf[0, 2], h_buf[0, 3],
        ax_buf[0], pax_a0, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_a0, rows_valid, n_tile_base, wn, inter, lane, tid,
    )
    _swiglu_quant_store_row_bn128(
        h_buf[1, 0], h_buf[1, 1], h_buf[1, 2], h_buf[1, 3],
        ax_buf[1], pax_a1, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_a1, rows_valid, n_tile_base, wn, inter, lane, tid,
    )
    _swiglu_quant_store_row_bn128(
        h_buf[2, 0], h_buf[2, 1], h_buf[2, 2], h_buf[2, 3],
        ax_buf[2], pax_b0, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_b0, rows_valid, n_tile_base, wn, inter, lane, tid,
    )
    _swiglu_quant_store_row_bn128(
        h_buf[3, 0], h_buf[3, 1], h_buf[3, 2], h_buf[3, 3],
        ax_buf[3], pax_b1, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_b1, rows_valid, n_tile_base, wn, inter, lane, tid,
    )


@cute.jit
def _swiglu_bn128_1mi_epilogue(
    acc: cute.Tensor,
    s_amax_base: cutlass.Uint32,
    D_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_base: cutlass.Int64,
    sd_base: cutlass.Int64,
    sd_stride: cutlass.Int64,
    m_tile_base: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile_base: cutlass.Int32,
    wn: cutlass.Int32,
    inter: cutlass.Int32,
    lane: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Run SwiGLU + 32-col amax exchange + quantize + store for 1 mi tile (BM=16, BN=128, double-buffered s_amax)."""
    r_loc0 = group
    r_loc1 = group + cutlass.Int32(8)

    g01 = f32x2_to_bf16x2(acc[0, 0, 0], acc[0, 1, 0])
    u01 = f32x2_to_bf16x2(acc[0, 0, 1], acc[0, 1, 1])
    ha0, ha1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g01, u01))
    g23 = f32x2_to_bf16x2(acc[0, 2, 0], acc[0, 3, 0])
    u23 = f32x2_to_bf16x2(acc[0, 2, 1], acc[0, 3, 1])
    ha2, ha3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g23, u23))
    ax_a = fmax_f32(
        fmax_f32(fabs_f32(ha0), fabs_f32(ha1)),
        fmax_f32(fabs_f32(ha2), fabs_f32(ha3)),
    )
    ax_a = fmax_f32(ax_a, shfl_bfly_f32(ax_a, cutlass.Int32(2)))
    ax_a = fmax_f32(ax_a, shfl_bfly_f32(ax_a, cutlass.Int32(1)))

    g01_b = f32x2_to_bf16x2(acc[0, 0, 2], acc[0, 1, 2])
    u01_b = f32x2_to_bf16x2(acc[0, 0, 3], acc[0, 1, 3])
    hb0, hb1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g01_b, u01_b))
    g23_b = f32x2_to_bf16x2(acc[0, 2, 2], acc[0, 3, 2])
    u23_b = f32x2_to_bf16x2(acc[0, 2, 3], acc[0, 3, 3])
    hb2, hb3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g23_b, u23_b))
    ax_b = fmax_f32(
        fmax_f32(fabs_f32(hb0), fabs_f32(hb1)),
        fmax_f32(fabs_f32(hb2), fabs_f32(hb3)),
    )
    ax_b = fmax_f32(ax_b, shfl_bfly_f32(ax_b, cutlass.Int32(2)))
    ax_b = fmax_f32(ax_b, shfl_bfly_f32(ax_b, cutlass.Int32(1)))

    if tid == cutlass.Int32(0):
        sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(4)) + r_loc0) << cutlass.Int32(2)), ax_a)
        sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(4)) + r_loc1) << cutlass.Int32(2)), ax_b)

    named_barrier_sync(1, 128)
    partner_wn = wn ^ cutlass.Int32(1)
    pax_a = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(4)) + r_loc0) << cutlass.Int32(2)))
    pax_b = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(4)) + r_loc1) << cutlass.Int32(2)))

    _swiglu_quant_store_row_bn128(
        ha0, ha1, ha2, ha3, ax_a, pax_a, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc0, rows_valid, n_tile_base, wn, inter, lane, tid,
    )
    _swiglu_quant_store_row_bn128(
        hb0, hb1, hb2, hb3, ax_b, pax_b, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc1, rows_valid, n_tile_base, wn, inter, lane, tid,
    )


@cute.jit
def _swiglu_bn256_store_row(
    h0: cutlass.Float32, h1: cutlass.Float32, h2: cutlass.Float32, h3: cutlass.Float32,
    h4: cutlass.Float32, h5: cutlass.Float32, h6: cutlass.Float32, h7: cutlass.Float32,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_base: cutlass.Int64,
    sd_base: cutlass.Int64,
    sd_stride: cutlass.Int64,
    r_in: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile: cutlass.Int32,
    wn: cutlass.Int32,
    inter: cutlass.Int32,
    lane: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier in-warp 32-col MXFP8 SwiGLU quantize + store (BN=256)."""
    sync_warp()
    ax_lo = fmax_f32(fmax_f32(fabs_f32(h0), fabs_f32(h1)), fmax_f32(fabs_f32(h2), fabs_f32(h3)))
    ax_hi = fmax_f32(fmax_f32(fabs_f32(h4), fabs_f32(h5)), fmax_f32(fabs_f32(h6), fabs_f32(h7)))
    ax = fmax_f32(ax_lo, ax_hi)
    ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(2)))
    ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(1)))
    amax = fmax_f32(ax, cutlass.Float32(1e-10))
    qs, byte_v, _ = e8m0_from_amax_ue8m0(amax)

    q_lo = fp8x4_from_scaled_f32(h0, h1, h2, h3, qs)
    q_hi = fp8x4_from_scaled_f32(h4, h5, h6, h7, qs)

    base_lane = lane & cutlass.Int32(~3)
    sh = cutlass.Uint32(tid << cutlass.Int32(3))
    x0 = shfl_idx_u32(q_lo, base_lane)
    x1 = shfl_idx_u32(q_lo, base_lane + cutlass.Int32(1))
    x2 = shfl_idx_u32(q_lo, base_lane + cutlass.Int32(2))
    x3 = shfl_idx_u32(q_lo, base_lane + cutlass.Int32(3))
    out_w0 = (
        ((x0 >> sh) & cutlass.Uint32(0xFF))
        | (((x1 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
        | (((x2 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
        | (((x3 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
    )
    y0 = shfl_idx_u32(q_hi, base_lane)
    y1 = shfl_idx_u32(q_hi, base_lane + cutlass.Int32(1))
    y2 = shfl_idx_u32(q_hi, base_lane + cutlass.Int32(2))
    y3 = shfl_idx_u32(q_hi, base_lane + cutlass.Int32(3))
    out_w1 = (
        ((y0 >> sh) & cutlass.Uint32(0xFF))
        | (((y1 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
        | (((y2 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
        | (((y3 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
    )

    if r_in < rows_valid:
        j_base_u32 = (n_tile << cutlass.Int32(5)) + (wn << cutlass.Int32(3))
        dq_row = (row_base + cutlass.Int64(r_in)) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64(j_base_u32)
        DQ_u32[dq_row + cutlass.Int64(tid)] = out_w0
        DQ_u32[dq_row + cutlass.Int64(tid + cutlass.Int32(4))] = out_w1
        if tid == cutlass.Int32(0):
            word_idx = sd_base + cutlass.Int64(n_tile) * sd_stride + cutlass.Int64(r_in)
            SD_u8[(word_idx << cutlass.Int64(2)) + cutlass.Int64(wn)] = cutlass.Uint8(byte_v)


@cute.jit
def _swiglu_bn256_mi2_epilogue(
    acc: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_base: cutlass.Int64,
    sd_base: cutlass.Int64,
    sd_stride: cutlass.Int64,
    m_tile_base: cutlass.Int32,
    m_w_base: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile: cutlass.Int32,
    wn: cutlass.Int32,
    inter: cutlass.Int32,
    lane: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier SwiGLU+MXFP8 epilogue for BM=64 BN=256 (MI=2, NI=8, 32 INTER cols/warp)."""
    for mi in cutlass.range_constexpr(2):
        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
        r_in1 = r_in0 + cutlass.Int32(8)

        # Row A (slots 0=gate, 1=up)
        ha0, ha1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(
            f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 1, 0]),
            f32x2_to_bf16x2(acc[mi, 0, 1], acc[mi, 1, 1]),
        ))
        ha2, ha3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(
            f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 3, 0]),
            f32x2_to_bf16x2(acc[mi, 2, 1], acc[mi, 3, 1]),
        ))
        ha4, ha5 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(
            f32x2_to_bf16x2(acc[mi, 4, 0], acc[mi, 5, 0]),
            f32x2_to_bf16x2(acc[mi, 4, 1], acc[mi, 5, 1]),
        ))
        ha6, ha7 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(
            f32x2_to_bf16x2(acc[mi, 6, 0], acc[mi, 7, 0]),
            f32x2_to_bf16x2(acc[mi, 6, 1], acc[mi, 7, 1]),
        ))
        _swiglu_bn256_store_row(
            ha0, ha1, ha2, ha3, ha4, ha5, ha6, ha7,
            DQ_u32, SD_u8, row_base, sd_base, sd_stride,
            r_in0, rows_valid, n_tile, wn, inter, lane, tid,
        )

        # Row B (slots 2=gate, 3=up)
        hb0, hb1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(
            f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 1, 2]),
            f32x2_to_bf16x2(acc[mi, 0, 3], acc[mi, 1, 3]),
        ))
        hb2, hb3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(
            f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 3, 2]),
            f32x2_to_bf16x2(acc[mi, 2, 3], acc[mi, 3, 3]),
        ))
        hb4, hb5 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(
            f32x2_to_bf16x2(acc[mi, 4, 2], acc[mi, 5, 2]),
            f32x2_to_bf16x2(acc[mi, 4, 3], acc[mi, 5, 3]),
        ))
        hb6, hb7 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(
            f32x2_to_bf16x2(acc[mi, 6, 2], acc[mi, 7, 2]),
            f32x2_to_bf16x2(acc[mi, 6, 3], acc[mi, 7, 3]),
        ))
        _swiglu_bn256_store_row(
            hb0, hb1, hb2, hb3, hb4, hb5, hb6, hb7,
            DQ_u32, SD_u8, row_base, sd_base, sd_stride,
            r_in1, rows_valid, n_tile, wn, inter, lane, tid,
        )


# =============================================================================
# Prefill Grouped MXFP8 Kernel: Warp-Specialized 2D/3D TMA BM=128 BN=128 BK=128
# 2-stage Swizzle<3,4,3> TMA ring + 1D TMA scales + mbarrier, cluster=[1,1,1]
# 288 threads: warps 0..7 = 8 math warps (2x4 = 64x32/warp), warp 8 = TMA producer
# EPI: 0 = plain bf16 (STG.128), 1 = fused SwiGLU+MXFP8, 2 = fused weighted combine
# COMPACT: 0 = masked 3D TMA A[G,m_cap,K], 1 = compact 2D TMA A[R,K]
# =============================================================================

@cute.jit
def _mma_row4(
    acc: cute.Tensor,
    mi: cutlass.Constexpr[int],
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    b1_1: cutlass.Uint32,
    b2_0: cutlass.Uint32,
    b2_1: cutlass.Uint32,
    b3_0: cutlass.Uint32,
    b3_1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    byte_sel: cutlass.Constexpr[int],
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 0, 0], acc[mi, 0, 1], acc[mi, 0, 2], acc[mi, 0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, byte_sel, byte_sel,
    )
    acc[mi, 0, 0] = r0
    acc[mi, 0, 1] = r1
    acc[mi, 0, 2] = r2
    acc[mi, 0, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 1, 0], acc[mi, 1, 1], acc[mi, 1, 2], acc[mi, 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, byte_sel, byte_sel,
    )
    acc[mi, 1, 0] = r0
    acc[mi, 1, 1] = r1
    acc[mi, 1, 2] = r2
    acc[mi, 1, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 2, 0], acc[mi, 2, 1], acc[mi, 2, 2], acc[mi, 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, byte_sel, byte_sel,
    )
    acc[mi, 2, 0] = r0
    acc[mi, 2, 1] = r1
    acc[mi, 2, 2] = r2
    acc[mi, 2, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 3, 0], acc[mi, 3, 1], acc[mi, 3, 2], acc[mi, 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, byte_sel, byte_sel,
    )
    acc[mi, 3, 0] = r0
    acc[mi, 3, 1] = r1
    acc[mi, 3, 2] = r2
    acc[mi, 3, 3] = r3


@cute.jit
def _prefill_compute_bk128_regs(
    sA_stage: cutlass.Uint32,
    sB_stage: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfa2: cutlass.Uint32,
    sfa3: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    acc: cute.Tensor,
    mbar_empty_u32: cutlass.Uint32,
):
    """Execute 64 consecutive QMMA.SF.16832 (4 k32 x 4 mi x 4 ni) with register-resident scales."""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        xor_cur = k32 * 32
        xor_nxt = (k32 + 1) * 32
        ldA_cur = ldA_off0 ^ cutlass.Uint32(xor_cur)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32(xor_nxt)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32(xor_nxt)

        _mma_row4(
            acc, 0, a0_0, a0_1, a0_2, a0_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa0, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_cur + cutlass.Uint32(4096))

        _mma_row4(
            acc, 1, a1_0, a1_1, a1_2, a1_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa1, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_cur + cutlass.Uint32(6144))

        _mma_row4(
            acc, 2, a0_0, a0_1, a0_2, a0_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa2, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 0, 0], acc[3, 0, 1], acc[3, 0, 2], acc[3, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa3, sfb0, k32, k32,
        )
        acc[3, 0, 0] = r0
        acc[3, 0, 1] = r1
        acc[3, 0, 2] = r2
        acc[3, 0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 1, 0], acc[3, 1, 1], acc[3, 1, 2], acc[3, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa3, sfb1, k32, k32,
        )
        acc[3, 1, 0] = r0
        acc[3, 1, 1] = r1
        acc[3, 1, 2] = r2
        acc[3, 1, 3] = r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 2, 0], acc[3, 2, 1], acc[3, 2, 2], acc[3, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa3, sfb2, k32, k32,
        )
        acc[3, 2, 0] = r0
        acc[3, 2, 1] = r1
        acc[3, 2, 2] = r2
        acc[3, 2, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 3, 0], acc[3, 3, 1], acc[3, 3, 2], acc[3, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa3, sfb3, k32, k32,
        )
        acc[3, 3, 0] = r0
        acc[3, 3, 1] = r1
        acc[3, 3, 2] = r2
        acc[3, 3, 3] = r3
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_nxt + cutlass.Uint32(2048))
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_nxt + cutlass.Uint32(2048))

    # k32 = 3 (bytes 96..127): release ab_empty immediately after final ldmatrix_x4!
    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _mma_row4(
        acc, 0, a0_0, a0_1, a0_2, a0_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa0, sfb0, sfb1, sfb2, sfb3, 3,
    )
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_3 + cutlass.Uint32(4096))

    _mma_row4(
        acc, 1, a1_0, a1_1, a1_2, a1_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa1, sfb0, sfb1, sfb2, sfb3, 3,
    )
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_3 + cutlass.Uint32(6144))

    # Issue #11 MANDATORY: generic->async proxy fence before arriving on empty barrier!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty_u32)

    _mma_row4(
        acc, 2, a0_0, a0_1, a0_2, a0_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa2, sfb0, sfb1, sfb2, sfb3, 3,
    )
    _mma_row4(
        acc, 3, a1_0, a1_1, a1_2, a1_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa3, sfb0, sfb1, sfb2, sfb3, 3,
    )


@cute.jit
def _prefill_compute_bk128(
    sA_stage: cutlass.Uint32,
    sB_stage: cutlass.Uint32,
    sSF_stage: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sSA_rel: cutlass.Uint32,
    sSB_rel: cutlass.Uint32,
    acc: cute.Tensor,
    mbar_empty_u32: cutlass.Uint32,
):
    """Execute 64 consecutive QMMA.SF.16832 (4 k32 x 4 mi x 4 ni) with SMEM TMA scales."""
    sf_a = sSF_stage + sSA_rel
    sf_b = sSF_stage + sSB_rel
    sfa0 = lds32(sf_a)
    sfa1 = lds32(sf_a + cutlass.Uint32(64))
    sfa2 = lds32(sf_a + cutlass.Uint32(128))
    sfa3 = lds32(sf_a + cutlass.Uint32(192))
    sfb0 = lds32(sf_b)
    sfb1 = lds32(sf_b + cutlass.Uint32(32))
    sfb2 = lds32(sf_b + cutlass.Uint32(64))
    sfb3 = lds32(sf_b + cutlass.Uint32(96))
    _prefill_compute_bk128_regs(
        sA_stage, sB_stage, ldA_off0, ldB_off0,
        sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
        acc, mbar_empty_u32,
    )


@cute.jit
def _issue_prefill_full_stage(
    tma_a: cute.CopyAtom,
    tma_b: cute.CopyAtom,
    sA_st: cute.Tensor,
    sB_st: cute.Tensor,
    gA_tile: cute.Tensor,
    gB_tile: cute.Tensor,
    sSF_st_u32: cutlass.Uint32,
    gSA_p: cutlass.Uint64,
    gSB_p: cutlass.Uint64,
    sa_bytes: cutlass.Uint32,
    tx_bytes: cutlass.Uint32,
    mbar_full_u32: cutlass.Uint32,
    mbar_empty_u32: cutlass.Uint32,
    mbar_full_ptr,
    empty_parity: cutlass.Int32,
    cp_a: cutlass.Int64,
    cp_b: cutlass.Int64,
):
    """Single-lane TMA producer stage issue (wait empty, expect_tx, SA/SB 1D TMA, A/B 2D/3D TMA)."""
    mbarrier_wait_u32(mbar_empty_u32, empty_parity)
    tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA_st, gA_tile)
    tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB_st, gB_tile)
    mbarrier_arrive_expect_tx_u32(mbar_full_u32, tx_bytes)
    cp_async_bulk_1d(sSF_st_u32, gSA_p, sa_bytes, mbar_full_u32)
    cp_async_bulk_1d(sSF_st_u32 + cutlass.Uint32(512), gSB_p, cutlass.Uint32(512), mbar_full_u32)
    cute.copy(tma_a, tAgA, tAsA, tma_bar_ptr=mbar_full_ptr, cache_policy=cp_a)
    cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=mbar_full_ptr, cache_policy=cp_b)


@cute.jit
def _moe_grouped_prefill_body(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    pdl: cutlass.Int32,
    EPI: cutlass.Constexpr[int],
    COMPACT: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_tile_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    sSF = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=8)
    s_amax_base = cutlass.Uint32(0)
    if cutlass.const_expr(EPI == 1):
        s_amax = smem.allocate_tensor(cutlass.Float32, cute.make_layout((512,)), byte_alignment=16)
        s_amax_base = cutlass.Uint32(s_amax.iterator.toint())

    sA_base = cutlass.Uint32(sA.iterator.toint())
    sB_base = cutlass.Uint32(sB.iterator.toint())
    sSF_base = cutlass.Uint32(sSF.iterator.toint())
    mbar_full0_u32 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_full1_u32 = mbar_full0_u32 + cutlass.Uint32(8)
    mbar_empty0_u32 = mbar_full0_u32 + cutlass.Uint32(16)
    mbar_empty1_u32 = mbar_full0_u32 + cutlass.Uint32(24)

    # Pre-PDL-wait prologue: descriptor prefetch, mbarrier init, and prefix scan over
    # grandparent-or-older masked_m (single CTA barrier for G <= 128!).
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full0_u32, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full1_u32, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty0_u32, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty1_u32, cutlass.Int32(256))
        fence_mbarrier_init_release()

    max_rows = m_cap
    if cutlass.const_expr(COMPACT == 1):
        max_rows = act_rows

    if pdl == cutlass.Int32(1):
        pdl_wait_fence()

    _build_tile_prefix(s_tile_off, masked_m, num_groups, max_rows, perm_stride, tidx, 288, 7, 127)

    total_m_tiles = s_tile_off[num_groups]
    num_n_tiles = N >> cutlass.Int32(7)
    total_tiles = total_m_tiles * num_n_tiles
    if total_tiles > cutlass.Int32(0):
        nt_u = cutlass.Uint32(num_n_tiles)
        nt_mask = nt_u - cutlass.Uint32(1)
        nt_pow2 = cutlass.Int32(0)
        if (nt_u & nt_mask) == cutlass.Uint32(0):
            nt_pow2 = cutlass.Int32(1)
        nt_shift = _bfind_u32_g(nt_u)
        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        num_kp = K >> cutlass.Int32(7)

        if warp_id == cutlass.Int32(8):
            # --- Producer Warp (Warp 8): single-lane TMA A/B + 1D TMA SA/SB, pre-wait B/SFB prefetch ---
            if lane == cutlass.Int32(0):
                sA_0 = cute.group_modes(cute.slice_(sA, (None, None, 0)), 0, 2)
                sA_1 = cute.group_modes(cute.slice_(sA, (None, None, 1)), 0, 2)
                sB_0 = cute.group_modes(cute.slice_(sB, (None, None, 0)), 0, 2)
                sB_1 = cute.group_modes(cute.slice_(sB, (None, None, 1)), 0, 2)

                gSA_base = cutlass.Uint64(SA_u32.iterator.toint())
                gSW_base = cutlass.Uint64(SW_u32.iterator.toint())
                gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))
                cp_norm = _l2_evict_normal_policy()
                cp_a = _l2_evict_last_policy()
                if cutlass.Int64(total_m_tiles) * cutlass.Int64(128) * cutlass.Int64(K) > cutlass.Int64(16777216):
                    cp_a = cp_norm
                cp_b_ef = _l2_evict_first_policy()

                g0 = cutlass.Int32(0)
                n_tile0 = cutlass.Int32(0)
                m_tma_tile0 = cutlass.Int32(0)
                sa_bytes0 = cutlass.Uint32(0)
                tx_bytes0 = cutlass.Uint32(0)
                gSA_p0 = cutlass.Uint64(0)
                gSA_step0 = cutlass.Uint64(0)
                gSB_p0 = cutlass.Uint64(0)
                cp_b0 = cp_norm

                if bidx < total_tiles:
                    m_glob0, n_tile0 = _decode_tile_id(bidx, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                    g0, m_tile_in_g0 = _lookup_group_from_m_tile(s_tile_off, m_glob0, num_groups, perm_stride)
                    if masked_m[g0] <= cutlass.Int32(128):
                        cp_b0 = cp_b_ef
                    m_tile_base0 = m_tile_in_g0 << cutlass.Int32(7)
                    n_tile_base0 = n_tile0 << cutlass.Int32(7)
                    m_tma_tile0 = m_tile_in_g0
                    sa_rows0 = cutlass.Int32(128)
                    if cutlass.const_expr(COMPACT == 1):
                        b0_0 = blk0[g0]
                        m_tma_tile0 = b0_0 + m_tile_in_g0
                        row_base0_i32 = b0_0 << cutlass.Int32(7)
                        sa_rows0 = min_i32(cutlass.Int32(128), act_rows - (row_base0_i32 + m_tile_base0))
                        gSA_p0 = gSA_base + cutlass.Uint64((cutlass.Int64(row_base0_i32) + cutlass.Int64(m_tile_base0)) << cutlass.Int64(2))
                        gSA_step0 = cutlass.Uint64(cutlass.Int64(act_rows) << cutlass.Int64(2))
                    else:
                        sa_rows0 = min_i32(cutlass.Int32(128), m_cap - m_tile_base0)
                        sa_g_off0 = cutlass.Int64(g0) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap) + cutlass.Int64(m_tile_base0)
                        gSA_p0 = gSA_base + cutlass.Uint64(sa_g_off0 << cutlass.Int64(2))
                        gSA_step0 = cutlass.Uint64(cutlass.Int64(m_cap) << cutlass.Int64(2))
                    sa_bytes0 = cutlass.Uint32(sa_rows0 << cutlass.Int32(2))
                    tx_bytes0 = cutlass.Uint32(33280) + sa_bytes0
                    sw_g_off0 = cutlass.Int64(g0) * cutlass.Int64(num_kp) * cutlass.Int64(N) + cutlass.Int64(n_tile_base0)
                    gSB_p0 = gSW_base + cutlass.Uint64(sw_g_off0 << cutlass.Int64(2))

                    # Pre-PDL-wait static weight prefetch (B + SFB) for tile 0 stages 0..1
                    if cutlass.Int32(0) < num_kp:
                        gB_pre0 = cute.group_modes(
                            cute.slice_(cute.local_tile(mB_tma, (128, 128, 1), (n_tile0, cutlass.Int32(0), g0)), (None, None, 0)),
                            0, 2,
                        )
                        tBsB0, tBgB0 = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB_0, gB_pre0)
                        mbarrier_arrive_expect_tx_u32(mbar_full0_u32, tx_bytes0)
                        cp_async_bulk_1d(sSF_base + cutlass.Uint32(512), gSB_p0, cutlass.Uint32(512), mbar_full0_u32)
                        cute.copy(tma_b, tBgB0, tBsB0, tma_bar_ptr=s_mbar.iterator, cache_policy=cp_b0)
                        gSB_p0 = gSB_p0 + gSB_step
                    if cutlass.Int32(1) < num_kp:
                        gB_pre1 = cute.group_modes(
                            cute.slice_(cute.local_tile(mB_tma, (128, 128, 1), (n_tile0, cutlass.Int32(1), g0)), (None, None, 0)),
                            0, 2,
                        )
                        tBsB1, tBgB1 = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB_1, gB_pre1)
                        mbarrier_arrive_expect_tx_u32(mbar_full1_u32, tx_bytes0)
                        cp_async_bulk_1d(sSF_base + cutlass.Uint32(1536), gSB_p0, cutlass.Uint32(512), mbar_full1_u32)
                        cute.copy(tma_b, tBgB1, tBsB1, tma_bar_ptr=s_mbar.iterator + 1, cache_policy=cp_b0)
                        gSB_p0 = gSB_p0 + gSB_step

                if pdl == cutlass.Int32(2):
                    pdl_wait_fence()

                stage = cutlass.Int32(0)
                empty_parity = cutlass.Int32(1)
                if bidx < total_tiles:
                    # Finish tile 0 activation loads (A + SFA) for pre-waited stages 0..1
                    if cutlass.Int32(0) < num_kp:
                        if cutlass.const_expr(COMPACT == 1):
                            gA_pre0 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile0, cutlass.Int32(0))), 0, 2)
                        else:
                            gA_pre0 = cute.group_modes(
                                cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile0, cutlass.Int32(0), g0)), (None, None, 0)),
                                0, 2,
                            )
                        tAsA0, tAgA0 = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA_0, gA_pre0)
                        cp_async_bulk_1d(sSF_base, gSA_p0, sa_bytes0, mbar_full0_u32)
                        cute.copy(tma_a, tAgA0, tAsA0, tma_bar_ptr=s_mbar.iterator, cache_policy=cp_a)
                        gSA_p0 = gSA_p0 + gSA_step0
                        stage = cutlass.Int32(1)
                    if cutlass.Int32(1) < num_kp:
                        if cutlass.const_expr(COMPACT == 1):
                            gA_pre1 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile0, cutlass.Int32(1))), 0, 2)
                        else:
                            gA_pre1 = cute.group_modes(
                                cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile0, cutlass.Int32(1), g0)), (None, None, 0)),
                                0, 2,
                            )
                        tAsA1, tAgA1 = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA_1, gA_pre1)
                        cp_async_bulk_1d(sSF_base + cutlass.Uint32(1024), gSA_p0, sa_bytes0, mbar_full1_u32)
                        cute.copy(tma_a, tAgA1, tAsA1, tma_bar_ptr=s_mbar.iterator + 1, cache_policy=cp_a)
                        gSA_p0 = gSA_p0 + gSA_step0
                        stage = cutlass.Int32(0)
                        empty_parity = cutlass.Int32(0)

                    # Finish remaining kp = 2..num_kp-1 of tile 0 (2x unrolled fast path for even num_kp)
                    kp0 = cutlass.Int32(2)
                    if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                        while kp0 < num_kp:
                            if cutlass.const_expr(COMPACT == 1):
                                gA_e0 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile0, kp0)), 0, 2)
                                gA_e1 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile0, kp0 + cutlass.Int32(1))), 0, 2)
                            else:
                                gA_e0 = cute.group_modes(
                                    cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile0, kp0, g0)), (None, None, 0)),
                                    0, 2,
                                )
                                gA_e1 = cute.group_modes(
                                    cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile0, kp0 + cutlass.Int32(1), g0)), (None, None, 0)),
                                    0, 2,
                                )
                            gB_e0 = cute.group_modes(
                                cute.slice_(cute.local_tile(mB_tma, (128, 128, 1), (n_tile0, kp0, g0)), (None, None, 0)),
                                0, 2,
                            )
                            gB_e1 = cute.group_modes(
                                cute.slice_(cute.local_tile(mB_tma, (128, 128, 1), (n_tile0, kp0 + cutlass.Int32(1), g0)), (None, None, 0)),
                                0, 2,
                            )
                            _issue_prefill_full_stage(
                                tma_a, tma_b, sA_0, sB_0, gA_e0, gB_e0,
                                sSF_base, gSA_p0, gSB_p0, sa_bytes0, tx_bytes0,
                                mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity, cp_a, cp_b0,
                            )
                            gSA_p0 = gSA_p0 + gSA_step0
                            gSB_p0 = gSB_p0 + gSB_step
                            _issue_prefill_full_stage(
                                tma_a, tma_b, sA_1, sB_1, gA_e1, gB_e1,
                                sSF_base + cutlass.Uint32(1024), gSA_p0, gSB_p0, sa_bytes0, tx_bytes0,
                                mbar_full1_u32, mbar_empty1_u32, s_mbar.iterator + 1, empty_parity, cp_a, cp_b0,
                            )
                            gSA_p0 = gSA_p0 + gSA_step0
                            gSB_p0 = gSB_p0 + gSB_step
                            empty_parity = empty_parity ^ cutlass.Int32(1)
                            kp0 = kp0 + cutlass.Int32(2)
                    else:
                        while kp0 < num_kp:
                            if cutlass.const_expr(COMPACT == 1):
                                gA_t0 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile0, kp0)), 0, 2)
                            else:
                                gA_t0 = cute.group_modes(
                                    cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile0, kp0, g0)), (None, None, 0)),
                                    0, 2,
                                )
                            gB_t0 = cute.group_modes(
                                cute.slice_(cute.local_tile(mB_tma, (128, 128, 1), (n_tile0, kp0, g0)), (None, None, 0)),
                                0, 2,
                            )
                            if stage == cutlass.Int32(0):
                                _issue_prefill_full_stage(
                                    tma_a, tma_b, sA_0, sB_0, gA_t0, gB_t0,
                                    sSF_base, gSA_p0, gSB_p0, sa_bytes0, tx_bytes0,
                                    mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity, cp_a, cp_b0,
                                )
                            else:
                                _issue_prefill_full_stage(
                                    tma_a, tma_b, sA_1, sB_1, gA_t0, gB_t0,
                                    sSF_base + cutlass.Uint32(1024), gSA_p0, gSB_p0, sa_bytes0, tx_bytes0,
                                    mbar_full1_u32, mbar_empty1_u32, s_mbar.iterator + 1, empty_parity, cp_a, cp_b0,
                                )
                            gSA_p0 = gSA_p0 + gSA_step0
                            gSB_p0 = gSB_p0 + gSB_step
                            stage = stage ^ cutlass.Int32(1)
                            if stage == cutlass.Int32(0):
                                empty_parity = empty_parity ^ cutlass.Int32(1)
                            kp0 = kp0 + cutlass.Int32(1)

                    # Subsequent persistent tiles in continuous cross-tile TMA ring
                    tile_id = bidx + gdim
                    while tile_id < total_tiles:
                        m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                        g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                        cp_b = cp_norm
                        if masked_m[g] <= cutlass.Int32(128):
                            cp_b = cp_b_ef
                        m_tile_base = m_tile_in_g << cutlass.Int32(7)
                        n_tile_base = n_tile << cutlass.Int32(7)

                        m_tma_tile = m_tile_in_g
                        sa_rows = cutlass.Int32(128)
                        gSA_p = cutlass.Uint64(0)
                        gSA_step = cutlass.Uint64(0)
                        if cutlass.const_expr(COMPACT == 1):
                            b0 = blk0[g]
                            m_tma_tile = b0 + m_tile_in_g
                            row_base_i32 = b0 << cutlass.Int32(7)
                            sa_rows = min_i32(cutlass.Int32(128), act_rows - (row_base_i32 + m_tile_base))
                            gSA_p = gSA_base + cutlass.Uint64((cutlass.Int64(row_base_i32) + cutlass.Int64(m_tile_base)) << cutlass.Int64(2))
                            gSA_step = cutlass.Uint64(cutlass.Int64(act_rows) << cutlass.Int64(2))
                        else:
                            sa_rows = min_i32(cutlass.Int32(128), m_cap - m_tile_base)
                            sa_g_off = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap) + cutlass.Int64(m_tile_base)
                            gSA_p = gSA_base + cutlass.Uint64(sa_g_off << cutlass.Int64(2))
                            gSA_step = cutlass.Uint64(cutlass.Int64(m_cap) << cutlass.Int64(2))

                        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
                        tx_bytes = cutlass.Uint32(33280) + sa_bytes
                        sw_g_off = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
                        gSB_p = gSW_base + cutlass.Uint64(sw_g_off << cutlass.Int64(2))

                        kp = cutlass.Int32(0)
                        if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                            while kp < num_kp:
                                if cutlass.const_expr(COMPACT == 1):
                                    gA_k0 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile, kp)), 0, 2)
                                    gA_k1 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile, kp + cutlass.Int32(1))), 0, 2)
                                else:
                                    gA_k0 = cute.group_modes(
                                        cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile, kp, g)), (None, None, 0)),
                                        0, 2,
                                    )
                                    gA_k1 = cute.group_modes(
                                        cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile, kp + cutlass.Int32(1), g)), (None, None, 0)),
                                        0, 2,
                                    )
                                gB_k0 = cute.group_modes(
                                    cute.slice_(cute.local_tile(mB_tma, (128, 128, 1), (n_tile, kp, g)), (None, None, 0)),
                                    0, 2,
                                )
                                gB_k1 = cute.group_modes(
                                    cute.slice_(cute.local_tile(mB_tma, (128, 128, 1), (n_tile, kp + cutlass.Int32(1), g)), (None, None, 0)),
                                    0, 2,
                                )
                                _issue_prefill_full_stage(
                                    tma_a, tma_b, sA_0, sB_0, gA_k0, gB_k0,
                                    sSF_base, gSA_p, gSB_p, sa_bytes, tx_bytes,
                                    mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity, cp_a, cp_b,
                                )
                                gSA_p = gSA_p + gSA_step
                                gSB_p = gSB_p + gSB_step
                                _issue_prefill_full_stage(
                                    tma_a, tma_b, sA_1, sB_1, gA_k1, gB_k1,
                                    sSF_base + cutlass.Uint32(1024), gSA_p, gSB_p, sa_bytes, tx_bytes,
                                    mbar_full1_u32, mbar_empty1_u32, s_mbar.iterator + 1, empty_parity, cp_a, cp_b,
                                )
                                gSA_p = gSA_p + gSA_step
                                gSB_p = gSB_p + gSB_step
                                empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp = kp + cutlass.Int32(2)
                        else:
                            while kp < num_kp:
                                if cutlass.const_expr(COMPACT == 1):
                                    gA_tile = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile, kp)), 0, 2)
                                else:
                                    gA_tile = cute.group_modes(
                                        cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile, kp, g)), (None, None, 0)),
                                        0, 2,
                                    )
                                gB_tile = cute.group_modes(
                                    cute.slice_(cute.local_tile(mB_tma, (128, 128, 1), (n_tile, kp, g)), (None, None, 0)),
                                    0, 2,
                                )
                                if stage == cutlass.Int32(0):
                                    _issue_prefill_full_stage(
                                        tma_a, tma_b, sA_0, sB_0, gA_tile, gB_tile,
                                        sSF_base, gSA_p, gSB_p, sa_bytes, tx_bytes,
                                        mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity, cp_a, cp_b,
                                    )
                                else:
                                    _issue_prefill_full_stage(
                                        tma_a, tma_b, sA_1, sB_1, gA_tile, gB_tile,
                                        sSF_base + cutlass.Uint32(1024), gSA_p, gSB_p, sa_bytes, tx_bytes,
                                        mbar_full1_u32, mbar_empty1_u32, s_mbar.iterator + 1, empty_parity, cp_a, cp_b,
                                    )
                                gSA_p = gSA_p + gSA_step
                                gSB_p = gSB_p + gSB_step
                                stage = stage ^ cutlass.Int32(1)
                                if stage == cutlass.Int32(0):
                                    empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp = kp + cutlass.Int32(1)
                        tile_id = tile_id + gdim
        else:
            # --- Math Warps (Warps 0..7): 2x4 = 64x32/warp, 64 QMMAs/stage ---
            wm = warp_id >> cutlass.Int32(2)    # 0..1 (64 M-rows/warp)
            wn = warp_id & cutlass.Int32(3)     # 0..3 (32 N-cols/warp)
            group = lane >> cutlass.Int32(2)    # 0..7
            tid = lane & cutlass.Int32(3)       # 0..3
            m_w_base = wm << cutlass.Int32(6)
            n_w_base = wn << cutlass.Int32(5)

            a_row0 = m_w_base + (lane & cutlass.Int32(15))
            a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
            ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

            b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
            b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
            ldB_off0 = cutlass.Uint32((b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

            la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
            lb_row = n_w_base + group
            sSA_rel = cutlass.Uint32(la_row << cutlass.Int32(2))
            sSB_rel = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

            inter = N >> cutlass.Int32(1)
            num_kp_out = inter >> cutlass.Int32(7)
            D_base = cutlass.Uint64(D_u32.iterator.toint())

            # Pre-PDL-wait decode of tile 0 (masked_m / blk0 are grandparent-or-older)
            g = cutlass.Int32(0)
            m_tile_in_g = cutlass.Int32(0)
            n_tile = cutlass.Int32(0)
            rows_valid = cutlass.Int32(0)
            row_base = cutlass.Int64(0)
            if bidx < total_tiles:
                m_glob, n_tile = _decode_tile_id(bidx, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                rows_valid = masked_m[g]
                if rows_valid > max_rows:
                    rows_valid = max_rows
                if cutlass.const_expr(COMPACT == 1):
                    row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
                else:
                    row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)

            if pdl == cutlass.Int32(2):
                pdl_wait_fence()
            if bidx >= total_tiles:
                if pdl != cutlass.Int32(0):
                    if tidx == cutlass.Int32(0):
                        # D2': trigger only after this kernel's own wait (FC1 sits between routing and FC2; REVERT_NOTES.md)
                        pdl_launch_dependents_fence()

            acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)

            stage = cutlass.Int32(0)
            full_parity = cutlass.Int32(0)
            tile_id = bidx
            while tile_id < total_tiles:
                if tile_id + gdim >= total_tiles:
                    if pdl != cutlass.Int32(0):
                        if tidx == cutlass.Int32(0):
                            # D2': trigger only after this kernel's own wait (FC1 sits between routing and FC2; REVERT_NOTES.md)
                            pdl_launch_dependents_fence()
                m_tile_base = m_tile_in_g << cutlass.Int32(7)
                n_tile_base = n_tile << cutlass.Int32(7)

                acc.fill(0.0)

                kp = cutlass.Int32(0)
                if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                    while kp < num_kp:
                        mbarrier_wait_u32(mbar_full0_u32, full_parity)
                        _prefill_compute_bk128(
                            sA_base, sB_base, sSF_base,
                            ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                            acc, mbar_empty0_u32,
                        )
                        mbarrier_wait_u32(mbar_full1_u32, full_parity)
                        _prefill_compute_bk128(
                            sA_base + cutlass.Uint32(16384),
                            sB_base + cutlass.Uint32(16384),
                            sSF_base + cutlass.Uint32(1024),
                            ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                            acc, mbar_empty1_u32,
                        )
                        full_parity = full_parity ^ cutlass.Int32(1)
                        kp = kp + cutlass.Int32(2)
                else:
                    while kp < num_kp:
                        mbar_f = mbar_full0_u32
                        mbar_e = mbar_empty0_u32
                        st_a = sA_base
                        st_b = sB_base
                        st_sf = sSF_base
                        if stage != cutlass.Int32(0):
                            mbar_f = mbar_full1_u32
                            mbar_e = mbar_empty1_u32
                            st_a = sA_base + cutlass.Uint32(16384)
                            st_b = sB_base + cutlass.Uint32(16384)
                            st_sf = sSF_base + cutlass.Uint32(1024)

                        mbarrier_wait_u32(mbar_f, full_parity)
                        _prefill_compute_bk128(
                            st_a, st_b, st_sf,
                            ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                            acc, mbar_e,
                        )

                        stage = stage ^ cutlass.Int32(1)
                        if stage == cutlass.Int32(0):
                            full_parity = full_parity ^ cutlass.Int32(1)
                        kp = kp + cutlass.Int32(1)

                # --- Epilogue (overlaps 100% with next tile's TMA loads in warp 8!) ---
                if cutlass.const_expr(EPI == 0):
                    use_cs = cutlass.Int32(0)
                    col_base = n_tile_base + n_w_base
                    for mi in cutlass.range_constexpr(4):
                        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                        r_in1 = r_in0 + cutlass.Int32(8)
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                            f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                            f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
                            f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
                            D_base, row_base, r_in0, rows_valid, N, col_base, tid, use_cs,
                        )
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                            f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                            f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
                            f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
                            D_base, row_base, r_in1, rows_valid, N, col_base, tid, use_cs,
                        )

                if cutlass.const_expr(EPI == 1):
                    if cutlass.const_expr(COMPACT == 1):
                        sd_base = row_base
                        sd_stride = cutlass.Int64(act_rows)
                    else:
                        sd_base = cutlass.Int64(g) * cutlass.Int64(num_kp_out) * cutlass.Int64(m_cap)
                        sd_stride = cutlass.Int64(m_cap)
                    # Call 1 (mi=0..1) and Call 2 (mi=2..3) touch disjoint halves of s_amax[0..511]
                    # -> sync_after_reads=0 is race-free across persistent tiles (saves 1 bar.sync/tile).
                    _swiglu_bn128_2mi_epilogue(
                        acc, 0, s_amax_base, D_u32, SD_u8, row_base, sd_base, sd_stride,
                        m_tile_base, m_w_base, rows_valid, n_tile_base, wn, inter, lane, group, tid,
                        0, 7, 256,
                    )
                    _swiglu_bn128_2mi_epilogue(
                        acc, 2, s_amax_base, D_u32, SD_u8, row_base, sd_base, sd_stride,
                        m_tile_base, m_w_base, rows_valid, n_tile_base, wn, inter, lane, group, tid,
                        0, 7, 256,
                    )

                if cutlass.const_expr(EPI == 2):
                    c_base = n_tile_base + n_w_base + (tid << cutlass.Int32(1))
                    is_even_tid = (tid & cutlass.Int32(1)) == cutlass.Int32(0)
                    for mi in cutlass.range_constexpr(4):
                        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                        r_in1 = r_in0 + cutlass.Int32(8)
                        tok0 = cutlass.Int32(-1)
                        w0 = cutlass.Float32(0.0)
                        if r_in0 < rows_valid:
                            slot0 = row_base + cutlass.Int64(r_in0)
                            tok0 = row_map[slot0]
                            w0 = weight_of_slot[slot0]
                        tok1 = cutlass.Int32(-1)
                        w1 = cutlass.Float32(0.0)
                        if r_in1 < rows_valid:
                            slot1 = row_base + cutlass.Int64(r_in1)
                            tok1 = row_map[slot1]
                            w1 = weight_of_slot[slot1]

                        out_row0 = cutlass.Int64(tok0) * cutlass.Int64(N)
                        out_row1 = cutlass.Int64(tok1) * cutlass.Int64(N)
                        for ni in cutlass.range_constexpr(4):
                            c0 = c_base + cutlass.Int32(ni * 8)
                            v0, v1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(acc[mi, ni, 0], acc[mi, ni, 1]))
                            p0, p1 = mul_rn_f32x2(w0, w0, v0, v1)
                            lo0 = f32x2_to_bf16x2(p0, p1)
                            sync_warp()
                            hi0 = _shfl_bfly_u32(lo0, cutlass.Int32(1))
                            if is_even_tid:
                                if r_in0 < rows_valid:
                                    if tok0 >= cutlass.Int32(0):
                                        _red_v2_bf16x2(out_u16.iterator + out_row0 + cutlass.Int64(c0), lo0, hi0)

                            v2, v3 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(acc[mi, ni, 2], acc[mi, ni, 3]))
                            p2, p3 = mul_rn_f32x2(w1, w1, v2, v3)
                            lo1 = f32x2_to_bf16x2(p2, p3)
                            sync_warp()
                            hi1 = _shfl_bfly_u32(lo1, cutlass.Int32(1))
                            if is_even_tid:
                                if r_in1 < rows_valid:
                                    if tok1 >= cutlass.Int32(0):
                                        _red_v2_bf16x2(out_u16.iterator + out_row1 + cutlass.Int64(c0), lo1, hi1)

                tile_id = tile_id + gdim
                if tile_id < total_tiles:
                    m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                    g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                    rows_valid = masked_m[g]
                    if rows_valid > max_rows:
                        rows_valid = max_rows
                    if cutlass.const_expr(COMPACT == 1):
                        row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
                    else:
                        row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)
    else:
        if pdl == cutlass.Int32(2):
            pdl_wait_fence()
        if pdl != cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                # D2': trigger only after this kernel's own wait (FC1 sits between routing and FC2; REVERT_NOTES.md)
                pdl_launch_dependents_fence()


# =============================================================================
# Unified Warp-Specialized 3D TMA Architecture (Decode BM=16, Mid-M BM=32, PF64 BM=64)
# Supports WM_WARPS=1 (160 thr = 4 math + 1 TMA) and WM_WARPS=2 (288 thr = 8 math + 1 TMA),
# STAGES in {2, 3, 4}, pre-PDL-wait B/SFB TMA prefetch, continuous cross-tile ring.
# =============================================================================

@cute.jit
def _issue_tma_stage_3d(
    tma_a: cute.CopyAtom,
    tma_b: cute.CopyAtom,
    sA_st: cute.Tensor,
    sB_st: cute.Tensor,
    gA_tile: cute.Tensor,
    gB_tile: cute.Tensor,
    sSF_st_u32: cutlass.Uint32,
    gSA_p: cutlass.Uint64,
    gSB_p: cutlass.Uint64,
    sa_bytes: cutlass.Uint32,
    sb_bytes: cutlass.Uint32,
    tx_bytes: cutlass.Uint32,
    mbar_full_u32: cutlass.Uint32,
    mbar_empty_u32: cutlass.Uint32,
    mbar_full_ptr,
    empty_parity: cutlass.Int32,
    cp_a: cutlass.Int64,
    cp_b: cutlass.Int64,
    sa_sf_bytes: cutlass.Constexpr[int],
):
    """Single-lane 3D TMA A/B + 1D TMA SA/SB stage issue."""
    mbarrier_wait_u32(mbar_empty_u32, empty_parity)
    tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA_st, gA_tile)
    tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB_st, gB_tile)
    mbarrier_arrive_expect_tx_u32(mbar_full_u32, tx_bytes)
    cp_async_bulk_1d(sSF_st_u32, gSA_p, sa_bytes, mbar_full_u32)
    cp_async_bulk_1d(sSF_st_u32 + cutlass.Uint32(sa_sf_bytes), gSB_p, sb_bytes, mbar_full_u32)
    cute.copy(tma_a, tAgA, tAsA, tma_bar_ptr=mbar_full_ptr, cache_policy=cp_a)
    cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=mbar_full_ptr, cache_policy=cp_b)


@cute.jit
def _dispatch_tma_stage_3d(
    stage: cutlass.Int32,
    tma_a: cute.CopyAtom,
    tma_b: cute.CopyAtom,
    sA: cute.Tensor,
    sB: cute.Tensor,
    gA_tile: cute.Tensor,
    gB_tile: cute.Tensor,
    sSF_base: cutlass.Uint32,
    gSA_p: cutlass.Uint64,
    gSB_p: cutlass.Uint64,
    sa_bytes: cutlass.Uint32,
    sb_bytes: cutlass.Uint32,
    tx_bytes: cutlass.Uint32,
    mbar_full0_u32: cutlass.Uint32,
    mbar_empty0_u32: cutlass.Uint32,
    s_mbar: cute.Tensor,
    empty_parity: cutlass.Int32,
    cp_a: cutlass.Int64,
    cp_b: cutlass.Int64,
    STAGES: cutlass.Constexpr[int],
    SA_SF_BYTES: cutlass.Constexpr[int],
    SF_STAGE_BYTES: cutlass.Constexpr[int],
):
    for st in cutlass.range_constexpr(STAGES):
        if stage == cutlass.Int32(st):
            sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
            sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
            _issue_tma_stage_3d(
                tma_a, tma_b, sA_st, sB_st, gA_tile, gB_tile,
                sSF_base + cutlass.Uint32(st * SF_STAGE_BYTES),
                gSA_p, gSB_p, sa_bytes, sb_bytes, tx_bytes,
                mbar_full0_u32 + cutlass.Uint32(st * 8),
                mbar_empty0_u32 + cutlass.Uint32(st * 8),
                s_mbar.iterator + st, empty_parity, cp_a, cp_b, SA_SF_BYTES,
            )


@cute.jit
def _tma_dec_compute_bk128(
    sA_stage: cutlass.Uint32,
    sB_stage: cutlass.Uint32,
    sSF_stage: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sSA_rel: cutlass.Uint32,
    sSB_rel: cutlass.Uint32,
    acc: cute.Tensor,
    mbar_empty_u32: cutlass.Uint32,
    MI: cutlass.Constexpr[int],
    NI: cutlass.Constexpr[int],
):
    """Execute one BK=128 stage for (MI=1,NI=2), (MI=1,NI=4), or (MI=2,NI=4) with overlapped ldmatrix_x4.

    Issues Issue #11 mandatory fence_proxy_async_cta() + mbarrier_arrive_u32(mbar_empty_u32)
    immediately after all SMEM reads for the stage complete (overlapping TMA refill with k32=3 MMAs!).
    """
    sf_a = sSF_stage + sSA_rel
    sf_b = sSF_stage + sSB_rel
    sfa0 = lds32(sf_a)
    sfb0 = lds32(sf_b)
    sfb1 = lds32(sf_b + cutlass.Uint32(32))

    if cutlass.const_expr(MI == 1 and NI == 2):
        # BM=16, BN=64 (16x16/warp -> 8 QMMAs/stage)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_off0)

        for k32 in cutlass.range_constexpr(3):
            xor_nxt = (k32 + 1) * 32
            ldA_nxt = ldA_off0 ^ cutlass.Uint32(xor_nxt)
            ldB_nxt = ldB_off0 ^ cutlass.Uint32(xor_nxt)

            na0_0, na0_1, na0_2, na0_3 = ldmatrix_x4(sA_stage + ldA_nxt)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3],
                a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, k32, k32,
            )
            acc[0, 0, 0] = r0
            acc[0, 0, 1] = r1
            acc[0, 0, 2] = r2
            acc[0, 0, 3] = r3

            nb0_0, nb0_1, nb1_0, nb1_1 = ldmatrix_x4(sB_stage + ldB_nxt)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3],
                a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, k32, k32,
            )
            acc[0, 1, 0] = r0
            acc[0, 1, 1] = r1
            acc[0, 1, 2] = r2
            acc[0, 1, 3] = r3

            a0_0 = na0_0
            a0_1 = na0_1
            a0_2 = na0_2
            a0_3 = na0_3
            b0_0 = nb0_0
            b0_1 = nb0_1
            b1_0 = nb1_0
            b1_1 = nb1_1

        # All SMEM reads for k32=0..3 already complete! Release empty barrier before trailing MMAs.
        fence_proxy_async_cta()
        mbarrier_arrive_u32(mbar_empty_u32)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3],
            a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, 3, 3,
        )
        acc[0, 0, 0] = r0
        acc[0, 0, 1] = r1
        acc[0, 0, 2] = r2
        acc[0, 0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3],
            a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, 3, 3,
        )
        acc[0, 1, 0] = r0
        acc[0, 1, 1] = r1
        acc[0, 1, 2] = r2
        acc[0, 1, 3] = r3

    if cutlass.const_expr(MI == 2 and NI == 2):
        # BM=32, BN=64 (32x16/warp -> 16 QMMAs/stage, 2 CTAs/SM at STAGES=3!)
        sfa1 = lds32(sf_a + cutlass.Uint32(64))
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_off0 + cutlass.Uint32(2048))
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_off0)

        for k32 in cutlass.range_constexpr(3):
            xor_nxt = (k32 + 1) * 32
            ldA_nxt = ldA_off0 ^ cutlass.Uint32(xor_nxt)
            ldB_nxt = ldB_off0 ^ cutlass.Uint32(xor_nxt)

            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3],
                a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, k32, k32,
            )
            acc[0, 0, 0] = r0; acc[0, 0, 1] = r1; acc[0, 0, 2] = r2; acc[0, 0, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3],
                a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, k32, k32,
            )
            acc[0, 1, 0] = r0; acc[0, 1, 1] = r1; acc[0, 1, 2] = r2; acc[0, 1, 3] = r3
            na0_0, na0_1, na0_2, na0_3 = ldmatrix_x4(sA_stage + ldA_nxt)

            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3],
                a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, k32, k32,
            )
            acc[1, 0, 0] = r0; acc[1, 0, 1] = r1; acc[1, 0, 2] = r2; acc[1, 0, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3],
                a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, k32, k32,
            )
            acc[1, 1, 0] = r0; acc[1, 1, 1] = r1; acc[1, 1, 2] = r2; acc[1, 1, 3] = r3
            b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_nxt)
            a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_nxt + cutlass.Uint32(2048))
            a0_0 = na0_0; a0_1 = na0_1; a0_2 = na0_2; a0_3 = na0_3

        fence_proxy_async_cta()
        mbarrier_arrive_u32(mbar_empty_u32)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3],
            a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, 3, 3,
        )
        acc[0, 0, 0] = r0; acc[0, 0, 1] = r1; acc[0, 0, 2] = r2; acc[0, 0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3],
            a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, 3, 3,
        )
        acc[0, 1, 0] = r0; acc[0, 1, 1] = r1; acc[0, 1, 2] = r2; acc[0, 1, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, 3, 3,
        )
        acc[1, 0, 0] = r0; acc[1, 0, 1] = r1; acc[1, 0, 2] = r2; acc[1, 0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, 3, 3,
        )
        acc[1, 1, 0] = r0; acc[1, 1, 1] = r1; acc[1, 1, 2] = r2; acc[1, 1, 3] = r3

    if cutlass.const_expr(MI == 1 and NI == 4):
        # BM=16, BN=128 (16x32/warp -> 16 QMMAs/stage)
        sfb2 = lds32(sf_b + cutlass.Uint32(64))
        sfb3 = lds32(sf_b + cutlass.Uint32(96))
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_off0)
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_off0 + cutlass.Uint32(2048))

        for k32 in cutlass.range_constexpr(3):
            xor_nxt = (k32 + 1) * 32
            ldA_nxt = ldA_off0 ^ cutlass.Uint32(xor_nxt)
            ldB_nxt = ldB_off0 ^ cutlass.Uint32(xor_nxt)

            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3],
                a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, k32, k32,
            )
            acc[0, 0, 0] = r0
            acc[0, 0, 1] = r1
            acc[0, 0, 2] = r2
            acc[0, 0, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3],
                a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, k32, k32,
            )
            acc[0, 1, 0] = r0
            acc[0, 1, 1] = r1
            acc[0, 1, 2] = r2
            acc[0, 1, 3] = r3

            b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_nxt)
            na0_0, na0_1, na0_2, na0_3 = ldmatrix_x4(sA_stage + ldA_nxt)

            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 2, 0], acc[0, 2, 1], acc[0, 2, 2], acc[0, 2, 3],
                a0_0, a0_1, a0_2, a0_3, b2_0, b2_1, sfa0, sfb2, k32, k32,
            )
            acc[0, 2, 0] = r0
            acc[0, 2, 1] = r1
            acc[0, 2, 2] = r2
            acc[0, 2, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 3, 0], acc[0, 3, 1], acc[0, 3, 2], acc[0, 3, 3],
                a0_0, a0_1, a0_2, a0_3, b3_0, b3_1, sfa0, sfb3, k32, k32,
            )
            acc[0, 3, 0] = r0
            acc[0, 3, 1] = r1
            acc[0, 3, 2] = r2
            acc[0, 3, 3] = r3

            b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_nxt + cutlass.Uint32(2048))
            a0_0 = na0_0
            a0_1 = na0_1
            a0_2 = na0_2
            a0_3 = na0_3

        fence_proxy_async_cta()
        mbarrier_arrive_u32(mbar_empty_u32)

        _mma_row4(
            acc, 0, a0_0, a0_1, a0_2, a0_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa0, sfb0, sfb1, sfb2, sfb3, 3,
        )

    if cutlass.const_expr(MI == 2 and NI == 4):
        # BM=32, BN=128 (32x32/warp -> 32 QMMAs/stage, zero extra double-buffer regs!)
        sfa1 = lds32(sf_a + cutlass.Uint32(64))
        sfb2 = lds32(sf_b + cutlass.Uint32(64))
        sfb3 = lds32(sf_b + cutlass.Uint32(96))
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_off0 + cutlass.Uint32(2048))
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_off0)
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_off0 + cutlass.Uint32(2048))

        for k32 in cutlass.range_constexpr(3):
            xor_nxt = (k32 + 1) * 32
            ldA_nxt = ldA_off0 ^ cutlass.Uint32(xor_nxt)
            ldB_nxt = ldB_off0 ^ cutlass.Uint32(xor_nxt)

            # Consume b0, b1 across both mi=0 and mi=1, then immediately reuse b0, b1 for next k32
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3],
                a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, k32, k32,
            )
            acc[0, 0, 0] = r0
            acc[0, 0, 1] = r1
            acc[0, 0, 2] = r2
            acc[0, 0, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3],
                a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, k32, k32,
            )
            acc[0, 1, 0] = r0
            acc[0, 1, 1] = r1
            acc[0, 1, 2] = r2
            acc[0, 1, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3],
                a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, k32, k32,
            )
            acc[1, 0, 0] = r0
            acc[1, 0, 1] = r1
            acc[1, 0, 2] = r2
            acc[1, 0, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3],
                a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, k32, k32,
            )
            acc[1, 1, 0] = r0
            acc[1, 1, 1] = r1
            acc[1, 1, 2] = r2
            acc[1, 1, 3] = r3
            b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_nxt)

            # Consume a0 with b2, b3, then immediately reuse a0 for next k32
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 2, 0], acc[0, 2, 1], acc[0, 2, 2], acc[0, 2, 3],
                a0_0, a0_1, a0_2, a0_3, b2_0, b2_1, sfa0, sfb2, k32, k32,
            )
            acc[0, 2, 0] = r0
            acc[0, 2, 1] = r1
            acc[0, 2, 2] = r2
            acc[0, 2, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 3, 0], acc[0, 3, 1], acc[0, 3, 2], acc[0, 3, 3],
                a0_0, a0_1, a0_2, a0_3, b3_0, b3_1, sfa0, sfb3, k32, k32,
            )
            acc[0, 3, 0] = r0
            acc[0, 3, 1] = r1
            acc[0, 3, 2] = r2
            acc[0, 3, 3] = r3
            a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_nxt)

            # Consume a1 with b2, b3, then immediately reuse b2, b3 and a1 for next k32
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[1, 2, 0], acc[1, 2, 1], acc[1, 2, 2], acc[1, 2, 3],
                a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa1, sfb2, k32, k32,
            )
            acc[1, 2, 0] = r0
            acc[1, 2, 1] = r1
            acc[1, 2, 2] = r2
            acc[1, 2, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[1, 3, 0], acc[1, 3, 1], acc[1, 3, 2], acc[1, 3, 3],
                a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa1, sfb3, k32, k32,
            )
            acc[1, 3, 0] = r0
            acc[1, 3, 1] = r1
            acc[1, 3, 2] = r2
            acc[1, 3, 3] = r3
            b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_nxt + cutlass.Uint32(2048))
            a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_nxt + cutlass.Uint32(2048))

        # All SMEM reads done! Release empty barrier before all 8 trailing k32=3 QMMAs.
        fence_proxy_async_cta()
        mbarrier_arrive_u32(mbar_empty_u32)

        _mma_row4(
            acc, 0, a0_0, a0_1, a0_2, a0_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa0, sfb0, sfb1, sfb2, sfb3, 3,
        )
        _mma_row4(
            acc, 1, a1_0, a1_1, a1_2, a1_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa1, sfb0, sfb1, sfb2, sfb3, 3,
        )

    if cutlass.const_expr(MI == 2 and NI == 8):
        # BM=64, BN=256 (32x64/warp -> 64 QMMAs/stage, 4x2 double-buffered B ldmatrix_x4!)
        sfa1 = lds32(sf_a + cutlass.Uint32(64))
        sfb2 = lds32(sf_b + cutlass.Uint32(64))
        sfb3 = lds32(sf_b + cutlass.Uint32(96))
        sfb4 = lds32(sf_b + cutlass.Uint32(128))
        sfb5 = lds32(sf_b + cutlass.Uint32(160))
        sfb6 = lds32(sf_b + cutlass.Uint32(192))
        sfb7 = lds32(sf_b + cutlass.Uint32(224))

        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_off0 + cutlass.Uint32(2048))
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_off0)
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_off0 + cutlass.Uint32(2048))

        for k32 in cutlass.range_constexpr(3):
            xor_cur = k32 * 32
            xor_nxt = (k32 + 1) * 32
            ldB_cur = ldB_off0 ^ cutlass.Uint32(xor_cur)
            ldA_nxt = ldA_off0 ^ cutlass.Uint32(xor_nxt)
            ldB_nxt = ldB_off0 ^ cutlass.Uint32(xor_nxt)

            # ni = 0, 1 across mi = 0, 1 -> reload b0,b1 with ni = 4, 5
            for mi_i in cutlass.range_constexpr(2):
                sfa_i = sfa0 if mi_i == 0 else sfa1
                ai0, ai1, ai2, ai3 = (a0_0, a0_1, a0_2, a0_3) if mi_i == 0 else (a1_0, a1_1, a1_2, a1_3)
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 0, 0], acc[mi_i, 0, 1], acc[mi_i, 0, 2], acc[mi_i, 0, 3], ai0, ai1, ai2, ai3, b0_0, b0_1, sfa_i, sfb0, k32, k32)
                acc[mi_i, 0, 0] = r0; acc[mi_i, 0, 1] = r1; acc[mi_i, 0, 2] = r2; acc[mi_i, 0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 1, 0], acc[mi_i, 1, 1], acc[mi_i, 1, 2], acc[mi_i, 1, 3], ai0, ai1, ai2, ai3, b1_0, b1_1, sfa_i, sfb1, k32, k32)
                acc[mi_i, 1, 0] = r0; acc[mi_i, 1, 1] = r1; acc[mi_i, 1, 2] = r2; acc[mi_i, 1, 3] = r3
            b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_cur + cutlass.Uint32(4096))

            # ni = 2, 3 across mi = 0, 1 -> reload b2,b3 with ni = 6, 7
            for mi_i in cutlass.range_constexpr(2):
                sfa_i = sfa0 if mi_i == 0 else sfa1
                ai0, ai1, ai2, ai3 = (a0_0, a0_1, a0_2, a0_3) if mi_i == 0 else (a1_0, a1_1, a1_2, a1_3)
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 2, 0], acc[mi_i, 2, 1], acc[mi_i, 2, 2], acc[mi_i, 2, 3], ai0, ai1, ai2, ai3, b2_0, b2_1, sfa_i, sfb2, k32, k32)
                acc[mi_i, 2, 0] = r0; acc[mi_i, 2, 1] = r1; acc[mi_i, 2, 2] = r2; acc[mi_i, 2, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 3, 0], acc[mi_i, 3, 1], acc[mi_i, 3, 2], acc[mi_i, 3, 3], ai0, ai1, ai2, ai3, b3_0, b3_1, sfa_i, sfb3, k32, k32)
                acc[mi_i, 3, 0] = r0; acc[mi_i, 3, 1] = r1; acc[mi_i, 3, 2] = r2; acc[mi_i, 3, 3] = r3
            b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_cur + cutlass.Uint32(6144))

            # ni = 4, 5 across mi = 0, 1 -> reload b0,b1 with next k32 ni = 0, 1
            for mi_i in cutlass.range_constexpr(2):
                sfa_i = sfa0 if mi_i == 0 else sfa1
                ai0, ai1, ai2, ai3 = (a0_0, a0_1, a0_2, a0_3) if mi_i == 0 else (a1_0, a1_1, a1_2, a1_3)
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 4, 0], acc[mi_i, 4, 1], acc[mi_i, 4, 2], acc[mi_i, 4, 3], ai0, ai1, ai2, ai3, b0_0, b0_1, sfa_i, sfb4, k32, k32)
                acc[mi_i, 4, 0] = r0; acc[mi_i, 4, 1] = r1; acc[mi_i, 4, 2] = r2; acc[mi_i, 4, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 5, 0], acc[mi_i, 5, 1], acc[mi_i, 5, 2], acc[mi_i, 5, 3], ai0, ai1, ai2, ai3, b1_0, b1_1, sfa_i, sfb5, k32, k32)
                acc[mi_i, 5, 0] = r0; acc[mi_i, 5, 1] = r1; acc[mi_i, 5, 2] = r2; acc[mi_i, 5, 3] = r3
            b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_nxt)

            # ni = 6, 7 for mi = 0 -> reload a0 for next k32
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 6, 0], acc[0, 6, 1], acc[0, 6, 2], acc[0, 6, 3], a0_0, a0_1, a0_2, a0_3, b2_0, b2_1, sfa0, sfb6, k32, k32)
            acc[0, 6, 0] = r0; acc[0, 6, 1] = r1; acc[0, 6, 2] = r2; acc[0, 6, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 7, 0], acc[0, 7, 1], acc[0, 7, 2], acc[0, 7, 3], a0_0, a0_1, a0_2, a0_3, b3_0, b3_1, sfa0, sfb7, k32, k32)
            acc[0, 7, 0] = r0; acc[0, 7, 1] = r1; acc[0, 7, 2] = r2; acc[0, 7, 3] = r3
            a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_nxt)

            # ni = 6, 7 for mi = 1 -> reload b2,b3 and a1 for next k32
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 6, 0], acc[1, 6, 1], acc[1, 6, 2], acc[1, 6, 3], a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa1, sfb6, k32, k32)
            acc[1, 6, 0] = r0; acc[1, 6, 1] = r1; acc[1, 6, 2] = r2; acc[1, 6, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 7, 0], acc[1, 7, 1], acc[1, 7, 2], acc[1, 7, 3], a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa1, sfb7, k32, k32)
            acc[1, 7, 0] = r0; acc[1, 7, 1] = r1; acc[1, 7, 2] = r2; acc[1, 7, 3] = r3
            b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_nxt + cutlass.Uint32(2048))
            a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_nxt + cutlass.Uint32(2048))

        # k32 = 3: load final B halves (ni=4..7), then release empty barrier BEFORE final 8 QMMAs!
        ldB_3 = ldB_off0 ^ cutlass.Uint32(96)
        for mi_i in cutlass.range_constexpr(2):
            sfa_i = sfa0 if mi_i == 0 else sfa1
            ai0, ai1, ai2, ai3 = (a0_0, a0_1, a0_2, a0_3) if mi_i == 0 else (a1_0, a1_1, a1_2, a1_3)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 0, 0], acc[mi_i, 0, 1], acc[mi_i, 0, 2], acc[mi_i, 0, 3], ai0, ai1, ai2, ai3, b0_0, b0_1, sfa_i, sfb0, 3, 3)
            acc[mi_i, 0, 0] = r0; acc[mi_i, 0, 1] = r1; acc[mi_i, 0, 2] = r2; acc[mi_i, 0, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 1, 0], acc[mi_i, 1, 1], acc[mi_i, 1, 2], acc[mi_i, 1, 3], ai0, ai1, ai2, ai3, b1_0, b1_1, sfa_i, sfb1, 3, 3)
            acc[mi_i, 1, 0] = r0; acc[mi_i, 1, 1] = r1; acc[mi_i, 1, 2] = r2; acc[mi_i, 1, 3] = r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_3 + cutlass.Uint32(4096))

        for mi_i in cutlass.range_constexpr(2):
            sfa_i = sfa0 if mi_i == 0 else sfa1
            ai0, ai1, ai2, ai3 = (a0_0, a0_1, a0_2, a0_3) if mi_i == 0 else (a1_0, a1_1, a1_2, a1_3)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 2, 0], acc[mi_i, 2, 1], acc[mi_i, 2, 2], acc[mi_i, 2, 3], ai0, ai1, ai2, ai3, b2_0, b2_1, sfa_i, sfb2, 3, 3)
            acc[mi_i, 2, 0] = r0; acc[mi_i, 2, 1] = r1; acc[mi_i, 2, 2] = r2; acc[mi_i, 2, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 3, 0], acc[mi_i, 3, 1], acc[mi_i, 3, 2], acc[mi_i, 3, 3], ai0, ai1, ai2, ai3, b3_0, b3_1, sfa_i, sfb3, 3, 3)
            acc[mi_i, 3, 0] = r0; acc[mi_i, 3, 1] = r1; acc[mi_i, 3, 2] = r2; acc[mi_i, 3, 3] = r3
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_3 + cutlass.Uint32(6144))

        # Issue #11 MANDATORY: generic->async proxy fence before arriving on empty barrier!
        fence_proxy_async_cta()
        mbarrier_arrive_u32(mbar_empty_u32)

        for mi_i in cutlass.range_constexpr(2):
            sfa_i = sfa0 if mi_i == 0 else sfa1
            ai0, ai1, ai2, ai3 = (a0_0, a0_1, a0_2, a0_3) if mi_i == 0 else (a1_0, a1_1, a1_2, a1_3)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 4, 0], acc[mi_i, 4, 1], acc[mi_i, 4, 2], acc[mi_i, 4, 3], ai0, ai1, ai2, ai3, b0_0, b0_1, sfa_i, sfb4, 3, 3)
            acc[mi_i, 4, 0] = r0; acc[mi_i, 4, 1] = r1; acc[mi_i, 4, 2] = r2; acc[mi_i, 4, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 5, 0], acc[mi_i, 5, 1], acc[mi_i, 5, 2], acc[mi_i, 5, 3], ai0, ai1, ai2, ai3, b1_0, b1_1, sfa_i, sfb5, 3, 3)
            acc[mi_i, 5, 0] = r0; acc[mi_i, 5, 1] = r1; acc[mi_i, 5, 2] = r2; acc[mi_i, 5, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 6, 0], acc[mi_i, 6, 1], acc[mi_i, 6, 2], acc[mi_i, 6, 3], ai0, ai1, ai2, ai3, b2_0, b2_1, sfa_i, sfb6, 3, 3)
            acc[mi_i, 6, 0] = r0; acc[mi_i, 6, 1] = r1; acc[mi_i, 6, 2] = r2; acc[mi_i, 6, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[mi_i, 7, 0], acc[mi_i, 7, 1], acc[mi_i, 7, 2], acc[mi_i, 7, 3], ai0, ai1, ai2, ai3, b3_0, b3_1, sfa_i, sfb7, 3, 3)
            acc[mi_i, 7, 0] = r0; acc[mi_i, 7, 1] = r1; acc[mi_i, 7, 2] = r2; acc[mi_i, 7, 3] = r3


@cute.jit
def _moe_grouped_tma_ws_body(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    pdl: cutlass.Int32,
    EPI: cutlass.Constexpr[int],
    BM: cutlass.Constexpr[int],
    BN: cutlass.Constexpr[int],
    STAGES: cutlass.Constexpr[int],
    WM_WARPS: cutlass.Constexpr[int],
):
    """Unified Warp-Specialized 3D TMA Decode/Mid-M/PF64 body (160 or 288 threads).

    Handles BOTH masked (A[G, m_cap, K], g_a=g) and compact (A[1, R, K], g_a=0) in one 3D TMA
    kernel with pre-PDL-wait B/SFB TMA prefetch, single-barrier prefix scan, double-buffered
    SwiGLU s_amax, and a continuous cross-tile stage ring (ZERO drain between persistent tiles!).
    """
    BM_SHIFT = 4 if BM == 16 else (5 if BM == 32 else (6 if BM == 64 else 7))
    BM_MASK = BM - 1
    BN_SHIFT = 6 if BN == 64 else (7 if BN == 128 else 8)
    WN_SHIFT = 4 if BN == 64 else (5 if BN == 128 else 6)
    PROD_WARP = 4 * WM_WARPS
    MATH_THREADS = 128 * WM_WARPS
    BDIM = MATH_THREADS + 32
    MI = (BM // WM_WARPS) // 16
    NI = (BN // 4) // 8
    SA_STAGE_BYTES = BM * 128
    SB_STAGE_BYTES = BN * 128
    SA_SF_BYTES = 512 if BM == 128 else (256 if BM == 64 else 128)
    SB_SF_BYTES = BN * 4
    SF_STAGE_BYTES = SA_SF_BYTES + SB_SF_BYTES
    FIXED_TX_BYTES = SA_STAGE_BYTES + SB_STAGE_BYTES + SB_SF_BYTES
    AMAX_BUF_BYTES = 4 * BM * 4

    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_tile_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    sSF = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((STAGES * SF_STAGE_BYTES,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2 * STAGES,)), byte_alignment=8)
    s_amax_base = cutlass.Uint32(0)
    if cutlass.const_expr(EPI == 1 and BN != 256):
        s_amax = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2 * 4 * BM,)), byte_alignment=16)
        s_amax_base = cutlass.Uint32(s_amax.iterator.toint())
    sD_base = cutlass.Uint32(0)
    if cutlass.const_expr(EPI == 0 and BM == 32 and BN == 128 and STAGES == 4):
        sD = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((32 * 320,)), byte_alignment=128)
        sD_base = cutlass.Uint32(sD.iterator.toint())

    sA_base = cutlass.Uint32(sA.iterator.toint())
    sB_base = cutlass.Uint32(sB.iterator.toint())
    sSF_base = cutlass.Uint32(sSF.iterator.toint())
    mbar_full0_u32 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_empty0_u32 = mbar_full0_u32 + cutlass.Uint32(STAGES * 8)

    # Pre-PDL-wait prologue: descriptor prefetch, mbarrier init, and prefix scan over
    # grandparent-or-older masked_m (single CTA barrier for G <= 128!).
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_init_u32(mbar_full0_u32 + cutlass.Uint32(st * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_empty0_u32 + cutlass.Uint32(st * 8), cutlass.Int32(MATH_THREADS))
        fence_mbarrier_init_release()

    max_rows = m_cap
    if is_compact != cutlass.Int32(0):
        max_rows = act_rows

    if pdl == cutlass.Int32(1):
        pdl_wait_fence()

    _build_tile_prefix(s_tile_off, masked_m, num_groups, max_rows, perm_stride, tidx, BDIM, BM_SHIFT, BM_MASK)

    total_m_tiles = s_tile_off[num_groups]
    num_n_tiles = N >> cutlass.Int32(BN_SHIFT)
    total_tiles = total_m_tiles * num_n_tiles
    if total_tiles > cutlass.Int32(0):
        nt_u = cutlass.Uint32(num_n_tiles)
        nt_mask = nt_u - cutlass.Uint32(1)
        nt_pow2 = cutlass.Int32(0)
        if (nt_u & nt_mask) == cutlass.Uint32(0):
            nt_pow2 = cutlass.Int32(1)
        nt_shift = _bfind_u32_g(nt_u)
        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        num_kp = K >> cutlass.Int32(7)

        if warp_id == cutlass.Int32(PROD_WARP):
            # --- Producer Warp: single-lane continuous cross-tile 3D TMA + pre-wait B/SFB prefetch ---
            if lane == cutlass.Int32(0):
                gSA_base = cutlass.Uint64(SA_u32.iterator.toint())
                gSW_base = cutlass.Uint64(SW_u32.iterator.toint())
                gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))
                cp_norm = _l2_evict_normal_policy()
                cp_a = _l2_evict_last_policy()
                cp_b_ef = _l2_evict_first_policy()
                EF_ROW_CAP = BM

                g0 = cutlass.Int32(0)
                g_a0 = cutlass.Int32(0)
                n_tile0 = cutlass.Int32(0)
                m_tma_tile0 = cutlass.Int32(0)
                sa_bytes0 = cutlass.Uint32(0)
                tx_bytes0 = cutlass.Uint32(0)
                gSA_p0 = cutlass.Uint64(0)
                gSA_step0 = cutlass.Uint64(0)
                gSB_p0 = cutlass.Uint64(0)
                cp_b0 = cp_norm

                if bidx < total_tiles:
                    m_glob0, n_tile0 = _decode_tile_id(bidx, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                    g0, m_tile_in_g0 = _lookup_group_from_m_tile(s_tile_off, m_glob0, num_groups, perm_stride)
                    if masked_m[g0] <= cutlass.Int32(EF_ROW_CAP):
                        cp_b0 = cp_b_ef
                    m_tile_base0 = m_tile_in_g0 << cutlass.Int32(BM_SHIFT)
                    n_tile_base0 = n_tile0 << cutlass.Int32(BN_SHIFT)

                    g_a0 = g0
                    m_tma_tile0 = m_tile_in_g0
                    sa_rows0 = cutlass.Int32(BM)
                    if is_compact != cutlass.Int32(0):
                        g_a0 = cutlass.Int32(0)
                        b0_0 = blk0[g0]
                        m_tma_tile0 = (b0_0 << cutlass.Int32(7 - BM_SHIFT)) + m_tile_in_g0
                        row_base0_i32 = b0_0 << cutlass.Int32(7)
                        sa_rows0 = min_i32(cutlass.Int32(BM), act_rows - (row_base0_i32 + m_tile_base0))
                        gSA_p0 = gSA_base + cutlass.Uint64((cutlass.Int64(row_base0_i32) + cutlass.Int64(m_tile_base0)) << cutlass.Int64(2))
                        gSA_step0 = cutlass.Uint64(cutlass.Int64(act_rows) << cutlass.Int64(2))
                    else:
                        sa_rows0 = min_i32(cutlass.Int32(BM), m_cap - m_tile_base0)
                        sa_g_off0 = cutlass.Int64(g0) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap) + cutlass.Int64(m_tile_base0)
                        gSA_p0 = gSA_base + cutlass.Uint64(sa_g_off0 << cutlass.Int64(2))
                        gSA_step0 = cutlass.Uint64(cutlass.Int64(m_cap) << cutlass.Int64(2))

                    sa_bytes0 = cutlass.Uint32(sa_rows0 << cutlass.Int32(2))
                    tx_bytes0 = cutlass.Uint32(FIXED_TX_BYTES) + sa_bytes0
                    sw_g_off0 = cutlass.Int64(g0) * cutlass.Int64(num_kp) * cutlass.Int64(N) + cutlass.Int64(n_tile_base0)
                    gSB_p0 = gSW_base + cutlass.Uint64(sw_g_off0 << cutlass.Int64(2))

                    # Pre-PDL-wait static weight prefetch (B + SFB) for tile 0 stages 0..STAGES-1
                    for st in cutlass.range_constexpr(STAGES):
                        if cutlass.Int32(st) < num_kp:
                            sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
                            gB_pre = cute.group_modes(
                                cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile0, cutlass.Int32(st), g0)), (None, None, 0)),
                                0, 2,
                            )
                            tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB_st, gB_pre)
                            mbar_f_st = mbar_full0_u32 + cutlass.Uint32(st * 8)
                            mbarrier_arrive_expect_tx_u32(mbar_f_st, tx_bytes0)
                            cp_async_bulk_1d(
                                sSF_base + cutlass.Uint32(st * SF_STAGE_BYTES + SA_SF_BYTES),
                                gSB_p0,
                                cutlass.Uint32(SB_SF_BYTES),
                                mbar_f_st,
                            )
                            cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_b0)
                            gSB_p0 = gSB_p0 + gSB_step

                if pdl == cutlass.Int32(2):
                    pdl_wait_fence()

                stage = cutlass.Int32(0)
                empty_parity = cutlass.Int32(1)
                if bidx < total_tiles:
                    # Finish tile 0 activation loads (A + SFA) for pre-waited stages 0..STAGES-1
                    for st in cutlass.range_constexpr(STAGES):
                        if cutlass.Int32(st) < num_kp:
                            sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
                            gA_pre = cute.group_modes(
                                cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, cutlass.Int32(st), g_a0)), (None, None, 0)),
                                0, 2,
                            )
                            tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA_st, gA_pre)
                            mbar_f_st = mbar_full0_u32 + cutlass.Uint32(st * 8)
                            cp_async_bulk_1d(
                                sSF_base + cutlass.Uint32(st * SF_STAGE_BYTES),
                                gSA_p0,
                                sa_bytes0,
                                mbar_f_st,
                            )
                            cute.copy(tma_a, tAgA, tAsA, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_a)
                            gSA_p0 = gSA_p0 + gSA_step0
                            stage = stage + cutlass.Int32(1)
                            if stage == cutlass.Int32(STAGES):
                                stage = cutlass.Int32(0)
                                empty_parity = empty_parity ^ cutlass.Int32(1)

                    # Finish remaining kp = STAGES..num_kp-1 of tile 0
                    kp0 = cutlass.Int32(STAGES)
                    if cutlass.const_expr(STAGES == 2):
                        sA_0 = cute.group_modes(cute.slice_(sA, (None, None, 0)), 0, 2)
                        sA_1 = cute.group_modes(cute.slice_(sA, (None, None, 1)), 0, 2)
                        sB_0 = cute.group_modes(cute.slice_(sB, (None, None, 0)), 0, 2)
                        sB_1 = cute.group_modes(cute.slice_(sB, (None, None, 1)), 0, 2)
                        if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                            while kp0 < num_kp:
                                gA_e0 = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, kp0, g_a0)), (None, None, 0)), 0, 2)
                                gB_e0 = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile0, kp0, g0)), (None, None, 0)), 0, 2)
                                _issue_tma_stage_3d(
                                    tma_a, tma_b, sA_0, sB_0, gA_e0, gB_e0,
                                    sSF_base, gSA_p0, gSB_p0, sa_bytes0, cutlass.Uint32(SB_SF_BYTES), tx_bytes0,
                                    mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity,
                                    cp_a, cp_b0, SA_SF_BYTES,
                                )
                                gSA_p0 = gSA_p0 + gSA_step0
                                gSB_p0 = gSB_p0 + gSB_step
                                kp0_1 = kp0 + cutlass.Int32(1)
                                gA_e1 = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, kp0_1, g_a0)), (None, None, 0)), 0, 2)
                                gB_e1 = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile0, kp0_1, g0)), (None, None, 0)), 0, 2)
                                _issue_tma_stage_3d(
                                    tma_a, tma_b, sA_1, sB_1, gA_e1, gB_e1,
                                    sSF_base + cutlass.Uint32(SF_STAGE_BYTES), gSA_p0, gSB_p0, sa_bytes0, cutlass.Uint32(SB_SF_BYTES), tx_bytes0,
                                    mbar_full0_u32 + cutlass.Uint32(8), mbar_empty0_u32 + cutlass.Uint32(8), s_mbar.iterator + 1, empty_parity,
                                    cp_a, cp_b0, SA_SF_BYTES,
                                )
                                gSA_p0 = gSA_p0 + gSA_step0
                                gSB_p0 = gSB_p0 + gSB_step
                                empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp0 = kp0 + cutlass.Int32(2)
                        else:
                            while kp0 < num_kp:
                                gA_t0 = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, kp0, g_a0)), (None, None, 0)), 0, 2)
                                gB_t0 = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile0, kp0, g0)), (None, None, 0)), 0, 2)
                                _dispatch_tma_stage_3d(
                                    stage, tma_a, tma_b, sA, sB, gA_t0, gB_t0,
                                    sSF_base, gSA_p0, gSB_p0, sa_bytes0, cutlass.Uint32(SB_SF_BYTES), tx_bytes0,
                                    mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity,
                                    cp_a, cp_b0,
                                    STAGES, SA_SF_BYTES, SF_STAGE_BYTES,
                                )
                                gSA_p0 = gSA_p0 + gSA_step0
                                gSB_p0 = gSB_p0 + gSB_step
                                stage = stage ^ cutlass.Int32(1)
                                if stage == cutlass.Int32(0):
                                    empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp0 = kp0 + cutlass.Int32(1)
                    elif cutlass.const_expr(STAGES == 4):
                        sA_0 = cute.group_modes(cute.slice_(sA, (None, None, 0)), 0, 2)
                        sA_1 = cute.group_modes(cute.slice_(sA, (None, None, 1)), 0, 2)
                        sA_2 = cute.group_modes(cute.slice_(sA, (None, None, 2)), 0, 2)
                        sA_3 = cute.group_modes(cute.slice_(sA, (None, None, 3)), 0, 2)
                        sB_0 = cute.group_modes(cute.slice_(sB, (None, None, 0)), 0, 2)
                        sB_1 = cute.group_modes(cute.slice_(sB, (None, None, 1)), 0, 2)
                        sB_2 = cute.group_modes(cute.slice_(sB, (None, None, 2)), 0, 2)
                        sB_3 = cute.group_modes(cute.slice_(sB, (None, None, 3)), 0, 2)
                        if (num_kp & cutlass.Int32(3)) == cutlass.Int32(0):
                            while kp0 < num_kp:
                                for st_u in cutlass.range_constexpr(4):
                                    kp_st = kp0 + cutlass.Int32(st_u)
                                    gA_e = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, kp_st, g_a0)), (None, None, 0)), 0, 2)
                                    gB_e = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile0, kp_st, g0)), (None, None, 0)), 0, 2)
                                    sA_st = sA_0 if st_u == 0 else (sA_1 if st_u == 1 else (sA_2 if st_u == 2 else sA_3))
                                    sB_st = sB_0 if st_u == 0 else (sB_1 if st_u == 1 else (sB_2 if st_u == 2 else sB_3))
                                    _issue_tma_stage_3d(
                                        tma_a, tma_b, sA_st, sB_st, gA_e, gB_e,
                                        sSF_base + cutlass.Uint32(st_u * SF_STAGE_BYTES), gSA_p0, gSB_p0,
                                        sa_bytes0, cutlass.Uint32(SB_SF_BYTES), tx_bytes0,
                                        mbar_full0_u32 + cutlass.Uint32(st_u * 8),
                                        mbar_empty0_u32 + cutlass.Uint32(st_u * 8),
                                        s_mbar.iterator + st_u, empty_parity,
                                        cp_a, cp_b0, SA_SF_BYTES,
                                    )
                                    gSA_p0 = gSA_p0 + gSA_step0
                                    gSB_p0 = gSB_p0 + gSB_step
                                empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp0 = kp0 + cutlass.Int32(4)
                        else:
                            while kp0 < num_kp:
                                gA_t0 = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, kp0, g_a0)), (None, None, 0)), 0, 2)
                                gB_t0 = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile0, kp0, g0)), (None, None, 0)), 0, 2)
                                _dispatch_tma_stage_3d(
                                    stage, tma_a, tma_b, sA, sB, gA_t0, gB_t0,
                                    sSF_base, gSA_p0, gSB_p0, sa_bytes0, cutlass.Uint32(SB_SF_BYTES), tx_bytes0,
                                    mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity,
                                    cp_a, cp_b0,
                                    STAGES, SA_SF_BYTES, SF_STAGE_BYTES,
                                )
                                gSA_p0 = gSA_p0 + gSA_step0
                                gSB_p0 = gSB_p0 + gSB_step
                                stage = stage + cutlass.Int32(1)
                                if stage == cutlass.Int32(STAGES):
                                    stage = cutlass.Int32(0)
                                    empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp0 = kp0 + cutlass.Int32(1)
                    else:
                        while kp0 < num_kp:
                            gA_t0 = cute.group_modes(
                                cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, kp0, g_a0)), (None, None, 0)),
                                0, 2,
                            )
                            gB_t0 = cute.group_modes(
                                cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile0, kp0, g0)), (None, None, 0)),
                                0, 2,
                            )
                            _dispatch_tma_stage_3d(
                                stage, tma_a, tma_b, sA, sB, gA_t0, gB_t0,
                                sSF_base, gSA_p0, gSB_p0, sa_bytes0, cutlass.Uint32(SB_SF_BYTES), tx_bytes0,
                                mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity,
                                cp_a, cp_b0,
                                STAGES, SA_SF_BYTES, SF_STAGE_BYTES,
                            )
                            gSA_p0 = gSA_p0 + gSA_step0
                            gSB_p0 = gSB_p0 + gSB_step
                            stage = stage + cutlass.Int32(1)
                            if stage == cutlass.Int32(STAGES):
                                stage = cutlass.Int32(0)
                                empty_parity = empty_parity ^ cutlass.Int32(1)
                            kp0 = kp0 + cutlass.Int32(1)

                    # Subsequent persistent tiles in continuous cross-tile TMA ring
                    tile_id = bidx + gdim
                    while tile_id < total_tiles:
                        m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                        g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                        cp_b = cp_norm
                        if masked_m[g] <= cutlass.Int32(EF_ROW_CAP):
                            cp_b = cp_b_ef
                        m_tile_base = m_tile_in_g << cutlass.Int32(BM_SHIFT)
                        n_tile_base = n_tile << cutlass.Int32(BN_SHIFT)

                        g_a = g
                        m_tma_tile = m_tile_in_g
                        sa_rows = cutlass.Int32(BM)
                        gSA_p = cutlass.Uint64(0)
                        gSA_step = cutlass.Uint64(0)
                        if is_compact != cutlass.Int32(0):
                            g_a = cutlass.Int32(0)
                            b0 = blk0[g]
                            m_tma_tile = (b0 << cutlass.Int32(7 - BM_SHIFT)) + m_tile_in_g
                            row_base_i32 = b0 << cutlass.Int32(7)
                            sa_rows = min_i32(cutlass.Int32(BM), act_rows - (row_base_i32 + m_tile_base))
                            gSA_p = gSA_base + cutlass.Uint64((cutlass.Int64(row_base_i32) + cutlass.Int64(m_tile_base)) << cutlass.Int64(2))
                            gSA_step = cutlass.Uint64(cutlass.Int64(act_rows) << cutlass.Int64(2))
                        else:
                            sa_rows = min_i32(cutlass.Int32(BM), m_cap - m_tile_base)
                            sa_g_off = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap) + cutlass.Int64(m_tile_base)
                            gSA_p = gSA_base + cutlass.Uint64(sa_g_off << cutlass.Int64(2))
                            gSA_step = cutlass.Uint64(cutlass.Int64(m_cap) << cutlass.Int64(2))

                        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
                        tx_bytes = cutlass.Uint32(FIXED_TX_BYTES) + sa_bytes
                        sw_g_off = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
                        gSB_p = gSW_base + cutlass.Uint64(sw_g_off << cutlass.Int64(2))

                        kp = cutlass.Int32(0)
                        if cutlass.const_expr(STAGES == 2):
                            sA_0 = cute.group_modes(cute.slice_(sA, (None, None, 0)), 0, 2)
                            sA_1 = cute.group_modes(cute.slice_(sA, (None, None, 1)), 0, 2)
                            sB_0 = cute.group_modes(cute.slice_(sB, (None, None, 0)), 0, 2)
                            sB_1 = cute.group_modes(cute.slice_(sB, (None, None, 1)), 0, 2)
                            if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                                while kp < num_kp:
                                    gA_k0 = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile, kp, g_a)), (None, None, 0)), 0, 2)
                                    gB_k0 = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile, kp, g)), (None, None, 0)), 0, 2)
                                    _issue_tma_stage_3d(
                                        tma_a, tma_b, sA_0, sB_0, gA_k0, gB_k0,
                                        sSF_base, gSA_p, gSB_p, sa_bytes, cutlass.Uint32(SB_SF_BYTES), tx_bytes,
                                        mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity,
                                        cp_a, cp_b, SA_SF_BYTES,
                                    )
                                    gSA_p = gSA_p + gSA_step
                                    gSB_p = gSB_p + gSB_step
                                    kp_1 = kp + cutlass.Int32(1)
                                    gA_k1 = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile, kp_1, g_a)), (None, None, 0)), 0, 2)
                                    gB_k1 = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile, kp_1, g)), (None, None, 0)), 0, 2)
                                    _issue_tma_stage_3d(
                                        tma_a, tma_b, sA_1, sB_1, gA_k1, gB_k1,
                                        sSF_base + cutlass.Uint32(SF_STAGE_BYTES), gSA_p, gSB_p, sa_bytes, cutlass.Uint32(SB_SF_BYTES), tx_bytes,
                                        mbar_full0_u32 + cutlass.Uint32(8), mbar_empty0_u32 + cutlass.Uint32(8), s_mbar.iterator + 1, empty_parity,
                                        cp_a, cp_b, SA_SF_BYTES,
                                    )
                                    gSA_p = gSA_p + gSA_step
                                    gSB_p = gSB_p + gSB_step
                                    empty_parity = empty_parity ^ cutlass.Int32(1)
                                    kp = kp + cutlass.Int32(2)
                            else:
                                while kp < num_kp:
                                    gA_tile = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile, kp, g_a)), (None, None, 0)), 0, 2)
                                    gB_tile = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile, kp, g)), (None, None, 0)), 0, 2)
                                    _dispatch_tma_stage_3d(
                                        stage, tma_a, tma_b, sA, sB, gA_tile, gB_tile,
                                        sSF_base, gSA_p, gSB_p, sa_bytes, cutlass.Uint32(SB_SF_BYTES), tx_bytes,
                                        mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity,
                                        cp_a, cp_b,
                                        STAGES, SA_SF_BYTES, SF_STAGE_BYTES,
                                    )
                                    gSA_p = gSA_p + gSA_step
                                    gSB_p = gSB_p + gSB_step
                                    stage = stage ^ cutlass.Int32(1)
                                    if stage == cutlass.Int32(0):
                                        empty_parity = empty_parity ^ cutlass.Int32(1)
                                    kp = kp + cutlass.Int32(1)
                        elif cutlass.const_expr(STAGES == 4):
                            sA_0 = cute.group_modes(cute.slice_(sA, (None, None, 0)), 0, 2)
                            sA_1 = cute.group_modes(cute.slice_(sA, (None, None, 1)), 0, 2)
                            sA_2 = cute.group_modes(cute.slice_(sA, (None, None, 2)), 0, 2)
                            sA_3 = cute.group_modes(cute.slice_(sA, (None, None, 3)), 0, 2)
                            sB_0 = cute.group_modes(cute.slice_(sB, (None, None, 0)), 0, 2)
                            sB_1 = cute.group_modes(cute.slice_(sB, (None, None, 1)), 0, 2)
                            sB_2 = cute.group_modes(cute.slice_(sB, (None, None, 2)), 0, 2)
                            sB_3 = cute.group_modes(cute.slice_(sB, (None, None, 3)), 0, 2)
                            if (num_kp & cutlass.Int32(3)) == cutlass.Int32(0):
                                while kp < num_kp:
                                    for st_u in cutlass.range_constexpr(4):
                                        kp_st = kp + cutlass.Int32(st_u)
                                        gA_k = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile, kp_st, g_a)), (None, None, 0)), 0, 2)
                                        gB_k = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile, kp_st, g)), (None, None, 0)), 0, 2)
                                        sA_st = sA_0 if st_u == 0 else (sA_1 if st_u == 1 else (sA_2 if st_u == 2 else sA_3))
                                        sB_st = sB_0 if st_u == 0 else (sB_1 if st_u == 1 else (sB_2 if st_u == 2 else sB_3))
                                        _issue_tma_stage_3d(
                                            tma_a, tma_b, sA_st, sB_st, gA_k, gB_k,
                                            sSF_base + cutlass.Uint32(st_u * SF_STAGE_BYTES), gSA_p, gSB_p,
                                            sa_bytes, cutlass.Uint32(SB_SF_BYTES), tx_bytes,
                                            mbar_full0_u32 + cutlass.Uint32(st_u * 8),
                                            mbar_empty0_u32 + cutlass.Uint32(st_u * 8),
                                            s_mbar.iterator + st_u, empty_parity,
                                            cp_a, cp_b, SA_SF_BYTES,
                                        )
                                        gSA_p = gSA_p + gSA_step
                                        gSB_p = gSB_p + gSB_step
                                    empty_parity = empty_parity ^ cutlass.Int32(1)
                                    kp = kp + cutlass.Int32(4)
                            else:
                                while kp < num_kp:
                                    gA_tile = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile, kp, g_a)), (None, None, 0)), 0, 2)
                                    gB_tile = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile, kp, g)), (None, None, 0)), 0, 2)
                                    _dispatch_tma_stage_3d(
                                        stage, tma_a, tma_b, sA, sB, gA_tile, gB_tile,
                                        sSF_base, gSA_p, gSB_p, sa_bytes, cutlass.Uint32(SB_SF_BYTES), tx_bytes,
                                        mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity,
                                        cp_a, cp_b,
                                        STAGES, SA_SF_BYTES, SF_STAGE_BYTES,
                                    )
                                    gSA_p = gSA_p + gSA_step
                                    gSB_p = gSB_p + gSB_step
                                    stage = stage + cutlass.Int32(1)
                                    if stage == cutlass.Int32(STAGES):
                                        stage = cutlass.Int32(0)
                                        empty_parity = empty_parity ^ cutlass.Int32(1)
                                    kp = kp + cutlass.Int32(1)
                        else:
                            while kp < num_kp:
                                gA_tile = cute.group_modes(
                                    cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile, kp, g_a)), (None, None, 0)),
                                    0, 2,
                                )
                                gB_tile = cute.group_modes(
                                    cute.slice_(cute.local_tile(mB_tma, (BN, 128, 1), (n_tile, kp, g)), (None, None, 0)),
                                    0, 2,
                                )
                                _dispatch_tma_stage_3d(
                                    stage, tma_a, tma_b, sA, sB, gA_tile, gB_tile,
                                    sSF_base, gSA_p, gSB_p, sa_bytes, cutlass.Uint32(SB_SF_BYTES), tx_bytes,
                                    mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity,
                                    cp_a, cp_b,
                                    STAGES, SA_SF_BYTES, SF_STAGE_BYTES,
                                )
                                gSA_p = gSA_p + gSA_step
                                gSB_p = gSB_p + gSB_step
                                stage = stage + cutlass.Int32(1)
                                if stage == cutlass.Int32(STAGES):
                                    stage = cutlass.Int32(0)
                                    empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp = kp + cutlass.Int32(1)
                        tile_id = tile_id + gdim
        else:
            # --- Math Warps: WM_WARPS x 4 warp grid (4 warps Decode/Mid32, 8 warps PF64, 16 warps PF128w16) ---
            wm = cutlass.Int32(0)
            wn = warp_id
            m_w_base = cutlass.Int32(0)
            if cutlass.const_expr(WM_WARPS >= 2):
                wm = warp_id >> cutlass.Int32(2)
                wn = warp_id & cutlass.Int32(3)
                m_w_base = wm << cutlass.Int32(5)
            group = lane >> cutlass.Int32(2)    # 0..7
            tid = lane & cutlass.Int32(3)       # 0..3
            n_w_base = wn << cutlass.Int32(WN_SHIFT)

            a_row0 = m_w_base + (lane & cutlass.Int32(15))
            a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
            ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

            b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
            b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
            ldB_off0 = cutlass.Uint32((b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

            la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
            lb_row = n_w_base + group
            sSA_rel = cutlass.Uint32(la_row << cutlass.Int32(2))
            sSB_rel = cutlass.Uint32(SA_SF_BYTES + (lb_row << cutlass.Int32(2)))

            inter = N >> cutlass.Int32(1)
            num_kp_out = inter >> cutlass.Int32(7)
            D_base = cutlass.Uint64(D_u32.iterator.toint())

            # Pre-PDL-wait decode of tile 0 (masked_m / blk0 are grandparent-or-older)
            g = cutlass.Int32(0)
            m_tile_in_g = cutlass.Int32(0)
            n_tile = cutlass.Int32(0)
            rows_valid = cutlass.Int32(0)
            row_base = cutlass.Int64(0)
            if bidx < total_tiles:
                m_glob, n_tile = _decode_tile_id(bidx, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                rows_valid = masked_m[g]
                if rows_valid > max_rows:
                    rows_valid = max_rows
                row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)
                if is_compact != cutlass.Int32(0):
                    row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)

            if pdl == cutlass.Int32(2):
                pdl_wait_fence()
            if bidx >= total_tiles:
                if pdl != cutlass.Int32(0):
                    if tidx == cutlass.Int32(0):
                        # D2': trigger only after this kernel's own wait (FC1 sits between routing and FC2; REVERT_NOTES.md)
                        pdl_launch_dependents_fence()

            acc = cute.make_rmem_tensor(cute.make_layout((MI, NI, 4), stride=(NI * 4, 4, 1)), cutlass.Float32)

            stage = cutlass.Int32(0)
            full_parity = cutlass.Int32(0)
            amax_buf = cutlass.Int32(0)
            tile_id = bidx
            while tile_id < total_tiles:
                if tile_id + gdim >= total_tiles:
                    if pdl != cutlass.Int32(0):
                        if tidx == cutlass.Int32(0):
                            # D2': trigger only after this kernel's own wait (FC1 sits between routing and FC2; REVERT_NOTES.md)
                            pdl_launch_dependents_fence()
                m_tile_base = m_tile_in_g << cutlass.Int32(BM_SHIFT)
                n_tile_base = n_tile << cutlass.Int32(BN_SHIFT)

                acc.fill(0.0)

                kp = cutlass.Int32(0)
                if cutlass.const_expr(STAGES == 2):
                    if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                        while kp < num_kp:
                            mbarrier_wait_u32(mbar_full0_u32, full_parity)
                            _tma_dec_compute_bk128(
                                sA_base, sB_base, sSF_base,
                                ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                                acc, mbar_empty0_u32, MI, NI,
                            )
                            mbarrier_wait_u32(mbar_full0_u32 + cutlass.Uint32(8), full_parity)
                            _tma_dec_compute_bk128(
                                sA_base + cutlass.Uint32(SA_STAGE_BYTES),
                                sB_base + cutlass.Uint32(SB_STAGE_BYTES),
                                sSF_base + cutlass.Uint32(SF_STAGE_BYTES),
                                ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                                acc, mbar_empty0_u32 + cutlass.Uint32(8), MI, NI,
                            )
                            full_parity = full_parity ^ cutlass.Int32(1)
                            kp = kp + cutlass.Int32(2)
                    else:
                        while kp < num_kp:
                            st_u = cutlass.Uint32(stage)
                            mbar_f = mbar_full0_u32 + (st_u << cutlass.Uint32(3))
                            mbar_e = mbar_empty0_u32 + (st_u << cutlass.Uint32(3))
                            st_a = sA_base + st_u * cutlass.Uint32(SA_STAGE_BYTES)
                            st_b = sB_base + st_u * cutlass.Uint32(SB_STAGE_BYTES)
                            st_sf = sSF_base + st_u * cutlass.Uint32(SF_STAGE_BYTES)

                            mbarrier_wait_u32(mbar_f, full_parity)
                            _tma_dec_compute_bk128(
                                st_a, st_b, st_sf,
                                ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                                acc, mbar_e, MI, NI,
                            )

                            stage = stage ^ cutlass.Int32(1)
                            if stage == cutlass.Int32(0):
                                full_parity = full_parity ^ cutlass.Int32(1)
                            kp = kp + cutlass.Int32(1)
                elif cutlass.const_expr(STAGES == 4):
                    if (num_kp & cutlass.Int32(3)) == cutlass.Int32(0):
                        while kp < num_kp:
                            for st_u in cutlass.range_constexpr(4):
                                mbarrier_wait_u32(mbar_full0_u32 + cutlass.Uint32(st_u * 8), full_parity)
                                _tma_dec_compute_bk128(
                                    sA_base + cutlass.Uint32(st_u * SA_STAGE_BYTES),
                                    sB_base + cutlass.Uint32(st_u * SB_STAGE_BYTES),
                                    sSF_base + cutlass.Uint32(st_u * SF_STAGE_BYTES),
                                    ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                                    acc, mbar_empty0_u32 + cutlass.Uint32(st_u * 8), MI, NI,
                                )
                            full_parity = full_parity ^ cutlass.Int32(1)
                            kp = kp + cutlass.Int32(4)
                    else:
                        while kp < num_kp:
                            st_u = cutlass.Uint32(stage)
                            mbar_f = mbar_full0_u32 + (st_u << cutlass.Uint32(3))
                            mbar_e = mbar_empty0_u32 + (st_u << cutlass.Uint32(3))
                            st_a = sA_base + st_u * cutlass.Uint32(SA_STAGE_BYTES)
                            st_b = sB_base + st_u * cutlass.Uint32(SB_STAGE_BYTES)
                            st_sf = sSF_base + st_u * cutlass.Uint32(SF_STAGE_BYTES)

                            mbarrier_wait_u32(mbar_f, full_parity)
                            _tma_dec_compute_bk128(
                                st_a, st_b, st_sf,
                                ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                                acc, mbar_e, MI, NI,
                            )

                            stage = stage + cutlass.Int32(1)
                            if stage == cutlass.Int32(STAGES):
                                stage = cutlass.Int32(0)
                                full_parity = full_parity ^ cutlass.Int32(1)
                            kp = kp + cutlass.Int32(1)
                else:
                    while kp < num_kp:
                        st_u = cutlass.Uint32(stage)
                        mbar_f = mbar_full0_u32 + (st_u << cutlass.Uint32(3))
                        mbar_e = mbar_empty0_u32 + (st_u << cutlass.Uint32(3))
                        st_a = sA_base + st_u * cutlass.Uint32(SA_STAGE_BYTES)
                        st_b = sB_base + st_u * cutlass.Uint32(SB_STAGE_BYTES)
                        st_sf = sSF_base + st_u * cutlass.Uint32(SF_STAGE_BYTES)

                        mbarrier_wait_u32(mbar_f, full_parity)
                        _tma_dec_compute_bk128(
                            st_a, st_b, st_sf,
                            ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                            acc, mbar_e, MI, NI,
                        )

                        stage = stage + cutlass.Int32(1)
                        if stage == cutlass.Int32(STAGES):
                            stage = cutlass.Int32(0)
                            full_parity = full_parity ^ cutlass.Int32(1)
                        kp = kp + cutlass.Int32(1)

                # --- Epilogue (overlaps 100% with next tile's TMA loads in producer warp!) ---
                use_cs = cutlass.Int32(0)
                if cutlass.const_expr(EPI == 0 and BN == 64):
                    col_base = n_tile_base + n_w_base
                    for mi in cutlass.range_constexpr(MI):
                        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                        r_in1 = r_in0 + cutlass.Int32(8)
                        _store_bf16_row_stg64(
                            f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                            f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                            D_base, row_base, r_in0, rows_valid, N, col_base, tid, use_cs,
                        )
                        _store_bf16_row_stg64(
                            f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                            f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                            D_base, row_base, r_in1, rows_valid, N, col_base, tid, use_cs,
                        )

                if cutlass.const_expr(EPI == 0 and BN == 128):
                    col_base = n_tile_base + n_w_base
                    if cutlass.const_expr(BM == 32 and STAGES == 4):
                        if (D_base & cutlass.Uint64(15)) == cutlass.Uint64(0):
                            _store_mid32_tma_s2g(
                                acc, sD_base, D_base, row_base, m_tile_base, rows_valid,
                                N, n_tile_base, wn, lane, group, tid,
                            )
                        else:
                            for mi in cutlass.range_constexpr(MI):
                                _store_bf16_row_stg128(
                                    f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                                    f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                                    f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
                                    f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
                                    D_base, row_base, m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group, rows_valid, N, col_base, tid, use_cs,
                                )
                                _store_bf16_row_stg128(
                                    f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                                    f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                                    f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
                                    f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
                                    D_base, row_base, m_tile_base + m_w_base + cutlass.Int32(mi * 16 + 8) + group, rows_valid, N, col_base, tid, use_cs,
                                )
                    else:
                        for mi in cutlass.range_constexpr(MI):
                            r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                            r_in1 = r_in0 + cutlass.Int32(8)
                            _store_bf16_row_stg128(
                                f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                                f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                                f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
                                f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
                                D_base, row_base, r_in0, rows_valid, N, col_base, tid, use_cs,
                            )
                            _store_bf16_row_stg128(
                                f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                                f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                                f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
                                f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
                                D_base, row_base, r_in1, rows_valid, N, col_base, tid, use_cs,
                            )

                if cutlass.const_expr(EPI == 0 and BN == 256):
                    col_base = n_tile_base + n_w_base
                    col_base_hi = col_base + cutlass.Int32(32)
                    for mi in cutlass.range_constexpr(MI):
                        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                        r_in1 = r_in0 + cutlass.Int32(8)
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                            f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                            f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
                            f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
                            D_base, row_base, r_in0, rows_valid, N, col_base, tid, use_cs,
                        )
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 4, 0], acc[mi, 4, 1]),
                            f32x2_to_bf16x2(acc[mi, 5, 0], acc[mi, 5, 1]),
                            f32x2_to_bf16x2(acc[mi, 6, 0], acc[mi, 6, 1]),
                            f32x2_to_bf16x2(acc[mi, 7, 0], acc[mi, 7, 1]),
                            D_base, row_base, r_in0, rows_valid, N, col_base_hi, tid, use_cs,
                        )
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                            f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                            f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
                            f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
                            D_base, row_base, r_in1, rows_valid, N, col_base, tid, use_cs,
                        )
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 4, 2], acc[mi, 4, 3]),
                            f32x2_to_bf16x2(acc[mi, 5, 2], acc[mi, 5, 3]),
                            f32x2_to_bf16x2(acc[mi, 6, 2], acc[mi, 6, 3]),
                            f32x2_to_bf16x2(acc[mi, 7, 2], acc[mi, 7, 3]),
                            D_base, row_base, r_in1, rows_valid, N, col_base_hi, tid, use_cs,
                        )

                if cutlass.const_expr(EPI == 1):
                    s_amax_cur = s_amax_base
                    if cutlass.const_expr(BN != 256):
                        if amax_buf != cutlass.Int32(0):
                            s_amax_cur = s_amax_base + cutlass.Uint32(AMAX_BUF_BYTES)
                        amax_buf = amax_buf ^ cutlass.Int32(1)

                    sd_base = cutlass.Int64(g) * cutlass.Int64(num_kp_out) * cutlass.Int64(m_cap)
                    sd_stride = cutlass.Int64(m_cap)
                    if is_compact != cutlass.Int32(0):
                        sd_base = row_base
                        sd_stride = cutlass.Int64(act_rows)

                    if cutlass.const_expr(BN == 64):
                        # Decode SwiGLU: BM=16, BN=64 (double-buffered s_amax -> 1 barrier/tile!)
                        r_loc0 = group
                        r_loc1 = group + cutlass.Int32(8)
                        r_in0 = m_tile_base + r_loc0
                        r_in1 = m_tile_base + r_loc1

                        g01 = f32x2_to_bf16x2(acc[0, 0, 0], acc[0, 1, 0])
                        u01 = f32x2_to_bf16x2(acc[0, 0, 1], acc[0, 1, 1])
                        h0_a, h0_b = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g01, u01))
                        ax0 = fmax_f32(fabs_f32(h0_a), fabs_f32(h0_b))
                        ax0 = fmax_f32(ax0, shfl_bfly_f32(ax0, cutlass.Int32(2)))
                        ax0 = fmax_f32(ax0, shfl_bfly_f32(ax0, cutlass.Int32(1)))

                        g23 = f32x2_to_bf16x2(acc[0, 0, 2], acc[0, 1, 2])
                        u23 = f32x2_to_bf16x2(acc[0, 0, 3], acc[0, 1, 3])
                        h1_a, h1_b = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g23, u23))
                        ax1 = fmax_f32(fabs_f32(h1_a), fabs_f32(h1_b))
                        ax1 = fmax_f32(ax1, shfl_bfly_f32(ax1, cutlass.Int32(2)))
                        ax1 = fmax_f32(ax1, shfl_bfly_f32(ax1, cutlass.Int32(1)))

                        if tid == cutlass.Int32(0):
                            sts_f32(s_amax_cur + cutlass.Uint32(((wn << cutlass.Int32(4)) + r_loc0) << cutlass.Int32(2)), ax0)
                            sts_f32(s_amax_cur + cutlass.Uint32(((wn << cutlass.Int32(4)) + r_loc1) << cutlass.Int32(2)), ax1)
                        named_barrier_sync(1, 128)

                        amax0 = cutlass.Float32(1e-10)
                        amax1 = cutlass.Float32(1e-10)
                        for w_idx in cutlass.range_constexpr(4):
                            amax0 = fmax_f32(amax0, lds_f32(s_amax_cur + cutlass.Uint32((cutlass.Int32(w_idx * 16) + r_loc0) << cutlass.Int32(2))))
                            amax1 = fmax_f32(amax1, lds_f32(s_amax_cur + cutlass.Uint32((cutlass.Int32(w_idx * 16) + r_loc1) << cutlass.Int32(2))))

                        qs0, byte0, _ = e8m0_from_amax_ue8m0(amax0)
                        qs1, byte1, _ = e8m0_from_amax_ue8m0(amax1)

                        j_blk_u32 = (n_tile << cutlass.Int32(3)) + (wn << cutlass.Int32(1))
                        kp_out = n_tile >> cutlass.Int32(2)
                        byte_in_w = n_tile & cutlass.Int32(3)
                        base_lane = lane & cutlass.Int32(~3)

                        q0_pack = fp8x4_from_scaled_f32(h0_a, h0_b, cutlass.Float32(0.0), cutlass.Float32(0.0), qs0)
                        x0 = shfl_idx_u32(q0_pack, base_lane)
                        x1 = shfl_idx_u32(q0_pack, base_lane + cutlass.Int32(1))
                        x2 = shfl_idx_u32(q0_pack, base_lane + cutlass.Int32(2))
                        x3 = shfl_idx_u32(q0_pack, base_lane + cutlass.Int32(3))
                        if r_in0 < rows_valid:
                            dq_off0 = (row_base + cutlass.Int64(r_in0)) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64(j_blk_u32)
                            if tid == cutlass.Int32(0):
                                w_lo0 = (
                                    (x0 & cutlass.Uint32(0xFF))
                                    | ((x1 & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
                                    | ((x2 & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
                                    | ((x3 & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
                                )
                                D_u32[dq_off0] = w_lo0
                                if wn == cutlass.Int32(0):
                                    word0 = sd_base + cutlass.Int64(kp_out) * sd_stride + cutlass.Int64(r_in0)
                                    SD_u8[(word0 << cutlass.Int64(2)) + cutlass.Int64(byte_in_w)] = cutlass.Uint8(byte0)
                            if tid == cutlass.Int32(1):
                                w_hi0 = (
                                    ((x0 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF))
                                    | (((x1 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
                                    | (((x2 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
                                    | (((x3 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
                                )
                                D_u32[dq_off0 + cutlass.Int64(1)] = w_hi0

                        q1_pack = fp8x4_from_scaled_f32(h1_a, h1_b, cutlass.Float32(0.0), cutlass.Float32(0.0), qs1)
                        sync_warp()
                        y0 = shfl_idx_u32(q1_pack, base_lane)
                        y1 = shfl_idx_u32(q1_pack, base_lane + cutlass.Int32(1))
                        y2 = shfl_idx_u32(q1_pack, base_lane + cutlass.Int32(2))
                        y3 = shfl_idx_u32(q1_pack, base_lane + cutlass.Int32(3))
                        if r_in1 < rows_valid:
                            dq_off1 = (row_base + cutlass.Int64(r_in1)) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64(j_blk_u32)
                            if tid == cutlass.Int32(0):
                                w_lo1 = (
                                    (y0 & cutlass.Uint32(0xFF))
                                    | ((y1 & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
                                    | ((y2 & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
                                    | ((y3 & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
                                )
                                D_u32[dq_off1] = w_lo1
                                if wn == cutlass.Int32(0):
                                    word1 = sd_base + cutlass.Int64(kp_out) * sd_stride + cutlass.Int64(r_in1)
                                    SD_u8[(word1 << cutlass.Int64(2)) + cutlass.Int64(byte_in_w)] = cutlass.Uint8(byte1)
                            if tid == cutlass.Int32(1):
                                w_hi1 = (
                                    ((y0 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF))
                                    | (((y1 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
                                    | (((y2 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
                                    | (((y3 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
                                )
                                D_u32[dq_off1 + cutlass.Int64(1)] = w_hi1

                    if cutlass.const_expr(BN == 128 and MI == 1):
                        _swiglu_bn128_1mi_epilogue(
                            acc, s_amax_cur, D_u32, SD_u8, row_base, sd_base, sd_stride,
                            m_tile_base, rows_valid, n_tile_base, wn, inter, lane, group, tid,
                        )

                    if cutlass.const_expr(BN == 128 and MI == 2):
                        _swiglu_bn128_2mi_epilogue(
                            acc, 0, s_amax_cur, D_u32, SD_u8, row_base, sd_base, sd_stride,
                            m_tile_base, m_w_base, rows_valid, n_tile_base, wn, inter, lane, group, tid,
                            0, BM_SHIFT, MATH_THREADS,
                        )

                    if cutlass.const_expr(BN == 256 and MI == 2):
                        _swiglu_bn256_mi2_epilogue(
                            acc, D_u32, SD_u8, row_base, sd_base, sd_stride,
                            m_tile_base, m_w_base, rows_valid, n_tile, wn, inter, lane, group, tid,
                        )

                if cutlass.const_expr(EPI == 2):
                    c_base = n_tile_base + n_w_base + (tid << cutlass.Int32(1))
                    is_even_tid = (tid & cutlass.Int32(1)) == cutlass.Int32(0)
                    for mi in cutlass.range_constexpr(MI):
                        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                        r_in1 = r_in0 + cutlass.Int32(8)
                        tok0 = cutlass.Int32(-1)
                        w0 = cutlass.Float32(0.0)
                        if r_in0 < rows_valid:
                            slot0 = row_base + cutlass.Int64(r_in0)
                            tok0 = row_map[slot0]
                            w0 = weight_of_slot[slot0]
                        tok1 = cutlass.Int32(-1)
                        w1 = cutlass.Float32(0.0)
                        if r_in1 < rows_valid:
                            slot1 = row_base + cutlass.Int64(r_in1)
                            tok1 = row_map[slot1]
                            w1 = weight_of_slot[slot1]

                        out_row0 = cutlass.Int64(tok0) * cutlass.Int64(N)
                        out_row1 = cutlass.Int64(tok1) * cutlass.Int64(N)
                        for ni in cutlass.range_constexpr(NI):
                            c0 = c_base + cutlass.Int32(ni * 8)
                            v0, v1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(acc[mi, ni, 0], acc[mi, ni, 1]))
                            p0, p1 = mul_rn_f32x2(w0, w0, v0, v1)
                            lo0 = f32x2_to_bf16x2(p0, p1)
                            sync_warp()
                            hi0 = _shfl_bfly_u32(lo0, cutlass.Int32(1))
                            if is_even_tid:
                                if r_in0 < rows_valid:
                                    if tok0 >= cutlass.Int32(0):
                                        _red_v2_bf16x2(out_u16.iterator + out_row0 + cutlass.Int64(c0), lo0, hi0)

                            v2, v3 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(acc[mi, ni, 2], acc[mi, ni, 3]))
                            p2, p3 = mul_rn_f32x2(w1, w1, v2, v3)
                            lo1 = f32x2_to_bf16x2(p2, p3)
                            sync_warp()
                            hi1 = _shfl_bfly_u32(lo1, cutlass.Int32(1))
                            if is_even_tid:
                                if r_in1 < rows_valid:
                                    if tok1 >= cutlass.Int32(0):
                                        _red_v2_bf16x2(out_u16.iterator + out_row1 + cutlass.Int64(c0), lo1, hi1)

                tile_id = tile_id + gdim
                if tile_id < total_tiles:
                    m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                    g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                    rows_valid = masked_m[g]
                    if rows_valid > max_rows:
                        rows_valid = max_rows
                    row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)
                    if is_compact != cutlass.Int32(0):
                        row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
    else:
        if pdl == cutlass.Int32(2):
            pdl_wait_fence()
        if pdl != cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                # D2': trigger only after this kernel's own wait (FC1 sits between routing and FC2; REVERT_NOTES.md)
                pdl_launch_dependents_fence()


# =============================================================================
# TMA Layout Helpers
# =============================================================================

@cute.jit
def _make_tma_layouts_2d(rows: cutlass.Constexpr[int], stages: cutlass.Constexpr[int]):
    sw = cute.make_swizzle(3, 4, 3)
    s_atom = cute.make_composed_layout(sw, 0, cute.make_layout((rows, 128), stride=(128, 1)))
    s_staged = cute.make_composed_layout(
        sw, 0, cute.make_layout((rows, 128, stages), stride=(128, 1, rows * 128))
    )
    return s_atom, s_staged


# =============================================================================
# Distinct @cute.kernel definitions & AOT Exported @cute.jit Entrypoints
# =============================================================================

# --- Prefill Masked (BM=128, BN=128, BK=128, STAGES=2, 288 threads) ---

@cute.kernel
def moe_grouped_masked_bf16_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, masked_m, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        0, 0,
    )


@cute.jit
def moe_grouped_masked_bf16_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_masked_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, D_u32,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_masked_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, D_u32,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_masked_swiglu_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, masked_m, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        1, 0,
    )


@cute.jit
def moe_grouped_masked_swiglu_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_masked_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, DQ_u32, SD_u8,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_masked_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, DQ_u32, SD_u8,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_masked_combine_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor, out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, masked_m, SA_u32,
        SA_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        2, 0,
    )


@cute.jit
def moe_grouped_masked_combine_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_masked_combine_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_masked_combine_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# --- Prefill Compact (BM=128, BN=128, BK=128, STAGES=2, 288 threads) ---

@cute.kernel
def moe_grouped_compact_bf16_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        0, 1,
    )


@cute.jit
def moe_grouped_compact_bf16_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_compact_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_compact_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_compact_swiglu_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        1, 1,
    )


@cute.jit
def moe_grouped_compact_swiglu_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_compact_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_compact_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_compact_combine_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, SA_u32,
        SA_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        2, 1,
    )


@cute.jit
def moe_grouped_compact_combine_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_compact_combine_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_compact_combine_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# --- Decode Warp-Specialized 3D TMA (BM=16, BN=64, STAGES=4, masked+compact, 160 thr, 2 CTAs/SM) ---

@cute.kernel
def moe_grouped_bf16_decode_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, 16, 64, 4, 1,
    )


@cute.jit
def moe_grouped_bf16_decode_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(64, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (64, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_bf16_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_swiglu_decode_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        1, 16, 64, 4, 1,
    )


@cute.jit
def moe_grouped_swiglu_decode_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(64, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (64, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_swiglu_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_swiglu_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_combine_decode_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, SA_u32,
        SA_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        2, 16, 64, 4, 1,
    )


@cute.jit
def moe_grouped_combine_decode_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(64, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (64, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_combine_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_combine_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


# --- Decode Wide-N Solo-CTA 3D TMA (BM=16, BN=128, BK=128, 160 thr) ---

@cute.kernel
def moe_grouped_bf16_dec16x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, 16, 128, 2, 1,
    )


@cute.jit
def moe_grouped_bf16_dec16x128_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 2)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_dec16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_bf16_dec16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_bf16_dec16x128s4_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, 16, 128, 4, 1,
    )


@cute.jit
def moe_grouped_bf16_dec16x128s4_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_dec16x128s4_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_bf16_dec16x128s4_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_swiglu_dec16x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        1, 16, 128, 4, 1,
    )


@cute.jit
def moe_grouped_swiglu_dec16x128_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_swiglu_dec16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_swiglu_dec16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# --- Mid-M Warp-Specialized 3D TMA (BM=32, BN=128, BK=128, 160 thr) ---
# Plain/Combine: STAGES=4, 1 CTA/SM (~87.2 KiB, all 4 stages of K=512 in flight, zero SM contention!)
# SwiGLU:        STAGES=2, 2 CTAs/SM (~46.4 KiB)

@cute.kernel
def moe_grouped_bf16_mid32_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, 32, 128, 4, 1,
    )


@cute.jit
def moe_grouped_bf16_mid32_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(32, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_mid32_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_bf16_mid32_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_bf16_mid32x64s3_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, 32, 64, 3, 1,
    )


@cute.jit
def moe_grouped_bf16_mid32x64s3_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(32, 3)
    sB_atom, sB_staged = _make_tma_layouts_2d(64, 3)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (64, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_mid32x64s3_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_bf16_mid32x64s3_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_swiglu_mid32_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        1, 32, 128, 2, 1,
    )


@cute.jit
def moe_grouped_swiglu_mid32_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(32, 2)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_swiglu_mid32_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_swiglu_mid32_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_combine_mid32_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, SA_u32,
        SA_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        2, 32, 128, 4, 1,
    )


@cute.jit
def moe_grouped_combine_mid32_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(32, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_combine_mid32_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_combine_mid32_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# --- Prefill-64 Warp-Specialized 3D TMA (BM=64, BN=128, BK=128, STAGES=3, 288 thr, 1 CTA/SM) ---
# ~80.4 KiB SMEM, 8 math warps (2x4 = 32x32/warp -> 32 acc regs), 3-stage continuous TMA ring!

@cute.kernel
def moe_grouped_bf16_pf64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, 64, 128, 3, 2,
    )


@cute.jit
def moe_grouped_bf16_pf64_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(64, 3)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_bf16_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_swiglu_pf64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        1, 64, 128, 3, 2,
    )


@cute.jit
def moe_grouped_swiglu_pf64_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(64, 3)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_swiglu_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_swiglu_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_combine_pf64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, SA_u32,
        SA_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        2, 64, 128, 3, 2,
    )


@cute.jit
def moe_grouped_combine_pf64_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(64, 3)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_combine_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_combine_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# --- Prefill-64x256 2-Stage 3D TMA (BM=64, BN=256, BK=128, STAGES=2, 288 thr, N%256==0) ---
# ~86.5 KiB SMEM, 8 math warps (2x4 = 32x64/warp -> 64 QMMAs/stage), zero-SMEM zero-barrier SwiGLU!

@cute.kernel
def moe_grouped_bf16_pf64x256_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, 64, 256, 2, 2,
    )


@cute.jit
def moe_grouped_bf16_pf64x256_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(64, 2)
    sB_atom, sB_staged = _make_tma_layouts_2d(256, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (256, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_pf64x256_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_bf16_pf64x256_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_swiglu_pf64x256_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        1, 64, 256, 2, 2,
    )


@cute.jit
def moe_grouped_swiglu_pf64x256_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(64, 2)
    sB_atom, sB_staged = _make_tma_layouts_2d(256, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (256, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_swiglu_pf64x256_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_swiglu_pf64x256_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
