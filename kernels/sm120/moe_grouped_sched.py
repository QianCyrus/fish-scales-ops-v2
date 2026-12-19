"""SM120 MoE PTX primitives, persistent tile prefix-scan scheduler, and SwiGLU epilogues."""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import (
    lds_f32,
    named_barrier_sync,
    stg128_u32,
    stg64_u32,
    sts_f32,
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2
from kernels.common.quant_math import (
    e8m0_from_amax_ue8m0,
    fabs_f32,
    fmax_f32,
    fp8x4_from_scaled_f32,
    shfl_bfly_f32,
    shfl_idx_u32,
    silu2_mul_bf16x2,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import fence_proxy_async_cta, sync_warp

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
