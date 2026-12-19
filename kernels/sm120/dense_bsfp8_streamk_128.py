"""SM120 persistent hybrid Stream-K WS-TMA 128x128 Block-FP8 GEMM."""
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
    mbarrier_arrive_expect_tx_u32,
    mbarrier_arrive_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    named_barrier_sync,
    stg128_u32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2, mma_m16n8k32_mxf8_f32
from kernels.common.quant_math import add_rn_f32x2
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue_gated
from .dense_bsfp8_base import _THREADS_WS9

# 4. dense_bsfp8_128x128_sm120: Persistent Hybrid Stream-K WS-TMA 128x128x128
# =============================================================================

@dsl_user_op
def _bsfp8_transpose_4x4_bf16x2_u32(
    p0: cutlass.Uint32,
    p1: cutlass.Uint32,
    p2: cutlass.Uint32,
    p3: cutlass.Uint32,
    tid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Zero-SMEM 4-lane 4x4 transpose of packed bf16x2 words for coalesced STG.128."""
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
def _bsfp8_st_release_gpu_u32(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bsfp8_ld_acquire_gpu_u32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.acquire.gpu.global.u32 $0, [$1];",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _bsfp8_stg128_f32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bsfp8_ldg128_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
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


@cute.jit
def _bsfp8_mma_row4_128(
    acc: cute.Tensor,
    mi: int,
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
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 0, 0], acc[mi, 0, 1], acc[mi, 0, 2], acc[mi, 0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, 0, 0,
    )
    acc[mi, 0, 0] = r0
    acc[mi, 0, 1] = r1
    acc[mi, 0, 2] = r2
    acc[mi, 0, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 1, 0], acc[mi, 1, 1], acc[mi, 1, 2], acc[mi, 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, 0, 0,
    )
    acc[mi, 1, 0] = r0
    acc[mi, 1, 1] = r1
    acc[mi, 1, 2] = r2
    acc[mi, 1, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 2, 0], acc[mi, 2, 1], acc[mi, 2, 2], acc[mi, 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, 0, 0,
    )
    acc[mi, 2, 0] = r0
    acc[mi, 2, 1] = r1
    acc[mi, 2, 2] = r2
    acc[mi, 2, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 3, 0], acc[mi, 3, 1], acc[mi, 3, 2], acc[mi, 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, 0, 0,
    )
    acc[mi, 3, 0] = r0
    acc[mi, 3, 1] = r1
    acc[mi, 3, 2] = r2
    acc[mi, 3, 3] = r3


@cute.jit
def _bsfp8_compute_stage_128x128_bk128_contig(
    stage_base: cutlass.Uint32,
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
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """64 QMMA.SF.16832/warp over Swizzle<3,4,3> 128x128x128 stage (1x128 x 128x128 byte_sel=0 broadcast)."""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        if cutlass.const_expr(k32 == 0):
            ldA_k = ldA_off0
        else:
            ldA_k = ldA_off0 ^ cutlass.Uint32(k32 * 32)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa0, sfb0, sfb1, sfb2, sfb3)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(4096))

        _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa1, sfb0, sfb1, sfb2, sfb3)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(6144))

        _bsfp8_mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa2, sfb0, sfb1, sfb2, sfb3)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 0, 0], acc[3, 0, 1], acc[3, 0, 2], acc[3, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa3, sfb0, 0, 0,
        )
        acc[3, 0, 0] = r0
        acc[3, 0, 1] = r1
        acc[3, 0, 2] = r2
        acc[3, 0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 1, 0], acc[3, 1, 1], acc[3, 1, 2], acc[3, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa3, sfb1, 0, 0,
        )
        acc[3, 1, 0] = r0
        acc[3, 1, 1] = r1
        acc[3, 1, 2] = r2
        acc[3, 1, 3] = r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 2, 0], acc[3, 2, 1], acc[3, 2, 2], acc[3, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa3, sfb2, 0, 0,
        )
        acc[3, 2, 0] = r0
        acc[3, 2, 1] = r1
        acc[3, 2, 2] = r2
        acc[3, 2, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 3, 0], acc[3, 3, 1], acc[3, 3, 2], acc[3, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa3, sfb3, 0, 0,
        )
        acc[3, 3, 0] = r0
        acc[3, 3, 1] = r1
        acc[3, 3, 2] = r2
        acc[3, 3, 3] = r3

        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa0, sfb0, sfb1, sfb2, sfb3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa1, sfb0, sfb1, sfb2, sfb3)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(6144))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _bsfp8_mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa2, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa3, sfb0, sfb1, sfb2, sfb3)


@cute.jit
def _bsfp8_sk_store_partials(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    gF_base: cutlass.Uint64,
    bidx: cutlass.Int32,
    tidx: cutlass.Int32,
):
    slot_bytes = cutlass.Int64(65536)
    base = gP_base + cutlass.Uint64(cutlass.Int64(bidx) * slot_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
    for mi in cutlass.range_constexpr(4):
        for ni in cutlass.range_constexpr(4):
            off = cutlass.Uint64((mi * 4 + ni) * 4096)
            _bsfp8_stg128_f32(base + off, acc[mi, ni, 0], acc[mi, ni, 1], acc[mi, ni, 2], acc[mi, ni, 3])
    named_barrier_sync(1, 256)
    if tidx == cutlass.Int32(0):
        _bsfp8_st_release_gpu_u32(gF_base + cutlass.Uint64(cutlass.Int64(bidx) << cutlass.Int64(2)), cutlass.Uint32(1))


@cute.jit
def _bsfp8_sk_reduce_peers(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    gF_base: cutlass.Uint64,
    grid_x: cutlass.Int32,
    rank: cutlass.Int32,
    iter_end: cutlass.Int32,
    tile_iter_end: cutlass.Int32,
    base_iters: cutlass.Int32,
    extra: cutlass.Int32,
    tidx: cutlass.Int32,
):
    slot_bytes = cutlass.Int64(65536)
    peer_iter = iter_end
    peer_rank = rank + cutlass.Int32(1)
    while peer_iter < tile_iter_end:
        peer_bidx = (grid_x - cutlass.Int32(1)) - peer_rank
        if tidx == cutlass.Int32(0):
            f_addr = gF_base + cutlass.Uint64(cutlass.Int64(peer_bidx) << cutlass.Int64(2))
            ready = cutlass.Uint32(0)
            while ready == cutlass.Uint32(0):
                ready = _bsfp8_ld_acquire_gpu_u32(f_addr)
        named_barrier_sync(1, 256)
        base = gP_base + cutlass.Uint64(cutlass.Int64(peer_bidx) * slot_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
        for mi in cutlass.range_constexpr(4):
            for ni in cutlass.range_constexpr(4):
                p0, p1, p2, p3 = _bsfp8_ldg128_f32(base + cutlass.Uint64((mi * 4 + ni) * 4096))
                acc[mi, ni, 0], acc[mi, ni, 1] = add_rn_f32x2(acc[mi, ni, 0], acc[mi, ni, 1], p0, p1)
                acc[mi, ni, 2], acc[mi, ni, 3] = add_rn_f32x2(acc[mi, ni, 2], acc[mi, ni, 3], p2, p3)
        named_barrier_sync(1, 256)
        if tidx == cutlass.Int32(0):
            _bsfp8_st_release_gpu_u32(gF_base + cutlass.Uint64(cutlass.Int64(peer_bidx) << cutlass.Int64(2)), cutlass.Uint32(0))
        peer_len = base_iters
        if peer_rank < extra:
            peer_len = base_iters + cutlass.Int32(1)
        peer_iter = peer_iter + peer_len
        peer_rank = peer_rank + cutlass.Int32(1)


@cute.jit
def _bsfp8_epilogue_reg_bf16_128x128(
    acc: cute.Tensor,
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier BF16 identity epilogue for 4 mi x 4 ni (64 rows x 32 cols/warp)."""
    lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
    n64 = cutlass.Int64(N)
    for mi in cutlass.range_constexpr(4):
        rA = m_base + cutlass.Int32(mi * 16) + group
        rB = rA + cutlass.Int32(8)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
            f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
            f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
            f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
            tid,
        )
        if rA < M:
            offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
            f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
            f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
            f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
            tid,
        )
        if rB < M:
            offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _bsfp8_store_splitk_partials_bf16_32cols_mi(
    acc: cute.Tensor,
    MI: int,
    gP_base: cutlass.Uint64,
    slice_base: cutlass.Int64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM coalesced STG.128 BF16 split-K partial store (8 BF16 = 16B/thread, 64B/quad!)."""
    lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
    n64 = cutlass.Int64(N)
    for mi in cutlass.range_constexpr(MI):
        if m_base + cutlass.Int32(mi * 16) < M:
            rA = m_base + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
                f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
                f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
                tid,
            )
            if rA < M:
                offA = (slice_base + cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gP_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
            o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
                f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
                f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
                tid,
            )
            if rB < M:
                offB = (slice_base + cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gP_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _bsfp8_p1_prod_slice(
    tma_a, mA_tma, tma_b, mB_tma,
    sA0, sB0, sA1, sB1,
    gSA_base: cutlass.Uint64, gSB_base: cutlass.Uint64,
    sf_base: cutlass.Uint32,
    mbar_f0_ptr, mbar_f1_ptr,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    kb_lo: cutlass.Int32, kb_hi: cutlass.Int32,
    stage: cutlass.Int32, empty_parity: cutlass.Int32,
):
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(7)
    gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
    gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
    tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
    tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
    tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
    tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

    sa_rows = min_i32(cutlass.Int32(128), sx_stride - m0)
    sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
    tx_bytes = cutlass.Uint32(33280) + sa_bytes

    kb = kb_lo
    while kb < kb_hi:
        kp_sc = cutlass.Int64(kb >> cutlass.Int32(2))
        gSA_p = gSA_base + cutlass.Uint64((kp_sc * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
        gSB_p = gSB_base + cutlass.Uint64((kp_sc * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
        if stage == cutlass.Int32(0):
            mbarrier_wait_u32(mbar_e0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_f0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=mbar_f0_ptr)
            cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=mbar_f0_ptr)
            cp_async_bulk_1d(sf_base, gSA_p, sa_bytes, mbar_f0)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p, cutlass.Uint32(512), mbar_f0)
        else:
            mbarrier_wait_u32(mbar_e1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_f1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kb)], tAsA1, tma_bar_ptr=mbar_f1_ptr)
            cute.copy(tma_b, tBgB[(None, kb)], tBsB1, tma_bar_ptr=mbar_f1_ptr)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(1024), gSA_p, sa_bytes, mbar_f1)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(1536), gSB_p, cutlass.Uint32(512), mbar_f1)
        stage = stage ^ cutlass.Int32(1)
        if stage == cutlass.Int32(0):
            empty_parity = empty_parity ^ cutlass.Int32(1)
        kb = kb + cutlass.Int32(1)
    return stage, empty_parity


@cute.kernel
def _dense_bsfp8_128x128_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    s_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(65536)
    mbar_f0_ptr = s_mbar.iterator
    mbar_f1_ptr = s_mbar.iterator + 1
    mbar_f0 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f1 = mbar_f0 + cutlass.Uint32(8)
    mbar_e0 = mbar_f0 + cutlass.Uint32(16)
    mbar_e1 = mbar_f0 + cutlass.Uint32(24)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(7)
    total_kb = K >> cutlass.Int32(7)
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    rank = (gdim - cutlass.Int32(1)) - bidx
    sk_iters = sk_tiles * total_kb
    base_iters = sk_iters // gdim
    extra = sk_iters - base_iters * gdim
    iter_start = cutlass.Int32(0)
    iter_end = cutlass.Int32(0)
    if sk_tiles > cutlass.Int32(0):
        if rank < extra:
            iter_start = rank * (base_iters + cutlass.Int32(1))
            iter_end = iter_start + base_iters + cutlass.Int32(1)
        else:
            iter_start = extra * (base_iters + cutlass.Int32(1)) + (rank - extra) * base_iters
            iter_end = iter_start + base_iters

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            stage = cutlass.Int32(0)
            empty_parity = cutlass.Int32(1)
            tile_id = bidx
            cur = iter_start
            while (tile_id < dp_tiles) or (cur < iter_end):
                work_tile = tile_id
                kb_lo = cutlass.Int32(0)
                kb_hi = total_kb
                if tile_id < dp_tiles:
                    tile_id = tile_id + gdim
                else:
                    sk_idx = cur // total_kb
                    kb_lo = cur - sk_idx * total_kb
                    kb_hi = kb_lo + (iter_end - cur)
                    if kb_hi > total_kb:
                        kb_hi = total_kb
                    work_tile = dp_tiles + sk_idx
                    cur = cur + (kb_hi - kb_lo)
                tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
                stage, empty_parity = _bsfp8_p1_prod_slice(
                    tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1,
                    gSA_base, gSB_base, sf_base,
                    mbar_f0_ptr, mbar_f1_ptr, mbar_f0, mbar_f1, mbar_e0, mbar_e1,
                    tm, tn, sx_stride, sw_stride, kb_lo, kb_hi, stage, empty_parity,
                )
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)
        m_w_base = warp_m << cutlass.Int32(6)
        n_w_base = warp_n << cutlass.Int32(5)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(16384 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        gD_base = cutlass.Uint64(D_u16.iterator.toint())
        gP_base = cutlass.Uint64(partials_f32.iterator.toint())
        gF_base = cutlass.Uint64(flags_i32.iterator.toint())
        acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)

        stage = cutlass.Int32(0)
        full_parity = cutlass.Int32(0)
        tile_id = bidx
        cur = iter_start
        while (tile_id < dp_tiles) or (cur < iter_end):
            is_dp = cutlass.Int32(1)
            sk_idx = cutlass.Int32(0)
            work_tile = tile_id
            kb_lo = cutlass.Int32(0)
            kb_hi = total_kb
            if tile_id < dp_tiles:
                tile_id = tile_id + gdim
            else:
                is_dp = cutlass.Int32(0)
                sk_idx = cur // total_kb
                kb_lo = cur - sk_idx * total_kb
                kb_hi = kb_lo + (iter_end - cur)
                if kb_hi > total_kb:
                    kb_hi = total_kb
                work_tile = dp_tiles + sk_idx
                cur = cur + (kb_hi - kb_lo)

            tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
            acc.fill(0.0)
            kb = kb_lo
            while kb < kb_hi:
                st_b = smem_base + cutlass.Uint32(stage << cutlass.Int32(15))
                sf_s = sf_base + cutlass.Uint32(stage << cutlass.Int32(10))
                mf = mbar_f0 + cutlass.Uint32(stage << cutlass.Int32(3))
                me = mbar_e0 + cutlass.Uint32(stage << cutlass.Int32(3))
                mbarrier_wait_u32(mf, full_parity)
                sh = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
                sfa_p = sf_s + sf_a_off
                sfb_p = sf_s + sf_b_off
                sfa0 = lds32(sfa_p) >> sh
                sfa1 = lds32(sfa_p + cutlass.Uint32(64)) >> sh
                sfa2 = lds32(sfa_p + cutlass.Uint32(128)) >> sh
                sfa3 = lds32(sfa_p + cutlass.Uint32(192)) >> sh
                sfb0 = lds32(sfb_p) >> sh
                sfb1 = lds32(sfb_p + cutlass.Uint32(32)) >> sh
                sfb2 = lds32(sfb_p + cutlass.Uint32(64)) >> sh
                sfb3 = lds32(sfb_p + cutlass.Uint32(96)) >> sh
                _bsfp8_compute_stage_128x128_bk128_contig(
                    st_b, ldA_off0, ldB_off0,
                    sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
                    me, acc,
                )
                stage = stage ^ cutlass.Int32(1)
                if stage == cutlass.Int32(0):
                    full_parity = full_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(1)

            if (is_dp == cutlass.Int32(0)) and (kb_lo > cutlass.Int32(0)):
                _bsfp8_sk_store_partials(acc, gP_base, gF_base, bidx, tidx)
            else:
                if (is_dp == cutlass.Int32(0)) and (kb_hi < total_kb):
                    _bsfp8_sk_reduce_peers(
                        acc, gP_base, gF_base, gdim, rank, iter_end,
                        (sk_idx + cutlass.Int32(1)) * total_kb, base_iters, extra, tidx,
                    )
                _bsfp8_epilogue_reg_bf16_128x128(
                    acc, gD_base,
                    (tm << cutlass.Int32(7)) + m_w_base, (tn << cutlass.Int32(7)) + n_w_base,
                    M, N, group, tid,
                )


@cute.jit
def dense_bsfp8_128x128_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, D_u16, partials_f32, flags_i32,
            M, N, K, sx_stride, sw_stride, swizzle_log2, dp_tiles, sk_tiles, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, D_u16, partials_f32, flags_i32,
            M, N, K, sx_stride, sw_stride, swizzle_log2, dp_tiles, sk_tiles, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
