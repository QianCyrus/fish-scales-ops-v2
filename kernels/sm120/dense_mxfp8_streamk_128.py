"""SM120 Dense MXFP8 persistent hybrid Stream-K 128x128 WS-TMA engines."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.sm120.dense_views import mxfp8_bf16_views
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
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import mma_m16n8k32_mxf8_f32
from kernels.common.quant_math import add_rn_f32x2
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue_gated
from .dense_mxfp8_epi import (
    _THREADS_WS9,
    _epilogue_reg_bf16_32cols_mi,
    _epilogue_reg_quant_32cols_mi,
    _mma_row4_128,
)

# PART 5 (Round 4): Persistent Continuous-Ring Hybrid Stream-K WS-TMA Engines
#   - Zero-SMEM Register Epilogue (_transpose_4x4_bf16x2_u32 + STG.128)
#   - Continuous cross-tile TMA ring (ZERO drain between tiles/slices!)
#   - Deadlock-free Reverse-CTA Hybrid Stream-K + self-resetting flags
#   - dense_mxfp8_bf16_sm120:         9-warp 128x128x128 2-stage (67.6 KiB, 1D TMA scales)
#   - dense_mxfp8_bf16_256x128_sm120: 8-warp 256x128x64  3-stage (78.6 KiB, 1D TMA scales, 4.0 QMMA/LDSM)
# =============================================================================

@cute.jit
def _mma_row4_160(
    acc: cute.Tensor,
    mi: int,
    n_base: int,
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
    byte_sel: int,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base, 0], acc[mi, n_base, 1], acc[mi, n_base, 2], acc[mi, n_base, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, byte_sel, byte_sel,
    )
    acc[mi, n_base, 0] = r0
    acc[mi, n_base, 1] = r1
    acc[mi, n_base, 2] = r2
    acc[mi, n_base, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1], acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, byte_sel, byte_sel,
    )
    acc[mi, n_base + 1, 0] = r0
    acc[mi, n_base + 1, 1] = r1
    acc[mi, n_base + 1, 2] = r2
    acc[mi, n_base + 1, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1], acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, byte_sel, byte_sel,
    )
    acc[mi, n_base + 2, 0] = r0
    acc[mi, n_base + 2, 1] = r1
    acc[mi, n_base + 2, 2] = r2
    acc[mi, n_base + 2, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1], acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, byte_sel, byte_sel,
    )
    acc[mi, n_base + 3, 0] = r0
    acc[mi, n_base + 3, 1] = r1
    acc[mi, n_base + 3, 2] = r2
    acc[mi, n_base + 3, 3] = r3


@dsl_user_op
def _st_release_gpu_u32(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
    """GPU-scope release store of 32-bit flag (publishes preceding CTA global stores)."""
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
def _ld_acquire_gpu_u32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    """GPU-scope acquire load of 32-bit flag."""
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
def _stg128_f32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Coalesced 128-bit (v4.f32) global store for Stream-K partials."""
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
def _ldg128_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """Coalesced coherent 128-bit (v4.f32) global load for Stream-K partials."""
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
def _sk_store_partials(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    gF_base: cutlass.Uint64,
    bidx: cutlass.Int32,
    tidx: cutlass.Int32,
    NI: cutlass.Constexpr[int],
):
    """Write peer CTA's partial FP32 acc to partials[bidx] and release-signal flags[bidx] = 1."""
    slot_bytes = cutlass.Int64(4 * NI * 256 * 16)
    base = gP_base + cutlass.Uint64(cutlass.Int64(bidx) * slot_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
    for mi in cutlass.range_constexpr(4):
        for ni in cutlass.range_constexpr(NI):
            off = cutlass.Uint64((mi * NI + ni) * 4096)
            _stg128_f32(base + off, acc[mi, ni, 0], acc[mi, ni, 1], acc[mi, ni, 2], acc[mi, ni, 3])
    named_barrier_sync(1, 256)
    if tidx == cutlass.Int32(0):
        _st_release_gpu_u32(gF_base + cutlass.Uint64(cutlass.Int64(bidx) << cutlass.Int64(2)), cutlass.Uint32(1))


@cute.jit
def _sk_reduce_peers(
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
    NI: cutlass.Constexpr[int],
):
    """Owner CTA waits for strictly lower-bidx peers in ascending kp order and reduces partials deterministically."""
    slot_bytes = cutlass.Int64(4 * NI * 256 * 16)
    mi_end = min_i32(cutlass.Int32(4), grid_x + cutlass.Int32(4))
    peer_iter = iter_end
    peer_rank = rank + cutlass.Int32(1)
    while peer_iter < tile_iter_end:
        peer_bidx = (grid_x - cutlass.Int32(1)) - peer_rank
        if tidx == cutlass.Int32(0):
            f_addr = gF_base + cutlass.Uint64(cutlass.Int64(peer_bidx) << cutlass.Int64(2))
            ready = cutlass.Uint32(0)
            while ready == cutlass.Uint32(0):
                ready = _ld_acquire_gpu_u32(f_addr)
        named_barrier_sync(1, 256)
        base = gP_base + cutlass.Uint64(cutlass.Int64(peer_bidx) * slot_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
        mi_r = cutlass.Int32(0)
        while mi_r < mi_end:
            if mi_r == cutlass.Int32(0):
                for ni in cutlass.range_constexpr(NI):
                    p0, p1, p2, p3 = _ldg128_f32(base + cutlass.Uint64(ni * 4096))
                    acc[0, ni, 0], acc[0, ni, 1] = add_rn_f32x2(acc[0, ni, 0], acc[0, ni, 1], p0, p1)
                    acc[0, ni, 2], acc[0, ni, 3] = add_rn_f32x2(acc[0, ni, 2], acc[0, ni, 3], p2, p3)
            elif mi_r == cutlass.Int32(1):
                for ni in cutlass.range_constexpr(NI):
                    p0, p1, p2, p3 = _ldg128_f32(base + cutlass.Uint64((NI + ni) * 4096))
                    acc[1, ni, 0], acc[1, ni, 1] = add_rn_f32x2(acc[1, ni, 0], acc[1, ni, 1], p0, p1)
                    acc[1, ni, 2], acc[1, ni, 3] = add_rn_f32x2(acc[1, ni, 2], acc[1, ni, 3], p2, p3)
            elif mi_r == cutlass.Int32(2):
                for ni in cutlass.range_constexpr(NI):
                    p0, p1, p2, p3 = _ldg128_f32(base + cutlass.Uint64((2 * NI + ni) * 4096))
                    acc[2, ni, 0], acc[2, ni, 1] = add_rn_f32x2(acc[2, ni, 0], acc[2, ni, 1], p0, p1)
                    acc[2, ni, 2], acc[2, ni, 3] = add_rn_f32x2(acc[2, ni, 2], acc[2, ni, 3], p2, p3)
            else:
                for ni in cutlass.range_constexpr(NI):
                    p0, p1, p2, p3 = _ldg128_f32(base + cutlass.Uint64((3 * NI + ni) * 4096))
                    acc[3, ni, 0], acc[3, ni, 1] = add_rn_f32x2(acc[3, ni, 0], acc[3, ni, 1], p0, p1)
                    acc[3, ni, 2], acc[3, ni, 3] = add_rn_f32x2(acc[3, ni, 2], acc[3, ni, 3], p2, p3)
            mi_r = mi_r + cutlass.Int32(1)
        named_barrier_sync(1, 256)
        if tidx == cutlass.Int32(0):
            _st_release_gpu_u32(gF_base + cutlass.Uint64(cutlass.Int64(peer_bidx) << cutlass.Int64(2)), cutlass.Uint32(0))
        peer_len = base_iters
        if peer_rank < extra:
            peer_len = base_iters + cutlass.Int32(1)
        peer_iter = peer_iter + peer_len
        peer_rank = peer_rank + cutlass.Int32(1)


@cute.jit
def _sk_decode_cta_range(
    sk_tiles: cutlass.Int32,
    total_kp: cutlass.Int32,
    gdim: cutlass.Int32,
    rank: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
):
    """Decode CTA Stream-K slice (iter_start, iter_end, base_eff, extra_eff) from packed args.

    sk_p0 == 0: uniform split of [0, sk_tiles * total_kp) across gdim CTAs.
    sk_p0 > 0:  tile-boundary-aligned 2-region + tail partition (15-bit non-negative fields):
      nA = sk_p0 & 0x7FFF, cA = sk_p0 >> 15
      tA = sk_p1 & 0x7FFF, nB = sk_p1 >> 15
      cB = sk_p2 & 0x7FFF, tB = sk_p2 >> 15
      cR = sk_p3,          tR = sk_tiles - nA * tA - nB * tB
    Because every group starts and ends on an exact tile boundary, every split tile's peers
    lie strictly inside the owner's group and `_sk_reduce_peers` runs unmodified with
    `(base_eff = grp_base, extra_eff = grp_rank_start + grp_extra)`.
    """
    iter_start = cutlass.Int32(0)
    iter_end = cutlass.Int32(0)
    base_eff = cutlass.Int32(0)
    extra_eff = cutlass.Int32(0)
    if sk_tiles > cutlass.Int32(0):
        sk_iters = sk_tiles * total_kp
        if sk_p0 == cutlass.Int32(0):
            base_eff = sk_iters // gdim
            extra_eff = sk_iters - base_eff * gdim
            if rank < extra_eff:
                iter_start = rank * (base_eff + cutlass.Int32(1))
                iter_end = iter_start + base_eff + cutlass.Int32(1)
            else:
                iter_start = extra_eff * (base_eff + cutlass.Int32(1)) + (rank - extra_eff) * base_eff
                iter_end = iter_start + base_eff
        else:
            mask = cutlass.Int32(0x7FFF)
            nA = sk_p0 & mask
            cA = sk_p0 >> cutlass.Int32(15)
            tA = sk_p1 & mask
            nB = sk_p1 >> cutlass.Int32(15)
            cB = sk_p2 & mask
            tB = sk_p2 >> cutlass.Int32(15)
            cR = sk_p3

            c_a_tot = nA * cA
            c_ab_tot = c_a_tot + nB * cB
            c_act = c_ab_tot + cR
            if rank >= c_act:
                iter_start = sk_iters
                iter_end = sk_iters
            else:
                pos = cutlass.Int32(0)
                grp_rank_start = cutlass.Int32(0)
                grp_iter_start = cutlass.Int32(0)
                grp_w = cutlass.Int32(0)
                grp_c = cutlass.Int32(1)
                if rank < c_a_tot:
                    gid = rank // cA
                    pos = rank - gid * cA
                    grp_rank_start = gid * cA
                    grp_iter_start = gid * tA * total_kp
                    grp_w = tA * total_kp
                    grp_c = cA
                elif rank < c_ab_tot:
                    rB = rank - c_a_tot
                    gid = rB // cB
                    pos = rB - gid * cB
                    grp_rank_start = c_a_tot + gid * cB
                    grp_iter_start = (nA * tA + gid * tB) * total_kp
                    grp_w = tB * total_kp
                    grp_c = cB
                else:
                    pos = rank - c_ab_tot
                    grp_rank_start = c_ab_tot
                    tR = sk_tiles - nA * tA - nB * tB
                    grp_iter_start = (nA * tA + nB * tB) * total_kp
                    grp_w = tR * total_kp
                    grp_c = cR
                grp_base = grp_w // grp_c
                grp_extra = grp_w - grp_base * grp_c
                base_eff = grp_base
                extra_eff = grp_rank_start + grp_extra
                if pos < grp_extra:
                    iter_start = grp_iter_start + pos * (grp_base + cutlass.Int32(1))
                    iter_end = iter_start + grp_base + cutlass.Int32(1)
                else:
                    iter_start = (
                        grp_iter_start
                        + grp_extra * (grp_base + cutlass.Int32(1))
                        + (pos - grp_extra) * grp_base
                    )
                    iter_end = iter_start + grp_base
    return iter_start, iter_end, base_eff, extra_eff


@cute.jit
def _compute_stage_128x128_bk128_contig(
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
    """64 QMMA.SF.16832/warp over contiguous-M (64 rows/warp) Swizzle<3,4,3> 128x128 stage; early mbar_empty!"""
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

        _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa0, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(4096))

        _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa1, sfb0, sfb1, sfb2, sfb3, k32)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(6144))

        _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa2, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)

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
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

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

        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, 3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, 3)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(6144))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4 (8 QMMAs early!)
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, 3)
    _mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, 3)


# --- 1. dense_mxfp8_bf16_sm120: Persistent Hybrid Stream-K 128x128x128 2-stage (9-warp, 1D TMA scales) ---

@cute.jit
def _p1_prod_slice(
    tma_a, mA_tma, tma_b, mB_tma,
    sA0, sB0, sA1, sB1,
    gSA_base: cutlass.Uint64, gSB_base: cutlass.Uint64,
    gSA_step: cutlass.Uint64, gSB_step: cutlass.Uint64,
    sf_base: cutlass.Uint32,
    mbar_f0_ptr, mbar_f1_ptr,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m_pad: cutlass.Int32, N: cutlass.Int32,
    kp_lo: cutlass.Int32, kp_hi: cutlass.Int32,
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

    sa_rows = min_i32(cutlass.Int32(128), m_pad - m0)
    sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
    tx_bytes = cutlass.Uint32(33280) + sa_bytes
    gSA_p = gSA_base + cutlass.Uint64((cutlass.Int64(kp_lo) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2))
    gSB_p = gSB_base + cutlass.Uint64((cutlass.Int64(kp_lo) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2))

    kp = kp_lo
    while kp < kp_hi:
        if stage == cutlass.Int32(0):
            mbarrier_wait_u32(mbar_e0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_f0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_f0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_f0_ptr)
            cp_async_bulk_1d(sf_base, gSA_p, sa_bytes, mbar_f0)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p, cutlass.Uint32(512), mbar_f0)
        else:
            mbarrier_wait_u32(mbar_e1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_f1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA1, tma_bar_ptr=mbar_f1_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB1, tma_bar_ptr=mbar_f1_ptr)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(1024), gSA_p, sa_bytes, mbar_f1)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(1536), gSB_p, cutlass.Uint32(512), mbar_f1)
        gSA_p = gSA_p + gSA_step
        gSB_p = gSB_p + gSB_step
        stage = stage ^ cutlass.Int32(1)
        if stage == cutlass.Int32(0):
            empty_parity = empty_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(1)
    return stage, empty_parity


@cute.kernel
def _dense_mxfp8_bf16_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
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
    total_kp = K >> cutlass.Int32(7)
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    rank = (gdim - cutlass.Int32(1)) - bidx
    iter_start, iter_end, base_iters, extra = _sk_decode_cta_range(
        sk_tiles, total_kp, gdim, rank, sk_p0, sk_p1, sk_p2, sk_p3,
    )

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))
            stage = cutlass.Int32(0)
            empty_parity = cutlass.Int32(1)
            tile_id = bidx
            cur = iter_start
            while (tile_id < dp_tiles) or (cur < iter_end):
                work_tile = tile_id
                kp_lo = cutlass.Int32(0)
                kp_hi = total_kp
                if tile_id < dp_tiles:
                    tile_id = tile_id + gdim
                else:
                    sk_idx = cur // total_kp
                    kp_lo = cur - sk_idx * total_kp
                    kp_hi = kp_lo + (iter_end - cur)
                    if kp_hi > total_kp:
                        kp_hi = total_kp
                    work_tile = dp_tiles + sk_idx
                    cur = cur + (kp_hi - kp_lo)
                tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
                stage, empty_parity = _p1_prod_slice(
                    tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1,
                    gSA_base, gSB_base, gSA_step, gSB_step, sf_base,
                    mbar_f0_ptr, mbar_f1_ptr, mbar_f0, mbar_f1, mbar_e0, mbar_e1,
                    tm, tn, m_pad, N, kp_lo, kp_hi, stage, empty_parity,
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
            kp_lo = cutlass.Int32(0)
            kp_hi = total_kp
            if tile_id < dp_tiles:
                tile_id = tile_id + gdim
            else:
                is_dp = cutlass.Int32(0)
                sk_idx = cur // total_kp
                kp_lo = cur - sk_idx * total_kp
                kp_hi = kp_lo + (iter_end - cur)
                if kp_hi > total_kp:
                    kp_hi = total_kp
                work_tile = dp_tiles + sk_idx
                cur = cur + (kp_hi - kp_lo)

            tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
            acc.fill(0.0)
            kp = kp_lo
            while kp < kp_hi:
                st_b = smem_base + cutlass.Uint32(stage << cutlass.Int32(15))
                sf_s = sf_base + cutlass.Uint32(stage << cutlass.Int32(10))
                mf = mbar_f0 + cutlass.Uint32(stage << cutlass.Int32(3))
                me = mbar_e0 + cutlass.Uint32(stage << cutlass.Int32(3))
                mbarrier_wait_u32(mf, full_parity)
                sfa_p = sf_s + sf_a_off
                sfb_p = sf_s + sf_b_off
                sfa0 = lds32(sfa_p)
                sfa1 = lds32(sfa_p + cutlass.Uint32(64))
                sfa2 = lds32(sfa_p + cutlass.Uint32(128))
                sfa3 = lds32(sfa_p + cutlass.Uint32(192))
                sfb0 = lds32(sfb_p)
                sfb1 = lds32(sfb_p + cutlass.Uint32(32))
                sfb2 = lds32(sfb_p + cutlass.Uint32(64))
                sfb3 = lds32(sfb_p + cutlass.Uint32(96))
                _compute_stage_128x128_bk128_contig(
                    st_b, ldA_off0, ldB_off0,
                    sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
                    me, acc,
                )
                stage = stage ^ cutlass.Int32(1)
                if stage == cutlass.Int32(0):
                    full_parity = full_parity ^ cutlass.Int32(1)
                kp = kp + cutlass.Int32(1)

            if (is_dp == cutlass.Int32(0)) and (kp_lo > cutlass.Int32(0)):
                _sk_store_partials(acc, gP_base, gF_base, bidx, tidx, 4)
            else:
                if (is_dp == cutlass.Int32(0)) and (kp_hi < total_kp):
                    _sk_reduce_peers(
                        acc, gP_base, gF_base, gdim, rank, iter_end,
                        (sk_idx + cutlass.Int32(1)) * total_kp, base_iters, extra, tidx, 4,
                    )
                _epilogue_reg_bf16_32cols_mi(
                    acc, 4, 0, bias_u16, res_u16, gD_base,
                    (tm << cutlass.Int32(7)) + m_w_base, (tn << cutlass.Int32(7)) + n_w_base,
                    M, N, has_bias, has_res, act_code, group, tid,
                )


@cute.jit
def dense_mxfp8_bf16_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    s_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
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
        _dense_mxfp8_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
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
    total_kp = K >> cutlass.Int32(7)
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    rank = (gdim - cutlass.Int32(1)) - bidx
    iter_start, iter_end, base_iters, extra = _sk_decode_cta_range(
        sk_tiles, total_kp, gdim, rank, sk_p0, sk_p1, sk_p2, sk_p3,
    )

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))
            stage = cutlass.Int32(0)
            empty_parity = cutlass.Int32(1)
            tile_id = bidx
            cur = iter_start
            while (tile_id < dp_tiles) or (cur < iter_end):
                work_tile = tile_id
                kp_lo = cutlass.Int32(0)
                kp_hi = total_kp
                if tile_id < dp_tiles:
                    tile_id = tile_id + gdim
                else:
                    sk_idx = cur // total_kp
                    kp_lo = cur - sk_idx * total_kp
                    kp_hi = kp_lo + (iter_end - cur)
                    if kp_hi > total_kp:
                        kp_hi = total_kp
                    work_tile = dp_tiles + sk_idx
                    cur = cur + (kp_hi - kp_lo)
                tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
                stage, empty_parity = _p1_prod_slice(
                    tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1,
                    gSA_base, gSB_base, gSA_step, gSB_step, sf_base,
                    mbar_f0_ptr, mbar_f1_ptr, mbar_f0, mbar_f1, mbar_e0, mbar_e1,
                    tm, tn, m_pad, N, kp_lo, kp_hi, stage, empty_parity,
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

        gQ_base = cutlass.Uint64(out_q_u8.iterator.toint())
        gSF_base = cutlass.Uint64(out_sf_i32.iterator.toint())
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
            kp_lo = cutlass.Int32(0)
            kp_hi = total_kp
            if tile_id < dp_tiles:
                tile_id = tile_id + gdim
            else:
                is_dp = cutlass.Int32(0)
                sk_idx = cur // total_kp
                kp_lo = cur - sk_idx * total_kp
                kp_hi = kp_lo + (iter_end - cur)
                if kp_hi > total_kp:
                    kp_hi = total_kp
                work_tile = dp_tiles + sk_idx
                cur = cur + (kp_hi - kp_lo)

            tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
            acc.fill(0.0)
            kp = kp_lo
            while kp < kp_hi:
                st_b = smem_base + cutlass.Uint32(stage << cutlass.Int32(15))
                sf_s = sf_base + cutlass.Uint32(stage << cutlass.Int32(10))
                mf = mbar_f0 + cutlass.Uint32(stage << cutlass.Int32(3))
                me = mbar_e0 + cutlass.Uint32(stage << cutlass.Int32(3))
                mbarrier_wait_u32(mf, full_parity)
                sfa_p = sf_s + sf_a_off
                sfb_p = sf_s + sf_b_off
                sfa0 = lds32(sfa_p)
                sfa1 = lds32(sfa_p + cutlass.Uint32(64))
                sfa2 = lds32(sfa_p + cutlass.Uint32(128))
                sfa3 = lds32(sfa_p + cutlass.Uint32(192))
                sfb0 = lds32(sfb_p)
                sfb1 = lds32(sfb_p + cutlass.Uint32(32))
                sfb2 = lds32(sfb_p + cutlass.Uint32(64))
                sfb3 = lds32(sfb_p + cutlass.Uint32(96))
                _compute_stage_128x128_bk128_contig(
                    st_b, ldA_off0, ldB_off0,
                    sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
                    me, acc,
                )
                stage = stage ^ cutlass.Int32(1)
                if stage == cutlass.Int32(0):
                    full_parity = full_parity ^ cutlass.Int32(1)
                kp = kp + cutlass.Int32(1)

            if (is_dp == cutlass.Int32(0)) and (kp_lo > cutlass.Int32(0)):
                _sk_store_partials(acc, gP_base, gF_base, bidx, tidx, 4)
            else:
                if (is_dp == cutlass.Int32(0)) and (kp_hi < total_kp):
                    _sk_reduce_peers(
                        acc, gP_base, gF_base, gdim, rank, iter_end,
                        (sk_idx + cutlass.Int32(1)) * total_kp, base_iters, extra, tidx, 4,
                    )
                _epilogue_reg_quant_32cols_mi(
                    acc, 4, bias_u16, gQ_base, gSF_base,
                    (tm << cutlass.Int32(7)) + m_w_base, (tn << cutlass.Int32(7)) + n_w_base,
                    M, N, m_pad, has_bias, act_code, group, tid,
                )


@cute.jit
def dense_mxfp8_quant_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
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
        _dense_mxfp8_quant_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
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
        _dense_mxfp8_quant_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
