"""SM120 Dense MXFP4 staged WS-TMA producers/consumers and 64-col epilogues."""
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import (
    apply_dense_epilogue_pair,
    bf16_u16_to_f32,
    cp_async_bulk_1d,
    gather_scale_word_16lanes,
    l2_evict_first_policy,
    l2_evict_last_policy,
    ldmatrix_x4,
    lds128,
    lds32,
    lds64,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_arrive_u32,
    mbarrier_wait_u32,
    min_i32,
    named_barrier_sync,
    quantize_8f32_to_fp8x8,
    stg128_u32,
    stg64_u32,
    sts32,
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2, fp4_ldsm_constants as _fp4_ldsm_constants, mma_m16n8k32_mxf8_mxf4_f32, unpack_ldsm_fp4_n8k32
from kernels.common.quant_math import u32_as_float, unpack_bf16x2_to_f32_pair
from kernels.common.sync import fence_proxy_async_cta

_THREADS = 256
_THREADS_WS9 = 288   # 8 math warps + 1 TMA warp (BM=128, BN=128 or BN=64)
_THREADS_WS5 = 160   # 4 math warps + 1 TMA warp (BM=64/32, BN=64)

@dsl_user_op
def _sts64_f32(smem_addr: cutlass.Uint32, v0: cutlass.Float32, v1: cutlass.Float32, *, loc=None, ip=None):
    """Store 2 float32 (v2.f32) to 8-byte aligned 32-bit shared memory address."""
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


def _make_dense_staged_layout(rows: int, cols: int, stages: int):
    sw_b = 3 if cols == 128 else (2 if cols == 64 else 1)
    sw = cute.make_swizzle(sw_b, 4, 3)
    s_atom = cute.make_composed_layout(sw, 0, cute.make_layout((rows, cols), stride=(cols, 1)))
    s_staged = cute.make_composed_layout(
        sw, 0, cute.make_layout((rows, cols, stages), stride=(cols, 1, rows * cols))
    )
    return s_atom, s_staged


@cute.jit
def _zero_sf_smem(sf_base: cutlass.Uint32, total_bytes: cutlass.Constexpr[int], tidx: cutlass.Int32, bdim: cutlass.Constexpr[int]):
    """Zero-init scale-factor SMEM once at CTA start so partial-M/N tail rows are always initialized (initcheck-clean)."""
    z = tidx
    n_words = total_bytes >> 2
    while z < cutlass.Int32(n_words):
        sts32(sf_base + cutlass.Uint32(z << cutlass.Int32(2)), cutlass.Uint32(0))
        z = z + cutlass.Int32(bdim)


@cute.jit
def _load_b4_n32k32(
    sB_stage: cutlass.Uint32,
    ldB_k: cutlass.Uint32,
    b_half_step: cutlass.Constexpr[int],
    src_lo: cutlass.Int32,
    src_hi: cutlass.Int32,
    sel_pmt: cutlass.Uint32,
):
    """Load 4 n8k32 B fragments (32 N-cols x 32 K): 1x ldmatrix_x4 + unpack for MXFP4, 2x ldmatrix_x4 for MXFP8."""
    w0, w1, w2, w3 = ldmatrix_x4(sB_stage + ldB_k)
    b0_0, b0_1 = unpack_ldsm_fp4_n8k32(w0, src_lo, src_hi, sel_pmt)
    b1_0, b1_1 = unpack_ldsm_fp4_n8k32(w1, src_lo, src_hi, sel_pmt)
    b2_0, b2_1 = unpack_ldsm_fp4_n8k32(w2, src_lo, src_hi, sel_pmt)
    b3_0, b3_1 = unpack_ldsm_fp4_n8k32(w3, src_lo, src_hi, sel_pmt)
    return b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1


@cute.jit
def _mma_row4_128(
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
    byte_sel: int,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[mi, 0, 0], acc[mi, 0, 1], acc[mi, 0, 2], acc[mi, 0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, byte_sel, byte_sel,
    )
    acc[mi, 0, 0] = r0; acc[mi, 0, 1] = r1; acc[mi, 0, 2] = r2; acc[mi, 0, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[mi, 1, 0], acc[mi, 1, 1], acc[mi, 1, 2], acc[mi, 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, byte_sel, byte_sel,
    )
    acc[mi, 1, 0] = r0; acc[mi, 1, 1] = r1; acc[mi, 1, 2] = r2; acc[mi, 1, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[mi, 2, 0], acc[mi, 2, 1], acc[mi, 2, 2], acc[mi, 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, byte_sel, byte_sel,
    )
    acc[mi, 2, 0] = r0; acc[mi, 2, 1] = r1; acc[mi, 2, 2] = r2; acc[mi, 2, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[mi, 3, 0], acc[mi, 3, 1], acc[mi, 3, 2], acc[mi, 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, byte_sel, byte_sel,
    )
    acc[mi, 3, 0] = r0; acc[mi, 3, 1] = r1; acc[mi, 3, 2] = r2; acc[mi, 3, 3] = r3


@cute.jit
def _mma_row4_1d(
    acc: cute.Tensor,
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
    """4-wide ni=0..3 MMA helper for single-M-tile warps (BM=32 -> 16 rows/warp)."""
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, byte_sel, byte_sel,
    )
    acc[0, 0] = r0; acc[0, 1] = r1; acc[0, 2] = r2; acc[0, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, byte_sel, byte_sel,
    )
    acc[1, 0] = r0; acc[1, 1] = r1; acc[1, 2] = r2; acc[1, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[2, 0], acc[2, 1], acc[2, 2], acc[2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, byte_sel, byte_sel,
    )
    acc[2, 0] = r0; acc[2, 1] = r1; acc[2, 2] = r2; acc[2, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
        acc[3, 0], acc[3, 1], acc[3, 2], acc[3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, byte_sel, byte_sel,
    )
    acc[3, 0] = r0; acc[3, 1] = r1; acc[3, 2] = r2; acc[3, 3] = r3


@cute.jit
def _mxfp8_compute_stage_128x128_bk128(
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
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
    src_lo: cutlass.Int32,
    src_hi: cutlass.Int32,
    sel_pmt: cutlass.Uint32,
):
    """Compute one BK=128 stage (64 QMMA.SF.16832/warp); 1x LDSM/k32 on B for MXFP4."""
    b_step = 16
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1 = _load_b4_n32k32(
        sB_stage, ldB_off0, 2048, src_lo, src_hi, sel_pmt,
    )

    for k32 in cutlass.range_constexpr(3):
        if cutlass.const_expr(k32 == 0):
            ldA_k = ldA_off0
        else:
            ldA_k = ldA_off0 ^ cutlass.Uint32(k32 * 32)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * b_step)

        _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa0, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_k + cutlass.Uint32(8192))

        _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa1, sfb0, sfb1, sfb2, sfb3, k32)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_k + cutlass.Uint32(10240))
        nw0, nw1, nw2, nw3 = ldmatrix_x4(sB_stage + ldB_nxt)

        _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa2, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[3, 0, 0], acc[3, 0, 1], acc[3, 0, 2], acc[3, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa3, sfb0, k32, k32,
        )
        acc[3, 0, 0] = r0; acc[3, 0, 1] = r1; acc[3, 0, 2] = r2; acc[3, 0, 3] = r3
        b0_0, b0_1 = unpack_ldsm_fp4_n8k32(nw0, src_lo, src_hi, sel_pmt)
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[3, 1, 0], acc[3, 1, 1], acc[3, 1, 2], acc[3, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa3, sfb1, k32, k32,
        )
        acc[3, 1, 0] = r0; acc[3, 1, 1] = r1; acc[3, 1, 2] = r2; acc[3, 1, 3] = r3
        b1_0, b1_1 = unpack_ldsm_fp4_n8k32(nw1, src_lo, src_hi, sel_pmt)
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[3, 2, 0], acc[3, 2, 1], acc[3, 2, 2], acc[3, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa3, sfb2, k32, k32,
        )
        acc[3, 2, 0] = r0; acc[3, 2, 1] = r1; acc[3, 2, 2] = r2; acc[3, 2, 3] = r3
        b2_0, b2_1 = unpack_ldsm_fp4_n8k32(nw2, src_lo, src_hi, sel_pmt)
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[3, 3, 0], acc[3, 3, 1], acc[3, 3, 2], acc[3, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa3, sfb3, k32, k32,
        )
        acc[3, 3, 0] = r0; acc[3, 3, 1] = r1; acc[3, 3, 2] = r2; acc[3, 3, 3] = r3
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_nxt + cutlass.Uint32(2048))
        b3_0, b3_1 = unpack_ldsm_fp4_n8k32(nw3, src_lo, src_hi, sel_pmt)

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, 3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_3 + cutlass.Uint32(8192))

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, 3)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_3 + cutlass.Uint32(10240))

    _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, 3)

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, 3)


@cute.jit
def _mxfp8_ws_tma_producer_128x128_staged(
    tma_a,
    mA_tma: cute.Tensor,
    tma_b,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    sA: cute.Tensor,
    sB: cute.Tensor,
    sf_base: cutlass.Uint32,
    s_mbar: cute.Tensor,
    mbar_f0: cutlass.Uint32,
    mbar_e0: cutlass.Uint32,
    tm: cutlass.Int32,
    tn: cutlass.Int32,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    total_kp: cutlass.Int32,
    lane: cutlass.Int32,
    STAGES: cutlass.Constexpr[int],
):
    """Warp 8 (lane 0) STAGES-stage 2D TMA A/B + 1D bulk TMA scale producer for BM=BN=BK=128."""
    if lane == cutlass.Int32(0):
        b_cols = 64
        sb_tile_bytes = 8192
        gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (128, b_cols), (tn, None))

        sa_rows = min_i32(cutlass.Int32(128), m_pad - m0)
        sb_rows = min_i32(cutlass.Int32(128), N - n0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(sb_rows << cutlass.Int32(2))
        tx_bytes = cutlass.Uint32(16384 + sb_tile_bytes) + sa_bytes + sb_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(STAGES - 1) < total_kp:
            for st in cutlass.range_constexpr(STAGES):
                kp_s = kp + cutlass.Int32(st)
                mf = mbar_f0 + cutlass.Uint32(st * 8)
                me = mbar_e0 + cutlass.Uint32(st * 8)
                mbarrier_wait_u32(me, empty_parity)
                mbarrier_arrive_expect_tx_u32(mf, tx_bytes)
                sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
                sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), sA_st, cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), sB_st, cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, kp_s)], tAsA, tma_bar_ptr=s_mbar.iterator + st)
                cute.copy(tma_b, tBgB[(None, kp_s)], tBsB, tma_bar_ptr=s_mbar.iterator + st)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 1024), gSA_p, sa_bytes, mf)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 1024 + 512), gSB_p, sb_bytes, mf)
                gSA_p = gSA_p + gSA_step
                gSB_p = gSB_p + gSB_step
            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(STAGES)

        for st in cutlass.range_constexpr(STAGES - 1):
            if kp < total_kp:
                mf = mbar_f0 + cutlass.Uint32(st * 8)
                me = mbar_e0 + cutlass.Uint32(st * 8)
                mbarrier_wait_u32(me, empty_parity)
                mbarrier_arrive_expect_tx_u32(mf, tx_bytes)
                sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
                sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), sA_st, cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), sB_st, cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, kp)], tAsA, tma_bar_ptr=s_mbar.iterator + st)
                cute.copy(tma_b, tBgB[(None, kp)], tBsB, tma_bar_ptr=s_mbar.iterator + st)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 1024), gSA_p, sa_bytes, mf)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 1024 + 512), gSB_p, sb_bytes, mf)
                gSA_p = gSA_p + gSA_step
                gSB_p = gSB_p + gSB_step
                kp = kp + cutlass.Int32(1)


@cute.jit
def _mxfp8_ws_tma_consumer_128x128_staged(
    sA_base: cutlass.Uint32,
    sB_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_f0: cutlass.Uint32,
    mbar_e0: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
    STAGES: cutlass.Constexpr[int],
):
    """Warps 0..7 (2x4 layout) STAGES-stage consumer mainloop with 1D bulk TMA scales in SMEM."""
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)

    acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

    a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + lane
    b_c0 = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    ldB_off0 = cutlass.Uint32((b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    src_lo, src_hi, sel_pmt = _fp4_ldsm_constants(lane)
    sb_stage = 8192

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(STAGES - 1) < total_kp:
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_wait_u32(mbar_f0 + cutlass.Uint32(st * 8), full_parity)
            sf_a = sf_base + cutlass.Uint32(st * 1024) + sf_a_off
            sf_b = sf_base + cutlass.Uint32(st * 1024) + sf_b_off
            sfa0 = lds32(sf_a)
            sfa1 = lds32(sf_a + cutlass.Uint32(64))
            sfa2 = lds32(sf_a + cutlass.Uint32(256))
            sfa3 = lds32(sf_a + cutlass.Uint32(320))
            sfb0 = lds32(sf_b)
            sfb1 = lds32(sf_b + cutlass.Uint32(32))
            sfb2 = lds32(sf_b + cutlass.Uint32(64))
            sfb3 = lds32(sf_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_128x128_bk128(
                sA_base + cutlass.Uint32(st * 16384),
                sB_base + cutlass.Uint32(st * sb_stage),
                ldA_off0, ldB_off0,
                sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
                mbar_e0 + cutlass.Uint32(st * 8), acc,
                src_lo, src_hi, sel_pmt,
            )
        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(STAGES)

    for st in cutlass.range_constexpr(STAGES - 1):
        if kp < total_kp:
            mbarrier_wait_u32(mbar_f0 + cutlass.Uint32(st * 8), full_parity)
            sf_a = sf_base + cutlass.Uint32(st * 1024) + sf_a_off
            sf_b = sf_base + cutlass.Uint32(st * 1024) + sf_b_off
            sfa0 = lds32(sf_a)
            sfa1 = lds32(sf_a + cutlass.Uint32(64))
            sfa2 = lds32(sf_a + cutlass.Uint32(256))
            sfa3 = lds32(sf_a + cutlass.Uint32(320))
            sfb0 = lds32(sf_b)
            sfb1 = lds32(sf_b + cutlass.Uint32(32))
            sfb2 = lds32(sf_b + cutlass.Uint32(64))
            sfb3 = lds32(sf_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_128x128_bk128(
                sA_base + cutlass.Uint32(st * 16384),
                sB_base + cutlass.Uint32(st * sb_stage),
                ldA_off0, ldB_off0,
                sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
                mbar_e0 + cutlass.Uint32(st * 8), acc,
                src_lo, src_hi, sel_pmt,
            )
            kp = kp + cutlass.Int32(1)

    return acc


@cute.jit
def _stage_acc_f32_to_smem_128x128(
    acc: cute.Tensor,
    smem_base: cutlass.Uint32,
):
    """Stage full 128x128 FP32 tile into aliased 64 KiB SMEM (256 math threads only)."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)
    group = lane >> cutlass.Int32(2)
    tid = lane & cutlass.Int32(3)
    in_c4_0 = (tid & cutlass.Int32(1)) << cutlass.Int32(1)
    c4_tid = tid >> cutlass.Int32(1)

    named_barrier_sync(1, 256)
    for mi in cutlass.range_constexpr(4):
        m_off = (mi // 2) * 64 + (mi % 2) * 16
        rA = (warp_m << cutlass.Int32(5)) + cutlass.Int32(m_off) + group
        rB = rA + cutlass.Int32(8)
        for ni in cutlass.range_constexpr(4):
            c4 = (warp_n << cutlass.Int32(3)) + cutlass.Int32(ni * 2) + c4_tid
            c4_sw = c4 ^ group
            off_in = (c4_sw << cutlass.Int32(4)) + (in_c4_0 << cutlass.Int32(2))
            _sts64_f32(smem_base + cutlass.Uint32((rA << cutlass.Int32(9)) + off_in), acc[mi, ni, 0], acc[mi, ni, 1])
            _sts64_f32(smem_base + cutlass.Uint32((rB << cutlass.Int32(9)) + off_in), acc[mi, ni, 2], acc[mi, ni, 3])
    named_barrier_sync(1, 256)


@cute.jit
def _drain_quant_128x128(
    smem_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
):
    """Apply epilogue + RN_bf16 + Activation Contract v1 1x32 quantization on 128x128 tile."""
    tidx, _, _ = cute.arch.thread_idx()
    gQ_base = cutlass.Uint64(out_q_u8.iterator.toint())
    lane = tidx & cutlass.Int32(31)
    r_base = tidx >> cutlass.Int32(4)
    q = tidx & cutlass.Int32(15)
    c4_lo = (q << cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
    c4_hi = ((q << cutlass.Int32(1)) + cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
    col0 = n0 + (q << cutlass.Int32(3))
    kp_out_base = cutlass.Int64(n0 >> cutlass.Int32(7)) * cutlass.Int64(m_pad)
    has_epi = has_bias | act_code

    p_end = cutlass.Int32(8)
    rem_pad = m_pad - m0
    if rem_pad < cutlass.Int32(128):
        p_end = (rem_pad + cutlass.Int32(15)) >> cutlass.Int32(4)

    p = cutlass.Int32(0)
    while p < p_end:
        r_tile = r_base + (p << cutlass.Int32(4))
        m = m0 + r_tile
        f0 = cutlass.Float32(0.0)
        f1 = cutlass.Float32(0.0)
        f2 = cutlass.Float32(0.0)
        f3 = cutlass.Float32(0.0)
        f4 = cutlass.Float32(0.0)
        f5 = cutlass.Float32(0.0)
        f6 = cutlass.Float32(0.0)
        f7 = cutlass.Float32(0.0)
        if m < M:
            addr_lo = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(9)) + (c4_lo << cutlass.Int32(4)))
            addr_hi = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(9)) + (c4_hi << cutlass.Int32(4)))
            if has_epi != cutlass.Int32(0):
                j = cutlass.Int32(0)
                while j < cutlass.Int32(4):
                    pair_addr = addr_lo + cutlass.Uint32(j << cutlass.Int32(3))
                    if j >= cutlass.Int32(2):
                        pair_addr = addr_hi + cutlass.Uint32((j - cutlass.Int32(2)) << cutlass.Int32(3))
                    u_a, u_b = lds64(pair_addr)
                    b0 = cutlass.Float32(0.0)
                    b1 = cutlass.Float32(0.0)
                    if has_bias != cutlass.Int32(0):
                        c_off = col0 + (j << cutlass.Int32(1))
                        b0 = bf16_u16_to_f32(bias_u16[c_off])
                        b1 = bf16_u16_to_f32(bias_u16[c_off + cutlass.Int32(1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        u32_as_float(u_a), u32_as_float(u_b),
                        has_bias, b0, b1,
                        cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                        act_code,
                    )
                    r0, r1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(v0, v1))
                    _sts64_f32(pair_addr, r0, r1)
                    j = j + cutlass.Int32(1)
                u0, u1, u2, u3 = lds128(addr_lo)
                u4, u5, u6, u7 = lds128(addr_hi)
                f0 = u32_as_float(u0)
                f1 = u32_as_float(u1)
                f2 = u32_as_float(u2)
                f3 = u32_as_float(u3)
                f4 = u32_as_float(u4)
                f5 = u32_as_float(u5)
                f6 = u32_as_float(u6)
                f7 = u32_as_float(u7)
            else:
                u0, u1, u2, u3 = lds128(addr_lo)
                u4, u5, u6, u7 = lds128(addr_hi)
                f0, f1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(u32_as_float(u0), u32_as_float(u1)))
                f2, f3 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(u32_as_float(u2), u32_as_float(u3)))
                f4, f5 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(u32_as_float(u4), u32_as_float(u5)))
                f6, f7 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(u32_as_float(u6), u32_as_float(u7)))
        c0, c1, byte_v = quantize_8f32_to_fp8x8(f0, f1, f2, f3, f4, f5, f6, f7)
        if m < M:
            dst_q = gQ_base + cutlass.Uint64(cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(col0))
            stg64_u32(dst_q, c0, c1)
        word = gather_scale_word_16lanes(byte_v)
        if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
            if m < m_pad:
                sf_val = cutlass.Int32(0)
                if m < M:
                    sf_val = cutlass.Int32(word)
                out_sf_i32[kp_out_base + cutlass.Int64(m)] = sf_val
        p = p + cutlass.Int32(1)


@cute.jit
def _mxfp8_ws_tma_producer_64x64_fp4_bk128(
    tma_a,
    mA_tma: cute.Tensor,
    tma_b,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    sA: cute.Tensor,
    sB: cute.Tensor,
    sf_base: cutlass.Uint32,
    s_mbar: cute.Tensor,
    mbar_f0: cutlass.Uint32,
    mbar_e0: cutlass.Uint32,
    tm: cutlass.Int32,
    tn: cutlass.Int32,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    tiles_m: cutlass.Int32,
    kp_start: cutlass.Int32,
    kp_end: cutlass.Int32,
    lane: cutlass.Int32,
    STAGES: cutlass.Constexpr[int],
):
    """Warp 4 (lane 0) STAGES-stage 2D TMA A(64x128)/B(64x64) + 1D bulk TMA scale producer for MXFP4 BK=128."""
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (64, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (64, 64), (tn, None))

        sa_rows = min_i32(cutlass.Int32(64), m_pad - m0)
        sb_rows = min_i32(cutlass.Int32(64), N - n0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(sb_rows << cutlass.Int32(2))
        tx_bytes = cutlass.Uint32(8192 + 4096) + sa_bytes + sb_bytes

        cp_a = l2_evict_last_policy()
        cp_b_ef = l2_evict_first_policy()
        use_ef_b = cutlass.Int32(0)
        if tiles_m <= cutlass.Int32(1):
            use_ef_b = cutlass.Int32(1)

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp_start) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2)
        )
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2)
        )
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        empty_parity = cutlass.Int32(1)
        kp = kp_start
        while kp + cutlass.Int32(STAGES - 1) < kp_end:
            for st in cutlass.range_constexpr(STAGES):
                kp_s = kp + cutlass.Int32(st)
                mf = mbar_f0 + cutlass.Uint32(st * 8)
                me = mbar_e0 + cutlass.Uint32(st * 8)
                mbarrier_wait_u32(me, empty_parity)
                mbarrier_arrive_expect_tx_u32(mf, tx_bytes)
                sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
                sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), sA_st, cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), sB_st, cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, kp_s)], tAsA, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_a)
                if use_ef_b != cutlass.Int32(0):
                    cute.copy(tma_b, tBgB[(None, kp_s)], tBsB, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_b_ef)
                else:
                    cute.copy(tma_b, tBgB[(None, kp_s)], tBsB, tma_bar_ptr=s_mbar.iterator + st)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 512), gSA_p, sa_bytes, mf)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 512 + 256), gSB_p, sb_bytes, mf)
                gSA_p = gSA_p + gSA_step
                gSB_p = gSB_p + gSB_step
            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(STAGES)

        for st in cutlass.range_constexpr(STAGES - 1):
            if kp < kp_end:
                mf = mbar_f0 + cutlass.Uint32(st * 8)
                me = mbar_e0 + cutlass.Uint32(st * 8)
                mbarrier_wait_u32(me, empty_parity)
                mbarrier_arrive_expect_tx_u32(mf, tx_bytes)
                sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
                sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), sA_st, cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), sB_st, cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, kp)], tAsA, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_a)
                if use_ef_b != cutlass.Int32(0):
                    cute.copy(tma_b, tBgB[(None, kp)], tBsB, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_b_ef)
                else:
                    cute.copy(tma_b, tBgB[(None, kp)], tBsB, tma_bar_ptr=s_mbar.iterator + st)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 512), gSA_p, sa_bytes, mf)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 512 + 256), gSB_p, sb_bytes, mf)
                gSA_p = gSA_p + gSA_step
                gSB_p = gSB_p + gSB_step
                kp = kp + cutlass.Int32(1)


@cute.jit
def _mxfp8_ws_tma_consumer_64x64_fp4_bk128(
    sA_base: cutlass.Uint32,
    sB_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_f0: cutlass.Uint32,
    mbar_e0: cutlass.Uint32,
    kp_start: cutlass.Int32,
    kp_end: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
    STAGES: cutlass.Constexpr[int],
):
    """Warps 0..3 (2x2 layout, 32x32/warp) STAGES-stage MXFP4 BK=128 consumer (full 64B TMA bursts)."""
    warp_m = warp_id >> cutlass.Int32(1)
    warp_n = warp_id & cutlass.Int32(1)

    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(256 + (lb_row << cutlass.Int32(2)))

    a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + lane
    b_c0 = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    ldB_off0 = cutlass.Uint32((b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    src_lo, src_hi, sel_pmt = _fp4_ldsm_constants(lane)

    full_parity = cutlass.Int32(0)
    kp = kp_start
    while kp + cutlass.Int32(STAGES - 1) < kp_end:
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_wait_u32(mbar_f0 + cutlass.Uint32(st * 8), full_parity)
            sf_a = sf_base + cutlass.Uint32(st * 512) + sf_a_off
            sf_b = sf_base + cutlass.Uint32(st * 512) + sf_b_off
            sfa0 = lds32(sf_a)
            sfa1 = lds32(sf_a + cutlass.Uint32(64))
            sfb0 = lds32(sf_b)
            sfb1 = lds32(sf_b + cutlass.Uint32(32))
            sfb2 = lds32(sf_b + cutlass.Uint32(64))
            sfb3 = lds32(sf_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_128x64_bk128(
                sA_base + cutlass.Uint32(st * 8192),
                sB_base + cutlass.Uint32(st * 4096),
                ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3,
                mbar_e0 + cutlass.Uint32(st * 8), acc, src_lo, src_hi, sel_pmt,
            )
        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(STAGES)

    for st in cutlass.range_constexpr(STAGES - 1):
        if kp < kp_end:
            mbarrier_wait_u32(mbar_f0 + cutlass.Uint32(st * 8), full_parity)
            sf_a = sf_base + cutlass.Uint32(st * 512) + sf_a_off
            sf_b = sf_base + cutlass.Uint32(st * 512) + sf_b_off
            sfa0 = lds32(sf_a)
            sfa1 = lds32(sf_a + cutlass.Uint32(64))
            sfb0 = lds32(sf_b)
            sfb1 = lds32(sf_b + cutlass.Uint32(32))
            sfb2 = lds32(sf_b + cutlass.Uint32(64))
            sfb3 = lds32(sf_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_128x64_bk128(
                sA_base + cutlass.Uint32(st * 8192),
                sB_base + cutlass.Uint32(st * 4096),
                ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3,
                mbar_e0 + cutlass.Uint32(st * 8), acc, src_lo, src_hi, sel_pmt,
            )
            kp = kp + cutlass.Int32(1)

    return acc


@cute.jit
def _epilogue_bf16_64x64(
    acc: cute.Tensor,
    smem_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
):
    """BF16 epilogue for 64x64 (128 math threads, fast 8 KiB BF16 identity + exact 16 KiB FP32 epilogue)."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(1)
    warp_n = warp_id & cutlass.Int32(1)
    group = lane >> cutlass.Int32(2)
    tid = lane & cutlass.Int32(3)
    gD_base = cutlass.Uint64(D_u16.iterator.toint())
    r_base = tidx >> cutlass.Int32(3)   # 0..15
    q = tidx & cutlass.Int32(7)         # 0..7 (8 bf16/thread -> 64 cols!)
    col0 = n0 + (q << cutlass.Int32(3))
    has_epi = has_bias | has_res | act_code

    p_end = cutlass.Int32(4)
    rem_rows = M - m0
    if rem_rows < cutlass.Int32(64):
        p_end = (rem_rows + cutlass.Int32(15)) >> cutlass.Int32(4)

    if has_epi == cutlass.Int32(0):
        named_barrier_sync(1, 128)
        for mi in cutlass.range_constexpr(2):
            rA = (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            for ni in cutlass.range_constexpr(4):
                c8 = (warp_n << cutlass.Int32(2)) + cutlass.Int32(ni)
                c8_sw = c8 ^ group
                off_in = (c8_sw << cutlass.Int32(4)) + (tid << cutlass.Int32(2))
                sts32(smem_base + cutlass.Uint32((rA << cutlass.Int32(7)) + off_in), f32x2_to_bf16x2(acc[mi, ni, 0], acc[mi, ni, 1]))
                sts32(smem_base + cutlass.Uint32((rB << cutlass.Int32(7)) + off_in), f32x2_to_bf16x2(acc[mi, ni, 2], acc[mi, ni, 3]))
        named_barrier_sync(1, 128)

        c8_sw_r = q ^ (r_base & cutlass.Int32(7))
        p = cutlass.Int32(0)
        while p < p_end:
            r_tile = r_base + (p << cutlass.Int32(4))
            m = m0 + r_tile
            if (m < M) and (col0 < N):
                addr = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(7)) + (c8_sw_r << cutlass.Int32(4)))
                p0, p1, p2, p3 = lds128(addr)
                row_off = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(col0)
                stg128_u32(gD_base + cutlass.Uint64(row_off << cutlass.Int64(1)), p0, p1, p2, p3)
            p = p + cutlass.Int32(1)
    else:
        in_c4_0 = (tid & cutlass.Int32(1)) << cutlass.Int32(1)
        c4_tid = tid >> cutlass.Int32(1)
        named_barrier_sync(1, 128)
        for mi in cutlass.range_constexpr(2):
            rA = (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            for ni in cutlass.range_constexpr(4):
                c4 = (warp_n << cutlass.Int32(3)) + cutlass.Int32(ni * 2) + c4_tid
                c4_sw = c4 ^ group
                off_in = (c4_sw << cutlass.Int32(4)) + (in_c4_0 << cutlass.Int32(2))
                _sts64_f32(smem_base + cutlass.Uint32((rA << cutlass.Int32(8)) + off_in), acc[mi, ni, 0], acc[mi, ni, 1])
                _sts64_f32(smem_base + cutlass.Uint32((rB << cutlass.Int32(8)) + off_in), acc[mi, ni, 2], acc[mi, ni, 3])
        named_barrier_sync(1, 128)

        c4_lo = (q << cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
        c4_hi = ((q << cutlass.Int32(1)) + cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
        p = cutlass.Int32(0)
        while p < p_end:
            r_tile = r_base + (p << cutlass.Int32(4))
            m = m0 + r_tile
            if (m < M) and (col0 < N):
                addr_lo = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(8)) + (c4_lo << cutlass.Int32(4)))
                addr_hi = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(8)) + (c4_hi << cutlass.Int32(4)))
                row_off = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(col0)
                j = cutlass.Int32(0)
                while j < cutlass.Int32(4):
                    pair_addr = addr_lo + cutlass.Uint32(j << cutlass.Int32(3))
                    if j >= cutlass.Int32(2):
                        pair_addr = addr_hi + cutlass.Uint32((j - cutlass.Int32(2)) << cutlass.Int32(3))
                    u_a, u_b = lds64(pair_addr)
                    b0 = cutlass.Float32(0.0)
                    b1 = cutlass.Float32(0.0)
                    if has_bias != cutlass.Int32(0):
                        c_off = col0 + (j << cutlass.Int32(1))
                        b0 = bf16_u16_to_f32(bias_u16[c_off])
                        b1 = bf16_u16_to_f32(bias_u16[c_off + cutlass.Int32(1)])
                    r0 = cutlass.Float32(0.0)
                    r1 = cutlass.Float32(0.0)
                    if has_res != cutlass.Int32(0):
                        r_idx = row_off + cutlass.Int64(j << cutlass.Int32(1))
                        r0 = bf16_u16_to_f32(res_u16[r_idx])
                        r1 = bf16_u16_to_f32(res_u16[r_idx + cutlass.Int64(1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        u32_as_float(u_a), u32_as_float(u_b),
                        has_bias, b0, b1,
                        has_res, r0, r1,
                        act_code,
                    )
                    _sts64_f32(pair_addr, v0, v1)
                    j = j + cutlass.Int32(1)
                u0, u1, u2, u3 = lds128(addr_lo)
                u4, u5, u6, u7 = lds128(addr_hi)
                p0 = f32x2_to_bf16x2(u32_as_float(u0), u32_as_float(u1))
                p1 = f32x2_to_bf16x2(u32_as_float(u2), u32_as_float(u3))
                p2 = f32x2_to_bf16x2(u32_as_float(u4), u32_as_float(u5))
                p3 = f32x2_to_bf16x2(u32_as_float(u6), u32_as_float(u7))
                stg128_u32(gD_base + cutlass.Uint64(row_off << cutlass.Int64(1)), p0, p1, p2, p3)
            p = p + cutlass.Int32(1)


@cute.jit
def _mxfp8_compute_stage_32x64_fp4_bk128(
    sA_stage: cutlass.Uint32,
    sB_stage: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
    src_lo: cutlass.Int32,
    src_hi: cutlass.Int32,
    sel_pmt: cutlass.Uint32,
):
    """Compute one BK=128 MXFP4 stage (16 QMMA.SF.16832/warp) with pipelined ldmatrix + FP4 unpack."""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
    b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1 = _load_b4_n32k32(
        sB_stage, ldB_off0, 2048, src_lo, src_hi, sel_pmt,
    )

    for k32 in cutlass.range_constexpr(3):
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 16)
        nw0, nw1, nw2, nw3 = ldmatrix_x4(sB_stage + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
            a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, k32, k32,
        )
        acc[0, 0] = r0; acc[0, 1] = r1; acc[0, 2] = r2; acc[0, 3] = r3
        b0_0, b0_1 = unpack_ldsm_fp4_n8k32(nw0, src_lo, src_hi, sel_pmt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
            a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, k32, k32,
        )
        acc[1, 0] = r0; acc[1, 1] = r1; acc[1, 2] = r2; acc[1, 3] = r3
        b1_0, b1_1 = unpack_ldsm_fp4_n8k32(nw1, src_lo, src_hi, sel_pmt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[2, 0], acc[2, 1], acc[2, 2], acc[2, 3],
            a0_0, a0_1, a0_2, a0_3, b2_0, b2_1, sfa0, sfb2, k32, k32,
        )
        acc[2, 0] = r0; acc[2, 1] = r1; acc[2, 2] = r2; acc[2, 3] = r3
        b2_0, b2_1 = unpack_ldsm_fp4_n8k32(nw2, src_lo, src_hi, sel_pmt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[3, 0], acc[3, 1], acc[3, 2], acc[3, 3],
            a0_0, a0_1, a0_2, a0_3, b3_0, b3_1, sfa0, sfb3, k32, k32,
        )
        acc[3, 0] = r0; acc[3, 1] = r1; acc[3, 2] = r2; acc[3, 3] = r3
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_nxt)
        b3_0, b3_1 = unpack_ldsm_fp4_n8k32(nw3, src_lo, src_hi, sel_pmt)

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_1d(acc, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                 sfa0, sfb0, sfb1, sfb2, sfb3, 3)


@cute.jit
def _mxfp8_ws_tma_producer_32x64_fp4_bk128(
    tma_a,
    mA_tma: cute.Tensor,
    tma_b,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    sA: cute.Tensor,
    sB: cute.Tensor,
    sf_base: cutlass.Uint32,
    s_mbar: cute.Tensor,
    mbar_f0: cutlass.Uint32,
    mbar_e0: cutlass.Uint32,
    tm: cutlass.Int32,
    tn: cutlass.Int32,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    tiles_m: cutlass.Int32,
    total_kp: cutlass.Int32,
    lane: cutlass.Int32,
    STAGES: cutlass.Constexpr[int],
):
    """Warp 4 (lane 0) STAGES-stage 2D TMA A(32x128)/B(64x64) + 1D bulk TMA scale producer for MXFP4 BK=128."""
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (32, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (64, 64), (tn, None))

        sa_rows = min_i32(cutlass.Int32(32), m_pad - m0)
        sb_rows = min_i32(cutlass.Int32(64), N - n0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(sb_rows << cutlass.Int32(2))
        tx_bytes = cutlass.Uint32(4096 + 4096) + sa_bytes + sb_bytes

        cp_a = l2_evict_last_policy()
        cp_b_ef = l2_evict_first_policy()
        use_ef_b = cutlass.Int32(0)
        if tiles_m <= cutlass.Int32(1):
            use_ef_b = cutlass.Int32(1)

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(STAGES - 1) < total_kp:
            for st in cutlass.range_constexpr(STAGES):
                kp_s = kp + cutlass.Int32(st)
                mf = mbar_f0 + cutlass.Uint32(st * 8)
                me = mbar_e0 + cutlass.Uint32(st * 8)
                mbarrier_wait_u32(me, empty_parity)
                mbarrier_arrive_expect_tx_u32(mf, tx_bytes)
                sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
                sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), sA_st, cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), sB_st, cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, kp_s)], tAsA, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_a)
                if use_ef_b != cutlass.Int32(0):
                    cute.copy(tma_b, tBgB[(None, kp_s)], tBsB, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_b_ef)
                else:
                    cute.copy(tma_b, tBgB[(None, kp_s)], tBsB, tma_bar_ptr=s_mbar.iterator + st)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 384), gSA_p, sa_bytes, mf)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 384 + 128), gSB_p, sb_bytes, mf)
                gSA_p = gSA_p + gSA_step
                gSB_p = gSB_p + gSB_step
            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(STAGES)

        for st in cutlass.range_constexpr(STAGES - 1):
            if kp < total_kp:
                mf = mbar_f0 + cutlass.Uint32(st * 8)
                me = mbar_e0 + cutlass.Uint32(st * 8)
                mbarrier_wait_u32(me, empty_parity)
                mbarrier_arrive_expect_tx_u32(mf, tx_bytes)
                sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
                sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), sA_st, cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), sB_st, cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, kp)], tAsA, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_a)
                if use_ef_b != cutlass.Int32(0):
                    cute.copy(tma_b, tBgB[(None, kp)], tBsB, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_b_ef)
                else:
                    cute.copy(tma_b, tBgB[(None, kp)], tBsB, tma_bar_ptr=s_mbar.iterator + st)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 384), gSA_p, sa_bytes, mf)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 384 + 128), gSB_p, sb_bytes, mf)
                gSA_p = gSA_p + gSA_step
                gSB_p = gSB_p + gSB_step
                kp = kp + cutlass.Int32(1)


@cute.jit
def _mxfp8_ws_tma_consumer_32x64_fp4_bk128(
    sA_base: cutlass.Uint32,
    sB_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_f0: cutlass.Uint32,
    mbar_e0: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
    STAGES: cutlass.Constexpr[int],
):
    """Warps 0..3 (2x2 layout, 16x32/warp) STAGES-stage MXFP4 BK=128 consumer (full 64B TMA bursts)."""
    warp_m = warp_id >> cutlass.Int32(1)
    warp_n = warp_id & cutlass.Int32(1)

    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(4)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(128 + (lb_row << cutlass.Int32(2)))

    a_row0 = (warp_m << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + lane
    b_c0 = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    ldB_off0 = cutlass.Uint32((b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    src_lo, src_hi, sel_pmt = _fp4_ldsm_constants(lane)

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(STAGES - 1) < total_kp:
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_wait_u32(mbar_f0 + cutlass.Uint32(st * 8), full_parity)
            sf_a = sf_base + cutlass.Uint32(st * 384) + sf_a_off
            sf_b = sf_base + cutlass.Uint32(st * 384) + sf_b_off
            sfa0 = lds32(sf_a)
            sfb0 = lds32(sf_b)
            sfb1 = lds32(sf_b + cutlass.Uint32(32))
            sfb2 = lds32(sf_b + cutlass.Uint32(64))
            sfb3 = lds32(sf_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_32x64_fp4_bk128(
                sA_base + cutlass.Uint32(st * 4096),
                sB_base + cutlass.Uint32(st * 4096),
                ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3,
                mbar_e0 + cutlass.Uint32(st * 8), acc, src_lo, src_hi, sel_pmt,
            )
        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(STAGES)

    for st in cutlass.range_constexpr(STAGES - 1):
        if kp < total_kp:
            mbarrier_wait_u32(mbar_f0 + cutlass.Uint32(st * 8), full_parity)
            sf_a = sf_base + cutlass.Uint32(st * 384) + sf_a_off
            sf_b = sf_base + cutlass.Uint32(st * 384) + sf_b_off
            sfa0 = lds32(sf_a)
            sfb0 = lds32(sf_b)
            sfb1 = lds32(sf_b + cutlass.Uint32(32))
            sfb2 = lds32(sf_b + cutlass.Uint32(64))
            sfb3 = lds32(sf_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_32x64_fp4_bk128(
                sA_base + cutlass.Uint32(st * 4096),
                sB_base + cutlass.Uint32(st * 4096),
                ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3,
                mbar_e0 + cutlass.Uint32(st * 8), acc, src_lo, src_hi, sel_pmt,
            )
            kp = kp + cutlass.Int32(1)

    return acc


@cute.jit
def _epilogue_bf16_32x64(
    acc: cute.Tensor,
    smem_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
):
    """BF16 epilogue for 32x64 (128 math threads -> 2 passes, fast 4 KiB BF16 identity + 8 KiB FP32 epilogue)."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(1)
    warp_n = warp_id & cutlass.Int32(1)
    group = lane >> cutlass.Int32(2)
    tid = lane & cutlass.Int32(3)
    gD_base = cutlass.Uint64(D_u16.iterator.toint())
    r_base = tidx >> cutlass.Int32(3)
    q = tidx & cutlass.Int32(7)
    col0 = n0 + (q << cutlass.Int32(3))
    has_epi = has_bias | has_res | act_code

    p_end = cutlass.Int32(2)
    rem_rows = M - m0
    if rem_rows < cutlass.Int32(32):
        p_end = (rem_rows + cutlass.Int32(15)) >> cutlass.Int32(4)

    if has_epi == cutlass.Int32(0):
        named_barrier_sync(1, 128)
        rA = (warp_m << cutlass.Int32(4)) + group
        rB = rA + cutlass.Int32(8)
        for ni in cutlass.range_constexpr(4):
            c8 = (warp_n << cutlass.Int32(2)) + cutlass.Int32(ni)
            c8_sw = c8 ^ group
            off_in = (c8_sw << cutlass.Int32(4)) + (tid << cutlass.Int32(2))
            sts32(smem_base + cutlass.Uint32((rA << cutlass.Int32(7)) + off_in), f32x2_to_bf16x2(acc[ni, 0], acc[ni, 1]))
            sts32(smem_base + cutlass.Uint32((rB << cutlass.Int32(7)) + off_in), f32x2_to_bf16x2(acc[ni, 2], acc[ni, 3]))
        named_barrier_sync(1, 128)

        c8_sw_r = q ^ (r_base & cutlass.Int32(7))
        p = cutlass.Int32(0)
        while p < p_end:
            r_tile = r_base + (p << cutlass.Int32(4))
            m = m0 + r_tile
            if (m < M) and (col0 < N):
                addr = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(7)) + (c8_sw_r << cutlass.Int32(4)))
                p0, p1, p2, p3 = lds128(addr)
                row_off = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(col0)
                stg128_u32(gD_base + cutlass.Uint64(row_off << cutlass.Int64(1)), p0, p1, p2, p3)
            p = p + cutlass.Int32(1)
    else:
        in_c4_0 = (tid & cutlass.Int32(1)) << cutlass.Int32(1)
        c4_tid = tid >> cutlass.Int32(1)
        named_barrier_sync(1, 128)
        rA = (warp_m << cutlass.Int32(4)) + group
        rB = rA + cutlass.Int32(8)
        for ni in cutlass.range_constexpr(4):
            c4 = (warp_n << cutlass.Int32(3)) + cutlass.Int32(ni * 2) + c4_tid
            c4_sw = c4 ^ group
            off_in = (c4_sw << cutlass.Int32(4)) + (in_c4_0 << cutlass.Int32(2))
            _sts64_f32(smem_base + cutlass.Uint32((rA << cutlass.Int32(8)) + off_in), acc[ni, 0], acc[ni, 1])
            _sts64_f32(smem_base + cutlass.Uint32((rB << cutlass.Int32(8)) + off_in), acc[ni, 2], acc[ni, 3])
        named_barrier_sync(1, 128)

        c4_lo = (q << cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
        c4_hi = ((q << cutlass.Int32(1)) + cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
        p = cutlass.Int32(0)
        while p < p_end:
            r_tile = r_base + (p << cutlass.Int32(4))
            m = m0 + r_tile
            if (m < M) and (col0 < N):
                addr_lo = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(8)) + (c4_lo << cutlass.Int32(4)))
                addr_hi = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(8)) + (c4_hi << cutlass.Int32(4)))
                row_off = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(col0)
                j = cutlass.Int32(0)
                while j < cutlass.Int32(4):
                    pair_addr = addr_lo + cutlass.Uint32(j << cutlass.Int32(3))
                    if j >= cutlass.Int32(2):
                        pair_addr = addr_hi + cutlass.Uint32((j - cutlass.Int32(2)) << cutlass.Int32(3))
                    u_a, u_b = lds64(pair_addr)
                    b0 = cutlass.Float32(0.0)
                    b1 = cutlass.Float32(0.0)
                    if has_bias != cutlass.Int32(0):
                        c_off = col0 + (j << cutlass.Int32(1))
                        b0 = bf16_u16_to_f32(bias_u16[c_off])
                        b1 = bf16_u16_to_f32(bias_u16[c_off + cutlass.Int32(1)])
                    r0 = cutlass.Float32(0.0)
                    r1 = cutlass.Float32(0.0)
                    if has_res != cutlass.Int32(0):
                        r_idx = row_off + cutlass.Int64(j << cutlass.Int32(1))
                        r0 = bf16_u16_to_f32(res_u16[r_idx])
                        r1 = bf16_u16_to_f32(res_u16[r_idx + cutlass.Int64(1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        u32_as_float(u_a), u32_as_float(u_b),
                        has_bias, b0, b1,
                        has_res, r0, r1,
                        act_code,
                    )
                    _sts64_f32(pair_addr, v0, v1)
                    j = j + cutlass.Int32(1)
                u0, u1, u2, u3 = lds128(addr_lo)
                u4, u5, u6, u7 = lds128(addr_hi)
                p0 = f32x2_to_bf16x2(u32_as_float(u0), u32_as_float(u1))
                p1 = f32x2_to_bf16x2(u32_as_float(u2), u32_as_float(u3))
                p2 = f32x2_to_bf16x2(u32_as_float(u4), u32_as_float(u5))
                p3 = f32x2_to_bf16x2(u32_as_float(u6), u32_as_float(u7))
                stg128_u32(gD_base + cutlass.Uint64(row_off << cutlass.Int64(1)), p0, p1, p2, p3)
            p = p + cutlass.Int32(1)

@cute.jit
def _mxfp8_compute_stage_128x64_bk128(
    sA_stage: cutlass.Uint32,
    sB_stage: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
    src_lo: cutlass.Int32,
    src_hi: cutlass.Int32,
    sel_pmt: cutlass.Uint32,
):
    """Compute one BK=128 stage (32 QMMA.SF.16832/warp); 1x LDSM/k32 on B for MXFP4."""
    b_step = 16
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1 = _load_b4_n32k32(
        sB_stage, ldB_off0, 2048, src_lo, src_hi, sel_pmt,
    )

    for k32 in cutlass.range_constexpr(3):
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * b_step)

        _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa0, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_nxt)

        nw0, nw1, nw2, nw3 = ldmatrix_x4(sB_stage + ldB_nxt)
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, k32, k32,
        )
        acc[1, 0, 0] = r0; acc[1, 0, 1] = r1; acc[1, 0, 2] = r2; acc[1, 0, 3] = r3
        b0_0, b0_1 = unpack_ldsm_fp4_n8k32(nw0, src_lo, src_hi, sel_pmt)
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, k32, k32,
        )
        acc[1, 1, 0] = r0; acc[1, 1, 1] = r1; acc[1, 1, 2] = r2; acc[1, 1, 3] = r3
        b1_0, b1_1 = unpack_ldsm_fp4_n8k32(nw1, src_lo, src_hi, sel_pmt)
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[1, 2, 0], acc[1, 2, 1], acc[1, 2, 2], acc[1, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa1, sfb2, k32, k32,
        )
        acc[1, 2, 0] = r0; acc[1, 2, 1] = r1; acc[1, 2, 2] = r2; acc[1, 2, 3] = r3
        b2_0, b2_1 = unpack_ldsm_fp4_n8k32(nw2, src_lo, src_hi, sel_pmt)
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
            acc[1, 3, 0], acc[1, 3, 1], acc[1, 3, 2], acc[1, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa1, sfb3, k32, k32,
        )
        acc[1, 3, 0] = r0; acc[1, 3, 1] = r1; acc[1, 3, 2] = r2; acc[1, 3, 3] = r3
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_nxt + cutlass.Uint32(2048))
        b3_0, b3_1 = unpack_ldsm_fp4_n8k32(nw3, src_lo, src_hi, sel_pmt)

    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, 3)

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, 3)
