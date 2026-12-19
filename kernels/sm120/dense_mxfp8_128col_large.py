"""SM120 Dense MXFP8 wave-matched 96x128 and 160x128 WS-TMA tiles."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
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
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import mma_m16n8k32_mxf8_f32
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue_gated
from .dense_mxfp8_epi import (
    _THREADS_WS9,
    _epilogue_reg_bf16_32cols_mi_pb,
    _epilogue_reg_quant_32cols_mi_pb,
    _mma_row4_128,
    _prefetch_bias_4x_u32,
)

# BM=96, BN=128, BK=128 2-Stage WS 2D TMA (57.9 KiB, 288 threads 2x4+1, MI=3)
# -----------------------------------------------------------------------------

@cute.jit
def _mxfp8_compute_stage_96x128_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfa2: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """48 QMMA.SF.16832/warp over Swizzle<3,4,3> 96x128x128 stage (MI=3); early mbar_empty!"""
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
        a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(4096))

        _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa1, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 0, 0], acc[2, 0, 1], acc[2, 0, 2], acc[2, 0, 3],
            a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, sfa2, sfb0, k32, k32,
        )
        acc[2, 0, 0], acc[2, 0, 1], acc[2, 0, 2], acc[2, 0, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 1, 0], acc[2, 1, 1], acc[2, 1, 2], acc[2, 1, 3],
            a2_0, a2_1, a2_2, a2_3, b1_0, b1_1, sfa2, sfb1, k32, k32,
        )
        acc[2, 1, 0], acc[2, 1, 1], acc[2, 1, 2], acc[2, 1, 3] = r0, r1, r2, r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 2, 0], acc[2, 2, 1], acc[2, 2, 2], acc[2, 2, 3],
            a2_0, a2_1, a2_2, a2_3, b2_0, b2_1, sfa2, sfb2, k32, k32,
        )
        acc[2, 2, 0], acc[2, 2, 1], acc[2, 2, 2], acc[2, 2, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 3, 0], acc[2, 3, 1], acc[2, 3, 2], acc[2, 3, 3],
            a2_0, a2_1, a2_2, a2_3, b3_0, b3_1, sfa2, sfb3, k32, k32,
        )
        acc[2, 3, 0], acc[2, 3, 1], acc[2, 3, 2], acc[2, 3, 3] = r0, r1, r2, r3
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, 3)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, 3)
    _mma_row4_128(acc, 2, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, 3)


@cute.jit
def _mxfp8_ws_tma_producer_96x128_2stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr, mbar_full_1_ptr,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (96, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(96), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(512)
        tx_bytes = cutlass.Uint32(28672 + 512) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(384)
        sf1_a = sf_base + cutlass.Uint32(896)
        sf1_b = sf_base + cutlass.Uint32(1280)

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        kp_even_end = total_kp - cutlass.Int32(1)
        while kp < kp_even_end:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            kp1 = kp + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, kp1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_1)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(2)

        if kp < total_kp:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)


@cute.jit
def _mxfp8_ws_tma_consumer_96x128_2stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..7 (2x4 layout, 48x32/warp -> 48 FP32 acc/thread) 2-stage BK=128 consumer."""
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)
    m_w_base = warp_m * cutlass.Int32(48)

    acc = cute.make_rmem_tensor(cute.make_layout((3, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(384 + (lb_row << cutlass.Int32(2)))

    a_row0 = m_w_base + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
    ldB_off0 = cutlass.Uint32(12288 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(28672)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(896) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(896) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    kp_even_end = total_kp - cutlass.Int32(1)
    while kp < kp_even_end:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfa2 = lds32(sf0_a + cutlass.Uint32(128))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_96x128_bk128(
            st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

        mbarrier_wait_u32(mbar_full_1, full_parity)
        sfa0 = lds32(sf1_a)
        sfa1 = lds32(sf1_a + cutlass.Uint32(64))
        sfa2 = lds32(sf1_a + cutlass.Uint32(128))
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_96x128_bk128(
            st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc,
        )

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(2)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfa2 = lds32(sf0_a + cutlass.Uint32(128))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_96x128_bk128(
            st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

    return acc


@cute.kernel
def _dense_mxfp8_bf16_96x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1792,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(57344)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(95)) // cutlass.Int32(96)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(96)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_96x128_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator,
            mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_96x128_2stage(
            smem_base, sf_base, mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32cols_mi_pb(
            acc, 3, 0, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(48),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_96x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (96, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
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
        _dense_mxfp8_bf16_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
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
def _dense_mxfp8_quant_96x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1792,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(57344)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(95)) // cutlass.Int32(96)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(96)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_96x128_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator,
            mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_96x128_2stage(
            smem_base, sf_base, mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32cols_mi_pb(
            acc, 3, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(48),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_96x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (96, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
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
        _dense_mxfp8_quant_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# -----------------------------------------------------------------------------
# BM=160, BN=128, BK=128 2-Stage WS 2D TMA (74.4 KiB, 288 threads 2x4+1, MI=5)
# -----------------------------------------------------------------------------

@cute.jit
def _mxfp8_compute_stage_160x128_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfa2: cutlass.Uint32,
    sfa3: cutlass.Uint32,
    sfa4: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """80 QMMA.SF.16832/warp over Swizzle<3,4,3> 160x128x128 stage (MI=5); early mbar_empty!"""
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
        a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(8192))

        _mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa3, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 0, 0], acc[4, 0, 1], acc[4, 0, 2], acc[4, 0, 3],
            a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, sfa4, sfb0, k32, k32,
        )
        acc[4, 0, 0], acc[4, 0, 1], acc[4, 0, 2], acc[4, 0, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 1, 0], acc[4, 1, 1], acc[4, 1, 2], acc[4, 1, 3],
            a2_0, a2_1, a2_2, a2_3, b1_0, b1_1, sfa4, sfb1, k32, k32,
        )
        acc[4, 1, 0], acc[4, 1, 1], acc[4, 1, 2], acc[4, 1, 3] = r0, r1, r2, r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 2, 0], acc[4, 2, 1], acc[4, 2, 2], acc[4, 2, 3],
            a2_0, a2_1, a2_2, a2_3, b2_0, b2_1, sfa4, sfb2, k32, k32,
        )
        acc[4, 2, 0], acc[4, 2, 1], acc[4, 2, 2], acc[4, 2, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 3, 0], acc[4, 3, 1], acc[4, 3, 2], acc[4, 3, 3],
            a2_0, a2_1, a2_2, a2_3, b3_0, b3_1, sfa4, sfb3, k32, k32,
        )
        acc[4, 3, 0], acc[4, 3, 1], acc[4, 3, 2], acc[4, 3, 3] = r0, r1, r2, r3
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, 3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, 3)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(6144))

    _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, 3)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(8192))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, 3)
    _mma_row4_128(acc, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa4, sfb0, sfb1, sfb2, sfb3, 3)


@cute.jit
def _mxfp8_ws_tma_producer_160x128_2stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr, mbar_full_1_ptr,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (160, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(160), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(512)
        tx_bytes = cutlass.Uint32(36864 + 512) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(640)
        sf1_a = sf_base + cutlass.Uint32(1152)
        sf1_b = sf_base + cutlass.Uint32(1792)

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        kp_even_end = total_kp - cutlass.Int32(1)
        while kp < kp_even_end:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            kp1 = kp + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, kp1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_1)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(2)

        if kp < total_kp:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)


@cute.jit
def _mxfp8_ws_tma_consumer_160x128_2stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..7 (2x4 layout, 80x32/warp -> 80 FP32 acc/thread) 2-stage BK=128 consumer."""
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)
    m_w_base = warp_m * cutlass.Int32(80)

    acc = cute.make_rmem_tensor(cute.make_layout((5, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(640 + (lb_row << cutlass.Int32(2)))

    a_row0 = m_w_base + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
    ldB_off0 = cutlass.Uint32(20480 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(36864)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(1152) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(1152) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    kp_even_end = total_kp - cutlass.Int32(1)
    while kp < kp_even_end:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfa2 = lds32(sf0_a + cutlass.Uint32(128))
        sfa3 = lds32(sf0_a + cutlass.Uint32(192))
        sfa4 = lds32(sf0_a + cutlass.Uint32(256))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_160x128_bk128(
            st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

        mbarrier_wait_u32(mbar_full_1, full_parity)
        sfa0 = lds32(sf1_a)
        sfa1 = lds32(sf1_a + cutlass.Uint32(64))
        sfa2 = lds32(sf1_a + cutlass.Uint32(128))
        sfa3 = lds32(sf1_a + cutlass.Uint32(192))
        sfa4 = lds32(sf1_a + cutlass.Uint32(256))
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_160x128_bk128(
            st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc,
        )

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(2)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfa2 = lds32(sf0_a + cutlass.Uint32(128))
        sfa3 = lds32(sf0_a + cutlass.Uint32(192))
        sfa4 = lds32(sf0_a + cutlass.Uint32(256))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_160x128_bk128(
            st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

    return acc


@cute.kernel
def _dense_mxfp8_bf16_160x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((160, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(159)) // cutlass.Int32(160)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(160)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_160x128_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator,
            mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_160x128_2stage(
            smem_base, sf_base, mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32cols_mi_pb(
            acc, 5, 0, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(80),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_160x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((160, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (160, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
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
        _dense_mxfp8_bf16_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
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
def _dense_mxfp8_quant_160x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((160, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(159)) // cutlass.Int32(160)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(160)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_160x128_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator,
            mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_160x128_2stage(
            smem_base, sf_base, mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32cols_mi_pb(
            acc, 5, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(80),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_160x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((160, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (160, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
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
        _dense_mxfp8_quant_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
