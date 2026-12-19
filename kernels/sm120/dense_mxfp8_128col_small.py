"""SM120 Dense MXFP8 wave-matched 16x128, 32x128, and 64x128 WS-TMA tiles."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from kernels.sm120.dense_views import mxfp8_bf16_views
from kernels.common.epilogue import (
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    lds32,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    swizzle_tile_mn,
)
from kernels.common.sync import pdl_prologue_gated
from .dense_mxfp8_epi import (
    _THREADS_WS5,
    _THREADS_WS9,
    _epilogue_reg_bf16_32cols_mi_pb,
    _epilogue_reg_bf16_32x64_pb,
    _epilogue_reg_quant_32cols_mi_pb,
    _epilogue_reg_quant_32x64_pb,
    _prefetch_bias_4x_u32,
)
from .dense_mxfp8_64x64 import _mxfp8_compute_stage_32x64_k64
from .dense_mxfp8_splitk64 import _mxfp8_compute_stage_128x64_bk128

# BM=16, BN=128, BK=64 6-Stage WS 2D TMA (56.0 KiB, 160 threads 1x4+1, 1 CTA/SM)
# -----------------------------------------------------------------------------

@cute.jit
def _mxfp8_ws_tma_producer_16x128_6stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sA2: cute.Tensor, sB2: cute.Tensor,
    sA3: cute.Tensor, sB3: cute.Tensor,
    sA4: cute.Tensor, sB4: cute.Tensor,
    sA5: cute.Tensor, sB5: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32, mbar_full_4: cutlass.Uint32, mbar_full_5: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32, mbar_empty_4: cutlass.Uint32, mbar_empty_5: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (16, 64), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (128, 64), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA3, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA3, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA4, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA4, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA5, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA5, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB3, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB3, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB4, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB4, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB5, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB5, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(16), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(512)
        tx_ab = cutlass.Uint32(9216)
        tx_sf = cutlass.Uint32(9216 + 512) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(64)
        sf1_a = sf_base + cutlass.Uint32(640)
        sf1_b = sf_base + cutlass.Uint32(704)
        sf2_a = sf_base + cutlass.Uint32(1280)
        sf2_b = sf_base + cutlass.Uint32(1344)

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(2) < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)

            k2 = k0 + cutlass.Int32(2)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_sf)
            cute.copy(tma_a, tAgA[(None, k2)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, k2)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_2)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k3 = k0 + cutlass.Int32(3)
            mbarrier_wait_u32(mbar_empty_3, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_3, tx_ab)
            cute.copy(tma_a, tAgA[(None, k3)], tAsA3, tma_bar_ptr=mbar_full_3_ptr)
            cute.copy(tma_b, tBgB[(None, k3)], tBsB3, tma_bar_ptr=mbar_full_3_ptr)

            k4 = k0 + cutlass.Int32(4)
            mbarrier_wait_u32(mbar_empty_4, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_4, tx_sf)
            cute.copy(tma_a, tAgA[(None, k4)], tAsA4, tma_bar_ptr=mbar_full_4_ptr)
            cute.copy(tma_b, tBgB[(None, k4)], tBsB4, tma_bar_ptr=mbar_full_4_ptr)
            cp_async_bulk_1d(sf2_a, gSA_p, sa_bytes, mbar_full_4)
            cp_async_bulk_1d(sf2_b, gSB_p, sb_bytes, mbar_full_4)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k5 = k0 + cutlass.Int32(5)
            mbarrier_wait_u32(mbar_empty_5, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_5, tx_ab)
            cute.copy(tma_a, tAgA[(None, k5)], tAsA5, tma_bar_ptr=mbar_full_5_ptr)
            cute.copy(tma_b, tBgB[(None, k5)], tBsB5, tma_bar_ptr=mbar_full_5_ptr)

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(3)

        if kp < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            kp = kp + cutlass.Int32(1)

        if kp < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_2)

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_3, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_3, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA3, tma_bar_ptr=mbar_full_3_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB3, tma_bar_ptr=mbar_full_3_ptr)


@cute.jit
def _mxfp8_ws_tma_consumer_16x128_6stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32, mbar_full_4: cutlass.Uint32, mbar_full_5: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32, mbar_empty_4: cutlass.Uint32, mbar_empty_5: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..3 (1x4 layout, 16x32/warp -> 16 FP32 acc/thread) 6-stage BK=64 consumer."""
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_id << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(64 + (lb_row << cutlass.Int32(2)))

    a_row0 = lane & cutlass.Int32(15)
    a_c0 = (lane >> cutlass.Int32(4)) ^ ((a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_id << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldB_off0 = cutlass.Uint32(1024 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(9216)
    st2 = smem_base + cutlass.Uint32(18432)
    st3 = smem_base + cutlass.Uint32(27648)
    st4 = smem_base + cutlass.Uint32(36864)
    st5 = smem_base + cutlass.Uint32(46080)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(640) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(640) + sf_b_off
    sf2_a = sf_base + cutlass.Uint32(1280) + sf_a_off
    sf2_b = sf_base + cutlass.Uint32(1280) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(2) < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st0, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_32x64_k64(st1, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3)

        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf1_a)
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st2, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_3, full_parity)
        _mxfp8_compute_stage_32x64_k64(st3, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_3, acc, 2, 3)

        mbarrier_wait_u32(mbar_full_4, full_parity)
        sfa0 = lds32(sf2_a)
        sfb0 = lds32(sf2_b)
        sfb1 = lds32(sf2_b + cutlass.Uint32(32))
        sfb2 = lds32(sf2_b + cutlass.Uint32(64))
        sfb3 = lds32(sf2_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st4, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_4, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_5, full_parity)
        _mxfp8_compute_stage_32x64_k64(st5, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_5, acc, 2, 3)

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(3)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st0, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_32x64_k64(st1, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3)
        kp = kp + cutlass.Int32(1)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf1_a)
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st2, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_3, full_parity)
        _mxfp8_compute_stage_32x64_k64(st3, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_3, acc, 2, 3)

    return acc


@cute.kernel
def _dense_mxfp8_bf16_16x128_kernel(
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

    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((16, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1920,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(55296)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_16x128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            s_mbar_f3.iterator, s_mbar_f4.iterator, s_mbar_f5.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + (warp_id << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_16x128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32x64_pb(
            acc, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0, col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_16x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((16, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 64))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_16x128_kernel(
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

    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((16, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1920,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(55296)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_16x128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            s_mbar_f3.iterator, s_mbar_f4.iterator, s_mbar_f5.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + (warp_id << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_16x128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32x64_pb(
            acc, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0, col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_16x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((16, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 64))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# -----------------------------------------------------------------------------
# BM=32, BN=128, BK=64 6-Stage WS 2D TMA (62.0 KiB, 288 threads 2x4+1, 1 CTA/SM)
# -----------------------------------------------------------------------------

@cute.jit
def _mxfp8_ws_tma_producer_32x128_6stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sA2: cute.Tensor, sB2: cute.Tensor,
    sA3: cute.Tensor, sB3: cute.Tensor,
    sA4: cute.Tensor, sB4: cute.Tensor,
    sA5: cute.Tensor, sB5: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32, mbar_full_4: cutlass.Uint32, mbar_full_5: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32, mbar_empty_4: cutlass.Uint32, mbar_empty_5: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (32, 64), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (128, 64), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA3, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA3, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA4, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA4, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA5, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA5, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB3, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB3, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB4, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB4, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB5, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB5, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(32), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(512)
        tx_ab = cutlass.Uint32(10240)
        tx_sf = cutlass.Uint32(10240 + 512) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(128)
        sf1_a = sf_base + cutlass.Uint32(640)
        sf1_b = sf_base + cutlass.Uint32(768)
        sf2_a = sf_base + cutlass.Uint32(1280)
        sf2_b = sf_base + cutlass.Uint32(1408)

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(2) < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)

            k2 = k0 + cutlass.Int32(2)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_sf)
            cute.copy(tma_a, tAgA[(None, k2)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, k2)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_2)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k3 = k0 + cutlass.Int32(3)
            mbarrier_wait_u32(mbar_empty_3, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_3, tx_ab)
            cute.copy(tma_a, tAgA[(None, k3)], tAsA3, tma_bar_ptr=mbar_full_3_ptr)
            cute.copy(tma_b, tBgB[(None, k3)], tBsB3, tma_bar_ptr=mbar_full_3_ptr)

            k4 = k0 + cutlass.Int32(4)
            mbarrier_wait_u32(mbar_empty_4, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_4, tx_sf)
            cute.copy(tma_a, tAgA[(None, k4)], tAsA4, tma_bar_ptr=mbar_full_4_ptr)
            cute.copy(tma_b, tBgB[(None, k4)], tBsB4, tma_bar_ptr=mbar_full_4_ptr)
            cp_async_bulk_1d(sf2_a, gSA_p, sa_bytes, mbar_full_4)
            cp_async_bulk_1d(sf2_b, gSB_p, sb_bytes, mbar_full_4)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k5 = k0 + cutlass.Int32(5)
            mbarrier_wait_u32(mbar_empty_5, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_5, tx_ab)
            cute.copy(tma_a, tAgA[(None, k5)], tAsA5, tma_bar_ptr=mbar_full_5_ptr)
            cute.copy(tma_b, tBgB[(None, k5)], tBsB5, tma_bar_ptr=mbar_full_5_ptr)

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(3)

        if kp < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            kp = kp + cutlass.Int32(1)

        if kp < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_2)

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_3, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_3, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA3, tma_bar_ptr=mbar_full_3_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB3, tma_bar_ptr=mbar_full_3_ptr)


@cute.jit
def _mxfp8_ws_tma_consumer_32x128_6stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32, mbar_full_4: cutlass.Uint32, mbar_full_5: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32, mbar_empty_4: cutlass.Uint32, mbar_empty_5: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..7 (2x4 layout, 16x32/warp -> 16 FP32 acc/thread) 6-stage BK=64 consumer."""
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)

    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(4)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(128 + (lb_row << cutlass.Int32(2)))

    a_row0 = (warp_m << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ ((a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldB_off0 = cutlass.Uint32(2048 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(10240)
    st2 = smem_base + cutlass.Uint32(20480)
    st3 = smem_base + cutlass.Uint32(30720)
    st4 = smem_base + cutlass.Uint32(40960)
    st5 = smem_base + cutlass.Uint32(51200)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(640) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(640) + sf_b_off
    sf2_a = sf_base + cutlass.Uint32(1280) + sf_a_off
    sf2_b = sf_base + cutlass.Uint32(1280) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(2) < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st0, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_32x64_k64(st1, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3)

        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf1_a)
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st2, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_3, full_parity)
        _mxfp8_compute_stage_32x64_k64(st3, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_3, acc, 2, 3)

        mbarrier_wait_u32(mbar_full_4, full_parity)
        sfa0 = lds32(sf2_a)
        sfb0 = lds32(sf2_b)
        sfb1 = lds32(sf2_b + cutlass.Uint32(32))
        sfb2 = lds32(sf2_b + cutlass.Uint32(64))
        sfb3 = lds32(sf2_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st4, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_4, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_5, full_parity)
        _mxfp8_compute_stage_32x64_k64(st5, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_5, acc, 2, 3)

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(3)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st0, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_32x64_k64(st1, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3)
        kp = kp + cutlass.Int32(1)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf1_a)
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st2, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_3, full_parity)
        _mxfp8_compute_stage_32x64_k64(st3, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_3, acc, 2, 3)

    return acc


@cute.kernel
def _dense_mxfp8_bf16_32x128_kernel(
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

    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1920,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(61440)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_32x128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            s_mbar_f3.iterator, s_mbar_f4.iterator, s_mbar_f5.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32x64_pb(
            acc, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(4)),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_32x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 64))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_32x128_kernel(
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
        _dense_mxfp8_bf16_32x128_kernel(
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
def _dense_mxfp8_quant_32x128_kernel(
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

    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1920,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(61440)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_32x128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            s_mbar_f3.iterator, s_mbar_f4.iterator, s_mbar_f5.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32x64_pb(
            acc, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(4)),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_32x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 64))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_32x128_kernel(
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
        _dense_mxfp8_quant_32x128_kernel(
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
# BM=64, BN=128, BK=128 3-Stage WS 2D TMA (74.4 KiB, 288 threads 2x4+1, 1 CTA/SM)
# -----------------------------------------------------------------------------

@cute.jit
def _mxfp8_ws_tma_producer_64x128_3stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sA2: cute.Tensor, sB2: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (64, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(64), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(512)
        tx_bytes = cutlass.Uint32(24576 + 512) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(256)
        sf1_a = sf_base + cutlass.Uint32(768)
        sf1_b = sf_base + cutlass.Uint32(1024)
        sf2_a = sf_base + cutlass.Uint32(1536)
        sf2_b = sf_base + cutlass.Uint32(1792)

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(2) < total_kp:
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

            kp2 = kp + cutlass.Int32(2)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp2)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, kp2)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf2_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf2_b, gSB_p, sb_bytes, mbar_full_2)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(3)

        if kp < total_kp:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step
            kp = kp + cutlass.Int32(1)

        if kp < total_kp:
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_1)


@cute.jit
def _mxfp8_ws_tma_consumer_64x128_3stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..7 (2x4 layout, 32x32/warp -> 32 FP32 acc/thread) 3-stage BK=128 consumer."""
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)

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

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
    ldB_off0 = cutlass.Uint32(8192 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(24576)
    st2 = smem_base + cutlass.Uint32(49152)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(768) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(768) + sf_b_off
    sf2_a = sf_base + cutlass.Uint32(1536) + sf_a_off
    sf2_b = sf_base + cutlass.Uint32(1536) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(2) < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

        mbarrier_wait_u32(mbar_full_1, full_parity)
        sfa0 = lds32(sf1_a)
        sfa1 = lds32(sf1_a + cutlass.Uint32(64))
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(st1, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc)

        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf2_a)
        sfa1 = lds32(sf2_a + cutlass.Uint32(64))
        sfb0 = lds32(sf2_b)
        sfb1 = lds32(sf2_b + cutlass.Uint32(32))
        sfb2 = lds32(sf2_b + cutlass.Uint32(64))
        sfb3 = lds32(sf2_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(st2, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc)

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(3)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)
        kp = kp + cutlass.Int32(1)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_1, full_parity)
        sfa0 = lds32(sf1_a)
        sfa1 = lds32(sf1_a + cutlass.Uint32(64))
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(st1, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc)

    return acc


@cute.kernel
def _dense_mxfp8_bf16_64x128_kernel(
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

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_64x128_3stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2,
            mbar_empty_0, mbar_empty_1, mbar_empty_2,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_64x128_3stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2,
            mbar_empty_0, mbar_empty_1, mbar_empty_2,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32cols_mi_pb(
            acc, 2, 0, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(5)),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_64x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_64x128_kernel(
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
        _dense_mxfp8_bf16_64x128_kernel(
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
def _dense_mxfp8_quant_64x128_kernel(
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

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_64x128_3stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2,
            mbar_empty_0, mbar_empty_1, mbar_empty_2,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_64x128_3stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2,
            mbar_empty_0, mbar_empty_1, mbar_empty_2,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32cols_mi_pb(
            acc, 2, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(5)),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_64x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_64x128_kernel(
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
        _dense_mxfp8_quant_64x128_kernel(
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
