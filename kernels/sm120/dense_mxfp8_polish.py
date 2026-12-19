"""SM120 Dense MXFP8 16x64 8-stage, 96/128x128 Split-K, and bf16p reducers."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from kernels.sm120.dense_views import mxfp8_bf16_views
from kernels.common.epilogue import (
    apply_dense_epilogue_pair,
    bf16_u16_to_f32,
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    gather_scale_word_16lanes,
    ldg128_nc,
    lds32,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    quantize_8f32_to_fp8x8,
    stg128_u32,
    stg64_u32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2
from kernels.common.quant_math import add_rn_f32x2, unpack_bf16x2_to_f32_pair
from kernels.common.sync import pdl_prologue_gated, sync_warp
from .dense_mxfp8_epi import (
    _THREADS,
    _THREADS_WS3,
    _THREADS_WS9,
    _epilogue_reg_bf16_32x64_pb,
    _epilogue_reg_quant_32x64_pb,
    _prefetch_bias_4x_u32,
    _store_splitk_partials_bf16_32cols_mi,
)
from .dense_mxfp8_32x64 import _mxfp8_cons_16x64_step, _mxfp8_prod_16x64_step
from .dense_mxfp8_streamk_128 import _compute_stage_128x128_bk128_contig
from .dense_mxfp8_128col_large import _mxfp8_compute_stage_96x128_bk128

@cute.jit
def _mxfp8_ws_tma_producer_16x64_8stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sA2: cute.Tensor, sB2: cute.Tensor,
    sA3: cute.Tensor, sB3: cute.Tensor,
    sA4: cute.Tensor, sB4: cute.Tensor,
    sA5: cute.Tensor, sB5: cute.Tensor,
    sA6: cute.Tensor, sB6: cute.Tensor,
    sA7: cute.Tensor, sB7: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, mbar_f3_ptr,
    mbar_f4_ptr, mbar_f5_ptr, mbar_f6_ptr, mbar_f7_ptr,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32, mbar_f2: cutlass.Uint32, mbar_f3: cutlass.Uint32,
    mbar_f4: cutlass.Uint32, mbar_f5: cutlass.Uint32, mbar_f6: cutlass.Uint32, mbar_f7: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32, mbar_e2: cutlass.Uint32, mbar_e3: cutlass.Uint32,
    mbar_e4: cutlass.Uint32, mbar_e5: cutlass.Uint32, mbar_e6: cutlass.Uint32, mbar_e7: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (16, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA3, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA3, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA4, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA4, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA5, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA5, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA6, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA6, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA7, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA7, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB3, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB3, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB4, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB4, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB5, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB5, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB6, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB6, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB7, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB7, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(16), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        tx_bytes = cutlass.Uint32(10496) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(7) < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f0_ptr, mbar_f0, mbar_e0, empty_parity, kp)
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f1_ptr, mbar_f1, mbar_e1, empty_parity, kp + cutlass.Int32(1))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f2_ptr, mbar_f2, mbar_e2, empty_parity, kp + cutlass.Int32(2))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA3, tma_b, tBgB, tBsB3, sf_base + cutlass.Uint32(1152), sf_base + cutlass.Uint32(1280), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f3_ptr, mbar_f3, mbar_e3, empty_parity, kp + cutlass.Int32(3))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA4, tma_b, tBgB, tBsB4, sf_base + cutlass.Uint32(1536), sf_base + cutlass.Uint32(1664), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f4_ptr, mbar_f4, mbar_e4, empty_parity, kp + cutlass.Int32(4))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA5, tma_b, tBgB, tBsB5, sf_base + cutlass.Uint32(1920), sf_base + cutlass.Uint32(2048), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f5_ptr, mbar_f5, mbar_e5, empty_parity, kp + cutlass.Int32(5))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA6, tma_b, tBgB, tBsB6, sf_base + cutlass.Uint32(2304), sf_base + cutlass.Uint32(2432), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f6_ptr, mbar_f6, mbar_e6, empty_parity, kp + cutlass.Int32(6))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA7, tma_b, tBgB, tBsB7, sf_base + cutlass.Uint32(2688), sf_base + cutlass.Uint32(2816), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f7_ptr, mbar_f7, mbar_e7, empty_parity, kp + cutlass.Int32(7))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(8)

        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f0_ptr, mbar_f0, mbar_e0, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f1_ptr, mbar_f1, mbar_e1, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f2_ptr, mbar_f2, mbar_e2, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA3, tma_b, tBgB, tBsB3, sf_base + cutlass.Uint32(1152), sf_base + cutlass.Uint32(1280), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f3_ptr, mbar_f3, mbar_e3, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA4, tma_b, tBgB, tBsB4, sf_base + cutlass.Uint32(1536), sf_base + cutlass.Uint32(1664), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f4_ptr, mbar_f4, mbar_e4, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA5, tma_b, tBgB, tBsB5, sf_base + cutlass.Uint32(1920), sf_base + cutlass.Uint32(2048), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f5_ptr, mbar_f5, mbar_e5, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA6, tma_b, tBgB, tBsB6, sf_base + cutlass.Uint32(2304), sf_base + cutlass.Uint32(2432), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f6_ptr, mbar_f6, mbar_e6, empty_parity, kp)


@cute.jit
def _mxfp8_ws_tma_consumer_16x64_8stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32, mbar_f2: cutlass.Uint32, mbar_f3: cutlass.Uint32,
    mbar_f4: cutlass.Uint32, mbar_f5: cutlass.Uint32, mbar_f6: cutlass.Uint32, mbar_f7: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32, mbar_e2: cutlass.Uint32, mbar_e3: cutlass.Uint32,
    mbar_e4: cutlass.Uint32, mbar_e5: cutlass.Uint32, mbar_e6: cutlass.Uint32, mbar_e7: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_id << cutlass.Int32(5)) + group
    sf_a = sf_base + cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b = sf_base + cutlass.Uint32(128 + (lb_row << cutlass.Int32(2)))

    a_row0 = lane & cutlass.Int32(15)
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_id << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
    ldB_off0 = cutlass.Uint32(2048 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(7) < total_kp:
        _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(10240), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(20480), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(30720), sf_a + cutlass.Uint32(1152), sf_b + cutlass.Uint32(1152), ldA_off0, ldB_off0, mbar_f3, mbar_e3, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(40960), sf_a + cutlass.Uint32(1536), sf_b + cutlass.Uint32(1536), ldA_off0, ldB_off0, mbar_f4, mbar_e4, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(51200), sf_a + cutlass.Uint32(1920), sf_b + cutlass.Uint32(1920), ldA_off0, ldB_off0, mbar_f5, mbar_e5, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(61440), sf_a + cutlass.Uint32(2304), sf_b + cutlass.Uint32(2304), ldA_off0, ldB_off0, mbar_f6, mbar_e6, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(71680), sf_a + cutlass.Uint32(2688), sf_b + cutlass.Uint32(2688), ldA_off0, ldB_off0, mbar_f7, mbar_e7, full_parity, acc)
        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(8)

    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(10240), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(20480), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(30720), sf_a + cutlass.Uint32(1152), sf_b + cutlass.Uint32(1152), ldA_off0, ldB_off0, mbar_f3, mbar_e3, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(40960), sf_a + cutlass.Uint32(1536), sf_b + cutlass.Uint32(1536), ldA_off0, ldB_off0, mbar_f4, mbar_e4, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(51200), sf_a + cutlass.Uint32(1920), sf_b + cutlass.Uint32(1920), ldA_off0, ldB_off0, mbar_f5, mbar_e5, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(61440), sf_a + cutlass.Uint32(2304), sf_b + cutlass.Uint32(2304), ldA_off0, ldB_off0, mbar_f6, mbar_e6, full_parity, acc)

    return acc


@cute.kernel
def _dense_mxfp8_bf16_16x64_kernel(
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

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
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
    sA6 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB6 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA7 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB7 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((3072,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((16,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(81920)
    mb_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f0, mbar_f1 = mb_base, mb_base + cutlass.Uint32(8)
    mbar_f2, mbar_f3 = mb_base + cutlass.Uint32(16), mb_base + cutlass.Uint32(24)
    mbar_f4, mbar_f5 = mb_base + cutlass.Uint32(32), mb_base + cutlass.Uint32(40)
    mbar_f6, mbar_f7 = mb_base + cutlass.Uint32(48), mb_base + cutlass.Uint32(56)
    mbar_e0, mbar_e1 = mb_base + cutlass.Uint32(64), mb_base + cutlass.Uint32(72)
    mbar_e2, mbar_e3 = mb_base + cutlass.Uint32(80), mb_base + cutlass.Uint32(88)
    mbar_e4, mbar_e5 = mb_base + cutlass.Uint32(96), mb_base + cutlass.Uint32(104)
    mbar_e6, mbar_e7 = mb_base + cutlass.Uint32(112), mb_base + cutlass.Uint32(120)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f6, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f7, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e2, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e3, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e4, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e5, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e6, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e7, cutlass.Int32(64))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(2):
        it = s_mbar.iterator
        _mxfp8_ws_tma_producer_16x64_8stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sA6, sB6, sA7, sB7, sf_base,
            it, it + 1, it + 2, it + 3, it + 4, it + 5, it + 6, it + 7,
            mbar_f0, mbar_f1, mbar_f2, mbar_f3, mbar_f4, mbar_f5, mbar_f6, mbar_f7,
            mbar_e0, mbar_e1, mbar_e2, mbar_e3, mbar_e4, mbar_e5, mbar_e6, mbar_e7,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + (warp_id << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_16x64_8stage(
            smem_base, sf_base,
            mbar_f0, mbar_f1, mbar_f2, mbar_f3, mbar_f4, mbar_f5, mbar_f6, mbar_f7,
            mbar_e0, mbar_e1, mbar_e2, mbar_e3, mbar_e4, mbar_e5, mbar_e6, mbar_e7,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32x64_pb(
            acc, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0, col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_16x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_16x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS3, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_16x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS3, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_16x64_kernel(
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

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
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
    sA6 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB6 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA7 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB7 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((3072,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((16,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(81920)
    mb_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f0, mbar_f1 = mb_base, mb_base + cutlass.Uint32(8)
    mbar_f2, mbar_f3 = mb_base + cutlass.Uint32(16), mb_base + cutlass.Uint32(24)
    mbar_f4, mbar_f5 = mb_base + cutlass.Uint32(32), mb_base + cutlass.Uint32(40)
    mbar_f6, mbar_f7 = mb_base + cutlass.Uint32(48), mb_base + cutlass.Uint32(56)
    mbar_e0, mbar_e1 = mb_base + cutlass.Uint32(64), mb_base + cutlass.Uint32(72)
    mbar_e2, mbar_e3 = mb_base + cutlass.Uint32(80), mb_base + cutlass.Uint32(88)
    mbar_e4, mbar_e5 = mb_base + cutlass.Uint32(96), mb_base + cutlass.Uint32(104)
    mbar_e6, mbar_e7 = mb_base + cutlass.Uint32(112), mb_base + cutlass.Uint32(120)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f6, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f7, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e2, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e3, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e4, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e5, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e6, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e7, cutlass.Int32(64))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(2):
        it = s_mbar.iterator
        _mxfp8_ws_tma_producer_16x64_8stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sA6, sB6, sA7, sB7, sf_base,
            it, it + 1, it + 2, it + 3, it + 4, it + 5, it + 6, it + 7,
            mbar_f0, mbar_f1, mbar_f2, mbar_f3, mbar_f4, mbar_f5, mbar_f6, mbar_f7,
            mbar_e0, mbar_e1, mbar_e2, mbar_e3, mbar_e4, mbar_e5, mbar_e6, mbar_e7,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + (warp_id << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_16x64_8stage(
            smem_base, sf_base,
            mbar_f0, mbar_f1, mbar_f2, mbar_f3, mbar_f4, mbar_f5, mbar_f6, mbar_f7,
            mbar_e0, mbar_e1, mbar_e2, mbar_e3, mbar_e4, mbar_e5, mbar_e6, mbar_e7,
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
def dense_mxfp8_quant_16x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_16x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS3, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_16x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS3, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_splitk_96x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    m_pad: cutlass.Int32, split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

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
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (96, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(96), m_pad - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(28672 + 512) + sa_bytes

            gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2))
            gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
            gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2))
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

            sf0_a = sf_base
            sf0_b = sf_base + cutlass.Uint32(384)
            sf1_a = sf_base + cutlass.Uint32(896)
            sf1_b = sf_base + cutlass.Uint32(1280)

            empty_parity = cutlass.Int32(1)
            kp = kp_start
            kp_even_end = kp_end - cutlass.Int32(1)
            while kp < kp_even_end:
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf0_b, gSB_p, cutlass.Uint32(512), mbar_full_0)
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step

                kp1 = kp + cutlass.Int32(1)
                mbarrier_wait_u32(mbar_empty_1, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp1)], tAsA1, tma_bar_ptr=s_mbar_f1.iterator)
                cute.copy(tma_b, tBgB[(None, kp1)], tBsB1, tma_bar_ptr=s_mbar_f1.iterator)
                cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
                cp_async_bulk_1d(sf1_b, gSB_p, cutlass.Uint32(512), mbar_full_1)
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step

                empty_parity = empty_parity ^ cutlass.Int32(1)
                kp = kp + cutlass.Int32(2)

            if kp < kp_end:
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf0_b, gSB_p, cutlass.Uint32(512), mbar_full_0)
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        m_w_base = warp_m * cutlass.Int32(48)
        n_w_base = warp_n << cutlass.Int32(5)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        acc = cute.make_rmem_tensor(cute.make_layout((3, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
        acc.fill(0.0)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(384 + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(12288 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        st0 = smem_base
        st1 = smem_base + cutlass.Uint32(28672)
        sf0_a = sf_base + sf_a_off
        sf0_b = sf_base + sf_b_off
        sf1_a = sf_base + cutlass.Uint32(896) + sf_a_off
        sf1_b = sf_base + cutlass.Uint32(896) + sf_b_off

        full_parity = cutlass.Int32(0)
        kp = kp_start
        kp_even_end = kp_end - cutlass.Int32(1)
        while kp < kp_even_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sfa0 = lds32(sf0_a)
            sfa1 = lds32(sf0_a + cutlass.Uint32(64))
            sfa2 = lds32(sf0_a + cutlass.Uint32(128))
            sfb0 = lds32(sf0_b)
            sfb1 = lds32(sf0_b + cutlass.Uint32(32))
            sfb2 = lds32(sf0_b + cutlass.Uint32(64))
            sfb3 = lds32(sf0_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_96x128_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

            mbarrier_wait_u32(mbar_full_1, full_parity)
            sfa0 = lds32(sf1_a)
            sfa1 = lds32(sf1_a + cutlass.Uint32(64))
            sfa2 = lds32(sf1_a + cutlass.Uint32(128))
            sfb0 = lds32(sf1_b)
            sfb1 = lds32(sf1_b + cutlass.Uint32(32))
            sfb2 = lds32(sf1_b + cutlass.Uint32(64))
            sfb3 = lds32(sf1_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_96x128_bk128(st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc)

            full_parity = full_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(2)

        if kp < kp_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sfa0 = lds32(sf0_a)
            sfa1 = lds32(sf0_a + cutlass.Uint32(64))
            sfa2 = lds32(sf0_a + cutlass.Uint32(128))
            sfb0 = lds32(sf0_b)
            sfb1 = lds32(sf0_b + cutlass.Uint32(32))
            sfb2 = lds32(sf0_b + cutlass.Uint32(64))
            sfb3 = lds32(sf0_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_96x128_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _store_splitk_partials_bf16_32cols_mi(
            acc, 3, gP_base, slice_base, m0 + m_w_base, n0 + n_w_base, M, N, group, tid,
        )


@cute.jit
def dense_mxfp8_splitk_96x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    m_pad: cutlass.Int32, split_k: cutlass.Int32, swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (96, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_splitk_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_splitk_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_splitk_128x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    m_pad: cutlass.Int32, split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    s_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(65536)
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

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(7)

    total_kp = K >> cutlass.Int32(7)
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(128), m_pad - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(33280) + sa_bytes

            gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2))
            gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
            gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2))
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

            sf0_a = sf_base
            sf0_b = sf_base + cutlass.Uint32(512)
            sf1_a = sf_base + cutlass.Uint32(1024)
            sf1_b = sf_base + cutlass.Uint32(1536)

            empty_parity = cutlass.Int32(1)
            kp = kp_start
            kp_even_end = kp_end - cutlass.Int32(1)
            while kp < kp_even_end:
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf0_b, gSB_p, cutlass.Uint32(512), mbar_full_0)
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step

                kp1 = kp + cutlass.Int32(1)
                mbarrier_wait_u32(mbar_empty_1, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp1)], tAsA1, tma_bar_ptr=s_mbar_f1.iterator)
                cute.copy(tma_b, tBgB[(None, kp1)], tBsB1, tma_bar_ptr=s_mbar_f1.iterator)
                cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
                cp_async_bulk_1d(sf1_b, gSB_p, cutlass.Uint32(512), mbar_full_1)
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step

                empty_parity = empty_parity ^ cutlass.Int32(1)
                kp = kp + cutlass.Int32(2)

            if kp < kp_end:
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf0_b, gSB_p, cutlass.Uint32(512), mbar_full_0)
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        m_w_base = warp_m << cutlass.Int32(6)
        n_w_base = warp_n << cutlass.Int32(5)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
        acc.fill(0.0)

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

        st0 = smem_base
        st1 = smem_base + cutlass.Uint32(32768)
        sf0_a = sf_base + sf_a_off
        sf0_b = sf_base + sf_b_off
        sf1_a = sf_base + cutlass.Uint32(1024) + sf_a_off
        sf1_b = sf_base + cutlass.Uint32(1024) + sf_b_off

        full_parity = cutlass.Int32(0)
        kp = kp_start
        kp_even_end = kp_end - cutlass.Int32(1)
        while kp < kp_even_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sfa0 = lds32(sf0_a)
            sfa1 = lds32(sf0_a + cutlass.Uint32(64))
            sfa2 = lds32(sf0_a + cutlass.Uint32(128))
            sfa3 = lds32(sf0_a + cutlass.Uint32(192))
            sfb0 = lds32(sf0_b)
            sfb1 = lds32(sf0_b + cutlass.Uint32(32))
            sfb2 = lds32(sf0_b + cutlass.Uint32(64))
            sfb3 = lds32(sf0_b + cutlass.Uint32(96))
            _compute_stage_128x128_bk128_contig(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

            mbarrier_wait_u32(mbar_full_1, full_parity)
            sfa0 = lds32(sf1_a)
            sfa1 = lds32(sf1_a + cutlass.Uint32(64))
            sfa2 = lds32(sf1_a + cutlass.Uint32(128))
            sfa3 = lds32(sf1_a + cutlass.Uint32(192))
            sfb0 = lds32(sf1_b)
            sfb1 = lds32(sf1_b + cutlass.Uint32(32))
            sfb2 = lds32(sf1_b + cutlass.Uint32(64))
            sfb3 = lds32(sf1_b + cutlass.Uint32(96))
            _compute_stage_128x128_bk128_contig(st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc)

            full_parity = full_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(2)

        if kp < kp_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sfa0 = lds32(sf0_a)
            sfa1 = lds32(sf0_a + cutlass.Uint32(64))
            sfa2 = lds32(sf0_a + cutlass.Uint32(128))
            sfa3 = lds32(sf0_a + cutlass.Uint32(192))
            sfb0 = lds32(sf0_b)
            sfb1 = lds32(sf0_b + cutlass.Uint32(32))
            sfb2 = lds32(sf0_b + cutlass.Uint32(64))
            sfb3 = lds32(sf0_b + cutlass.Uint32(96))
            _compute_stage_128x128_bk128_contig(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _store_splitk_partials_bf16_32cols_mi(
            acc, 4, gP_base, slice_base, m0 + m_w_base, n0 + n_w_base, M, N, group, tid,
        )


@cute.jit
def dense_mxfp8_splitk_128x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    m_pad: cutlass.Int32, split_k: cutlass.Int32, swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_splitk_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_splitk_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_splitk_reduce_bf16p_kernel(
    partials_u16: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    """BF16-partial Split-K reducer (1x ldg128_nc per slice = 50% traffic & 50% loads vs FP32 partials)."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    mn = cutlass.Int64(M) * cutlass.Int64(N)
    mn_octs = mn >> cutlass.Int64(3)
    mn_bytes = cutlass.Uint64(mn << cutlass.Int64(1))
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    gP_base = cutlass.Uint64(partials_u16.iterator.toint())
    gD_base = cutlass.Uint64(D_u16.iterator.toint())
    has_epi = has_bias | has_res | act_code
    t = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    while t < mn_octs:
        idx = t << cutlass.Int64(3)
        p_ptr = gP_base + cutlass.Uint64(idx << cutlass.Int64(1))
        acc0 = cutlass.Float32(0.0)
        acc1 = cutlass.Float32(0.0)
        acc2 = cutlass.Float32(0.0)
        acc3 = cutlass.Float32(0.0)
        acc4 = cutlass.Float32(0.0)
        acc5 = cutlass.Float32(0.0)
        acc6 = cutlass.Float32(0.0)
        acc7 = cutlass.Float32(0.0)
        if split_k == cutlass.Int32(4):
            p1_ptr = p_ptr + mn_bytes
            p2_ptr = p1_ptr + mn_bytes
            p3_ptr = p2_ptr + mn_bytes
            a0, a1, a2, a3 = ldg128_nc(p_ptr)
            b0, b1, b2, b3 = ldg128_nc(p1_ptr)
            c0, c1, c2, c3 = ldg128_nc(p2_ptr)
            d0, d1, d2, d3 = ldg128_nc(p3_ptr)
            x0, x1 = unpack_bf16x2_to_f32_pair(a0)
            x2, x3 = unpack_bf16x2_to_f32_pair(a1)
            x4, x5 = unpack_bf16x2_to_f32_pair(a2)
            x6, x7 = unpack_bf16x2_to_f32_pair(a3)
            y0, y1 = unpack_bf16x2_to_f32_pair(b0)
            y2, y3 = unpack_bf16x2_to_f32_pair(b1)
            y4, y5 = unpack_bf16x2_to_f32_pair(b2)
            y6, y7 = unpack_bf16x2_to_f32_pair(b3)
            acc0, acc1 = add_rn_f32x2(x0, x1, y0, y1)
            acc2, acc3 = add_rn_f32x2(x2, x3, y2, y3)
            acc4, acc5 = add_rn_f32x2(x4, x5, y4, y5)
            acc6, acc7 = add_rn_f32x2(x6, x7, y6, y7)
            y0, y1 = unpack_bf16x2_to_f32_pair(c0)
            y2, y3 = unpack_bf16x2_to_f32_pair(c1)
            y4, y5 = unpack_bf16x2_to_f32_pair(c2)
            y6, y7 = unpack_bf16x2_to_f32_pair(c3)
            acc0, acc1 = add_rn_f32x2(acc0, acc1, y0, y1)
            acc2, acc3 = add_rn_f32x2(acc2, acc3, y2, y3)
            acc4, acc5 = add_rn_f32x2(acc4, acc5, y4, y5)
            acc6, acc7 = add_rn_f32x2(acc6, acc7, y6, y7)
            y0, y1 = unpack_bf16x2_to_f32_pair(d0)
            y2, y3 = unpack_bf16x2_to_f32_pair(d1)
            y4, y5 = unpack_bf16x2_to_f32_pair(d2)
            y6, y7 = unpack_bf16x2_to_f32_pair(d3)
            acc0, acc1 = add_rn_f32x2(acc0, acc1, y0, y1)
            acc2, acc3 = add_rn_f32x2(acc2, acc3, y2, y3)
            acc4, acc5 = add_rn_f32x2(acc4, acc5, y4, y5)
            acc6, acc7 = add_rn_f32x2(acc6, acc7, y6, y7)
        elif split_k == cutlass.Int32(2):
            p1_ptr = p_ptr + mn_bytes
            a0, a1, a2, a3 = ldg128_nc(p_ptr)
            b0, b1, b2, b3 = ldg128_nc(p1_ptr)
            x0, x1 = unpack_bf16x2_to_f32_pair(a0)
            x2, x3 = unpack_bf16x2_to_f32_pair(a1)
            x4, x5 = unpack_bf16x2_to_f32_pair(a2)
            x6, x7 = unpack_bf16x2_to_f32_pair(a3)
            y0, y1 = unpack_bf16x2_to_f32_pair(b0)
            y2, y3 = unpack_bf16x2_to_f32_pair(b1)
            y4, y5 = unpack_bf16x2_to_f32_pair(b2)
            y6, y7 = unpack_bf16x2_to_f32_pair(b3)
            acc0, acc1 = add_rn_f32x2(x0, x1, y0, y1)
            acc2, acc3 = add_rn_f32x2(x2, x3, y2, y3)
            acc4, acc5 = add_rn_f32x2(x4, x5, y4, y5)
            acc6, acc7 = add_rn_f32x2(x6, x7, y6, y7)
        else:
            s = cutlass.Int32(0)
            while s < split_k:
                u0, u1, u2, u3 = ldg128_nc(p_ptr)
                v0, v1 = unpack_bf16x2_to_f32_pair(u0)
                v2, v3 = unpack_bf16x2_to_f32_pair(u1)
                v4, v5 = unpack_bf16x2_to_f32_pair(u2)
                v6, v7 = unpack_bf16x2_to_f32_pair(u3)
                acc0, acc1 = add_rn_f32x2(acc0, acc1, v0, v1)
                acc2, acc3 = add_rn_f32x2(acc2, acc3, v2, v3)
                acc4, acc5 = add_rn_f32x2(acc4, acc5, v4, v5)
                acc6, acc7 = add_rn_f32x2(acc6, acc7, v6, v7)
                p_ptr = p_ptr + mn_bytes
                s = s + cutlass.Int32(1)

        if has_epi != cutlass.Int32(0):
            col = cutlass.Int32(0)
            if has_bias != cutlass.Int32(0):
                col = cutlass.Int32(idx % cutlass.Int64(N))
            b0 = cutlass.Float32(0.0)
            b1 = cutlass.Float32(0.0)
            b2 = cutlass.Float32(0.0)
            b3 = cutlass.Float32(0.0)
            b4 = cutlass.Float32(0.0)
            b5 = cutlass.Float32(0.0)
            b6 = cutlass.Float32(0.0)
            b7 = cutlass.Float32(0.0)
            if has_bias != cutlass.Int32(0):
                b0 = bf16_u16_to_f32(bias_u16[col])
                b1 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(1)])
                b2 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(2)])
                b3 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(3)])
                b4 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(4)])
                b5 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(5)])
                b6 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(6)])
                b7 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(7)])
            r0 = cutlass.Float32(0.0)
            r1 = cutlass.Float32(0.0)
            r2 = cutlass.Float32(0.0)
            r3 = cutlass.Float32(0.0)
            r4 = cutlass.Float32(0.0)
            r5 = cutlass.Float32(0.0)
            r6 = cutlass.Float32(0.0)
            r7 = cutlass.Float32(0.0)
            if has_res != cutlass.Int32(0):
                r0 = bf16_u16_to_f32(res_u16[idx])
                r1 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(1)])
                r2 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(2)])
                r3 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(3)])
                r4 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(4)])
                r5 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(5)])
                r6 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(6)])
                r7 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(7)])
            acc0, acc1 = apply_dense_epilogue_pair(acc0, acc1, has_bias, b0, b1, has_res, r0, r1, act_code)
            acc2, acc3 = apply_dense_epilogue_pair(acc2, acc3, has_bias, b2, b3, has_res, r2, r3, act_code)
            acc4, acc5 = apply_dense_epilogue_pair(acc4, acc5, has_bias, b4, b5, has_res, r4, r5, act_code)
            acc6, acc7 = apply_dense_epilogue_pair(acc6, acc7, has_bias, b6, b7, has_res, r6, r7, act_code)

        p0 = f32x2_to_bf16x2(acc0, acc1)
        p1 = f32x2_to_bf16x2(acc2, acc3)
        p2 = f32x2_to_bf16x2(acc4, acc5)
        p3 = f32x2_to_bf16x2(acc6, acc7)
        stg128_u32(gD_base + cutlass.Uint64(idx << cutlass.Int64(1)), p0, p1, p2, p3)
        t = t + stride


@cute.jit
def dense_splitk_reduce_bf16p_sm120(
    partials_u16: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_splitk_reduce_bf16p_kernel(
            partials_u16, bias_u16, res_u16, D_u16,
            M, N, split_k, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _dense_splitk_reduce_bf16p_kernel(
            partials_u16, bias_u16, res_u16, D_u16,
            M, N, split_k, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def _dense_splitk_reduce_quant_bf16p_kernel(
    partials_u16: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    mn = cutlass.Int64(M) * cutlass.Int64(N)
    mn_bytes = cutlass.Uint64(mn << cutlass.Int64(1))
    total_chunks = cutlass.Int64(m_pad) * cutlass.Int64(N >> cutlass.Int32(3))
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    gP_base = cutlass.Uint64(partials_u16.iterator.toint())
    gQ_base = cutlass.Uint64(out_q_u8.iterator.toint())
    has_epi = has_bias | act_code
    t_base = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx & ~cutlass.Int32(31))

    while t_base < total_chunks:
        t = t_base + cutlass.Int64(lane)
        in_range = t < total_chunks
        e = t << cutlass.Int64(3)
        m = cutlass.Int32(0)
        n = cutlass.Int32(0)
        if in_range:
            m = cutlass.Int32(e // cutlass.Int64(N))
            n = cutlass.Int32(e - cutlass.Int64(m) * cutlass.Int64(N))

        f = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        f.fill(0.0)

        if in_range and m < M:
            p_ptr = gP_base + cutlass.Uint64(e << cutlass.Int64(1))
            s = cutlass.Int32(0)
            while s < split_k:
                u0, u1, u2, u3 = ldg128_nc(p_ptr)
                v0, v1 = unpack_bf16x2_to_f32_pair(u0)
                v2, v3 = unpack_bf16x2_to_f32_pair(u1)
                v4, v5 = unpack_bf16x2_to_f32_pair(u2)
                v6, v7 = unpack_bf16x2_to_f32_pair(u3)
                f[0], f[1] = add_rn_f32x2(f[0], f[1], v0, v1)
                f[2], f[3] = add_rn_f32x2(f[2], f[3], v2, v3)
                f[4], f[5] = add_rn_f32x2(f[4], f[5], v4, v5)
                f[6], f[7] = add_rn_f32x2(f[6], f[7], v6, v7)
                p_ptr = p_ptr + mn_bytes
                s = s + cutlass.Int32(1)
            for j in cutlass.range_constexpr(4):
                v0 = f[2 * j]
                v1 = f[2 * j + 1]
                if has_epi != cutlass.Int32(0):
                    b0 = cutlass.Float32(0.0)
                    b1 = cutlass.Float32(0.0)
                    if has_bias != cutlass.Int32(0):
                        b0 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(2 * j)])
                        b1 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(2 * j + 1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        v0, v1, has_bias, b0, b1,
                        cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                        act_code,
                    )
                r0, r1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(v0, v1))
                f[2 * j] = r0
                f[2 * j + 1] = r1

        sync_warp()
        c0, c1, byte_v = quantize_8f32_to_fp8x8(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7])
        if in_range and m < M:
            stg64_u32(gQ_base + cutlass.Uint64(e), c0, c1)
        sync_warp()
        word = gather_scale_word_16lanes(byte_v)
        if in_range and (lane & cutlass.Int32(15)) == cutlass.Int32(0):
            kp = cutlass.Int64(n >> cutlass.Int32(7))
            sf_val = cutlass.Int32(0)
            if m < M:
                sf_val = cutlass.Int32(word)
            out_sf_i32[kp * cutlass.Int64(m_pad) + cutlass.Int64(m)] = sf_val
        t_base = t_base + stride


@cute.jit
def dense_splitk_reduce_quant_bf16p_sm120(
    partials_u16: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_splitk_reduce_quant_bf16p_kernel(
            partials_u16, bias_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, has_bias, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _dense_splitk_reduce_quant_bf16p_kernel(
            partials_u16, bias_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, has_bias, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
