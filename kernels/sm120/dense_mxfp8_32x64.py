"""SM120 Dense MXFP8 32x64 (BK=64 & BK=128) BF16/Quant kernels."""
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
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue_gated
from .dense_mxfp8_epi import (
    _THREADS_WS5,
    _epilogue_reg_bf16_32x64_pb,
    _epilogue_reg_quant_32x64_pb,
    _mma_row4_1d,
    _prefetch_bias_4x_u32,
)
from .dense_mxfp8_64x64 import (
    _mxfp8_ws_tma_consumer_32x64_6stage,
    _mxfp8_ws_tma_producer_32x64_6stage,
)

# Pass 3 Polish Kernels:
#   - dense_mxfp8_{bf16,quant}_16x64_sm120: 8-stage WS 2D TMA 16x64x128 (1x2 math + 1 TMA, 83.1 KiB, 1 CTA/SM)
#   - dense_mxfp8_splitk_96x128_sm120:      2-stage WS 2D TMA 96x128x128  (2x4 math + 1 TMA, MI=3) -> BF16 partials
#   - dense_mxfp8_splitk_128x128_sm120:     2-stage WS 2D TMA 128x128x128 (2x4 math + 1 TMA, MI=4) -> BF16 partials
#   - dense_splitk_reduce_{bf16p,quant_bf16p}_sm120: 1x ldg128_nc/slice BF16-partial Split-K reducers
# =============================================================================

@cute.jit
def _mxfp8_compute_stage_16x64_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """16 QMMA.SF.16832/warp over Swizzle<3,4,3> 16x64x128 stage; early mbar_empty!"""
    a0, a1, a2, a3 = ldmatrix_x4(stage_base + ldA_off0)
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        _mma_row4_1d(
            acc, a0, a1, a2, a3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa0, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a0, a1, a2, a3 = ldmatrix_x4(stage_base + ldA_nxt)
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_1d(
        acc, a0, a1, a2, a3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa0, sfb0, sfb1, sfb2, sfb3, 3,
    )


@cute.jit
def _mxfp8_prod_16x64_step(
    tma_a, tAgA, tAsA,
    tma_b, tBgB, tBsB,
    sf_a: cutlass.Uint32, sf_b: cutlass.Uint32,
    gSA_p: cutlass.Uint64, gSB_p: cutlass.Uint64,
    sa_bytes: cutlass.Uint32, tx_bytes: cutlass.Uint32,
    mbar_full_ptr, mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32, empty_parity: cutlass.Int32,
    kp: cutlass.Int32,
):
    mbarrier_wait_u32(mbar_empty, empty_parity)
    mbarrier_arrive_expect_tx_u32(mbar_full, tx_bytes)
    cute.copy(tma_a, tAgA[(None, kp)], tAsA, tma_bar_ptr=mbar_full_ptr)
    cute.copy(tma_b, tBgB[(None, kp)], tBsB, tma_bar_ptr=mbar_full_ptr)
    cp_async_bulk_1d(sf_a, gSA_p, sa_bytes, mbar_full)
    cp_async_bulk_1d(sf_b, gSB_p, cutlass.Uint32(256), mbar_full)


@cute.jit
def _mxfp8_cons_16x64_step(
    st_base: cutlass.Uint32,
    sf_a: cutlass.Uint32,
    sf_b: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    full_parity: cutlass.Int32,
    acc: cute.Tensor,
):
    mbarrier_wait_u32(mbar_full, full_parity)
    sfa0 = lds32(sf_a)
    sfb0 = lds32(sf_b)
    sfb1 = lds32(sf_b + cutlass.Uint32(32))
    sfb2 = lds32(sf_b + cutlass.Uint32(64))
    sfb3 = lds32(sf_b + cutlass.Uint32(96))
    _mxfp8_compute_stage_16x64_bk128(
        st_base, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty, acc,
    )


@cute.jit
def _mxfp8_ws_tma_producer_32x64_bk128_6stage(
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
    mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, mbar_f3_ptr, mbar_f4_ptr, mbar_f5_ptr,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32, mbar_f2: cutlass.Uint32,
    mbar_f3: cutlass.Uint32, mbar_f4: cutlass.Uint32, mbar_f5: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32, mbar_e2: cutlass.Uint32,
    mbar_e3: cutlass.Uint32, mbar_e4: cutlass.Uint32, mbar_e5: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    """6-stage 32x64x128 WS-TMA producer (128B full-cache-line TMA + 1D bulk scales, 768-K in flight)."""
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (32, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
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
        tx_bytes = cutlass.Uint32(12544) + sa_bytes  # 4096 (sA) + 8192 (sB) + 256 (sB_sf) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(5) < total_kp:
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
            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(6)

        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f0_ptr, mbar_f0, mbar_e0, empty_parity, kp)
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            kp = kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f1_ptr, mbar_f1, mbar_e1, empty_parity, kp)
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            kp = kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f2_ptr, mbar_f2, mbar_e2, empty_parity, kp)
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            kp = kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA3, tma_b, tBgB, tBsB3, sf_base + cutlass.Uint32(1152), sf_base + cutlass.Uint32(1280), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f3_ptr, mbar_f3, mbar_e3, empty_parity, kp)
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            kp = kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA4, tma_b, tBgB, tBsB4, sf_base + cutlass.Uint32(1536), sf_base + cutlass.Uint32(1664), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f4_ptr, mbar_f4, mbar_e4, empty_parity, kp)


@cute.jit
def _mxfp8_ws_tma_consumer_32x64_bk128_6stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32, mbar_f2: cutlass.Uint32,
    mbar_f3: cutlass.Uint32, mbar_f4: cutlass.Uint32, mbar_f5: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32, mbar_e2: cutlass.Uint32,
    mbar_e3: cutlass.Uint32, mbar_e4: cutlass.Uint32, mbar_e5: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..3 (2x2 layout, 16x32/warp) 6-stage BK=128 consumer reusing _mxfp8_cons_16x64_step."""
    warp_m = warp_id >> cutlass.Int32(1)
    warp_n = warp_id & cutlass.Int32(1)

    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(4)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a = sf_base + cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b = sf_base + cutlass.Uint32(128 + (lb_row << cutlass.Int32(2)))

    a_row0 = (warp_m << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
    ldB_off0 = cutlass.Uint32(4096 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(5) < total_kp:
        _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(12288), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(24576), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(36864), sf_a + cutlass.Uint32(1152), sf_b + cutlass.Uint32(1152), ldA_off0, ldB_off0, mbar_f3, mbar_e3, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(49152), sf_a + cutlass.Uint32(1536), sf_b + cutlass.Uint32(1536), ldA_off0, ldB_off0, mbar_f4, mbar_e4, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(61440), sf_a + cutlass.Uint32(1920), sf_b + cutlass.Uint32(1920), ldA_off0, ldB_off0, mbar_f5, mbar_e5, full_parity, acc)
        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(6)

    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(12288), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(24576), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(36864), sf_a + cutlass.Uint32(1152), sf_b + cutlass.Uint32(1152), ldA_off0, ldB_off0, mbar_f3, mbar_e3, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(49152), sf_a + cutlass.Uint32(1536), sf_b + cutlass.Uint32(1536), ldA_off0, ldB_off0, mbar_f4, mbar_e4, full_parity, acc)

    return acc

# 4. dense_mxfp8_bf16_32x64_sm120 (6-stage WS 2D TMA 32x64x64 + 1D TMA scales -> BF16)
# =============================================================================

@cute.kernel
def _dense_mxfp8_bf16_32x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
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
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1152,)), byte_alignment=128)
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
    smem_base = sf_base - cutlass.Uint32(36864)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_4_ptr = s_mbar_f4.iterator
    mbar_full_5_ptr = s_mbar_f5.iterator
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

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_32x64_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x64_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32x64_pb(
            acc, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_32x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 64),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 64),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_32x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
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
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1152,)), byte_alignment=128)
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
    smem_base = sf_base - cutlass.Uint32(36864)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_4_ptr = s_mbar_f4.iterator
    mbar_full_5_ptr = s_mbar_f5.iterator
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

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_32x64_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x64_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32x64_pb(
            acc, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_32x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 64),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 64),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


# =============================================================================

# 4b. dense_mxfp8_bf16_32x64_bk128_sm120 (6-stage WS 2D TMA 32x64x128 + 1D TMA scales -> BF16)
# =============================================================================

@cute.kernel
def _dense_mxfp8_bf16_32x64_bk128_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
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
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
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
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_4_ptr = s_mbar_f4.iterator
    mbar_full_5_ptr = s_mbar_f5.iterator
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

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_32x64_bk128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x64_bk128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32x64_pb(
            acc, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_32x64_bk128_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 128),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_32x64_bk128_kernel(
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
        _dense_mxfp8_bf16_32x64_bk128_kernel(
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
def _dense_mxfp8_quant_32x64_bk128_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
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
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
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
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_4_ptr = s_mbar_f4.iterator
    mbar_full_5_ptr = s_mbar_f5.iterator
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

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_32x64_bk128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x64_bk128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32x64_pb(
            acc, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_32x64_bk128_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 128),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_32x64_bk128_kernel(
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
        _dense_mxfp8_quant_32x64_bk128_kernel(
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
