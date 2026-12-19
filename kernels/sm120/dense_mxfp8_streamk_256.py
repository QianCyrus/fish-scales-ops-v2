"""SM120 Dense MXFP8 persistent 256x128 & 128x64 Split-K WS-TMA engines."""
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
    sts32,
    swizzle_tile_mn,
)
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue_gated
from .dense_mxfp8_epi import (
    _THREADS_WS9,
    _epilogue_reg_bf16_32cols_mi,
    _store_splitk_partials_bf16_32cols_mi,
)
from .dense_mxfp8_splitk64 import (
    _mxfp8_ws_tma_consumer_128x64_2stage,
    _mxfp8_ws_tma_producer_128x64_2stage,
)
from .dense_mxfp8_streamk_128 import (
    _mma_row4_160,
    _sk_decode_cta_range,
    _sk_reduce_peers,
    _sk_store_partials,
)

@cute.jit
def _compute_stage_256x128_bk64(
    stage_base: cutlass.Uint32,
    ldAB_off0: cutlass.Uint32,
    sf_s: cutlass.Uint32,
    sf_ab_off: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
    b_lo: int,
    b_hi: int,
):
    """64 QMMA.SF.16832/warp over 256x128x64 Swizzle<2,4,3> (16 LDSM -> 4.0 QMMA/LDSM, zero spills!)."""
    ldA_off0 = ldAB_off0 & cutlass.Uint32(0xFFFF)
    ldB_off0 = ldAB_off0 >> cutlass.Uint32(16)
    sfa_p = sf_s + (sf_ab_off & cutlass.Uint32(0xFFFF))
    sfb_p = sf_s + (sf_ab_off >> cutlass.Uint32(16))
    sfa0 = lds32(sfa_p)
    sfa1 = lds32(sfa_p + cutlass.Uint32(64))
    sfa2 = lds32(sfa_p + cutlass.Uint32(128))
    sfa3 = lds32(sfa_p + cutlass.Uint32(192))
    sfb0 = lds32(sfb_p)
    sfb1 = lds32(sfb_p + cutlass.Uint32(32))
    sfb2 = lds32(sfb_p + cutlass.Uint32(64))
    sfb3 = lds32(sfb_p + cutlass.Uint32(96))

    ldA1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB1 = ldB_off0 ^ cutlass.Uint32(32)

    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    a3_0, a3_1, a3_2, a3_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(3072))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(1024))

    _mma_row4_160(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_lo)
    _mma_row4_160(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_lo)
    _mma_row4_160(acc, 2, 0, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_lo)
    _mma_row4_160(acc, 3, 0, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_lo)

    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(3072))
    sfb0 = lds32(sfb_p + cutlass.Uint32(128))
    sfb1 = lds32(sfb_p + cutlass.Uint32(160))
    sfb2 = lds32(sfb_p + cutlass.Uint32(192))
    sfb3 = lds32(sfb_p + cutlass.Uint32(224))

    _mma_row4_160(acc, 0, 4, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_lo)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA1)
    _mma_row4_160(acc, 1, 4, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_lo)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(1024))
    _mma_row4_160(acc, 2, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_lo)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(2048))
    _mma_row4_160(acc, 3, 4, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_lo)
    a3_0, a3_1, a3_2, a3_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(3072))

    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB1)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB1 + cutlass.Uint32(1024))
    sfb0 = lds32(sfb_p)
    sfb1 = lds32(sfb_p + cutlass.Uint32(32))
    sfb2 = lds32(sfb_p + cutlass.Uint32(64))
    sfb3 = lds32(sfb_p + cutlass.Uint32(96))

    _mma_row4_160(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 2, 0, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 3, 0, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_hi)

    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB1 + cutlass.Uint32(2048))
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB1 + cutlass.Uint32(3072))
    sfb0 = lds32(sfb_p + cutlass.Uint32(128))
    sfb1 = lds32(sfb_p + cutlass.Uint32(160))
    sfb2 = lds32(sfb_p + cutlass.Uint32(192))
    sfb3 = lds32(sfb_p + cutlass.Uint32(224))

    # Issue #11 MANDATORY: ALL ldmatrix_x4 & lds32 done -> release stage 16 QMMAs early!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_160(acc, 0, 4, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 1, 4, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 2, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 3, 4, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_hi)


@cute.jit
def _p3_8w_prod_step(
    tma_a, mA_tma, tma_b, mB_tma,
    sA0, sB0, sA1, sB1, sA2, sB2,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr,
    smem_base: cutlass.Uint32,
    m_pad: cutlass.Int32, N: cutlass.Int32,
    tiles_m: cutlass.Int32, tiles_n: cutlass.Int32,
    total_kp: cutlass.Int32, swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32, gdim: cutlass.Int32,
    stage: cutlass.Int32, empty_par: cutlass.Int32, need_wait: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Single-step cross-tile TMA producer (convergent Warp 0, zero division in hot path!)."""
    sf_base = smem_base + cutlass.Uint32(73728)
    mbar_f0 = smem_base + cutlass.Uint32(78336)
    mbar_e0 = smem_base + cutlass.Uint32(78360)
    pstate_base = smem_base + cutlass.Uint32(78464)
    p_done = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(32)))
    if p_done == cutlass.Int32(0):
        p_tile_id = cutlass.Int32(lds32(pstate_base))
        p_sk_idx = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(4)))
        p_kp = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(8)))
        p_kp_hi = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(12)))
        p_sub = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(16)))
        p_tm = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(20)))
        p_tn = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(24)))
        p_sf = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(28)))
        p_sk_kp = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(48)))
        p_sk_rem = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(52)))

        if p_kp >= p_kp_hi:
            p_work = p_tile_id
            if p_tile_id < dp_tiles:
                p_kp = cutlass.Int32(0)
                p_kp_hi = total_kp
                p_tile_id = p_tile_id + gdim
            elif p_sk_rem > cutlass.Int32(0):
                p_kp = p_sk_kp
                p_kp_hi = p_kp + p_sk_rem
                if p_kp_hi > total_kp:
                    p_kp_hi = total_kp
                p_work = dp_tiles + p_sk_idx
                p_sk_rem = p_sk_rem - (p_kp_hi - p_kp)
                p_sk_idx = p_sk_idx + cutlass.Int32(1)
                p_sk_kp = cutlass.Int32(0)
            else:
                p_done = cutlass.Int32(1)
            if p_done == cutlass.Int32(0):
                p_tm, p_tn = swizzle_tile_mn(p_work, tiles_m, tiles_n, swizzle_log2)
                p_sub = cutlass.Int32(0)

        if p_done == cutlass.Int32(0):
            mf = mbar_f0 + cutlass.Uint32(stage << cutlass.Int32(3))
            if need_wait != cutlass.Int32(0):
                me = mbar_e0 + cutlass.Uint32(stage << cutlass.Int32(3))
                mbarrier_wait_u32(me, empty_par)
            k_blk = (p_kp << cutlass.Int32(1)) + p_sub
            gA_tile = cute.local_tile(mA_tma, (256, 64), (p_tm, None))
            gB_tile = cute.local_tile(mB_tma, (128, 64), (p_tn, None))

            tx_bytes = cutlass.Uint32(24576)
            sa_bytes = cutlass.Uint32(0)
            p_m0 = p_tm << cutlass.Int32(8)
            p_n0 = p_tn << cutlass.Int32(7)
            if p_sub == cutlass.Int32(0):
                sa_rows = min_i32(cutlass.Int32(256), m_pad - p_m0)
                sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
                tx_bytes = cutlass.Uint32(24576 + 512) + sa_bytes
            if lane == cutlass.Int32(0):
                mbarrier_arrive_expect_tx_u32(mf, tx_bytes)
            cute.arch.sync_warp()
            if stage == cutlass.Int32(0):
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f0_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f0_ptr)
            elif stage == cutlass.Int32(1):
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f1_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f1_ptr)
            else:
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f2_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f2_ptr)
            if p_sub == cutlass.Int32(0):
                if lane == cutlass.Int32(0):
                    sf_s = sf_base + cutlass.Uint32(p_sf * cutlass.Int32(1536))
                    gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(p_kp) * cutlass.Int64(m_pad) + cutlass.Int64(p_m0)) << cutlass.Int64(2))
                    gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(p_kp) * cutlass.Int64(N) + cutlass.Int64(p_n0)) << cutlass.Int64(2))
                    cp_async_bulk_1d(sf_s, gSA_p, sa_bytes, mf)
                    cp_async_bulk_1d(sf_s + cutlass.Uint32(1024), gSB_p, cutlass.Uint32(512), mf)
                p_sub = cutlass.Int32(1)
            else:
                p_sub = cutlass.Int32(0)
                p_kp = p_kp + cutlass.Int32(1)
                p_sf = p_sf + cutlass.Int32(1)
                if p_sf == cutlass.Int32(3):
                    p_sf = cutlass.Int32(0)

        cute.arch.sync_warp()
        if lane == cutlass.Int32(0):
            sts32(pstate_base, cutlass.Uint32(p_tile_id))
            sts32(pstate_base + cutlass.Uint32(4), cutlass.Uint32(p_sk_idx))
            sts32(pstate_base + cutlass.Uint32(8), cutlass.Uint32(p_kp))
            sts32(pstate_base + cutlass.Uint32(12), cutlass.Uint32(p_kp_hi))
            sts32(pstate_base + cutlass.Uint32(16), cutlass.Uint32(p_sub))
            sts32(pstate_base + cutlass.Uint32(20), cutlass.Uint32(p_tm))
            sts32(pstate_base + cutlass.Uint32(24), cutlass.Uint32(p_tn))
            sts32(pstate_base + cutlass.Uint32(28), cutlass.Uint32(p_sf))
            sts32(pstate_base + cutlass.Uint32(32), cutlass.Uint32(p_done))
            sts32(pstate_base + cutlass.Uint32(48), cutlass.Uint32(p_sk_kp))
            sts32(pstate_base + cutlass.Uint32(52), cutlass.Uint32(p_sk_rem))
        cute.arch.sync_warp()


@cute.kernel
def _dense_mxfp8_bf16_256x128_kernel(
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

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((256, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((4608,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((6,)), byte_alignment=128)
    s_pstate = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((32,)), byte_alignment=128)

    smem_base = cutlass.Uint32(s_sf.iterator.toint()) - cutlass.Uint32(73728)
    mbar_f0_ptr = s_mbar.iterator
    mbar_f1_ptr = s_mbar.iterator + 1
    mbar_f2_ptr = s_mbar.iterator + 2

    tiles_m = (M + cutlass.Int32(255)) >> cutlass.Int32(8)
    tiles_n = N >> cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbar_f0_i = smem_base + cutlass.Uint32(78336)
        mbar_e0_i = smem_base + cutlass.Uint32(78360)
        pstate_i = smem_base + cutlass.Uint32(78464)
        for i in cutlass.range_constexpr(3):
            mbarrier_init_u32(mbar_f0_i + cutlass.Uint32(i * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_e0_i + cutlass.Uint32(i * 8), cutlass.Int32(256))
        fence_mbarrier_init_release()
        rank = (gdim - cutlass.Int32(1)) - bidx
        iter_start, iter_end, base_iters, extra = _sk_decode_cta_range(
            sk_tiles, total_kp, gdim, rank, sk_p0, sk_p1, sk_p2, sk_p3,
        )
        sk_idx0 = iter_start // total_kp
        sk_kp0 = iter_start - sk_idx0 * total_kp
        sk_rem0 = iter_end - iter_start
        # Producer state [0..14]
        sts32(pstate_i, cutlass.Uint32(bidx))
        sts32(pstate_i + cutlass.Uint32(4), cutlass.Uint32(sk_idx0))
        sts32(pstate_i + cutlass.Uint32(8), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(12), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(16), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(20), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(24), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(28), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(32), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(48), cutlass.Uint32(sk_kp0))
        sts32(pstate_i + cutlass.Uint32(52), cutlass.Uint32(sk_rem0))
        # Consumer outer-loop state [16..23] (SMEM-backed -> 0 live outer regs across inner MMA!)
        sts32(pstate_i + cutlass.Uint32(64), cutlass.Uint32(bidx))
        sts32(pstate_i + cutlass.Uint32(68), cutlass.Uint32(sk_idx0))
        sts32(pstate_i + cutlass.Uint32(72), cutlass.Uint32(sk_kp0))
        sts32(pstate_i + cutlass.Uint32(76), cutlass.Uint32(sk_rem0))
        # Read-only Stream-K constants [24..27] (16B-aligned, disjoint from Warp-0 mutable pstate [0..15]!)
        sts32(pstate_i + cutlass.Uint32(96), cutlass.Uint32(rank))
        sts32(pstate_i + cutlass.Uint32(100), cutlass.Uint32(base_iters))
        sts32(pstate_i + cutlass.Uint32(104), cutlass.Uint32(extra))
        sts32(pstate_i + cutlass.Uint32(108), cutlass.Uint32(iter_end))
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    # Prologue: Warp 0 (convergent!) prefetches up to 3 BK=64 stages (0, 1, 2) immediately!
    if warp_id == cutlass.Int32(0):
        s_init = cutlass.Int32(0)
        while s_init < cutlass.Int32(3):
            _p3_8w_prod_step(
                tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                SA_i32, SB_i32,
                mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                m_pad, N, tiles_m, tiles_n,
                total_kp, swizzle_log2, dp_tiles, gdim,
                s_init, cutlass.Int32(0), cutlass.Int32(0), lane,
            )
            s_init = s_init + cutlass.Int32(1)

    m_w_0 = (warp_id >> cutlass.Int32(1)) << cutlass.Int32(6)
    n_w_0 = (warp_id & cutlass.Int32(1)) << cutlass.Int32(6)
    grp_0 = lane >> cutlass.Int32(2)

    la_row = m_w_0 + grp_0 + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = n_w_0 + grp_0
    sf_ab_off = cutlass.Uint32((la_row << cutlass.Int32(2)) | ((1024 + (lb_row << cutlass.Int32(2))) << cutlass.Int32(16)))

    a_row0 = m_w_0 + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ ((a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldA_0 = (a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4))

    b_row0 = n_w_0 + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldB_0 = 16384 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4))
    ldAB_off0 = cutlass.Uint32(ldA_0 | (ldB_0 << cutlass.Int32(16)))

    acc = cute.make_rmem_tensor(cute.make_layout((4, 8, 4), stride=(32, 4, 1)), cutlass.Float32)

    # Pack consumer ring state: bits 0..1 = c_stage (0..2), bits 2..3 = c_sf (0..2), bit 4 = c_par (0..1)
    c_state = cutlass.Int32(0)
    keep_going = cutlass.Int32(1)

    while keep_going != cutlass.Int32(0):
        cstate_p = smem_base + cutlass.Uint32(78464 + 64)
        if tidx == cutlass.Int32(0):
            tid_c = cutlass.Int32(lds32(cstate_p))
            sk_i_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(4)))
            sk_k_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(8)))
            sk_r_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(12)))
            w_tile = tid_c
            w_mode = cutlass.Int32(0)
            k_rem = cutlass.Int32(0)
            if tid_c < dp_tiles:
                k_rem = total_kp
                tid_c = tid_c + gdim
            elif sk_r_c > cutlass.Int32(0):
                k_lo = sk_k_c
                k_hi = k_lo + sk_r_c
                if k_hi > total_kp:
                    k_hi = total_kp
                k_rem = k_hi - k_lo
                w_tile = dp_tiles + sk_i_c
                sk_r_c = sk_r_c - k_rem
                sk_i_c = sk_i_c + cutlass.Int32(1)
                sk_k_c = cutlass.Int32(0)
                if k_lo > cutlass.Int32(0):
                    w_mode = cutlass.Int32(1)
                elif k_hi < total_kp:
                    w_mode = cutlass.Int32(2)
            sts32(cstate_p, cutlass.Uint32(tid_c))
            sts32(cstate_p + cutlass.Uint32(4), cutlass.Uint32(sk_i_c))
            sts32(cstate_p + cutlass.Uint32(8), cutlass.Uint32(sk_k_c))
            sts32(cstate_p + cutlass.Uint32(12), cutlass.Uint32(sk_r_c))
            sts32(cstate_p + cutlass.Uint32(16), cutlass.Uint32(w_tile))
            sts32(cstate_p + cutlass.Uint32(20), cutlass.Uint32(w_mode))
            sts32(cstate_p + cutlass.Uint32(24), cutlass.Uint32(k_rem))
        cute.arch.barrier()
        kp_rem = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(24)))
        if kp_rem == cutlass.Int32(0):
            keep_going = cutlass.Int32(0)
        else:
            acc.fill(0.0)

            while kp_rem > cutlass.Int32(0):
                c_stage = c_state & cutlass.Int32(3)
                c_sf = (c_state >> cutlass.Int32(2)) & cutlass.Int32(3)
                c_par = c_state >> cutlass.Int32(4)
                sf_s = smem_base + cutlass.Uint32(73728) + cutlass.Uint32(c_sf * cutlass.Int32(1536))

                # Sub-step 0 (b_lo=0, b_hi=1)
                st_b = smem_base + cutlass.Uint32(c_stage * cutlass.Int32(24576))
                mf = smem_base + cutlass.Uint32(78336) + cutlass.Uint32(c_stage << cutlass.Int32(3))
                me = mf + cutlass.Uint32(24)
                mbarrier_wait_u32(mf, c_par)
                _compute_stage_256x128_bk64(
                    st_b, ldAB_off0, sf_s, sf_ab_off, me, acc, 0, 1,
                )
                if warp_id == cutlass.Int32(0):
                    _p3_8w_prod_step(
                        tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                        SA_i32, SB_i32,
                        mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                        m_pad, N, tiles_m, tiles_n,
                        total_kp, swizzle_log2, dp_tiles, gdim,
                        c_stage, c_par, cutlass.Int32(1), lane,
                    )
                c_stage = c_stage + cutlass.Int32(1)
                if c_stage == cutlass.Int32(3):
                    c_stage = cutlass.Int32(0)
                    c_par = c_par ^ cutlass.Int32(1)

                # Sub-step 1 (b_lo=2, b_hi=3)
                st_b = smem_base + cutlass.Uint32(c_stage * cutlass.Int32(24576))
                mf = smem_base + cutlass.Uint32(78336) + cutlass.Uint32(c_stage << cutlass.Int32(3))
                me = mf + cutlass.Uint32(24)
                mbarrier_wait_u32(mf, c_par)
                _compute_stage_256x128_bk64(
                    st_b, ldAB_off0, sf_s, sf_ab_off, me, acc, 2, 3,
                )
                if warp_id == cutlass.Int32(0):
                    _p3_8w_prod_step(
                        tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                        SA_i32, SB_i32,
                        mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                        m_pad, N, tiles_m, tiles_n,
                        total_kp, swizzle_log2, dp_tiles, gdim,
                        c_stage, c_par, cutlass.Int32(1), lane,
                    )
                c_stage = c_stage + cutlass.Int32(1)
                if c_stage == cutlass.Int32(3):
                    c_stage = cutlass.Int32(0)
                    c_par = c_par ^ cutlass.Int32(1)
                c_sf = c_sf + cutlass.Int32(1)
                if c_sf == cutlass.Int32(3):
                    c_sf = cutlass.Int32(0)
                c_state = (c_par << cutlass.Int32(4)) | (c_sf << cutlass.Int32(2)) | c_stage
                kp_rem = kp_rem - cutlass.Int32(1)

            work_tile = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(16)))
            work_mode = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(20)))
            if work_mode == cutlass.Int32(1):
                _sk_store_partials(acc, cutlass.Uint64(partials_f32.iterator.toint()), cutlass.Uint64(flags_i32.iterator.toint()), bidx, tidx, 8)
            else:
                if work_mode == cutlass.Int32(2):
                    sk_ro = smem_base + cutlass.Uint32(78464 + 96)
                    _sk_reduce_peers(
                        acc, cutlass.Uint64(partials_f32.iterator.toint()), cutlass.Uint64(flags_i32.iterator.toint()), gdim,
                        cutlass.Int32(lds32(sk_ro)),
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(12))),
                        (work_tile - dp_tiles + cutlass.Int32(1)) * total_kp,
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(4))),
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(8))),
                        tidx, 8,
                    )
                tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
                m0 = (tm << cutlass.Int32(8)) + ((tidx >> cutlass.Int32(6)) << cutlass.Int32(6))
                n0 = (tn << cutlass.Int32(7)) + (((tidx >> cutlass.Int32(5)) & cutlass.Int32(1)) << cutlass.Int32(6))
                gD_base = cutlass.Uint64(D_u16.iterator.toint())
                grp_e = (tidx & cutlass.Int32(31)) >> cutlass.Int32(2)
                tid_e = tidx & cutlass.Int32(3)
                _epilogue_reg_bf16_32cols_mi(
                    acc, 4, 0, bias_u16, res_u16, gD_base,
                    m0, n0, M, N, has_bias, has_res, act_code, grp_e, tid_e,
                )
                _epilogue_reg_bf16_32cols_mi(
                    acc, 4, 4, bias_u16, res_u16, gD_base,
                    m0, n0 + cutlass.Int32(32), M, N, has_bias, has_res, act_code, grp_e, tid_e,
                )
            cute.arch.barrier()


@cute.jit
def dense_mxfp8_bf16_256x128_sm120(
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
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((256, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (256, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 64))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_256x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[256, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_256x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[256, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# PART 6 (Round 6): Dedicated 128x64 WS-TMA Split-K & Wave-Matched 128-Col DP Tiles
#   - dense_mxfp8_splitk_128x64_sm120:     2-stage WS 2D TMA 128x64x128  -> FP32 partials
#   - dense_mxfp8_{bf16,quant}_16x128_sm120:  6-stage WS 2D TMA 16x128x64   (1x4 math + 1 TMA, 1 CTA/SM)
#   - dense_mxfp8_{bf16,quant}_32x128_sm120:  6-stage WS 2D TMA 32x128x64   (2x4 math + 1 TMA, 1 CTA/SM)
#   - dense_mxfp8_{bf16,quant}_64x128_sm120:  3-stage WS 2D TMA 64x128x128  (2x4 math + 1 TMA, 1 CTA/SM)
#   - dense_mxfp8_{bf16,quant}_96x128_sm120:  2-stage WS 2D TMA 96x128x128  (2x4 math + 1 TMA, MI=3)
#   - dense_mxfp8_{bf16,quant}_160x128_sm120: 2-stage WS 2D TMA 160x128x128 (2x4 math + 1 TMA, MI=5)
# =============================================================================

@cute.kernel
def _dense_mxfp8_splitk_128x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1536,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(49152)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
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
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(6)

    total_kp = K >> cutlass.Int32(7)
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_128x64_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, kp_start, kp_end, lane,
        )
    else:
        acc = _mxfp8_ws_tma_consumer_128x64_2stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            kp_start, kp_end, warp_id, lane,
        )
        warp_m = warp_id >> cutlass.Int32(1)
        warp_n = warp_id & cutlass.Int32(1)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)
        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _store_splitk_partials_bf16_32cols_mi(
            acc, 2, gP_base, slice_base,
            m0 + (warp_m << cutlass.Int32(5)),
            n0 + (warp_n << cutlass.Int32(5)),
            M, N, group, tid,
        )


@cute.jit
def dense_mxfp8_splitk_128x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (128, 128),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_splitk_128x64_kernel(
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
        _dense_mxfp8_splitk_128x64_kernel(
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
