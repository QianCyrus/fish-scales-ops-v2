"""SM120 MoE warp-specialized 2D/3D TMA 128x128 prefill mainloop."""
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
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
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2, mma_m16n8k32_mxf8_f32
from kernels.common.quant_math import mul_rn_f32x2, unpack_bf16x2_to_f32_pair
from kernels.common.sync import (
    fence_proxy_async_cta,
    pdl_launch_dependents_fence,
    pdl_wait_fence,
    sync_warp,
)
from .moe_grouped_sched import (
    _MAX_GROUPS,
    _bfind_u32_g,
    _build_tile_prefix,
    _decode_tile_id,
    _l2_evict_first_policy,
    _l2_evict_last_policy,
    _l2_evict_normal_policy,
    _lookup_group_from_m_tile,
    _red_v2_bf16x2,
    _shfl_bfly_u32,
    _store_bf16_row_stg128,
    _swiglu_bn128_2mi_epilogue,
)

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
