"""SM120 WS-TMA 128x64/128x128 Split-K and 160x128 Block-FP8 GEMMs."""
import cuda.bindings.driver as cuda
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
    stg128_u32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2, mma_m16n8k32_mxf8_f32
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue_gated
from .dense_bsfp8_base import _THREADS_WS9
from .dense_bsfp8_streamk_128 import (
    _bsfp8_compute_stage_128x128_bk128_contig,
    _bsfp8_mma_row4_128,
    _bsfp8_store_splitk_partials_bf16_32cols_mi,
    _bsfp8_transpose_4x4_bf16x2_u32,
)

# 5. dense_bsfp8_splitk_128x64_sm120 & dense_bsfp8_160x128_sm120 (Round 6 WS-TMA)
# =============================================================================

@cute.jit
def _bsfp8_compute_stage_128x64_bk128(
    stage_base: cutlass.Uint32,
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
):
    """32 QMMA.SF.16832/warp over Swizzle<3,4,3> 128x64x128 stage (1x128 x 128x128 byte_sel=0 broadcast)."""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa0, sfb0, sfb1, sfb2, sfb3)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, 0, 0,
        )
        acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, 0, 0,
        )
        acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3] = r0, r1, r2, r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 2, 0], acc[1, 2, 1], acc[1, 2, 2], acc[1, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa1, sfb2, 0, 0,
        )
        acc[1, 2, 0], acc[1, 2, 1], acc[1, 2, 2], acc[1, 2, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 3, 0], acc[1, 3, 1], acc[1, 3, 2], acc[1, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa1, sfb3, 0, 0,
        )
        acc[1, 3, 0], acc[1, 3, 1], acc[1, 3, 2], acc[1, 3, 3] = r0, r1, r2, r3

        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

    _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa0, sfb0, sfb1, sfb2, sfb3)

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa1, sfb0, sfb1, sfb2, sfb3)


@cute.kernel
def _dense_bsfp8_splitk_128x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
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

    total_kb = K >> cutlass.Int32(7)
    kb_start = (bidy * total_kb) // split_k
    kb_end = ((bidy + cutlass.Int32(1)) * total_kb) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(128), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(24832) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())

            empty_parity = cutlass.Int32(1)
            kb = kb_start
            kb_even_end = kb_end - cutlass.Int32(1)
            while kb < kb_even_end:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p0, cutlass.Uint32(256), mbar_full_0)

                kb1 = kb + cutlass.Int32(1)
                kp1 = cutlass.Int64(kb1 >> cutlass.Int32(2))
                gSA_p1 = gSA_base + cutlass.Uint64((kp1 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p1 = gSB_base + cutlass.Uint64((kp1 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_1, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb1)], tAsA1, tma_bar_ptr=s_mbar_f1.iterator)
                cute.copy(tma_b, tBgB[(None, kb1)], tBsB1, tma_bar_ptr=s_mbar_f1.iterator)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(768), gSA_p1, sa_bytes, mbar_full_1)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(1280), gSB_p1, cutlass.Uint32(256), mbar_full_1)

                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(2)

            if kb < kb_end:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p0, cutlass.Uint32(256), mbar_full_0)
    else:
        warp_m = warp_id >> cutlass.Int32(1)
        warp_n = warp_id & cutlass.Int32(1)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
        acc.fill(0.0)

        la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = (warp_n << cutlass.Int32(5)) + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

        a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(16384 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        st0 = smem_base
        st1 = smem_base + cutlass.Uint32(24576)
        sf0_a = sf_base + sf_a_off
        sf0_b = sf_base + sf_b_off
        sf1_a = sf_base + cutlass.Uint32(768) + sf_a_off
        sf1_b = sf_base + cutlass.Uint32(768) + sf_b_off

        full_parity = cutlass.Int32(0)
        kb = kb_start
        kb_even_end = kb_end - cutlass.Int32(1)
        while kb < kb_even_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_128x64_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

            kb1 = kb + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_full_1, full_parity)
            sh1 = cutlass.Uint32((kb1 & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf1_a) >> sh1
            sfa1 = lds32(sf1_a + cutlass.Uint32(64)) >> sh1
            sfb0 = lds32(sf1_b) >> sh1
            sfb1 = lds32(sf1_b + cutlass.Uint32(32)) >> sh1
            sfb2 = lds32(sf1_b + cutlass.Uint32(64)) >> sh1
            sfb3 = lds32(sf1_b + cutlass.Uint32(96)) >> sh1
            _bsfp8_compute_stage_128x64_bk128(st1, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc)

            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(2)

        if kb < kb_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_128x64_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _bsfp8_store_splitk_partials_bf16_32cols_mi(
            acc, 2, gP_base, slice_base,
            m0 + (warp_m << cutlass.Int32(5)),
            n0 + (warp_n << cutlass.Int32(5)),
            M, N, group, tid,
        )


@cute.jit
def dense_bsfp8_splitk_128x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_splitk_128x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl,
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
        _dense_bsfp8_splitk_128x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.jit
def _bsfp8_compute_stage_160x128_bk128(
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
    """80 QMMA.SF.16832/warp over Swizzle<3,4,3> 160x128x128 stage (1x128 x 128x128 byte_sel=0 broadcast)."""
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
        a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(8192))

        _bsfp8_mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa3, sfb0, sfb1, sfb2, sfb3)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 0, 0], acc[4, 0, 1], acc[4, 0, 2], acc[4, 0, 3],
            a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, sfa4, sfb0, 0, 0,
        )
        acc[4, 0, 0], acc[4, 0, 1], acc[4, 0, 2], acc[4, 0, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 1, 0], acc[4, 1, 1], acc[4, 1, 2], acc[4, 1, 3],
            a2_0, a2_1, a2_2, a2_3, b1_0, b1_1, sfa4, sfb1, 0, 0,
        )
        acc[4, 1, 0], acc[4, 1, 1], acc[4, 1, 2], acc[4, 1, 3] = r0, r1, r2, r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 2, 0], acc[4, 2, 1], acc[4, 2, 2], acc[4, 2, 3],
            a2_0, a2_1, a2_2, a2_3, b2_0, b2_1, sfa4, sfb2, 0, 0,
        )
        acc[4, 2, 0], acc[4, 2, 1], acc[4, 2, 2], acc[4, 2, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 3, 0], acc[4, 3, 1], acc[4, 3, 2], acc[4, 3, 3],
            a2_0, a2_1, a2_2, a2_3, b3_0, b3_1, sfa4, sfb3, 0, 0,
        )
        acc[4, 3, 0], acc[4, 3, 1], acc[4, 3, 2], acc[4, 3, 3] = r0, r1, r2, r3
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa0, sfb0, sfb1, sfb2, sfb3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa1, sfb0, sfb1, sfb2, sfb3)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(6144))

    _bsfp8_mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa2, sfb0, sfb1, sfb2, sfb3)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(8192))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _bsfp8_mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa3, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_128(acc, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa4, sfb0, sfb1, sfb2, sfb3)


@cute.jit
def _bsfp8_epilogue_reg_bf16_160x128(
    acc: cute.Tensor,
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier BF16 identity epilogue for 5 mi x 4 ni (80 rows x 32 cols/warp)."""
    if m_base < M:
        lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
        n64 = cutlass.Int64(N)
        for mi in cutlass.range_constexpr(5):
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


@cute.kernel
def _dense_bsfp8_160x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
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
    total_kb = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (160, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(160), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(37376) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())

            empty_parity = cutlass.Int32(1)
            kb = cutlass.Int32(0)
            kb_even_end = total_kb - cutlass.Int32(1)
            while kb < kb_even_end:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(640), gSB_p0, cutlass.Uint32(512), mbar_full_0)

                kb1 = kb + cutlass.Int32(1)
                kp1 = cutlass.Int64(kb1 >> cutlass.Int32(2))
                gSA_p1 = gSA_base + cutlass.Uint64((kp1 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p1 = gSB_base + cutlass.Uint64((kp1 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_1, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb1)], tAsA1, tma_bar_ptr=s_mbar_f1.iterator)
                cute.copy(tma_b, tBgB[(None, kb1)], tBsB1, tma_bar_ptr=s_mbar_f1.iterator)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(1152), gSA_p1, sa_bytes, mbar_full_1)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(1792), gSB_p1, cutlass.Uint32(512), mbar_full_1)

                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(2)

            if kb < total_kb:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(640), gSB_p0, cutlass.Uint32(512), mbar_full_0)
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        m_w_base = warp_m * cutlass.Int32(80)
        n_w_base = warp_n << cutlass.Int32(5)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        acc = cute.make_rmem_tensor(cute.make_layout((5, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
        acc.fill(0.0)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(640 + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(20480 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        st0 = smem_base
        st1 = smem_base + cutlass.Uint32(36864)
        sf0_a = sf_base + sf_a_off
        sf0_b = sf_base + sf_b_off
        sf1_a = sf_base + cutlass.Uint32(1152) + sf_a_off
        sf1_b = sf_base + cutlass.Uint32(1152) + sf_b_off

        full_parity = cutlass.Int32(0)
        kb = cutlass.Int32(0)
        kb_even_end = total_kb - cutlass.Int32(1)
        while kb < kb_even_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfa2 = lds32(sf0_a + cutlass.Uint32(128)) >> sh0
            sfa3 = lds32(sf0_a + cutlass.Uint32(192)) >> sh0
            sfa4 = lds32(sf0_a + cutlass.Uint32(256)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_160x128_bk128(
                st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
            )

            kb1 = kb + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_full_1, full_parity)
            sh1 = cutlass.Uint32((kb1 & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf1_a) >> sh1
            sfa1 = lds32(sf1_a + cutlass.Uint32(64)) >> sh1
            sfa2 = lds32(sf1_a + cutlass.Uint32(128)) >> sh1
            sfa3 = lds32(sf1_a + cutlass.Uint32(192)) >> sh1
            sfa4 = lds32(sf1_a + cutlass.Uint32(256)) >> sh1
            sfb0 = lds32(sf1_b) >> sh1
            sfb1 = lds32(sf1_b + cutlass.Uint32(32)) >> sh1
            sfb2 = lds32(sf1_b + cutlass.Uint32(64)) >> sh1
            sfb3 = lds32(sf1_b + cutlass.Uint32(96)) >> sh1
            _bsfp8_compute_stage_160x128_bk128(
                st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc,
            )

            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(2)

        if kb < total_kb:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfa2 = lds32(sf0_a + cutlass.Uint32(128)) >> sh0
            sfa3 = lds32(sf0_a + cutlass.Uint32(192)) >> sh0
            sfa4 = lds32(sf0_a + cutlass.Uint32(256)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_160x128_bk128(
                st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
            )

        _bsfp8_epilogue_reg_bf16_160x128(
            acc, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + m_w_base, n0 + n_w_base, M, N, group, tid,
        )


@cute.jit
def dense_bsfp8_160x128_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((160, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (160, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, D_u16,
            M, N, K, sx_stride, sw_stride, swizzle_log2, pdl,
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
        _dense_bsfp8_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, D_u16,
            M, N, K, sx_stride, sw_stride, swizzle_log2, pdl,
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
def _dense_bsfp8_splitk_128x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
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

    total_kb = K >> cutlass.Int32(7)
    kb_start = (bidy * total_kb) // split_k
    kb_end = ((bidy + cutlass.Int32(1)) * total_kb) // split_k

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

            sa_rows = min_i32(cutlass.Int32(128), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(33280) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())

            empty_parity = cutlass.Int32(1)
            kb = kb_start
            kb_even_end = kb_end - cutlass.Int32(1)
            while kb < kb_even_end:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p0, cutlass.Uint32(512), mbar_full_0)

                kb1 = kb + cutlass.Int32(1)
                kp1 = cutlass.Int64(kb1 >> cutlass.Int32(2))
                gSA_p1 = gSA_base + cutlass.Uint64((kp1 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p1 = gSB_base + cutlass.Uint64((kp1 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_1, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb1)], tAsA1, tma_bar_ptr=s_mbar_f1.iterator)
                cute.copy(tma_b, tBgB[(None, kb1)], tBsB1, tma_bar_ptr=s_mbar_f1.iterator)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(1024), gSA_p1, sa_bytes, mbar_full_1)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(1536), gSB_p1, cutlass.Uint32(512), mbar_full_1)

                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(2)

            if kb < kb_end:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p0, cutlass.Uint32(512), mbar_full_0)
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
        kb = kb_start
        kb_even_end = kb_end - cutlass.Int32(1)
        while kb < kb_even_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfa2 = lds32(sf0_a + cutlass.Uint32(128)) >> sh0
            sfa3 = lds32(sf0_a + cutlass.Uint32(192)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_128x128_bk128_contig(
                st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
            )

            kb1 = kb + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_full_1, full_parity)
            sh1 = cutlass.Uint32((kb1 & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf1_a) >> sh1
            sfa1 = lds32(sf1_a + cutlass.Uint32(64)) >> sh1
            sfa2 = lds32(sf1_a + cutlass.Uint32(128)) >> sh1
            sfa3 = lds32(sf1_a + cutlass.Uint32(192)) >> sh1
            sfb0 = lds32(sf1_b) >> sh1
            sfb1 = lds32(sf1_b + cutlass.Uint32(32)) >> sh1
            sfb2 = lds32(sf1_b + cutlass.Uint32(64)) >> sh1
            sfb3 = lds32(sf1_b + cutlass.Uint32(96)) >> sh1
            _bsfp8_compute_stage_128x128_bk128_contig(
                st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc,
            )

            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(2)

        if kb < kb_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfa2 = lds32(sf0_a + cutlass.Uint32(128)) >> sh0
            sfa3 = lds32(sf0_a + cutlass.Uint32(192)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_128x128_bk128_contig(
                st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
            )

        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _bsfp8_store_splitk_partials_bf16_32cols_mi(
            acc, 4, gP_base, slice_base, m0 + m_w_base, n0 + n_w_base, M, N, group, tid,
        )


@cute.jit
def dense_bsfp8_splitk_128x128_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_splitk_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl,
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
        _dense_bsfp8_splitk_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
