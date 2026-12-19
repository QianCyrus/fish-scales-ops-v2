"""SM120 Dense MXFP8 64-col Split-K, BF16/Quant/RMSNorm reducers, and 128x64."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.sm120.dense_views import mxfp8_bf16_views
from kernels.common.epilogue import (
    add_rn_f32,
    apply_dense_epilogue_pair,
    bf16_u16_to_f32,
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    gather_scale_word_16lanes,
    ldg128_nc,
    ldmatrix_x4,
    lds32,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_arrive_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    quantize_8f32_to_fp8x8,
    stg128_u32,
    stg64_u32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import (
    f32_to_bf16_u16,
    f32x2_to_bf16x2,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import (
    add_rn_f32x2,
    div_rn_f32,
    mul_rn_f32,
    shfl_bfly_f32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import (
    fence_proxy_async_cta,
    pdl_prologue_gated,
    sync_warp,
)
from .dense_mxfp8_epi import (
    _THREADS,
    _THREADS_WS5,
    _THREADS_WS9,
    _epilogue_reg_bf16_32cols_mi_pb,
    _epilogue_reg_quant_32cols_mi_pb,
    _mma_row4_128,
    _prefetch_bias_4x_u32,
    _stg32_u32,
    _store_splitk_partials_bf16_32cols_mi,
    _store_splitk_partials_bf16_32x64,
)
from .dense_mxfp8_64x64 import (
    _mxfp8_ws_tma_consumer_64x64_4stage,
    _mxfp8_ws_tma_producer_64x64_4stage,
)
from .dense_mxfp8_32x64 import _mxfp8_cons_16x64_step, _mxfp8_prod_16x64_step

# 5. dense_mxfp8_splitk_sm120 (4-stage WS 2D TMA 64x64x64 -> BF16 partials)
#    & dense_mxfp8_splitk_32x64_sm120 (3-stage WS 2D TMA 32x64x128 -> BF16 partials)
# =============================================================================

@cute.kernel
def _dense_mxfp8_splitk_kernel(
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

    s_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1024,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(32768)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(6)

    total_kp = K >> cutlass.Int32(7)
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_64x64_4stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3,
            tm, tn, m0, n0, N, m_pad, kp_start, kp_end, lane,
        )
    else:
        acc = _mxfp8_ws_tma_consumer_64x64_4stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3,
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
def dense_mxfp8_splitk_sm120(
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
    s_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (64, 64),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (64, 64),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_splitk_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_splitk_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_splitk_32x64_kernel(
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
    """3-stage WS 2D TMA 32x64x128 (38.1 KiB, 160 thr 2x2+1, 2 CTAs/SM) -> BF16 STG.128 partials."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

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
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1152,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(36864)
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
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)

    total_kp = K >> cutlass.Int32(7)
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (32, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(32), m_pad - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(12288 + 256) + sa_bytes

            gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2))
            gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
            gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2))
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

            empty_parity = cutlass.Int32(1)
            kp = kp_start
            while kp + cutlass.Int32(2) < kp_end:
                _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_p, gSB_p, sa_bytes, tx_bytes, s_mbar_f0.iterator, mbar_full_0, mbar_empty_0, empty_parity, kp)
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
                _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_p, gSB_p, sa_bytes, tx_bytes, s_mbar_f1.iterator, mbar_full_1, mbar_empty_1, empty_parity, kp + cutlass.Int32(1))
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
                _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_p, gSB_p, sa_bytes, tx_bytes, s_mbar_f2.iterator, mbar_full_2, mbar_empty_2, empty_parity, kp + cutlass.Int32(2))
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
                empty_parity = empty_parity ^ cutlass.Int32(1)
                kp = kp + cutlass.Int32(3)
            if kp < kp_end:
                _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_p, gSB_p, sa_bytes, tx_bytes, s_mbar_f0.iterator, mbar_full_0, mbar_empty_0, empty_parity, kp)
                gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
            if kp < kp_end:
                _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_p, gSB_p, sa_bytes, tx_bytes, s_mbar_f1.iterator, mbar_full_1, mbar_empty_1, empty_parity, kp)
    else:
        warp_m = warp_id >> cutlass.Int32(1)
        warp_n = warp_id & cutlass.Int32(1)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
        acc.fill(0.0)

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
        kp = kp_start
        while kp + cutlass.Int32(2) < kp_end:
            _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_full_0, mbar_empty_0, full_parity, acc)
            _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(12288), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_full_1, mbar_empty_1, full_parity, acc)
            _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(24576), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_full_2, mbar_empty_2, full_parity, acc)
            full_parity = full_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(3)
        if kp < kp_end:
            _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_full_0, mbar_empty_0, full_parity, acc)
            kp = kp + cutlass.Int32(1)
        if kp < kp_end:
            _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(12288), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_full_1, mbar_empty_1, full_parity, acc)

        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _store_splitk_partials_bf16_32x64(
            acc, gP_base, slice_base,
            m0 + (warp_m << cutlass.Int32(4)),
            n0 + (warp_n << cutlass.Int32(5)),
            M, N, group, tid,
        )


@cute.jit
def dense_mxfp8_splitk_32x64_sm120(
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
        _dense_mxfp8_splitk_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_splitk_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 6. dense_splitk_reduce_bf16_sm120 (ldg128_nc + add.rn.f32x2 + stg128_u32 -> BF16)
# =============================================================================

@cute.kernel
def _dense_splitk_reduce_bf16_kernel(
    partials_f32: cute.Tensor,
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
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    mn = cutlass.Int64(M) * cutlass.Int64(N)
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    gP_base = cutlass.Uint64(partials_f32.iterator.toint())
    gD_base = cutlass.Uint64(D_u16.iterator.toint())
    has_epi = has_bias | has_res | act_code
    t = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    if (N & cutlass.Int32(7)) == cutlass.Int32(0):
        # 8-wide vectorized path: 2x ldg128_nc per split_k slice + 1x stg128_u32!
        mn_octs = mn >> cutlass.Int64(3)
        mn_bytes = cutlass.Uint64(mn << cutlass.Int64(2))
        while t < mn_octs:
            idx = t << cutlass.Int64(3)
            p_ptr = gP_base + cutlass.Uint64(idx << cutlass.Int64(2))
            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            acc2 = cutlass.Float32(0.0)
            acc3 = cutlass.Float32(0.0)
            acc4 = cutlass.Float32(0.0)
            acc5 = cutlass.Float32(0.0)
            acc6 = cutlass.Float32(0.0)
            acc7 = cutlass.Float32(0.0)
            s = cutlass.Int32(0)
            while s < split_k:
                u0, u1, u2, u3 = ldg128_nc(p_ptr)
                u4, u5, u6, u7 = ldg128_nc(p_ptr + cutlass.Uint64(16))
                acc0, acc1 = add_rn_f32x2(acc0, acc1, u32_as_float(u0), u32_as_float(u1))
                acc2, acc3 = add_rn_f32x2(acc2, acc3, u32_as_float(u2), u32_as_float(u3))
                acc4, acc5 = add_rn_f32x2(acc4, acc5, u32_as_float(u4), u32_as_float(u5))
                acc6, acc7 = add_rn_f32x2(acc6, acc7, u32_as_float(u6), u32_as_float(u7))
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
    elif (N & cutlass.Int32(1)) == cutlass.Int32(0):
        mn_pairs = mn >> cutlass.Int64(1)
        while t < mn_pairs:
            idx = t << cutlass.Int64(1)
            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            s = cutlass.Int32(0)
            while s < split_k:
                p_off = cutlass.Int64(s) * mn + idx
                acc0 = add_rn_f32(acc0, partials_f32[p_off])
                acc1 = add_rn_f32(acc1, partials_f32[p_off + cutlass.Int64(1)])
                s = s + cutlass.Int32(1)

            if has_epi != cutlass.Int32(0):
                b0 = cutlass.Float32(0.0)
                b1 = cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    col = cutlass.Int32(idx % cutlass.Int64(N))
                    b0 = bf16_u16_to_f32(bias_u16[col])
                    b1 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(1)])
                r0 = cutlass.Float32(0.0)
                r1 = cutlass.Float32(0.0)
                if has_res != cutlass.Int32(0):
                    r0 = bf16_u16_to_f32(res_u16[idx])
                    r1 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(1)])
                acc0, acc1 = apply_dense_epilogue_pair(acc0, acc1, has_bias, b0, b1, has_res, r0, r1, act_code)

            _stg32_u32(gD_base + cutlass.Uint64(idx << cutlass.Int64(1)), f32x2_to_bf16x2(acc0, acc1))
            t = t + stride
    else:
        while t < mn:
            acc0 = cutlass.Float32(0.0)
            s = cutlass.Int32(0)
            while s < split_k:
                acc0 = add_rn_f32(acc0, partials_f32[cutlass.Int64(s) * mn + t])
                s = s + cutlass.Int32(1)
            if has_epi != cutlass.Int32(0):
                b0 = cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    col = cutlass.Int32(t % cutlass.Int64(N))
                    b0 = bf16_u16_to_f32(bias_u16[col])
                r0 = cutlass.Float32(0.0)
                if has_res != cutlass.Int32(0):
                    r0 = bf16_u16_to_f32(res_u16[t])
                acc0, _ = apply_dense_epilogue_pair(
                    acc0, cutlass.Float32(0.0),
                    has_bias, b0, cutlass.Float32(0.0),
                    has_res, r0, cutlass.Float32(0.0),
                    act_code,
                )
            D_u16[t] = f32_to_bf16_u16(acc0)
            t = t + stride


@cute.jit
def dense_splitk_reduce_bf16_sm120(
    partials_f32: cute.Tensor,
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
        _dense_splitk_reduce_bf16_kernel(
            partials_f32, bias_u16, res_u16, D_u16,
            M, N, split_k, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _dense_splitk_reduce_bf16_kernel(
            partials_f32, bias_u16, res_u16, D_u16,
            M, N, split_k, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 7. dense_splitk_reduce_quant_sm120 (ldg128_nc + 2-wide epi + RN_bf16 + quant)
# =============================================================================

@cute.kernel
def _dense_splitk_reduce_quant_kernel(
    partials_f32: cute.Tensor,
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
    mn_bytes = cutlass.Uint64(mn << cutlass.Int64(2))
    total_chunks = cutlass.Int64(m_pad) * cutlass.Int64(N >> cutlass.Int32(3))
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    gP_base = cutlass.Uint64(partials_f32.iterator.toint())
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

        f0 = cutlass.Float32(0.0)
        f1 = cutlass.Float32(0.0)
        f2 = cutlass.Float32(0.0)
        f3 = cutlass.Float32(0.0)
        f4 = cutlass.Float32(0.0)
        f5 = cutlass.Float32(0.0)
        f6 = cutlass.Float32(0.0)
        f7 = cutlass.Float32(0.0)

        if in_range and m < M:
            p_ptr = gP_base + cutlass.Uint64(e << cutlass.Int64(2))
            s = cutlass.Int32(0)
            while s < split_k:
                u0, u1, u2, u3 = ldg128_nc(p_ptr)
                u4, u5, u6, u7 = ldg128_nc(p_ptr + cutlass.Uint64(16))
                f0, f1 = add_rn_f32x2(f0, f1, u32_as_float(u0), u32_as_float(u1))
                f2, f3 = add_rn_f32x2(f2, f3, u32_as_float(u2), u32_as_float(u3))
                f4, f5 = add_rn_f32x2(f4, f5, u32_as_float(u4), u32_as_float(u5))
                f6, f7 = add_rn_f32x2(f6, f7, u32_as_float(u6), u32_as_float(u7))
                p_ptr = p_ptr + mn_bytes
                s = s + cutlass.Int32(1)
            if has_epi != cutlass.Int32(0):
                b0, b1 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                b2, b3 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                b4, b5 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                b6, b7 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    b0 = bf16_u16_to_f32(bias_u16[n])
                    b1 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(1)])
                    b2 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(2)])
                    b3 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(3)])
                    b4 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(4)])
                    b5 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(5)])
                    b6 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(6)])
                    b7 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(7)])
                z0 = cutlass.Float32(0.0)
                zi = cutlass.Int32(0)
                f0, f1 = apply_dense_epilogue_pair(f0, f1, has_bias, b0, b1, zi, z0, z0, act_code)
                f2, f3 = apply_dense_epilogue_pair(f2, f3, has_bias, b2, b3, zi, z0, z0, act_code)
                f4, f5 = apply_dense_epilogue_pair(f4, f5, has_bias, b4, b5, zi, z0, z0, act_code)
                f6, f7 = apply_dense_epilogue_pair(f6, f7, has_bias, b6, b7, zi, z0, z0, act_code)
            f0, f1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(f0, f1))
            f2, f3 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(f2, f3))
            f4, f5 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(f4, f5))
            f6, f7 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(f6, f7))

        sync_warp()
        c0, c1, byte_v = quantize_8f32_to_fp8x8(f0, f1, f2, f3, f4, f5, f6, f7)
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
def dense_splitk_reduce_quant_sm120(
    partials_f32: cute.Tensor,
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
        _dense_splitk_reduce_quant_kernel(
            partials_f32, bias_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, has_bias, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _dense_splitk_reduce_quant_kernel(
            partials_f32, bias_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, has_bias, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 8. dense_splitk_reduce_rmsnorm_sm120 (S1-D: split-K reduce + residual add + RMSNorm [+ BF16] + 1x32 MXFP8 quant)
# =============================================================================
#
# One CTA per output row (grid = m_pad rows; rows >= M only zero their scale words), N / 8 threads, thread t owns the
# columns [8t, 8t + 8). Bit-for-bit the composition of today's two kernels on the same row:
#   1. dense_splitk_reduce_bf16_sm120 (section 6): acc = 0; acc += partials[s] for s = 0..split_k-1 (add.rn), y =
#      RN_bf16(acc);
#   2. keel's rmsnorm_quantize_kernel<1, true, kOffset, kWriteBf16> (keel kernels/fso/fso_api.cu:718-814), which keel's
#      V2 backend runs after the projection today: s = RN_bf16(y + r) written back to the residual; per thread
#      part = (((0 + t0) + t1) + t2) + t3 with t_p = RN(s_2p^2 + s_2p+1^2) computed as FMUL(s_2p+1, s_2p+1) then
#      FFMA(s_2p, s_2p, .) (keel's SASS; the operand assignment matters only for subnormal squares); warp butterfly
#      16..1, cross-warp butterfly over lanes < N/256 (other lanes +0.0); inv = rsqrt.approx.f32(div.rn(tot, N) + eps)
#      (no .ftz); out = RN_bf16(RN(RN(s * inv) * g)), g = RN(1 + w) when is_offset else w; the 1x32 UE8M0 quantizer
#      on the bf16-rounded out (quantize_8f32_to_fp8x8: same bits as keel's keel_fp8_quant::quantize_8_elems<1>).
# Every fp32 operation is an explicit .rn PTX instruction (no contraction, no packed f32x2 in the sum of squares:
# ptxas contracts mul.rn.f32x2 + add.rn.f32x2 into FFMA2). N must be a multiple of 256 (whole warps in the quantizer
# shuffles) and N / 8 <= 512; the route (select_dense_norm_route_sm120) only takes N in {2048, 2560}.

@dsl_user_op
def _ldg128_coherent(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """16-byte coherent global load (ld.global.v4.u32, not .nc): the residual is read and then written in place."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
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
def _fma_rn_f32(a: cutlass.Float32, b: cutlass.Float32, c: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """fma.rn.f32 a * b + c (one rounding)."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c).ir_value(loc=loc, ip=ip),
        ],
        "fma.rn.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _rsqrt_approx_f32(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """rsqrt.approx.f32 without .ftz (what nvcc emits for rsqrtf without -ftz: MUFU.RSQ + subnormal scaling)."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "rsqrt.approx.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@cute.jit
def _rms_res_pair(y_pair: cutlass.Uint32, r_pair: cutlass.Uint32):
    """s = RN_bf16(y + r) for one bf16x2 pair; returns (s_pair_u32, s_lo_f32, s_hi_f32)."""
    y0, y1 = unpack_bf16x2_to_f32_pair(y_pair)
    r0, r1 = unpack_bf16x2_to_f32_pair(r_pair)
    s_pair = f32x2_to_bf16x2(add_rn_f32(y0, r0), add_rn_f32(y1, r1))
    s0, s1 = unpack_bf16x2_to_f32_pair(s_pair)
    return s_pair, s0, s1


@cute.jit
def _rms_sq_pair(s0: cutlass.Float32, s1: cutlass.Float32) -> cutlass.Float32:
    """t = RN(s0^2 + s1^2) as keel's SASS computes it: FMUL(s1, s1), then FFMA(s0, s0, .)."""
    return _fma_rn_f32(s0, s0, mul_rn_f32(s1, s1))


@cute.jit
def _rms_out_pair(
    s0: cutlass.Float32,
    s1: cutlass.Float32,
    w_pair: cutlass.Uint32,
    inv: cutlass.Float32,
    is_offset: cutlass.Int32,
) -> cutlass.Uint32:
    """out = RN_bf16(RN(RN(s * inv) * g)) for one pair, g = RN(1 + w) when is_offset else w."""
    w0, w1 = unpack_bf16x2_to_f32_pair(w_pair)
    g0 = w0
    g1 = w1
    if is_offset != cutlass.Int32(0):
        g0 = add_rn_f32(cutlass.Float32(1.0), w0)
        g1 = add_rn_f32(cutlass.Float32(1.0), w1)
    return f32x2_to_bf16x2(mul_rn_f32(mul_rn_f32(s0, inv), g0), mul_rn_f32(mul_rn_f32(s1, inv), g1))


@cute.kernel
def _dense_splitk_reduce_rmsnorm_kernel(
    partials_f32: cute.Tensor,
    res_u16: cute.Tensor,
    norm_w_u16: cute.Tensor,
    out_bf16_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    is_offset: cutlass.Int32,
    write_bf16: cutlass.Int32,
    eps: cutlass.Float32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)
    nwarps = N >> cutlass.Int32(8)

    smem = cutlass.utils.SmemAllocator()
    s_warp = smem.allocate_tensor(cutlass.Float32, cute.make_layout((16,)), byte_alignment=16)

    col0 = cutlass.Int64(tidx) << cutlass.Int64(3)
    # Static RMSNorm weight: read before griddepcontrol.wait (keel's norm kernel does the same; it is never written
    # by the producer grid).
    w0 = cutlass.Uint32(0)
    w1 = cutlass.Uint32(0)
    w2 = cutlass.Uint32(0)
    w3 = cutlass.Uint32(0)
    if row < M:
        w0, w1, w2, w3 = ldg128_nc(cutlass.Uint64(norm_w_u16.iterator.toint()) + cutlass.Uint64(col0 << cutlass.Int64(1)))
    # Wait for the split-K GEMM, then release the next kernel right away (as keel's norm kernel does): it reads our
    # outputs only after its own griddepcontrol.wait, i.e. after this grid completed.
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    if row >= M:
        if (tidx & cutlass.Int32(15)) == cutlass.Int32(0):
            out_sf_i32[cutlass.Int64(tidx >> cutlass.Int32(4)) * cutlass.Int64(m_pad) + cutlass.Int64(row)] = cutlass.Int32(0)
    else:
        mn = cutlass.Int64(M) * cutlass.Int64(N)
        mn_bytes = cutlass.Uint64(mn << cutlass.Int64(2))
        e = cutlass.Int64(row) * cutlass.Int64(N) + col0
        # Phase 1 (registers): the split-K sum in ascending s from +0.0, as dense_splitk_reduce_bf16_sm120.
        p_ptr = cutlass.Uint64(partials_f32.iterator.toint()) + cutlass.Uint64(e << cutlass.Int64(2))
        acc0 = cutlass.Float32(0.0)
        acc1 = cutlass.Float32(0.0)
        acc2 = cutlass.Float32(0.0)
        acc3 = cutlass.Float32(0.0)
        acc4 = cutlass.Float32(0.0)
        acc5 = cutlass.Float32(0.0)
        acc6 = cutlass.Float32(0.0)
        acc7 = cutlass.Float32(0.0)
        s = cutlass.Int32(0)
        while s < split_k:
            u0, u1, u2, u3 = ldg128_nc(p_ptr)
            u4, u5, u6, u7 = ldg128_nc(p_ptr + cutlass.Uint64(16))
            acc0, acc1 = add_rn_f32x2(acc0, acc1, u32_as_float(u0), u32_as_float(u1))
            acc2, acc3 = add_rn_f32x2(acc2, acc3, u32_as_float(u2), u32_as_float(u3))
            acc4, acc5 = add_rn_f32x2(acc4, acc5, u32_as_float(u4), u32_as_float(u5))
            acc6, acc7 = add_rn_f32x2(acc6, acc7, u32_as_float(u6), u32_as_float(u7))
            p_ptr = p_ptr + mn_bytes
            s = s + cutlass.Int32(1)
        y0 = f32x2_to_bf16x2(acc0, acc1)
        y1 = f32x2_to_bf16x2(acc2, acc3)
        y2 = f32x2_to_bf16x2(acc4, acc5)
        y3 = f32x2_to_bf16x2(acc6, acc7)

        # Phase 2 (registers): residual add, written back in place; per-thread sum of squares.
        r_addr = cutlass.Uint64(res_u16.iterator.toint()) + cutlass.Uint64(e << cutlass.Int64(1))
        r0, r1, r2, r3 = _ldg128_coherent(r_addr)
        sp0, x0, x1 = _rms_res_pair(y0, r0)
        sp1, x2, x3 = _rms_res_pair(y1, r1)
        sp2, x4, x5 = _rms_res_pair(y2, r2)
        sp3, x6, x7 = _rms_res_pair(y3, r3)
        stg128_u32(r_addr, sp0, sp1, sp2, sp3)
        part = add_rn_f32(cutlass.Float32(0.0), _rms_sq_pair(x0, x1))
        part = add_rn_f32(part, _rms_sq_pair(x2, x3))
        part = add_rn_f32(part, _rms_sq_pair(x4, x5))
        part = add_rn_f32(part, _rms_sq_pair(x6, x7))

        # Phase 3 (shuffles + 10 floats of smem): warp butterfly, then the same butterfly over the warp sums.
        part = add_rn_f32(part, shfl_bfly_f32(part, cutlass.Int32(16)))
        part = add_rn_f32(part, shfl_bfly_f32(part, cutlass.Int32(8)))
        part = add_rn_f32(part, shfl_bfly_f32(part, cutlass.Int32(4)))
        part = add_rn_f32(part, shfl_bfly_f32(part, cutlass.Int32(2)))
        part = add_rn_f32(part, shfl_bfly_f32(part, cutlass.Int32(1)))
        if lane == cutlass.Int32(0):
            s_warp[warp] = part
        cute.arch.barrier()
        tot = cutlass.Float32(0.0)
        if lane < nwarps:
            tot = s_warp[lane]
        tot = add_rn_f32(tot, shfl_bfly_f32(tot, cutlass.Int32(16)))
        tot = add_rn_f32(tot, shfl_bfly_f32(tot, cutlass.Int32(8)))
        tot = add_rn_f32(tot, shfl_bfly_f32(tot, cutlass.Int32(4)))
        tot = add_rn_f32(tot, shfl_bfly_f32(tot, cutlass.Int32(2)))
        tot = add_rn_f32(tot, shfl_bfly_f32(tot, cutlass.Int32(1)))

        # Phase 4 (registers): inv_rms and the normalized bf16 row slice.
        inv = _rsqrt_approx_f32(add_rn_f32(div_rn_f32(tot, cutlass.Float32(N)), eps))
        o0 = _rms_out_pair(x0, x1, w0, inv, is_offset)
        o1 = _rms_out_pair(x2, x3, w1, inv, is_offset)
        o2 = _rms_out_pair(x4, x5, w2, inv, is_offset)
        o3 = _rms_out_pair(x6, x7, w3, inv, is_offset)
        if write_bf16 != cutlass.Int32(0):
            stg128_u32(cutlass.Uint64(out_bf16_u16.iterator.toint()) + cutlass.Uint64(e << cutlass.Int64(1)), o0, o1, o2, o3)

        # Phase 5: 1x32 UE8M0 MXFP8 quant of the bf16-rounded output (4 lanes = one 32-element block), int32 scale
        # words M-fastest [N/128][m_pad] (lane & 15 == 0 owns the word of its 128 columns).
        q0, q1 = unpack_bf16x2_to_f32_pair(o0)
        q2, q3 = unpack_bf16x2_to_f32_pair(o1)
        q4, q5 = unpack_bf16x2_to_f32_pair(o2)
        q6, q7 = unpack_bf16x2_to_f32_pair(o3)
        c0, c1, byte_v = quantize_8f32_to_fp8x8(q0, q1, q2, q3, q4, q5, q6, q7)
        stg64_u32(cutlass.Uint64(out_q_u8.iterator.toint()) + cutlass.Uint64(e), c0, c1)
        word = gather_scale_word_16lanes(byte_v)
        if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
            out_sf_i32[cutlass.Int64(tidx >> cutlass.Int32(4)) * cutlass.Int64(m_pad) + cutlass.Int64(row)] = cutlass.Int32(word)


@cute.jit
def dense_splitk_reduce_rmsnorm_sm120(
    partials_f32: cute.Tensor,
    res_u16: cute.Tensor,
    norm_w_u16: cute.Tensor,
    out_bf16_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    is_offset: cutlass.Int32,
    write_bf16: cutlass.Int32,
    grid_x: cutlass.Int32,
    eps: cutlass.Float32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_splitk_reduce_rmsnorm_kernel(
            partials_f32, res_u16, norm_w_u16, out_bf16_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, is_offset, write_bf16, eps, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[N >> cutlass.Int32(3), 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _dense_splitk_reduce_rmsnorm_kernel(
            partials_f32, res_u16, norm_w_u16, out_bf16_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, is_offset, write_bf16, eps, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[N >> cutlass.Int32(3), 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# PART 4: BM=128, BN=64, BK=128 2-Stage WS 2D TMA + 1D TMA Scales (50.7 KiB)
# =============================================================================

@cute.jit
def _mxfp8_compute_stage_128x64_bk128(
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
    """Compute one BK=128 stage (32 QMMA.SF.16832/warp) over Swizzle<3,4,3> 128x64 SMEM."""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa0, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, k32, k32,
        )
        acc[1, 0, 0] = r0
        acc[1, 0, 1] = r1
        acc[1, 0, 2] = r2
        acc[1, 0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, k32, k32,
        )
        acc[1, 1, 0] = r0
        acc[1, 1, 1] = r1
        acc[1, 1, 2] = r2
        acc[1, 1, 3] = r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 2, 0], acc[1, 2, 1], acc[1, 2, 2], acc[1, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa1, sfb2, k32, k32,
        )
        acc[1, 2, 0] = r0
        acc[1, 2, 1] = r1
        acc[1, 2, 2] = r2
        acc[1, 2, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 3, 0], acc[1, 3, 1], acc[1, 3, 2], acc[1, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa1, sfb3, k32, k32,
        )
        acc[1, 3, 0] = r0
        acc[1, 3, 1] = r1
        acc[1, 3, 2] = r2
        acc[1, 3, 3] = r3

        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, 3)

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, 3)


@cute.jit
def _mxfp8_ws_tma_producer_128x64_2stage(
    tma_a,
    mA_tma: cute.Tensor,
    tma_b,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    sA0: cute.Tensor,
    sB0: cute.Tensor,
    sA1: cute.Tensor,
    sB1: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr,
    mbar_full_1_ptr,
    mbar_full_0: cutlass.Uint32,
    mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32,
    mbar_empty_1: cutlass.Uint32,
    tm: cutlass.Int32,
    tn: cutlass.Int32,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    kp_start: cutlass.Int32,
    kp_end: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warp 8 (lane 0) 2-stage 2D TMA A/B + 1D bulk TMA scale producer for BM=128, BN=64, BK=128."""
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tAsA1, _ = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tBsB0, tBgB = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )
        tBsB1, _ = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )

        sa_rows = min_i32(cutlass.Int32(128), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(256)
        tx_bytes = cutlass.Uint32(16384 + 8192 + 256) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp_start) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2)
        )
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2)
        )
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(512)
        sf1_a = sf_base + cutlass.Uint32(768)
        sf1_b = sf_base + cutlass.Uint32(1280)

        empty_parity = cutlass.Int32(1)
        kp = kp_start
        kp_even_end = kp_end - cutlass.Int32(1)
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

        if kp < kp_end:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)


@cute.jit
def _mxfp8_ws_tma_consumer_128x64_2stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32,
    mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32,
    mbar_empty_1: cutlass.Uint32,
    kp_start: cutlass.Int32,
    kp_end: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..7 (4x2 layout, 32x32/warp -> 32 FP32 acc/thread) 2-stage BK=128 consumer."""
    warp_m = warp_id >> cutlass.Int32(1)
    warp_n = warp_id & cutlass.Int32(1)

    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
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

    stage0_base = smem_base
    stage1_base = smem_base + cutlass.Uint32(24576)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(768) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(768) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = kp_start
    kp_even_end = kp_end - cutlass.Int32(1)
    while kp < kp_even_end:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(
            stage0_base, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

        mbarrier_wait_u32(mbar_full_1, full_parity)
        sfa0 = lds32(sf1_a)
        sfa1 = lds32(sf1_a + cutlass.Uint32(64))
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(
            stage1_base, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc,
        )

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(2)

    if kp < kp_end:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(
            stage0_base, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

    return acc


@cute.kernel
def _dense_mxfp8_bf16_128x64_kernel(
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

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_128x64_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, cutlass.Int32(0), total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_128x64_2stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            cutlass.Int32(0), total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32cols_mi_pb(
            acc, 2, 0, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_128x64_sm120(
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
        _dense_mxfp8_bf16_128x64_kernel(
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
        _dense_mxfp8_bf16_128x64_kernel(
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
def _dense_mxfp8_quant_128x64_kernel(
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

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_128x64_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, cutlass.Int32(0), total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_128x64_2stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            cutlass.Int32(0), total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32cols_mi_pb(
            acc, 2, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_128x64_sm120(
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
        _dense_mxfp8_quant_128x64_kernel(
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
        _dense_mxfp8_quant_128x64_kernel(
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
