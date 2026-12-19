"""SM120 Dense MXFP4 quant-out, 64x64, 32x64, Split-K, and 128x64 kernels."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from kernels.common.epilogue import (
    apply_dense_epilogue_pair,
    bf16_u16_to_f32,
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    lds128,
    lds32,
    lds64,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    named_barrier_sync,
    stg128_u32,
    stg64_f32,
    sts32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2, fp4_ldsm_constants as _fp4_ldsm_constants
from kernels.common.quant_math import u32_as_float
from kernels.common.sync import pdl_prologue_gated
from .dense_mxfp4_stages import (
    _THREADS_WS5,
    _THREADS_WS9,
    _drain_quant_128x128,
    _epilogue_bf16_32x64,
    _epilogue_bf16_64x64,
    _make_dense_staged_layout,
    _mxfp8_compute_stage_128x64_bk128,
    _mxfp8_ws_tma_consumer_128x128_staged,
    _mxfp8_ws_tma_consumer_32x64_fp4_bk128,
    _mxfp8_ws_tma_consumer_64x64_fp4_bk128,
    _mxfp8_ws_tma_producer_128x128_staged,
    _mxfp8_ws_tma_producer_32x64_fp4_bk128,
    _mxfp8_ws_tma_producer_64x64_fp4_bk128,
    _stage_acc_f32_to_smem_128x128,
    _sts64_f32,
    _zero_sf_smem,
)

@cute.kernel
def _dense_mxfp8_quant_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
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
    STAGES = 3
    SF_TOTAL = STAGES * 1024
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((SF_TOTAL,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2 * STAGES,)), byte_alignment=128)

    sA_base = cutlass.Uint32(sA.iterator.toint())
    sB_base = cutlass.Uint32(sB.iterator.toint())
    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    mbar_f0 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_e0 = mbar_f0 + cutlass.Uint32(STAGES * 8)

    _zero_sf_smem(sf_base, SF_TOTAL, tidx, _THREADS_WS9)
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_init_u32(mbar_f0 + cutlass.Uint32(st * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_e0 + cutlass.Uint32(st * 8), cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = (N + cutlass.Int32(127)) >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_128x128_staged(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA, sB, sf_base, s_mbar, mbar_f0, mbar_e0,
            tm, tn, m0, n0, N, m_pad, total_kp, lane, STAGES,
        )
    else:
        acc = _mxfp8_ws_tma_consumer_128x128_staged(
            sA_base, sB_base, sf_base, mbar_f0, mbar_e0,
            total_kp, warp_id, lane, STAGES,
        )
        _stage_acc_f32_to_smem_128x128(acc, sA_base)
        _drain_quant_128x128(
            sA_base, bias_u16, out_q_u8, out_sf_i32, m0, n0, M, N, m_pad, has_bias, act_code,
        )


@cute.jit
def _launch_dense_mxfp8_quant(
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
    STAGES = 3
    b_cols = 64
    sA_atom, sA_staged = _make_dense_staged_layout(128, 128, STAGES)
    sB_atom, sB_staged = _make_dense_staged_layout(128, b_cols, STAGES)
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_atom, (128, 128),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_atom, (128, b_cols),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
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
        _dense_mxfp8_quant_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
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


@cute.jit
def dense_mxfp8_quant_sm120_fp4(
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
    _launch_dense_mxfp8_quant(
        A_u8, B_u8, SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
        M, N, K, m_pad, has_bias, act_code, swizzle_log2, grid_x, pdl, stream,
    )


@cute.kernel
def _dense_mxfp8_bf16_64x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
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
    N_SF = 3
    STAGES = 3
    SF_TOTAL = N_SF * 512
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((SF_TOTAL,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2 * STAGES,)), byte_alignment=128)

    sA_base = cutlass.Uint32(sA.iterator.toint())
    sB_base = cutlass.Uint32(sB.iterator.toint())
    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    mbar_f0 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_e0 = mbar_f0 + cutlass.Uint32(STAGES * 8)

    _zero_sf_smem(sf_base, SF_TOTAL, tidx, _THREADS_WS5)
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_init_u32(mbar_f0 + cutlass.Uint32(st * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_e0 + cutlass.Uint32(st * 8), cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = (N + cutlass.Int32(63)) >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_64x64_fp4_bk128(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA, sB, sf_base, s_mbar, mbar_f0, mbar_e0,
            tm, tn, m0, n0, N, m_pad, tiles_m, cutlass.Int32(0), total_kp, lane, STAGES,
        )
    else:
        acc = _mxfp8_ws_tma_consumer_64x64_fp4_bk128(
            sA_base, sB_base, sf_base, mbar_f0, mbar_e0,
            cutlass.Int32(0), total_kp, warp_id, lane, STAGES,
        )
        _epilogue_bf16_64x64(acc, sA_base, bias_u16, res_u16, D_u16, m0, n0, M, N, has_bias, has_res, act_code)


@cute.jit
def _launch_dense_mxfp8_bf16_64x64(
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
    STAGES = 3
    a_cols = 128
    sA_atom, sA_staged = _make_dense_staged_layout(64, a_cols, STAGES)
    sB_atom, sB_staged = _make_dense_staged_layout(64, 64, STAGES)
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_atom, (64, a_cols),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_atom, (64, 64),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_64x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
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
        _dense_mxfp8_bf16_64x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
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


@cute.jit
def dense_mxfp8_bf16_64x64_sm120_fp4(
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
    _launch_dense_mxfp8_bf16_64x64(
        A_u8, B_u8, SA_i32, SB_i32, bias_u16, res_u16, D_u16,
        M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, grid_x, pdl, stream,
    )


@cute.kernel
def _dense_mxfp8_bf16_32x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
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
    N_SF = 4
    STAGES = 4
    SF_TOTAL = N_SF * 384
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((SF_TOTAL,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2 * STAGES,)), byte_alignment=128)

    sA_base = cutlass.Uint32(sA.iterator.toint())
    sB_base = cutlass.Uint32(sB.iterator.toint())
    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    mbar_f0 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_e0 = mbar_f0 + cutlass.Uint32(STAGES * 8)

    _zero_sf_smem(sf_base, SF_TOTAL, tidx, _THREADS_WS5)
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_init_u32(mbar_f0 + cutlass.Uint32(st * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_e0 + cutlass.Uint32(st * 8), cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = (N + cutlass.Int32(63)) >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_32x64_fp4_bk128(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA, sB, sf_base, s_mbar, mbar_f0, mbar_e0,
            tm, tn, m0, n0, N, m_pad, tiles_m, total_kp, lane, STAGES,
        )
    else:
        acc = _mxfp8_ws_tma_consumer_32x64_fp4_bk128(
            sA_base, sB_base, sf_base, mbar_f0, mbar_e0,
            total_kp, warp_id, lane, STAGES,
        )
        _epilogue_bf16_32x64(acc, sA_base, bias_u16, res_u16, D_u16, m0, n0, M, N, has_bias, has_res, act_code)


@cute.jit
def _launch_dense_mxfp8_bf16_32x64(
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
    STAGES = 4
    a_cols = 128
    sA_atom, sA_staged = _make_dense_staged_layout(32, a_cols, STAGES)
    sB_atom, sB_staged = _make_dense_staged_layout(64, 64, STAGES)
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_atom, (32, a_cols),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_atom, (64, 64),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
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
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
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


@cute.jit
def dense_mxfp8_bf16_32x64_sm120_fp4(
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
    _launch_dense_mxfp8_bf16_32x64(
        A_u8, B_u8, SA_i32, SB_i32, bias_u16, res_u16, D_u16,
        M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, grid_x, pdl, stream,
    )


@cute.kernel
def _dense_mxfp8_splitk_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_f32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    N_SF = 3
    STAGES = 3
    SF_TOTAL = N_SF * 512
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((SF_TOTAL,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2 * STAGES,)), byte_alignment=128)

    sA_base = cutlass.Uint32(sA.iterator.toint())
    sB_base = cutlass.Uint32(sB.iterator.toint())
    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    mbar_f0 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_e0 = mbar_f0 + cutlass.Uint32(STAGES * 8)

    _zero_sf_smem(sf_base, SF_TOTAL, tidx, _THREADS_WS5)
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_init_u32(mbar_f0 + cutlass.Uint32(st * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_e0 + cutlass.Uint32(st * 8), cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = (N + cutlass.Int32(63)) >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(6)

    total_kp = K >> cutlass.Int32(7)
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_64x64_fp4_bk128(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA, sB, sf_base, s_mbar, mbar_f0, mbar_e0,
            tm, tn, m0, n0, N, m_pad, tiles_m, kp_start, kp_end, lane, STAGES,
        )
    else:
        acc = _mxfp8_ws_tma_consumer_64x64_fp4_bk128(
            sA_base, sB_base, sf_base, mbar_f0, mbar_e0,
            kp_start, kp_end, warp_id, lane, STAGES,
        )
        warp_m = warp_id >> cutlass.Int32(1)
        warp_n = warp_id & cutlass.Int32(1)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)
        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_f32.iterator.toint())
        for mi in cutlass.range_constexpr(2):
            rA = m0 + (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            for ni in cutlass.range_constexpr(4):
                c0 = n0 + (warp_n << cutlass.Int32(5)) + cutlass.Int32(ni * 8) + (tid << cutlass.Int32(1))
                if (rA < M) and (c0 < N):
                    idxA = slice_base + cutlass.Int64(rA) * cutlass.Int64(N) + cutlass.Int64(c0)
                    stg64_f32(gP_base + cutlass.Uint64(idxA << cutlass.Int64(2)), acc[mi, ni, 0], acc[mi, ni, 1])
                if (rB < M) and (c0 < N):
                    idxB = slice_base + cutlass.Int64(rB) * cutlass.Int64(N) + cutlass.Int64(c0)
                    stg64_f32(gP_base + cutlass.Uint64(idxB << cutlass.Int64(2)), acc[mi, ni, 2], acc[mi, ni, 3])


@cute.jit
def _launch_dense_mxfp8_splitk(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_f32: cute.Tensor,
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
    STAGES = 3
    a_cols = 128
    sA_atom, sA_staged = _make_dense_staged_layout(64, a_cols, STAGES)
    sB_atom, sB_staged = _make_dense_staged_layout(64, 64, STAGES)
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_atom, (64, a_cols),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_atom, (64, 64),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_splitk_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_i32, SB_i32, partials_f32,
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
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_i32, SB_i32, partials_f32,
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


@cute.jit
def dense_mxfp8_splitk_sm120_fp4(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_f32: cute.Tensor,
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
    _launch_dense_mxfp8_splitk(
        A_u8, B_u8, SA_i32, SB_i32, partials_f32,
        M, N, K, m_pad, split_k, swizzle_log2, grid_x, pdl, stream,
    )

@cute.jit
def _mxfp8_ws_tma_producer_128x64_staged(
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
    """Warp 8 (lane 0) STAGES-stage 2D TMA A/B + 1D bulk TMA scale producer for BM=128, BN=64, BK=128."""
    if lane == cutlass.Int32(0):
        b_cols = 64
        sb_tile_bytes = 4096
        gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (64, b_cols), (tn, None))

        sa_rows = min_i32(cutlass.Int32(128), m_pad - m0)
        sb_rows = min_i32(cutlass.Int32(64), N - n0)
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
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 768), gSA_p, sa_bytes, mf)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 768 + 512), gSB_p, sb_bytes, mf)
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
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 768), gSA_p, sa_bytes, mf)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(st * 768 + 512), gSB_p, sb_bytes, mf)
                gSA_p = gSA_p + gSA_step
                gSB_p = gSB_p + gSB_step
                kp = kp + cutlass.Int32(1)


@cute.jit
def _mxfp8_ws_tma_consumer_128x64_staged(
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
    """Warps 0..7 (4x2 layout, 32x32/warp) STAGES-stage BK=128 consumer."""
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

    b_row0 = (warp_n << cutlass.Int32(5)) + lane
    b_c0 = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    ldB_off0 = cutlass.Uint32((b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    src_lo, src_hi, sel_pmt = _fp4_ldsm_constants(lane)
    sb_stage = 4096

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(STAGES - 1) < total_kp:
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_wait_u32(mbar_f0 + cutlass.Uint32(st * 8), full_parity)
            sf_a = sf_base + cutlass.Uint32(st * 768) + sf_a_off
            sf_b = sf_base + cutlass.Uint32(st * 768) + sf_b_off
            sfa0 = lds32(sf_a)
            sfa1 = lds32(sf_a + cutlass.Uint32(64))
            sfb0 = lds32(sf_b)
            sfb1 = lds32(sf_b + cutlass.Uint32(32))
            sfb2 = lds32(sf_b + cutlass.Uint32(64))
            sfb3 = lds32(sf_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_128x64_bk128(
                sA_base + cutlass.Uint32(st * 16384),
                sB_base + cutlass.Uint32(st * sb_stage),
                ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3,
                mbar_e0 + cutlass.Uint32(st * 8), acc, src_lo, src_hi, sel_pmt,
            )
        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(STAGES)

    for st in cutlass.range_constexpr(STAGES - 1):
        if kp < total_kp:
            mbarrier_wait_u32(mbar_f0 + cutlass.Uint32(st * 8), full_parity)
            sf_a = sf_base + cutlass.Uint32(st * 768) + sf_a_off
            sf_b = sf_base + cutlass.Uint32(st * 768) + sf_b_off
            sfa0 = lds32(sf_a)
            sfa1 = lds32(sf_a + cutlass.Uint32(64))
            sfb0 = lds32(sf_b)
            sfb1 = lds32(sf_b + cutlass.Uint32(32))
            sfb2 = lds32(sf_b + cutlass.Uint32(64))
            sfb3 = lds32(sf_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_128x64_bk128(
                sA_base + cutlass.Uint32(st * 16384),
                sB_base + cutlass.Uint32(st * sb_stage),
                ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3,
                mbar_e0 + cutlass.Uint32(st * 8), acc, src_lo, src_hi, sel_pmt,
            )
            kp = kp + cutlass.Int32(1)

    return acc


@cute.jit
def _epilogue_bf16_128x64(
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
    """BF16 epilogue for 128x64 (256 math threads: 16 KiB BF16 identity / 32 KiB FP32 epilogue)."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(1)
    warp_n = warp_id & cutlass.Int32(1)
    group = lane >> cutlass.Int32(2)
    tid = lane & cutlass.Int32(3)
    gD_base = cutlass.Uint64(D_u16.iterator.toint())
    r_base = tidx >> cutlass.Int32(3)   # 0..31
    q = tidx & cutlass.Int32(7)         # 0..7 (8 bf16/thread -> 64 cols!)
    col0 = n0 + (q << cutlass.Int32(3))
    has_epi = has_bias | has_res | act_code

    p_end = cutlass.Int32(4)
    rem_rows = M - m0
    if rem_rows < cutlass.Int32(128):
        p_end = (rem_rows + cutlass.Int32(31)) >> cutlass.Int32(5)

    if has_epi == cutlass.Int32(0):
        named_barrier_sync(1, 256)
        for mi in cutlass.range_constexpr(2):
            rA = (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            for ni in cutlass.range_constexpr(4):
                c8 = (warp_n << cutlass.Int32(2)) + cutlass.Int32(ni)
                c8_sw = c8 ^ group
                off_in = (c8_sw << cutlass.Int32(4)) + (tid << cutlass.Int32(2))
                sts32(smem_base + cutlass.Uint32((rA << cutlass.Int32(7)) + off_in), f32x2_to_bf16x2(acc[mi, ni, 0], acc[mi, ni, 1]))
                sts32(smem_base + cutlass.Uint32((rB << cutlass.Int32(7)) + off_in), f32x2_to_bf16x2(acc[mi, ni, 2], acc[mi, ni, 3]))
        named_barrier_sync(1, 256)

        c8_sw_r = q ^ (r_base & cutlass.Int32(7))
        p = cutlass.Int32(0)
        while p < p_end:
            r_tile = r_base + (p << cutlass.Int32(5))
            m = m0 + r_tile
            if (m < M) and (col0 < N):
                u0, u1, u2, u3 = lds128(smem_base + cutlass.Uint32((r_tile << cutlass.Int32(7)) + (c8_sw_r << cutlass.Int32(4))))
                row_off = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(col0)
                stg128_u32(gD_base + cutlass.Uint64(row_off << cutlass.Int64(1)), u0, u1, u2, u3)
            p = p + cutlass.Int32(1)
    else:
        in_c4_0 = (tid & cutlass.Int32(1)) << cutlass.Int32(1)
        c4_tid = tid >> cutlass.Int32(1)
        named_barrier_sync(1, 256)
        for mi in cutlass.range_constexpr(2):
            rA = (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            for ni in cutlass.range_constexpr(4):
                c4 = (warp_n << cutlass.Int32(3)) + cutlass.Int32(ni * 2) + c4_tid
                c4_sw = c4 ^ group
                off_in = (c4_sw << cutlass.Int32(4)) + (in_c4_0 << cutlass.Int32(2))
                _sts64_f32(smem_base + cutlass.Uint32((rA << cutlass.Int32(8)) + off_in), acc[mi, ni, 0], acc[mi, ni, 1])
                _sts64_f32(smem_base + cutlass.Uint32((rB << cutlass.Int32(8)) + off_in), acc[mi, ni, 2], acc[mi, ni, 3])
        named_barrier_sync(1, 256)

        c4_lo = (q << cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
        c4_hi = ((q << cutlass.Int32(1)) + cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
        p = cutlass.Int32(0)
        while p < p_end:
            r_tile = r_base + (p << cutlass.Int32(5))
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


@cute.kernel
def _dense_mxfp8_bf16_128x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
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
    STAGES = 3
    SF_TOTAL = STAGES * 768
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((SF_TOTAL,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2 * STAGES,)), byte_alignment=128)

    sA_base = cutlass.Uint32(sA.iterator.toint())
    sB_base = cutlass.Uint32(sB.iterator.toint())
    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    mbar_f0 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_e0 = mbar_f0 + cutlass.Uint32(STAGES * 8)

    _zero_sf_smem(sf_base, SF_TOTAL, tidx, _THREADS_WS9)
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_init_u32(mbar_f0 + cutlass.Uint32(st * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_e0 + cutlass.Uint32(st * 8), cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = (N + cutlass.Int32(63)) >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_128x64_staged(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA, sB, sf_base, s_mbar, mbar_f0, mbar_e0,
            tm, tn, m0, n0, N, m_pad, total_kp, lane, STAGES,
        )
    else:
        acc = _mxfp8_ws_tma_consumer_128x64_staged(
            sA_base, sB_base, sf_base, mbar_f0, mbar_e0,
            total_kp, warp_id, lane, STAGES,
        )
        _epilogue_bf16_128x64(acc, sA_base, bias_u16, res_u16, D_u16, m0, n0, M, N, has_bias, has_res, act_code)


@cute.jit
def _launch_dense_mxfp8_bf16_128x64(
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
    STAGES = 3
    b_cols = 64
    sA_atom, sA_staged = _make_dense_staged_layout(128, 128, STAGES)
    sB_atom, sB_staged = _make_dense_staged_layout(64, b_cols, STAGES)
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_atom, (128, 128),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_atom, (64, b_cols),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_128x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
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
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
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


@cute.jit
def dense_mxfp8_bf16_128x64_sm120_fp4(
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
    _launch_dense_mxfp8_bf16_128x64(
        A_u8, B_u8, SA_i32, SB_i32, bias_u16, res_u16, D_u16,
        M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, grid_x, pdl, stream,
    )
