"""SM120 MoE MXFP4 AOT kernel definitions and exported entrypoints."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from .moe_mxfp4_prefill import _moe_grouped_prefill_body
from .moe_mxfp4_tma_ws import _make_tma_layouts_2d, _moe_grouped_tma_ws_body

@cute.kernel
def _moe_grouped_prefill_fp4_bf16_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
    COMPACT: cutlass.Constexpr[int],
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        0, COMPACT,
    )


@cute.kernel
def _moe_grouped_prefill_fp4_swiglu_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
    COMPACT: cutlass.Constexpr[int],
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        1, COMPACT,
    )


@cute.kernel
def _moe_grouped_3d_fp4_bf16_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    STAGES: cutlass.Constexpr[int], WM_WARPS: cutlass.Constexpr[int],
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, BM, BN, STAGES, WM_WARPS,
    )


@cute.kernel
def _moe_grouped_3d_fp4_swiglu_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    STAGES: cutlass.Constexpr[int], WM_WARPS: cutlass.Constexpr[int],
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        1, BM, BN, STAGES, WM_WARPS,
    )


@cute.jit
def moe_grouped_masked_bf16_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(128, 3, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3, 64)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_prefill_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, masked_m, D_u32,
            num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl, 0,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)
    else:
        _moe_grouped_prefill_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, masked_m, D_u32,
            num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl, 0,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100)


@cute.jit
def moe_grouped_masked_swiglu_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(128, 3, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3, 64)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_prefill_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, masked_m, DQ_u32, SD_u8,
            num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl, 0,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)
    else:
        _moe_grouped_prefill_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, masked_m, DQ_u32, SD_u8,
            num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl, 0,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100)


@cute.jit
def moe_grouped_compact_bf16_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32, stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(128, 3, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3, 64)
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_prefill_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl, 1,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)
    else:
        _moe_grouped_prefill_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl, 1,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100)


@cute.jit
def moe_grouped_compact_swiglu_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32, stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(128, 3, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3, 64)
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_prefill_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl, 1,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)
    else:
        _moe_grouped_prefill_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl, 1,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100)


@cute.jit
def _launch_moe_3d_fp4_bf16(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    STAGES: cutlass.Constexpr[int], WM_WARPS: cutlass.Constexpr[int],
    MIN_BLOCKS: cutlass.Constexpr[int],
):
    sA_atom, sA_staged = _make_tma_layouts_2d(BM, STAGES, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(BN, STAGES, 64)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (BM, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (BN, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_3d_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
            BM, BN, STAGES, WM_WARPS,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128 * WM_WARPS + 32, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=MIN_BLOCKS,
            preferred_smem_carveout=100,
        )
    else:
        _moe_grouped_3d_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
            BM, BN, STAGES, WM_WARPS,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128 * WM_WARPS + 32, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=MIN_BLOCKS,
            preferred_smem_carveout=100,
        )


@cute.jit
def _launch_moe_3d_fp4_swiglu(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    STAGES: cutlass.Constexpr[int], WM_WARPS: cutlass.Constexpr[int],
    MIN_BLOCKS: cutlass.Constexpr[int],
):
    sA_atom, sA_staged = _make_tma_layouts_2d(BM, STAGES, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(BN, STAGES, 64)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (BM, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (BN, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_3d_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
            BM, BN, STAGES, WM_WARPS,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128 * WM_WARPS + 32, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=MIN_BLOCKS,
            preferred_smem_carveout=100,
        )
    else:
        _moe_grouped_3d_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
            BM, BN, STAGES, WM_WARPS,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128 * WM_WARPS + 32, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=MIN_BLOCKS,
            preferred_smem_carveout=100,
        )


@cute.jit
def moe_grouped_bf16_decode_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_bf16(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        16, 64, 6, 1, 2,
    )


@cute.jit
def moe_grouped_swiglu_decode_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_swiglu(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        16, 64, 6, 1, 2,
    )


@cute.jit
def moe_grouped_bf16_dec16x128_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    # BM=16, BN=128, STAGES=4, ~47.8 KiB -> 2 CTAs/SM!
    _launch_moe_3d_fp4_bf16(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        16, 128, 4, 1, 2,
    )


@cute.jit
def moe_grouped_bf16_dec16x128s4_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    # BM=16, BN=128, STAGES=6, ~69.7 KiB -> deep 6-stage solo-CTA decode!
    _launch_moe_3d_fp4_bf16(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        16, 128, 6, 1, 1,
    )


@cute.jit
def moe_grouped_swiglu_dec16x128_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    # BM=16, BN=128, STAGES=4, ~48.3 KiB -> 2 CTAs/SM!
    _launch_moe_3d_fp4_swiglu(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        16, 128, 4, 1, 2,
    )


@cute.jit
def moe_grouped_bf16_pf64_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_bf16(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        64, 128, 4, 2, 1,
    )


@cute.jit
def moe_grouped_swiglu_pf64_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_swiglu(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        64, 128, 4, 2, 1,
    )


@cute.jit
def moe_grouped_bf16_pf64x256_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_bf16(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        64, 256, 3, 2, 1,
    )


@cute.jit
def moe_grouped_swiglu_pf64x256_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_swiglu(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        64, 256, 3, 2, 1,
    )
