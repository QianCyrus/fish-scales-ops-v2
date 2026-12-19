"""SM120 MoE AOT entrypoints for masked, compact, and decode tiles."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from .moe_grouped_prefill_body import _moe_grouped_prefill_body
from .moe_grouped_tma_ws_body import _make_tma_layouts_2d, _moe_grouped_tma_ws_body

# Distinct @cute.kernel definitions & AOT Exported @cute.jit Entrypoints
# =============================================================================

# --- Prefill Masked (BM=128, BN=128, BK=128, STAGES=2, 288 threads) ---

@cute.kernel
def moe_grouped_masked_bf16_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, masked_m, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        0, 0,
    )


@cute.jit
def moe_grouped_masked_bf16_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_masked_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, D_u32,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_masked_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, D_u32,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_masked_swiglu_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, masked_m, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        1, 0,
    )


@cute.jit
def moe_grouped_masked_swiglu_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_masked_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, DQ_u32, SD_u8,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_masked_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, DQ_u32, SD_u8,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_masked_combine_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor, out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, masked_m, SA_u32,
        SA_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        2, 0,
    )


@cute.jit
def moe_grouped_masked_combine_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_masked_combine_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_masked_combine_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# --- Prefill Compact (BM=128, BN=128, BK=128, STAGES=2, 288 threads) ---

@cute.kernel
def moe_grouped_compact_bf16_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        0, 1,
    )


@cute.jit
def moe_grouped_compact_bf16_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_compact_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_compact_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_compact_swiglu_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        1, 1,
    )


@cute.jit
def moe_grouped_compact_swiglu_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_compact_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_compact_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_compact_combine_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, SA_u32,
        SA_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        2, 1,
    )


@cute.jit
def moe_grouped_compact_combine_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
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
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_tma_layouts_2d(128, 2)
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_compact_combine_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_compact_combine_kernel(
            tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# --- Decode Warp-Specialized 3D TMA (BM=16, BN=64, STAGES=4, masked+compact, 160 thr, 2 CTAs/SM) ---

@cute.kernel
def moe_grouped_bf16_decode_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, 16, 64, 4, 1,
    )


@cute.jit
def moe_grouped_bf16_decode_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(64, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (64, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_bf16_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_swiglu_decode_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        1, 16, 64, 4, 1,
    )


@cute.jit
def moe_grouped_swiglu_decode_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(64, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (64, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_swiglu_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_swiglu_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_combine_decode_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, SA_u32,
        SA_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        2, 16, 64, 4, 1,
    )


@cute.jit
def moe_grouped_combine_decode_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(64, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (64, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_combine_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_combine_decode_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


# --- Decode Wide-N Solo-CTA 3D TMA (BM=16, BN=128, BK=128, 160 thr) ---

@cute.kernel
def moe_grouped_bf16_dec16x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, 16, 128, 2, 1,
    )


@cute.jit
def moe_grouped_bf16_dec16x128_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 2)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_dec16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_bf16_dec16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_bf16_dec16x128s4_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, 16, 128, 4, 1,
    )


@cute.jit
def moe_grouped_bf16_dec16x128s4_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_dec16x128s4_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_bf16_dec16x128s4_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def moe_grouped_swiglu_dec16x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        1, 16, 128, 4, 1,
    )


@cute.jit
def moe_grouped_swiglu_dec16x128_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(16, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_swiglu_dec16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        moe_grouped_swiglu_dec16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[160, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
