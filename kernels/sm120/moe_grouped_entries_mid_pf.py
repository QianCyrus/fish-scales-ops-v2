"""SM120 MoE AOT entrypoints for mid32 and pf64/pf64x256 tiles."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from .moe_grouped_tma_ws_body import _make_tma_layouts_2d, _moe_grouped_tma_ws_body

# Plain/Combine: STAGES=4, 1 CTA/SM (~87.2 KiB, all 4 stages of K=512 in flight, zero SM contention!)
# SwiGLU:        STAGES=2, 2 CTAs/SM (~46.4 KiB)

@cute.kernel
def moe_grouped_bf16_mid32_kernel(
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
        0, 32, 128, 4, 1,
    )


@cute.jit
def moe_grouped_bf16_mid32_sm120(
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
    sA_atom, sA_staged = _make_tma_layouts_2d(32, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_mid32_kernel(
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
        moe_grouped_bf16_mid32_kernel(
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
def moe_grouped_bf16_mid32x64s3_kernel(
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
        0, 32, 64, 3, 1,
    )


@cute.jit
def moe_grouped_bf16_mid32x64s3_sm120(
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
    sA_atom, sA_staged = _make_tma_layouts_2d(32, 3)
    sB_atom, sB_staged = _make_tma_layouts_2d(64, 3)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (64, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_mid32x64s3_kernel(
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
        moe_grouped_bf16_mid32x64s3_kernel(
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
def moe_grouped_swiglu_mid32_kernel(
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
        1, 32, 128, 2, 1,
    )


@cute.jit
def moe_grouped_swiglu_mid32_sm120(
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
    sA_atom, sA_staged = _make_tma_layouts_2d(32, 2)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_swiglu_mid32_kernel(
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
        moe_grouped_swiglu_mid32_kernel(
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
def moe_grouped_combine_mid32_kernel(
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
        2, 32, 128, 4, 1,
    )


@cute.jit
def moe_grouped_combine_mid32_sm120(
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
    sA_atom, sA_staged = _make_tma_layouts_2d(32, 4)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 4)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_combine_mid32_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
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
        moe_grouped_combine_mid32_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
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


# --- Prefill-64 Warp-Specialized 3D TMA (BM=64, BN=128, BK=128, STAGES=3, 288 thr, 1 CTA/SM) ---
# ~80.4 KiB SMEM, 8 math warps (2x4 = 32x32/warp -> 32 acc regs), 3-stage continuous TMA ring!

@cute.kernel
def moe_grouped_bf16_pf64_kernel(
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
        0, 64, 128, 3, 2,
    )


@cute.jit
def moe_grouped_bf16_pf64_sm120(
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
    sA_atom, sA_staged = _make_tma_layouts_2d(64, 3)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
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
        moe_grouped_bf16_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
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
def moe_grouped_swiglu_pf64_kernel(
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
        1, 64, 128, 3, 2,
    )


@cute.jit
def moe_grouped_swiglu_pf64_sm120(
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
    sA_atom, sA_staged = _make_tma_layouts_2d(64, 3)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_swiglu_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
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
        moe_grouped_swiglu_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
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
def moe_grouped_combine_pf64_kernel(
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
        2, 64, 128, 3, 2,
    )


@cute.jit
def moe_grouped_combine_pf64_sm120(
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
    sA_atom, sA_staged = _make_tma_layouts_2d(64, 3)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_combine_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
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
        moe_grouped_combine_pf64_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# --- Prefill-64x256 2-Stage 3D TMA (BM=64, BN=256, BK=128, STAGES=2, 288 thr, N%256==0) ---
# ~86.5 KiB SMEM, 8 math warps (2x4 = 32x64/warp -> 64 QMMAs/stage), zero-SMEM zero-barrier SwiGLU!

@cute.kernel
def moe_grouped_bf16_pf64x256_kernel(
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
        0, 64, 256, 2, 2,
    )


@cute.jit
def moe_grouped_bf16_pf64x256_sm120(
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
    sA_atom, sA_staged = _make_tma_layouts_2d(64, 2)
    sB_atom, sB_staged = _make_tma_layouts_2d(256, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (256, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_bf16_pf64x256_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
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
        moe_grouped_bf16_pf64x256_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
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
def moe_grouped_swiglu_pf64x256_kernel(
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
        1, 64, 256, 2, 2,
    )


@cute.jit
def moe_grouped_swiglu_pf64x256_sm120(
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
    sA_atom, sA_staged = _make_tma_layouts_2d(64, 2)
    sB_atom, sB_staged = _make_tma_layouts_2d(256, 2)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (256, 128))
    if pdl != cutlass.Int32(0):
        moe_grouped_swiglu_pf64x256_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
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
        moe_grouped_swiglu_pf64x256_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[288, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
