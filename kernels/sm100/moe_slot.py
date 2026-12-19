"""SM100 MoE Family 1: Sm100MoESlotGemm (Swap-AB 128x64)."""
from __future__ import annotations
import cuda.bindings.driver as _cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import (
    Boolean,
    Float32,
    Int32,
    Int64,
    Uint8,
)
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync
from kernels.common.quant_math import (
    e8m0_from_amax_ue8m0,
    fabs_f32,
    fmax_f32,
    mul_rn_f32,
)
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_common import _Sm100BlockScaledGemmCommon
from .moe_ptx import (
    _atom_add_acq_rel_gpu_s32,
    _atom_add_relaxed_gpu_s32,
    _bf16_u16_from_f32,
    _fp8_from_float,
    _redux_max_nonneg_f32,
    _shfl_idx_f32,
    _shfl_idx_i32,
    _shfl_xor_f32,
    _silu_tanh_f32,
    _sm100_atom_word_index,
    _st_release_gpu_s32,
    _tma_l2_evict_first,
    _tma_l2_evict_last,
)

# 1. Sm100MoESlotGemm: Swap-AB 128x64, 8 AB stages, 3 Acc stages, NoSmem 32dp32b
#    Handles masked slot, compact slot, and compact token-tile modes.
# =============================================================================
class Sm100MoESlotGemm(_Sm100BlockScaledGemmCommon):
    """Swap-AB 128x64 persistent grouped MXFP8 GEMM (plain BF16 or fused SwiGLU FP8+SF).

    Orientation:
      A  = W   [G, N_w, K]    (TileM = 128 weight rows)
      B  = Act [R, K] or [G, m_cap, K] (TileN = 64 token rows)
      SFA = SW, SFB = SA (Sm1xx 128x4 atom layout; half=1 shifts TMEM SFB col by +2)
    """

    MMA_INST_BITS_K = 256
    MMA_INST_TILE_K = 4
    Q_STAGES = 4
    META_STRIDE = 5  # (w_m_tile, expert, tok_tile_q, live_rows, out_group)

    def __init__(self, fused_swiglu: bool = False, enable_pdl: bool = True, fp4_weights: bool = False):
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.use_2cta_instrs = False
        self.cluster_shape_mn = (1, 1)
        self.mma_tiler = (128, 64, 1)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.occupancy = 1

        self.fused_swiglu = bool(fused_swiglu)
        self.enable_pdl = bool(enable_pdl)
        self.fp4_weights = bool(fp4_weights)
        self._fso_set_epilogue(None)
        self._fso_set_weights_first(False, None)

        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * 6

        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3
        self.cta_sync_bar_id = 4

        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = 512

    def _setup_attributes(self):
        # Mixed kind::mxf8f6f4 (FP4xFP8) and MXFP8 both use Mma-K = 32; TMA U4_UNPACK_U8 expands FP4 into Uint8 SMEM.
        self.a_smem_dtype = cutlass.Uint8 if self.fp4_weights else self.a_dtype
        self.mma_inst_shape_mnk = (128, 64, self.MMA_INST_BITS_K // 8)
        self.mma_inst_shape_mnk_sfb = (128, 128, self.mma_inst_shape_mnk[2])

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
        self.mma_tiler = (128, 64, self.mma_inst_shape_mnk[2] * self.MMA_INST_TILE_K)
        self.mma_tiler_sfb = (128, 128, self.mma_inst_shape_mnk_sfb[2] * self.MMA_INST_TILE_K)
        self.cta_tile_shape_mnk = (128, 64, self.mma_tiler[2])
        self.cta_tile_shape_mnk_sfb = (128, 128, self.mma_tiler_sfb[2])

        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma_sfb.thr_id.shape,)
        )
        self.num_mcast_ctas_a = 1
        self.num_mcast_ctas_b = 1
        self.num_mcast_ctas_sfb = 1
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.is_sfb_mcast = False

        # NoSmem epilogue: 2 subtiles of (128, 32) using Ld32x32bOp(x32)
        self.epi_tile = (128, 32)
        self.epi_tile_n = 32
        self.num_acc_stage = 3  # 3 * 64 + 8 = 200 <= 512 TMEM cols
        self.num_ab_stage = 8   # 8 * 25.6 KB = 204.8 KB << 227 KB SMEM!
        self.num_c_stage = 0
        self.overlapping_accum = False

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_smem_dtype, self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage,
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage,
        )

        self.num_sfa_tmem_cols = 4
        self.num_sfb_tmem_cols = 4
        self.num_sf_tmem_cols = 8
        self.num_accumulator_tmem_cols = 64 * self.num_acc_stage

    @cute.jit
    def aot_entry(
        self,
        mAct: cute.Tensor,          # 1-D fp8_e4m3fn ([R*K] compact or [G*m_cap*K] masked)
        mW: cute.Tensor,            # 1-D fp8_e4m3fn ([G*N_w*K])
        mSAct_u8: cute.Tensor,      # 1-D uint8 (Sm1xx atom scales)
        mSW_u8: cute.Tensor,        # 1-D uint8 (Sm1xx atom scales)
        mOut0: cute.Tensor,         # 1-D uint16 (plain bf16 D) or uint8 (swiglu fp8 DQ)
        mOut1: cute.Tensor,         # 1-D uint8 (dummy [1] for plain, or SD_u8 for swiglu)
        mMaskedM: cute.Tensor,      # [G] int32
        mBlk0: cute.Tensor,         # [G+1] int32 (or dummy [1] if masked)
        mSlots: cute.Tensor,        # [G] int32 (slot_to_expert, or dummy [1] if use_slots==0)
        mSched: cute.Tensor,        # [>=2] int32 (work-stealing counter, or dummy [1])
        mTiles: cute.Tensor,        # [tiles_cap+1] int32 (slot_tiles, or dummy [1])
        N_w: Int32,                 # weight rows per expert (2*I for FC1, H for FC2)
        K: Int32,                   # contraction dim (H for FC1, I for FC2)
        G: Int32,                   # num_groups
        b_rows: Int32,              # R (compact) or m_cap (masked)
        b_groups: Int32,            # 1 (compact) or G (masked)
        sf_b_m: Int64,              # R//128 (compact) or ceil_div(m_cap,128) (masked)
        m_cap: Int32,               # row capacity (clamps masked_m in masked mode)
        max_active: Int32,          # slot bound S (<= G)
        tiles_cap: Int32,           # T (list_mode==1: mTiles[T] = live tile count)
        is_compact: Int32,          # 1 compact, 0 masked
        list_mode: Int32,           # 1 token-tile list, 0 slot/expert mode
        use_slots: Int32,           # 1 read mSlots[s], 0 direct expert s
        use_sched: Int32,           # 1 dynamic work-stealing via mSched[0..1], 0 static grid-stride
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        self.a_dtype = cutlass.Float4E2M1FN if self.fp4_weights else mW.element_type
        self.b_dtype = mAct.element_type
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.c_dtype = cutlass.BFloat16
        self.a_major_mode = tcgen05.OperandMajorMode.K
        self.b_major_mode = tcgen05.OperandMajorMode.K
        self.c_layout = utils.LayoutEnum.ROW_MAJOR
        self._setup_attributes()

        sf_nw = Int64(N_w >> Int32(7))
        sf_k = Int64(K >> Int32(7))
        g64 = Int64(G)
        bg64 = Int64(b_groups)

        w_iter = cute.recast_ptr(mW.iterator, dtype=cutlass.Float4E2M1FN) if cutlass.const_expr(self.fp4_weights) else mW.iterator
        a_tensor = cute.make_tensor(w_iter, cute.make_ordered_layout((N_w, K, G), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(mAct.iterator, cute.make_ordered_layout((b_rows, K, b_groups), order=(1, 0, 2)))
        c_dummy_layout = cute.make_ordered_layout((N_w, 64, 1), order=(1, 0, 2))
        c_tensor = cute.make_tensor(cute.recast_ptr(mOut0.iterator, dtype=cutlass.BFloat16), c_dummy_layout)

        b_sf_rows = Int32(sf_b_m) << Int32(7)
        sfa_tensor = cute.make_tensor(
            cute.recast_ptr(mSW_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((N_w, K, G), 32),
        )
        sfb_tensor = cute.make_tensor(
            cute.recast_ptr(mSAct_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((b_sf_rows, K, b_groups), 32),
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
        # Issue #13 Lever 3: Row-bounded TMA descriptors (8 / 16 / 32 / 64 token rows) aliasing sB
        tiled_mma_n8 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, (128, 8),
        )
        tiled_mma_n16 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, (128, 16),
        )
        tiled_mma_n32 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, (128, 32),
        )

        a_smem_one = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a_tensor, a_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.Uint8 if cutlass.const_expr(self.fp4_weights) else None),
        )
        b_smem_one = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            b_tensor, b_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        b8_one = cute.make_composed_layout(
            self.b_smem_layout_staged.inner, 0,
            cute.make_layout(((8, 32), 1, 4), stride=((128, 1), 0, 32)),
        )
        b16_one = cute.make_composed_layout(
            self.b_smem_layout_staged.inner, 0,
            cute.make_layout(((16, 32), 1, 4), stride=((128, 1), 0, 32)),
        )
        b32_one = cute.make_composed_layout(
            self.b_smem_layout_staged.inner, 0,
            cute.make_layout(((32, 32), 1, 4), stride=((128, 1), 0, 32)),
        )
        tma_atom_b8, tma_tensor_b8 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            b_tensor, b8_one, (128, 8, 128), tiled_mma_n8, self.cluster_layout_vmnk.shape,
        )
        tma_atom_b16, tma_tensor_b16 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            b_tensor, b16_one, (128, 16, 128), tiled_mma_n16, self.cluster_layout_vmnk.shape,
        )
        tma_atom_b32, tma_tensor_b32 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            b_tensor, b32_one, (128, 32, 128), tiled_mma_n32, self.cluster_layout_vmnk.shape,
        )
        sfa_smem_one = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            sfa_tensor, sfa_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        sfb_smem_one = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            sfb_tensor, sfb_smem_one, self.mma_tiler_sfb, tiled_mma_sfb, self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        a_bytes = cute.size_in_bytes(self.a_dtype, a_smem_one)
        b_bytes = cute.size_in_bytes(self.b_dtype, b_smem_one)
        sfa_bytes = cute.size_in_bytes(self.sf_dtype, sfa_smem_one)
        sfb_bytes = cute.size_in_bytes(self.sf_dtype, sfb_smem_one)
        self.base_tma_bytes = a_bytes + sfa_bytes + sfb_bytes
        self.num_tma_load_bytes = a_bytes + b_bytes + sfa_bytes + sfb_bytes
        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tq_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.Q_STAGES]
            tq_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.Q_STAGES]
            tmem_holding_buf: cutlass.Int32
            sTileQ: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.Q_STAGES * self.META_STRIDE], 16]
            sEpiMeta: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.num_acc_stage * self.META_STRIDE], 16]
            sAmax: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_smem_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        if pdl != Int32(0):
            self.kernel_slot(
                tiled_mma, tiled_mma_sfb, tiled_mma_n8, tiled_mma_n16, tiled_mma_n32,
                tma_atom_a, tma_tensor_a,
                tma_atom_b, tma_tensor_b,
                tma_atom_b8, tma_tensor_b8,
                tma_atom_b16, tma_tensor_b16,
                tma_atom_b32, tma_tensor_b32,
                tma_atom_sfa, tma_tensor_sfa,
                tma_atom_sfb, tma_tensor_sfb,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mOut0, mOut1, mMaskedM, mBlk0, mSlots, mSched, mTiles,
                N_w, K, G, b_rows, m_cap, max_active, tiles_cap,
                is_compact, list_mode, use_slots, use_sched, pdl,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(1, 1, 1),
                smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
                min_blocks_per_mp=1,
                stream=stream,
                use_pdl=True,
            )
        else:
            self.kernel_slot(
                tiled_mma, tiled_mma_sfb, tiled_mma_n8, tiled_mma_n16, tiled_mma_n32,
                tma_atom_a, tma_tensor_a,
                tma_atom_b, tma_tensor_b,
                tma_atom_b8, tma_tensor_b8,
                tma_atom_b16, tma_tensor_b16,
                tma_atom_b32, tma_tensor_b32,
                tma_atom_sfa, tma_tensor_sfa,
                tma_atom_sfb, tma_tensor_sfb,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mOut0, mOut1, mMaskedM, mBlk0, mSlots, mSched, mTiles,
                N_w, K, G, b_rows, m_cap, max_active, tiles_cap,
                is_compact, list_mode, use_slots, use_sched, pdl,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(1, 1, 1),
                smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
                min_blocks_per_mp=1,
                stream=stream,
                use_pdl=False,
            )

    @cute.kernel
    def kernel_slot(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tiled_mma_n8: cute.TiledMma,
        tiled_mma_n16: cute.TiledMma,
        tiled_mma_n32: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_b8: cute.CopyAtom,
        mB8_nkl: cute.Tensor,
        tma_atom_b16: cute.CopyAtom,
        mB16_nkl: cute.Tensor,
        tma_atom_b32: cute.CopyAtom,
        mB32_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        mC_dummy: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_tile: cute.Tile,
        mOut0: cute.Tensor,
        mOut1: cute.Tensor,
        mMaskedM: cute.Tensor,
        mBlk0: cute.Tensor,
        mSlots: cute.Tensor,
        mSched: cute.Tensor,
        mTiles: cute.Tensor,
        N_w: Int32,
        K: Int32,
        G: Int32,
        b_rows: Int32,
        m_cap: Int32,
        max_active: Int32,
        tiles_cap: Int32,
        is_compact: Int32,
        list_mode: Int32,
        use_slots: Int32,
        use_sched: Int32,
        pdl: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tidx, _, _ = cute.arch.thread_idx()
        lane = Int32(tidx) & Int32(31)

        # Overlap descriptor prefetch, SMEM mbar init & TMEM alloc with prior kernel!
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_b8)
            cpasync.prefetch_descriptor(tma_atom_b16)
            cpasync.prefetch_descriptor(tma_atom_b32)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        tq_full_ptr = storage.tq_full_mbar_ptr.data_ptr()
        tq_empty_ptr = storage.tq_empty_mbar_ptr.data_ptr()
        sTileQ = storage.sTileQ.get_tensor(cute.make_layout((self.Q_STAGES * self.META_STRIDE,)))
        sEpiMeta = storage.sEpiMeta.get_tensor(cute.make_layout((self.num_acc_stage * self.META_STRIDE,)))
        sAmax = storage.sAmax.get_tensor(cute.make_layout((128,)))

        ab_pipeline = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilog_warp_id)),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        if warp_idx == self.tma_warp_id:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.Q_STAGES):
                    cute.arch.mbarrier_init(tq_full_ptr + i, 1)
                    cute.arch.mbarrier_init(tq_empty_ptr + i, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sB_8 = storage.sB.get_tensor(
            cute.make_layout(((8, 32), 1, 4, self.num_ab_stage), stride=((128, 1), 0, 32, 8192)),
            swizzle=b_smem_layout_staged.inner,
        )
        sB_16 = storage.sB.get_tensor(
            cute.make_layout(((16, 32), 1, 4, self.num_ab_stage), stride=((128, 1), 0, 32, 8192)),
            swizzle=b_smem_layout_staged.inner,
        )
        sB_32 = storage.sB.get_tensor(
            cute.make_layout(((32, 32), 1, 4, self.num_ab_stage), stride=((128, 1), 0, 32, 8192)),
            swizzle=b_smem_layout_staged.inner,
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        gA = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gB8 = cute.local_tile(mB8_nkl, (8, 128), (None, None, None))
        gB16 = cute.local_tile(mB16_nkl, (16, 128), (None, None, None))
        gB32 = cute.local_tile(mB32_nkl, (32, 128), (None, None, None))
        gSFA = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFB = cute.local_tile(mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        gC_dummy = cute.local_tile(mC_dummy, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))

        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCgSFA = thr_mma.partition_A(gSFA)
        tCgSFB = thr_mma_sfb.partition_B(gSFB)
        tCgC_dummy = thr_mma.partition_C(gC_dummy)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)

        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3),
        )
        tBsB8, tBgB8 = cpasync.tma_partition(
            tma_atom_b8, 0, b_cta_layout, cute.group_modes(sB_8, 0, 3),
            cute.group_modes(tiled_mma_n8.get_slice(0).partition_B(gB8), 0, 3),
        )
        tBsB16, tBgB16 = cpasync.tma_partition(
            tma_atom_b16, 0, b_cta_layout, cute.group_modes(sB_16, 0, 3),
            cute.group_modes(tiled_mma_n16.get_slice(0).partition_B(gB16), 0, 3),
        )
        tBsB32, tBgB32 = cpasync.tma_partition(
            tma_atom_b32, 0, b_cta_layout, cute.group_modes(sB_32, 0, 3),
            cute.group_modes(tiled_mma_n32.get_slice(0).partition_B(gB32), 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA, tAgSFA = cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB, tBgSFB = cute.filter_zeros(tBsSFB), cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        k_tile_cnt = cute.arch.make_warp_uniform(K >> Int32(7))
        num_w_tiles = cute.arch.make_warp_uniform(N_w >> Int32(7))

        if pdl != Int32(0):
            griddepcontrol_wait()

        # =====================================================================
        # TMA Load + Work-Stealing Warp
        # =====================================================================
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            w_pol = _tma_l2_evict_first()
            x_pol = _tma_l2_evict_last()

            num_items = Int32(0)
            if list_mode != Int32(0):
                num_items = cute.arch.make_warp_uniform(mTiles[tiles_cap])
            else:
                num_items = cute.arch.make_warp_uniform(max_active)
            total_tiles = cute.arch.make_warp_uniform(num_items * num_w_tiles)

            q_idx = Int32(0)
            q_phase = Int32(1)
            q_pushed = Int32(0)

            next_static = Int32(bidx)
            keep_going = Boolean(1)
            while keep_going:
                draw = Int32(0)
                if use_sched != Int32(0):
                    if lane == Int32(0):
                        draw = _atom_add_relaxed_gpu_s32(mSched.iterator, Int32(1))
                    draw = cute.arch.make_warp_uniform(_shfl_idx_i32(draw, Int32(0)))
                else:
                    draw = cute.arch.make_warp_uniform(next_static)
                    next_static = next_static + Int32(gdimx)

                if draw >= total_tiles:
                    keep_going = Boolean(0)
                else:
                    item_idx = draw // num_w_tiles
                    w_m_tile = draw - item_idx * num_w_tiles

                    expert = Int32(-1)
                    tok_tile_q = Int32(0)
                    live_rows = Int32(0)
                    out_group = Int32(0)

                    if list_mode != Int32(0):
                        ent = cute.arch.make_warp_uniform(mTiles[item_idx])
                        if ent >= Int32(0):
                            tok_tile_q = ent & Int32(0x3FFF)
                            expert = (ent >> Int32(14)) & Int32(0x3FF)
                            live_rows = ((ent >> Int32(24)) & Int32(0x3F)) + Int32(1)
                            out_group = Int32(0)
                    else:
                        if use_slots != Int32(0):
                            expert = cute.arch.make_warp_uniform(mSlots[item_idx])
                        else:
                            expert = item_idx
                        if expert >= Int32(0) and expert < G:
                            cnt = cute.arch.make_warp_uniform(mMaskedM[expert])
                            if is_compact == Int32(0) and cnt > m_cap:
                                cnt = m_cap
                            if cnt > Int32(64):
                                cnt = Int32(64)
                            if cnt > Int32(0):
                                live_rows = cnt
                                if is_compact != Int32(0):
                                    tok_tile_q = cute.arch.make_warp_uniform(mBlk0[expert]) << Int32(1)
                                    out_group = Int32(0)
                                else:
                                    tok_tile_q = Int32(0)
                                    out_group = expert

                    if expert >= Int32(0) and live_rows > Int32(0):
                        # Push live tile metadata to MMA warp
                        if q_pushed >= Int32(self.Q_STAGES):
                            cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
                        if lane == Int32(0):
                            base_q = q_idx * Int32(self.META_STRIDE)
                            sTileQ[base_q + Int32(0)] = w_m_tile
                            sTileQ[base_q + Int32(1)] = expert
                            sTileQ[base_q + Int32(2)] = tok_tile_q
                            sTileQ[base_q + Int32(3)] = live_rows
                            sTileQ[base_q + Int32(4)] = out_group
                            cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)
                        q_pushed = q_pushed + Int32(1)
                        q_idx = q_idx + Int32(1)
                        if q_idx == Int32(self.Q_STAGES):
                            q_idx = Int32(0)
                            q_phase = q_phase ^ Int32(1)

                        # Issue row-bounded TMA loads across K (8/16/32/64 rows -> zero dead-row DRAM!)
                        sfb_n = tok_tile_q >> Int32(1)
                        b_l = Int32(0) if is_compact != Int32(0) else expert
                        tAgA_s = tAgA[(None, w_m_tile, None, expert)]
                        tAgSFA_s = tAgSFA[(None, w_m_tile, None, expert)]
                        tBgSFB_s = tBgSFB[(None, sfb_n, None, b_l)]

                        row_tier = Int32(3)
                        stage_tx = Int32(self.base_tma_bytes + 8192)
                        if live_rows <= Int32(8):
                            row_tier = Int32(0)
                            stage_tx = Int32(self.base_tma_bytes + 1024)
                        elif live_rows <= Int32(16):
                            row_tier = Int32(1)
                            stage_tx = Int32(self.base_tma_bytes + 2048)
                        elif live_rows <= Int32(32):
                            row_tier = Int32(2)
                            stage_tx = Int32(self.base_tma_bytes + 4096)

                        tBgB8_s = tBgB8[(None, tok_tile_q << Int32(3), None, b_l)]
                        tBgB16_s = tBgB16[(None, tok_tile_q << Int32(2), None, b_l)]
                        tBgB32_s = tBgB32[(None, tok_tile_q << Int32(1), None, b_l)]
                        tBgB_s = tBgB[(None, tok_tile_q, None, b_l)]

                        ab_producer_state.reset_count()
                        peek = Boolean(1)
                        if ab_producer_state.count < k_tile_cnt:
                            peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _kb in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek, expected_tx=stage_tx)
                            kb = ab_producer_state.count
                            st = ab_producer_state.index
                            bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                            cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                            if row_tier == Int32(0):
                                cute.copy(tma_atom_b8, tBgB8_s[(None, kb)], tBsB8[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            elif row_tier == Int32(1):
                                cute.copy(tma_atom_b16, tBgB16_s[(None, kb)], tBsB16[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            elif row_tier == Int32(2):
                                cute.copy(tma_atom_b32, tBgB32_s[(None, kb)], tBsB32[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            else:
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                            cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            ab_producer_state.advance()
                            peek = Boolean(1)
                            if ab_producer_state.count < k_tile_cnt:
                                peek = ab_pipeline.producer_try_acquire(ab_producer_state)

            # Push exit sentinel (expert = -1) to MMA warp
            if q_pushed >= Int32(self.Q_STAGES):
                cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
            if lane == Int32(0):
                base_q = q_idx * Int32(self.META_STRIDE)
                sTileQ[base_q + Int32(1)] = Int32(-1)
                cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)

            # Reset work-stealing counter [0..1] to 0 on last finishing CTA (exact 0.3.0 contract)
            if use_sched != Int32(0):
                if lane == Int32(0):
                    done_prev = _atom_add_acq_rel_gpu_s32(mSched.iterator + Int32(1), Int32(1))
                    if done_prev == Int32(gdimx) - Int32(1):
                        _st_release_gpu_s32(mSched.iterator, Int32(0))
                        _st_release_gpu_s32(mSched.iterator + Int32(1), Int32(0))

            if pdl != Int32(0):
                griddepcontrol_launch_dependents()

            ab_pipeline.producer_tail(ab_producer_state)

        # =====================================================================
        # MMA Warp
        # =====================================================================
        if warp_idx == self.mma_warp_id:
            cute.arch.barrier(barrier_id=self.tmem_alloc_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.sf_dtype)
            tCtSFA = cute.make_tensor(
                sfa_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_smem_layout_staged, (None, None, None, 0))
                ),
            )
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols, dtype=self.sf_dtype
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            num_kphases = cute.size(tCrA, mode=[2])

            q_idx = Int32(0)
            q_phase = Int32(0)
            mma_running = Boolean(1)
            while mma_running:
                cute.arch.mbarrier_wait(tq_full_ptr + q_idx, q_phase)
                base_q = q_idx * Int32(self.META_STRIDE)
                w_m_tile = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(0)])
                expert = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(1)])
                tok_tile_q = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(2)])
                live_rows = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(3)])
                out_group = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(4)])
                cute.arch.sync_warp()
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive(tq_empty_ptr + q_idx)
                q_idx = q_idx + Int32(1)
                if q_idx == Int32(self.Q_STAGES):
                    q_idx = Int32(0)
                    q_phase = q_phase ^ Int32(1)

                acc_pipeline.producer_acquire(acc_producer_state)
                if lane == Int32(0):
                    base_e = acc_producer_state.index * Int32(self.META_STRIDE)
                    sEpiMeta[base_e + Int32(0)] = w_m_tile
                    sEpiMeta[base_e + Int32(1)] = expert
                    sEpiMeta[base_e + Int32(2)] = tok_tile_q
                    sEpiMeta[base_e + Int32(3)] = live_rows
                    sEpiMeta[base_e + Int32(4)] = out_group

                if expert < Int32(0):
                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    mma_running = Boolean(0)
                else:
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    # TileN=64 SFB shift: half=0 -> col 0, half=1 -> col 2
                    sfb_off = (tok_tile_q & Int32(1)) << Int32(1)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + sfb_off,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)

                    ab_consumer_state.reset_count()
                    peek = Boolean(1)
                    if ab_consumer_state.count < k_tile_cnt:
                        peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _kb in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        ab_pipeline.consumer_wait(ab_consumer_state, peek)
                        s2t_stage = (None, None, None, None, ab_consumer_state.index)
                        cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[s2t_stage], tCtSFA_s2t)
                        cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[s2t_stage], tCtSFB_s2t)
                        for kp in cutlass.range_constexpr(num_kphases):
                            kcoord = (None, None, kp, ab_consumer_state.index)
                            sf_coord = (None, None, kp)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_coord].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_mma[sf_coord].iterator)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kcoord], tCrB[kcoord], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_consumer_state)
                        ab_consumer_state.advance()
                        peek = Boolean(1)
                        if ab_consumer_state.count < k_tile_cnt:
                            peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()

            acc_pipeline.producer_tail(acc_producer_state)

        # =====================================================================
        # Epilogue Warps (4 warps = 128 threads, Ld32x32bOp(x32) NoSmem)
        # =====================================================================
        if warp_idx < self.mma_warp_id:
            epilog_threads = 32 * len(self.epilog_warp_id)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(self.num_tmem_alloc_cols, tmem_holding_buf, is_two_cta=False)
            cute.arch.barrier(barrier_id=self.tmem_alloc_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            epi_tidx = Int32(tidx)
            epi_warp = epi_tidx >> Int32(5)
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgC_dummy, epi_tile, False,
            )

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            inter = N_w >> Int32(1)
            num_kp_i = inter >> Int32(7)
            sf_group_words = Int64(((b_rows + Int32(127)) >> Int32(7)) * Int32(128)) * Int64(num_kp_i)
            is_gate = (epi_tidx & Int32(1)) == Int32(0)
            stores_sf = (epi_warp & Int32(1)) == Int32(0)
            partner_warp = epi_warp ^ Int32(1)

            epi_running = Boolean(1)
            while epi_running:
                acc_pipeline.consumer_wait(acc_consumer_state)
                base_e = acc_consumer_state.index * Int32(self.META_STRIDE)
                w_m_tile = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(0)])
                expert = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(1)])
                tok_tile_q = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(2)])
                live_rows = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(3)])
                out_group = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(4)])

                if expert < Int32(0):
                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    epi_running = Boolean(0)
                else:
                    tTR_tAcc = cute.group_modes(
                        tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)], 3, 5
                    )
                    w_row = w_m_tile * Int32(128) + epi_tidx
                    tok_row_base = (tok_tile_q << Int32(6)) if is_compact != Int32(0) else Int32(0)

                    if cutlass.const_expr(not self.fused_swiglu):
                        # Plain BF16 store: 2 chunks of 32 tokens, skipping chunk 1 if live_rows <= 32!
                        group_row_base = Int64(out_group) * Int64(b_rows) + Int64(tok_row_base)
                        for sub in cutlass.range_constexpr(2):
                            c0 = Int32(sub * 32)
                            if c0 < live_rows:
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                                lim = live_rows - c0
                                if lim > Int32(32):
                                    lim = Int32(32)
                                for blk8 in cutlass.range_constexpr(4):
                                    if Int32(blk8 * 8) < lim:
                                        for off in cutlass.range_constexpr(8):
                                            t = blk8 * 8 + off
                                            if Int32(t) < lim:
                                                dst_idx = (group_row_base + Int64(c0 + Int32(t))) * Int64(N_w) + Int64(w_row)
                                                mOut0[dst_idx] = _bf16_u16_from_f32(tTR_rAcc[t])
                    else:
                        # Exact 0.3.0 fused SwiGLU 3-pass store in 32-token chunks
                        j = w_row >> Int32(1)
                        jb = j & Int32(-32)
                        kp = jb >> Int32(7)
                        sf_byte = (jb >> Int32(5)) & Int32(3)
                        group_row_base = Int64(out_group) * Int64(b_rows) + Int64(tok_row_base)
                        sf_group_byte_base = Int64(out_group) * sf_group_words * Int64(4)

                        for sub in cutlass.range_constexpr(2):
                            c0 = Int32(sub * 32)
                            if c0 < live_rows:
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                                lim = live_rows - c0
                                if lim > Int32(32):
                                    lim = Int32(32)
                                # Pass 1: pair gate/up via shfl_xor(1), compute SiLU*up & warp amax
                                for blk8 in cutlass.range_constexpr(4):
                                    if Int32(blk8 * 8) < lim:
                                        for off in cutlass.range_constexpr(8):
                                            t = blk8 * 8 + off
                                            if Int32(t) < lim:
                                                mine = tTR_rAcc[t]
                                                other = _shfl_xor_f32(mine, Int32(1))
                                                g_v = mine if is_gate else other
                                                u_v = other if is_gate else mine
                                                v = mul_rn_f32(_silu_tanh_f32(g_v), u_v)
                                                tTR_rAcc[t] = v
                                                a = _redux_max_nonneg_f32(fabs_f32(v))
                                                if lane == Int32(0):
                                                    sAmax[epi_warp * Int32(32) + Int32(t)] = a
                                cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)

                                # Pass 2: 1 lane per token derives UE8M0 scale & writes 1 scale byte
                                ax = Float32(1.0)
                                if lane < lim:
                                    ax = fmax_f32(
                                        sAmax[epi_warp * Int32(32) + lane],
                                        sAmax[partner_warp * Int32(32) + lane],
                                    )
                                ax = fmax_f32(ax, Float32(0.0) if cutlass.const_expr(self.fp4_weights) else Float32(1e-10))
                                qs_lane, byte_u32, _ = e8m0_from_amax_ue8m0(ax, allow_min_scale=self.fp4_weights)
                                if stores_sf and lane < lim:
                                    row_local = tok_row_base + c0 + lane
                                    word = _sm100_atom_word_index(row_local, kp, num_kp_i)
                                    mOut1[sf_group_byte_base + word * Int64(4) + Int64(sf_byte)] = Uint8(Int32(byte_u32))

                                # Pass 3: quantize & store 1 FP8 byte per even lane per live token
                                for blk8 in cutlass.range_constexpr(4):
                                    if Int32(blk8 * 8) < lim:
                                        for off in cutlass.range_constexpr(8):
                                            t = blk8 * 8 + off
                                            if Int32(t) < lim:
                                                qs = _shfl_idx_f32(qs_lane, Int32(t))
                                                if is_gate:
                                                    dst_idx = (group_row_base + Int64(c0 + Int32(t))) * Int64(inter) + Int64(j)
                                                    mOut0[dst_idx] = _fp8_from_float(mul_rn_f32(tTR_rAcc[t], qs))
                                if cutlass.const_expr(sub == 0):
                                    if live_rows > Int32(32):
                                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)

                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

            if cutlass.const_expr(self.overlapping_accum):
                cute.arch.fence_view_async_tmem_load()
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            cute.arch.barrier(barrier_id=self.tmem_dealloc_sync_bar_id, number_of_threads=epilog_threads)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.dealloc_tmem(acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=False)


# =============================================================================
