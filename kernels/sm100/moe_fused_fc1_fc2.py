"""SM100 MoE Family 2: Sm100MoEFusedFc1Fc2Gemm (persistent FC1+FC2)."""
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
    Uint16,
    Uint32,
    Uint8,
)
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync
from kernels.common.quant_math import (
    e8m0_from_amax_ue8m0,
    fabs_f32,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32,
)
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_common import _Sm100BlockScaledGemmCommon
from .moe_ptx import (
    _atom_add_acq_rel_gpu_s32,
    _atom_add_relaxed_gpu_s32,
    _bf16_u16_from_f32,
    _bf16x2_pack_f32,
    _fast_divmod_pos,
    _fence_proxy_async_global,
    _fp8_from_float,
    _ld_acquire_gpu_s32,
    _ld_relaxed_gpu_s32,
    _popc_ballot_ne_neg1,
    _red_add_release_gpu_u32,
    _redux_max_nonneg_f32,
    _shfl_idx_f32,
    _shfl_idx_i32,
    _shfl_xor_f32,
    _shfl_xor_i32,
    _silu_tanh_f32,
    _sm100_atom_word_index,
    _st_global_v4_u32,
    _tma_l2_evict_first,
    _tma_l2_evict_last,
    _wait_deferred_draw_or_exhausted,
    _wait_fc1_done,
)

# 2. Sm100MoEFusedFc1Fc2Gemm: Single Persistent Swap-AB 128x64 Fused FC1 + FC2
#    Supports BOTH compact slot mode (m_cap <= 64) AND token-tile mode (m_cap > 64)
#    Exact 0.3.0 slot_sched & slot_tiles contract + L2 W2 prefetch while spinning!
# =============================================================================
class Sm100MoEFusedFc1Fc2Gemm(_Sm100BlockScaledGemmCommon):
    """Single persistent 128x64 Swap-AB kernel running compact FC1 (SwiGLU+MXFP8) -> FC2 (BF16)."""

    MMA_INST_BITS_K = 256
    MMA_INST_TILE_K = 4
    Q_STAGES = 2
    META_STRIDE = 8  # (w_m_tile, expert, tok_tile_q, live_rows, is_fc2, sched_word_idx, fc1_ready/rel_inc, need_fence)

    def __init__(self, enable_pdl: bool = True, fp4_weights: bool = False):
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.use_2cta_instrs = False
        self.cluster_shape_mn = (1, 1)
        self.mma_tiler = (128, 64, 1)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.occupancy = 1

        self.enable_pdl = bool(enable_pdl)
        self.fp4_weights = bool(fp4_weights)
        self._fso_set_epilogue(None)
        self._fso_set_weights_first(False, None)

        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.sched_warp_id = 6
        self.threads_per_cta = 32 * 7

        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3
        self.cta_sync_bar_id = 4

        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = 512

    def _setup_attributes(self):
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

        self.epi_tile = (128, 32)
        self.epi_tile_n = 32
        self.num_acc_stage = 4
        self.num_ab_stage = 8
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
        mA1: cute.Tensor,          # 1-D fp8_e4m3fn ([R * H])
        mW13: cute.Tensor,         # 1-D fp8_e4m3fn ([G * 2*I * H])
        mSA1_u8: cute.Tensor,      # 1-D uint8 (Sm1xx atom for [R, H])
        mSW13_u8: cute.Tensor,     # 1-D uint8 (Sm1xx atom for [G, 2*I, H])
        mW2: cute.Tensor,          # 1-D fp8_e4m3fn ([G * H * I])
        mSW2_u8: cute.Tensor,      # 1-D uint8 (Sm1xx atom for [G, H, I])
        mDQ: cute.Tensor,          # 1-D fp8_e4m3fn ([R * I])
        mSD_u8: cute.Tensor,       # 1-D uint8 (Sm1xx atom for [R, I])
        mDN_u16: cute.Tensor,      # 1-D uint16 ([R * H])
        mBlk0: cute.Tensor,        # [G+1] int32
        mSched: cute.Tensor,       # [2 + 2*G (+ B)] int32
        mTiles: cute.Tensor,       # [tiles_cap + 1] int32 (or dummy [1] in slot mode)
        R: Int32,
        G: Int32,
        H: Int32,
        I: Int32,
        max_active: Int32,
        tiles_cap: Int32,
        list_mode: Int32,
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        self.a_dtype = cutlass.Float4E2M1FN if self.fp4_weights else mW13.element_type
        self.b_dtype = mA1.element_type
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.c_dtype = cutlass.BFloat16
        self.a_major_mode = tcgen05.OperandMajorMode.K
        self.b_major_mode = tcgen05.OperandMajorMode.K
        self.c_layout = utils.LayoutEnum.ROW_MAJOR
        self._setup_attributes()

        two_i = I << Int32(1)
        sf_r = Int64(R >> Int32(7))
        sf_h = Int64(H >> Int32(7))
        sf_2i = Int64(two_i >> Int32(7))
        sf_i = Int64(I >> Int32(7))
        g64 = Int64(G)

        w13_iter = cute.recast_ptr(mW13.iterator, dtype=cutlass.Float4E2M1FN) if cutlass.const_expr(self.fp4_weights) else mW13.iterator
        w13_t = cute.make_tensor(w13_iter, cute.make_ordered_layout((two_i, H, G), order=(1, 0, 2)))
        a1_t = cute.make_tensor(mA1.iterator, cute.make_ordered_layout((R, H, 1), order=(1, 0, 2)))
        sw13_t = cute.make_tensor(
            cute.recast_ptr(mSW13_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((two_i, H, G), 32),
        )
        sa1_t = cute.make_tensor(
            cute.recast_ptr(mSA1_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((R, H, 1), 32),
        )

        w2_iter = cute.recast_ptr(mW2.iterator, dtype=cutlass.Float4E2M1FN) if cutlass.const_expr(self.fp4_weights) else mW2.iterator
        w2_t = cute.make_tensor(w2_iter, cute.make_ordered_layout((H, I, G), order=(1, 0, 2)))
        dq_t = cute.make_tensor(mDQ.iterator, cute.make_ordered_layout((R, I, 1), order=(1, 0, 2)))
        sw2_t = cute.make_tensor(
            cute.recast_ptr(mSW2_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((H, I, G), 32),
        )
        sd_t = cute.make_tensor(
            cute.recast_ptr(mSD_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((R, I, 1), 32),
        )
        c_tensor = cute.make_tensor(
            cute.recast_ptr(mDN_u16.iterator, dtype=cutlass.BFloat16),
            cute.make_ordered_layout((H, 64, 1), order=(1, 0, 2)),
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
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
        b_smem_one = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        sfa_smem_one = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        sfb_smem_one = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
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

        tma_w13, tma_t_w13 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            w13_t, a_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.Uint8 if cutlass.const_expr(self.fp4_weights) else None),
        )
        tma_a1, tma_t_a1 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a1_t, b_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        tma_a1_8, tma_t_a1_8 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a1_t, b8_one, (128, 8, 128), tiled_mma_n8, self.cluster_layout_vmnk.shape,
        )
        tma_a1_16, tma_t_a1_16 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a1_t, b16_one, (128, 16, 128), tiled_mma_n16, self.cluster_layout_vmnk.shape,
        )
        tma_a1_32, tma_t_a1_32 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a1_t, b32_one, (128, 32, 128), tiled_mma_n32, self.cluster_layout_vmnk.shape,
        )
        tma_sw13, tma_t_sw13 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            sw13_t, sfa_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_sa1, tma_t_sa1 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            sa1_t, sfb_smem_one, self.mma_tiler_sfb, tiled_mma_sfb, self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        tma_w2, tma_t_w2 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            w2_t, a_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.Uint8 if cutlass.const_expr(self.fp4_weights) else None),
        )
        tma_dq, tma_t_dq = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            dq_t, b_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        tma_dq_8, tma_t_dq_8 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            dq_t, b8_one, (128, 8, 128), tiled_mma_n8, self.cluster_layout_vmnk.shape,
        )
        tma_dq_16, tma_t_dq_16 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            dq_t, b16_one, (128, 16, 128), tiled_mma_n16, self.cluster_layout_vmnk.shape,
        )
        tma_dq_32, tma_t_dq_32 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            dq_t, b32_one, (128, 32, 128), tiled_mma_n32, self.cluster_layout_vmnk.shape,
        )
        tma_sw2, tma_t_sw2 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            sw2_t, sfa_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_sd, tma_t_sd = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            sd_t, sfb_smem_one, self.mma_tiler_sfb, tiled_mma_sfb, self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        mDQ_u8 = cute.make_tensor(
            cute.recast_ptr(mDQ.iterator, dtype=Uint8),
            cute.make_layout((Int64(R) * Int64(I),)),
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
            sq_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.Q_STAGES]
            sq_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.Q_STAGES]
            tmem_holding_buf: cutlass.Int32
            sSchedQ: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.Q_STAGES * self.META_STRIDE], 16]
            sTileQ: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.Q_STAGES * self.META_STRIDE], 16]
            sEpiMeta: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.num_acc_stage * self.META_STRIDE], 16]
            sAmax: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]
            sEpi: cute.struct.Align[cute.struct.MemRange[Uint32, 32 * 68], 16]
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
            self.kernel_fused(
                tiled_mma, tiled_mma_sfb, tiled_mma_n8, tiled_mma_n16, tiled_mma_n32,
                tma_w13, tma_t_w13, tma_a1, tma_t_a1, tma_a1_8, tma_t_a1_8, tma_a1_16, tma_t_a1_16, tma_a1_32, tma_t_a1_32,
                tma_sw13, tma_t_sw13, tma_sa1, tma_t_sa1,
                tma_w2, tma_t_w2, tma_dq, tma_t_dq, tma_dq_8, tma_t_dq_8, tma_dq_16, tma_t_dq_16, tma_dq_32, tma_t_dq_32,
                tma_sw2, tma_t_sw2, tma_sd, tma_t_sd,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mDQ_u8, mSD_u8, mDN_u16, mBlk0, mSched, mTiles,
                G, H, I, max_active, tiles_cap, list_mode, pdl,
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
            self.kernel_fused(
                tiled_mma, tiled_mma_sfb, tiled_mma_n8, tiled_mma_n16, tiled_mma_n32,
                tma_w13, tma_t_w13, tma_a1, tma_t_a1, tma_a1_8, tma_t_a1_8, tma_a1_16, tma_t_a1_16, tma_a1_32, tma_t_a1_32,
                tma_sw13, tma_t_sw13, tma_sa1, tma_t_sa1,
                tma_w2, tma_t_w2, tma_dq, tma_t_dq, tma_dq_8, tma_t_dq_8, tma_dq_16, tma_t_dq_16, tma_dq_32, tma_t_dq_32,
                tma_sw2, tma_t_sw2, tma_sd, tma_t_sd,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mDQ_u8, mSD_u8, mDN_u16, mBlk0, mSched, mTiles,
                G, H, I, max_active, tiles_cap, list_mode, pdl,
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
    def kernel_fused(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tiled_mma_n8: cute.TiledMma,
        tiled_mma_n16: cute.TiledMma,
        tiled_mma_n32: cute.TiledMma,
        tma_w13: cute.CopyAtom, mW13_mkl: cute.Tensor,
        tma_a1: cute.CopyAtom, mA1_nkl: cute.Tensor,
        tma_a1_8: cute.CopyAtom, mA1_8_nkl: cute.Tensor,
        tma_a1_16: cute.CopyAtom, mA1_16_nkl: cute.Tensor,
        tma_a1_32: cute.CopyAtom, mA1_32_nkl: cute.Tensor,
        tma_sw13: cute.CopyAtom, mSW13_mkl: cute.Tensor,
        tma_sa1: cute.CopyAtom, mSA1_nkl: cute.Tensor,
        tma_w2: cute.CopyAtom, mW2_mkl: cute.Tensor,
        tma_dq: cute.CopyAtom, mDQ_nkl: cute.Tensor,
        tma_dq_8: cute.CopyAtom, mDQ_8_nkl: cute.Tensor,
        tma_dq_16: cute.CopyAtom, mDQ_16_nkl: cute.Tensor,
        tma_dq_32: cute.CopyAtom, mDQ_32_nkl: cute.Tensor,
        tma_sw2: cute.CopyAtom, mSW2_mkl: cute.Tensor,
        tma_sd: cute.CopyAtom, mSD_nkl: cute.Tensor,
        mC_dummy: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_tile: cute.Tile,
        mDQ_u8: cute.Tensor,
        mSD_u8: cute.Tensor,
        mDN_u16: cute.Tensor,
        mBlk0: cute.Tensor,
        mSched: cute.Tensor,
        mTiles: cute.Tensor,
        G: Int32,
        H: Int32,
        I: Int32,
        max_active: Int32,
        tiles_cap: Int32,
        list_mode: Int32,
        pdl: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tidx, _, _ = cute.arch.thread_idx()
        lane = Int32(tidx) & Int32(31)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        tq_full_ptr = storage.tq_full_mbar_ptr.data_ptr()
        tq_empty_ptr = storage.tq_empty_mbar_ptr.data_ptr()
        sq_full_ptr = storage.sq_full_mbar_ptr.data_ptr()
        sq_empty_ptr = storage.sq_empty_mbar_ptr.data_ptr()
        sSchedQ = storage.sSchedQ.get_tensor(cute.make_layout((self.Q_STAGES * self.META_STRIDE,)))
        sTileQ = storage.sTileQ.get_tensor(cute.make_layout((self.Q_STAGES * self.META_STRIDE,)))
        sEpiMeta = storage.sEpiMeta.get_tensor(cute.make_layout((self.num_acc_stage * self.META_STRIDE,)))
        sAmax = storage.sAmax.get_tensor(cute.make_layout((128,)))
        sEpi_u32 = storage.sEpi.get_tensor(cute.make_layout((32 * 68,)))
        sEpi_u16 = cute.make_tensor(
            cute.recast_ptr(storage.sEpi.data_ptr(), dtype=Uint16),
            cute.make_layout((32 * 136,)),
        )
        sEpi_u8 = cute.make_tensor(
            cute.recast_ptr(storage.sEpi.data_ptr(), dtype=Uint8),
            cute.make_layout((32 * 80,)),
        )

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
                    cute.arch.mbarrier_init(sq_full_ptr + i, 1)
                    cute.arch.mbarrier_init(sq_empty_ptr + i, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta)
        # Overlap TMA descriptor prefetch AFTER cta_sync_bar_id (zero stall on Warps 0..4, 6!)
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_w13)
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_a1_8)
            cpasync.prefetch_descriptor(tma_a1_16)
            cpasync.prefetch_descriptor(tma_a1_32)
            cpasync.prefetch_descriptor(tma_sw13)
            cpasync.prefetch_descriptor(tma_sa1)
            cpasync.prefetch_descriptor(tma_w2)
            cpasync.prefetch_descriptor(tma_dq)
            cpasync.prefetch_descriptor(tma_dq_8)
            cpasync.prefetch_descriptor(tma_dq_16)
            cpasync.prefetch_descriptor(tma_dq_32)
            cpasync.prefetch_descriptor(tma_sw2)
            cpasync.prefetch_descriptor(tma_sd)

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

        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        thr_mma_n8 = tiled_mma_n8.get_slice(0)
        thr_mma_n16 = tiled_mma_n16.get_slice(0)
        thr_mma_n32 = tiled_mma_n32.get_slice(0)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)

        # FC1 TMA partitions (full 64-row + row-bounded 8/16/32-row)
        gW13 = cute.local_tile(mW13_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gA1 = cute.local_tile(mA1_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gA1_8 = cute.local_tile(mA1_8_nkl, (8, 128), (None, None, None))
        gA1_16 = cute.local_tile(mA1_16_nkl, (16, 128), (None, None, None))
        gA1_32 = cute.local_tile(mA1_32_nkl, (32, 128), (None, None, None))
        gSW13 = cute.local_tile(mSW13_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSA1 = cute.local_tile(mSA1_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        tAsW13, tAgW13 = cpasync.tma_partition(tma_w13, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(thr_mma.partition_A(gW13), 0, 3))
        tBsA1, tBgA1 = cpasync.tma_partition(tma_a1, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(thr_mma.partition_B(gA1), 0, 3))
        tBsA1_8, tBgA1_8 = cpasync.tma_partition(tma_a1_8, 0, b_cta_layout, cute.group_modes(sB_8, 0, 3), cute.group_modes(thr_mma_n8.partition_B(gA1_8), 0, 3))
        tBsA1_16, tBgA1_16 = cpasync.tma_partition(tma_a1_16, 0, b_cta_layout, cute.group_modes(sB_16, 0, 3), cute.group_modes(thr_mma_n16.partition_B(gA1_16), 0, 3))
        tBsA1_32, tBgA1_32 = cpasync.tma_partition(tma_a1_32, 0, b_cta_layout, cute.group_modes(sB_32, 0, 3), cute.group_modes(thr_mma_n32.partition_B(gA1_32), 0, 3))
        tAsSW13, tAgSW13 = cpasync.tma_partition(tma_sw13, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(thr_mma.partition_A(gSW13), 0, 3))
        tBsSA1, tBgSA1 = cpasync.tma_partition(tma_sa1, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(thr_mma_sfb.partition_B(gSA1), 0, 3))
        tAsSW13, tAgSW13 = cute.filter_zeros(tAsSW13), cute.filter_zeros(tAgSW13)
        tBsSA1, tBgSA1 = cute.filter_zeros(tBsSA1), cute.filter_zeros(tBgSA1)

        # FC2 TMA partitions (full 64-row + row-bounded 8/16/32-row)
        gW2 = cute.local_tile(mW2_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gDQ = cute.local_tile(mDQ_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gDQ_8 = cute.local_tile(mDQ_8_nkl, (8, 128), (None, None, None))
        gDQ_16 = cute.local_tile(mDQ_16_nkl, (16, 128), (None, None, None))
        gDQ_32 = cute.local_tile(mDQ_32_nkl, (32, 128), (None, None, None))
        gSW2 = cute.local_tile(mSW2_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSD = cute.local_tile(mSD_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        tAsW2, tAgW2 = cpasync.tma_partition(tma_w2, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(thr_mma.partition_A(gW2), 0, 3))
        tBsDQ, tBgDQ = cpasync.tma_partition(tma_dq, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(thr_mma.partition_B(gDQ), 0, 3))
        tBsDQ_8, tBgDQ_8 = cpasync.tma_partition(tma_dq_8, 0, b_cta_layout, cute.group_modes(sB_8, 0, 3), cute.group_modes(thr_mma_n8.partition_B(gDQ_8), 0, 3))
        tBsDQ_16, tBgDQ_16 = cpasync.tma_partition(tma_dq_16, 0, b_cta_layout, cute.group_modes(sB_16, 0, 3), cute.group_modes(thr_mma_n16.partition_B(gDQ_16), 0, 3))
        tBsDQ_32, tBgDQ_32 = cpasync.tma_partition(tma_dq_32, 0, b_cta_layout, cute.group_modes(sB_32, 0, 3), cute.group_modes(thr_mma_n32.partition_B(gDQ_32), 0, 3))
        tAsSW2, tAgSW2 = cpasync.tma_partition(tma_sw2, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(thr_mma.partition_A(gSW2), 0, 3))
        tBsSD, tBgSD = cpasync.tma_partition(tma_sd, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(thr_mma_sfb.partition_B(gSD), 0, 3))
        tAsSW2, tAgSW2 = cute.filter_zeros(tAsSW2), cute.filter_zeros(tAgSW2)
        tBsSD, tBgSD = cute.filter_zeros(tBsSD), cute.filter_zeros(tBgSD)

        gC_dummy = cute.local_tile(mC_dummy, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
        tCgC_dummy = thr_mma.partition_C(gC_dummy)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        t1 = cute.arch.make_warp_uniform((I << Int32(1)) >> Int32(7))
        t2 = cute.arch.make_warp_uniform(H >> Int32(7))
        k1 = cute.arch.make_warp_uniform(H >> Int32(7))
        k2 = cute.arch.make_warp_uniform(I >> Int32(7))

        # Wait for prior grid AFTER all 14 TMA partitions & tensor layouts are set up!
        if pdl != Int32(0):
            griddepcontrol_wait()

        # =====================================================================
        # Dedicated Scheduler Warp (Warp 6): 2-stage lookahead behind TMA!
        #   - FC1-first work queue, including the first draw. Never reserve work for a
        #     blockIdx: an FC2 waiter can otherwise occupy the last SM in a green stream
        #     while its FC1 producer is still waiting to be scheduled.
        #   - fso_wait_deferred_draw: holds Round-2 draw on unready Round-1 FC2 CTAs
        #     so finishing FC1 CTAs immediately claim remaining FC2 tiles
        #   - Zero mBlk0[expert] load in slot mode when blocks_total == live_entries
        #   - Register tile cache (mTiles[0..7] + prev_item) & L2 panel-0 prefetch
        # =====================================================================
        if warp_idx == self.sched_warp_id:
            # Overlap the first ticket with the independent routing loads below. A ticket
            # represents one tile or an aligned pair; only resident CTAs can claim one.
            first_ticket = Int32(0)
            if lane == Int32(0):
                first_ticket = _atom_add_relaxed_gpu_s32(mSched.iterator, Int32(1))
            live_entries = Int32(0)
            unit_blk = Int32(0)
            tile_lane0 = Int32(-1)
            tile_lane1 = Int32(-1)
            tile_lane2 = Int32(0)
            tile_lane3 = Int32(0)
            tile_lane4 = Int32(0)
            tile_lane5 = Int32(0)
            tile_lane6 = Int32(0)
            tile_lane7 = Int32(0)
            tiles_cached = Boolean(0)
            if list_mode != Int32(0):
                # Parallel 1-hop preload of mTiles[0..31] alongside mTiles[tiles_cap]!
                if lane < tiles_cap:
                    tile_lane0 = mTiles[lane]
                live_entries = cute.arch.make_warp_uniform(mTiles[tiles_cap])
                if live_entries <= Int32(32):
                    tiles_cached = Boolean(1)
            else:
                # Parallel 1-hop preload of packed slot facts[0..63] alongside mBlk0[G]!
                fact_cap = max_active if max_active < G else G
                if lane < fact_cap:
                    tile_lane0 = mSched[Int32(2) + G + lane]
                if lane + Int32(32) < fact_cap:
                    tile_lane1 = mSched[Int32(2) + G + lane + Int32(32)]
                cand_raw = cute.arch.make_warp_uniform(mBlk0[G])
                cand = cand_raw
                if cand > fact_cap:
                    cand = fact_cap
                if cand <= Int32(0):
                    live_entries = Int32(0)
                elif cand <= Int32(64):
                    live_entries = cute.arch.make_warp_uniform(
                        _popc_ballot_ne_neg1(tile_lane0) + _popc_ballot_ne_neg1(tile_lane1)
                    )
                    if cand_raw == live_entries:
                        unit_blk = Int32(1)
                    tiles_cached = Boolean(1)
                elif cute.arch.make_warp_uniform(mSched[Int32(2) + G + cand - Int32(1)]) != Int32(-1):
                    live_entries = cand
                    if cand_raw == cand:
                        unit_blk = Int32(1)
                else:
                    lo = Int32(0)
                    hi = cand - Int32(1)
                    while lo < hi:
                        mid = (lo + hi) >> Int32(1)
                        if cute.arch.make_warp_uniform(mSched[Int32(2) + G + mid]) != Int32(-1):
                            lo = mid + Int32(1)
                        else:
                            hi = mid
                    live_entries = lo

            d1 = cute.arch.make_warp_uniform(live_entries * t1)
            d_total = cute.arch.make_warp_uniform(d1 + live_entries * t2)
            use_pair = Int32(0)
            if (
                d_total >= Int32(14) * Int32(gdimx)
                and (t1 & Int32(1)) == Int32(0)
                and (t2 & Int32(1)) == Int32(0)
            ):
                use_pair = Int32(1)
            step = Int32(2) if use_pair != Int32(0) else Int32(1)
            # Both t1 and t2 are even for pairs, so no ticket crosses an FC1/FC2
            # boundary. The grid size only informs the small-tail load-balancing hint.
            ticket_limit = cute.arch.make_warp_uniform(d_total >> use_pair)
            wave_tiles = cute.arch.make_warp_uniform(Int32(gdimx) * step)
            rem_tiles = cute.arch.make_warp_uniform(d_total - wave_tiles)
            hold_cap = d1 if d1 < wave_tiles else wave_tiles

            sq_idx = Int32(0)
            sq_phase = Int32(1)
            sq_pushed = Int32(0)
            is_first_draw = Boolean(1)
            prev_item_idx = Int32(-1)
            prev_ent = Int32(0)

            keep_going = Boolean(1)
            while keep_going:
                draw = Int32(0)
                if is_first_draw:
                    draw = cute.arch.make_warp_uniform(_shfl_idx_i32(first_ticket, Int32(0))) * step
                    is_first_draw = Boolean(0)
                elif rem_tiles <= Int32(0):
                    draw = d_total
                else:
                    if lane == Int32(0):
                        if _ld_relaxed_gpu_s32(mSched.iterator) >= ticket_limit:
                            draw = d_total
                        else:
                            draw = _atom_add_relaxed_gpu_s32(mSched.iterator, Int32(1)) * step
                    draw = cute.arch.make_warp_uniform(_shfl_idx_i32(draw, Int32(0)))

                if draw >= d_total:
                    keep_going = Boolean(0)
                else:
                    is_fc2 = Int32(1) if draw >= d1 else Int32(0)
                    item_idx = Int32(0)
                    w_m_tile = Int32(0)
                    if is_fc2 == Int32(0):
                        item_idx, w_m_tile = _fast_divmod_pos(draw, t1)
                    else:
                        item_idx, w_m_tile = _fast_divmod_pos(draw - d1, t2)

                    expert = Int32(0)
                    tok_tile_q = Int32(0)
                    live_rows = Int32(0)
                    sched_word_idx = Int32(0)

                    if list_mode != Int32(0):
                        ent = Int32(0)
                        if item_idx == prev_item_idx:
                            ent = prev_ent
                        elif not tiles_cached or item_idx >= Int32(256):
                            ent = cute.arch.make_warp_uniform(mTiles[item_idx])
                        else:
                            sh_lane = item_idx & Int32(31)
                            bank = item_idx >> Int32(5)
                            reg_v = tile_lane0
                            if bank == Int32(1):
                                reg_v = tile_lane1
                            elif bank == Int32(2):
                                reg_v = tile_lane2
                            elif bank == Int32(3):
                                reg_v = tile_lane3
                            elif bank == Int32(4):
                                reg_v = tile_lane4
                            elif bank == Int32(5):
                                reg_v = tile_lane5
                            elif bank == Int32(6):
                                reg_v = tile_lane6
                            elif bank == Int32(7):
                                reg_v = tile_lane7
                            ent = cute.arch.make_warp_uniform(_shfl_idx_i32(reg_v, sh_lane))
                        prev_item_idx = item_idx
                        prev_ent = ent
                        tok_tile_q = ent & Int32(0x3FFF)
                        expert = (ent >> Int32(14)) & Int32(0x3FF)
                        live_rows = ((ent >> Int32(24)) & Int32(0x3F)) + Int32(1)
                        blk = tok_tile_q >> Int32(1)
                        sched_word_idx = Int32(2) + (G << Int32(1)) + blk
                    else:
                        fact = Int32(0)
                        if tiles_cached and item_idx < Int32(64):
                            sh_f = item_idx & Int32(31)
                            reg_f = tile_lane0 if item_idx < Int32(32) else tile_lane1
                            fact = cute.arch.make_warp_uniform(_shfl_idx_i32(reg_f, sh_f))
                        else:
                            fact = cute.arch.make_warp_uniform(mSched[Int32(2) + G + item_idx])
                        expert = fact & Int32(0xFFFF)
                        live_rows = (fact >> Int32(16)) & Int32(0xFFFF)
                        if fact == Int32(-1) or expert >= G:
                            expert = Int32(0)
                            live_rows = Int32(0)
                        elif live_rows > Int32(64):
                            live_rows = Int32(64)
                        blk = item_idx if unit_blk != Int32(0) else cute.arch.make_warp_uniform(mBlk0[expert])
                        tok_tile_q = blk << Int32(1)
                        sched_word_idx = Int32(2) + item_idx

                    fc1_ready = Int32(1)
                    if is_fc2 != Int32(0):
                        fc1_ready = Int32(0)
                        # On Round 1 (sq_pushed == 0), FC1 just launched so fc1_ready is 0 without stalling on mSched!
                        if sq_pushed > Int32(0):
                            if lane == Int32(0):
                                if list_mode != Int32(0):
                                    w_val0 = _ld_acquire_gpu_s32(mSched.iterator + sched_word_idx)
                                    target0 = ((w_val0 >> Int32(20)) & Int32(3)) * t1
                                    if (w_val0 & Int32(0xFFFFF)) >= target0:
                                        fc1_ready = Int32(1)
                                else:
                                    if _ld_acquire_gpu_s32(mSched.iterator + sched_word_idx) >= t1:
                                        fc1_ready = Int32(1)
                            fc1_ready = cute.arch.make_warp_uniform(_shfl_idx_i32(fc1_ready, Int32(0)))

                    # Push tile 0 of single or pair
                    rel0 = Int32(0) if (use_pair != Int32(0) or is_fc2 != Int32(0)) else Int32(1)
                    if sq_pushed >= Int32(self.Q_STAGES):
                        cute.arch.mbarrier_wait(sq_empty_ptr + sq_idx, sq_phase)
                    if lane == Int32(0):
                        base_s = sq_idx * Int32(self.META_STRIDE)
                        sSchedQ[base_s + Int32(0)] = w_m_tile
                        sSchedQ[base_s + Int32(1)] = expert
                        sSchedQ[base_s + Int32(2)] = tok_tile_q
                        sSchedQ[base_s + Int32(3)] = live_rows
                        sSchedQ[base_s + Int32(4)] = is_fc2
                        sSchedQ[base_s + Int32(5)] = sched_word_idx
                        sSchedQ[base_s + Int32(6)] = fc1_ready | (is_fc2 << Int32(1))
                        sSchedQ[base_s + Int32(7)] = rel0
                        cute.arch.mbarrier_arrive(sq_full_ptr + sq_idx)
                    sq_pushed = sq_pushed + Int32(1)
                    sq_idx = sq_idx + Int32(1)
                    if sq_idx == Int32(self.Q_STAGES):
                        sq_idx = Int32(0)
                        sq_phase = sq_phase ^ Int32(1)

                    # Cache remaining mTiles[32..255] into Warp 6 registers BEHIND Round-1 push when live_entries > 32!
                    if list_mode != Int32(0) and not tiles_cached:
                        if lane + Int32(32) < live_entries:
                            tile_lane1 = mTiles[lane + Int32(32)]
                        if rem_tiles > Int32(0):
                            if lane + Int32(64) < live_entries:
                                tile_lane2 = mTiles[lane + Int32(64)]
                            if lane + Int32(96) < live_entries:
                                tile_lane3 = mTiles[lane + Int32(96)]
                            if lane + Int32(128) < live_entries:
                                tile_lane4 = mTiles[lane + Int32(128)]
                            if lane + Int32(160) < live_entries:
                                tile_lane5 = mTiles[lane + Int32(160)]
                            if lane + Int32(192) < live_entries:
                                tile_lane6 = mTiles[lane + Int32(192)]
                            if lane + Int32(224) < live_entries:
                                tile_lane7 = mTiles[lane + Int32(224)]
                        tiles_cached = Boolean(1)

                    # L2 panel-0 weight prefetch for Round-2+ tiles while Warp 5 streams prior tile
                    if sq_pushed >= Int32(2):
                        if is_fc2 == Int32(0):
                            cute.prefetch(tma_w13, tAgW13[(None, w_m_tile, Int32(0), expert)])
                            cute.prefetch(tma_sw13, tAgSW13[(None, w_m_tile, Int32(0), expert)])
                        else:
                            cute.prefetch(tma_w2, tAgW2[(None, w_m_tile, Int32(0), expert)])
                            cute.prefetch(tma_sw2, tAgSW2[(None, w_m_tile, Int32(0), expert)])

                    if use_pair != Int32(0):
                        # Tile 1 of pair: adjacent panel, FC2 already ready+fenced by tile 0, FC1 releases +2!
                        rel1 = Int32(2) if is_fc2 == Int32(0) else Int32(0)
                        if sq_pushed >= Int32(self.Q_STAGES):
                            cute.arch.mbarrier_wait(sq_empty_ptr + sq_idx, sq_phase)
                        if lane == Int32(0):
                            base_s = sq_idx * Int32(self.META_STRIDE)
                            sSchedQ[base_s + Int32(0)] = w_m_tile + Int32(1)
                            sSchedQ[base_s + Int32(1)] = expert
                            sSchedQ[base_s + Int32(2)] = tok_tile_q
                            sSchedQ[base_s + Int32(3)] = live_rows
                            sSchedQ[base_s + Int32(4)] = is_fc2
                            sSchedQ[base_s + Int32(5)] = sched_word_idx
                            sSchedQ[base_s + Int32(6)] = Int32(1)  # ready=1, need_fence=0
                            sSchedQ[base_s + Int32(7)] = rel1
                            cute.arch.mbarrier_arrive(sq_full_ptr + sq_idx)
                        sq_pushed = sq_pushed + Int32(1)
                        sq_idx = sq_idx + Int32(1)
                        if sq_idx == Int32(self.Q_STAGES):
                            sq_idx = Int32(0)
                            sq_phase = sq_phase ^ Int32(1)
                    elif (
                        sq_pushed == Int32(1)
                        and rem_tiles > Int32(0)
                        and rem_tiles <= hold_cap
                        and is_fc2 != Int32(0)
                        and fc1_ready == Int32(0)
                    ):
                        # fso_wait_deferred_draw: hold Round-2 draw ONLY while unclaimed Round-2 tiles
                        # remain AND FC1 is unready (early break saves 1.0-2.5 us/layer on M=1 & *_L1!).
                        _wait_deferred_draw_or_exhausted(
                            mSched, sched_word_idx, t1, ticket_limit, list_mode, lane
                        )

            # Exit sentinel to TMA warp
            if sq_pushed >= Int32(self.Q_STAGES):
                cute.arch.mbarrier_wait(sq_empty_ptr + sq_idx, sq_phase)
            if lane == Int32(0):
                base_s = sq_idx * Int32(self.META_STRIDE)
                sSchedQ[base_s + Int32(1)] = Int32(-1)
                cute.arch.mbarrier_arrive(sq_full_ptr + sq_idx)

        # =====================================================================
        # TMA Load Warp (Warp 5): Pure TMA Feeder consuming sSchedQ -> sTileQ
        # =====================================================================
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            w_pol = _tma_l2_evict_first()
            x_pol = _tma_l2_evict_last()

            sq_idx = Int32(0)
            sq_phase = Int32(0)
            q_idx = Int32(0)
            q_phase = Int32(1)
            q_pushed = Int32(0)

            tma_running = Boolean(1)
            while tma_running:
                cute.arch.mbarrier_wait(sq_full_ptr + sq_idx, sq_phase)
                base_s = sq_idx * Int32(self.META_STRIDE)
                w_m_tile = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(0)])
                expert = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(1)])
                tok_tile_q = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(2)])
                live_rows = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(3)])
                is_fc2 = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(4)])
                sched_word_idx = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(5)])
                flags = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(6)])
                rel_inc = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(7)])
                cute.arch.sync_warp()
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive(sq_empty_ptr + sq_idx)
                sq_idx = sq_idx + Int32(1)
                if sq_idx == Int32(self.Q_STAGES):
                    sq_idx = Int32(0)
                    sq_phase = sq_phase ^ Int32(1)

                if expert < Int32(0):
                    tma_running = Boolean(0)
                else:
                    fc1_ready = flags & Int32(1)
                    need_fence = (flags >> Int32(1)) & Int32(1)
                    sfb_n = tok_tile_q >> Int32(1)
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

                    if is_fc2 == Int32(0):
                        if q_pushed >= Int32(self.Q_STAGES):
                            cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
                        if lane == Int32(0):
                            base_q = q_idx * Int32(self.META_STRIDE)
                            sTileQ[base_q + Int32(0)] = w_m_tile
                            sTileQ[base_q + Int32(1)] = expert
                            sTileQ[base_q + Int32(2)] = tok_tile_q
                            sTileQ[base_q + Int32(3)] = live_rows
                            sTileQ[base_q + Int32(4)] = Int32(0)
                            sTileQ[base_q + Int32(5)] = sched_word_idx
                            sTileQ[base_q + Int32(6)] = rel_inc
                            cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)
                        q_pushed = q_pushed + Int32(1)
                        q_idx = q_idx + Int32(1)
                        if q_idx == Int32(self.Q_STAGES):
                            q_idx = Int32(0)
                            q_phase = q_phase ^ Int32(1)

                        tAgW_s = tAgW13[(None, w_m_tile, None, expert)]
                        tBgA8_s = tBgA1_8[(None, tok_tile_q << Int32(3), None, Int32(0))]
                        tBgA16_s = tBgA1_16[(None, tok_tile_q << Int32(2), None, Int32(0))]
                        tBgA32_s = tBgA1_32[(None, tok_tile_q << Int32(1), None, Int32(0))]
                        tBgA_s = tBgA1[(None, tok_tile_q, None, Int32(0))]
                        tAgSW_s = tAgSW13[(None, w_m_tile, None, expert)]
                        tBgSA_s = tBgSA1[(None, sfb_n, None, Int32(0))]

                        ab_producer_state.reset_count()
                        peek = Boolean(1)
                        if ab_producer_state.count < k1:
                            peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _kb in cutlass.range(0, k1, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek, expected_tx=stage_tx)
                            kb = ab_producer_state.count
                            st = ab_producer_state.index
                            bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                            cute.copy(tma_w13, tAgW_s[(None, kb)], tAsW13[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                            if row_tier == Int32(0):
                                cute.copy(tma_a1_8, tBgA8_s[(None, kb)], tBsA1_8[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            elif row_tier == Int32(1):
                                cute.copy(tma_a1_16, tBgA16_s[(None, kb)], tBsA1_16[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            elif row_tier == Int32(2):
                                cute.copy(tma_a1_32, tBgA32_s[(None, kb)], tBsA1_32[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            else:
                                cute.copy(tma_a1, tBgA_s[(None, kb)], tBsA1[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            cute.copy(tma_sw13, tAgSW_s[(None, kb)], tAsSW13[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                            cute.copy(tma_sa1, tBgSA_s[(None, kb)], tBsSA1[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            ab_producer_state.advance()
                            peek = Boolean(1)
                            if ab_producer_state.count < k1:
                                peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                    else:
                        tAgW_s = tAgW2[(None, w_m_tile, None, expert)]
                        tAgSW_s = tAgSW2[(None, w_m_tile, None, expert)]
                        tBgDQ8_s = tBgDQ_8[(None, tok_tile_q << Int32(3), None, Int32(0))]
                        tBgDQ16_s = tBgDQ_16[(None, tok_tile_q << Int32(2), None, Int32(0))]
                        tBgDQ32_s = tBgDQ_32[(None, tok_tile_q << Int32(1), None, Int32(0))]
                        tBgDQ_s = tBgDQ[(None, tok_tile_q, None, Int32(0))]
                        tBgSA_s = tBgSD[(None, sfb_n, None, Int32(0))]

                        if fc1_ready == Int32(0) and k2 <= Int32(self.num_ab_stage):
                            wf_state = ab_producer_state.clone()
                            wf_state.reset_count()
                            peek_wf = Boolean(1)
                            if wf_state.count < k2:
                                peek_wf = ab_pipeline.producer_try_acquire(wf_state)
                            for _kb in cutlass.range(0, k2, 1, unroll=1):
                                ab_pipeline.producer_acquire(wf_state, peek_wf, expected_tx=stage_tx)
                                kb = wf_state.count
                                st = wf_state.index
                                bar = ab_pipeline.producer_get_barrier(wf_state)
                                cute.copy(tma_w2, tAgW_s[(None, kb)], tAsW2[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                                cute.copy(tma_sw2, tAgSW_s[(None, kb)], tAsSW2[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                                wf_state.advance()
                                peek_wf = Boolean(1)
                                if wf_state.count < k2:
                                    peek_wf = ab_pipeline.producer_try_acquire(wf_state)

                            # Push sTileQ BEFORE _wait_fc1_done so MMA Warp 4 sets up TMEM/sEpiMeta during wait!
                            if q_pushed >= Int32(self.Q_STAGES):
                                cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
                            if lane == Int32(0):
                                base_q = q_idx * Int32(self.META_STRIDE)
                                sTileQ[base_q + Int32(0)] = w_m_tile
                                sTileQ[base_q + Int32(1)] = expert
                                sTileQ[base_q + Int32(2)] = tok_tile_q
                                sTileQ[base_q + Int32(3)] = live_rows
                                sTileQ[base_q + Int32(4)] = Int32(1)
                                sTileQ[base_q + Int32(5)] = sched_word_idx
                                sTileQ[base_q + Int32(6)] = Int32(0)
                                cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)
                            q_pushed = q_pushed + Int32(1)
                            q_idx = q_idx + Int32(1)
                            if q_idx == Int32(self.Q_STAGES):
                                q_idx = Int32(0)
                                q_phase = q_phase ^ Int32(1)

                            _wait_fc1_done(mSched, sched_word_idx, t1, list_mode, lane)
                            _fence_proxy_async_global()

                            ab_producer_state.reset_count()
                            for _kb in cutlass.range(0, k2, 1, unroll=1):
                                kb = ab_producer_state.count
                                st = ab_producer_state.index
                                bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                                if row_tier == Int32(0):
                                    cute.copy(tma_dq_8, tBgDQ8_s[(None, kb)], tBsDQ_8[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                elif row_tier == Int32(1):
                                    cute.copy(tma_dq_16, tBgDQ16_s[(None, kb)], tBsDQ_16[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                elif row_tier == Int32(2):
                                    cute.copy(tma_dq_32, tBgDQ32_s[(None, kb)], tBsDQ_32[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                else:
                                    cute.copy(tma_dq, tBgDQ_s[(None, kb)], tBsDQ[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                cute.copy(tma_sd, tBgSA_s[(None, kb)], tBsSD[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                ab_producer_state.advance()
                        else:
                            if fc1_ready == Int32(0):
                                cute.prefetch(tma_w2, tAgW_s[(None, Int32(0))])
                                cute.prefetch(tma_sw2, tAgSW_s[(None, Int32(0))])
                                _wait_fc1_done(mSched, sched_word_idx, t1, list_mode, lane)
                            if need_fence != Int32(0) or fc1_ready == Int32(0):
                                _fence_proxy_async_global()

                            if q_pushed >= Int32(self.Q_STAGES):
                                cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
                            if lane == Int32(0):
                                base_q = q_idx * Int32(self.META_STRIDE)
                                sTileQ[base_q + Int32(0)] = w_m_tile
                                sTileQ[base_q + Int32(1)] = expert
                                sTileQ[base_q + Int32(2)] = tok_tile_q
                                sTileQ[base_q + Int32(3)] = live_rows
                                sTileQ[base_q + Int32(4)] = Int32(1)
                                sTileQ[base_q + Int32(5)] = sched_word_idx
                                sTileQ[base_q + Int32(6)] = Int32(0)
                                cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)
                            q_pushed = q_pushed + Int32(1)
                            q_idx = q_idx + Int32(1)
                            if q_idx == Int32(self.Q_STAGES):
                                q_idx = Int32(0)
                                q_phase = q_phase ^ Int32(1)

                            ab_producer_state.reset_count()
                            peek = Boolean(1)
                            if ab_producer_state.count < k2:
                                peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                            for _kb in cutlass.range(0, k2, 1, unroll=1):
                                ab_pipeline.producer_acquire(ab_producer_state, peek, expected_tx=stage_tx)
                                kb = ab_producer_state.count
                                st = ab_producer_state.index
                                bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                                cute.copy(tma_w2, tAgW_s[(None, kb)], tAsW2[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                                if row_tier == Int32(0):
                                    cute.copy(tma_dq_8, tBgDQ8_s[(None, kb)], tBsDQ_8[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                elif row_tier == Int32(1):
                                    cute.copy(tma_dq_16, tBgDQ16_s[(None, kb)], tBsDQ_16[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                elif row_tier == Int32(2):
                                    cute.copy(tma_dq_32, tBgDQ32_s[(None, kb)], tBsDQ_32[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                else:
                                    cute.copy(tma_dq, tBgDQ_s[(None, kb)], tBsDQ[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                cute.copy(tma_sw2, tAgSW_s[(None, kb)], tAsSW2[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                                cute.copy(tma_sd, tBgSA_s[(None, kb)], tBsSD[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                ab_producer_state.advance()
                                peek = Boolean(1)
                                if ab_producer_state.count < k2:
                                    peek = ab_pipeline.producer_try_acquire(ab_producer_state)

            # Exit sentinel to MMA warp
            if q_pushed >= Int32(self.Q_STAGES):
                cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
            if lane == Int32(0):
                base_q = q_idx * Int32(self.META_STRIDE)
                sTileQ[base_q + Int32(1)] = Int32(-1)
                cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)

            if pdl != Int32(0):
                griddepcontrol_launch_dependents()
            ab_pipeline.producer_tail(ab_producer_state)

            # All Warp 6s & Warp 5s and all FC1 epilogues have completed before all Warp 5s reach
            # this point; reset mSched in Warp 5 in parallel with the last FC2 MMA & Epilogue!
            done_prev = Int32(0)
            if lane == Int32(0):
                done_prev = _atom_add_acq_rel_gpu_s32(mSched.iterator + Int32(1), Int32(1))
            done_prev = cute.arch.make_warp_uniform(_shfl_idx_i32(done_prev, Int32(0)))
            if done_prev == Int32(gdimx) - Int32(1):
                if list_mode != Int32(0):
                    blk_base = Int32(2) + (G << Int32(1))
                    num_blks = cute.arch.make_warp_uniform(mBlk0[G])
                    b = lane
                    while b < num_blks:
                        w_idx = blk_base + b
                        w_old = mSched[w_idx]
                        mSched[w_idx] = (w_old >> Int32(20)) << Int32(20)
                        b = b + Int32(32)
                else:
                    n_rst = cute.arch.make_warp_uniform(mBlk0[G])
                    if n_rst > max_active:
                        n_rst = max_active
                    if n_rst > G:
                        n_rst = G
                    i = lane
                    while i < n_rst:
                        mSched[Int32(2) + i] = Int32(0)
                        i = i + Int32(32)
                if lane == Int32(0):
                    mSched[Int32(0)] = Int32(0)
                    mSched[Int32(1)] = Int32(0)

        # =====================================================================
        # MMA Warp (Warp 4)
        # =====================================================================
        if warp_idx == self.mma_warp_id:
            cute.arch.barrier(barrier_id=self.tmem_alloc_sync_bar_id, number_of_threads=self.threads_per_cta - 64)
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
                is_fc2 = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(4)])
                sched_word_idx = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(5)])
                rel_inc = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(6)])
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
                    sEpiMeta[base_e + Int32(4)] = is_fc2
                    sEpiMeta[base_e + Int32(5)] = sched_word_idx
                    sEpiMeta[base_e + Int32(6)] = rel_inc

                if expert < Int32(0):
                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    mma_running = Boolean(0)
                else:
                    k_cnt = k2 if is_fc2 != Int32(0) else k1
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    sfb_off = (tok_tile_q & Int32(1)) << Int32(1)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + sfb_off,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)

                    ab_consumer_state.reset_count()
                    peek = Boolean(1)
                    if ab_consumer_state.count < k_cnt:
                        peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _kb in cutlass.range(0, k_cnt, 1, unroll=1):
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
                        if ab_consumer_state.count < k_cnt:
                            peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()

            acc_pipeline.producer_tail(acc_producer_state)

        # =====================================================================
        # Epilogue Warps (Warps 0..3 = 128 threads):
        #   - lim >= 16: sEpi SMEM-transpose -> 16B STG.128 (8x/32x fewer STG!)
        #   - lim <  16: direct pointer-increment store (zero extra bar.sync!)
        #   - FC1 release: fire-and-forget red.release.gpu on pair/tile end!
        # =====================================================================
        if warp_idx < self.mma_warp_id:
            epilog_threads = 32 * len(self.epilog_warp_id)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(self.num_tmem_alloc_cols, tmem_holding_buf, is_two_cta=False)
            cute.arch.barrier(barrier_id=self.tmem_alloc_sync_bar_id, number_of_threads=self.threads_per_cta - 64)
            # Cooperatively warm the first FC1 panels in L2. This is only a prefetch;
            # the CTA that consumes a panel is determined by the ticket queue.
            if list_mode != Int32(0) and tiles_cap > Int32(512) and warp_idx == self.epilog_warp_id[0]:
                first_slot, panel_pf = _fast_divmod_pos(Int32(bidx), t1)
                if first_slot < tiles_cap:
                    l_pf = cute.arch.make_warp_uniform(mTiles[tiles_cap])
                    ent_pf = cute.arch.make_warp_uniform(mTiles[first_slot])
                    if first_slot < l_pf and ent_pf != Int32(-1):
                        exp_pf = (ent_pf >> Int32(14)) & Int32(0x3FF)
                        if exp_pf < G and panel_pf < t1:
                            for kb_pf in cutlass.range(0, k1, 1, unroll=1):
                                cute.prefetch(tma_w13, tAgW13[(None, panel_pf, kb_pf, exp_pf)])
                                cute.prefetch(tma_sw13, tAgSW13[(None, panel_pf, kb_pf, exp_pf)])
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
            num_kp_i = I >> Int32(7)
            h_i64 = Int64(H)
            i_i64 = Int64(I)
            h_u32 = Int64(H >> Int32(1))
            i_u32 = Int64(I >> Int32(2))
            mDN_u32_ptr = cute.recast_ptr(mDN_u16.iterator, dtype=Uint32)
            mDN_u32 = cute.make_tensor(mDN_u32_ptr, cute.make_layout((cute.size(mDN_u16) >> 1,)))
            mDQ_u32_ptr = cute.recast_ptr(mDQ_u8.iterator, dtype=Uint32)
            mDQ_u32 = cute.make_tensor(mDQ_u32_ptr, cute.make_layout((cute.size(mDQ_u8) >> 2,)))
            dn_ok16 = (Int64(mDN_u16.iterator.toint()) & Int64(15)) == Int64(0)
            dn_ok4 = (Int64(mDN_u16.iterator.toint()) & Int64(3)) == Int64(0)
            dq_ok4 = (Int64(mDQ_u8.iterator.toint()) & Int64(3)) == Int64(0)
            is_gate = (epi_tidx & Int32(1)) == Int32(0)
            j_local = epi_tidx >> Int32(1)
            stores_sf = (epi_warp & Int32(1)) == Int32(0)
            partner_warp = epi_warp ^ Int32(1)
            fc2_rg = epi_tidx >> Int32(4)
            fc2_cv4 = epi_tidx & Int32(15)
            fc1_rout = epi_tidx >> Int32(2)
            fc1_cv4 = epi_tidx & Int32(3)

            epi_running = Boolean(1)
            while epi_running:
                acc_pipeline.consumer_wait(acc_consumer_state)
                base_e = acc_consumer_state.index * Int32(self.META_STRIDE)
                w_m_tile = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(0)])
                expert = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(1)])
                tok_tile_q = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(2)])
                live_rows = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(3)])
                is_fc2 = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(4)])
                sched_word_idx = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(5)])
                rel_inc = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(6)])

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
                    tok_row_base = tok_tile_q << Int32(6)

                    if is_fc2 != Int32(0):
                        for sub in cutlass.range_constexpr(2):
                            c0 = Int32(sub * 32)
                            if c0 < live_rows:
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                                lim = live_rows - c0
                                if lim > Int32(32):
                                    lim = Int32(32)
                                if lim == Int32(1):
                                    if dn_ok16:
                                        v_p0 = _bf16x2_pack_f32(tTR_rAcc[0], _shfl_xor_f32(tTR_rAcc[0], Int32(1)))
                                        v_p1 = Uint32(_shfl_xor_i32(Int32(v_p0), Int32(2)))
                                        v_p2 = Uint32(_shfl_xor_i32(Int32(v_p0), Int32(4)))
                                        v_p3 = Uint32(_shfl_xor_i32(Int32(v_p0), Int32(6)))
                                        if (epi_tidx & Int32(7)) == Int32(0):
                                            _st_global_v4_u32(
                                                mDN_u32_ptr + Int64(tok_row_base + c0) * h_u32 + Int64(w_row >> Int32(1)),
                                                v_p0, v_p1, v_p2, v_p3,
                                            )
                                    elif dn_ok4:
                                        v_pair = _bf16x2_pack_f32(tTR_rAcc[0], _shfl_xor_f32(tTR_rAcc[0], Int32(1)))
                                        if is_gate:
                                            mDN_u32[Int64(tok_row_base + c0) * h_u32 + Int64(w_row >> Int32(1))] = v_pair
                                    else:
                                        mDN_u16[Int64(tok_row_base + c0) * h_i64 + Int64(w_row)] = _bf16_u16_from_f32(tTR_rAcc[0])
                                elif lim >= Int32(16) and dn_ok16:
                                    for blk8 in cutlass.range_constexpr(4):
                                        if Int32(blk8 * 8) < lim:
                                            for off in cutlass.range_constexpr(8):
                                                t = blk8 * 8 + off
                                                if Int32(t) < lim:
                                                    sEpi_u16[Int32(t * 136) + epi_tidx] = _bf16_u16_from_f32(tTR_rAcc[t])
                                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                                    col_u32 = Int64((w_m_tile << Int32(6)) + (fc2_cv4 << Int32(2)))
                                    for step4 in cutlass.range_constexpr(4):
                                        rr = Int32(step4 * 8) + fc2_rg
                                        if rr < lim:
                                            sb = rr * Int32(68) + (fc2_cv4 << Int32(2))
                                            g_off = Int64(tok_row_base + c0 + rr) * h_u32 + col_u32
                                            _st_global_v4_u32(
                                                mDN_u32_ptr + g_off,
                                                sEpi_u32[sb],
                                                sEpi_u32[sb + Int32(1)],
                                                sEpi_u32[sb + Int32(2)],
                                                sEpi_u32[sb + Int32(3)],
                                            )
                                    if cutlass.const_expr(sub == 0):
                                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                                else:
                                    dst_idx = Int64(tok_row_base + c0) * h_i64 + Int64(w_row)
                                    for blk8 in cutlass.range_constexpr(4):
                                        if Int32(blk8 * 8) < lim:
                                            for off in cutlass.range_constexpr(8):
                                                t = blk8 * 8 + off
                                                if Int32(t) < lim:
                                                    mDN_u16[dst_idx] = _bf16_u16_from_f32(tTR_rAcc[t])
                                                    dst_idx = dst_idx + h_i64
                        cute.arch.fence_view_async_tmem_load()
                        if live_rows >= Int32(16) and dn_ok16:
                            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()
                    else:
                        j = w_row >> Int32(1)
                        jb = j & Int32(-32)
                        kp = jb >> Int32(7)
                        sf_byte = (jb >> Int32(5)) & Int32(3)
                        for sub in cutlass.range_constexpr(2):
                            c0 = Int32(sub * 32)
                            if c0 < live_rows:
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                                lim = live_rows - c0
                                if lim > Int32(32):
                                    lim = Int32(32)
                                if lim == Int32(1):
                                    mine0 = tTR_rAcc[0]
                                    other0 = _shfl_xor_f32(mine0, Int32(1))
                                    g0 = mine0 if is_gate else other0
                                    u0 = other0 if is_gate else mine0
                                    v0 = mul_rn_f32(_silu_tanh_f32(g0), u0)
                                    a0 = _redux_max_nonneg_f32(fabs_f32(v0))
                                    if lane == Int32(0):
                                        sAmax[epi_warp * Int32(32)] = a0
                                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                                    ax0 = fmax_f32(sAmax[epi_warp * Int32(32)], sAmax[partner_warp * Int32(32)])
                                    ax0 = fmax_f32(ax0, Float32(0.0) if cutlass.const_expr(self.fp4_weights) else Float32(1e-10))
                                    qs0, byte0, _ = e8m0_from_amax_ue8m0(ax0, allow_min_scale=self.fp4_weights)
                                    if stores_sf and lane == Int32(0):
                                        word0 = _sm100_atom_word_index(tok_row_base + c0, kp, num_kp_i)
                                        mSD_u8[word0 * Int64(4) + Int64(sf_byte)] = Uint8(Int32(byte0))
                                    if dq_ok4:
                                        q_f0 = mul_rn_f32(v0, qs0)
                                        q_f1 = _shfl_xor_f32(q_f0, Int32(2))
                                        q_f2 = _shfl_xor_f32(q_f0, Int32(4))
                                        q_f3 = _shfl_xor_f32(q_f0, Int32(6))
                                        if (epi_tidx & Int32(7)) == Int32(0):
                                            mDQ_u32[Int64(tok_row_base + c0) * i_u32 + Int64(j >> Int32(2))] = fp8x4_from_floats(
                                                q_f0, q_f1, q_f2, q_f3
                                            )
                                    elif is_gate:
                                        mDQ_u8[Int64(tok_row_base + c0) * i_i64 + Int64(j)] = _fp8_from_float(mul_rn_f32(v0, qs0))
                                else:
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

                                    ax = Float32(1.0)
                                    if lane < lim:
                                        ax = fmax_f32(
                                            sAmax[epi_warp * Int32(32) + lane],
                                            sAmax[partner_warp * Int32(32) + lane],
                                        )
                                    ax = fmax_f32(ax, Float32(0.0) if cutlass.const_expr(self.fp4_weights) else Float32(1e-10))
                                    qs_lane, byte_u32, _ = e8m0_from_amax_ue8m0(ax, allow_min_scale=self.fp4_weights)
                                    if stores_sf and lane < lim:
                                        word = _sm100_atom_word_index(tok_row_base + c0 + lane, kp, num_kp_i)
                                        mSD_u8[word * Int64(4) + Int64(sf_byte)] = Uint8(Int32(byte_u32))

                                    if lim >= Int32(16):
                                        for blk8 in cutlass.range_constexpr(4):
                                            if Int32(blk8 * 8) < lim:
                                                for off in cutlass.range_constexpr(8):
                                                    t = blk8 * 8 + off
                                                    if Int32(t) < lim:
                                                        qs = _shfl_idx_f32(qs_lane, Int32(t))
                                                        if is_gate:
                                                            sEpi_u8[Int32(t * 80) + j_local] = _fp8_from_float(mul_rn_f32(tTR_rAcc[t], qs))
                                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                                        if fc1_rout < lim:
                                            sb = fc1_rout * Int32(20) + (fc1_cv4 << Int32(2))
                                            g_off = Int64(tok_row_base + c0 + fc1_rout) * i_u32 + Int64((w_m_tile << Int32(4)) + (fc1_cv4 << Int32(2)))
                                            _st_global_v4_u32(
                                                mDQ_u32_ptr + g_off,
                                                sEpi_u32[sb],
                                                sEpi_u32[sb + Int32(1)],
                                                sEpi_u32[sb + Int32(2)],
                                                sEpi_u32[sb + Int32(3)],
                                            )
                                    else:
                                        dst_idx = Int64(tok_row_base + c0) * i_i64 + Int64(j)
                                        for blk8 in cutlass.range_constexpr(4):
                                            if Int32(blk8 * 8) < lim:
                                                for off in cutlass.range_constexpr(8):
                                                    t = blk8 * 8 + off
                                                    if Int32(t) < lim:
                                                        qs = _shfl_idx_f32(qs_lane, Int32(t))
                                                        if is_gate:
                                                            mDQ_u8[dst_idx] = _fp8_from_float(mul_rn_f32(tTR_rAcc[t], qs))
                                                        dst_idx = dst_idx + i_i64

                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                        if rel_inc > Int32(0) and epi_tidx == Int32(0):
                            _red_add_release_gpu_u32(mSched.iterator + sched_word_idx, rel_inc)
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
