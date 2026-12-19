"""SM100 MoE Family 3: Sm100MoEPrefillGemm (non-swapped 128x128..256)."""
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
    _bf16x2_pack_f32,
    _shfl_idx_i32,
    _shfl_up_i32_moe,
    _silu_tanh_f32,
    _sm100_atom_word_index,
    _st_global_cs_v4_u32,
    _st_global_v4_u32,
    _tma_l2_evict_first,
    _tma_l2_evict_last,
    _tma_l2_evict_normal,
)

# 3. Sm100MoEPrefillGemm: Non-Swapped 128x128 & 128x256, NoSmem Direct Store
#    High-MFU prefill & pointer-array replacement (zero pointer arrays!)
#    Handles BOTH compact AND masked layouts, plain BF16 & fused SwiGLU.
# =============================================================================
class Sm100MoEPrefillGemm(_Sm100BlockScaledGemmCommon):
    """Non-swapped 128x{128,256} persistent grouped MXFP8 GEMM (plain BF16 or fused SwiGLU).

    Orientation:
      A  = Act [R, K] (compact) or [G, m_cap, K] (masked)  (TileM = 128 token rows)
      B  = W   [G, N_w, K]                                 (TileN = 128 or 256 weight rows)
      SFA = SA, SFB = SW (Sm1xx 128x4 atom layout)
    """

    MMA_INST_BITS_K = 256
    MMA_INST_TILE_K = 4

    def __init__(self, tile_n: int = 128, fused_swiglu: bool = False, enable_pdl: bool = True, fp4_weights: bool = False):
        assert tile_n in (128, 192, 256)
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.use_2cta_instrs = False
        self.cluster_shape_mn = (1, 1)
        self.tile_n = int(tile_n)
        self.mma_tiler = (128, self.tile_n, 1)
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
        self.b_smem_dtype = cutlass.Uint8 if self.fp4_weights else self.b_dtype
        self.mma_inst_shape_mnk = (128, self.tile_n, self.MMA_INST_BITS_K // 8)
        self.mma_inst_shape_mnk_sfb = (128, cute.round_up(self.tile_n, 128), self.mma_inst_shape_mnk[2])

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
        self.mma_tiler = (128, self.tile_n, self.mma_inst_shape_mnk[2] * self.MMA_INST_TILE_K)
        self.mma_tiler_sfb = (128, self.mma_inst_shape_mnk_sfb[1], self.mma_inst_shape_mnk_sfb[2] * self.MMA_INST_TILE_K)
        self.cta_tile_shape_mnk = (128, self.tile_n, self.mma_tiler[2])
        self.cta_tile_shape_mnk_sfb = (128, self.mma_inst_shape_mnk_sfb[1], self.mma_tiler_sfb[2])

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
        if self.tile_n == 128:
            self.num_acc_stage = 3  # 3 * 128 + 8 = 392 <= 512 TMEM cols
            self.num_ab_stage = 6
        elif self.tile_n == 192:
            self.num_acc_stage = 2
            self.num_ab_stage = 5
        else:
            self.num_acc_stage = 1
            self.num_ab_stage = 4
        self.num_c_stage = 0
        self.overlapping_accum = self.num_acc_stage == 1

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_smem_dtype, self.num_ab_stage,
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage,
        )

        self.num_sfa_tmem_cols = 4
        self.num_sfb_tmem_cols = cute.round_up(self.tile_n, 128) // 32
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = (
            self.tile_n * self.num_acc_stage
            if not self.overlapping_accum
            else self.tile_n * 2 - self.num_sf_tmem_cols
        )

    @cute.jit
    def aot_entry(
        self,
        mAct: cute.Tensor,          # 1-D fp8_e4m3fn ([R*K] compact or [G*m_cap*K] masked)
        mW: cute.Tensor,            # 1-D fp8_e4m3fn ([G*N_w*K])
        mSAct_u8: cute.Tensor,      # 1-D uint8 (Sm1xx atom scales)
        mSW_u8: cute.Tensor,        # 1-D uint8 (Sm1xx atom scales)
        mOut0: cute.Tensor,         # 1-D uint32 (plain bf16x2 D, 16B aligned) or uint32 (swiglu fp8x4 DQ)
        mOut1: cute.Tensor,         # 1-D uint16 (dummy [1] for plain, or SD_u16 for swiglu)
        mMaskedM: cute.Tensor,      # [G] int32
        mBlk0: cute.Tensor,         # [G+1] int32 (or dummy [1] if masked)
        N_w: Int32,
        K: Int32,
        G: Int32,
        a_rows: Int32,              # R (compact) or m_cap (masked)
        a_groups: Int32,            # 1 (compact) or G (masked)
        sf_a_m: Int64,              # R//128 (compact) or ceil_div(m_cap,128) (masked)
        m_cap: Int32,               # row capacity (clamps masked_m in masked mode)
        is_compact: Int32,
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        self.a_dtype = mAct.element_type
        self.b_dtype = cutlass.Float4E2M1FN if self.fp4_weights else mW.element_type
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.c_dtype = cutlass.BFloat16
        self.a_major_mode = tcgen05.OperandMajorMode.K
        self.b_major_mode = tcgen05.OperandMajorMode.K
        self.c_layout = utils.LayoutEnum.ROW_MAJOR
        self._setup_attributes()

        sf_nw = Int64(N_w >> Int32(7))
        sf_k = Int64(K >> Int32(7))
        g64 = Int64(G)
        ag64 = Int64(a_groups)

        a_tensor = cute.make_tensor(mAct.iterator, cute.make_ordered_layout((a_rows, K, a_groups), order=(1, 0, 2)))
        w_iter = cute.recast_ptr(mW.iterator, dtype=cutlass.Float4E2M1FN) if cutlass.const_expr(self.fp4_weights) else mW.iterator
        b_tensor = cute.make_tensor(w_iter, cute.make_ordered_layout((N_w, K, G), order=(1, 0, 2)))
        c_tensor = cute.make_tensor(
            cute.recast_ptr(mOut0.iterator, dtype=cutlass.BFloat16),
            cute.make_ordered_layout((128, self.tile_n, 1), order=(1, 0, 2)),
        )
        a_sf_rows = Int32(sf_a_m) << Int32(7)
        sfa_tensor = cute.make_tensor(
            cute.recast_ptr(mSAct_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((a_sf_rows, K, a_groups), 32),
        )
        sfb_tensor = cute.make_tensor(
            cute.recast_ptr(mSW_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((N_w, K, G), 32),
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )

        a_smem_one = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a_tensor, a_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        a16_one = cute.make_composed_layout(
            self.a_smem_layout_staged.inner, 0,
            cute.make_layout((16, 128), stride=(128, 1)),
        )
        a32_one = cute.make_composed_layout(
            self.a_smem_layout_staged.inner, 0,
            cute.make_layout((32, 128), stride=(128, 1)),
        )
        a64_one = cute.make_composed_layout(
            self.a_smem_layout_staged.inner, 0,
            cute.make_layout((64, 128), stride=(128, 1)),
        )
        tma_atom_a16, tma_tensor_a16 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a_tensor, a16_one, (16, 128), 1,
        )
        tma_atom_a32, tma_tensor_a32 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a_tensor, a32_one, (32, 128), 1,
        )
        tma_atom_a64, tma_tensor_a64 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a_tensor, a64_one, (64, 128), 1,
        )
        b_smem_one = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            b_tensor, b_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.Uint8 if cutlass.const_expr(self.fp4_weights) else None),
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
        if cutlass.const_expr(self.tile_n == 192):
            x_st = tma_tensor_sfb.stride[0][1]
            y_sh = cute.ceil_div(tma_tensor_sfb.shape[0][1], 4)
            new_shape = (
                (tma_tensor_sfb.shape[0][0], ((2, 2), y_sh)),
                tma_tensor_sfb.shape[1],
                tma_tensor_sfb.shape[2],
            )
            new_stride = (
                (tma_tensor_sfb.stride[0][0], ((x_st, x_st), 3 * x_st)),
                tma_tensor_sfb.stride[1],
                tma_tensor_sfb.stride[2],
            )
            tma_tensor_sfb = cute.make_tensor(
                tma_tensor_sfb.iterator, cute.make_layout(new_shape, stride=new_stride)
            )

        a_bytes = cute.size_in_bytes(self.a_dtype, a_smem_one)
        b_bytes = cute.size_in_bytes(self.b_dtype, b_smem_one)
        sfa_bytes = cute.size_in_bytes(self.sf_dtype, sfa_smem_one)
        sfb_bytes = cute.size_in_bytes(self.sf_dtype, sfb_smem_one)
        self.base_tma_bytes = b_bytes + sfa_bytes + sfb_bytes
        self.num_tma_load_bytes = a_bytes + self.base_tma_bytes
        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            sBlk0: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 1025], 16]
            sCnt: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 1024], 16]
            sEpi: cute.struct.Align[cute.struct.MemRange[Uint32, 4 * 32 * 16], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_smem_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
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
            self.kernel_prefill(
                tiled_mma, tiled_mma_sfb,
                tma_atom_a, tma_tensor_a,
                tma_atom_a16, tma_tensor_a16,
                tma_atom_a32, tma_tensor_a32,
                tma_atom_a64, tma_tensor_a64,
                tma_atom_b, tma_tensor_b,
                tma_atom_sfa, tma_tensor_sfa,
                tma_atom_sfb, tma_tensor_sfb,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mOut0, mOut1, mMaskedM, mBlk0,
                N_w, K, G, a_rows, m_cap, is_compact, pdl,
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
            self.kernel_prefill(
                tiled_mma, tiled_mma_sfb,
                tma_atom_a, tma_tensor_a,
                tma_atom_a16, tma_tensor_a16,
                tma_atom_a32, tma_tensor_a32,
                tma_atom_a64, tma_tensor_a64,
                tma_atom_b, tma_tensor_b,
                tma_atom_sfa, tma_tensor_sfa,
                tma_atom_sfb, tma_tensor_sfb,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mOut0, mOut1, mMaskedM, mBlk0,
                N_w, K, G, a_rows, m_cap, is_compact, pdl,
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
    def kernel_prefill(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_a16: cute.CopyAtom,
        mA16_mkl: cute.Tensor,
        tma_atom_a32: cute.CopyAtom,
        mA32_mkl: cute.Tensor,
        tma_atom_a64: cute.CopyAtom,
        mA64_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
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
        N_w: Int32,
        K: Int32,
        G: Int32,
        a_rows: Int32,
        m_cap: Int32,
        is_compact: Int32,
        pdl: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tidx, _, _ = cute.arch.thread_idx()

        # Overlap descriptor prefetch & mbarrier init with prior kernel before PDL wait!
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_a16)
            cpasync.prefetch_descriptor(tma_atom_a32)
            cpasync.prefetch_descriptor(tma_atom_a64)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        sBlk0 = storage.sBlk0.get_tensor(cute.make_layout((1025,)))
        sCnt = storage.sCnt.get_tensor(cute.make_layout((1024,)))
        sEpi = storage.sEpi.get_tensor(cute.make_layout((4 * 32 * 16,)))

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
        cute.arch.mbarrier_init_fence()

        if pdl != Int32(0):
            griddepcontrol_wait()

        # Build / cache exclusive block-prefix sBlk0[0..G] and clamped sCnt[0..G-1] in SMEM
        # using parallel 32-lane coalesced warp loads + warp-shuffle scan (< 0.04 us vs 256 serial loads!).
        if is_compact != Int32(0):
            i = Int32(tidx)
            while i < G:
                sBlk0[i] = mBlk0[i]
                c_i = mMaskedM[i]
                if c_i < Int32(0):
                    c_i = Int32(0)
                sCnt[i] = c_i
                i = i + Int32(self.threads_per_cta)
            if Int32(tidx) == Int32(0):
                sBlk0[G] = mBlk0[G]
        else:
            if warp_idx == Int32(0):
                lane0 = Int32(tidx) & Int32(31)
                if lane0 == Int32(0):
                    sBlk0[Int32(0)] = Int32(0)
                run_b = Int32(0)
                g_base = Int32(0)
                while g_base < G:
                    g_idx = g_base + lane0
                    c = Int32(0)
                    if g_idx < G:
                        c = mMaskedM[g_idx]
                        if c > m_cap:
                            c = m_cap
                        if c < Int32(0):
                            c = Int32(0)
                        sCnt[g_idx] = c
                    nb = (c + Int32(127)) >> Int32(7)
                    incl = nb
                    for sh in cutlass.range_constexpr(5):
                        off = 1 << sh
                        v_up = _shfl_up_i32_moe(incl, Int32(off))
                        if lane0 >= Int32(off):
                            incl = incl + v_up
                    if g_idx < G:
                        sBlk0[g_idx + Int32(1)] = run_b + incl
                    run_b = run_b + _shfl_idx_i32(incl, Int32(31))
                    g_base = g_base + Int32(32)

        cute.arch.barrier(barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sA_16_all = storage.sA.get_tensor(
            cute.make_layout((16, 128, 2, self.num_ab_stage), stride=(128, 1, 8192, 16384)),
            swizzle=a_smem_layout_staged.inner,
        )
        sA_16 = cute.slice_(sA_16_all, (None, None, 0, None))
        sA_16_hi = cute.slice_(sA_16_all, (None, None, 1, None))
        sA_32_all = storage.sA.get_tensor(
            cute.make_layout((32, 128, 2, self.num_ab_stage), stride=(128, 1, 8192, 16384)),
            swizzle=a_smem_layout_staged.inner,
        )
        sA_32 = cute.slice_(sA_32_all, (None, None, 0, None))
        sA_32_hi = cute.slice_(sA_32_all, (None, None, 1, None))
        sA_64 = storage.sA.get_tensor(
            cute.make_layout((64, 128, self.num_ab_stage), stride=(128, 1, 16384)),
            swizzle=a_smem_layout_staged.inner,
        )
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        gA = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gA_16 = cute.local_tile(mA16_mkl, (16, 128), (None, None, None))
        gA_32 = cute.local_tile(mA32_mkl, (32, 128), (None, None, None))
        gA_64 = cute.local_tile(mA64_mkl, (64, 128), (None, None, None))
        gB = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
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

        tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
        tAsA16, tAgA16 = cpasync.tma_partition(tma_atom_a16, 0, a_cta_layout, cute.group_modes(sA_16, 0, 2), cute.group_modes(gA_16, 0, 2))
        tAsA16_hi, _ = cpasync.tma_partition(tma_atom_a16, 0, a_cta_layout, cute.group_modes(sA_16_hi, 0, 2), cute.group_modes(gA_16, 0, 2))
        tAsA32, tAgA32 = cpasync.tma_partition(tma_atom_a32, 0, a_cta_layout, cute.group_modes(sA_32, 0, 2), cute.group_modes(gA_32, 0, 2))
        tAsA32_hi, _ = cpasync.tma_partition(tma_atom_a32, 0, a_cta_layout, cute.group_modes(sA_32_hi, 0, 2), cute.group_modes(gA_32, 0, 2))
        tAsA64, tAgA64 = cpasync.tma_partition(tma_atom_a64, 0, a_cta_layout, cute.group_modes(sA_64, 0, 2), cute.group_modes(gA_64, 0, 2))
        tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))
        tAsSFA, tAgSFA = cpasync.tma_partition(tma_atom_sfa, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3))
        tBsSFB, tBgSFB = cpasync.tma_partition(tma_atom_sfb, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3))
        tAsSFA, tAgSFA = cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cute.filter_zeros(tBsSFB), cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        if cutlass.const_expr(self.overlapping_accum):
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(
                    tCtAcc_fake.shape,
                    stride=(
                        tCtAcc_fake.stride[0],
                        tCtAcc_fake.stride[1],
                        tCtAcc_fake.stride[2],
                        (self.tile_n - self.num_sf_tmem_cols) * tCtAcc_fake.stride[0][1],
                    ),
                ),
            )
        else:
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        total_live_blocks = cute.arch.make_warp_uniform(sBlk0[G])
        num_n_tiles = cute.arch.make_warp_uniform(N_w // Int32(self.tile_n))
        total_tiles = cute.arch.make_warp_uniform(total_live_blocks * num_n_tiles)
        k_tile_cnt = cute.arch.make_warp_uniform(K >> Int32(7))
        my_cta = Int32(bidx)
        n_ctas = Int32(gdimx)

        # =====================================================================
        # TMA Load Warp
        # =====================================================================
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            a_pol = _tma_l2_evict_last()
            tile_id = my_cta
            while tile_id < total_tiles:
                blk = tile_id // num_n_tiles
                n_tile = tile_id - blk * num_n_tiles
                lo = Int32(0)
                if blk < G and sBlk0[blk] == blk and sBlk0[blk + Int32(1)] > blk:
                    lo = blk
                else:
                    hi = G
                    while lo + Int32(1) < hi:
                        mid = (lo + hi) >> Int32(1)
                        if sBlk0[mid] <= blk:
                            lo = mid
                        else:
                            hi = mid
                expert = cute.arch.make_warp_uniform(lo)
                local_m = blk - sBlk0[expert]
                exp_blks = sBlk0[expert + Int32(1)] - sBlk0[expert]
                cnt = cute.arch.make_warp_uniform(sCnt[expert])
                rem_rows = cnt - (local_m << Int32(7))
                row_tier = Int32(5)
                stage_tx = Int32(self.base_tma_bytes + 16384)
                if rem_rows <= Int32(16):
                    row_tier = Int32(0)
                    stage_tx = Int32(self.base_tma_bytes + 2048)
                elif rem_rows <= Int32(32):
                    row_tier = Int32(1)
                    stage_tx = Int32(self.base_tma_bytes + 4096)
                elif rem_rows <= Int32(64):
                    row_tier = Int32(2)
                    stage_tx = Int32(self.base_tma_bytes + 8192)
                elif rem_rows <= Int32(80):
                    row_tier = Int32(3)
                    stage_tx = Int32(self.base_tma_bytes + 10240)
                elif rem_rows <= Int32(96):
                    row_tier = Int32(4)
                    stage_tx = Int32(self.base_tma_bytes + 12288)
                b_pol = _tma_l2_evict_first() if (exp_blks <= Int32(1)) else _tma_l2_evict_normal()
                a_m_coord = blk if is_compact != Int32(0) else local_m
                a_l_coord = Int32(0) if is_compact != Int32(0) else expert

                tAgA_s = tAgA[(None, a_m_coord, None, a_l_coord)]
                tAgA16_s = tAgA16[(None, a_m_coord << Int32(3), None, a_l_coord)]
                tAgA16_hi_s = tAgA16[(None, (a_m_coord << Int32(3)) + Int32(4), None, a_l_coord)]
                tAgA32_s = tAgA32[(None, a_m_coord << Int32(2), None, a_l_coord)]
                tAgA32_hi_s = tAgA32[(None, (a_m_coord << Int32(2)) + Int32(2), None, a_l_coord)]
                tAgA64_s = tAgA64[(None, a_m_coord << Int32(1), None, a_l_coord)]
                tBgB_s = tBgB[(None, n_tile, None, expert)]
                tAgSFA_s = tAgSFA[(None, a_m_coord, None, a_l_coord)]
                tBgSFB_s = tBgSFB[(None, n_tile, None, expert)]

                ab_producer_state.reset_count()
                peek = Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                for _kb in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state, peek, expected_tx=stage_tx)
                    kb = ab_producer_state.count
                    st = ab_producer_state.index
                    bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    if row_tier == Int32(0):
                        cute.copy(tma_atom_a16, tAgA16_s[(None, kb)], tAsA16[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    elif row_tier == Int32(1):
                        cute.copy(tma_atom_a32, tAgA32_s[(None, kb)], tAsA32[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    elif row_tier == Int32(2):
                        cute.copy(tma_atom_a64, tAgA64_s[(None, kb)], tAsA64[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    elif row_tier == Int32(3):
                        cute.copy(tma_atom_a64, tAgA64_s[(None, kb)], tAsA64[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                        cute.copy(tma_atom_a16, tAgA16_hi_s[(None, kb)], tAsA16_hi[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    elif row_tier == Int32(4):
                        cute.copy(tma_atom_a64, tAgA64_s[(None, kb)], tAsA64[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                        cute.copy(tma_atom_a32, tAgA32_hi_s[(None, kb)], tAsA32_hi[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    else:
                        cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, cache_policy=b_pol)
                    cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, cache_policy=b_pol)
                    ab_producer_state.advance()
                    peek = Boolean(1)
                    if ab_producer_state.count < k_tile_cnt:
                        peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                tile_id = tile_id + n_ctas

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

            tile_id = my_cta
            while tile_id < total_tiles:
                acc_stage_idx = (
                    (acc_producer_state.phase ^ Int32(1))
                    if cutlass.const_expr(self.overlapping_accum)
                    else acc_producer_state.index
                )
                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_idx)]
                tCtSFB_mma = tCtSFB
                if cutlass.const_expr(self.tile_n == 192):
                    blk_m = tile_id // num_n_tiles
                    n_tile_m = tile_id - blk_m * num_n_tiles
                    sfb_off = (n_tile_m & Int32(1)) << Int32(1)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + sfb_off,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                ab_consumer_state.reset_count()
                peek = Boolean(1)
                if ab_consumer_state.count < k_tile_cnt:
                    peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                acc_pipeline.producer_acquire(acc_producer_state)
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
                tile_id = tile_id + n_ctas

            acc_pipeline.producer_tail(acc_producer_state)

        # =====================================================================
        # Epilogue Warps (4 warps = 128 threads, warp-local 0-bank-conflict 64B coalesced STG.128)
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
            lane = epi_tidx & Int32(31)
            w_epi_base = warp_idx << Int32(9)      # 512 u32 = 32 rows x 16 u32 (2 KiB/warp, warp-private)
            w_lane_xor = (lane >> Int32(1)) & Int32(3)
            c_col = lane & Int32(3)                # 4 lanes -> 64B coalesced row store
            c_row0 = lane >> Int32(2)              # 8 rows/pass x 4 passes = 32 rows
            c_col2 = lane & Int32(1)               # 2 lanes -> 32B coalesced row store (tile_n=192 tail)
            c_row2 = lane >> Int32(1)              # 16 rows/pass x 2 passes = 32 rows

            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgC_dummy, epi_tile, False,
            )
            tTR_rSw = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            inter = N_w >> Int32(1)
            num_kp_i = inter >> Int32(7)
            sf_group_words = Int64(((a_rows + Int32(127)) >> Int32(7)) * Int32(128)) * Int64(num_kp_i)
            out_row_u32 = Int64(N_w >> Int32(1)) if cutlass.const_expr(not self.fused_swiglu) else Int64(inter >> Int32(2))
            num_subtiles = self.tile_n // 32  # 4 for 128, 6 for 192, 8 for 256
            num_sw_blocks = self.tile_n // 64  # 2 for 128, 3 for 192, 4 for 256
            mOut1_u32 = (
                cute.make_tensor(
                    cute.recast_ptr(mOut1.iterator, dtype=Uint32),
                    cute.make_layout((cute.size(mOut1) >> 1,)),
                )
                if cutlass.const_expr(self.fused_swiglu and self.tile_n == 256)
                else mOut1
            )

            tile_id = my_cta
            while tile_id < total_tiles:
                blk = tile_id // num_n_tiles
                n_tile = tile_id - blk * num_n_tiles
                lo = Int32(0)
                if blk < G and sBlk0[blk] == blk and sBlk0[blk + Int32(1)] > blk:
                    lo = blk
                else:
                    hi = G
                    while lo + Int32(1) < hi:
                        mid = (lo + hi) >> Int32(1)
                        if sBlk0[mid] <= blk:
                            lo = mid
                        else:
                            hi = mid
                expert = cute.arch.make_warp_uniform(lo)
                local_m = blk - sBlk0[expert]
                row_in_expert = (local_m << Int32(7)) + epi_tidx
                cnt = cute.arch.make_warp_uniform(sCnt[expert])
                is_live = row_in_expert < cnt
                warp_row_base_in_exp = (local_m << Int32(7)) + (warp_idx << Int32(5))
                warp_is_live = warp_row_base_in_exp < cnt
                warp_out_row_base = (
                    Int64((blk << Int32(7)) + (warp_idx << Int32(5)))
                    if is_compact != Int32(0)
                    else (Int64(expert) * Int64(a_rows) + Int64(warp_row_base_in_exp))
                )
                row_in_group = ((blk << Int32(7)) + epi_tidx) if is_compact != Int32(0) else row_in_expert
                sf_group_off = Int64(0) if is_compact != Int32(0) else (Int64(expert) * sf_group_words)

                reverse_subtile = Boolean(0)
                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_idx = acc_consumer_state.phase
                    reverse_subtile = acc_stage_idx == Int32(0)
                else:
                    acc_stage_idx = acc_consumer_state.index

                tTR_tAcc = cute.group_modes(
                    tTR_tAcc_base[(None, None, None, None, None, acc_stage_idx)], 3, 5
                )
                acc_pipeline.consumer_wait(acc_consumer_state)

                if cutlass.const_expr(not self.fused_swiglu):
                    # Plain BF16: 64B coalesced STG.128 (.wb keeps dn warm in L2 for moe_combine; .cs avoids L2 pollution on 1 GiB masked slab)
                    col_base_u32 = Int64((n_tile * Int32(self.tile_n)) >> Int32(1))
                    if warp_is_live:
                        for sub_i in cutlass.range(0, num_subtiles, 1, unroll=2):
                            sub = (Int32(num_subtiles - 1) - sub_i) if (cutlass.const_expr(self.overlapping_accum) and reverse_subtile) else sub_i
                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                            if cutlass.const_expr(self.overlapping_accum):
                                if sub_i == Int32(0):
                                    cute.arch.fence_view_async_tmem_load()
                                    with cute.arch.elect_one():
                                        acc_pipeline.consumer_release(acc_consumer_state)
                                    acc_consumer_state.advance()
                            s_row_off = w_epi_base + (lane << Int32(4))
                            for v4 in cutlass.range_constexpr(4):
                                i0 = v4 * 8
                                sw_q = (Int32(v4) ^ w_lane_xor) << Int32(2)
                                sEpi[s_row_off + sw_q + Int32(0)] = _bf16x2_pack_f32(tTR_rAcc[i0], tTR_rAcc[i0 + 1])
                                sEpi[s_row_off + sw_q + Int32(1)] = _bf16x2_pack_f32(tTR_rAcc[i0 + 2], tTR_rAcc[i0 + 3])
                                sEpi[s_row_off + sw_q + Int32(2)] = _bf16x2_pack_f32(tTR_rAcc[i0 + 4], tTR_rAcc[i0 + 5])
                                sEpi[s_row_off + sw_q + Int32(3)] = _bf16x2_pack_f32(tTR_rAcc[i0 + 6], tTR_rAcc[i0 + 7])
                            cute.arch.sync_warp()
                            sub_col_u32 = col_base_u32 + Int64(sub * Int32(16)) + Int64(c_col << Int32(2))
                            if is_compact != Int32(0):
                                for r_it in cutlass.range_constexpr(4):
                                    r_in_w = Int32(r_it * 8) + c_row0
                                    if warp_row_base_in_exp + r_in_w < cnt:
                                        r_xor = (r_in_w >> Int32(1)) & Int32(3)
                                        sq = w_epi_base + (r_in_w << Int32(4)) + ((c_col ^ r_xor) << Int32(2))
                                        dst_ptr = mOut0.iterator + (warp_out_row_base + Int64(r_in_w)) * out_row_u32 + sub_col_u32
                                        _st_global_v4_u32(dst_ptr, sEpi[sq], sEpi[sq + Int32(1)], sEpi[sq + Int32(2)], sEpi[sq + Int32(3)])
                            else:
                                for r_it in cutlass.range_constexpr(4):
                                    r_in_w = Int32(r_it * 8) + c_row0
                                    if warp_row_base_in_exp + r_in_w < cnt:
                                        r_xor = (r_in_w >> Int32(1)) & Int32(3)
                                        sq = w_epi_base + (r_in_w << Int32(4)) + ((c_col ^ r_xor) << Int32(2))
                                        dst_ptr = mOut0.iterator + (warp_out_row_base + Int64(r_in_w)) * out_row_u32 + sub_col_u32
                                        _st_global_cs_v4_u32(dst_ptr, sEpi[sq], sEpi[sq + Int32(1)], sEpi[sq + Int32(2)], sEpi[sq + Int32(3)])
                            cute.arch.sync_warp()
                    else:
                        if cutlass.const_expr(self.overlapping_accum):
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_consumer_state)
                            acc_consumer_state.advance()
                else:
                    # Fused SwiGLU: warp-local 0-bank-conflict 64B coalesced STG.128 (+ 32B tail for tile_n=192)
                    sw_col_base = n_tile * Int32(self.tile_n >> 1)
                    b0 = Uint32(0)
                    b1 = Uint32(0)
                    b2 = Uint32(0)
                    b3 = Uint32(0)
                    if warp_is_live:
                        for blk_i in cutlass.range_constexpr(num_sw_blocks):
                            blk32_rt = (
                                (Int32(num_sw_blocks - 1) - Int32(blk_i))
                                if (cutlass.const_expr(self.overlapping_accum) and reverse_subtile)
                                else Int32(blk_i)
                            )
                            amax = Float32(0.0) if cutlass.const_expr(self.fp4_weights) else Float32(1e-10)
                            for sub2 in cutlass.range_constexpr(2):
                                sub = blk32_rt * Int32(2) + Int32(sub2)
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                                for p in cutlass.range_constexpr(16):
                                    g_v = tTR_rAcc[2 * p]
                                    u_v = tTR_rAcc[2 * p + 1]
                                    sw_v = mul_rn_f32(_silu_tanh_f32(g_v), u_v)
                                    tTR_rSw[sub2 * 16 + p] = sw_v
                                    amax = fmax_f32(amax, fabs_f32(sw_v))
                            if cutlass.const_expr(self.overlapping_accum and blk_i == 0):
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_consumer_state)
                                acc_consumer_state.advance()
                            qscale, b_u32, _ = e8m0_from_amax_ue8m0(amax, allow_min_scale=self.fp4_weights)

                            half_pair = Int32(blk_i & 1)
                            s_row_off = w_epi_base + (lane << Int32(4))
                            for v4 in cutlass.range_constexpr(2):
                                b0i = v4 * 16
                                q_idx = (half_pair << Int32(1)) + Int32(v4)
                                sw_q = (q_idx ^ w_lane_xor) << Int32(2)
                                sEpi[s_row_off + sw_q + Int32(0)] = fp8x4_from_floats(
                                    mul_rn_f32(tTR_rSw[b0i], qscale), mul_rn_f32(tTR_rSw[b0i + 1], qscale),
                                    mul_rn_f32(tTR_rSw[b0i + 2], qscale), mul_rn_f32(tTR_rSw[b0i + 3], qscale),
                                )
                                sEpi[s_row_off + sw_q + Int32(1)] = fp8x4_from_floats(
                                    mul_rn_f32(tTR_rSw[b0i + 4], qscale), mul_rn_f32(tTR_rSw[b0i + 5], qscale),
                                    mul_rn_f32(tTR_rSw[b0i + 6], qscale), mul_rn_f32(tTR_rSw[b0i + 7], qscale),
                                )
                                sEpi[s_row_off + sw_q + Int32(2)] = fp8x4_from_floats(
                                    mul_rn_f32(tTR_rSw[b0i + 8], qscale), mul_rn_f32(tTR_rSw[b0i + 9], qscale),
                                    mul_rn_f32(tTR_rSw[b0i + 10], qscale), mul_rn_f32(tTR_rSw[b0i + 11], qscale),
                                )
                                sEpi[s_row_off + sw_q + Int32(3)] = fp8x4_from_floats(
                                    mul_rn_f32(tTR_rSw[b0i + 12], qscale), mul_rn_f32(tTR_rSw[b0i + 13], qscale),
                                    mul_rn_f32(tTR_rSw[b0i + 14], qscale), mul_rn_f32(tTR_rSw[b0i + 15], qscale),
                                )
                            if cutlass.const_expr((blk_i & 1) == 1):
                                cute.arch.sync_warp()
                                pair_base_blk32 = (
                                    blk32_rt
                                    if (cutlass.const_expr(self.overlapping_accum) and reverse_subtile)
                                    else (blk32_rt - Int32(1))
                                )
                                pair_col_u32 = Int64((sw_col_base + pair_base_blk32 * Int32(32)) >> Int32(2)) + Int64(c_col << Int32(2))
                                src_q = (c_col ^ Int32(2)) if (cutlass.const_expr(self.overlapping_accum) and reverse_subtile) else c_col
                                for r_it in cutlass.range_constexpr(4):
                                    r_in_w = Int32(r_it * 8) + c_row0
                                    if warp_row_base_in_exp + r_in_w < cnt:
                                        r_xor = (r_in_w >> Int32(1)) & Int32(3)
                                        sq = w_epi_base + (r_in_w << Int32(4)) + ((src_q ^ r_xor) << Int32(2))
                                        dst_ptr = mOut0.iterator + (warp_out_row_base + Int64(r_in_w)) * out_row_u32 + pair_col_u32
                                        _st_global_v4_u32(dst_ptr, sEpi[sq], sEpi[sq + Int32(1)], sEpi[sq + Int32(2)], sEpi[sq + Int32(3)])
                                cute.arch.sync_warp()
                            elif cutlass.const_expr(self.tile_n == 192 and blk_i == 2):
                                cute.arch.sync_warp()
                                tail_col_u32 = Int64((sw_col_base + Int32(64)) >> Int32(2)) + Int64(c_col2 << Int32(2))
                                for r_it in cutlass.range_constexpr(2):
                                    r_in_w = Int32(r_it * 16) + c_row2
                                    if warp_row_base_in_exp + r_in_w < cnt:
                                        r_xor = (r_in_w >> Int32(1)) & Int32(3)
                                        sq = w_epi_base + (r_in_w << Int32(4)) + ((c_col2 ^ r_xor) << Int32(2))
                                        dst_ptr = mOut0.iterator + (warp_out_row_base + Int64(r_in_w)) * out_row_u32 + tail_col_u32
                                        _st_global_v4_u32(dst_ptr, sEpi[sq], sEpi[sq + Int32(1)], sEpi[sq + Int32(2)], sEpi[sq + Int32(3)])
                                cute.arch.sync_warp()

                            if cutlass.const_expr(self.tile_n == 192):
                                if is_live:
                                    g_blk32 = n_tile * Int32(3) + Int32(blk_i)
                                    kp = g_blk32 >> Int32(2)
                                    sf_b = g_blk32 & Int32(3)
                                    word_idx = sf_group_off + _sm100_atom_word_index(row_in_group, kp, num_kp_i)
                                    mOut1[(word_idx << Int64(2)) + Int64(sf_b)] = Uint8(Int32(b_u32))
                            elif cutlass.const_expr(self.overlapping_accum):
                                if blk32_rt == Int32(0):
                                    b0 = b_u32
                                elif blk32_rt == Int32(1):
                                    b1 = b_u32
                                elif blk32_rt == Int32(2):
                                    b2 = b_u32
                                else:
                                    b3 = b_u32
                            else:
                                if cutlass.const_expr(blk_i == 0):
                                    b0 = b_u32
                                elif cutlass.const_expr(blk_i == 1):
                                    b1 = b_u32
                                elif cutlass.const_expr(blk_i == 2):
                                    b2 = b_u32
                                else:
                                    b3 = b_u32

                        # Write disjoint Uint16 halfwords (tile_n=128) or packed Uint32 word (tile_n=256) ONLY for live rows!
                        if cutlass.const_expr(self.tile_n != 192):
                            if is_live:
                                if cutlass.const_expr(self.tile_n == 128):
                                    kp = n_tile >> Int32(1)
                                    half_w = n_tile & Int32(1)
                                    word_idx = sf_group_off + _sm100_atom_word_index(row_in_group, kp, num_kp_i)
                                    mOut1[(word_idx << Int64(1)) + Int64(half_w)] = Uint16(Int32(b0 | (b1 << Uint32(8))))
                                else:
                                    kp = n_tile
                                    word_idx = sf_group_off + _sm100_atom_word_index(row_in_group, kp, num_kp_i)
                                    mOut1_u32[word_idx] = b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24))
                    else:
                        if cutlass.const_expr(self.overlapping_accum):
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_consumer_state)
                            acc_consumer_state.advance()

                if cutlass.const_expr(not self.overlapping_accum):
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                tile_id = tile_id + n_ctas

            if cutlass.const_expr(self.overlapping_accum):
                cute.arch.fence_view_async_tmem_load()
            cute.arch.barrier(barrier_id=self.tmem_dealloc_sync_bar_id, number_of_threads=epilog_threads)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
                cute.arch.dealloc_tmem(acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=False)
