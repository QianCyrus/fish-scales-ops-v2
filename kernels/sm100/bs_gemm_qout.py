"""SM100 fused MXFP8 quantized-output GEMM (Sm100QuantizedOutGemm) & AOT entries."""
from __future__ import annotations
from typing import Optional, Tuple
import cuda.bindings.driver as cuda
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
    Uint32,
)
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from kernels.common.quant_math import (
    fabs_f32,
    fmax_f32,
    fp8x4_from_floats,
)
from kernels.sm100.epi_math_f32x2 import (
    add_rn_f32x2,
    gelu_erf_pair_f32x2,
    mul_rn_f32x2,
)
from kernels.sm100.quant import _fast_ue8m0_from_bf16_amax, _stg_v4_u32
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_common import _fso_bias_term, _fso_clamp_index
from .bs_gemm_peak import make_peak_gemm_entry

# Sm100QuantizedOutGemm: Fused MXFP8 GEMM -> [bias] -> [erf-GELU] -> RN_bf16 -> MXFP8
# =============================================================================
class Sm100QuantizedOutGemm:
    """1-SM (128x{64,128}) or 2-SM (256x128 c(2,1)) MXFP8 GEMM writing quantized output
    (fp8_e4m3fn + SM100 1-D atom int32 scales) directly from TMEM using 1 or 2 epilogue
    warpgroups (4/8 warps), zero-division UE8M0, and STG.E.128 stores.
    100% bit-exact with fish-scales-ops 0.3.0 C++ cascade `linear_quantized`.
    """

    def __init__(
        self,
        mma_tiler_mn: Tuple[int, int] = (128, 128),
        cluster_shape_mn: Tuple[int, int] = (1, 1),
        mma_inst_tile_k: int = 4,
        swizzle_size: int = 1,
        enable_pdl: bool = True,
        fp4_weights: bool = False,
    ):
        assert mma_tiler_mn in ((128, 64), (128, 128), (128, 192), (256, 128))
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.use_2cta_instrs = mma_tiler_mn[0] == 256
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.mma_inst_tile_k = int(mma_inst_tile_k)
        self.cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        self.occupancy = 1
        self.swizzle_size = int(swizzle_size)
        self.enable_pdl = bool(enable_pdl)
        self.fp4_weights = bool(fp4_weights)

        self.num_epi_wg = 1 if mma_tiler_mn[1] == 64 else 2
        self.subs_per_wg = mma_tiler_mn[1] // (32 * self.num_epi_wg)
        if self.num_epi_wg == 1:
            self.epilogue_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.threads_per_cta = 32 * 6
        else:
            self.epilogue_warp_id = (0, 1, 2, 3, 4, 5, 6, 7)
            self.mma_warp_id = 8
            self.tma_warp_id = 9
            self.threads_per_cta = 32 * 10

        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3
        self.wg0_bias_bar_id = 4
        self.wg1_bias_bar_id = 5

        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = 512

    def _setup_attributes(self):
        # U4_UNPACK_U8 TMA writes one byte per E2M1 element in shared memory.
        # The transaction size below still counts the packed bytes fetched.
        self.b_smem_dtype = cutlass.Uint8 if self.fp4_weights else self.b_dtype
        self.mma_inst_shape_mn = (self.mma_tiler[0], self.mma_tiler[1])
        self.mma_inst_shape_mn_sfb = (
            self.mma_inst_shape_mn[0] // (2 if self.use_2cta_instrs else 1),
            cute.round_up(self.mma_inst_shape_mn[1], 128),
        )
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mn_sfb,
        )
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (
            self.mma_inst_shape_mn[0],
            self.mma_inst_shape_mn[1],
            mma_inst_shape_k * self.mma_inst_tile_k,
        )
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mn_sfb[0],
            self.mma_inst_shape_mn_sfb[1],
            mma_inst_shape_k * self.mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cta_tile_shape_mnk_sfb = (
            self.mma_tiler_sfb[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_sfb[1],
            self.mma_tiler_sfb[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma_sfb.thr_id.shape,)
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.num_mcast_ctas_sfb = cute.size(self.cluster_layout_sfb_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.is_sfb_mcast = self.num_mcast_ctas_sfb > 1

        # Fixed (128, 32) epi_tile: each thread in a 128-thread WG owns 1 full 32-element MXFP8 block!
        self.epi_tile = (128, 32)
        self.epi_tile_n = 32
        self.num_acc_stage = 2

        a1 = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
        b1 = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_smem_dtype, 1)
        sfa1 = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, self.sf_vec_size, 1)
        sfb1 = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, self.sf_vec_size, 1)
        ab_bytes = (
            cute.size_in_bytes(self.a_dtype, a1)
            + cute.size_in_bytes(self.b_smem_dtype, b1)
            + cute.size_in_bytes(self.sf_dtype, sfa1)
            + cute.size_in_bytes(self.sf_dtype, sfb1)
        )
        reserved = 4096 + self.cta_tile_shape_mnk[1] * 4 + 1024  # mbarriers + sBias + alignments
        self.num_ab_stage = (self.smem_capacity - reserved) // ab_bytes

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_smem_dtype, self.num_ab_stage
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage
        )

        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn) * self.mma_inst_tile_k
        self.num_sfb_tmem_cols = (self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn) * self.mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[1] * self.num_acc_stage

    def _mainloop_s2t(self, sSF: cute.Tensor, tCtSF: cute.Tensor):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tCtSF)
        copy_atom_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_s2t_)
        tCtSF_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_s2t, tCtSF_s2t

    @cute.jit
    def aot_entry(
        self,
        mA: cute.Tensor,          # [M, K] fp8_e4m3fn
        mB: cute.Tensor,          # [N, K] fp8_e4m3fn or [N, K/2] packed e2m1
        mOut_u32: cute.Tensor,    # flat uint32 view of [M, N] fp8 (length M * N // 4)
        mOutScale: cute.Tensor,   # 1-D int32 SM100 atom scales [align(M, 128) * (N // 128)]
        mSFA_u8: cute.Tensor,     # 1-D uint8
        mSFB_u8: cute.Tensor,     # 1-D uint8
        mBias: cute.Tensor,       # [N] bf16 (or dummy [1])
        has_bias: Int32,
        act_kind: Int32,
        max_active_clusters: Int32,
        pdl: Int32,
        stream: cuda.CUstream,
    ):
        m = cute.size(mA, mode=[0])
        k = cute.size(mA, mode=[1])
        n = cute.size(mB, mode=[0])
        l = 1

        a_tensor = cute.make_tensor(mA.iterator, layout=cute.make_ordered_layout((m, k, l), order=(1, 0, 2)))
        w_iter = (
            cute.recast_ptr(mB.iterator, dtype=cutlass.Float4E2M1FN)
            if cutlass.const_expr(self.fp4_weights)
            else mB.iterator
        )
        b_tensor = cute.make_tensor(w_iter, layout=cute.make_ordered_layout((n, k, l), order=(1, 0, 2)))
        c_dummy = cute.make_tensor(
            cute.recast_ptr(mOut_u32.iterator, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((m, n, l), order=(1, 0, 2)),
        )

        self.a_dtype = cutlass.Float8E4M3FN
        self.b_dtype = cutlass.Float4E2M1FN if self.fp4_weights else cutlass.Float8E4M3FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.c_dtype = cutlass.BFloat16
        self.a_major_mode = utils.LayoutEnum.from_tensor(a_tensor).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b_tensor).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c_dummy)

        self._setup_attributes()

        a_sf_ptr = cute.recast_ptr(mSFA_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        b_sf_ptr = cute.recast_ptr(mSFB_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        sfa_tensor = cute.make_tensor(a_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, 32))
        sfb_tensor = cute.make_tensor(b_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(b_tensor.shape, 32))

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mn_sfb,
        )
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(self.cluster_shape_mn, tiled_mma.thr_id)
        sfb_smem_layout = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))

        self.num_tma_load_bytes = (
            cute.size_in_bytes(self.a_dtype, a_smem_layout)
            + cute.size_in_bytes(self.b_dtype, b_smem_layout)
            + cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
            + cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        ) * atom_thr_size

        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sBias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.cta_tile_shape_mnk[1]], 16]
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

        if Int32(m) > Int32(0) and Int32(n) > Int32(0) and Int32(k) > Int32(0):
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a_tensor, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, b_tensor, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
                internal_type=(cutlass.Uint8 if cutlass.const_expr(self.fp4_weights) else None),
            )
            tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
                sfa_op, sfa_tensor, sfa_smem_layout, self.mma_tiler, tiled_mma,
                self.cluster_layout_vmnk.shape, internal_type=cutlass.Int16,
            )
            tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
                sfb_op, sfb_tensor, sfb_smem_layout, self.mma_tiler_sfb, tiled_mma_sfb,
                self.cluster_layout_sfb_vmnk.shape, internal_type=cutlass.Int16,
            )

            if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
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

            c_shape = cute.slice_(self.cta_tile_shape_mnk, (None, None, 0))
            gc = cute.zipped_divide(c_dummy, tiler=c_shape)
            num_ctas_mnl = gc[(0, (None, None, None))].shape
            tile_sched_params = utils.PersistentTileSchedulerParams(
                num_ctas_mnl, (*self.cluster_shape_mn, 1), swizzle_size=self.swizzle_size, raster_along_m=True
            )
            grid = utils.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)

            if pdl != Int32(0):
                self.kernel_quant_out(
                    tiled_mma,
                    tiled_mma_sfb,
                    tma_atom_a,
                    tma_tensor_a,
                    tma_atom_b,
                    tma_tensor_b,
                    tma_atom_sfa,
                    tma_tensor_sfa,
                    tma_atom_sfb,
                    tma_tensor_sfb,
                    c_dummy,
                    self.cluster_layout_vmnk,
                    self.cluster_layout_sfb_vmnk,
                    self.a_smem_layout_staged,
                    self.b_smem_layout_staged,
                    self.sfa_smem_layout_staged,
                    self.sfb_smem_layout_staged,
                    self.epi_tile,
                    tile_sched_params,
                    mOut_u32,
                    mOutScale,
                    mBias,
                    Int32(m),
                    Int32(n),
                    has_bias,
                    act_kind,
                    pdl,
                ).launch(
                    grid=grid,
                    block=[self.threads_per_cta, 1, 1],
                    cluster=(*self.cluster_shape_mn, 1),
                    min_blocks_per_mp=1,
                    stream=stream,
                    use_pdl=True,
                )
            else:
                self.kernel_quant_out(
                    tiled_mma,
                    tiled_mma_sfb,
                    tma_atom_a,
                    tma_tensor_a,
                    tma_atom_b,
                    tma_tensor_b,
                    tma_atom_sfa,
                    tma_tensor_sfa,
                    tma_atom_sfb,
                    tma_tensor_sfb,
                    c_dummy,
                    self.cluster_layout_vmnk,
                    self.cluster_layout_sfb_vmnk,
                    self.a_smem_layout_staged,
                    self.b_smem_layout_staged,
                    self.sfa_smem_layout_staged,
                    self.sfb_smem_layout_staged,
                    self.epi_tile,
                    tile_sched_params,
                    mOut_u32,
                    mOutScale,
                    mBias,
                    Int32(m),
                    Int32(n),
                    has_bias,
                    act_kind,
                    pdl,
                ).launch(
                    grid=grid,
                    block=[self.threads_per_cta, 1, 1],
                    cluster=(*self.cluster_shape_mn, 1),
                    min_blocks_per_mp=1,
                    stream=stream,
                    use_pdl=False,
                )

    @cute.kernel
    def kernel_quant_out(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        mOut_u32: cute.Tensor,
        mOutScale: cute.Tensor,
        mBias: cute.Tensor,
        M: Int32,
        N: Int32,
        has_bias: Int32,
        act_kind: Int32,
        pdl: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        cta_rank_in_cluster = cute.arch.block_idx_in_cluster()
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank_in_cluster)
        is_leader_cta = block_in_cluster_coord_vmnk[0] == 0
        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sBias = storage.sBias.get_tensor(cute.make_layout((self.cta_tile_shape_mnk[1],)))

        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        num_acc_consumers = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_acc_consumers),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem_dealloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_dealloc_sync_bar_id,
            num_threads=32 * len(self.epilogue_warp_id),
        )
        epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=self.epilog_sync_bar_id,
            num_threads=32 * len(self.epilogue_warp_id),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )

        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            sfa_full_mcast_mask = a_full_mcast_mask
        if cutlass.const_expr(self.is_b_mcast):
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
        if cutlass.const_expr(self.is_sfb_mcast):
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gSFA_mkl = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFB_nkl = cute.local_tile(mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
        k_tile_cnt = cute.size(gA_mkl, mode=[3])
        num_kp = N >> Int32(7)
        num_n_tiles = Int32(cute.size(gC_mnl, mode=[3]))

        thr_mma = tiled_mma.get_slice(block_in_cluster_coord_vmnk[0])
        thr_mma_sfb = tiled_mma_sfb.get_slice(block_in_cluster_coord_sfb_vmnk[0])
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, block_in_cluster_coord_vmnk[2], a_cta_layout,
            cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, block_in_cluster_coord_vmnk[1], b_cta_layout,
            cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa, block_in_cluster_coord_vmnk[2], a_cta_layout,
            cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb, block_in_cluster_coord_sfb_vmnk[1], sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
        if warp_idx != self.tma_warp_id and pdl != Int32(0):
            griddepcontrol_wait()

        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            if pdl >= Int32(2) and work_tile.is_valid_tile:
                tc0 = work_tile.tile_idx
                if Int32(tc0[1]) < num_n_tiles:
                    mma_m0 = tc0[0] // cute.size(tiled_mma.thr_id.shape)
                    tAgA_0 = tAgA[(None, mma_m0, None, tc0[2])]
                    tBgB_0 = tBgB[(None, tc0[1], None, tc0[2])]
                    tAgSFA_0 = tAgSFA[(None, mma_m0, None, tc0[2])]
                    slice_n0 = tc0[1] // 2 if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64) else tc0[1]
                    tBgSFB_0 = tBgSFB[(None, slice_n0, None, tc0[2])]

                    wf_max = 1 if cutlass.const_expr(self.use_2cta_instrs) else 2
                    pre = Int32(min(wf_max, max(0, self.num_ab_stage - 1)))
                    if pre > k_tile_cnt:
                        pre = k_tile_cnt

                    ab_producer_state.reset_count()
                    act_state = ab_producer_state.clone()
                    peek_wf = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < pre else Boolean(1)
                    for _kb in cutlass.range(0, pre, 1, unroll=1):
                        ab_pipeline.producer_acquire(ab_producer_state, peek_wf)
                        kb = ab_producer_state.count
                        st = ab_producer_state.index
                        bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                        cute.copy(tma_atom_b, tBgB_0[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask)
                        cute.copy(tma_atom_sfb, tBgSFB_0[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask)
                        ab_producer_state.advance()
                        peek_wf = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < pre else Boolean(1)

                    griddepcontrol_wait()

                    for _kb in cutlass.range(0, pre, 1, unroll=1):
                        kb = act_state.count
                        st = act_state.index
                        bar = ab_pipeline.producer_get_barrier(act_state)
                        cute.copy(tma_atom_a, tAgA_0[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask)
                        cute.copy(tma_atom_sfa, tAgSFA_0[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask)
                        act_state.advance()

                    peek0 = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < k_tile_cnt else Boolean(1)
                    for _kb in cutlass.range(pre, k_tile_cnt, 1, unroll=1):
                        ab_pipeline.producer_acquire(ab_producer_state, peek0)
                        kb = ab_producer_state.count
                        st = ab_producer_state.index
                        bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                        cute.copy(tma_atom_a, tAgA_0[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask)
                        cute.copy(tma_atom_b, tBgB_0[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask)
                        cute.copy(tma_atom_sfa, tAgSFA_0[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask)
                        cute.copy(tma_atom_sfb, tBgSFB_0[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask)
                        ab_producer_state.advance()
                        peek0 = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < k_tile_cnt else Boolean(1)
                else:
                    griddepcontrol_wait()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            else:
                if pdl != Int32(0):
                    griddepcontrol_wait()

            while work_tile.is_valid_tile:
                tc = work_tile.tile_idx
                if Int32(tc[1]) < num_n_tiles:
                    mma_m = tc[0] // cute.size(tiled_mma.thr_id.shape)
                    tAgA_s = tAgA[(None, mma_m, None, tc[2])]
                    tBgB_s = tBgB[(None, tc[1], None, tc[2])]
                    tAgSFA_s = tAgSFA[(None, mma_m, None, tc[2])]
                    slice_n = tc[1]
                    if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                        slice_n = tc[1] // 2
                    tBgSFB_s = tBgSFB[(None, slice_n, None, tc[2])]
                    ab_producer_state.reset_count()
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < k_tile_cnt else Boolean(1)
                    for _kb in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        ab_pipeline.producer_acquire(ab_producer_state, peek)
                        kb = ab_producer_state.count
                        st = ab_producer_state.index
                        bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                        cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask)
                        cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask)
                        cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask)
                        cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask)
                        ab_producer_state.advance()
                        peek = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < k_tile_cnt else Boolean(1)
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            if pdl != Int32(0):
                griddepcontrol_launch_dependents()
            ab_pipeline.producer_tail(ab_producer_state)

        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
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
            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self._mainloop_s2t(sSFA, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self._mainloop_s2t(sSFB, tCtSFB)

            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            num_kphases = cute.size(tCrA, mode=[2])

            while work_tile.is_valid_tile:
                tc = work_tile.tile_idx
                if Int32(tc[1]) < num_n_tiles:
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    ab_consumer_state.reset_count()
                    peek = ab_pipeline.consumer_try_wait(ab_consumer_state) if (ab_consumer_state.count < k_tile_cnt and is_leader_cta) else Boolean(1)
                    if is_leader_cta:
                        acc_pipeline.producer_acquire(acc_producer_state)
                    tCtSFB_mma = tCtSFB
                    if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                        offset = Int32(2) if (tc[1] % 2 == 1) else Int32(0)
                        shifted_ptr = cute.recast_ptr(
                            acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + offset,
                            dtype=self.sf_dtype,
                        )
                        tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                    elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                        offset = (Int32(tc[1]) & Int32(1)) << Int32(1)
                        shifted_ptr = cute.recast_ptr(
                            acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + offset,
                            dtype=self.sf_dtype,
                        )
                        tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _kb in range(k_tile_cnt):
                        if is_leader_cta:
                            ab_pipeline.consumer_wait(ab_consumer_state, peek)
                            s2t_stage = (None, None, None, None, ab_consumer_state.index)
                            cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[s2t_stage], tCtSFA_s2t)
                            cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[s2t_stage], tCtSFB_s2t)
                            for kp in cutlass.range_constexpr(num_kphases):
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB_mma[(None, None, kp)].iterator)
                                cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, kp, ab_consumer_state.index)], tCrB[(None, None, kp, ab_consumer_state.index)], tCtAcc)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            ab_pipeline.consumer_release(ab_consumer_state)
                            ab_consumer_state.advance()
                            peek = ab_pipeline.consumer_try_wait(ab_consumer_state) if ab_consumer_state.count < k_tile_cnt else Boolean(1)
                    if is_leader_cta:
                        acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            acc_pipeline.producer_tail(acc_producer_state)

        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            if cutlass.const_expr(self.num_epi_wg == 1):
                wg_id = Int32(0)
                wg_tidx = Int32(tidx)
            else:
                wg_id = Int32(tidx) >> Int32(7)  # 0 or 1
                wg_tidx = Int32(tidx) & Int32(127)
            tCgC_x = utils.gemm.sm100.transform_partitioned_tensor_layout(tCgC)
            tCtAcc_x = utils.gemm.sm100.transform_partitioned_tensor_layout(tCtAcc_base)
            tiled_copy_t2r, tTR_tAcc_all, tTR_rAcc = utils.gemm.sm100.epilogue_tmem_copy_and_partition(
                self, wg_tidx, tCtAcc_x, tCgC_x, epi_tile, use_2cta_instrs
            )

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            row_u32_stride = Int64(N >> Int32(2))
            m_pad = ((M + Int32(127)) >> Int32(7)) << Int32(7)
            mOutScale_u16 = cute.make_tensor(
                cute.recast_ptr(mOutScale.iterator, dtype=cutlass.Uint16),
                cute.make_layout((cute.size(mOutScale) * Int32(2),)),
            )
            mOutScale_u8 = cute.make_tensor(
                cute.recast_ptr(mOutScale.iterator, dtype=cutlass.Uint8),
                cute.make_layout((cute.size(mOutScale) * Int32(4),)),
            )

            while work_tile.is_valid_tile:
                tc = work_tile.tile_idx
                # tc[0] is the CTA's M-block index (each CTA owns 128 rows in both 1-SM & 2-SM!)
                cta_m_tile = Int32(tc[0])
                tile_n = Int32(tc[1])
                if tile_n < num_n_tiles:
                    m_row = cta_m_tile * Int32(128) + wg_tidx
                    col_base = tile_n * Int32(self.cta_tile_shape_mnk[1])

                    # Stage this WG's disjoint bias columns into SMEM once per tile (normalizes -0.0 once!)
                    cols_per_wg = self.subs_per_wg * 32
                    if has_bias != Int32(0):
                        if wg_tidx < Int32(cols_per_wg):
                            c_wg = wg_id * Int32(cols_per_wg) + wg_tidx
                            n_i = _fso_clamp_index(col_base + c_wg, N)
                            sBias[c_wg] = _fso_bias_term(mBias[n_i].to(Float32))
                        if cutlass.const_expr(self.num_epi_wg == 1):
                            cute.arch.barrier(barrier_id=self.wg0_bias_bar_id, number_of_threads=128)
                        elif wg_id == Int32(0):
                            cute.arch.barrier(barrier_id=self.wg0_bias_bar_id, number_of_threads=128)
                        else:
                            cute.arch.barrier(barrier_id=self.wg1_bias_bar_id, number_of_threads=128)

                    tTR_tAcc = cute.group_modes(
                        tTR_tAcc_all[(None, None, None, None, None, acc_consumer_state.index)], 3, 5
                    )
                    acc_pipeline.consumer_wait(acc_consumer_state)

                    sub_start = wg_id * Int32(self.subs_per_wg)
                    packed_sf = Uint32(0)
                    row_in_atom = Int64(((m_row & Int32(31)) << Int32(2)) + ((m_row >> Int32(5)) & Int32(3)))
                    m_blk = Int64(m_row >> Int32(7)) * Int64(num_kp)
                    # Rolled loop (unroll=1): keeps f32x2 GELU+quantize body ~18 KB inside L1 I-cache!
                    for s_off in cutlass.range(0, self.subs_per_wg, 1, unroll=1):
                        sub = sub_start + Int32(s_off)
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                        if s_off == Int32(self.subs_per_wg - 1):
                            # acc_pipeline's mbarrier waits for all epilogue warps — zero extra cross-WG barrier!
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_consumer_state)
                            acc_consumer_state.advance()

                        c0 = col_base + sub * Int32(32)
                        b_val = Uint32(0)
                        if m_row < M and c0 < N:
                            if has_bias != Int32(0):
                                sb_base = sub * Int32(32)
                                for p in cutlass.range_constexpr(0, 32, 2):
                                    tTR_rAcc[p], tTR_rAcc[p + 1] = add_rn_f32x2(
                                        tTR_rAcc[p], tTR_rAcc[p + 1],
                                        sBias[sb_base + Int32(p)], sBias[sb_base + Int32(p + 1)],
                                    )
                            if act_kind == Int32(1):
                                for p in cutlass.range_constexpr(0, 32, 2):
                                    tTR_rAcc[p], tTR_rAcc[p + 1] = gelu_erf_pair_f32x2(
                                        tTR_rAcc[p], tTR_rAcc[p + 1]
                                    )
                            amax = Float32(1e-10)
                            for j in cutlass.range_constexpr(32):
                                # Exact 0.3.0 linear_quantized contract: RN_bf16 -> 1x32 MXFP8
                                v = tTR_rAcc[j].to(cutlass.BFloat16).to(Float32)
                                tTR_rAcc[j] = v
                                amax = fmax_f32(amax, fabs_f32(v))
                            # Provably bit-exact zero-division UE8M0 for BF16 amax >= 1e-10!
                            qscale, b_u32 = _fast_ue8m0_from_bf16_amax(amax)
                            out_base = Int64(m_row) * row_u32_stride + Int64(c0 >> Int32(2))
                            q0, q1 = mul_rn_f32x2(tTR_rAcc[0], tTR_rAcc[1], qscale, qscale)
                            q2, q3 = mul_rn_f32x2(tTR_rAcc[2], tTR_rAcc[3], qscale, qscale)
                            w0 = fp8x4_from_floats(q0, q1, q2, q3)
                            q4, q5 = mul_rn_f32x2(tTR_rAcc[4], tTR_rAcc[5], qscale, qscale)
                            q6, q7 = mul_rn_f32x2(tTR_rAcc[6], tTR_rAcc[7], qscale, qscale)
                            w1 = fp8x4_from_floats(q4, q5, q6, q7)
                            q8, q9 = mul_rn_f32x2(tTR_rAcc[8], tTR_rAcc[9], qscale, qscale)
                            q10, q11 = mul_rn_f32x2(tTR_rAcc[10], tTR_rAcc[11], qscale, qscale)
                            w2 = fp8x4_from_floats(q8, q9, q10, q11)
                            q12, q13 = mul_rn_f32x2(tTR_rAcc[12], tTR_rAcc[13], qscale, qscale)
                            q14, q15 = mul_rn_f32x2(tTR_rAcc[14], tTR_rAcc[15], qscale, qscale)
                            w3 = fp8x4_from_floats(q12, q13, q14, q15)
                            _stg_v4_u32(mOut_u32.iterator + out_base, w0, w1, w2, w3)
                            q16, q17 = mul_rn_f32x2(tTR_rAcc[16], tTR_rAcc[17], qscale, qscale)
                            q18, q19 = mul_rn_f32x2(tTR_rAcc[18], tTR_rAcc[19], qscale, qscale)
                            w4 = fp8x4_from_floats(q16, q17, q18, q19)
                            q20, q21 = mul_rn_f32x2(tTR_rAcc[20], tTR_rAcc[21], qscale, qscale)
                            q22, q23 = mul_rn_f32x2(tTR_rAcc[22], tTR_rAcc[23], qscale, qscale)
                            w5 = fp8x4_from_floats(q20, q21, q22, q23)
                            q24, q25 = mul_rn_f32x2(tTR_rAcc[24], tTR_rAcc[25], qscale, qscale)
                            q26, q27 = mul_rn_f32x2(tTR_rAcc[26], tTR_rAcc[27], qscale, qscale)
                            w6 = fp8x4_from_floats(q24, q25, q26, q27)
                            q28, q29 = mul_rn_f32x2(tTR_rAcc[28], tTR_rAcc[29], qscale, qscale)
                            q30, q31 = mul_rn_f32x2(tTR_rAcc[30], tTR_rAcc[31], qscale, qscale)
                            w7 = fp8x4_from_floats(q28, q29, q30, q31)
                            _stg_v4_u32(mOut_u32.iterator + out_base + Int64(4), w4, w5, w6, w7)
                            b_val = b_u32
                        if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                            if m_row < m_pad and c0 < N:
                                kp = c0 >> Int32(7)
                                sf_b = (c0 >> Int32(5)) & Int32(3)
                                sf_off = (m_blk + Int64(kp)) * Int64(128) + row_in_atom
                                mOutScale_u8[(sf_off << Int64(2)) + Int64(sf_b)] = cutlass.Uint8(b_val)
                        else:
                            packed_sf = packed_sf | (b_val << Uint32(Int32(s_off) << Int32(3)))

                    # Zero-SMEM, zero-cross-WG-barrier, conflict-free u16 scale write (64-col half-atom or 128-col per-WG)!
                    if cutlass.const_expr(self.cta_tile_shape_mnk[1] != 192):
                        if m_row < m_pad:
                            if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                                sf_off = (m_blk + Int64(tile_n >> Int32(1))) * Int64(128) + row_in_atom
                                mOutScale_u16[(sf_off << Int64(1)) + Int64(tile_n & Int32(1))] = cutlass.Uint16(packed_sf)
                            else:
                                sf_off = (m_blk + Int64(tile_n)) * Int64(128) + row_in_atom
                                mOutScale_u16[(sf_off << Int64(1)) + Int64(wg_id)] = cutlass.Uint16(packed_sf)
                    if has_bias != Int32(0):
                        if cutlass.const_expr(self.num_epi_wg == 1):
                            cute.arch.barrier(barrier_id=self.wg0_bias_bar_id, number_of_threads=128)
                        elif wg_id == Int32(0):
                            cute.arch.barrier(barrier_id=self.wg0_bias_bar_id, number_of_threads=128)
                        else:
                            cute.arch.barrier(barrier_id=self.wg1_bias_bar_id, number_of_threads=128)

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            tmem_dealloc_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(acc_tmem_ptr)


def make_quant_out_entry(
    mma_tiler_mn: Tuple[int, int] = (128, 128),
    cluster_shape_mn: Tuple[int, int] = (1, 1),
    mma_inst_tile_k: int = 4,
    swizzle_size: int = 1,
    fp4_weights: bool = False,
    name: Optional[str] = None,
):
    gemm = Sm100QuantizedOutGemm(
        fp4_weights=fp4_weights,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        mma_inst_tile_k=mma_inst_tile_k,
        swizzle_size=swizzle_size,
        enable_pdl=True,
    )

    @cute.jit
    def entry(
        mA: cute.Tensor,
        mB: cute.Tensor,
        mOut_u32: cute.Tensor,
        mOutScale: cute.Tensor,
        mSFA_u8: cute.Tensor,
        mSFB_u8: cute.Tensor,
        mBias: cute.Tensor,
        has_bias: Int32,
        act_kind: Int32,
        max_active_clusters: Int32,
        pdl: Int32,
        stream: cuda.CUstream,
    ):
        gemm.aot_entry(
            mA, mB, mOut_u32, mOutScale, mSFA_u8, mSFB_u8, mBias,
            has_bias, act_kind, max_active_clusters, pdl, stream,
        )

    if name is not None:
        if hasattr(entry, "_func"):
            entry._func.__name__ = name
            entry._func.__qualname__ = name
        entry.__name__ = name
        entry.__qualname__ = name
    return entry


# =============================================================================
# Production Peak-MFU & Quantized-Out AOT Entries (Pareto-optimal B200/B300 set)
# =============================================================================
sm100_peak_128x64_c1x1_id = make_peak_gemm_entry((128, 64), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, name="sm100_peak_128x64_c1x1_id")
sm100_peak_128x64_c1x1_epi = make_peak_gemm_entry((128, 64), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, name="sm100_peak_128x64_c1x1_epi")
sm100_peak_128x64_c1x1_bias = make_peak_gemm_entry((128, 64), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, with_residual=False, name="sm100_peak_128x64_c1x1_bias")
sm100_peak_256x64_c2x1_id = make_peak_gemm_entry((256, 64), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, name="sm100_peak_256x64_c2x1_id")
sm100_peak_256x64_c2x1_epi = make_peak_gemm_entry((256, 64), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, name="sm100_peak_256x64_c2x1_epi")
sm100_peak_256x64_c2x1_bias = make_peak_gemm_entry((256, 64), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, with_residual=False, name="sm100_peak_256x64_c2x1_bias")
sm100_peak_128x128_c1x1_id = make_peak_gemm_entry((128, 128), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, name="sm100_peak_128x128_c1x1_id")
sm100_peak_128x128_c1x1_epi = make_peak_gemm_entry((128, 128), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, name="sm100_peak_128x128_c1x1_epi")
sm100_peak_128x128_c1x1_bias = make_peak_gemm_entry((128, 128), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, with_residual=False, name="sm100_peak_128x128_c1x1_bias")
sm100_peak_128x192_c1x1_id = make_peak_gemm_entry((128, 192), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, name="sm100_peak_128x192_c1x1_id")
sm100_peak_128x192_c1x1_epi = make_peak_gemm_entry((128, 192), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, name="sm100_peak_128x192_c1x1_epi")
sm100_peak_128x192_c1x1_bias = make_peak_gemm_entry((128, 192), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, with_residual=False, name="sm100_peak_128x192_c1x1_bias")
sm100_peak_128x256_c1x1_id = make_peak_gemm_entry((128, 256), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, name="sm100_peak_128x256_c1x1_id")
sm100_peak_256x128_c2x1_st_id = make_peak_gemm_entry((256, 128), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, name="sm100_peak_256x128_c2x1_st_id")
sm100_peak_256x128_c2x1_st_sw4_id = make_peak_gemm_entry((256, 128), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=4, name="sm100_peak_256x128_c2x1_st_sw4_id")
sm100_peak_256x128_k256_c2x1_sw4_id = make_peak_gemm_entry((256, 128), (2, 1), mma_inst_tile_k=8, use_clc=False, use_tma_store=True, swizzle_size=4, name="sm100_peak_256x128_k256_c2x1_sw4_id")
sm100_peak_256x128_c4x1_st_id = make_peak_gemm_entry((256, 128), (4, 1), use_clc=False, use_tma_store=True, swizzle_size=1, name="sm100_peak_256x128_c4x1_st_id")
sm100_peak_256x128_c2x1_st_epi = make_peak_gemm_entry((256, 128), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, name="sm100_peak_256x128_c2x1_st_epi")
sm100_peak_256x128_c2x1_st_bias = make_peak_gemm_entry((256, 128), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, with_residual=False, name="sm100_peak_256x128_c2x1_st_bias")
sm100_peak_256x192_c2x1_id = make_peak_gemm_entry((256, 192), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, name="sm100_peak_256x192_c2x1_id")
sm100_peak_256x192_c2x1_epi = make_peak_gemm_entry((256, 192), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, name="sm100_peak_256x192_c2x1_epi")
sm100_peak_256x192_c2x1_bias = make_peak_gemm_entry((256, 192), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, with_residual=False, name="sm100_peak_256x192_c2x1_bias")
sm100_peak_256x192_k256_c2x1_id = make_peak_gemm_entry((256, 192), (2, 1), mma_inst_tile_k=8, use_clc=False, use_tma_store=True, swizzle_size=1, name="sm100_peak_256x192_k256_c2x1_id")
sm100_peak_256x192_k256_c2x1_epi = make_peak_gemm_entry((256, 192), (2, 1), mma_inst_tile_k=8, use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, name="sm100_peak_256x192_k256_c2x1_epi")
sm100_peak_256x256_c2x1_st_sw1_id = make_peak_gemm_entry((256, 256), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, name="sm100_peak_256x256_c2x1_st_sw1_id")
sm100_peak_256x256_c2x1_st_sw4_id = make_peak_gemm_entry((256, 256), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=4, name="sm100_peak_256x256_c2x1_st_sw4_id")
sm100_peak_256x256_c2x2_st_nm_id = make_peak_gemm_entry((256, 256), (2, 2), use_clc=False, use_tma_store=True, swizzle_size=1, raster_along_m=False, name="sm100_peak_256x256_c2x2_st_nm_id")
sm100_peak_256x256_c2x1_ns_sw1_id = make_peak_gemm_entry((256, 256), (2, 1), use_clc=False, use_tma_store=False, swizzle_size=1, num_epi_wg=2, name="sm100_peak_256x256_c2x1_ns_sw1_id")
sm100_peak_256x256_c2x1_ns_nm4_id = make_peak_gemm_entry((256, 256), (2, 1), use_clc=False, use_tma_store=False, swizzle_size=4, raster_along_m=False, num_epi_wg=2, name="sm100_peak_256x256_c2x1_ns_nm4_id")
sm100_peak_256x256_c2x1_clc_sw4_id = make_peak_gemm_entry((256, 256), (2, 1), use_clc=True, use_tma_store=True, swizzle_size=4, name="sm100_peak_256x256_c2x1_clc_sw4_id")
sm100_peak_256x256_c2x1_clc_sw4_epi = make_peak_gemm_entry((256, 256), (2, 1), use_clc=True, use_tma_store=True, swizzle_size=4, with_epilogue=True, name="sm100_peak_256x256_c2x1_clc_sw4_epi")
sm100_peak_256x256_c2x1_st_sw8_id = make_peak_gemm_entry((256, 256), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=8, name="sm100_peak_256x256_c2x1_st_sw8_id")
sm100_peak_256x256_c2x1_ns_clc_sw8_id = make_peak_gemm_entry((256, 256), (2, 1), use_clc=True, use_tma_store=False, swizzle_size=8, num_epi_wg=2, name="sm100_peak_256x256_c2x1_ns_clc_sw8_id")
sm100_peak_256x128_c2x1_np_id = make_peak_gemm_entry((256, 128), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, is_persistent=False, name="sm100_peak_256x128_c2x1_np_id")
sm100_peak_256x128_c2x2_np_id = make_peak_gemm_entry((256, 128), (2, 2), use_clc=False, use_tma_store=True, swizzle_size=1, is_persistent=False, name="sm100_peak_256x128_c2x2_np_id")
sm100_peak_256x256_c2x1_np_id = make_peak_gemm_entry((256, 256), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, is_persistent=False, name="sm100_peak_256x256_c2x1_np_id")
sm100_qout_128x64_c1x1 = make_quant_out_entry((128, 64), (1, 1), mma_inst_tile_k=4, swizzle_size=1, name="sm100_qout_128x64_c1x1")
sm100_qout_128x128_c1x1 = make_quant_out_entry((128, 128), (1, 1), mma_inst_tile_k=4, swizzle_size=1, name="sm100_qout_128x128_c1x1")
sm100_qout_128x192_c1x1 = make_quant_out_entry((128, 192), (1, 1), mma_inst_tile_k=4, swizzle_size=1, name="sm100_qout_128x192_c1x1")
sm100_qout_256x128_c2x1 = make_quant_out_entry((256, 128), (2, 1), mma_inst_tile_k=4, swizzle_size=1, name="sm100_qout_256x128_c2x1")

# MXFP4A8 Peak-MFU & Quantized-Out AOT Entries (FP8 act x FP4 weight via TMA U4_UNPACK_U8)
sm100_peak_128x64_c1x1_id_fp4 = make_peak_gemm_entry((128, 64), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, fp4_weights=True, name="sm100_peak_128x64_c1x1_id_fp4")
sm100_peak_128x64_c1x1_epi_fp4 = make_peak_gemm_entry((128, 64), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, fp4_weights=True, name="sm100_peak_128x64_c1x1_epi_fp4")
sm100_peak_128x128_c1x1_id_fp4 = make_peak_gemm_entry((128, 128), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, fp4_weights=True, name="sm100_peak_128x128_c1x1_id_fp4")
sm100_peak_128x128_c1x1_epi_fp4 = make_peak_gemm_entry((128, 128), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, fp4_weights=True, name="sm100_peak_128x128_c1x1_epi_fp4")
sm100_peak_128x192_c1x1_id_fp4 = make_peak_gemm_entry((128, 192), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, fp4_weights=True, name="sm100_peak_128x192_c1x1_id_fp4")
sm100_peak_128x192_c1x1_epi_fp4 = make_peak_gemm_entry((128, 192), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, fp4_weights=True, name="sm100_peak_128x192_c1x1_epi_fp4")
sm100_peak_128x256_c1x1_id_fp4 = make_peak_gemm_entry((128, 256), (1, 1), use_clc=False, use_tma_store=True, swizzle_size=1, fp4_weights=True, name="sm100_peak_128x256_c1x1_id_fp4")
sm100_peak_256x128_c2x1_st_id_fp4 = make_peak_gemm_entry((256, 128), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, fp4_weights=True, name="sm100_peak_256x128_c2x1_st_id_fp4")
sm100_peak_256x128_c2x1_st_epi_fp4 = make_peak_gemm_entry((256, 128), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, fp4_weights=True, name="sm100_peak_256x128_c2x1_st_epi_fp4")
sm100_peak_256x192_c2x1_id_fp4 = make_peak_gemm_entry((256, 192), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, fp4_weights=True, name="sm100_peak_256x192_c2x1_id_fp4")
sm100_peak_256x192_c2x1_epi_fp4 = make_peak_gemm_entry((256, 192), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=1, with_epilogue=True, fp4_weights=True, name="sm100_peak_256x192_c2x1_epi_fp4")
sm100_peak_256x256_c2x1_clc_sw4_id_fp4 = make_peak_gemm_entry((256, 256), (2, 1), use_clc=True, use_tma_store=True, swizzle_size=4, fp4_weights=True, name="sm100_peak_256x256_c2x1_clc_sw4_id_fp4")
sm100_peak_256x256_c2x1_clc_sw4_epi_fp4 = make_peak_gemm_entry((256, 256), (2, 1), use_clc=True, use_tma_store=True, swizzle_size=4, with_epilogue=True, fp4_weights=True, name="sm100_peak_256x256_c2x1_clc_sw4_epi_fp4")
sm100_peak_256x256_c2x1_st_sw8_id_fp4 = make_peak_gemm_entry((256, 256), (2, 1), use_clc=False, use_tma_store=True, swizzle_size=8, fp4_weights=True, name="sm100_peak_256x256_c2x1_st_sw8_id_fp4")
sm100_qout_128x64_c1x1_fp4 = make_quant_out_entry((128, 64), (1, 1), mma_inst_tile_k=4, swizzle_size=1, fp4_weights=True, name="sm100_qout_128x64_c1x1_fp4")
sm100_qout_128x128_c1x1_fp4 = make_quant_out_entry((128, 128), (1, 1), mma_inst_tile_k=4, swizzle_size=1, fp4_weights=True, name="sm100_qout_128x128_c1x1_fp4")
sm100_qout_256x128_c2x1_fp4 = make_quant_out_entry((256, 128), (2, 1), mma_inst_tile_k=4, swizzle_size=1, fp4_weights=True, name="sm100_qout_256x128_c2x1_fp4")
