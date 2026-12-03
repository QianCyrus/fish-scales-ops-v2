"""B0 PoC CuTe-DSL AOT kernel definitions for B300 (sm_100f / sm_103a).

Covers all 8 B0 PoC items from PLAN_B300 §10:
  - Sm100AotUnifiedSmallMGemm   (PoC 1, 2, 5, 8): fixed 4-CTA cluster DSMEM split-K (S in {4,2,1}),
                                sA union overlay, unpacked Int32 RouteParams, route_out, PDL.
  - Sm100AotPersistentGemm      (PoC 3, 4, 5, 8): 1-CTA/2-CTA persistent + 4-CTA TMA multicast
                                clusters (128x128 c(4,1)/(1,4), 256x128 c(2,1)/(4,1), 256x256 c(2,2)).
  - Sm100AotSplitKGemm          (PoC 4): vendored FlashInfer Split-K AOT export check.
  - Sm100AotQuantizedEpilogueGemm (PoC 6): linear_quantized (MXFP8 + SM100 atom scales) with
                                2-warpgroup exact CUDA-13 erf-GELU epilogue.
  - Sm100AotFusedFc1Fc2Prototype (PoC 7): single persistent tcgen05 kernel running compact-layout
                                grouped FC1 (SwiGLU + online MXFP8 requant) -> GPU-scope release/acquire
                                -> FC2 with zero pointer arrays.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float32, Int32, Int64, Uint16, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync

from kernels.common.quant_math import (
    e8m0_from_amax,
    fabs_f32,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32,
)
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100 import (
    Sm100BlockScaledPersistentDenseGemmKernel,
)
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_common import (
    _fso_add_rn,
    _fso_bias_term,
    _fso_clamp_index,
    _fso_gelu_erf,
    _fso_mul_rn,
)
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_splitk import (
    Sm100BlockScaledSplitKGemmKernel,
    _store_shared_remote_v4,
)


# ---------------------------------------------------------------------------
# Low-level PTX helpers for PoC 6 & PoC 7 (GPU-scope release/acquire & SiLU)
# ---------------------------------------------------------------------------
@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_release_gpu_s32(ptr: cute.Pointer, val: Int32, *, loc=None, ip=None) -> Int32:
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.i32(),
        [addr, Int32(val).ir_value(loc=loc, ip=ip)],
        "atom.release.gpu.global.add.s32 $0, [$1], $2;",
        "=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _ld_acquire_gpu_s32(ptr: cute.Pointer, *, loc=None, ip=None) -> Int32:
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.i32(),
        [addr],
        "ld.acquire.gpu.global.s32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None) -> None:
    """PTX ISA §9.7.12: order prior generic-proxy global stores before async-proxy (TMA) loads."""
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.global;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_release_gpu_s32(ptr: cute.Pointer, val: Int32, *, loc=None, ip=None) -> None:
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [addr, Int32(val).ir_value(loc=loc, ip=ip)],
        "st.release.gpu.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _silu_f32_exact(g: Float32, *, loc=None, ip=None) -> Float32:
    """FP32 SiLU matching 0.3.0 fused SwiGLU store: g / (1 + exp(-g)) via ex2.approx.ftz."""
    res = llvm.inline_asm(
        T.f32(),
        [Float32(g).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .f32 neg_g, scaled, e, denom, inv;\n"
        "  neg.f32 neg_g, $1;\n"
        "  mul.rn.f32 scaled, neg_g, 0f3FB8AA3B;\n"  # log2(e)
        "  ex2.approx.ftz.f32 e, scaled;\n"
        "  add.rn.f32 denom, e, 0f3F800000;\n"
        "  rcp.rn.f32 inv, denom;\n"
        "  mul.rn.f32 $0, $1, inv;\n"
        "}",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@cute.jit
def _sm100_atom_word_index(m: Int32, kp: Int32, num_kp: Int32) -> Int64:
    r = m & Int32(127)
    return (
        (Int64(m >> Int32(7)) * Int64(num_kp) + Int64(kp)) * Int64(128)
        + Int64((r & Int32(31)) * Int32(4) + (r >> Int32(5)))
    )


# ---------------------------------------------------------------------------
# PoC 1, 2, 5, 8: Parameterized Unified 4-CTA Cluster-DSMEM Dense Kernel (AOT)
# ---------------------------------------------------------------------------
class Sm100AotUnifiedSmallMGemm(Sm100BlockScaledSplitKGemmKernel):
    """Unified 1-CTA cluster=(1,1,4) SM100 MXFP8 GEMM with parameterized in-kernel routing."""

    def __init__(
        self,
        mma_tiler_mn: Tuple[int, int] = (128, 64),
        enable_pdl: bool = True,
        fso_epilogue: Optional[Tuple[bool, int, bool]] = None,
        fso_wf_cap: int = 3,
        fso_early_pdl: bool = True,
    ):
        super().__init__(
            sf_vec_size=32,
            mma_tiler_mn=mma_tiler_mn,
            split_k_slices=4,
            enable_pdl=enable_pdl,
            fso_epilogue=fso_epilogue,
            fso_weights_first=True,
            fso_wf_cap=fso_wf_cap,
        )
        self.fso_early_pdl = bool(fso_early_pdl)

    def _setup_attributes(self):
        mma_inst_bits_k = self.MMA_INST_BITS_K
        self.mma_inst_shape_mnk = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_bits_k // self.a_dtype.width,
        )
        self.mma_inst_shape_mnk_sfb = (
            self.mma_inst_shape_mnk[0],
            cute.round_up(self.mma_inst_shape_mnk[1], 128),
            self.mma_inst_shape_mnk[2],
        )
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, cute.nvgpu.tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
        mma_inst_tile_k = self.MMA_INST_TILE_K
        self.mma_tiler = (
            self.mma_inst_shape_mnk[0],
            self.mma_inst_shape_mnk[1],
            self.mma_inst_shape_mnk[2] * mma_inst_tile_k,
        )
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mnk_sfb[0],
            self.mma_inst_shape_mnk_sfb[1],
            self.mma_inst_shape_mnk_sfb[2] * mma_inst_tile_k,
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
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma.thr_id.shape,),
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma_sfb.thr_id.shape,),
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.num_mcast_ctas_sfb = cute.size(self.cluster_layout_sfb_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.is_sfb_mcast = self.num_mcast_ctas_sfb > 1

        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, False, self.c_layout, self.c_dtype,
        )
        self.epi_tile_n = cute.size(self.epi_tile[1])
        self.num_epilogue_subtiles = (
            self.cta_tile_shape_mnk[0] * self.cta_tile_shape_mnk[1]
            // (cute.size(self.epi_tile[0]) * cute.size(self.epi_tile[1]))
        )
        self.num_epilogue_threads = 32 * len(self.epilog_warp_id)
        self.reduce_values_per_thread = (
            cute.size(self.epi_tile[0]) * cute.size(self.epi_tile[1])
        ) // self.num_epilogue_threads
        epi_tile_elements = cute.size(self.epi_tile[0]) * cute.size(self.epi_tile[1])
        self.num_mailbox_slots = (
            self.num_epilogue_subtiles + self.split_k_slices - 1
        ) // self.split_k_slices
        self.reduce_mailbox_elements = (
            (self.split_k_slices - 1) * self.num_mailbox_slots * epi_tile_elements
        )
        # Overlay reduce_mailbox onto sA (zero extra SMEM bytes!)
        self.reduce_smem_bytes = self.num_epilogue_subtiles * 8

        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = self._compute_stages(
            tiled_mma, self.mma_tiler, self.a_dtype, self.a_major_mode,
            self.b_dtype, self.b_major_mode, self.epi_tile, self.c_dtype,
            self.c_layout, self.sf_dtype, self.sf_vec_size, self.smem_capacity,
            self.occupancy, 1024 + self.reduce_smem_bytes,
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage,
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
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage,
        )
        assert cute.cosize(self.a_smem_layout_staged.outer) >= self.reduce_mailbox_elements * 4
        self.overlapping_accum = self.num_acc_stage == 1
        if self.overlapping_accum:
            raise ValueError("Unified cluster kernel needs 2 TMEM acc stages")
        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn) * mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[1] * self.num_acc_stage

    @cute.jit
    def _tile_coords(self, tile_id: Int32, num_m_tiles: Int32, num_n_tiles: Int32, use_n_inner: cutlass.Boolean):
        n_idx = (tile_id % num_n_tiles) if use_n_inner else (tile_id // num_m_tiles)
        m_idx = (tile_id // num_n_tiles) if use_n_inner else (tile_id % num_m_tiles)
        return m_idx, n_idx

    @cute.jit
    def aot_entry(
        self,
        mA: cute.Tensor,          # [N, K] fp8_e4m3fn (swap-AB)
        mB: cute.Tensor,          # [M, K] fp8_e4m3fn
        mC: cute.Tensor,          # [M, N] bf16
        mSFA_u8: cute.Tensor,     # 1-D uint8 (recast to Float8E8M0FNU)
        mSFB_u8: cute.Tensor,     # 1-D uint8
        mAlpha: cute.Tensor,      # [1] fp32
        mBias: cute.Tensor,       # [N] bf16 (or dummy [1])
        mRes: cute.Tensor,        # [M, N] bf16 (or dummy [1, 1])
        mRoute: cute.Tensor,      # 1-D int32 [4] or [0]
        sf_m: Int64,
        sf_n: Int64,
        sf_k: Int64,
        # Parameterized RouteParams (unpacked Int32 scalars from tuned/sm100.json)
        s4_min_k_blocks: Int32,
        s2_min_k_blocks: Int32,
        wf_min_k_blocks: Int32,
        wf_max_stages: Int32,
        raster_n_thresh: Int32,
        batch_invariant: Int32,
        force_s: Int32,
        num_clusters: Int32,
        stream,
    ):
        m = cute.size(mA, mode=[0])
        k = cute.size(mA, mode=[1])
        n = cute.size(mB, mode=[0])
        l = 1

        a_tensor = cute.make_tensor(mA.iterator, layout=cute.make_ordered_layout((m, k, l), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(mB.iterator, layout=cute.make_ordered_layout((n, k, l), order=(1, 0, 2)))
        c_tensor = cute.make_tensor(mC.iterator, layout=cute.make_ordered_layout((m, n, l), order=(0, 1, 2)))

        a_sf_ptr = cute.recast_ptr(mSFA_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        b_sf_ptr = cute.recast_ptr(mSFB_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        sfa_tensor = cute.make_tensor(
            a_sf_ptr, layout=cute.make_ordered_layout((32, 4, sf_m, 4, sf_k, l), order=(2, 1, 4, 0, 3, 5))
        )
        sfb_tensor = cute.make_tensor(
            b_sf_ptr, layout=cute.make_ordered_layout((32, 4, sf_n, 4, sf_k, l), order=(2, 1, 4, 0, 3, 5))
        )

        bias_tensor = None
        if cutlass.const_expr(self.fso_epi_bias):
            bias_tensor = cute.make_tensor(mBias.iterator, layout=cute.make_layout((m, n, l), stride=(1, 0, 0)))
        res_tensor = None
        if cutlass.const_expr(self.fso_epi_res):
            res_tensor = cute.make_tensor(mRes.iterator, layout=cute.make_ordered_layout((m, n, l), order=(0, 1, 2)))

        (
            tiled_mma, tiled_mma_sfb,
            tma_atom_a, tma_tensor_a,
            tma_atom_b, tma_tensor_b,
            tma_atom_sfa, tma_tensor_sfa,
            tma_atom_sfb, tma_tensor_sfb,
            tma_atom_c, tma_tensor_c,
        ) = self._prepare_tma(a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor)

        grid = (num_clusters, 1, 4)
        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            reduce_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_epilogue_subtiles]
            sC: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, cute.cosize(self.c_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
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

        self.kernel_unified(
            tiled_mma, tiled_mma_sfb,
            tma_atom_a, tma_tensor_a,
            tma_atom_b, tma_tensor_b,
            tma_atom_sfa, tma_tensor_sfa,
            tma_atom_sfb, tma_tensor_sfb,
            tma_atom_c, tma_tensor_c,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            mAlpha,
            bias_tensor,
            res_tensor,
            mRoute,
            s4_min_k_blocks,
            s2_min_k_blocks,
            wf_min_k_blocks,
            wf_max_stages,
            raster_n_thresh,
            batch_invariant,
            force_s,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel_unified(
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
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        alpha: cute.Tensor,
        fso_bias: Optional[cute.Tensor],
        fso_res: Optional[cute.Tensor],
        mRoute: cute.Tensor,
        s4_min_k_blocks: Int32,
        s2_min_k_blocks: Int32,
        wf_min_k_blocks: Int32,
        wf_max_stages: Int32,
        raster_n_thresh: Int32,
        batch_invariant: Int32,
        force_s: Int32,
    ):
        alpha_value = alpha[0].to(Float32)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        tidx, _, _ = cute.arch.thread_idx()

        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
        k_block_cnt = Int32(cute.size(gA_mkl, mode=[3]))
        num_m_tiles = Int32(cute.size(gC_mnl, mode=[2]))
        num_n_tiles = Int32(cute.size(gC_mnl, mode=[3]))
        base_tiles = num_m_tiles * num_n_tiles
        num_clusters = Int32(cute.arch.grid_dim()[0])
        cluster_id = Int32(bidx)
        rank = Int32(cta_rank_in_cluster)

        # Parameterized in-kernel routing (precedence: batch_invariant > force_s > thresholds)
        split_k = Int32(1)
        if batch_invariant == Int32(0):
            if force_s == Int32(4) or force_s == Int32(2) or force_s == Int32(1):
                split_k = force_s
                if split_k == Int32(4) and (base_tiles > num_clusters or k_block_cnt < Int32(4)):
                    split_k = Int32(1)
                elif split_k == Int32(2) and (base_tiles > num_clusters * Int32(2) or k_block_cnt < Int32(2)):
                    split_k = Int32(1)
            else:
                if base_tiles <= num_clusters and k_block_cnt >= s4_min_k_blocks:
                    split_k = Int32(4)
                elif base_tiles <= num_clusters * Int32(2) and k_block_cnt >= s2_min_k_blocks:
                    split_k = Int32(2)

        groups_per_cluster = Int32(4) // split_k
        group_in_cluster = rank // split_k
        sub_rank = rank % split_k
        group_base_rank = group_in_cluster * split_k
        total_groups = num_clusters * groups_per_cluster
        my_group_id = cluster_id * groups_per_cluster + group_in_cluster

        k_base = k_block_cnt // split_k
        k_rem = k_block_cnt % split_k
        k_start = sub_rank * k_base + (sub_rank if sub_rank < k_rem else k_rem)
        k_cnt = k_base + (Int32(1) if sub_rank < k_rem else Int32(0))

        is_active_cta = my_group_id < base_tiles
        use_n_inner = num_n_tiles >= raster_n_thresh

        wf_cap = Int32(self._fso_wf_stages())
        wf_lim = wf_max_stages if wf_max_stages < wf_cap else wf_cap
        if wf_lim < Int32(0):
            wf_lim = Int32(0)
        fso_pre = Int32(0)
        if k_cnt >= wf_min_k_blocks and wf_lim > Int32(0):
            lim = k_cnt - Int32(1)
            fso_pre = lim if lim < wf_lim else wf_lim

        if cluster_id == Int32(0) and rank == Int32(0) and tidx == Int32(0):
            if mRoute.shape[0] >= Int32(4):
                mRoute[0] = split_k
                mRoute[1] = Int32(1) if use_n_inner else Int32(0)
                mRoute[2] = fso_pre
                mRoute[3] = base_tiles

        if warp_idx == self.tma_warp_id and is_active_cta:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)

        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank_in_cluster)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        reduce_full_mbar_ptr = storage.reduce_full_mbar_ptr.data_ptr()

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

        if warp_idx == self.tma_warp_id and split_k > Int32(1):
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.num_epilogue_subtiles):
                    cute.arch.mbarrier_init(reduce_full_mbar_ptr + i, 1)
        cute.arch.mbarrier_init_fence()
        if split_k > Int32(1):
            cute.arch.cluster_arrive_relaxed(aligned=True)
            cute.arch.cluster_wait()
        else:
            cute.arch.barrier(barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta)

        sC = storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        reduce_mailbox = cute.make_tensor(
            cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
            cute.make_layout(self.reduce_mailbox_elements),
        )

        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
            sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gSFA_mkl = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFB_nkl = cute.local_tile(mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))

        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)
        fso_tCcC = self._fso_epi_partition_mma(thr_mma, mC_mnl) if cutlass.const_expr(self.fso_epi) else None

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

        if not is_active_cta:
            griddepcontrol_wait()
            if split_k > Int32(1):
                cute.arch.cluster_arrive_relaxed(aligned=True)
                cute.arch.cluster_wait()
            griddepcontrol_launch_dependents()
            if split_k > Int32(1):
                cute.arch.cluster_arrive_relaxed(aligned=True)
                cute.arch.cluster_wait()
        else:
            if warp_idx != self.tma_warp_id:
                griddepcontrol_wait()

            if warp_idx == self.tma_warp_id:
                ab_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_ab_stage
                )
                tile_id = my_group_id
                m_idx, n_idx = self._tile_coords(tile_id, num_m_tiles, num_n_tiles, use_n_inner)
                sfb_n_idx = n_idx // Int32(2) if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64) else n_idx

                fso_tAgA = tAgA[(None, m_idx, None, Int32(0))]
                fso_tBgB = tBgB[(None, n_idx, None, Int32(0))]
                fso_tAgSFA = tAgSFA[(None, m_idx, None, Int32(0))]
                fso_tBgSFB = tBgSFB[(None, sfb_n_idx, None, Int32(0))]

                ab_producer_state.reset_count()
                fso_act_state = ab_producer_state.clone()
                fso_peek = cutlass.Boolean(1)
                if ab_producer_state.count < fso_pre:
                    fso_peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                for _fso_k in cutlass.range(0, fso_pre, 1, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state, fso_peek)
                    kb = k_start + ab_producer_state.count
                    cute.copy(
                        tma_atom_a, fso_tAgA[(None, kb)], tAsA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sfa, fso_tAgSFA[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfa_full_mcast_mask,
                    )
                    ab_producer_state.advance()
                    fso_peek = cutlass.Boolean(1)
                    if ab_producer_state.count < fso_pre:
                        fso_peek = ab_pipeline.producer_try_acquire(ab_producer_state)

                griddepcontrol_wait()

                for _fso_k in cutlass.range(0, fso_pre, 1, unroll=1):
                    kb = k_start + fso_act_state.count
                    cute.copy(
                        tma_atom_b, fso_tBgB[(None, kb)], tBsB[(None, fso_act_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(fso_act_state),
                        mcast_mask=b_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sfb, fso_tBgSFB[(None, kb)], tBsSFB[(None, fso_act_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(fso_act_state),
                        mcast_mask=sfb_full_mcast_mask,
                    )
                    fso_act_state.advance()

                fso_peek = cutlass.Boolean(1)
                if ab_producer_state.count < k_cnt:
                    fso_peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                for _k_rem in cutlass.range(fso_pre, k_cnt, 1, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state, fso_peek)
                    kb = k_start + ab_producer_state.count
                    cute.copy(
                        tma_atom_a, fso_tAgA[(None, kb)], tAsA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b, fso_tBgB[(None, kb)], tBsB[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=b_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sfa, fso_tAgSFA[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfa_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sfb, fso_tBgSFB[(None, kb)], tBsSFB[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfb_full_mcast_mask,
                    )
                    ab_producer_state.advance()
                    fso_peek = cutlass.Boolean(1)
                    if ab_producer_state.count < k_cnt:
                        fso_peek = ab_pipeline.producer_try_acquire(ab_producer_state)

                tile_id = tile_id + total_groups
                while tile_id < base_tiles:
                    m_idx, n_idx = self._tile_coords(tile_id, num_m_tiles, num_n_tiles, use_n_inner)
                    sfb_n_idx = n_idx // Int32(2) if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64) else n_idx
                    tAgA_s = tAgA[(None, m_idx, None, Int32(0))]
                    tBgB_s = tBgB[(None, n_idx, None, Int32(0))]
                    tAgSFA_s = tAgSFA[(None, m_idx, None, Int32(0))]
                    tBgSFB_s = tBgSFB[(None, sfb_n_idx, None, Int32(0))]
                    ab_producer_state.reset_count()
                    peek_ab = cutlass.Boolean(1)
                    if ab_producer_state.count < k_cnt:
                        peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)
                    for _kb in cutlass.range(0, k_cnt, 1, unroll=1):
                        ab_pipeline.producer_acquire(ab_producer_state, peek_ab)
                        kb = k_start + ab_producer_state.count
                        cute.copy(
                            tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                            mcast_mask=a_full_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                            mcast_mask=b_full_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                            mcast_mask=sfa_full_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                            mcast_mask=sfb_full_mcast_mask,
                        )
                        ab_producer_state.advance()
                        peek_ab = cutlass.Boolean(1)
                        if ab_producer_state.count < k_cnt:
                            peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)
                    tile_id = tile_id + total_groups
                ab_pipeline.producer_tail(ab_producer_state)
                if split_k > Int32(1):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                    cute.arch.cluster_wait()
                griddepcontrol_launch_dependents()
                if split_k > Int32(1):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                    cute.arch.cluster_wait()

            if warp_idx == self.mma_warp_id:
                cute.arch.barrier(barrier_id=self.tmem_ptr_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
                acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                    self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf,
                )
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
                sfa_tmem_ptr = cute.recast_ptr(
                    acc_tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.sf_dtype,
                )
                tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma, self.mma_tiler, self.sf_vec_size,
                    cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
                )
                tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
                sfb_tmem_ptr = cute.recast_ptr(
                    acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                    dtype=self.sf_dtype,
                )
                tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma, self.mma_tiler, self.sf_vec_size,
                    cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
                )
                tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
                tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
                tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

                ab_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_ab_stage
                )
                acc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_acc_stage
                )
                tile_id = my_group_id
                while tile_id < base_tiles:
                    _, n_idx = self._tile_coords(tile_id, num_m_tiles, num_n_tiles, use_n_inner)
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    tCtSFB_mma = tCtSFB
                    if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                        offset = (n_idx & Int32(1)) * Int32(2)
                        shifted_ptr = cute.recast_ptr(
                            acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + offset,
                            dtype=self.sf_dtype,
                        )
                        tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                    ab_consumer_state.reset_count()
                    peek_ab = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_cnt:
                        peek_ab = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    acc_pipeline.producer_acquire(acc_producer_state)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _k_tile in cutlass.range(0, k_cnt, 1, unroll=1):
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_ab)
                        cute.copy(
                            tiled_copy_s2t_sfa,
                            tCsSFA_s2t[(None, None, None, None, ab_consumer_state.index)],
                            tCtSFA_s2t,
                        )
                        cute.copy(
                            tiled_copy_s2t_sfb,
                            tCsSFB_s2t[(None, None, None, None, ab_consumer_state.index)],
                            tCtSFB_s2t,
                        )
                        num_kblocks = cute.size(tCrA, mode=[2])
                        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                            kblock_coord = (None, None, kblock_idx, ab_consumer_state.index)
                            sf_kblock_coord = (None, None, kblock_idx)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_kblock_coord].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_mma[sf_kblock_coord].iterator)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kblock_coord], tCrB[kblock_coord], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_consumer_state)
                        ab_consumer_state.advance()
                        peek_ab = cutlass.Boolean(1)
                        if ab_consumer_state.count < k_cnt:
                            peek_ab = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    tile_id = tile_id + total_groups
                # Barrier #2: all sA reads are done -> epilogue may now reuse sA as DSMEM mailbox!
                # MUST happen BEFORE acc_pipeline.producer_tail() (which waits for epilogue's consumer_release).
                if split_k > Int32(1):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                    cute.arch.cluster_wait()
                acc_pipeline.producer_tail(acc_producer_state)
                griddepcontrol_launch_dependents()
                if split_k > Int32(1):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                    cute.arch.cluster_wait()

            if warp_idx < self.mma_warp_id:
                if warp_idx == self.epilog_warp_id[0]:
                    cute.arch.alloc_tmem(self.num_tmem_alloc_cols, tmem_holding_buf, is_two_cta=False)
                cute.arch.barrier(barrier_id=self.tmem_ptr_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
                acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                    self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf,
                )
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
                epi_tidx = tidx
                tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                    epi_tidx, tCtAcc_base, tCgC, epi_tile, False
                )
                tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
                tiled_copy_r2s, tRS_rC, tRS_sC = self.epilog_smem_copy_and_partition(
                    tiled_copy_t2r, tTR_rC, epi_tidx, sC
                )
                tma_atom_c, bSG_sC, bSG_gC_partitioned = self.epilog_gmem_copy_and_partition(
                    epi_tidx, tma_atom_c, tCgC, epi_tile, sC
                )
                fso_epi = None
                if cutlass.const_expr(self.fso_epi):
                    fso_epi = self._fso_epi_setup(
                        tiled_copy_t2r, tiled_copy_r2s, epi_tidx, epi_tile, tTR_rAcc, mC_mnl, fso_tCcC
                    )
                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilog_warp_id))
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.num_c_stage, producer_group=c_producer_group,
                )
                epilog_threads = 32 * len(self.epilog_warp_id)
                id_op = lambda x: x

                if split_k == Int32(1):
                    tile_id = my_group_id
                    tiles_done = Int32(0)
                    while tile_id < base_tiles:
                        m_idx, n_idx = self._tile_coords(tile_id, num_m_tiles, num_n_tiles, use_n_inner)
                        mma_tile_coord = (m_idx, n_idx, Int32(0))
                        bSG_gC = cute.group_modes(bSG_gC_partitioned[(None, None, None, *mma_tile_coord)], 1, 3)
                        fso_tile = self._fso_epi_tile(fso_epi, mma_tile_coord) if cutlass.const_expr(self.fso_epi) else None
                        tTR_tAcc = cute.group_modes(
                            tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)], 3, 5
                        )
                        acc_pipeline.consumer_wait(acc_consumer_state)
                        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                        for subtile_idx in cutlass.range(subtile_cnt):
                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                            if cutlass.const_expr(self.fso_epi):
                                acc_vec = self._fso_epi_apply(
                                    fso_epi, fso_tile, subtile_idx, tTR_rAcc, alpha_value, id_op, fso_bias, fso_res
                                )
                            else:
                                acc_vec = (alpha_value * tiled_copy_r2s.retile(tTR_rAcc).load()).to(self.c_dtype)
                            tRS_rC.store(acc_vec)
                            c_buffer = (tiles_done * subtile_cnt + subtile_idx) % self.num_c_stage
                            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                            if warp_idx == self.epilog_warp_id[0]:
                                cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                                c_pipeline.producer_commit()
                                c_pipeline.producer_acquire()
                            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()
                        tiles_done = tiles_done + Int32(1)
                        tile_id = tile_id + total_groups
                else:
                    # Cluster-DSMEM Split-K reduction using sA union overlay
                    m_idx, n_idx = self._tile_coords(my_group_id, num_m_tiles, num_n_tiles, use_n_inner)
                    mma_tile_coord = (m_idx, n_idx, Int32(0))
                    bSG_gC = cute.group_modes(bSG_gC_partitioned[(None, None, None, *mma_tile_coord)], 1, 3)
                    fso_tile = self._fso_epi_tile(fso_epi, mma_tile_coord) if cutlass.const_expr(self.fso_epi) else None
                    tTR_tAcc = cute.group_modes(
                        tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)], 3, 5
                    )
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    # Wait for all CTAs in cluster to finish mainloop so sA is 100% dead
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                    cute.arch.cluster_wait()

                    peer_count = split_k - Int32(1)
                    values_per_thread = self.reduce_values_per_thread
                    values_per_peer = Int32(self.num_epilogue_threads * values_per_thread)
                    epi_subtile_bytes = values_per_peer * Int32(4)
                    c_store_idx = Int32(0)

                    for epi_phase in cutlass.range_constexpr(2):
                        for subtile_idx in cutlass.range_constexpr(self.num_epilogue_subtiles):
                            owner_sub = Int32(subtile_idx) % split_k
                            owner_cluster_rank = group_base_rank + owner_sub
                            owned_ordinal = Int32(subtile_idx) // split_k
                            subtile_mailbox_base = owned_ordinal * peer_count * values_per_peer
                            reduce_mbar_ptr = reduce_full_mbar_ptr + subtile_idx
                            is_owner = sub_rank == owner_sub
                            take_subtile = (sub_rank != owner_sub) if cutlass.const_expr(epi_phase == 0) else is_owner
                            if take_subtile:
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                                tRS_rAcc = tiled_copy_r2s.retile(tTR_rAcc)
                                if cutlass.const_expr(epi_phase == 0):
                                    peer_slot = sub_rank if sub_rank < owner_sub else (sub_rank - Int32(1))
                                    remote_peer_base = subtile_mailbox_base + peer_slot * values_per_peer
                                    for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                                        remote_off = (
                                            remote_peer_base
                                            + (value_idx // 4) * (self.num_epilogue_threads * 4)
                                            + epi_tidx * 4
                                        )
                                        _store_shared_remote_v4(
                                            tRS_rAcc[value_idx],
                                            tRS_rAcc[value_idx + 1],
                                            tRS_rAcc[value_idx + 2],
                                            tRS_rAcc[value_idx + 3],
                                            reduce_mailbox.iterator + remote_off,
                                            reduce_mbar_ptr,
                                            owner_cluster_rank,
                                        )
                                else:
                                    if warp_idx == self.epilog_warp_id[0]:
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive_and_expect_tx(
                                                reduce_mbar_ptr, peer_count * epi_subtile_bytes
                                            )
                                    cute.arch.mbarrier_wait(reduce_mbar_ptr, phase=0)
                                    for peer_slot in cutlass.range_constexpr(3):
                                        if Int32(peer_slot) < peer_count:
                                            peer_base = subtile_mailbox_base + Int32(peer_slot) * values_per_peer
                                            for value_idx in cutlass.range_constexpr(values_per_thread):
                                                mailbox_idx = (
                                                    peer_base
                                                    + (value_idx // 4) * (self.num_epilogue_threads * 4)
                                                    + epi_tidx * 4
                                                    + (value_idx % 4)
                                                )
                                                tRS_rAcc[value_idx] = tRS_rAcc[value_idx] + reduce_mailbox[mailbox_idx]
                                    if cutlass.const_expr(self.fso_epi):
                                        acc_vec = self._fso_epi_apply(
                                            fso_epi, fso_tile, subtile_idx, tTR_rAcc, alpha_value, id_op, fso_bias, fso_res
                                        )
                                    else:
                                        acc_vec = (alpha_value * tRS_rAcc.load()).to(self.c_dtype)
                                    tRS_rC.store(acc_vec)
                                    c_buffer = c_store_idx % self.num_c_stage
                                    cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                                    if warp_idx == self.epilog_warp_id[0]:
                                        cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                                        c_pipeline.producer_commit()
                                        c_pipeline.producer_acquire()
                                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                                    c_store_idx = c_store_idx + Int32(1)
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

                if cutlass.const_expr(self.fso_early_pdl):
                    griddepcontrol_launch_dependents()
                if warp_idx == self.epilog_warp_id[0]:
                    cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
                cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                if warp_idx == self.epilog_warp_id[0]:
                    cute.arch.dealloc_tmem(acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=False)
                c_pipeline.producer_tail()
                if cutlass.const_expr(not self.fso_early_pdl):
                    griddepcontrol_launch_dependents()
                if split_k > Int32(1):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                    cute.arch.cluster_wait()


# ---------------------------------------------------------------------------
# PoC 3, 4, 5, 8: Persistent 1-CTA / 2-CTA + 4-CTA Multicast Cluster AOT Wrapper
# ---------------------------------------------------------------------------
class Sm100AotPersistentGemm(Sm100BlockScaledPersistentDenseGemmKernel):
    """AOT-exportable wrapper over Sm100BlockScaledPersistentDenseGemmKernel (supports 4-CTA multicast)."""

    def __init__(
        self,
        mma_tiler_mn: Tuple[int, int] = (128, 128),
        cluster_shape_mn: Tuple[int, int] = (4, 1),
        swap_ab: bool = True,
        max_active_clusters: int = 33,
        swizzle_size: int = 1,
        force_stages: Optional[int] = None,
        enable_pdl: bool = True,
        fso_epilogue: Optional[Tuple[bool, int, bool]] = None,
        fso_weights_first: bool = False,
        fso_wf_cap: Optional[int] = None,
    ):
        super().__init__(
            sf_vec_size=32,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            use_prefetch=False,
            enable_pdl=enable_pdl,
            fso_epilogue=fso_epilogue,
            fso_weights_first=fso_weights_first,
            fso_wf_cap=fso_wf_cap,
        )
        self._aot_swap_ab = bool(swap_ab)
        self._aot_max_active_clusters = int(max_active_clusters)
        self._aot_swizzle_size = int(swizzle_size)
        self._aot_force_stages = force_stages

    def _setup_attributes(self):
        super()._setup_attributes()
        if self._aot_force_stages is not None and self._aot_force_stages != self.num_ab_stage:
            self.num_ab_stage = int(self._aot_force_stages)
            tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
                self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
            )
            self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage,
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

    @staticmethod
    def _compute_grid_swizzled(
        c: cute.Tensor,
        cta_tile_shape_mnk: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        max_active_clusters: cutlass.Constexpr,
        swizzle_size: cutlass.Constexpr,
    ):
        c_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, cluster_shape_mnl, swizzle_size=swizzle_size
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)
        return tile_sched_params, grid

    @cute.jit
    def aot_entry(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mSFA_u8: cute.Tensor,
        mSFB_u8: cute.Tensor,
        mAlpha: cute.Tensor,
        mBias: cute.Tensor,
        mRes: cute.Tensor,
        sf_m: Int64,
        sf_n: Int64,
        sf_k: Int64,
        stream,
    ):
        m = cute.size(mA, mode=[0])
        k = cute.size(mA, mode=[1])
        n = cute.size(mB, mode=[0])
        l = 1
        a_tensor = cute.make_tensor(mA.iterator, layout=cute.make_ordered_layout((m, k, l), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(mB.iterator, layout=cute.make_ordered_layout((n, k, l), order=(1, 0, 2)))
        c_order = (0, 1, 2) if cutlass.const_expr(self._aot_swap_ab) else (1, 0, 2)
        c_tensor = cute.make_tensor(mC.iterator, layout=cute.make_ordered_layout((m, n, l), order=c_order))

        a_sf_ptr = cute.recast_ptr(mSFA_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        b_sf_ptr = cute.recast_ptr(mSFB_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        sfa_tensor = cute.make_tensor(
            a_sf_ptr, layout=cute.make_ordered_layout((32, 4, sf_m, 4, sf_k, l), order=(2, 1, 4, 0, 3, 5))
        )
        sfb_tensor = cute.make_tensor(
            b_sf_ptr, layout=cute.make_ordered_layout((32, 4, sf_n, 4, sf_k, l), order=(2, 1, 4, 0, 3, 5))
        )

        bias_tensor = None
        if cutlass.const_expr(self.fso_epi_bias):
            b_stride = (1, 0, 0) if cutlass.const_expr(self._aot_swap_ab) else (0, 1, 0)
            bias_tensor = cute.make_tensor(mBias.iterator, layout=cute.make_layout((m, n, l), stride=b_stride))
        res_tensor = None
        if cutlass.const_expr(self.fso_epi_res):
            res_tensor = cute.make_tensor(mRes.iterator, layout=cute.make_ordered_layout((m, n, l), order=c_order))

        if cutlass.const_expr(self._aot_swizzle_size > 1):
            orig = self._compute_grid
            sw = self._aot_swizzle_size
            self._compute_grid = lambda c, ts, cs, mac: Sm100AotPersistentGemm._compute_grid_swizzled(c, ts, cs, mac, sw)
            self(
                a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor, mAlpha,
                self._aot_max_active_clusters, stream, lambda x: x, bias_tensor, res_tensor,
            )
            self._compute_grid = orig
        else:
            self(
                a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor, mAlpha,
                self._aot_max_active_clusters, stream, lambda x: x, bias_tensor, res_tensor,
            )


# ---------------------------------------------------------------------------
# PoC 4: Vendored FlashInfer Split-K direct AOT wrapper
# ---------------------------------------------------------------------------
class Sm100AotVendoredSplitK(Sm100BlockScaledSplitKGemmKernel):
    """Thin tensor-only AOT wrapper over unmodified vendored Sm100BlockScaledSplitKGemmKernel."""

    def __init__(self, mma_tiler_mn: Tuple[int, int] = (128, 16), split_k_slices: int = 4):
        super().__init__(
            sf_vec_size=32,
            mma_tiler_mn=mma_tiler_mn,
            split_k_slices=split_k_slices,
            enable_pdl=True,
            fso_epilogue=None,
            fso_weights_first=True,
            fso_wf_cap=2,
        )

    @cute.jit
    def aot_entry(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mSFA_u8: cute.Tensor,
        mSFB_u8: cute.Tensor,
        mAlpha: cute.Tensor,
        sf_m: Int64,
        sf_n: Int64,
        sf_k: Int64,
        stream,
    ):
        a_sf_ptr = cute.recast_ptr(mSFA_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        b_sf_ptr = cute.recast_ptr(mSFB_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        self.wrapper(
            mA, mB, mC, sf_m, sf_n, sf_k, 1, a_sf_ptr, b_sf_ptr, mAlpha, 37, stream, swap_ab=True
        )


# ---------------------------------------------------------------------------
# PoC 6: linear_quantized Epilogue with 2-Warpgroup Exact erf-GELU (AOT)
# ---------------------------------------------------------------------------
class Sm100AotQuantizedEpilogueGemm(Sm100BlockScaledPersistentDenseGemmKernel):
    """Non-swap-AB 128x128 MXFP8 GEMM writing quantized (fp8_e4m3fn + SM100 atom int32 scales)
    directly from TMEM registers using 2 epilogue warpgroups (8 epilogue warps = 256 threads).
    """

    def __init__(
        self,
        has_bias: bool = True,
        act_code: int = 1,
        two_wg: bool = True,
        enable_pdl: bool = True,
        max_active_clusters: int = 148,
    ):
        super().__init__(
            sf_vec_size=32,
            mma_tiler_mn=(128, 128),
            cluster_shape_mn=(1, 1),
            use_prefetch=False,
            enable_pdl=enable_pdl,
            fso_epilogue=None,
            fso_weights_first=False,
        )
        self.q_has_bias = bool(has_bias)
        self.q_act_code = int(act_code)
        self.q_two_wg = bool(two_wg)
        self._aot_max_active_clusters = int(max_active_clusters)
        if self.q_two_wg:
            self.epilog_warp_id = (0, 1, 2, 3, 4, 5, 6, 7)
            self.mma_warp_id = 8
            self.tma_warp_id = 9
        else:
            self.epilog_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 4
            self.tma_warp_id = 5
        self.threads_per_cta = 32 * (len(self.epilog_warp_id) + 2)

    def _setup_attributes(self):
        super()._setup_attributes()
        # Force epi_tile = (128, 32): each thread in a 128-thread warpgroup owns 1 full 32-element MXFP8 block!
        self.epi_tile = (128, 32)
        self.epi_tile_n = 32

    @cute.jit
    def aot_entry(
        self,
        mA: cute.Tensor,          # [M, K] fp8_e4m3fn
        mB: cute.Tensor,          # [N, K] fp8_e4m3fn
        mOut_u32: cute.Tensor,    # flat uint32 view of [M, N] fp8 (length M * N // 4)
        mOutScale: cute.Tensor,   # 1-D int32 SM100 atom scales [align(M,128)*(N//128)]
        mSFA_u8: cute.Tensor,     # 1-D uint8
        mSFB_u8: cute.Tensor,     # 1-D uint8
        mBias: cute.Tensor,       # [N] bf16 (or dummy [1])
        M: Int32,
        N: Int32,
        K: Int32,
        sf_m: Int64,
        sf_n: Int64,
        sf_k: Int64,
        stream,
    ):
        l = 1
        a_tensor = cute.make_tensor(mA.iterator, layout=cute.make_ordered_layout((M, K, l), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(mB.iterator, layout=cute.make_ordered_layout((N, K, l), order=(1, 0, 2)))
        # Dummy C tensor only for _prepare_tma / grid shapes (never written by TMA!)
        c_dummy = cute.make_tensor(
            cute.recast_ptr(mOut_u32.iterator, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((M, N, l), order=(1, 0, 2)),
        )
        a_sf_ptr = cute.recast_ptr(mSFA_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        b_sf_ptr = cute.recast_ptr(mSFB_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        sfa_tensor = cute.make_tensor(
            a_sf_ptr, layout=cute.make_ordered_layout((32, 4, sf_m, 4, sf_k, l), order=(2, 1, 4, 0, 3, 5))
        )
        sfb_tensor = cute.make_tensor(
            b_sf_ptr, layout=cute.make_ordered_layout((32, 4, sf_n, 4, sf_k, l), order=(2, 1, 4, 0, 3, 5))
        )

        (
            tiled_mma, tiled_mma_sfb,
            tma_atom_a, tma_tensor_a,
            tma_atom_b, tma_tensor_b,
            tma_atom_sfa, tma_tensor_sfa,
            tma_atom_sfb, tma_tensor_sfb,
            _tma_atom_c, tma_tensor_c,
        ) = self._prepare_tma(a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_dummy)

        tile_sched_params, grid = self._compute_grid(
            c_dummy, self.cta_tile_shape_mnk, self.cluster_shape_mn, self._aot_max_active_clusters
        )
        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            # 128 rows x 4 UE8M0 bytes packed across the 2 warpgroups (512 bytes)
            sf_bytes: cute.struct.MemRange[Uint32, 512]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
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

        self.kernel_quant_epi(
            tiled_mma, tiled_mma_sfb,
            tma_atom_a, tma_tensor_a,
            tma_atom_b, tma_tensor_b,
            tma_atom_sfa, tma_tensor_sfa,
            tma_atom_sfb, tma_tensor_sfb,
            tma_tensor_c,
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
            M,
            N,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel_quant_epi(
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
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        griddepcontrol_wait()

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        sf_bytes = storage.sf_bytes.get_tensor(cute.make_layout((128, 4)))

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
        cute.arch.barrier(barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gSFA_mkl = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFB_nkl = cute.local_tile(mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
        k_block_cnt = cute.size(gA_mkl, mode=[3])

        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3)
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3)
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        if warp_idx == self.tma_warp_id:
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            while work_tile.is_valid_tile:
                tc = work_tile.tile_idx
                tAgA_s = tAgA[(None, tc[0], None, tc[2])]
                tBgB_s = tBgB[(None, tc[1], None, tc[2])]
                tAgSFA_s = tAgSFA[(None, tc[0], None, tc[2])]
                tBgSFB_s = tBgSFB[(None, tc[1], None, tc[2])]
                ab_producer_state.reset_count()
                peek = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < k_block_cnt else cutlass.Boolean(1)
                for _kb in cutlass.range(0, k_block_cnt, 1, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state, peek)
                    cute.copy(tma_atom_a, tAgA_s[(None, ab_producer_state.count)], tAsA[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                    cute.copy(tma_atom_b, tBgB_s[(None, ab_producer_state.count)], tBsB[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                    cute.copy(tma_atom_sfa, tAgSFA_s[(None, ab_producer_state.count)], tAsSFA[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                    cute.copy(tma_atom_sfb, tBgSFB_s[(None, ab_producer_state.count)], tBsSFB[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                    ab_producer_state.advance()
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < k_block_cnt else cutlass.Boolean(1)
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            ab_pipeline.producer_tail(ab_producer_state)

        if warp_idx == self.mma_warp_id:
            cute.arch.barrier(barrier_id=self.tmem_ptr_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf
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
            tCtSFB = cute.make_tensor(
                sfb_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))
                ),
            )
            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            while work_tile.is_valid_tile:
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                ab_consumer_state.reset_count()
                peek = ab_pipeline.consumer_try_wait(ab_consumer_state) if ab_consumer_state.count < k_block_cnt else cutlass.Boolean(1)
                acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for _kb in cutlass.range(0, k_block_cnt, 1, unroll=1):
                    ab_pipeline.consumer_wait(ab_consumer_state, peek)
                    cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[(None, None, None, None, ab_consumer_state.index)], tCtSFA_s2t)
                    cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[(None, None, None, None, ab_consumer_state.index)], tCtSFB_s2t)
                    for kblock_idx in cutlass.range(cute.size(tCrA, mode=[2]), unroll_full=True):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kblock_idx)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kblock_idx)].iterator)
                        cute.gemm(
                            tiled_mma, tCtAcc,
                            tCrA[(None, None, kblock_idx, ab_consumer_state.index)],
                            tCrB[(None, None, kblock_idx, ab_consumer_state.index)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab_pipeline.consumer_release(ab_consumer_state)
                    ab_consumer_state.advance()
                    peek = ab_pipeline.consumer_try_wait(ab_consumer_state) if ab_consumer_state.count < k_block_cnt else cutlass.Boolean(1)
                acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            acc_pipeline.producer_tail(acc_producer_state)

        if warp_idx < self.mma_warp_id:
            epilog_threads = 32 * len(self.epilog_warp_id)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(self.num_tmem_alloc_cols, tmem_holding_buf, is_two_cta=False)
            cute.arch.barrier(barrier_id=self.tmem_ptr_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            wg_id = Int32(tidx) >> Int32(7)  # 0 or 1
            wg_tidx = Int32(tidx) & Int32(127)
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                wg_tidx, tCtAcc_base, tCgC, epi_tile, False
            )
            tTR_rVals = cute.make_rmem_tensor(tTR_rAcc.shape, Float32)

            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            num_kp = N >> Int32(7)
            row_u32_stride = N >> Int32(2)

            while work_tile.is_valid_tile:
                tc = work_tile.tile_idx
                tile_m = Int32(tc[0])
                tile_n = Int32(tc[1])
                m_row = tile_m * Int32(128) + wg_tidx
                col_base = tile_n * Int32(128)

                tTR_tAcc = cute.group_modes(
                    tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)], 3, 5
                )
                acc_pipeline.consumer_wait(acc_consumer_state)

                # With 2 WGs: WG 0 handles subtiles (0, 1); WG 1 handles subtiles (2, 3).
                # With 1 WG:  WG 0 handles subtiles (0, 1, 2, 3).
                if cutlass.const_expr(self.q_two_wg):
                    sub_start = wg_id * Int32(2)
                    for s_off in cutlass.range_constexpr(2):
                        sub = sub_start + Int32(s_off)
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                        # Compute bias + gelu_erf + amax over all 32 elements of this row
                        amax = Float32(1e-10)
                        c0 = col_base + sub * Int32(32)
                        for j in cutlass.range_constexpr(32):
                            v = tTR_rAcc[j]
                            if cutlass.const_expr(self.q_has_bias):
                                b = mBias[c0 + Int32(j)].to(Float32)
                                v = _fso_add_rn(v, _fso_bias_term(b))
                            if cutlass.const_expr(self.q_act_code == 1):
                                v = _fso_gelu_erf(v)
                            # 0.3.0 linear_quantized contract: bias + activation -> RN_bf16 -> MXFP8 quantize
                            v = v.to(cutlass.BFloat16).to(Float32)
                            tTR_rVals[j] = v
                            amax = fmax_f32(amax, fabs_f32(v))
                        qscale, b_u32, _ = e8m0_from_amax(amax, Int32(1))
                        if m_row < M:
                            sf_bytes[(wg_tidx, sub)] = b_u32
                            out_base = m_row * row_u32_stride + (c0 >> Int32(2))
                            for g4 in cutlass.range_constexpr(8):
                                i0 = g4 * 4
                                w4 = fp8x4_from_floats(
                                    mul_rn_f32(tTR_rVals[i0], qscale),
                                    mul_rn_f32(tTR_rVals[i0 + 1], qscale),
                                    mul_rn_f32(tTR_rVals[i0 + 2], qscale),
                                    mul_rn_f32(tTR_rVals[i0 + 3], qscale),
                                )
                                mOut_u32[out_base + Int32(g4)] = w4
                        else:
                            sf_bytes[(wg_tidx, sub)] = Uint32(0)
                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                    if wg_id == Int32(0):
                        b0 = sf_bytes[(wg_tidx, Int32(0))]
                        b1 = sf_bytes[(wg_tidx, Int32(1))]
                        b2 = sf_bytes[(wg_tidx, Int32(2))]
                        b3 = sf_bytes[(wg_tidx, Int32(3))]
                        word = Int32(b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24)))
                        mOutScale[_sm100_atom_word_index(m_row, tile_n, num_kp)] = word
                else:
                    b0 = Uint32(0)
                    b1 = Uint32(0)
                    b2 = Uint32(0)
                    b3 = Uint32(0)
                    for sub in cutlass.range_constexpr(4):
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                        amax = Float32(1e-10)
                        c0 = col_base + Int32(sub * 32)
                        for j in cutlass.range_constexpr(32):
                            v = tTR_rAcc[j]
                            if cutlass.const_expr(self.q_has_bias):
                                b = mBias[c0 + Int32(j)].to(Float32)
                                v = _fso_add_rn(v, _fso_bias_term(b))
                            if cutlass.const_expr(self.q_act_code == 1):
                                v = _fso_gelu_erf(v)
                            # 0.3.0 linear_quantized contract: bias + activation -> RN_bf16 -> MXFP8 quantize
                            v = v.to(cutlass.BFloat16).to(Float32)
                            tTR_rVals[j] = v
                            amax = fmax_f32(amax, fabs_f32(v))
                        qscale, b_u32, _ = e8m0_from_amax(amax, Int32(1))
                        if m_row < M:
                            out_base = m_row * row_u32_stride + (c0 >> Int32(2))
                            for g4 in cutlass.range_constexpr(8):
                                i0 = g4 * 4
                                mOut_u32[out_base + Int32(g4)] = fp8x4_from_floats(
                                    mul_rn_f32(tTR_rVals[i0], qscale),
                                    mul_rn_f32(tTR_rVals[i0 + 1], qscale),
                                    mul_rn_f32(tTR_rVals[i0 + 2], qscale),
                                    mul_rn_f32(tTR_rVals[i0 + 3], qscale),
                                )
                        else:
                            b_u32 = Uint32(0)
                        if cutlass.const_expr(sub == 0):
                            b0 = b_u32
                        elif cutlass.const_expr(sub == 1):
                            b1 = b_u32
                        elif cutlass.const_expr(sub == 2):
                            b2 = b_u32
                        else:
                            b3 = b_u32
                    word = Int32(b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24)))
                    mOutScale[_sm100_atom_word_index(m_row, tile_n, num_kp)] = word

                cute.arch.fence_view_async_tmem_load()
                cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.dealloc_tmem(acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=False)

        griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# PoC 7: Single Persistent Fused FC1 + FC2 Grouped MXFP8 Prototype (Compact)
# ---------------------------------------------------------------------------
class Sm100AotFusedFc1Fc2Prototype(Sm100BlockScaledPersistentDenseGemmKernel):
    """Single persistent 128x128 tcgen05 MXFP8 kernel running:
      Phase A (FC1): compact activation a[blk0[e]*128:, H] x w13[e, 2*I, H] (interleaved)
                     -> FP32 SwiGLU + online 1x32 MXFP8 requant -> dq[R, I] + sd (SM100 atom)
                     -> fence.acq_rel.gpu + atom.release.gpu.global.add.s32(sched[blk])
      Phase B (FC2): waits for sched[blk] >= T1 (while prefetching w2[e] weight tile into L2!)
                     -> dq[blk0[e]*128:, I] x w2[e, H, I] -> BF16 dn[R, H]
                     -> resets sched[blk] = 0 on last FC2 tile (CUDA-graph replay safe!).
    Zero pointer arrays: compact activation uses 1-group 2D TMA, weights use 3D TMA mode L = expert e!
    """

    def __init__(self, enable_pdl: bool = True):
        super().__init__(
            sf_vec_size=32,
            mma_tiler_mn=(128, 128),
            cluster_shape_mn=(1, 1),
            use_prefetch=False,
            enable_pdl=enable_pdl,
            fso_epilogue=None,
            fso_weights_first=False,
        )

    def _setup_attributes(self):
        super()._setup_attributes()
        self.epi_tile = (128, 32)
        self.epi_tile_n = 32

    @cute.jit
    def aot_entry(
        self,
        mA1: cute.Tensor,          # [R, H] fp8_e4m3fn
        mW13: cute.Tensor,         # [G, 2*I, H] fp8_e4m3fn (interleaved gate/up)
        mSA1_u8: cute.Tensor,      # 1-D uint8 (SM100 atom for [R, H])
        mSW13_u8: cute.Tensor,     # 1-D uint8 (SM100 atom for [G, 2*I, H])
        mW2: cute.Tensor,          # [G, H, I] fp8_e4m3fn
        mSW2_u8: cute.Tensor,      # 1-D uint8 (SM100 atom for [G, H, I])
        mDQ: cute.Tensor,          # [R, I] fp8_e4m3fn (output of FC1, input of FC2)
        mSD_u8: cute.Tensor,       # 1-D uint8 (SM100 atom for [R, I])
        mDN: cute.Tensor,          # [R, H] bf16 (output of FC2)
        mMaskedM: cute.Tensor,     # [G] int32
        mBlk0: cute.Tensor,        # [G+1] int32
        mSched: cute.Tensor,       # [num_blocks] int32 (initialized 0, left 0)
        R: Int32,
        G: Int32,
        H: Int32,
        I: Int32,
        num_blocks: Int32,
        grid_x: Int32,
        stream,
    ):
        two_i = I * Int32(2)
        sf_r = Int64(R >> Int32(7))
        sf_h = Int64(H >> Int32(7))
        sf_2i = Int64(two_i >> Int32(7))
        sf_i = Int64(I >> Int32(7))
        g64 = Int64(G)

        a1_t = cute.make_tensor(mA1.iterator, layout=cute.make_ordered_layout((R, H, 1), order=(1, 0, 2)))
        w13_t = cute.make_tensor(mW13.iterator, layout=cute.make_ordered_layout((two_i, H, G), order=(1, 0, 2)))
        sa1_t = cute.make_tensor(
            cute.recast_ptr(mSA1_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            layout=cute.make_ordered_layout((32, 4, sf_r, 4, sf_h, 1), order=(2, 1, 4, 0, 3, 5)),
        )
        sw13_t = cute.make_tensor(
            cute.recast_ptr(mSW13_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            layout=cute.make_ordered_layout((32, 4, sf_2i, 4, sf_h, g64), order=(2, 1, 4, 0, 3, 5)),
        )
        dq_t = cute.make_tensor(mDQ.iterator, layout=cute.make_ordered_layout((R, I, 1), order=(1, 0, 2)))
        w2_t = cute.make_tensor(mW2.iterator, layout=cute.make_ordered_layout((H, I, G), order=(1, 0, 2)))
        sd_t = cute.make_tensor(
            cute.recast_ptr(mSD_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            layout=cute.make_ordered_layout((32, 4, sf_r, 4, sf_i, 1), order=(2, 1, 4, 0, 3, 5)),
        )
        sw2_t = cute.make_tensor(
            cute.recast_ptr(mSW2_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            layout=cute.make_ordered_layout((32, 4, sf_h, 4, sf_i, g64), order=(2, 1, 4, 0, 3, 5)),
        )
        dn_t = cute.make_tensor(mDN.iterator, layout=cute.make_ordered_layout((R, H, 1), order=(1, 0, 2)))

        (
            tiled_mma, tiled_mma_sfb,
            tma_a1, tma_t_a1, tma_w13, tma_t_w13,
            tma_sa1, tma_t_sa1, tma_sw13, tma_t_sw13,
            _tc1, tma_t_dn,
        ) = self._prepare_tma(a1_t, w13_t, sa1_t, sw13_t, dn_t)
        (
            _tm2, _tms2,
            tma_dq, tma_t_dq, tma_w2, tma_t_w2,
            tma_sd, tma_t_sd, tma_sw2, tma_t_sw2,
            _tc2, _tdn2,
        ) = self._prepare_tma(dq_t, w2_t, sd_t, sw2_t, dn_t)

        mDQ_u32 = cute.make_tensor(cute.recast_ptr(mDQ.iterator, dtype=Uint32), cute.make_layout((R * (I >> Int32(2)),)))
        mSD_u16 = cute.make_tensor(cute.recast_ptr(mSD_u8.iterator, dtype=Uint16), cute.make_layout(((R * (I >> Int32(7))) * Int32(2),)))
        mDN_u16 = cute.make_tensor(cute.recast_ptr(mDN.iterator, dtype=Uint16), cute.make_layout((R * H,)))

        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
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

        self.kernel_fused_fc1_fc2(
            tiled_mma, tiled_mma_sfb,
            tma_a1, tma_t_a1, tma_w13, tma_t_w13,
            tma_sa1, tma_t_sa1, tma_sw13, tma_t_sw13,
            tma_dq, tma_t_dq, tma_w2, tma_t_w2,
            tma_sd, tma_t_sd, tma_sw2, tma_t_sw2,
            tma_t_dn,
            self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged, self.b_smem_layout_staged,
            self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
            self.epi_tile,
            mDQ_u32, mSD_u16, mDN_u16,
            mMaskedM, mBlk0, mSched,
            G, H, I, num_blocks,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel_fused_fc1_fc2(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_a1: cute.CopyAtom, mA1_mkl: cute.Tensor,
        tma_w13: cute.CopyAtom, mW13_nkl: cute.Tensor,
        tma_sa1: cute.CopyAtom, mSA1_mkl: cute.Tensor,
        tma_sw13: cute.CopyAtom, mSW13_nkl: cute.Tensor,
        tma_dq: cute.CopyAtom, mDQ_mkl: cute.Tensor,
        tma_w2: cute.CopyAtom, mW2_nkl: cute.Tensor,
        tma_sd: cute.CopyAtom, mSD_mkl: cute.Tensor,
        tma_sw2: cute.CopyAtom, mSW2_nkl: cute.Tensor,
        mDN_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_tile: cute.Tile,
        mDQ_u32: cute.Tensor,
        mSD_u16: cute.Tensor,
        mDN_u16: cute.Tensor,
        mMaskedM: cute.Tensor,
        mBlk0: cute.Tensor,
        mSched: cute.Tensor,
        G: Int32,
        H: Int32,
        I: Int32,
        num_blocks: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tidx, _, _ = cute.arch.thread_idx()
        griddepcontrol_wait()

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_w13)
            cpasync.prefetch_descriptor(tma_sa1)
            cpasync.prefetch_descriptor(tma_sw13)
            cpasync.prefetch_descriptor(tma_dq)
            cpasync.prefetch_descriptor(tma_w2)
            cpasync.prefetch_descriptor(tma_sd)
            cpasync.prefetch_descriptor(tma_sw2)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tmem_holding_buf = storage.tmem_holding_buf.ptr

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
        cute.arch.barrier(barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        # Partition FC1 & FC2 TMA views
        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)

        gA1 = cute.local_tile(mA1_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gW13 = cute.local_tile(mW13_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gSA1 = cute.local_tile(mSA1_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSW13 = cute.local_tile(mSW13_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        tAsA1, tAgA1 = cpasync.tma_partition(tma_a1, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(thr_mma.partition_A(gA1), 0, 3))
        tBsW13, tBgW13 = cpasync.tma_partition(tma_w13, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(thr_mma.partition_B(gW13), 0, 3))
        tAsSA1, tAgSA1 = cpasync.tma_partition(tma_sa1, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(thr_mma.partition_A(gSA1), 0, 3))
        tBsSW13, tBgSW13 = cpasync.tma_partition(tma_sw13, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(thr_mma_sfb.partition_B(gSW13), 0, 3))
        tAsSA1, tAgSA1 = cute.filter_zeros(tAsSA1), cute.filter_zeros(tAgSA1)
        tBsSW13, tBgSW13 = cute.filter_zeros(tBsSW13), cute.filter_zeros(tBgSW13)

        gDQ = cute.local_tile(mDQ_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gW2 = cute.local_tile(mW2_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gSD = cute.local_tile(mSD_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSW2 = cute.local_tile(mSW2_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        tAsDQ, tAgDQ = cpasync.tma_partition(tma_dq, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(thr_mma.partition_A(gDQ), 0, 3))
        tBsW2, tBgW2 = cpasync.tma_partition(tma_w2, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(thr_mma.partition_B(gW2), 0, 3))
        tAsSD, tAgSD = cpasync.tma_partition(tma_sd, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(thr_mma.partition_A(gSD), 0, 3))
        tBsSW2, tBgSW2 = cpasync.tma_partition(tma_sw2, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(thr_mma_sfb.partition_B(gSW2), 0, 3))
        tAsSD, tAgSD = cute.filter_zeros(tAsSD), cute.filter_zeros(tAgSD)
        tBsSW2, tBgSW2 = cute.filter_zeros(tBsSW2), cute.filter_zeros(tBgSW2)

        gDN = cute.local_tile(mDN_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
        tCgDN = thr_mma.partition_C(gDN)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        # Worklist layout over active blocks b in [0, total_live_blocks):
        #   First:  all FC1 tiles (total_fc1 = total_live_blocks * T1)
        #   Second: all FC2 tiles (total_fc2 = total_live_blocks * T2)
        total_live_blocks = mBlk0[G]
        t1 = (I * Int32(2)) >> Int32(7)
        t2 = H >> Int32(7)
        k1 = H >> Int32(7)
        k2 = I >> Int32(7)
        total_fc1 = total_live_blocks * t1
        total_tiles = total_fc1 + total_live_blocks * t2
        my_cta = Int32(bidx)
        n_ctas = Int32(gdimx)

        # Helper: binary search blk0[0..G] to find expert e owning block blk
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_ab_stage)
            tile_id = my_cta
            while tile_id < total_tiles:
                is_fc2 = tile_id >= total_fc1
                blk = (tile_id - total_fc1) // t2 if is_fc2 else (tile_id // t1)
                n_tile = (tile_id - total_fc1) % t2 if is_fc2 else (tile_id % t1)
                # Binary search expert e such that blk0[e] <= blk < blk0[e+1]
                lo = Int32(0)
                hi = G
                while lo + Int32(1) < hi:
                    mid = (lo + hi) >> Int32(1)
                    if mBlk0[mid] <= blk:
                        lo = mid
                    else:
                        hi = mid
                expert = lo
                if not is_fc2:
                    tA_s = tAgA1[(None, blk, None, Int32(0))]
                    tB_s = tBgW13[(None, n_tile, None, expert)]
                    tSA_s = tAgSA1[(None, blk, None, Int32(0))]
                    tSB_s = tBgSW13[(None, n_tile, None, expert)]
                    ab_producer_state.reset_count()
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < k1 else cutlass.Boolean(1)
                    for _k in cutlass.range(0, k1, 1, unroll=1):
                        ab_pipeline.producer_acquire(ab_producer_state, peek)
                        cute.copy(tma_a1, tA_s[(None, ab_producer_state.count)], tAsA1[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                        cute.copy(tma_w13, tB_s[(None, ab_producer_state.count)], tBsW13[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                        cute.copy(tma_sa1, tSA_s[(None, ab_producer_state.count)], tAsSA1[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                        cute.copy(tma_sw13, tSB_s[(None, ab_producer_state.count)], tBsSW13[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                        ab_producer_state.advance()
                        peek = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < k1 else cutlass.Boolean(1)
                else:
                    # Prefetch FC2 first weight tile into L2 while spinning for FC1 completion!
                    tB_s = tBgW2[(None, n_tile, None, expert)]
                    tSB_s = tBgSW2[(None, n_tile, None, expert)]
                    cute.prefetch(tma_w2, tB_s[(None, Int32(0))])
                    cute.prefetch(tma_sw2, tSB_s[(None, Int32(0))])
                    if cute.arch.lane_idx() == Int32(0):
                        while _ld_acquire_gpu_s32(mSched.iterator + blk) < t1:
                            pass
                    cute.arch.sync_warp()
                    tA_s = tAgDQ[(None, blk, None, Int32(0))]
                    tSA_s = tAgSD[(None, blk, None, Int32(0))]
                    ab_producer_state.reset_count()
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < k2 else cutlass.Boolean(1)
                    for _k in cutlass.range(0, k2, 1, unroll=1):
                        ab_pipeline.producer_acquire(ab_producer_state, peek)
                        cute.copy(tma_dq, tA_s[(None, ab_producer_state.count)], tAsDQ[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                        cute.copy(tma_w2, tB_s[(None, ab_producer_state.count)], tBsW2[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                        cute.copy(tma_sd, tSA_s[(None, ab_producer_state.count)], tAsSD[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                        cute.copy(tma_sw2, tSB_s[(None, ab_producer_state.count)], tBsSW2[(None, ab_producer_state.index)], tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                        ab_producer_state.advance()
                        peek = ab_pipeline.producer_try_acquire(ab_producer_state) if ab_producer_state.count < k2 else cutlass.Boolean(1)
                tile_id = tile_id + n_ctas
            ab_pipeline.producer_tail(ab_producer_state)

        if warp_idx == self.mma_warp_id:
            cute.arch.barrier(barrier_id=self.tmem_ptr_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf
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
            tCtSFB = cute.make_tensor(
                sfb_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))
                ),
            )
            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            tile_id = my_cta
            while tile_id < total_tiles:
                k_cnt = k2 if tile_id >= total_fc1 else k1
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                ab_consumer_state.reset_count()
                peek = ab_pipeline.consumer_try_wait(ab_consumer_state) if ab_consumer_state.count < k_cnt else cutlass.Boolean(1)
                acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for _k in cutlass.range(0, k_cnt, 1, unroll=1):
                    ab_pipeline.consumer_wait(ab_consumer_state, peek)
                    cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[(None, None, None, None, ab_consumer_state.index)], tCtSFA_s2t)
                    cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[(None, None, None, None, ab_consumer_state.index)], tCtSFB_s2t)
                    for kblock_idx in cutlass.range(cute.size(tCrA, mode=[2]), unroll_full=True):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kblock_idx)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kblock_idx)].iterator)
                        cute.gemm(
                            tiled_mma, tCtAcc,
                            tCrA[(None, None, kblock_idx, ab_consumer_state.index)],
                            tCrB[(None, None, kblock_idx, ab_consumer_state.index)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab_pipeline.consumer_release(ab_consumer_state)
                    ab_consumer_state.advance()
                    peek = ab_pipeline.consumer_try_wait(ab_consumer_state) if ab_consumer_state.count < k_cnt else cutlass.Boolean(1)
                acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_id = tile_id + n_ctas
            acc_pipeline.producer_tail(acc_producer_state)

        if warp_idx < self.mma_warp_id:
            epilog_threads = 32 * len(self.epilog_warp_id)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(self.num_tmem_alloc_cols, tmem_holding_buf, is_two_cta=False)
            cute.arch.barrier(barrier_id=self.tmem_ptr_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            epi_tidx = Int32(tidx)
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgDN, epi_tile, False
            )
            tTR_rSw = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
            acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stage)
            num_kp_i = I >> Int32(7)
            dq_row_u32 = I >> Int32(2)

            tile_id = my_cta
            while tile_id < total_tiles:
                is_fc2 = tile_id >= total_fc1
                blk = (tile_id - total_fc1) // t2 if is_fc2 else (tile_id // t1)
                n_tile = (tile_id - total_fc1) % t2 if is_fc2 else (tile_id % t1)
                lo = Int32(0)
                hi = G
                while lo + Int32(1) < hi:
                    mid = (lo + hi) >> Int32(1)
                    if mBlk0[mid] <= blk:
                        lo = mid
                    else:
                        hi = mid
                expert = lo
                row_in_expert = (blk - mBlk0[expert]) * Int32(128) + epi_tidx
                is_live = row_in_expert < mMaskedM[expert]
                m_row = blk * Int32(128) + epi_tidx

                tTR_tAcc = cute.group_modes(
                    tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)], 3, 5
                )
                acc_pipeline.consumer_wait(acc_consumer_state)

                if not is_fc2:
                    # 128 interleaved [gate, up] cols = 2 halves of 32 SwiGLU outputs = 2 MXFP8 blocks
                    b_lo = Uint32(0)
                    b_hi = Uint32(0)
                    for half in cutlass.range_constexpr(2):
                        amax = Float32(1e-10)
                        for sub2 in cutlass.range_constexpr(2):
                            sub = half * 2 + sub2
                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                            for p in cutlass.range_constexpr(16):
                                g_v = tTR_rAcc[2 * p]
                                u_v = tTR_rAcc[2 * p + 1]
                                sw_v = mul_rn_f32(_silu_f32_exact(g_v), u_v)
                                idx_sw = sub2 * 16 + p
                                tTR_rSw[idx_sw] = sw_v
                                amax = fmax_f32(amax, fabs_f32(sw_v))
                        qscale, b_u32, _ = e8m0_from_amax(amax, Int32(1))
                        out_col_u32 = Int64((n_tile * Int32(64) + Int32(half * 32)) >> Int32(2))
                        out_base = Int64(m_row) * Int64(dq_row_u32) + out_col_u32
                        if is_live:
                            for g4 in cutlass.range_constexpr(8):
                                i0 = g4 * 4
                                mDQ_u32[out_base + Int64(g4)] = fp8x4_from_floats(
                                    mul_rn_f32(tTR_rSw[i0], qscale),
                                    mul_rn_f32(tTR_rSw[i0 + 1], qscale),
                                    mul_rn_f32(tTR_rSw[i0 + 2], qscale),
                                    mul_rn_f32(tTR_rSw[i0 + 3], qscale),
                                )
                        else:
                            for g4 in cutlass.range_constexpr(8):
                                mDQ_u32[out_base + Int64(g4)] = Uint32(0)
                            b_u32 = Uint32(0)
                        if cutlass.const_expr(half == 0):
                            b_lo = b_u32
                        else:
                            b_hi = b_u32
                    # Write 2 UE8M0 bytes (1 uint16) directly into SM100 atom scale word!
                    kp = n_tile >> Int32(1)
                    word_idx = _sm100_atom_word_index(m_row, kp, num_kp_i)
                    half_sel = Int64(n_tile & Int32(1))
                    mSD_u16[word_idx * Int64(2) + half_sel] = Uint16(b_lo | (b_hi << Uint32(8)))
                    cute.arch.fence_view_async_tmem_load()
                    # Make generic-proxy st.global writes to mDQ/mSD visible to FC2 async-proxy TMA!
                    _fence_proxy_async_global()
                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                    if epi_tidx == Int32(0):
                        _fence_acq_rel_gpu()
                        _atom_add_release_gpu_s32(mSched.iterator + blk, Int32(1))
                else:
                    # FC2 BF16 store for live rows only
                    col_base = n_tile * Int32(128)
                    for sub in cutlass.range_constexpr(4):
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                        if is_live:
                            c0 = col_base + Int32(sub * 32)
                            row_off = Int64(m_row) * Int64(H) + Int64(c0)
                            for j in cutlass.range_constexpr(32):
                                bf = tTR_rAcc[j].to(cutlass.BFloat16)
                                mDN_u16[row_off + Int64(j)] = bf.bitcast(Uint16)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                    if epi_tidx == Int32(0):
                        prev = _atom_add_release_gpu_s32(mSched.iterator + blk, Int32(1))
                        if prev + Int32(1) == t1 + t2:
                            _st_release_gpu_s32(mSched.iterator + blk, Int32(0))

                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()
                tile_id = tile_id + n_ctas

            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.dealloc_tmem(acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=False)

        griddepcontrol_launch_dependents()
