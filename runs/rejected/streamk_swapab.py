"""SM100/SM103 (B200 / B300) Single-Kernel Deterministic Stream-K Swap-AB MXFP8 GEMM.

Architecture (Stage B2 peak-MBU decode & mid-M engine):
  - Swap-AB orientation: A = W [N, K], B = X [M, K], C_t = Y^T [N, M] (row-major [M, N]).
  - 1-SM cluster=(1, 1) launching up to 148 CTAs (100% of all B300 SMs, zero GPC
    4-CTA cluster occupancy loss and zero Wave-2 cliff on uneven N such as
    gate_up N=19456 -> 152 tiles, gdn_in_proj N=12288 -> 96, wqkv N=6144 -> 48).
  - Single-kernel acyclic deterministic Stream-K:
      * Full tiles (k_start == 0 and k_end == K_t): zero scratch, direct TMA store.
      * Partial writers (k_start > 0): ALWAYS CTA's first tile -> writes FP32 partial
        to unique L2-resident mScratch[cid], publishes st.release mFlags[cid] = 1.
      * Deterministic reducer (k_start == 0 and k_end < K_t): ALWAYS CTA's last tile ->
        waits ld.acquire mFlags[c] == 1 for c in [cid+1..last_cid], accumulates in
        strict ascending order (bit-exact deterministic), applies optional epilogue,
        TMA stores BF16 output, and self-resets st.release mFlags[c] = 0 (zero memset,
        100% CUDA-Graph replay safe even under PDL!).
  - TMA L2 cache hints: EVICT_FIRST on cold streaming weights (W, sw), EVICT_LAST on
    hot reused activations (X, sx).
  - Weights-first PDL (wf_cap stages of W/sw before griddepcontrol.wait).
  - Runtime batch_invariant switch (forces full-K data-parallel mode when != 0).
  - Two AOT variants per tile: fast identity (`with_epilogue=False`) and unified runtime
    epilogue (`with_epilogue=True`: supports any combination of bias, residual, erf-GELU).
"""
from __future__ import annotations

from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync

from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_common import (
    _Sm100BlockScaledGemmCommon,
    _fso_add_rn,
    _fso_bias_term,
    _fso_clamp_index,
    _fso_gelu_erf,
)


@dsl_user_op
def _tma_l2_evict_first(*, loc=None, ip=None) -> Int64:
    res = llvm.inline_asm(
        T.i64(),
        [],
        "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
        "=l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(res)


@dsl_user_op
def _tma_l2_evict_last(*, loc=None, ip=None) -> Int64:
    res = llvm.inline_asm(
        T.i64(),
        [],
        "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;",
        "=l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(res)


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


class Sm100StreamKSwapABGemm(_Sm100BlockScaledGemmCommon):
    """Single-kernel deterministic Stream-K swap-AB MXFP8 GEMM for SM100/SM103."""

    MMA_INST_BITS_K = 256
    MMA_INST_TILE_K = 4  # TileK = 128

    def __init__(
        self,
        mma_tiler_mn: Tuple[int, int] = (128, 64),
        with_epilogue: bool = False,
        enable_pdl: bool = True,
        wf_cap: int = 2,
        use_l2_policy: bool = True,
        occupancy: int = 1,
    ):
        if mma_tiler_mn[0] != 128 or mma_tiler_mn[1] not in (16, 32, 64, 128):
            raise ValueError(f"Unsupported Stream-K swap-AB tiler: {mma_tiler_mn}")
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.use_2cta_instrs = False
        self.cluster_shape_mn = (1, 1)
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.occupancy = int(occupancy)

        self.with_epilogue = bool(with_epilogue)
        self.enable_pdl = bool(enable_pdl)
        self.use_l2_policy = bool(use_l2_policy)
        self._fso_set_epilogue((True, 1, True) if with_epilogue else None)
        self._fso_set_weights_first(True, wf_cap)

        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * len((self.mma_warp_id, self.tma_warp_id, *self.epilog_warp_id))

        self.epilog_sync_bar_id = 1
        self.tmem_dealloc_sync_bar_id = 2
        self.tmem_ptr_sync_bar_id = 3
        self.cta_sync_bar_id = 4

        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = 512 // self.occupancy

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
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mnk_sfb[:2],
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
            self.mma_tiler[0],
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cta_tile_shape_mnk_sfb = (
            self.mma_tiler_sfb[0],
            self.mma_tiler_sfb[1],
            self.mma_tiler_sfb[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_sfb.thr_id.shape,),
        )
        self.num_mcast_ctas_a = 1
        self.num_mcast_ctas_b = 1
        self.num_mcast_ctas_sfb = 1
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.is_sfb_mcast = False

        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, False, self.c_layout, self.c_dtype
        )
        self.epi_tile_n = cute.size(self.epi_tile[1])
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = self._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.a_major_mode,
            self.b_dtype,
            self.b_major_mode,
            self.epi_tile,
            self.c_dtype,
            self.c_layout,
            self.sf_dtype,
            self.sf_vec_size,
            self.smem_capacity,
            self.occupancy,
            4096 if self.occupancy >= 2 else 1024,
        )
        if self.occupancy >= 2 and self.num_c_stage > 2:
            self.num_c_stage = 2
        # Cap acc stages so total TMEM cols (acc + sf) fit num_tmem_alloc_cols!
        sf_atom_mn = 32
        sf_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn + self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn) * mma_inst_tile_k
        max_acc = max(1, (self.num_tmem_alloc_cols - sf_cols) // self.cta_tile_shape_mnk[1])
        cap_acc = 2 if self.occupancy >= 2 else 4
        if self.num_acc_stage > min(cap_acc, max_acc):
            self.num_acc_stage = min(cap_acc, max_acc)
        self.overlapping_accum = False

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage
        )
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
        )

        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn) * mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[1] * self.num_acc_stage

    @cute.jit
    def aot_entry(
        self,
        mA: cute.Tensor,          # [N, K] fp8_e4m3fn (weights)
        mB: cute.Tensor,          # [M, K] fp8_e4m3fn (activations)
        mC: cute.Tensor,          # [M, N] bf16 (output)
        mSFA_u8: cute.Tensor,     # 1-D uint8 (recast to Float8E8M0FNU)
        mSFB_u8: cute.Tensor,     # 1-D uint8
        mBias: cute.Tensor,       # [N] bf16 (or dummy [1])
        mRes: cute.Tensor,        # [M, N] bf16 (or dummy [1, 1])
        mScratch: cute.Tensor,    # 1-D fp32 [max_ctas * 128 * tile_m]
        mFlags: cute.Tensor,      # 1-D int32 [max_ctas] (zeroed at entry, self-reset at exit)
        sf_m: Int64,
        sf_n: Int64,
        sf_k: Int64,
        has_bias: Int32,
        has_res: Int32,
        act_kind: Int32,
        batch_invariant: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        m = cute.size(mA, mode=[0])   # N
        k = cute.size(mA, mode=[1])   # K
        n = cute.size(mB, mode=[0])   # M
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
        res_tensor = None
        if cutlass.const_expr(self.with_epilogue):
            bias_tensor = cute.make_tensor(mBias.iterator, layout=cute.make_layout((m, n, l), stride=(1, 0, 0)))
            res_tensor = cute.make_tensor(mRes.iterator, layout=cute.make_ordered_layout((m, n, l), order=(0, 1, 2)))

        (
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
            tma_atom_c,
            tma_tensor_c,
        ) = self._prepare_tma(a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor)

        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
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

        self.kernel_streamk(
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
            tma_atom_c,
            tma_tensor_c,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.epi_tile,
            bias_tensor,
            res_tensor,
            mScratch,
            mFlags,
            has_bias,
            has_res,
            act_kind,
            batch_invariant,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel_streamk(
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
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: cute.ComposedLayout,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        epi_tile: cute.Tile,
        fso_bias: Optional[cute.Tensor],
        fso_res: Optional[cute.Tensor],
        mScratch: cute.Tensor,
        mFlags: cute.Tensor,
        has_bias: Int32,
        has_res: Int32,
        act_kind: Int32,
        batch_invariant: Int32,
    ):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        tidx, _, _ = cute.arch.thread_idx()
        cid, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tmem_alloc_cols = Int32(self.num_tmem_alloc_cols)
        tmem_holding_buf = storage.tmem_holding_buf

        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        ab_pipeline = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, len(self.epilog_warp_id)
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        cute.arch.mbarrier_init_fence()

        sC = storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gSFA_mkl = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFB_nkl = cute.local_tile(mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))

        k_block_cnt = Int32(cute.size(gA_mkl, mode=[3]))
        num_m_tiles = Int32(cute.size(gC_mnl, mode=[2]))  # along N (128-row weight tiles)
        num_n_tiles = Int32(cute.size(gC_mnl, mode=[3]))  # along M (tile_m token tiles)
        num_tiles = num_m_tiles * num_n_tiles

        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)

        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        tCcC = None
        if cutlass.const_expr(self.with_epilogue):
            tCcC = self._fso_epi_partition_mma(thr_mma, mC_mnl)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)

        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3)
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3)
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        # Stream-K vs full-K data-parallel decision (identical across all warps!)
        # Use Stream-K whenever not batch_invariant, K_tiles > 1, and tiles don't evenly divide grid_x.
        total_iters = num_tiles * k_block_cnt
        use_sk = Int32(0)
        if batch_invariant == Int32(0) and k_block_cnt > Int32(1) and (num_tiles % grid_x) != Int32(0):
            use_sk = Int32(1)

        active_ctas = grid_x if grid_x < total_iters else total_iters
        sk_base = total_iters // active_ctas if active_ctas > Int32(0) else Int32(0)
        sk_rem = total_iters - sk_base * active_ctas
        iter_beg = Int32(0)
        iter_end = Int32(0)
        if cid < active_ctas:
            iter_beg = cid * sk_base + (cid if cid < sk_rem else sk_rem)
            iter_end = iter_beg + sk_base + (Int32(1) if cid < sk_rem else Int32(0))

        cute.arch.barrier(barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta)

        if warp_idx != self.tma_warp_id:
            griddepcontrol_wait()

        # =====================================================================
        # Specialized TMA load warp
        # =====================================================================
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            pol_w = _tma_l2_evict_first() if cutlass.const_expr(self.use_l2_policy) else Int64(0)
            pol_x = _tma_l2_evict_last() if cutlass.const_expr(self.use_l2_policy) else Int64(0)

            did_pdl_wait = Int32(0)

            if use_sk != Int32(0):
                cur = iter_beg
                while cur < iter_end:
                    tile_id = cur // k_block_cnt
                    k_start = cur - tile_id * k_block_cnt
                    tile_end = (tile_id + Int32(1)) * k_block_cnt
                    next_cur = iter_end if iter_end < tile_end else tile_end
                    k_cnt = next_cur - cur

                    # n_idx (M-token tile) inner so consecutive CTAs share W[m_idx] in L2
                    n_idx = tile_id % num_n_tiles
                    m_idx = tile_id // num_n_tiles

                    tAgA_s = tAgA[(None, m_idx, None, 0)]
                    tBgB_s = tBgB[(None, n_idx, None, 0)]
                    tAgSFA_s = tAgSFA[(None, m_idx, None, 0)]
                    slice_n = n_idx // Int32(2) if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64) else n_idx
                    tBgSFB_s = tBgSFB[(None, slice_n, None, 0)]

                    ab_producer_state.reset_count()
                    if did_pdl_wait == Int32(0):
                        did_pdl_wait = Int32(1)
                        wf_pre = k_cnt
                        wf_cap_i = Int32(self._fso_wf_stages())
                        if wf_pre > wf_cap_i:
                            wf_pre = wf_cap_i
                        act_state = ab_producer_state.clone()
                        peek_wf = cutlass.Boolean(1)
                        if ab_producer_state.count < wf_pre:
                            peek_wf = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _k in cutlass.range(0, wf_pre, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_wf)
                            kb = k_start + ab_producer_state.count
                            if cutlass.const_expr(self.use_l2_policy):
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                            else:
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                            ab_producer_state.advance()
                            peek_wf = cutlass.Boolean(1)
                            if ab_producer_state.count < wf_pre:
                                peek_wf = ab_pipeline.producer_try_acquire(ab_producer_state)
                        griddepcontrol_wait()
                        for _k in cutlass.range(0, wf_pre, 1, unroll=1):
                            kb = k_start + act_state.count
                            if cutlass.const_expr(self.use_l2_policy):
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, act_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(act_state), cache_policy=pol_x)
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, act_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(act_state), cache_policy=pol_x)
                            else:
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, act_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(act_state))
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, act_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(act_state))
                            act_state.advance()
                        peek_ab = cutlass.Boolean(1)
                        if ab_producer_state.count < k_cnt:
                            peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _k in cutlass.range(wf_pre, k_cnt, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_ab)
                            kb = k_start + ab_producer_state.count
                            if cutlass.const_expr(self.use_l2_policy):
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_x)
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_x)
                            else:
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                            ab_producer_state.advance()
                            peek_ab = cutlass.Boolean(1)
                            if ab_producer_state.count < k_cnt:
                                peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)
                    else:
                        peek_ab = cutlass.Boolean(1)
                        if ab_producer_state.count < k_cnt:
                            peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _k in cutlass.range(0, k_cnt, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_ab)
                            kb = k_start + ab_producer_state.count
                            if cutlass.const_expr(self.use_l2_policy):
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_x)
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_x)
                            else:
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                            ab_producer_state.advance()
                            peek_ab = cutlass.Boolean(1)
                            if ab_producer_state.count < k_cnt:
                                peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)
                    cur = next_cur
            else:
                # Full-K data-parallel persistent mode
                tile_id = cid
                while tile_id < num_tiles:
                    n_idx = tile_id % num_n_tiles
                    m_idx = tile_id // num_n_tiles
                    tAgA_s = tAgA[(None, m_idx, None, 0)]
                    tBgB_s = tBgB[(None, n_idx, None, 0)]
                    tAgSFA_s = tAgSFA[(None, m_idx, None, 0)]
                    slice_n = n_idx // Int32(2) if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64) else n_idx
                    tBgSFB_s = tBgSFB[(None, slice_n, None, 0)]

                    ab_producer_state.reset_count()
                    if did_pdl_wait == Int32(0):
                        did_pdl_wait = Int32(1)
                        wf_pre = k_block_cnt
                        wf_cap_i = Int32(self._fso_wf_stages())
                        if wf_pre > wf_cap_i:
                            wf_pre = wf_cap_i
                        act_state = ab_producer_state.clone()
                        peek_wf = cutlass.Boolean(1)
                        if ab_producer_state.count < wf_pre:
                            peek_wf = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _k in cutlass.range(0, wf_pre, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_wf)
                            kb = ab_producer_state.count
                            if cutlass.const_expr(self.use_l2_policy):
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                            else:
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                            ab_producer_state.advance()
                            peek_wf = cutlass.Boolean(1)
                            if ab_producer_state.count < wf_pre:
                                peek_wf = ab_pipeline.producer_try_acquire(ab_producer_state)
                        griddepcontrol_wait()
                        for _k in cutlass.range(0, wf_pre, 1, unroll=1):
                            kb = act_state.count
                            if cutlass.const_expr(self.use_l2_policy):
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, act_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(act_state), cache_policy=pol_x)
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, act_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(act_state), cache_policy=pol_x)
                            else:
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, act_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(act_state))
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, act_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(act_state))
                            act_state.advance()
                        peek_ab = cutlass.Boolean(1)
                        if ab_producer_state.count < k_block_cnt:
                            peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _k in cutlass.range(wf_pre, k_block_cnt, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_ab)
                            kb = ab_producer_state.count
                            if cutlass.const_expr(self.use_l2_policy):
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_x)
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_x)
                            else:
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                            ab_producer_state.advance()
                            peek_ab = cutlass.Boolean(1)
                            if ab_producer_state.count < k_block_cnt:
                                peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)
                    else:
                        peek_ab = cutlass.Boolean(1)
                        if ab_producer_state.count < k_block_cnt:
                            peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _k in cutlass.range(0, k_block_cnt, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_ab)
                            kb = ab_producer_state.count
                            if cutlass.const_expr(self.use_l2_policy):
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_x)
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_w)
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state), cache_policy=pol_x)
                            else:
                                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, ab_producer_state.index)],
                                          tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state))
                            ab_producer_state.advance()
                            peek_ab = cutlass.Boolean(1)
                            if ab_producer_state.count < k_block_cnt:
                                peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)
                    tile_id = tile_id + grid_x

            if did_pdl_wait == Int32(0):
                griddepcontrol_wait()
            ab_pipeline.producer_tail(ab_producer_state)

        # =====================================================================
        # Specialized MMA warp
        # =====================================================================
        if warp_idx == self.mma_warp_id:
            tmem_ptr_read_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(barrier_id=self.tmem_ptr_sync_bar_id, number_of_threads=tmem_ptr_read_threads)

            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.sf_dtype)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_smem_layout_staged, (None, None, None, 0))
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols, dtype=self.sf_dtype
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

            tiled_copy_s2t_sfa, tCsSFA_compact_s2t, tCtSFA_compact_s2t = self.mainloop_s2t_copy_and_partition(
                sSFA, tCtSFA
            )
            tiled_copy_s2t_sfb, tCsSFB_compact_s2t, tCtSFB_compact_s2t = self.mainloop_s2t_copy_and_partition(
                sSFB, tCtSFB
            )

            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)

            num_kphases = cute.size(tCrA, mode=[2])

            if use_sk != Int32(0):
                cur = iter_beg
                while cur < iter_end:
                    tile_id = cur // k_block_cnt
                    tile_end = (tile_id + Int32(1)) * k_block_cnt
                    next_cur = iter_end if iter_end < tile_end else tile_end
                    k_cnt = next_cur - cur
                    n_idx = tile_id % num_n_tiles

                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    ab_consumer_state.reset_count()
                    peek_ab = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_cnt:
                        peek_ab = ab_pipeline.consumer_try_wait(ab_consumer_state)

                    acc_pipeline.producer_acquire(acc_producer_state)

                    tCtSFB_mma = tCtSFB
                    if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                        offset = (n_idx & Int32(1)) << Int32(1)
                        shifted_ptr = cute.recast_ptr(
                            acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + offset,
                            dtype=self.sf_dtype,
                        )
                        tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)

                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _k in cutlass.range(0, k_cnt, 1, unroll=1):
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_ab)
                        s2t_stage = (None, None, None, None, ab_consumer_state.index)
                        cute.copy(tiled_copy_s2t_sfa, tCsSFA_compact_s2t[s2t_stage], tCtSFA_compact_s2t)
                        cute.copy(tiled_copy_s2t_sfb, tCsSFB_compact_s2t[s2t_stage], tCtSFB_compact_s2t)
                        for kphase_idx in cutlass.range_constexpr(num_kphases):
                            kphase_coord = (None, None, kphase_idx, ab_consumer_state.index)
                            sf_kphase = (None, None, kphase_idx)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_kphase].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_mma[sf_kphase].iterator)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kphase_coord], tCrB[kphase_coord], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_consumer_state)
                        ab_consumer_state.advance()
                        peek_ab = cutlass.Boolean(1)
                        if ab_consumer_state.count < k_cnt:
                            peek_ab = ab_pipeline.consumer_try_wait(ab_consumer_state)

                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    cur = next_cur
            else:
                tile_id = cid
                while tile_id < num_tiles:
                    n_idx = tile_id % num_n_tiles
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    ab_consumer_state.reset_count()
                    peek_ab = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_block_cnt:
                        peek_ab = ab_pipeline.consumer_try_wait(ab_consumer_state)

                    acc_pipeline.producer_acquire(acc_producer_state)

                    tCtSFB_mma = tCtSFB
                    if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                        offset = (n_idx & Int32(1)) << Int32(1)
                        shifted_ptr = cute.recast_ptr(
                            acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + offset,
                            dtype=self.sf_dtype,
                        )
                        tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)

                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _k in cutlass.range(0, k_block_cnt, 1, unroll=1):
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_ab)
                        s2t_stage = (None, None, None, None, ab_consumer_state.index)
                        cute.copy(tiled_copy_s2t_sfa, tCsSFA_compact_s2t[s2t_stage], tCtSFA_compact_s2t)
                        cute.copy(tiled_copy_s2t_sfb, tCsSFB_compact_s2t[s2t_stage], tCtSFB_compact_s2t)
                        for kphase_idx in cutlass.range_constexpr(num_kphases):
                            kphase_coord = (None, None, kphase_idx, ab_consumer_state.index)
                            sf_kphase = (None, None, kphase_idx)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_kphase].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_mma[sf_kphase].iterator)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kphase_coord], tCrB[kphase_coord], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_consumer_state)
                        ab_consumer_state.advance()
                        peek_ab = cutlass.Boolean(1)
                        if ab_consumer_state.count < k_block_cnt:
                            peek_ab = ab_pipeline.consumer_try_wait(ab_consumer_state)

                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    tile_id = tile_id + grid_x

            acc_pipeline.producer_tail(acc_producer_state)

        # =====================================================================
        # Specialized Epilogue warps (warps 0..3 = 128 threads)
        # =====================================================================
        if warp_idx < self.mma_warp_id:
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(tmem_alloc_cols, tmem_holding_buf, is_two_cta=False)

            tmem_ptr_read_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(barrier_id=self.tmem_ptr_sync_bar_id, number_of_threads=tmem_ptr_read_threads)

            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf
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

            epi_tTR_cC = None
            epi_m_total = Int32(0)
            epi_n_total = Int32(0)
            epi_tTR_rV = None
            epi_tRS_rV = None
            if cutlass.const_expr(self.with_epilogue):
                _ef = self._fso_epi_setup(
                    tiled_copy_t2r, tiled_copy_r2s, epi_tidx, epi_tile, tTR_rAcc, mC_mnl, tCcC
                )
                epi_tTR_cC = _ef.tTR_cC
                epi_m_total = _ef.m_total
                epi_n_total = _ef.n_total
                epi_tTR_rV = _ef.tTR_rV
                epi_tRS_rV = _ef.tRS_rV

            acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stage)
            c_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 32 * len(self.epilog_warp_id)
            )
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage, producer_group=c_producer_group
            )

            epi_threads = 32 * len(self.epilog_warp_id)
            n_vals = cute.size(tTR_rAcc.shape)
            tTR_tAcc_sample = cute.group_modes(tTR_tAcc_base[(None, None, None, None, None, 0)], 3, 5)
            subtile_cnt = cute.size(tTR_tAcc_sample.shape, mode=[3])
            tiles_emitted = Int32(0)

            if use_sk != Int32(0):
                cur = iter_beg
                while cur < iter_end:
                    tile_id = cur // k_block_cnt
                    k_start = cur - tile_id * k_block_cnt
                    tile_end = (tile_id + Int32(1)) * k_block_cnt
                    next_cur = iter_end if iter_end < tile_end else tile_end
                    k_end = next_cur - tile_id * k_block_cnt

                    n_idx = tile_id % num_n_tiles
                    m_idx = tile_id // num_n_tiles

                    tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                    if k_start > Int32(0):
                        # Case B: Partial writer (ALWAYS this CTA's first tile!)
                        cta_base = Int64(cid) * Int64(subtile_cnt * n_vals * 128)
                        for subtile_idx in cutlass.range(subtile_cnt):
                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                            st_base = cta_base + Int64(subtile_idx) * Int64(n_vals * 128)
                            for i in cutlass.range_constexpr(n_vals):
                                mScratch[st_base + Int64(i * 128 + epi_tidx)] = tTR_rAcc[i]
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()
                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epi_threads)
                        if epi_tidx == Int32(0):
                            _st_release_gpu_s32(mFlags.iterator + cid, Int32(1))
                    else:
                        # Case A (full tile: k_end == k_block_cnt) or Case C (reducer: k_end < k_block_cnt)
                        last_cid = cid
                        if k_end < k_block_cnt:
                            c_scan = cid + Int32(1)
                            while c_scan < active_ctas:
                                c_beg = c_scan * sk_base + (c_scan if c_scan < sk_rem else sk_rem)
                                if c_beg < tile_end:
                                    last_cid = c_scan
                                    c_scan = c_scan + Int32(1)
                                else:
                                    c_scan = active_ctas
                            if epi_tidx == Int32(0):
                                c_w = cid + Int32(1)
                                while c_w <= last_cid:
                                    while _ld_acquire_gpu_s32(mFlags.iterator + c_w) == Int32(0):
                                        pass
                                    c_w = c_w + Int32(1)
                            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epi_threads)

                        bSG_gC = bSG_gC_partitioned[(None, None, None, m_idx, n_idx, 0)]
                        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
                        tTR_cC_t = None
                        if cutlass.const_expr(self.with_epilogue):
                            _tc = epi_tTR_cC[(None, None, None, None, None, m_idx, n_idx, 0)]
                            tTR_cC_t = cute.group_modes(_tc, 3, cute.rank(_tc))

                        num_prev_subtiles = tiles_emitted * subtile_cnt
                        for subtile_idx in cutlass.range(subtile_cnt):
                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                            if k_end < k_block_cnt:
                                c_r = cid + Int32(1)
                                while c_r <= last_cid:
                                    st_base = (
                                        Int64(c_r) * Int64(subtile_cnt * n_vals * 128)
                                        + Int64(subtile_idx) * Int64(n_vals * 128)
                                    )
                                    for i in cutlass.range_constexpr(n_vals):
                                        p_val = mScratch[st_base + Int64(i * 128 + epi_tidx)]
                                        tTR_rAcc[i] = _fso_add_rn(tTR_rAcc[i], p_val)
                                    c_r = c_r + Int32(1)

                            if cutlass.const_expr(self.with_epilogue):
                                tTR_cC_s = tTR_cC_t[(None, None, None, subtile_idx)]
                                for i in cutlass.range_constexpr(n_vals):
                                    c = tTR_cC_s[i]
                                    v = tTR_rAcc[i]
                                    m_i = _fso_clamp_index(c[0], epi_m_total)
                                    n_i = _fso_clamp_index(c[1], epi_n_total)
                                    if has_bias != Int32(0):
                                        v = _fso_add_rn(v, _fso_bias_term(fso_bias[(m_i, n_i, 0)].to(Float32)))
                                    if act_kind == Int32(1):
                                        v = _fso_gelu_erf(v)
                                    if has_res != Int32(0):
                                        v = _fso_add_rn(v, fso_res[(m_i, n_i, 0)].to(Float32))
                                    epi_tTR_rV[i] = v
                                tRS_rC.store(epi_tRS_rV.load().to(self.c_dtype))
                            else:
                                acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                                tRS_rC.store(acc_vec.to(self.c_dtype))

                            c_buffer = (num_prev_subtiles + subtile_idx) % self.num_c_stage
                            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epi_threads)
                            if warp_idx == self.epilog_warp_id[0]:
                                cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                                c_pipeline.producer_commit()
                                c_pipeline.producer_acquire()
                            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epi_threads)

                        tiles_emitted = tiles_emitted + Int32(1)
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()

                        if k_end < k_block_cnt:
                            # Self-reset mFlags[c] = 0 so next CUDA-Graph replay needs zero memset!
                            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epi_threads)
                            if epi_tidx == Int32(0):
                                c_z = cid + Int32(1)
                                while c_z <= last_cid:
                                    _st_release_gpu_s32(mFlags.iterator + c_z, Int32(0))
                                    c_z = c_z + Int32(1)
                    cur = next_cur
            else:
                # Full-K data-parallel epilogue
                tile_id = cid
                while tile_id < num_tiles:
                    n_idx = tile_id % num_n_tiles
                    m_idx = tile_id // num_n_tiles

                    tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                    bSG_gC = bSG_gC_partitioned[(None, None, None, m_idx, n_idx, 0)]
                    bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
                    tTR_cC_t = None
                    if cutlass.const_expr(self.with_epilogue):
                        _tc = epi_tTR_cC[(None, None, None, None, None, m_idx, n_idx, 0)]
                        tTR_cC_t = cute.group_modes(_tc, 3, cute.rank(_tc))

                    num_prev_subtiles = tiles_emitted * subtile_cnt
                    for subtile_idx in cutlass.range(subtile_cnt):
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                        if cutlass.const_expr(self.with_epilogue):
                            tTR_cC_s = tTR_cC_t[(None, None, None, subtile_idx)]
                            for i in cutlass.range_constexpr(n_vals):
                                c = tTR_cC_s[i]
                                v = tTR_rAcc[i]
                                m_i = _fso_clamp_index(c[0], epi_m_total)
                                n_i = _fso_clamp_index(c[1], epi_n_total)
                                if has_bias != Int32(0):
                                    v = _fso_add_rn(v, _fso_bias_term(fso_bias[(m_i, n_i, 0)].to(Float32)))
                                if act_kind == Int32(1):
                                    v = _fso_gelu_erf(v)
                                if has_res != Int32(0):
                                    v = _fso_add_rn(v, fso_res[(m_i, n_i, 0)].to(Float32))
                                epi_tTR_rV[i] = v
                            tRS_rC.store(epi_tRS_rV.load().to(self.c_dtype))
                        else:
                            acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                            tRS_rC.store(acc_vec.to(self.c_dtype))

                        c_buffer = (num_prev_subtiles + subtile_idx) % self.num_c_stage
                        cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epi_threads)
                        if warp_idx == self.epilog_warp_id[0]:
                            cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                            c_pipeline.producer_commit()
                            c_pipeline.producer_acquire()
                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epi_threads)

                    tiles_emitted = tiles_emitted + Int32(1)
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    tile_id = tile_id + grid_x

            if warp_idx == self.epilog_warp_id[0]:
                c_pipeline.producer_tail()
                griddepcontrol_launch_dependents()

            cute.arch.barrier(barrier_id=self.tmem_dealloc_sync_bar_id, number_of_threads=epi_threads)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
                cute.arch.dealloc_tmem(acc_tmem_ptr, tmem_alloc_cols, is_two_cta=False)


def make_streamk_swapab_entry(
    tile_m: int,
    with_epilogue: bool = False,
    wf_cap: int = 2,
    use_l2_policy: bool = True,
    occupancy: int = 1,
):
    """Build an AOT-compilable @cute.jit entry for Stream-K Swap-AB 128 x tile_m."""
    gemm = Sm100StreamKSwapABGemm(
        mma_tiler_mn=(128, tile_m),
        with_epilogue=with_epilogue,
        enable_pdl=True,
        wf_cap=wf_cap,
        use_l2_policy=use_l2_policy,
        occupancy=occupancy,
    )

    @cute.jit
    def entry(
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mSFA_u8: cute.Tensor,
        mSFB_u8: cute.Tensor,
        mBias: cute.Tensor,
        mRes: cute.Tensor,
        mScratch: cute.Tensor,
        mFlags: cute.Tensor,
        sf_m: Int64,
        sf_n: Int64,
        sf_k: Int64,
        has_bias: Int32,
        has_res: Int32,
        act_kind: Int32,
        batch_invariant: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        gemm.aot_entry(
            mA, mB, mC, mSFA_u8, mSFB_u8, mBias, mRes, mScratch, mFlags,
            sf_m, sf_n, sf_k, has_bias, has_res, act_kind, batch_invariant, grid_x, stream,
        )

    return entry


# Concrete AOT entry points for manifest_sm100.py
streamk_swapab_128x16_id_sm100 = make_streamk_swapab_entry(16, with_epilogue=False)
streamk_swapab_128x32_id_sm100 = make_streamk_swapab_entry(32, with_epilogue=False)
streamk_swapab_128x64_id_sm100 = make_streamk_swapab_entry(64, with_epilogue=False)
streamk_swapab_128x128_id_sm100 = make_streamk_swapab_entry(128, with_epilogue=False)

streamk_swapab_128x16_occ2_id_sm100 = make_streamk_swapab_entry(16, with_epilogue=False, occupancy=2, use_l2_policy=False)
streamk_swapab_128x32_occ2_id_sm100 = make_streamk_swapab_entry(32, with_epilogue=False, occupancy=2, use_l2_policy=False)
streamk_swapab_128x64_occ2_id_sm100 = make_streamk_swapab_entry(64, with_epilogue=False, occupancy=2, use_l2_policy=False)
streamk_swapab_128x16_occ2_ev_sm100 = make_streamk_swapab_entry(16, with_epilogue=False, occupancy=2, use_l2_policy=True)

streamk_swapab_128x16_epi_sm100 = make_streamk_swapab_entry(16, with_epilogue=True)
streamk_swapab_128x32_epi_sm100 = make_streamk_swapab_entry(32, with_epilogue=True)
streamk_swapab_128x64_epi_sm100 = make_streamk_swapab_entry(64, with_epilogue=True)
streamk_swapab_128x128_epi_sm100 = make_streamk_swapab_entry(128, with_epilogue=True)
