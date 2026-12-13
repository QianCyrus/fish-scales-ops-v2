"""SM100/SM103 (B200 / B300) Peak-MBU Decode & Narrow-N Swap-AB MXFP8 GEMM Kernels.

AOT-compilable (--enable-tvm-ffi, use_tvm_ffi_env_stream=True, zero runtime JIT):
  1. Sm100SwapABSplitKGemm:
     - Physical cluster=(1, 1, split_k) in-cluster DSMEM Split-K (split_k in {2, 4})
       for narrow-N decode (M <= 32, tile_n in {8, 16, 32}) and narrow-N long-K /
       short-K bands (tile_n = 64, multi-M-tile).
     - Push-first epilogue walk + chunk-interleaved zero-bank-conflict DSMEM mailbox
       + zero global mAlpha load/FMUL + TMA L2 cache hints (evict_first on cold weights,
       evict_last on hot activations) + runtime weights-first PDL (wf_stages).
     - Native 16-byte scale alignment + fast identity (`with_epilogue=False`) and
       unified runtime epilogue (`with_epilogue=True`: hoisted per-row bias + exact
       CUDA-13 erf-GELU + residual).
  2. Sm100SwapABPersistentGemm:
     - Persistent swap-AB GEMM for wide-N decode (1-SM 128x{8,16,32,64} c(1,1)) and
       wide-token / fallthrough bands (2-SM 256x{64,128} c(2,1)).
     - Runtime `max_active_clusters` allows exact-divisor grid sizing (e.g. grid=76
       for gate_up N=19456 -> 152 tiles, eliminating the Wave-2 cliff and overlapping
       Tile-1 epilogue with Tile-2 prologue).
     - Supports TileK=128 (`mma_inst_tile_k=4`) and TileK=256 (`mma_inst_tile_k=8`),
       TMA L2 cache hints, runtime weights-first PDL, 16-byte scale alignment, and
       unified runtime epilogue.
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
from cutlass import Boolean, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync

from kernels.sm100.epi_math_f32x2 import gelu_erf_pair_f32x2
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_common import (
    _Sm100BlockScaledGemmCommon,
    _fso_add_rn,
    _fso_bias_term,
    _fso_clamp_index,
    _fso_gelu_erf,
)
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_splitk import (
    _SplitKOneTileScheduler,
    _store_shared_remote_v4,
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
def _tma_l2_evict_normal(*, loc=None, ip=None) -> Int64:
    res = llvm.inline_asm(
        T.i64(),
        [],
        "createpolicy.fractional.L2::evict_normal.b64 $0, 1.0;",
        "=l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(res)


# =============================================================================
# 1. In-Cluster DSMEM Split-K Swap-AB Kernel (narrow-N decode & mid-M bands)
# =============================================================================
class Sm100SwapABSplitKGemm(_Sm100BlockScaledGemmCommon):
    """Peak-MBU in-cluster DSMEM Split-K swap-AB MXFP8 GEMM for SM100/SM103."""

    MMA_INST_BITS_K = 256

    def __init__(
        self,
        mma_tiler_mn: Tuple[int, int] = (128, 16),
        split_k_slices: int = 4,
        mma_inst_tile_k: int = 4,
        with_epilogue: bool = False,
        with_activation: bool = True,
        enable_pdl: bool = True,
        fp4_weights: bool = False,
        use_l2_policy: bool = True,
    ):
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.mma_inst_tile_k = int(mma_inst_tile_k)
        self.split_k_slices = int(split_k_slices)
        self.cluster_shape_mn = (1, 1)
        self.cluster_shape_mnk = (1, 1, self.split_k_slices)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.occupancy = 1

        self.with_epilogue = bool(with_epilogue)
        self.with_activation = bool(with_activation) and self.with_epilogue
        self.enable_pdl = bool(enable_pdl)
        self.fp4_weights = bool(fp4_weights)
        self.use_l2_policy = bool(use_l2_policy)
        self._fso_set_epilogue((True, 1, True) if with_epilogue else None)
        self._fso_set_weights_first(False, None)

        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * 6

        self.cta_sync_bar_id = 0
        self.epilog_sync_bar_id = 1
        self.tmem_ptr_sync_bar_id = 2

        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = 512

    def _setup_attributes(self):
        # U4_UNPACK_U8 TMA writes one byte per E2M1 element in shared memory.
        # The transaction size below still counts the packed bytes fetched.
        self.a_smem_dtype = cutlass.Uint8 if self.fp4_weights else self.a_dtype
        self.mma_inst_shape_mnk = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            self.MMA_INST_BITS_K // self.a_smem_dtype.width,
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
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
        self.mma_tiler = (
            self.mma_inst_shape_mnk[0],
            self.mma_inst_shape_mnk[1],
            self.mma_inst_shape_mnk[2] * self.mma_inst_tile_k,
        )
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mnk_sfb[0],
            self.mma_inst_shape_mnk_sfb[1],
            self.mma_inst_shape_mnk_sfb[2] * self.mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = self.mma_tiler
        self.cta_tile_shape_mnk_sfb = self.mma_tiler_sfb

        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma.thr_id.shape,)
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma_sfb.thr_id.shape,)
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
        # Keep GELU Split-K epilogue <= 168 regs (zero spill); non-GELU (_id / _biasres) uses full (128, 32)!
        if self.cta_tile_shape_mnk[1] == 64 and self.with_activation:
            self.epi_tile = (self.epi_tile[0], 16)
        self.epi_tile_n = cute.size(self.epi_tile[1])
        epi_tile_elements = cute.size(self.epi_tile[0]) * cute.size(self.epi_tile[1])
        self.num_epilogue_subtiles = (
            self.cta_tile_shape_mnk[0] * self.cta_tile_shape_mnk[1] // epi_tile_elements
        )
        self.num_epilogue_threads = 32 * len(self.epilog_warp_id)
        self.reduce_values_per_thread = epi_tile_elements // self.num_epilogue_threads
        self.num_mailbox_slots = (self.num_epilogue_subtiles + self.split_k_slices - 1) // self.split_k_slices
        self.reduce_mailbox_elements = (self.split_k_slices - 1) * self.num_mailbox_slots * epi_tile_elements
        self.reduce_smem_bytes = self.reduce_mailbox_elements * 4 + self.num_epilogue_subtiles * 8

        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = self._compute_stages(
            tiled_mma, self.mma_tiler, self.a_smem_dtype, self.a_major_mode,
            self.b_dtype, self.b_major_mode, self.epi_tile, self.c_dtype,
            self.c_layout, self.sf_dtype, self.sf_vec_size,
            self.smem_capacity, self.occupancy, 1024 + self.reduce_smem_bytes,
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_smem_dtype, self.num_ab_stage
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

        self.overlapping_accum = False
        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn) * self.mma_inst_tile_k
        self.num_sfb_tmem_cols = (self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn) * self.mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[1] * self.num_acc_stage

    @cute.jit
    def aot_entry(
        self,
        mW: cute.Tensor,          # [N, K] fp8_e4m3fn or [N, K/2] packed e2m1 (Swap-AB A)
        mX: cute.Tensor,          # [M, K] fp8_e4m3fn (Swap-AB B)
        mY: cute.Tensor,          # [M, N] bf16 row-major -> Swap-AB C [N, M] M-major
        mSFW_u8: cute.Tensor,     # 1-D uint8
        mSFX_u8: cute.Tensor,     # 1-D uint8
        mBias: cute.Tensor,       # [N] bf16 (or dummy [1])
        mRes: cute.Tensor,        # [M, N] bf16 (or dummy [1, 1])
        has_bias: Int32,
        has_res: Int32,
        act_kind: Int32,
        wf_stages: Int32,
        pdl: Int32,
        stream: cuda.CUstream,
    ):
        n_w = cute.size(mW, mode=[0])
        k = cute.size(mX, mode=[1])
        m_tok = cute.size(mX, mode=[0])
        l = 1

        w_iter = (
            cute.recast_ptr(mW.iterator, dtype=cutlass.Float4E2M1FN)
            if cutlass.const_expr(self.fp4_weights)
            else mW.iterator
        )
        a_tensor = cute.make_tensor(w_iter, layout=cute.make_ordered_layout((n_w, k, l), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(mX.iterator, layout=cute.make_ordered_layout((m_tok, k, l), order=(1, 0, 2)))
        c_tensor = cute.make_tensor(mY.iterator, layout=cute.make_ordered_layout((n_w, m_tok, l), order=(0, 1, 2)))

        self.a_dtype = cutlass.Float4E2M1FN if self.fp4_weights else cutlass.Float8E4M3FN
        self.b_dtype = cutlass.Float8E4M3FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.c_dtype = cutlass.BFloat16
        self.a_major_mode = utils.LayoutEnum.from_tensor(a_tensor).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b_tensor).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c_tensor)

        self._setup_attributes()

        a_sf_ptr = cute.recast_ptr(mSFW_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        b_sf_ptr = cute.recast_ptr(mSFX_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        sfa_tensor = cute.make_tensor(a_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, 32))
        sfb_tensor = cute.make_tensor(b_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(b_tensor.shape, 32))

        bias_tensor = None
        res_tensor = None
        if cutlass.const_expr(self.with_epilogue):
            bias_tensor = cute.make_tensor(mBias.iterator, layout=cute.make_layout((n_w, m_tok, l), stride=(1, 0, 0)))
            res_tensor = cute.make_tensor(mRes.iterator, layout=cute.make_ordered_layout((n_w, m_tok, l), order=(0, 1, 2)))

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )

        a_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        b_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        sfb_smem_layout = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))

        self.num_tma_load_bytes = (
            cute.size_in_bytes(self.a_dtype, a_smem_layout)
            + cute.size_in_bytes(self.b_dtype, b_smem_layout)
            + cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
            + cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        )

        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            reduce_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_epilogue_subtiles]
            tmem_holding_buf: cutlass.Int32
            reduce_mailbox: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self.reduce_mailbox_elements],
                16,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, cute.cosize(self.c_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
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

        if Int32(m_tok) > Int32(0) and Int32(n_w) > Int32(0) and Int32(k) > Int32(0):
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a_tensor, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
                internal_type=(cutlass.Uint8 if cutlass.const_expr(self.fp4_weights) else None),
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, b_tensor, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
            )
            tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, sfa_tensor, sfa_smem_layout, self.mma_tiler, tiled_mma,
                self.cluster_layout_vmnk.shape, internal_type=cutlass.Uint16,
            )
            tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, sfb_tensor, sfb_smem_layout, self.mma_tiler_sfb, tiled_mma_sfb,
                self.cluster_layout_sfb_vmnk.shape, internal_type=cutlass.Uint16,
            )

            epi_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), c_tensor, epi_smem_layout, self.epi_tile
            )

            c_shape = cute.slice_(self.cta_tile_shape_mnk, (None, None, 0))
            gc = cute.zipped_divide(c_tensor, tiler=c_shape)
            num_ctas_mnl = gc[(0, (None, None, None))].shape
            grid = (num_ctas_mnl[0], num_ctas_mnl[1], self.split_k_slices)

            if pdl != Int32(0):
                self.kernel_splitk(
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
                    self.cluster_layout_vmnk,
                    self.cluster_layout_sfb_vmnk,
                    self.a_smem_layout_staged,
                    self.b_smem_layout_staged,
                    self.sfa_smem_layout_staged,
                    self.sfb_smem_layout_staged,
                    self.c_smem_layout_staged,
                    self.epi_tile,
                    bias_tensor,
                    res_tensor,
                    has_bias,
                    has_res,
                    act_kind,
                    wf_stages,
                    pdl,
                ).launch(
                    grid=grid,
                    block=[self.threads_per_cta, 1, 1],
                    cluster=self.cluster_shape_mnk,
                    min_blocks_per_mp=1,
                    stream=stream,
                    use_pdl=True,
                )
            else:
                self.kernel_splitk(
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
                    self.cluster_layout_vmnk,
                    self.cluster_layout_sfb_vmnk,
                    self.a_smem_layout_staged,
                    self.b_smem_layout_staged,
                    self.sfa_smem_layout_staged,
                    self.sfb_smem_layout_staged,
                    self.c_smem_layout_staged,
                    self.epi_tile,
                    bias_tensor,
                    res_tensor,
                    has_bias,
                    has_res,
                    act_kind,
                    wf_stages,
                    pdl,
                ).launch(
                    grid=grid,
                    block=[self.threads_per_cta, 1, 1],
                    cluster=self.cluster_shape_mnk,
                    min_blocks_per_mp=1,
                    stream=stream,
                    use_pdl=False,
                )

    @cute.kernel
    def kernel_splitk(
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
        c_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        fso_bias: Optional[cute.Tensor],
        fso_res: Optional[cute.Tensor],
        has_bias: Int32,
        has_res: Int32,
        act_kind: Int32,
        wf_stages: Int32,
        pdl: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        cta_rank_in_cluster = cute.arch.block_idx_in_cluster()

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)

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
            defer_sync=True,
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilog_warp_id)),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        if warp_idx == self.tma_warp_id:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.num_epilogue_subtiles):
                    cute.arch.mbarrier_init(reduce_full_mbar_ptr + i, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed(aligned=True)
        cute.arch.cluster_wait()

        sC = storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        reduce_mailbox = storage.reduce_mailbox.get_tensor(cute.make_layout(self.reduce_mailbox_elements))

        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gSFA_mkl = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFB_nkl = cute.local_tile(mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
        total_k_blocks = Int32(cute.size(gA_mkl, mode=[3]))
        base_k = total_k_blocks // Int32(self.split_k_slices)
        rem_k = total_k_blocks - base_k * Int32(self.split_k_slices)
        rank_i32 = Int32(cta_rank_in_cluster)
        k_start = rank_i32 * base_k + (rank_i32 if rank_i32 < rem_k else rem_k)
        k_block_cnt = base_k + (Int32(1) if rank_i32 < rem_k else Int32(0))

        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        fso_tCcC = None
        if cutlass.const_expr(self.with_epilogue):
            fso_tCcC = self._fso_epi_partition_mma(thr_mma, mC_mnl)

        a_cta_layout = cute.make_layout(1)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, a_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3)
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb, 0, a_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3)
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        # Non-TMA warps wait for upstream PDL launch right away; TMA warp overlaps weights first!
        if warp_idx != self.tma_warp_id and pdl != Int32(0):
            griddepcontrol_wait()

        # =====================================================================
        # TMA load warp (weights-first PDL + L2 cache hints!)
        # =====================================================================
        if warp_idx == self.tma_warp_id:
            bidx, bidy, _ = cute.arch.block_idx()
            tile_m = Int32(bidx)
            tile_n = Int32(bidy)

            if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                slice_n = tile_n >> Int32(1)
            elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 32):
                slice_n = tile_n >> Int32(2)
            elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 16):
                slice_n = tile_n >> Int32(3)
            elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 8):
                slice_n = tile_n >> Int32(4)
            else:
                slice_n = tile_n
            tAgA_s = tAgA[(None, tile_m, None, Int32(0))]
            tBgB_s = tBgB[(None, tile_n, None, Int32(0))]
            tAgSFA_s = tAgSFA[(None, tile_m, None, Int32(0))]
            tBgSFB_s = tBgSFB[(None, slice_n, None, Int32(0))]

            _, gdimy, _ = cute.arch.grid_dim()
            w_pol = (
                (_tma_l2_evict_first() if Int32(gdimy) <= Int32(1) else _tma_l2_evict_normal())
                if cutlass.const_expr(self.use_l2_policy)
                else None
            )
            x_pol = _tma_l2_evict_last() if cutlass.const_expr(self.use_l2_policy) else None

            pre = wf_stages
            if pre > k_block_cnt:
                pre = k_block_cnt
            if pre > Int32(self.num_ab_stage - 1):
                pre = Int32(self.num_ab_stage - 1)
            if pre < Int32(0):
                pre = Int32(0)

            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            ab_producer_state.reset_count()
            act_state = ab_producer_state.clone()

            # Stage 1: weights-first before griddepcontrol_wait()
            peek = Boolean(1)
            if ab_producer_state.count < pre:
                peek = ab_pipeline.producer_try_acquire(ab_producer_state)
            for _k in cutlass.range(0, pre, 1, unroll=1):
                ab_pipeline.producer_acquire(ab_producer_state, peek)
                kb = k_start + ab_producer_state.count
                st = ab_producer_state.index
                bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                ab_producer_state.advance()
                peek = Boolean(1)
                if ab_producer_state.count < pre:
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state)

            if pdl != Int32(0):
                griddepcontrol_wait()

            # Stage 2: activations for the pre-issued weight stages
            for _k in cutlass.range(0, pre, 1, unroll=1):
                kb = k_start + act_state.count
                st = act_state.index
                bar = ab_pipeline.producer_get_barrier(act_state)
                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                act_state.advance()

            # Stage 3: remaining K blocks
            peek = Boolean(1)
            if ab_producer_state.count < k_block_cnt:
                peek = ab_pipeline.producer_try_acquire(ab_producer_state)
            for _k in cutlass.range(pre, k_block_cnt, 1, unroll=1):
                ab_pipeline.producer_acquire(ab_producer_state, peek)
                kb = k_start + ab_producer_state.count
                st = ab_producer_state.index
                bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                ab_producer_state.advance()
                peek = Boolean(1)
                if ab_producer_state.count < k_block_cnt:
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state)

            if pdl != Int32(0):
                griddepcontrol_launch_dependents()
            ab_pipeline.producer_tail(ab_producer_state)

        # =====================================================================
        # MMA warp
        # =====================================================================
        if warp_idx == self.mma_warp_id:
            tmem_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(barrier_id=self.tmem_ptr_sync_bar_id, number_of_threads=tmem_threads)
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

            _, bidy, _ = cute.arch.block_idx()
            tile_n = Int32(bidy)

            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)
            if cutlass.const_expr(self.cta_tile_shape_mnk[1] < 64):
                sSFB_u32 = cute.make_tensor(
                    cute.recast_ptr(sSFB.iterator, dtype=cutlass.Uint32),
                    cute.make_layout((cute.cosize(sfb_smem_layout_staged) // 4,)),
                )
                lane_mma = Int32(cute.arch.lane_idx())
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 32):
                    need_sfb_shift = (tile_n & Int32(3)) != Int32(0)
                    sfb_col_off = tile_n & Int32(3)
                    sfb_sub_row = Int32(0)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 16):
                    need_sfb_shift = (tile_n & Int32(7)) != Int32(0)
                    sfb_col_off = (tile_n >> Int32(1)) & Int32(3)
                    sfb_sub_row = (tile_n & Int32(1)) << Int32(4)
                else:
                    need_sfb_shift = (tile_n & Int32(15)) != Int32(0)
                    sfb_col_off = (tile_n >> Int32(2)) & Int32(3)
                    sfb_sub_row = (tile_n & Int32(3)) << Int32(3)
                sfb_src_r = (lane_mma + sfb_sub_row) & Int32(31)

            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)

            tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
            ab_consumer_state.reset_count()
            peek = Boolean(1)
            if ab_consumer_state.count < k_block_cnt:
                peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
            acc_pipeline.producer_acquire(acc_producer_state)

            tCtSFB_mma = tCtSFB
            if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                offset = (tile_n & Int32(1)) << Int32(1)
                shifted_ptr = cute.recast_ptr(
                    acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + offset,
                    dtype=self.sf_dtype,
                )
                tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)

            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            num_kphases = cute.size(tCrA, mode=[2])
            for _k in range(k_block_cnt):
                ab_pipeline.consumer_wait(ab_consumer_state, peek)
                s2t_stage = (None, None, None, None, ab_consumer_state.index)
                cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[s2t_stage], tCtSFA_s2t)
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] < 64):
                    if need_sfb_shift:
                        for ksf in cutlass.range_constexpr(self.mma_inst_tile_k // 4):
                            blk_base = (
                                ab_consumer_state.index * Int32(self.mma_inst_tile_k // 4) + Int32(ksf)
                            ) * Int32(128)
                            sf_val = sSFB_u32[blk_base + (sfb_src_r << Int32(2)) + sfb_col_off]
                            cute.arch.sync_warp()
                            sSFB_u32[blk_base + (lane_mma << Int32(2))] = sf_val
                        cute.arch.sync_warp()
                        cute.arch.fence_proxy("async.shared", space="cta")
                cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[s2t_stage], tCtSFB_s2t)
                for kphase_idx in cutlass.range_constexpr(num_kphases):
                    kphase_coord = (None, None, kphase_idx, ab_consumer_state.index)
                    sf_kphase = (None, None, kphase_idx)
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_kphase].iterator)
                    tiled_mma.set(tcgen05.Field.SFB, tCtSFB_mma[sf_kphase].iterator)
                    cute.gemm(tiled_mma, tCtAcc, tCrA[kphase_coord], tCrB[kphase_coord], tCtAcc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                ab_pipeline.consumer_release(ab_consumer_state)
                ab_consumer_state.advance()
                peek = Boolean(1)
                if ab_consumer_state.count < k_block_cnt:
                    peek = ab_pipeline.consumer_try_wait(ab_consumer_state)

            acc_pipeline.producer_commit(acc_producer_state)
            acc_producer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        # =====================================================================
        # Epilogue warps (push-first DSMEM reduce + hoisted per-row bias!)
        # =====================================================================
        if warp_idx < self.mma_warp_id:
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(self.num_tmem_alloc_cols, tmem_holding_buf, is_two_cta=False)
            tmem_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(barrier_id=self.tmem_ptr_sync_bar_id, number_of_threads=tmem_threads)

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
            tma_atom_c, bSG_sC, bSG_gC_all = self.epilog_gmem_copy_and_partition(
                epi_tidx, tma_atom_c, tCgC, epi_tile, sC
            )

            bidx, bidy, _ = cute.arch.block_idx()
            tile_m = Int32(bidx)
            tile_n = Int32(bidy)

            if cutlass.const_expr(self.with_epilogue):
                thr_t2r = tiled_copy_t2r.get_slice(epi_tidx)
                tTR_cC_all = thr_t2r.partition_D(
                    cute.flat_divide(fso_tCcC[((None, None), 0, 0, None, None, None)], epi_tile)
                )
                tTR_cC = cute.group_modes(tTR_cC_all[(None, None, None, None, None, tile_m, tile_n, Int32(0))], 3, 5)
                m_total = cute.size(mC_mnl, mode=[0])
                n_total = cute.size(mC_mnl, mode=[1])
                n_vals = cute.size(tTR_rAcc.shape)

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilog_warp_id))
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage, producer_group=c_producer_group
            )

            bSG_gC = cute.group_modes(bSG_gC_all[(None, None, None, tile_m, tile_n, Int32(0))], 1, 3)
            tTR_tAcc = cute.group_modes(
                tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)], 3, 5
            )
            subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
            peer_count = self.split_k_slices - 1
            values_per_thread = self.reduce_values_per_thread
            values_per_peer = self.num_epilogue_threads * values_per_thread
            epilog_threads = 32 * len(self.epilog_warp_id)

            b0 = Float32(0.0)
            b1 = Float32(0.0)
            b2 = Float32(0.0)
            b3 = Float32(0.0)
            rRes_u16 = None
            if cutlass.const_expr(self.with_epilogue):
                # Hoist per-row bias AND owner CTA's residual loads BEFORE acc_pipeline.consumer_wait
                # so Cold-DRAM bias/residual latency overlaps 100% with the MMA K-loop!
                if has_bias != Int32(0):
                    tTR_cC_0 = tTR_cC[(None, None, None, Int32(0))]
                    nb0 = _fso_clamp_index(tTR_cC_0[0][0], m_total)
                    nb1 = _fso_clamp_index(tTR_cC_0[2][0], m_total)
                    nb2 = _fso_clamp_index(tTR_cC_0[n_vals // 2][0], m_total)
                    nb3 = _fso_clamp_index(tTR_cC_0[n_vals // 2 + 2][0], m_total)
                    b0 = _fso_bias_term(fso_bias[(nb0, Int32(0), Int32(0))].to(Float32))
                    b1 = _fso_bias_term(fso_bias[(nb1, Int32(0), Int32(0))].to(Float32))
                    b2 = _fso_bias_term(fso_bias[(nb2, Int32(0), Int32(0))].to(Float32))
                    b3 = _fso_bias_term(fso_bias[(nb3, Int32(0), Int32(0))].to(Float32))
                if cutlass.const_expr(self.num_epilogue_subtiles <= self.split_k_slices):
                    rRes_u16 = cute.make_rmem_tensor(cute.make_layout((n_vals,)), cutlass.BFloat16)
                    if has_res != Int32(0) and cta_rank_in_cluster < Int32(subtile_cnt):
                        tTR_cC_pf = tTR_cC[(None, None, None, cta_rank_in_cluster)]
                        for i in cutlass.range_constexpr(n_vals):
                            c_pf = tTR_cC_pf[i]
                            mi_pf = _fso_clamp_index(c_pf[0], m_total)
                            ni_pf = _fso_clamp_index(c_pf[1], n_total)
                            rRes_u16[i] = fso_res[(mi_pf, ni_pf, Int32(0))]

            acc_pipeline.consumer_wait(acc_consumer_state)

            for epi_phase in cutlass.range_constexpr(2):
                for subtile_idx in cutlass.range(subtile_cnt, unroll_full=not self.with_activation):
                    owner_rank = Int32(subtile_idx % self.split_k_slices)
                    owned_ordinal = Int32(subtile_idx // self.split_k_slices)
                    subtile_mailbox_base = owned_ordinal * peer_count * values_per_peer
                    reduce_mbar_ptr = reduce_full_mbar_ptr + subtile_idx
                    is_owner = cta_rank_in_cluster == owner_rank
                    take_subtile = (cta_rank_in_cluster != owner_rank) if cutlass.const_expr(epi_phase == 0) else is_owner
                    if take_subtile:
                        if k_block_cnt > Int32(0):
                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                        else:
                            tTR_rAcc.fill(Float32(0.0))
                        tRS_rAcc = tiled_copy_r2s.retile(tTR_rAcc)

                        if cutlass.const_expr(epi_phase == 0):
                            peer_slot = cta_rank_in_cluster
                            if cta_rank_in_cluster > owner_rank:
                                peer_slot = cta_rank_in_cluster - Int32(1)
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
                                    owner_rank,
                                )
                        else:
                            if warp_idx == self.epilog_warp_id[0]:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        reduce_mbar_ptr,
                                        peer_count * cute.size(epi_tile[0]) * cute.size(epi_tile[1]) * 4,
                                    )
                            cute.arch.mbarrier_wait(reduce_mbar_ptr, phase=0)

                            for peer_slot in cutlass.range_constexpr(peer_count):
                                peer_base = subtile_mailbox_base + peer_slot * values_per_peer
                                for value_idx in cutlass.range_constexpr(values_per_thread):
                                    mailbox_idx = (
                                        peer_base
                                        + (value_idx // 4) * (self.num_epilogue_threads * 4)
                                        + epi_tidx * 4
                                        + (value_idx % 4)
                                    )
                                    tRS_rAcc[value_idx] = tRS_rAcc[value_idx] + reduce_mailbox[mailbox_idx]

                            if cutlass.const_expr(self.with_epilogue):
                                tTR_cC_sub = tTR_cC[(None, None, None, subtile_idx)]
                                if has_bias != Int32(0):
                                    b_vals = (b0, b1, b2, b3)
                                    for i in cutlass.range_constexpr(n_vals):
                                        bslot = ((i >> 1) & 1) + (2 if i >= (n_vals // 2) else 0)
                                        tTR_rAcc[i] = _fso_add_rn(tTR_rAcc[i], b_vals[bslot])
                                if cutlass.const_expr(self.with_activation):
                                    if act_kind == Int32(1):
                                        for i in cutlass.range_constexpr(0, n_vals, 2):
                                            tTR_rAcc[i], tTR_rAcc[i + 1] = gelu_erf_pair_f32x2(
                                                tTR_rAcc[i], tTR_rAcc[i + 1]
                                            )
                                if has_res != Int32(0):
                                    if cutlass.const_expr(self.num_epilogue_subtiles <= self.split_k_slices):
                                        for i in cutlass.range_constexpr(n_vals):
                                            tTR_rAcc[i] = _fso_add_rn(tTR_rAcc[i], rRes_u16[i].to(Float32))
                                    else:
                                        for i in cutlass.range_constexpr(n_vals):
                                            c = tTR_cC_sub[i]
                                            mi = _fso_clamp_index(c[0], m_total)
                                            ni = _fso_clamp_index(c[1], n_total)
                                            tTR_rAcc[i] = _fso_add_rn(tTR_rAcc[i], fso_res[(mi, ni, Int32(0))].to(Float32))
                                acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load().to(self.c_dtype)
                            else:
                                acc_vec = tRS_rAcc.load().to(self.c_dtype)

                            tRS_rC.store(acc_vec)
                            c_buffer = owned_ordinal % self.num_c_stage
                            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                            cute.arch.fence_proxy("async.shared", space="cta")
                            if warp_idx == self.epilog_warp_id[0]:
                                cute.arch.cp_async_bulk_wait_group(self.num_c_stage - 2, read=True)
                            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                            if warp_idx == self.epilog_warp_id[0]:
                                cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                                c_pipeline.producer_commit()

            with cute.arch.elect_one():
                acc_pipeline.consumer_release(acc_consumer_state)
            acc_consumer_state.advance()

            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.dealloc_tmem(acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=False)
            c_pipeline.producer_tail()

        # Cluster-wide exit barrier ONLY needed when subtile_cnt < split_k (non-owner CTAs exit early).
        if cutlass.const_expr(self.num_epilogue_subtiles < self.split_k_slices):
            cute.arch.cluster_arrive_relaxed(aligned=True)
            cute.arch.cluster_wait()


# =============================================================================
# 2. Persistent Swap-AB Kernel (wide-N decode, exact-divisor grid, 2-SM wide-token)
# =============================================================================
class Sm100SwapABPersistentGemm(_Sm100BlockScaledGemmCommon):
    """Peak-MBU persistent swap-AB MXFP8 GEMM (1-SM 128x{8,16,32,64} & 2-SM 256x{64,128})."""

    MMA_INST_BITS_K = 256

    def __init__(
        self,
        mma_tiler_mn: Tuple[int, int] = (128, 16),
        cluster_shape_mn: Tuple[int, int] = (1, 1),
        mma_inst_tile_k: int = 4,
        with_epilogue: bool = False,
        enable_pdl: bool = True,
        fp4_weights: bool = False,
        use_l2_policy: bool = True,
    ):
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.use_2cta_instrs = mma_tiler_mn[0] == 256
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.mma_inst_tile_k = int(mma_inst_tile_k)
        self.cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        self.occupancy = 1

        self.with_epilogue = bool(with_epilogue)
        self.enable_pdl = bool(enable_pdl)
        self.fp4_weights = bool(fp4_weights)
        self.use_l2_policy = bool(use_l2_policy)
        self._fso_set_epilogue((True, 1, True) if with_epilogue else None)
        self._fso_set_weights_first(False, None)

        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * 6

        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3

        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = 512

    def _setup_attributes(self):
        # U4_UNPACK_U8 TMA writes one byte per E2M1 element in shared memory.
        # The transaction size below still counts the packed bytes fetched.
        self.a_smem_dtype = cutlass.Uint8 if self.fp4_weights else self.a_dtype
        self.mma_inst_shape_mnk = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            self.MMA_INST_BITS_K // self.a_smem_dtype.width,
        )
        self.mma_inst_shape_mnk_sfb = (
            self.mma_inst_shape_mnk[0] // (2 if self.use_2cta_instrs else 1),
            cute.round_up(self.mma_inst_shape_mnk[1], 128),
            self.mma_inst_shape_mnk[2],
        )
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
        self.mma_tiler = (
            self.mma_inst_shape_mnk[0],
            self.mma_inst_shape_mnk[1],
            self.mma_inst_shape_mnk[2] * self.mma_inst_tile_k,
        )
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mnk_sfb[0],
            self.mma_inst_shape_mnk_sfb[1],
            self.mma_inst_shape_mnk_sfb[2] * self.mma_inst_tile_k,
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

        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, self.use_2cta_instrs, self.c_layout, self.c_dtype
        )
        self.epi_tile_n = cute.size(self.epi_tile[1])
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = self._compute_stages(
            tiled_mma, self.mma_tiler, self.a_smem_dtype, self.a_major_mode,
            self.b_dtype, self.b_major_mode, self.epi_tile, self.c_dtype,
            self.c_layout, self.sf_dtype, self.sf_vec_size,
            self.smem_capacity, self.occupancy, (1024 if self.cta_tile_shape_mnk[1] >= 64 else 2048),
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_smem_dtype, self.num_ab_stage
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

        self.overlapping_accum = False
        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn) * self.mma_inst_tile_k
        self.num_sfb_tmem_cols = (self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn) * self.mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[1] * self.num_acc_stage

    @cute.jit
    def aot_entry(
        self,
        mW: cute.Tensor,          # [N, K] fp8_e4m3fn or [N, K/2] packed e2m1
        mX: cute.Tensor,          # [M, K] fp8_e4m3fn
        mY: cute.Tensor,          # [M, N] bf16 row-major
        mSFW_u8: cute.Tensor,     # 1-D uint8
        mSFX_u8: cute.Tensor,     # 1-D uint8
        mBias: cute.Tensor,       # [N] bf16 (or dummy [1])
        mRes: cute.Tensor,        # [M, N] bf16 (or dummy [1, 1])
        has_bias: Int32,
        has_res: Int32,
        act_kind: Int32,
        wf_stages: Int32,
        max_active_clusters: Int32,
        pdl: Int32,
        stream: cuda.CUstream,
    ):
        n_w = cute.size(mW, mode=[0])
        k = cute.size(mX, mode=[1])
        m_tok = cute.size(mX, mode=[0])
        l = 1

        w_iter = (
            cute.recast_ptr(mW.iterator, dtype=cutlass.Float4E2M1FN)
            if cutlass.const_expr(self.fp4_weights)
            else mW.iterator
        )
        a_tensor = cute.make_tensor(w_iter, layout=cute.make_ordered_layout((n_w, k, l), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(mX.iterator, layout=cute.make_ordered_layout((m_tok, k, l), order=(1, 0, 2)))
        c_tensor = cute.make_tensor(mY.iterator, layout=cute.make_ordered_layout((n_w, m_tok, l), order=(0, 1, 2)))

        self.a_dtype = cutlass.Float4E2M1FN if self.fp4_weights else cutlass.Float8E4M3FN
        self.b_dtype = cutlass.Float8E4M3FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.c_dtype = cutlass.BFloat16
        self.a_major_mode = utils.LayoutEnum.from_tensor(a_tensor).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b_tensor).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c_tensor)

        self._setup_attributes()

        a_sf_ptr = cute.recast_ptr(mSFW_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        b_sf_ptr = cute.recast_ptr(mSFX_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        sfa_tensor = cute.make_tensor(a_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, 32))
        sfb_tensor = cute.make_tensor(b_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(b_tensor.shape, 32))

        bias_tensor = None
        res_tensor = None
        if cutlass.const_expr(self.with_epilogue):
            bias_tensor = cute.make_tensor(mBias.iterator, layout=cute.make_layout((n_w, m_tok, l), stride=(1, 0, 0)))
            res_tensor = cute.make_tensor(mRes.iterator, layout=cute.make_ordered_layout((n_w, m_tok, l), order=(0, 1, 2)))

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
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
            sC: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, cute.cosize(self.c_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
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

        if Int32(m_tok) > Int32(0) and Int32(n_w) > Int32(0) and Int32(k) > Int32(0):
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a_tensor, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
                internal_type=(cutlass.Uint8 if cutlass.const_expr(self.fp4_weights) else None),
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, b_tensor, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
            )
            tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
                sfa_op, sfa_tensor, sfa_smem_layout, self.mma_tiler, tiled_mma,
                self.cluster_layout_vmnk.shape, internal_type=cutlass.Uint16,
            )
            tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
                sfb_op, sfb_tensor, sfb_smem_layout, self.mma_tiler_sfb, tiled_mma_sfb,
                self.cluster_layout_sfb_vmnk.shape, internal_type=cutlass.Uint16,
            )

            epi_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), c_tensor, epi_smem_layout, self.epi_tile
            )

            c_shape = cute.slice_(self.cta_tile_shape_mnk, (None, None, 0))
            gc = cute.zipped_divide(c_tensor, tiler=c_shape)
            num_ctas_mnl = gc[(0, (None, None, None))].shape
            tile_sched_params = utils.PersistentTileSchedulerParams(
                num_ctas_mnl, (*self.cluster_shape_mn, 1), swizzle_size=1, raster_along_m=True
            )
            grid = utils.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)

            if pdl != Int32(0):
                self.kernel_persistent(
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
                    self.cluster_layout_vmnk,
                    self.cluster_layout_sfb_vmnk,
                    self.a_smem_layout_staged,
                    self.b_smem_layout_staged,
                    self.sfa_smem_layout_staged,
                    self.sfb_smem_layout_staged,
                    self.c_smem_layout_staged,
                    self.epi_tile,
                    tile_sched_params,
                    bias_tensor,
                    res_tensor,
                    has_bias,
                    has_res,
                    act_kind,
                    wf_stages,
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
                self.kernel_persistent(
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
                    self.cluster_layout_vmnk,
                    self.cluster_layout_sfb_vmnk,
                    self.a_smem_layout_staged,
                    self.b_smem_layout_staged,
                    self.sfa_smem_layout_staged,
                    self.sfb_smem_layout_staged,
                    self.c_smem_layout_staged,
                    self.epi_tile,
                    tile_sched_params,
                    bias_tensor,
                    res_tensor,
                    has_bias,
                    has_res,
                    act_kind,
                    wf_stages,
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
    def kernel_persistent(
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
        c_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        fso_bias: Optional[cute.Tensor],
        fso_res: Optional[cute.Tensor],
        has_bias: Int32,
        has_res: Int32,
        act_kind: Int32,
        wf_stages: Int32,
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
            cpasync.prefetch_descriptor(tma_atom_c)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        num_acc_consumers = len(self.epilog_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_acc_consumers),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilog_warp_id)),
        )
        epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=self.epilog_sync_bar_id,
            num_threads=32 * len(self.epilog_warp_id),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )

        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        sC = storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)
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

        thr_mma = tiled_mma.get_slice(block_in_cluster_coord_vmnk[0])
        thr_mma_sfb = tiled_mma_sfb.get_slice(block_in_cluster_coord_sfb_vmnk[0])
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        fso_tCcC = None
        if cutlass.const_expr(self.with_epilogue):
            fso_tCcC = self._fso_epi_partition_mma(thr_mma, mC_mnl)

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

        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        if cutlass.const_expr(self.cta_tile_shape_mnk[1] < 64):
            if warp_idx != self.tma_warp_id and pdl != Int32(0):
                griddepcontrol_wait()

        # =====================================================================
        # TMA load warp
        # =====================================================================
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            w_pol = (
                (_tma_l2_evict_first() if Int32(cute.size(gC_mnl, mode=[3])) <= Int32(1) else _tma_l2_evict_normal())
                if cutlass.const_expr(self.use_l2_policy)
                else None
            )
            x_pol = _tma_l2_evict_last() if cutlass.const_expr(self.use_l2_policy) else None

            if work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_m = cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape)
                mma_n = cur_tile_coord[1]
                mma_l = cur_tile_coord[2]
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    slice_n = Int32(mma_n) >> Int32(1)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 32):
                    slice_n = Int32(mma_n) >> Int32(2)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 16):
                    slice_n = Int32(mma_n) >> Int32(3)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 8):
                    slice_n = Int32(mma_n) >> Int32(4)
                else:
                    slice_n = mma_n

                tAgA_s = tAgA[(None, mma_m, None, mma_l)]
                tBgB_s = tBgB[(None, mma_n, None, mma_l)]
                tAgSFA_s = tAgSFA[(None, mma_m, None, mma_l)]
                tBgSFB_s = tBgSFB[(None, slice_n, None, mma_l)]

                pre = wf_stages
                if pre > k_tile_cnt:
                    pre = k_tile_cnt
                if pre > Int32(self.num_ab_stage - 1):
                    pre = Int32(self.num_ab_stage - 1)
                if pre < Int32(0):
                    pre = Int32(0)

                ab_producer_state.reset_count()
                act_state = ab_producer_state.clone()
                peek = Boolean(1)
                if ab_producer_state.count < pre:
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                for _k in cutlass.range(0, pre, 1, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state, peek)
                    kb = ab_producer_state.count
                    st = ab_producer_state.index
                    bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask, cache_policy=w_pol)
                    cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask, cache_policy=w_pol)
                    ab_producer_state.advance()
                    peek = Boolean(1)
                    if ab_producer_state.count < pre:
                        peek = ab_pipeline.producer_try_acquire(ab_producer_state)

                if pdl != Int32(0):
                    griddepcontrol_wait()

                for _k in cutlass.range(0, pre, 1, unroll=1):
                    kb = act_state.count
                    st = act_state.index
                    bar = ab_pipeline.producer_get_barrier(act_state)
                    cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask, cache_policy=x_pol)
                    cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask, cache_policy=x_pol)
                    act_state.advance()

                peek = Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                for _k in cutlass.range(pre, k_tile_cnt, 1, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state, peek)
                    kb = ab_producer_state.count
                    st = ab_producer_state.index
                    bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask, cache_policy=w_pol)
                    cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask, cache_policy=x_pol)
                    cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask, cache_policy=w_pol)
                    cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask, cache_policy=x_pol)
                    ab_producer_state.advance()
                    peek = Boolean(1)
                    if ab_producer_state.count < k_tile_cnt:
                        peek = ab_pipeline.producer_try_acquire(ab_producer_state)

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            else:
                if pdl != Int32(0):
                    griddepcontrol_wait()

            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_m = cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape)
                mma_n = cur_tile_coord[1]
                mma_l = cur_tile_coord[2]
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    slice_n = Int32(mma_n) >> Int32(1)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 32):
                    slice_n = Int32(mma_n) >> Int32(2)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 16):
                    slice_n = Int32(mma_n) >> Int32(3)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 8):
                    slice_n = Int32(mma_n) >> Int32(4)
                else:
                    slice_n = mma_n

                tAgA_s = tAgA[(None, mma_m, None, mma_l)]
                tBgB_s = tBgB[(None, mma_n, None, mma_l)]
                tAgSFA_s = tAgSFA[(None, mma_m, None, mma_l)]
                tBgSFB_s = tBgSFB[(None, slice_n, None, mma_l)]

                ab_producer_state.reset_count()
                peek = Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                for _k in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state, peek)
                    kb = ab_producer_state.count
                    st = ab_producer_state.index
                    bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask, cache_policy=w_pol)
                    cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask, cache_policy=x_pol)
                    cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask, cache_policy=w_pol)
                    cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask, cache_policy=x_pol)
                    ab_producer_state.advance()
                    peek = Boolean(1)
                    if ab_producer_state.count < k_tile_cnt:
                        peek = ab_pipeline.producer_try_acquire(ab_producer_state)

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            if pdl != Int32(0):
                griddepcontrol_launch_dependents()
            ab_pipeline.producer_tail(ab_producer_state)

        # =====================================================================
        # MMA warp
        # =====================================================================
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            if cutlass.const_expr(self.cta_tile_shape_mnk[1] >= 64):
                if pdl != Int32(0):
                    griddepcontrol_wait()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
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

            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)
            if cutlass.const_expr(self.cta_tile_shape_mnk[1] < 64):
                sSFB_u32 = cute.make_tensor(
                    cute.recast_ptr(sSFB.iterator, dtype=cutlass.Uint32),
                    cute.make_layout((cute.cosize(sfb_smem_layout_staged) // 4,)),
                )
                lane_mma = Int32(cute.arch.lane_idx())

            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            num_kphases = cute.size(tCrA, mode=[2])

            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_n = cur_tile_coord[1]
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]

                ab_consumer_state.reset_count()
                peek = Boolean(1)
                if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)

                tCtSFB_mma = tCtSFB
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    offset = (Int32(mma_n) & Int32(1)) << Int32(1)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] < 64):
                    mma_n_i32 = Int32(mma_n)
                    if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 32):
                        need_sfb_shift = (mma_n_i32 & Int32(3)) != Int32(0)
                        sfb_col_off = mma_n_i32 & Int32(3)
                        sfb_sub_row = Int32(0)
                    elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 16):
                        need_sfb_shift = (mma_n_i32 & Int32(7)) != Int32(0)
                        sfb_col_off = (mma_n_i32 >> Int32(1)) & Int32(3)
                        sfb_sub_row = (mma_n_i32 & Int32(1)) << Int32(4)
                    else:
                        need_sfb_shift = (mma_n_i32 & Int32(15)) != Int32(0)
                        sfb_col_off = (mma_n_i32 >> Int32(2)) & Int32(3)
                        sfb_sub_row = (mma_n_i32 & Int32(3)) << Int32(3)
                    sfb_src_r = (lane_mma + sfb_sub_row) & Int32(31)

                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for _k in range(k_tile_cnt):
                    if is_leader_cta:
                        ab_pipeline.consumer_wait(ab_consumer_state, peek)
                        s2t_stage = (None, None, None, None, ab_consumer_state.index)
                        cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[s2t_stage], tCtSFA_s2t)
                        if cutlass.const_expr(self.cta_tile_shape_mnk[1] < 64):
                            if need_sfb_shift:
                                for ksf in cutlass.range_constexpr(self.mma_inst_tile_k // 4):
                                    blk_base = (
                                        ab_consumer_state.index * Int32(self.mma_inst_tile_k // 4) + Int32(ksf)
                                    ) * Int32(128)
                                    sf_val = sSFB_u32[blk_base + (sfb_src_r << Int32(2)) + sfb_col_off]
                                    cute.arch.sync_warp()
                                    sSFB_u32[blk_base + (lane_mma << Int32(2))] = sf_val
                                cute.arch.sync_warp()
                                cute.arch.fence_proxy("async.shared", space="cta")
                        cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[s2t_stage], tCtSFB_s2t)
                        for kphase_idx in cutlass.range_constexpr(num_kphases):
                            kphase_coord = (None, None, kphase_idx, ab_consumer_state.index)
                            sf_kphase = (None, None, kphase_idx)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_kphase].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_mma[sf_kphase].iterator)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kphase_coord], tCrB[kphase_coord], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_consumer_state)
                        ab_consumer_state.advance()
                        peek = Boolean(1)
                        if ab_consumer_state.count < k_tile_cnt:
                            peek = ab_pipeline.consumer_try_wait(ab_consumer_state)

                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            acc_pipeline.producer_tail(acc_producer_state)

        # =====================================================================
        # Epilogue warps (hoisted per-row bias + early acc release!)
        # =====================================================================
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            if cutlass.const_expr(self.cta_tile_shape_mnk[1] >= 64):
                if pdl != Int32(0):
                    griddepcontrol_wait()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            epi_tidx = tidx
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgC, epi_tile, use_2cta_instrs
            )
            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            tiled_copy_r2s, tRS_rC, tRS_sC = self.epilog_smem_copy_and_partition(
                tiled_copy_t2r, tTR_rC, epi_tidx, sC
            )
            tma_atom_c, bSG_sC, bSG_gC_all = self.epilog_gmem_copy_and_partition(
                epi_tidx, tma_atom_c, tCgC, epi_tile, sC
            )

            if cutlass.const_expr(self.with_epilogue):
                thr_t2r = tiled_copy_t2r.get_slice(epi_tidx)
                tTR_cC_all = thr_t2r.partition_D(
                    cute.flat_divide(fso_tCcC[((None, None), 0, 0, None, None, None)], epi_tile)
                )
                m_total = cute.size(mC_mnl, mode=[0])
                n_total = cute.size(mC_mnl, mode=[1])
                n_vals = cute.size(tTR_rAcc.shape)

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilog_warp_id))
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage, producer_group=c_producer_group
            )

            epi_tiles_executed = Int32(0)
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_coord = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                bSG_gC = cute.group_modes(bSG_gC_all[(None, None, None, *mma_coord)], 1, 3)
                tTR_tAcc = cute.group_modes(
                    tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)], 3, 5
                )
                if cutlass.const_expr(self.with_epilogue):
                    tTR_cC = cute.group_modes(tTR_cC_all[(None, None, None, None, None, *mma_coord)], 3, 5)
                    # Swap-AB C is M-major -> Ld16x256bOp spans 4 distinct weight rows {n0, n0+8, n0+16, n0+24}
                    # across every subtile. Hoist all 4 bias scalars ONCE per tile!
                    b0 = Float32(0.0)
                    b1 = Float32(0.0)
                    b2 = Float32(0.0)
                    b3 = Float32(0.0)
                    if has_bias != Int32(0):
                        tTR_cC_0 = tTR_cC[(None, None, None, Int32(0))]
                        nb0 = _fso_clamp_index(tTR_cC_0[0][0], m_total)
                        nb1 = _fso_clamp_index(tTR_cC_0[2][0], m_total)
                        nb2 = _fso_clamp_index(tTR_cC_0[n_vals // 2][0], m_total)
                        nb3 = _fso_clamp_index(tTR_cC_0[n_vals // 2 + 2][0], m_total)
                        b0 = _fso_bias_term(fso_bias[(nb0, Int32(0), Int32(0))].to(Float32))
                        b1 = _fso_bias_term(fso_bias[(nb1, Int32(0), Int32(0))].to(Float32))
                        b2 = _fso_bias_term(fso_bias[(nb2, Int32(0), Int32(0))].to(Float32))
                        b3 = _fso_bias_term(fso_bias[(nb3, Int32(0), Int32(0))].to(Float32))

                acc_pipeline.consumer_wait(acc_consumer_state)
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                num_prev_subtiles = epi_tiles_executed * Int32(subtile_cnt)

                for subtile_idx in cutlass.range(subtile_cnt):
                    cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                    if subtile_idx == subtile_cnt - 1:
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()

                    if cutlass.const_expr(self.with_epilogue):
                        tTR_cC_sub = tTR_cC[(None, None, None, subtile_idx)]
                        if has_bias != Int32(0):
                            b_vals = (b0, b1, b2, b3)
                            for i in cutlass.range_constexpr(n_vals):
                                bslot = ((i >> 1) & 1) + (2 if i >= (n_vals // 2) else 0)
                                tTR_rAcc[i] = _fso_add_rn(tTR_rAcc[i], b_vals[bslot])
                        if act_kind == Int32(1):
                            for i in cutlass.range_constexpr(0, n_vals, 2):
                                tTR_rAcc[i], tTR_rAcc[i + 1] = gelu_erf_pair_f32x2(
                                    tTR_rAcc[i], tTR_rAcc[i + 1]
                                )
                        if has_res != Int32(0):
                            for i in cutlass.range_constexpr(n_vals):
                                c = tTR_cC_sub[i]
                                mi = _fso_clamp_index(c[0], m_total)
                                ni = _fso_clamp_index(c[1], n_total)
                                tTR_rAcc[i] = _fso_add_rn(tTR_rAcc[i], fso_res[(mi, ni, Int32(0))].to(Float32))
                        acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load().to(self.c_dtype)
                    else:
                        acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load().to(self.c_dtype)

                    tRS_rC.store(acc_vec)
                    c_buffer = (num_prev_subtiles + Int32(subtile_idx)) % Int32(self.num_c_stage)
                    cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    if cutlass.const_expr(self.cta_tile_shape_mnk[1] >= 64 and self.num_c_stage == 2):
                        epilog_sync_barrier.arrive_and_wait()
                        if warp_idx == self.epilog_warp_id[0]:
                            cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                            c_pipeline.producer_commit()
                            c_pipeline.producer_acquire()
                        epilog_sync_barrier.arrive_and_wait()
                    else:
                        if warp_idx == self.epilog_warp_id[0]:
                            cute.arch.cp_async_bulk_wait_group(self.num_c_stage - 2, read=True)
                        epilog_sync_barrier.arrive_and_wait()
                        if warp_idx == self.epilog_warp_id[0]:
                            cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                            c_pipeline.producer_commit()

                epi_tiles_executed = epi_tiles_executed + Int32(1)
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            if cutlass.const_expr(self.cta_tile_shape_mnk[1] >= 64):
                epilog_sync_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(acc_tmem_ptr)
                c_pipeline.producer_tail()
            else:
                c_pipeline.producer_tail()
                tmem.relinquish_alloc_permit()
                tmem.free(acc_tmem_ptr)


# =============================================================================
# AOT Entry Builders
# =============================================================================
def make_splitk_entry(
    mma_tiler_mn: Tuple[int, int],
    split_k_slices: int,
    mma_inst_tile_k: int = 4,
    with_epilogue: bool = False,
    with_activation: bool = True,
    fp4_weights: bool = False,
    name: Optional[str] = None,
):
    gemm = Sm100SwapABSplitKGemm(
        fp4_weights=fp4_weights,
        mma_tiler_mn=mma_tiler_mn,
        split_k_slices=split_k_slices,
        mma_inst_tile_k=mma_inst_tile_k,
        with_epilogue=with_epilogue,
        with_activation=with_activation,
    )

    @cute.jit
    def entry(
        mW: cute.Tensor,
        mX: cute.Tensor,
        mY: cute.Tensor,
        mSFW_u8: cute.Tensor,
        mSFX_u8: cute.Tensor,
        mBias: cute.Tensor,
        mRes: cute.Tensor,
        has_bias: Int32,
        has_res: Int32,
        act_kind: Int32,
        wf_stages: Int32,
        pdl: Int32,
        stream: cuda.CUstream,
    ):
        gemm.aot_entry(
            mW, mX, mY, mSFW_u8, mSFX_u8, mBias, mRes,
            has_bias, has_res, act_kind, wf_stages, pdl, stream,
        )

    if name is not None:
        if hasattr(entry, "_func"):
            entry._func.__name__ = name
            entry._func.__qualname__ = name
        entry.__name__ = name
        entry.__qualname__ = name
    return entry


def make_persistent_entry(
    mma_tiler_mn: Tuple[int, int],
    cluster_shape_mn: Tuple[int, int] = (1, 1),
    mma_inst_tile_k: int = 4,
    with_epilogue: bool = False,
    use_l2_policy: bool = True,
    fp4_weights: bool = False,
    name: Optional[str] = None,
):
    gemm = Sm100SwapABPersistentGemm(
        fp4_weights=fp4_weights,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        mma_inst_tile_k=mma_inst_tile_k,
        with_epilogue=with_epilogue,
        use_l2_policy=use_l2_policy,
    )

    @cute.jit
    def entry(
        mW: cute.Tensor,
        mX: cute.Tensor,
        mY: cute.Tensor,
        mSFW_u8: cute.Tensor,
        mSFX_u8: cute.Tensor,
        mBias: cute.Tensor,
        mRes: cute.Tensor,
        has_bias: Int32,
        has_res: Int32,
        act_kind: Int32,
        wf_stages: Int32,
        max_active_clusters: Int32,
        pdl: Int32,
        stream: cuda.CUstream,
    ):
        gemm.aot_entry(
            mW, mX, mY, mSFW_u8, mSFX_u8, mBias, mRes,
            has_bias, has_res, act_kind, wf_stages, max_active_clusters, pdl, stream,
        )

    if name is not None:
        if hasattr(entry, "_func"):
            entry._func.__name__ = name
            entry._func.__qualname__ = name
        entry.__name__ = name
        entry.__qualname__ = name
    return entry


# =============================================================================
# Production AOT Decode / Narrow-N Swap-AB Entries (Pareto-optimal set)
# =============================================================================
# In-cluster DSMEM Split-K (s2, s4 — identity + unified epilogue)
sm100_sk_128x8_s2_id = make_splitk_entry((128, 8), 2, with_epilogue=False, name="sm100_sk_128x8_s2_id")
sm100_sk_128x8_s4_id = make_splitk_entry((128, 8), 4, with_epilogue=False, name="sm100_sk_128x8_s4_id")
sm100_sk_128x16_s2_id = make_splitk_entry((128, 16), 2, with_epilogue=False, name="sm100_sk_128x16_s2_id")
sm100_sk_128x16_s4_id = make_splitk_entry((128, 16), 4, with_epilogue=False, name="sm100_sk_128x16_s4_id")
sm100_sk_128x32_s2_id = make_splitk_entry((128, 32), 2, with_epilogue=False, name="sm100_sk_128x32_s2_id")
sm100_sk_128x32_s4_id = make_splitk_entry((128, 32), 4, with_epilogue=False, name="sm100_sk_128x32_s4_id")
sm100_sk_128x64_s2_id = make_splitk_entry((128, 64), 2, with_epilogue=False, name="sm100_sk_128x64_s2_id")
sm100_sk_128x64_s4_id = make_splitk_entry((128, 64), 4, with_epilogue=False, name="sm100_sk_128x64_s4_id")

sm100_sk_128x8_s2_epi = make_splitk_entry((128, 8), 2, with_epilogue=True, name="sm100_sk_128x8_s2_epi")
sm100_sk_128x8_s4_epi = make_splitk_entry((128, 8), 4, with_epilogue=True, name="sm100_sk_128x8_s4_epi")
sm100_sk_128x16_s2_epi = make_splitk_entry((128, 16), 2, with_epilogue=True, name="sm100_sk_128x16_s2_epi")
sm100_sk_128x16_s4_epi = make_splitk_entry((128, 16), 4, with_epilogue=True, name="sm100_sk_128x16_s4_epi")
sm100_sk_128x32_s2_epi = make_splitk_entry((128, 32), 2, with_epilogue=True, name="sm100_sk_128x32_s2_epi")
sm100_sk_128x32_s4_epi = make_splitk_entry((128, 32), 4, with_epilogue=True, name="sm100_sk_128x32_s4_epi")
sm100_sk_128x64_s2_epi = make_splitk_entry((128, 64), 2, with_epilogue=True, name="sm100_sk_128x64_s2_epi")
sm100_sk_128x64_s4_epi = make_splitk_entry((128, 64), 4, with_epilogue=True, name="sm100_sk_128x64_s4_epi")
sm100_sk_128x64_s2_biasres = make_splitk_entry((128, 64), 2, with_epilogue=True, with_activation=False, name="sm100_sk_128x64_s2_biasres")
sm100_sk_128x64_s4_biasres = make_splitk_entry((128, 64), 4, with_epilogue=True, with_activation=False, name="sm100_sk_128x64_s4_biasres")

# Persistent Swap-AB (1-SM wide-N decode & short-K)
sm100_sp_128x8_id = make_persistent_entry((128, 8), (1, 1), with_epilogue=False, name="sm100_sp_128x8_id")
sm100_sp_128x16_id = make_persistent_entry((128, 16), (1, 1), with_epilogue=False, name="sm100_sp_128x16_id")
sm100_sp_128x32_id = make_persistent_entry((128, 32), (1, 1), with_epilogue=False, name="sm100_sp_128x32_id")
sm100_sp_128x64_id = make_persistent_entry((128, 64), (1, 1), with_epilogue=False, use_l2_policy=False, name="sm100_sp_128x64_id")

sm100_sp_128x8_epi = make_persistent_entry((128, 8), (1, 1), with_epilogue=True, name="sm100_sp_128x8_epi")
sm100_sp_128x16_epi = make_persistent_entry((128, 16), (1, 1), with_epilogue=True, name="sm100_sp_128x16_epi")
sm100_sp_128x32_epi = make_persistent_entry((128, 32), (1, 1), with_epilogue=True, name="sm100_sp_128x32_epi")
sm100_sp_128x64_epi = make_persistent_entry((128, 64), (1, 1), with_epilogue=True, use_l2_policy=False, name="sm100_sp_128x64_epi")

# Persistent Swap-AB (2-SM cluster(2,1) 64-tok & 128-tok — shares activations across 256 weight rows)
sm100_sp_256x64_c2x1_id = make_persistent_entry((256, 64), (2, 1), with_epilogue=False, use_l2_policy=False, name="sm100_sp_256x64_c2x1_id")
sm100_sp_256x64_c2x1_epi = make_persistent_entry((256, 64), (2, 1), with_epilogue=True, use_l2_policy=False, name="sm100_sp_256x64_c2x1_epi")
sm100_sp_256x128_c2x1_id = make_persistent_entry((256, 128), (2, 1), with_epilogue=False, use_l2_policy=False, name="sm100_sp_256x128_c2x1_id")
sm100_sp_256x128_c2x1_epi = make_persistent_entry((256, 128), (2, 1), with_epilogue=True, use_l2_policy=False, name="sm100_sp_256x128_c2x1_epi")

# MXFP4A8 (FP4 weights via TMA U4_UNPACK_U8 x FP8 activations via tcgen05 kind::mxf8f6f4)
sm100_sk_128x8_s2_id_fp4 = make_splitk_entry((128, 8), 2, with_epilogue=False, fp4_weights=True, name="sm100_sk_128x8_s2_id_fp4")
sm100_sk_128x8_s4_id_fp4 = make_splitk_entry((128, 8), 4, with_epilogue=False, fp4_weights=True, name="sm100_sk_128x8_s4_id_fp4")
sm100_sk_128x16_s2_id_fp4 = make_splitk_entry((128, 16), 2, with_epilogue=False, fp4_weights=True, name="sm100_sk_128x16_s2_id_fp4")
sm100_sk_128x16_s4_id_fp4 = make_splitk_entry((128, 16), 4, with_epilogue=False, fp4_weights=True, name="sm100_sk_128x16_s4_id_fp4")
sm100_sk_128x32_s2_id_fp4 = make_splitk_entry((128, 32), 2, with_epilogue=False, fp4_weights=True, name="sm100_sk_128x32_s2_id_fp4")
sm100_sk_128x32_s4_id_fp4 = make_splitk_entry((128, 32), 4, with_epilogue=False, fp4_weights=True, name="sm100_sk_128x32_s4_id_fp4")
sm100_sk_128x64_s2_id_fp4 = make_splitk_entry((128, 64), 2, with_epilogue=False, fp4_weights=True, name="sm100_sk_128x64_s2_id_fp4")
sm100_sk_128x64_s4_id_fp4 = make_splitk_entry((128, 64), 4, with_epilogue=False, fp4_weights=True, name="sm100_sk_128x64_s4_id_fp4")

sm100_sk_128x8_s2_epi_fp4 = make_splitk_entry((128, 8), 2, with_epilogue=True, fp4_weights=True, name="sm100_sk_128x8_s2_epi_fp4")
sm100_sk_128x8_s4_epi_fp4 = make_splitk_entry((128, 8), 4, with_epilogue=True, fp4_weights=True, name="sm100_sk_128x8_s4_epi_fp4")
sm100_sk_128x16_s2_epi_fp4 = make_splitk_entry((128, 16), 2, with_epilogue=True, fp4_weights=True, name="sm100_sk_128x16_s2_epi_fp4")
sm100_sk_128x16_s4_epi_fp4 = make_splitk_entry((128, 16), 4, with_epilogue=True, fp4_weights=True, name="sm100_sk_128x16_s4_epi_fp4")
sm100_sk_128x32_s2_epi_fp4 = make_splitk_entry((128, 32), 2, with_epilogue=True, fp4_weights=True, name="sm100_sk_128x32_s2_epi_fp4")
sm100_sk_128x32_s4_epi_fp4 = make_splitk_entry((128, 32), 4, with_epilogue=True, fp4_weights=True, name="sm100_sk_128x32_s4_epi_fp4")
sm100_sk_128x64_s2_epi_fp4 = make_splitk_entry((128, 64), 2, with_epilogue=True, fp4_weights=True, name="sm100_sk_128x64_s2_epi_fp4")
sm100_sk_128x64_s4_epi_fp4 = make_splitk_entry((128, 64), 4, with_epilogue=True, fp4_weights=True, name="sm100_sk_128x64_s4_epi_fp4")

sm100_sp_128x8_id_fp4 = make_persistent_entry((128, 8), (1, 1), with_epilogue=False, fp4_weights=True, name="sm100_sp_128x8_id_fp4")
sm100_sp_128x16_id_fp4 = make_persistent_entry((128, 16), (1, 1), with_epilogue=False, fp4_weights=True, name="sm100_sp_128x16_id_fp4")
sm100_sp_128x32_id_fp4 = make_persistent_entry((128, 32), (1, 1), with_epilogue=False, fp4_weights=True, name="sm100_sp_128x32_id_fp4")
sm100_sp_128x64_id_fp4 = make_persistent_entry((128, 64), (1, 1), with_epilogue=False, fp4_weights=True, name="sm100_sp_128x64_id_fp4")

sm100_sp_128x8_epi_fp4 = make_persistent_entry((128, 8), (1, 1), with_epilogue=True, fp4_weights=True, name="sm100_sp_128x8_epi_fp4")
sm100_sp_128x16_epi_fp4 = make_persistent_entry((128, 16), (1, 1), with_epilogue=True, fp4_weights=True, name="sm100_sp_128x16_epi_fp4")
sm100_sp_128x32_epi_fp4 = make_persistent_entry((128, 32), (1, 1), with_epilogue=True, fp4_weights=True, name="sm100_sp_128x32_epi_fp4")
sm100_sp_128x64_epi_fp4 = make_persistent_entry((128, 64), (1, 1), with_epilogue=True, fp4_weights=True, name="sm100_sp_128x64_epi_fp4")
