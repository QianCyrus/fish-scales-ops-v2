"""SM100/SM103 (B200 / B300) Peak-MFU Blackwell Block-Scaled MXFP8 Dense GEMM Kernels.

AOT-compilable (--enable-tvm-ffi, use_tvm_ffi_env_stream=True, zero runtime JIT):
  1. Sm100PeakGemm:
     - Supports 1-SM (128x{64,128,192,256}) and 2-SM (256x{64,128,192,256}) tcgen05 MMA.
     - Supports cluster shapes (1,1), (2,1), (4,1), (2,2) with full TMA multicast
       (up to 4x weight B-multicast on 1-SM c(4,1) and 2x on 2-SM c(4,1)).
     - Supports 4-stage Blackwell Hardware CLC Dynamic Work-Stealing (`use_clc=True` via
       ClcDynamicPersistentTileScheduler + PipelineClcFetchAsync) OR static persistent
       with L2 raster swizzle (`swizzle_size`, `raster_along_m`).
     - Supports high-speed inline async TMA Store (`use_tma_store=True`) WITH
       overlapping TMEM accumulators (`overlapping_accum=True`), early acc release,
       and unified runtime epilogue (`with_epilogue=True`: any combo of bias, residual,
       exact CUDA-13 erf-GELU), as well as NoSmem direct 128-bit STG.E.NA.128 NO_ALLOCATE.
     - Supports TileK=128 (`mma_inst_tile_k=4`) and TileK=256 (`mma_inst_tile_k=8`).
     - Accepts 16-byte aligned operands & scales natively (full contract v1 compliance).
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
from cutlass import Boolean, Float32, Int32, Int64, Uint32
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import CacheEvictionPriority
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from kernels.common.epilogue import cp_async16, lds128
from kernels.common.quant_math import (
    fabs_f32,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32,
    unpack_bf16x2_to_f32_pair,
)
from kernels.sm100.epi_math_f32x2 import add_rn_f32x2, gelu_erf_pair_f32x2, mul_rn_f32x2
from kernels.sm100.quant import _fast_ue8m0_from_bf16_amax, _stg_v4_u32, sm100_atom_word_index
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_common import (
    _fso_add_rn,
    _fso_bias_term,
    _fso_clamp_index,
    _fso_gelu_erf,
)


class Sm100PeakGemm:
    """Parameterized Peak-MFU Blackwell block-scaled MXFP8 dense GEMM kernel."""

    def __init__(
        self,
        mma_tiler_mn: Tuple[int, int] = (256, 256),
        cluster_shape_mn: Tuple[int, int] = (2, 1),
        mma_inst_tile_k: int = 4,
        use_clc: bool = True,
        use_tma_store: bool = True,
        swizzle_size: int = 4,
        raster_along_m: bool = True,
        with_epilogue: bool = False,
        with_residual: bool = True,
        enable_pdl: bool = True,
        fp4_weights: bool = False,
        num_epi_wg: int = 1,
        is_persistent: bool = True,
    ):
        assert num_epi_wg in (1, 2)
        if not is_persistent:
            assert not use_clc, "Non-persistent mode does not use CLC"
        if num_epi_wg == 2:
            assert not use_tma_store, "2-WG epilogue uses direct NoSmem STG.E.NA.128 stores"
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.use_2cta_instrs = mma_tiler_mn[0] == 256
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.mma_inst_tile_k = int(mma_inst_tile_k)
        self.cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        self.occupancy = 1

        self.use_clc = bool(use_clc)
        self.use_tma_store = bool(use_tma_store)
        self.swizzle_size = int(swizzle_size)
        self.raster_along_m = bool(raster_along_m)
        self.with_epilogue = bool(with_epilogue)
        self.with_residual = bool(with_residual) and self.with_epilogue
        self.enable_pdl = bool(enable_pdl)
        self.fp4_weights = bool(fp4_weights)
        self.num_epi_wg = int(num_epi_wg)
        self.is_persistent = bool(is_persistent)
        assert not (
            self.num_epi_wg == 2 and self.with_epilogue
        ), "sRes is single-WG; 2-WG with_epilogue requires per-WG sRes slicing"

        # Warp specialization: epilogue (4 or 8 warps), mma, tma, [sched if CLC]
        if self.num_epi_wg == 2:
            self.epilogue_warp_id = (0, 1, 2, 3, 4, 5, 6, 7)
            self.mma_warp_id = 8
            self.tma_warp_id = 9
            self.sched_warp_id = 10
        else:
            self.epilogue_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6
        self.threads_per_warp = 32
        base_warps = len(self.epilogue_warp_id) + 2
        if self.use_clc:
            self.threads_per_cta = 32 * (base_warps + 1)
            self.num_clc_stage = 4
            self.num_clc_response_bytes = 16
        else:
            self.threads_per_cta = 32 * base_warps
            self.num_clc_stage = 0
            self.num_clc_response_bytes = 0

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
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mn_sfb,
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
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_sfb.thr_id.shape,),
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.num_mcast_ctas_sfb = cute.size(self.cluster_layout_sfb_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.is_sfb_mcast = self.num_mcast_ctas_sfb > 1

        if self.with_epilogue or self.num_epi_wg == 2 or self.cta_tile_shape_mnk[1] == 256:
            # 32-col epi_tile keeps rolled f32x2 GELU body inside L1 I-cache, gives even subtile count,
            # and halves sC SMEM on 256-col tiles (+1 AB TMA pipeline stage: 5->6 on 256x256, 3->4 on 128x256)
            self.epi_tile = (128, 32)
        else:
            self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                self.use_2cta_instrs,
                self.c_layout,
                self.c_dtype,
            )
        self.epi_tile_n = cute.size(self.epi_tile[1])

        # Stage counts (keep max ab_stages; put remaining SMEM into extra c_stages)
        self.num_acc_stage = 1 if (not self.is_persistent or self.cta_tile_shape_mnk[1] == 256) else 2
        self.num_c_stage = 2 if self.use_tma_store else 0

        a1 = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
        b1 = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_smem_dtype, 1)
        sfa1 = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, self.sf_vec_size, 1)
        sfb1 = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, self.sf_vec_size, 1)
        ab_bytes_per_stage = (
            cute.size_in_bytes(self.a_dtype, a1)
            + cute.size_in_bytes(self.b_smem_dtype, b1)
            + cute.size_in_bytes(self.sf_dtype, sfa1)
            + cute.size_in_bytes(self.sf_dtype, sfb1)
        )
        c_bytes = 0
        c_bytes_per_stage = 0
        if self.use_tma_store:
            c1 = sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, self.epi_tile, 1)
            c_bytes_per_stage = cute.size_in_bytes(self.c_dtype, c1)
            c_bytes = c_bytes_per_stage * self.num_c_stage

        # Tight SMEM reservation: header (<350B -> 1024B align) + <=512B sSFA align pad for odd ab_stages
        # (reclaiming unused bias/res/CLC slack upgrades 256x128 & 256x256 from c_stage=2 -> c_stage=3!)
        s_bias_bytes = self.num_epi_wg * self.cta_tile_shape_mnk[1] * 4 if self.with_epilogue else 0
        s_res_bytes = (2 * 128 * 16 * 4) if self.with_residual else 0
        if self.with_epilogue:
            reserved = 4096 + s_bias_bytes + s_res_bytes
        elif self.use_clc:
            reserved = 2048
        else:
            reserved = 1536
        self.num_ab_stage = (self.smem_capacity - reserved - c_bytes) // ab_bytes_per_stage
        if self.use_tma_store and c_bytes_per_stage > 0:
            rem = self.smem_capacity - reserved - ab_bytes_per_stage * self.num_ab_stage - c_bytes
            if rem >= c_bytes_per_stage:
                self.num_c_stage += min(2, rem // c_bytes_per_stage)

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
        self.c_smem_layout_staged = (
            sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage)
            if self.use_tma_store
            else None
        )

        self.overlapping_accum = self.is_persistent and (self.num_acc_stage == 1)
        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn) * self.mma_inst_tile_k
        self.num_sfb_tmem_cols = (self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn) * self.mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = (
            self.cta_tile_shape_mnk[1] * self.num_acc_stage
            if not self.overlapping_accum
            else self.cta_tile_shape_mnk[1] * 2 - self.num_sf_tmem_cols
        )
        self.iter_acc_early_release_in_epilogue = self.num_sf_tmem_cols // self.epi_tile_n

    @cute.jit
    def aot_entry(
        self,
        mA: cute.Tensor,          # [M, K] fp8_e4m3fn
        mB: cute.Tensor,          # [N, K] fp8_e4m3fn or [N, K/2] packed e2m1
        mC: cute.Tensor,          # [M, N] bf16
        mSFA_u8: cute.Tensor,     # 1-D uint8
        mSFB_u8: cute.Tensor,     # 1-D uint8
        mBias: cute.Tensor,       # [N] bf16 (or dummy [1])
        mRes: cute.Tensor,        # [M, N] bf16 (or dummy [1, 1])
        has_bias: Int32,
        has_res: Int32,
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
        c_tensor = cute.make_tensor(mC.iterator, layout=cute.make_ordered_layout((m, n, l), order=(1, 0, 2)))

        self.a_dtype = cutlass.Float8E4M3FN
        self.b_dtype = cutlass.Float4E2M1FN if self.fp4_weights else cutlass.Float8E4M3FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.c_dtype = cutlass.BFloat16
        self.a_major_mode = utils.LayoutEnum.from_tensor(a_tensor).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b_tensor).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c_tensor)

        self._setup_attributes()

        a_sf_ptr = cute.recast_ptr(mSFA_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        b_sf_ptr = cute.recast_ptr(mSFB_u8.iterator, dtype=cutlass.Float8E8M0FNU)
        sfa_tensor = cute.make_tensor(a_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, 32))
        sfb_tensor = cute.make_tensor(b_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(b_tensor.shape, 32))

        bias_tensor = None
        res_tensor = None
        if cutlass.const_expr(self.with_epilogue):
            bias_tensor = cute.make_tensor(mBias.iterator, layout=cute.make_layout((m, n, l), stride=(0, 1, 0)))
        if cutlass.const_expr(self.with_residual):
            res_tensor = cute.make_tensor(mRes.iterator, layout=cute.make_ordered_layout((m, n, l), order=(1, 0, 2)))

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
        clc_mbar_cnt = max(2, 2 * self.num_clc_stage)
        clc_resp_cnt = max(4, 4 * self.num_clc_stage)
        c_smem_elems = cute.cosize(self.c_smem_layout_staged.outer) if self.use_tma_store else 1
        bias_smem_elems = self.num_epi_wg * self.cta_tile_shape_mnk[1] if self.with_epilogue else 1
        res_smem_elems = (2 * 128 * 16) if self.with_residual else 1

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            clc_mbar_ptr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, clc_mbar_cnt], 8]
            clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, clc_resp_cnt], 16]
            sBias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, bias_smem_elems], 16]
            sRes: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, res_smem_elems], 16]
            sC: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, c_smem_elems],
                self.buffer_align_bytes,
            ]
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

            tma_atom_c = None
            tma_tensor_c = c_tensor
            if cutlass.const_expr(self.use_tma_store):
                epi_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
                tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(), c_tensor, epi_smem_layout, self.epi_tile
                )

            # Tile scheduler params & grid (must stay inside m>0 && n>0 guard to avoid FastDivmod div-by-0)
            c_shape = cute.slice_(self.cta_tile_shape_mnk, (None, None, 0))
            gc = cute.zipped_divide(c_tensor, tiler=c_shape)
            num_ctas_mnl = gc[(0, (None, None, None))].shape
            cluster_shape_mnl = (*self.cluster_shape_mn, 1)

            if cutlass.const_expr(not self.is_persistent):
                tile_sched_params = None
                m_ctas_grid = cute.ceil_div(num_ctas_mnl[0], self.cluster_shape_mn[0]) * self.cluster_shape_mn[0]
                n_ctas_grid = cute.ceil_div(num_ctas_mnl[1], self.cluster_shape_mn[1]) * self.cluster_shape_mn[1]
                grid = (m_ctas_grid, n_ctas_grid, Int32(1))
            elif cutlass.const_expr(self.use_clc):
                tile_sched_params = utils.ClcDynamicPersistentTileSchedulerParams(
                    num_ctas_mnl, cluster_shape_mnl,
                    swizzle_size=self.swizzle_size, raster_along_m=self.raster_along_m,
                )
                if cutlass.const_expr(self.swizzle_size > 1):
                    grid = (*self.cluster_shape_mn, cute.size(tile_sched_params.problem_layout_ncluster_mnl.shape))
                else:
                    grid = tile_sched_params.get_grid_shape()
            else:
                tile_sched_params = utils.PersistentTileSchedulerParams(
                    num_ctas_mnl, cluster_shape_mnl,
                    swizzle_size=self.swizzle_size, raster_along_m=self.raster_along_m,
                )
                grid = utils.StaticPersistentTileScheduler.get_grid_shape(
                    tile_sched_params, max_active_clusters
                )

            if pdl != Int32(0):
                self.kernel_peak(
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
                self.kernel_peak(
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
                    pdl,
                ).launch(
                    grid=grid,
                    block=[self.threads_per_cta, 1, 1],
                    cluster=(*self.cluster_shape_mn, 1),
                    min_blocks_per_mp=1,
                    stream=stream,
                    use_pdl=False,
                )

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

    @cute.kernel
    def kernel_peak(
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
        tma_atom_c: Optional[cute.CopyAtom],
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: Optional[cute.ComposedLayout],
        epi_tile: cute.Tile,
        tile_sched_params,
        fso_bias: Optional[cute.Tensor],
        fso_res: Optional[cute.Tensor],
        has_bias: Int32,
        has_res: Int32,
        act_kind: Int32,
        pdl: Int32,
    ):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        tidx, _, _ = cute.arch.thread_idx()
        cta_rank_in_cluster = cute.arch.block_idx_in_cluster()
        is_first_cta_in_cluster = cta_rank_in_cluster == 0
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank_in_cluster)
        is_leader_cta = block_in_cluster_coord_vmnk[0] == 0

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            if cutlass.const_expr(self.use_tma_store):
                cpasync.prefetch_descriptor(tma_atom_c)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # Pipelines
        ab_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer)
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_producer_group,
            consumer_group=ab_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        acc_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumers = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
        acc_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_acc_consumers)
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_producer_group,
            consumer_group=acc_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        clc_pipeline = None
        clc_response_base = None
        clc_consumer_state = None
        if cutlass.const_expr(self.use_clc):
            clc_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            cluster_size = cute.size(self.cluster_shape_mn)
            num_clc_consumers = 32 * (1 + cluster_size * (1 + len(self.epilogue_warp_id) + 1))
            clc_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_clc_consumers)
            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=self.num_clc_stage,
                producer_group=clc_producer_group,
                consumer_group=clc_consumer_group,
                tx_count=self.num_clc_response_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_base = cute.recast_ptr(storage.clc_response.data_ptr(), dtype=cutlass.Int128)
            clc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_clc_stage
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

        sC = None
        if cutlass.const_expr(self.use_tma_store):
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
        num_mma_m_tiles = Int32(cute.size(gC_mnl, mode=[2]))
        num_mma_n_tiles = Int32(cute.size(gC_mnl, mode=[3]))
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)
        cl_m_sz = Int32(self.cluster_shape_mn[0])
        cl_n_sz = Int32(self.cluster_shape_mn[1])

        thr_mma = tiled_mma.get_slice(block_in_cluster_coord_vmnk[0])
        thr_mma_sfb = tiled_mma_sfb.get_slice(block_in_cluster_coord_sfb_vmnk[0])

        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        tCcC = None
        if cutlass.const_expr(not self.use_tma_store or self.with_residual):
            cC_mnl = cute.make_identity_tensor(mC_mnl.shape)
            tCcC = thr_mma.partition_C(
                cute.local_tile(cC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
            )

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
                        (256 - self.num_sf_tmem_cols) * tCtAcc_fake.stride[0][1],
                    ),
                ),
            )
        else:
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        tile_sched = None
        work_tile = None
        np_tile_coord = None
        if cutlass.const_expr(not self.is_persistent):
            bidx, bidy, _ = cute.arch.block_idx()
            np_tile_coord = (bidx, bidy, Int32(0))
        elif cutlass.const_expr(self.use_clc):
            tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim(), clc_response_base
            )
            work_tile = tile_sched.initial_work_tile_info()
        else:
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

        # =====================================================================
        # Specialized 4-stage CLC Scheduler warp (only when use_clc=True)
        # =====================================================================
        if cutlass.const_expr(self.use_clc):
            if warp_idx == self.sched_warp_id and is_first_cta_in_cluster:
                if pdl != Int32(0):
                    griddepcontrol_wait()
                clc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_clc_stage
                )
                while work_tile.is_valid_tile:
                    clc_pipeline.producer_acquire(clc_producer_state)
                    mbarrier_addr = clc_pipeline.producer_get_barrier(clc_producer_state)
                    p_resp = clc_response_base + clc_producer_state.index
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(mbarrier_addr, p_resp)
                    clc_producer_state.advance()

                    clc_pipeline.consumer_wait(clc_consumer_state)
                    c_resp = clc_response_base + clc_consumer_state.index
                    work_tile = tile_sched.work_tile_info_from_clc_response(c_resp)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                clc_pipeline.producer_tail(clc_producer_state)

        # =====================================================================
        # Specialized TMA load warp (weights-first PDL overlap + early dependent launch!)
        # =====================================================================
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            if cutlass.const_expr(not self.is_persistent):
                cur0 = np_tile_coord
                cl_m0 = (Int32(cur0[0]) // cl_m_sz) * cl_m_sz // Int32(atom_thr_size)
                cl_n0 = (Int32(cur0[1]) // cl_n_sz) * cl_n_sz
                if cl_m0 < num_mma_m_tiles and cl_n0 < num_mma_n_tiles:
                    mma0 = (cur0[0] // atom_thr_size, cur0[1], cur0[2])
                    tAgA_0 = tAgA[(None, mma0[0], None, mma0[2])]
                    tBgB_0 = tBgB[(None, mma0[1], None, mma0[2])]
                    tAgSFA_0 = tAgSFA[(None, mma0[0], None, mma0[2])]
                    slice_n0 = mma0[1] // 2 if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64) else mma0[1]
                    tBgSFB_0 = tBgSFB[(None, slice_n0, None, mma0[2])]
                    if pdl >= Int32(2):
                        if cutlass.const_expr(self.cluster_shape_mn == (2, 2)):
                            pre = Int32(4)
                        elif cutlass.const_expr(self.cluster_shape_mn == (2, 1) and self.num_ab_stage >= 8):
                            pre = Int32(3) if k_tile_cnt >= Int32(16) else Int32(2)
                        elif cutlass.const_expr(self.cluster_shape_mn[0] * self.cluster_shape_mn[1] == 1):
                            pre = Int32(4)
                        else:
                            pre = Int32(2)
                        max_pre = Int32(max(0, self.num_ab_stage - 1))
                        if pre > max_pre:
                            pre = max_pre
                        half_k = k_tile_cnt >> Int32(1)
                        if half_k > Int32(0) and pre > half_k:
                            pre = half_k
                        if pre > k_tile_cnt:
                            pre = k_tile_cnt
                        ab_producer_state.reset_count()
                        act_state = ab_producer_state.clone()
                        peek_wf = Boolean(1)
                        if ab_producer_state.count < pre:
                            peek_wf = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _k in cutlass.range(0, pre, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_wf)
                            kb = ab_producer_state.count
                            st = ab_producer_state.index
                            bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                            cute.copy(tma_atom_b, tBgB_0[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask)
                            cute.copy(tma_atom_sfb, tBgSFB_0[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask)
                            ab_producer_state.advance()
                            peek_wf = Boolean(1)
                            if ab_producer_state.count < pre:
                                peek_wf = ab_pipeline.producer_try_acquire(ab_producer_state)
                        griddepcontrol_wait()
                        for _k in cutlass.range(0, pre, 1, unroll=1):
                            kb = act_state.count
                            st = act_state.index
                            bar = ab_pipeline.producer_get_barrier(act_state)
                            cute.copy(tma_atom_a, tAgA_0[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask)
                            cute.copy(tma_atom_sfa, tAgSFA_0[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask)
                            act_state.advance()
                        peek_ab0 = Boolean(1)
                        if ab_producer_state.count < k_tile_cnt:
                            peek_ab0 = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _k in cutlass.range(pre, k_tile_cnt, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_ab0)
                            kb = ab_producer_state.count
                            st = ab_producer_state.index
                            bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                            cute.copy(tma_atom_a, tAgA_0[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask)
                            cute.copy(tma_atom_b, tBgB_0[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask)
                            cute.copy(tma_atom_sfa, tAgSFA_0[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask)
                            cute.copy(tma_atom_sfb, tBgSFB_0[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask)
                            ab_producer_state.advance()
                            peek_ab0 = Boolean(1)
                            if ab_producer_state.count < k_tile_cnt:
                                peek_ab0 = ab_pipeline.producer_try_acquire(ab_producer_state)
                    else:
                        if pdl != Int32(0):
                            griddepcontrol_wait()
                        ab_producer_state.reset_count()
                        peek_ab0 = Boolean(1)
                        if ab_producer_state.count < k_tile_cnt:
                            peek_ab0 = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _k in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_ab0)
                            kb = ab_producer_state.count
                            st = ab_producer_state.index
                            bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                            cute.copy(tma_atom_a, tAgA_0[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask)
                            cute.copy(tma_atom_b, tBgB_0[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask)
                            cute.copy(tma_atom_sfa, tAgSFA_0[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask)
                            cute.copy(tma_atom_sfb, tBgSFB_0[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask)
                            ab_producer_state.advance()
                            peek_ab0 = Boolean(1)
                            if ab_producer_state.count < k_tile_cnt:
                                peek_ab0 = ab_pipeline.producer_try_acquire(ab_producer_state)
                else:
                    if pdl != Int32(0):
                        griddepcontrol_wait()
                if pdl != Int32(0):
                    griddepcontrol_launch_dependents()
                ab_pipeline.producer_tail(ab_producer_state)
            else:
                if pdl >= Int32(2) and work_tile.is_valid_tile:
                    cur0 = work_tile.tile_idx
                    cl_m0 = (Int32(cur0[0]) // cl_m_sz) * cl_m_sz // Int32(atom_thr_size)
                    cl_n0 = (Int32(cur0[1]) // cl_n_sz) * cl_n_sz
                    if cl_m0 < num_mma_m_tiles and cl_n0 < num_mma_n_tiles:
                        mma0 = (cur0[0] // atom_thr_size, cur0[1], cur0[2])
                        tAgA_0 = tAgA[(None, mma0[0], None, mma0[2])]
                        tBgB_0 = tBgB[(None, mma0[1], None, mma0[2])]
                        tAgSFA_0 = tAgSFA[(None, mma0[0], None, mma0[2])]
                        slice_n0 = mma0[1] // 2 if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64) else mma0[1]
                        tBgSFB_0 = tBgSFB[(None, slice_n0, None, mma0[2])]

                        wf_max = (
                            4
                            if cutlass.const_expr(self.cluster_shape_mn[0] * self.cluster_shape_mn[1] == 1)
                            else (2 if cutlass.const_expr(self.cluster_shape_mn == (2, 1) and self.num_ab_stage >= 6) else 1)
                        )
                        pre = Int32(wf_max)
                        max_pre = Int32(max(0, self.num_ab_stage - 1))
                        if pre > max_pre:
                            pre = max_pre
                        half_k = k_tile_cnt >> Int32(1)
                        if half_k > Int32(0) and pre > half_k:
                            pre = half_k
                        if pre > k_tile_cnt:
                            pre = k_tile_cnt

                        ab_producer_state.reset_count()
                        act_state = ab_producer_state.clone()
                        peek_wf = Boolean(1)
                        if ab_producer_state.count < pre:
                            peek_wf = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _k in cutlass.range(0, pre, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_wf)
                            kb = ab_producer_state.count
                            st = ab_producer_state.index
                            bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                            cute.copy(tma_atom_b, tBgB_0[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask)
                            cute.copy(tma_atom_sfb, tBgSFB_0[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask)
                            ab_producer_state.advance()
                            peek_wf = Boolean(1)
                            if ab_producer_state.count < pre:
                                peek_wf = ab_pipeline.producer_try_acquire(ab_producer_state)

                        griddepcontrol_wait()

                        for _k in cutlass.range(0, pre, 1, unroll=1):
                            kb = act_state.count
                            st = act_state.index
                            bar = ab_pipeline.producer_get_barrier(act_state)
                            cute.copy(tma_atom_a, tAgA_0[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask)
                            cute.copy(tma_atom_sfa, tAgSFA_0[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask)
                            act_state.advance()

                        peek_ab0 = Boolean(1)
                        if ab_producer_state.count < k_tile_cnt:
                            peek_ab0 = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _k in cutlass.range(pre, k_tile_cnt, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_ab0)
                            kb = ab_producer_state.count
                            st = ab_producer_state.index
                            bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                            cute.copy(tma_atom_a, tAgA_0[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask)
                            cute.copy(tma_atom_b, tBgB_0[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask)
                            cute.copy(tma_atom_sfa, tAgSFA_0[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask)
                            cute.copy(tma_atom_sfb, tBgSFB_0[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask)
                            ab_producer_state.advance()
                            peek_ab0 = Boolean(1)
                            if ab_producer_state.count < k_tile_cnt:
                                peek_ab0 = ab_pipeline.producer_try_acquire(ab_producer_state)
                    else:
                        griddepcontrol_wait()
                    if cutlass.const_expr(self.use_clc):
                        clc_pipeline.consumer_wait(clc_consumer_state)
                        c_resp = clc_response_base + clc_consumer_state.index
                        work_tile = tile_sched.work_tile_info_from_clc_response(c_resp)
                        clc_pipeline.consumer_release(clc_consumer_state)
                        clc_consumer_state.advance()
                    else:
                        tile_sched.advance_to_next_work()
                        work_tile = tile_sched.get_current_work()
                else:
                    if pdl != Int32(0):
                        griddepcontrol_wait()

                while work_tile.is_valid_tile:
                    cur_tile_coord = work_tile.tile_idx
                    cl_m_base = (Int32(cur_tile_coord[0]) // cl_m_sz) * cl_m_sz // Int32(atom_thr_size)
                    cl_n_base = (Int32(cur_tile_coord[1]) // cl_n_sz) * cl_n_sz
                    if cl_m_base < num_mma_m_tiles and cl_n_base < num_mma_n_tiles:
                        mma_tile_coord_mnl = (
                            cur_tile_coord[0] // atom_thr_size,
                            cur_tile_coord[1],
                            cur_tile_coord[2],
                        )
                        tAgA_s = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                        tBgB_s = tBgB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]
                        tAgSFA_s = tAgSFA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                        slice_n = mma_tile_coord_mnl[1]
                        if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                            slice_n = mma_tile_coord_mnl[1] // 2
                        tBgSFB_s = tBgSFB[(None, slice_n, None, mma_tile_coord_mnl[2])]

                        ab_producer_state.reset_count()
                        peek_ab = Boolean(1)
                        if ab_producer_state.count < k_tile_cnt:
                            peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)

                        for _k in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek_ab)
                            kb = ab_producer_state.count
                            st = ab_producer_state.index
                            bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                            cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask)
                            cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask)
                            cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask)
                            cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask)
                            ab_producer_state.advance()
                            peek_ab = Boolean(1)
                            if ab_producer_state.count < k_tile_cnt:
                                peek_ab = ab_pipeline.producer_try_acquire(ab_producer_state)

                    if cutlass.const_expr(self.use_clc):
                        clc_pipeline.consumer_wait(clc_consumer_state)
                        c_resp = clc_response_base + clc_consumer_state.index
                        work_tile = tile_sched.work_tile_info_from_clc_response(c_resp)
                        clc_pipeline.consumer_release(clc_consumer_state)
                        clc_consumer_state.advance()
                    else:
                        tile_sched.advance_to_next_work()
                        work_tile = tile_sched.get_current_work()
                if pdl != Int32(0):
                    griddepcontrol_launch_dependents()
                ab_pipeline.producer_tail(ab_producer_state)


        # =====================================================================
        # Specialized MMA warp
        # =====================================================================
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            if pdl != Int32(0):
                griddepcontrol_wait()
            if cutlass.const_expr(self.use_clc) or is_leader_cta:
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

                tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self._mainloop_s2t(sSFA, tCtSFA)
                tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self._mainloop_s2t(sSFB, tCtSFB)

                ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
                acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
                num_kphases = cute.size(tCrA, mode=[2])

                if cutlass.const_expr(not self.is_persistent):
                    cur_tile_coord = np_tile_coord
                    cl_m_base = (Int32(cur_tile_coord[0]) // cl_m_sz) * cl_m_sz // Int32(atom_thr_size)
                    cl_n_base = (Int32(cur_tile_coord[1]) // cl_n_sz) * cl_n_sz
                    if cl_m_base < num_mma_m_tiles and cl_n_base < num_mma_n_tiles:
                        mma_tile_coord_mnl = (
                            cur_tile_coord[0] // atom_thr_size,
                            cur_tile_coord[1],
                            cur_tile_coord[2],
                        )
                        tCtAcc = tCtAcc_base[(None, None, None, Int32(0))]
                        ab_consumer_state.reset_count()
                        peek_ab = Boolean(1)
                        if ab_consumer_state.count < k_tile_cnt:
                            peek_ab = ab_pipeline.consumer_try_wait(ab_consumer_state)
                        tCtSFB_mma = tCtSFB
                        if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                            sfb_mma_off = Int32(2) if (mma_tile_coord_mnl[1] % 2 == 1) else Int32(0)
                            sfb_mma_p = cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + sfb_mma_off, dtype=self.sf_dtype)
                            tCtSFB_mma = cute.make_tensor(sfb_mma_p, tCtSFB_layout)
                        elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                            sfb_mma_off = (Int32(mma_tile_coord_mnl[1]) & Int32(1)) << Int32(1)
                            sfb_mma_p = cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + sfb_mma_off, dtype=self.sf_dtype)
                            tCtSFB_mma = cute.make_tensor(sfb_mma_p, tCtSFB_layout)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for _k in range(k_tile_cnt):
                            ab_pipeline.consumer_wait(ab_consumer_state, peek_ab)
                            s2t_stage = (None, None, None, None, ab_consumer_state.index)
                            cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[s2t_stage], tCtSFA_s2t)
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
                            peek_ab = Boolean(1)
                            if ab_consumer_state.count < k_tile_cnt:
                                peek_ab = ab_pipeline.consumer_try_wait(ab_consumer_state)
                        acc_pipeline.producer_commit(acc_producer_state)
                else:
                    while work_tile.is_valid_tile:
                        cur_tile_coord = work_tile.tile_idx
                        cl_m_base = (Int32(cur_tile_coord[0]) // cl_m_sz) * cl_m_sz // Int32(atom_thr_size)
                        cl_n_base = (Int32(cur_tile_coord[1]) // cl_n_sz) * cl_n_sz
                        if cl_m_base < num_mma_m_tiles and cl_n_base < num_mma_n_tiles:
                            if is_leader_cta:
                                mma_tile_coord_mnl = (
                                    cur_tile_coord[0] // atom_thr_size,
                                    cur_tile_coord[1],
                                    cur_tile_coord[2],
                                )
                                if cutlass.const_expr(self.overlapping_accum):
                                    acc_stage_index = acc_producer_state.phase ^ 1
                                else:
                                    acc_stage_index = acc_producer_state.index

                                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]
                                ab_consumer_state.reset_count()
                                peek_ab = Boolean(1)
                                if ab_consumer_state.count < k_tile_cnt:
                                    peek_ab = ab_pipeline.consumer_try_wait(ab_consumer_state)

                                acc_pipeline.producer_acquire(acc_producer_state)

                                tCtSFB_mma = tCtSFB
                                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                                    sfb_mma_off = Int32(2) if (mma_tile_coord_mnl[1] % 2 == 1) else Int32(0)
                                    sfb_mma_p = cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + sfb_mma_off, dtype=self.sf_dtype)
                                    tCtSFB_mma = cute.make_tensor(sfb_mma_p, tCtSFB_layout)
                                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                                    sfb_mma_off = (Int32(mma_tile_coord_mnl[1]) & Int32(1)) << Int32(1)
                                    sfb_mma_p = cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + sfb_mma_off, dtype=self.sf_dtype)
                                    tCtSFB_mma = cute.make_tensor(sfb_mma_p, tCtSFB_layout)

                                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for _k in range(k_tile_cnt):
                                    ab_pipeline.consumer_wait(ab_consumer_state, peek_ab)
                                    s2t_stage = (None, None, None, None, ab_consumer_state.index)
                                    cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[s2t_stage], tCtSFA_s2t)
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
                                    peek_ab = Boolean(1)
                                    if ab_consumer_state.count < k_tile_cnt:
                                        peek_ab = ab_pipeline.consumer_try_wait(ab_consumer_state)

                                acc_pipeline.producer_commit(acc_producer_state)
                            acc_producer_state.advance()

                        if cutlass.const_expr(self.use_clc):
                            clc_pipeline.consumer_wait(clc_consumer_state)
                            c_resp = clc_response_base + clc_consumer_state.index
                            work_tile = tile_sched.work_tile_info_from_clc_response(c_resp)
                            clc_pipeline.consumer_release(clc_consumer_state)
                            clc_consumer_state.advance()
                        else:
                            tile_sched.advance_to_next_work()
                            work_tile = tile_sched.get_current_work()
                    if is_leader_cta:
                        acc_pipeline.producer_tail(acc_producer_state)

        # =====================================================================
        # Specialized Epilogue warps (4 warps = 1 WG, or 8 warps = 2 WGs for NoSmem)
        # =====================================================================
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            if pdl != Int32(0):
                griddepcontrol_wait()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            wg_id = (Int32(tidx) >> Int32(7)) if cutlass.const_expr(self.num_epi_wg == 2) else Int32(0)
            wg_tidx = (Int32(tidx) & Int32(127)) if cutlass.const_expr(self.num_epi_wg == 2) else Int32(tidx)

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            c_pipeline = None
            if cutlass.const_expr(self.use_tma_store):
                c_producer_group = pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id)
                )
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.num_c_stage, producer_group=c_producer_group
                )

            # Hoist ALL epilogue partitions ONCE outside tile loop!
            tCgC_x = utils.gemm.sm100.transform_partitioned_tensor_layout(tCgC)
            tCtAcc_x = utils.gemm.sm100.transform_partitioned_tensor_layout(tCtAcc_base)
            tiled_copy_t2r, tTR_tAcc_all, tTR_rAcc = utils.gemm.sm100.epilogue_tmem_copy_and_partition(
                self, wg_tidx, tCtAcc_x, tCgC_x, epi_tile, use_2cta_instrs
            )
            thr_copy_t2r = tiled_copy_t2r.get_slice(wg_tidx)

            if cutlass.const_expr(self.use_tma_store):
                tTR_rC_tma = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
                tiled_copy_r2s, tRS_rC, tRS_sC = utils.gemm.sm100.epilogue_smem_copy_and_partition(
                    self, tiled_copy_t2r, tTR_rC_tma, wg_tidx, sC
                )
                tCgC_epi = cute.flat_divide(tCgC_x, epi_tile)
                bSG_sC, bSG_gC_all = cpasync.tma_partition(
                    tma_atom_c, 0, cute.make_layout(1),
                    cute.group_modes(sC, 0, 2), cute.group_modes(tCgC_epi, 0, 2),
                )
            else:
                tTR_gC_all = thr_copy_t2r.partition_D(cute.flat_divide(tCgC_x, epi_tile))
                tTR_rC = cute.make_rmem_tensor(
                    tTR_gC_all[(None, None, None, 0, 0, 0, 0, 0)].shape, self.c_dtype
                )
                mclD = cute.max_common_layout(
                    tTR_rC.layout, tTR_gC_all[(None, None, None, 0, 0, 0, 0, 0)].layout
                )
                num_bits = min(tTR_gC_all.iterator.alignment * 8, cute.size(mclD) * self.c_dtype.width, 256)
                simt_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyR2GOp(), self.c_dtype,
                    num_bits_per_copy=num_bits,
                    l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
                )

            if cutlass.const_expr(not self.use_tma_store or self.with_residual):
                tCcC_x = utils.gemm.sm100.transform_partitioned_tensor_layout(tCcC)
                tTR_cC_all = thr_copy_t2r.partition_D(cute.flat_divide(tCcC_x, epi_tile))

            sBias = None
            sRes = None
            sRes_base = cutlass.Uint32(0)
            if cutlass.const_expr(self.with_epilogue):
                m_total = cute.size(mC_mnl, mode=[0])
                n_total = cute.size(mC_mnl, mode=[1])
                n_vals = cute.size(tTR_rAcc.shape)
                sBias = storage.sBias.get_tensor(
                    cute.make_layout((self.num_epi_wg, self.cta_tile_shape_mnk[1]))
                )
            if cutlass.const_expr(self.with_residual):
                sRes = storage.sRes.get_tensor(cute.make_layout((2 * 128 * 16,)))
                sRes_base = cutlass.Uint32(sRes.iterator.toint())

            if cutlass.const_expr(not self.is_persistent):
                cur_tile_coord = np_tile_coord
                cl_m_base = (Int32(cur_tile_coord[0]) // cl_m_sz) * cl_m_sz // Int32(atom_thr_size)
                cl_n_base = (Int32(cur_tile_coord[1]) // cl_n_sz) * cl_n_sz
                if cl_m_base < num_mma_m_tiles and cl_n_base < num_mma_n_tiles:
                    mma_tile_coord_mnl = (
                        cur_tile_coord[0] // atom_thr_size,
                        cur_tile_coord[1],
                        cur_tile_coord[2],
                    )
                    tTR_tAcc = cute.group_modes(
                        tTR_tAcc_all[(None, None, None, None, None, Int32(0))], 3, 5
                    )
                    if cutlass.const_expr(self.use_tma_store):
                        bSG_gC = cute.group_modes(
                            bSG_gC_all[(None, None, None, *mma_tile_coord_mnl)], 1, 3
                        )
                    else:
                        tTR_gC = cute.group_modes(
                            tTR_gC_all[(None, None, None, None, None, *mma_tile_coord_mnl)], 3, 5
                        )
                    if cutlass.const_expr(not self.use_tma_store):
                        tTR_cC = cute.group_modes(
                            tTR_cC_all[(None, None, None, None, None, *mma_tile_coord_mnl)], 3, 5
                        )
                    subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                    my_subtile_cnt = subtile_cnt // self.num_epi_wg
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    for my_idx in cutlass.range_constexpr(my_subtile_cnt):
                        subtile_idx = (
                            (Int32(my_idx) * Int32(2) + wg_id)
                            if cutlass.const_expr(self.num_epi_wg == 2)
                            else Int32(my_idx)
                        )
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                        if cutlass.const_expr(my_idx == my_subtile_cnt - 1):
                            cute.arch.fence_view_async_tmem_load()
                        if cutlass.const_expr(self.use_tma_store):
                            acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                            tRS_rC.store(acc_vec.to(self.c_dtype))
                            c_buf = my_idx % self.num_c_stage
                            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buf)])
                            cute.arch.fence_proxy("async.shared", space="cta")
                            if cutlass.const_expr(my_idx >= self.num_c_stage - 1 and my_idx < my_subtile_cnt - 1):
                                if warp_idx == self.epilogue_warp_id[0]:
                                    cute.arch.cp_async_bulk_wait_group(self.num_c_stage - 2, read=True)
                            epilog_sync_barrier.arrive_and_wait()
                            if warp_idx == self.epilogue_warp_id[0]:
                                cute.copy(tma_atom_c, bSG_sC[(None, c_buf)], bSG_gC[(None, subtile_idx)])
                                c_pipeline.producer_commit()
                        else:
                            tTR_rC.store(tTR_rAcc.load().to(self.c_dtype))
                            tTR_cC_sub = tTR_cC[(None, None, None, subtile_idx)]
                            tTR_gC_sub = tTR_gC[(None, None, None, subtile_idx)]
                            vec_elems = num_bits // self.c_dtype.width
                            r_flat = cute.logical_divide(cute.coalesce(tTR_rC), (vec_elems,))
                            g_flat = cute.logical_divide(cute.coalesce(tTR_gC_sub), (vec_elems,))
                            n_vecs = cute.size(tTR_rC.shape) // vec_elems
                            for vi in cutlass.range_constexpr(n_vecs):
                                if cute.elem_less(tTR_cC_sub[vi * vec_elems], mC_mnl.shape):
                                    cute.copy(simt_atom, r_flat[((None, vi),)], g_flat[((None, vi),)])
                tmem_dealloc_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(acc_tmem_ptr)
                if cutlass.const_expr(self.use_tma_store):
                    c_pipeline.producer_tail()
            else:
                epi_tiles_executed = Int32(0)

                while work_tile.is_valid_tile:
                    cur_tile_coord = work_tile.tile_idx
                    cl_m_base = (Int32(cur_tile_coord[0]) // cl_m_sz) * cl_m_sz // Int32(atom_thr_size)
                    cl_n_base = (Int32(cur_tile_coord[1]) // cl_n_sz) * cl_n_sz
                    if cl_m_base < num_mma_m_tiles and cl_n_base < num_mma_n_tiles:
                        mma_tile_coord_mnl = (
                            cur_tile_coord[0] // atom_thr_size,
                            cur_tile_coord[1],
                            cur_tile_coord[2],
                        )
                        reverse_subtile = Boolean(0)
                        if cutlass.const_expr(self.overlapping_accum):
                            acc_stage_index = acc_consumer_state.phase
                            reverse_subtile = acc_stage_index == 0
                        else:
                            acc_stage_index = acc_consumer_state.index

                        tTR_tAcc = cute.group_modes(
                            tTR_tAcc_all[(None, None, None, None, None, acc_stage_index)], 3, 5
                        )
                        if cutlass.const_expr(self.use_tma_store):
                            bSG_gC = cute.group_modes(
                                bSG_gC_all[(None, None, None, *mma_tile_coord_mnl)], 1, 3
                            )
                        else:
                            tTR_gC = cute.group_modes(
                                tTR_gC_all[(None, None, None, None, None, *mma_tile_coord_mnl)], 3, 5
                            )
                        if cutlass.const_expr(not self.use_tma_store or self.with_residual):
                            tTR_cC = cute.group_modes(
                                tTR_cC_all[(None, None, None, None, None, *mma_tile_coord_mnl)], 3, 5
                            )

                        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                        my_subtile_cnt = subtile_cnt // self.num_epi_wg

                        # Stage per-tile bias & async-prefetch residual subtile 0 BEFORE acc_pipeline wait
                        # so subtile 0's global residual load overlaps completely with the MMA K-loop!
                        if cutlass.const_expr(self.with_epilogue):
                            if has_bias != Int32(0):
                                col_base = Int32(cur_tile_coord[1]) * Int32(self.cta_tile_shape_mnk[1])
                                for b_off in cutlass.range_constexpr(0, self.cta_tile_shape_mnk[1], 128):
                                    c_loc = Int32(b_off) + wg_tidx
                                    if c_loc < Int32(self.cta_tile_shape_mnk[1]):
                                        n_i = _fso_clamp_index(col_base + c_loc, n_total)
                                        sBias[(wg_id, c_loc)] = _fso_bias_term(
                                            fso_bias[(Int32(0), n_i, Int32(0))].to(Float32)
                                        )
                                if cutlass.const_expr(self.num_epi_wg == 2):
                                    if wg_id == Int32(0):
                                        cute.arch.barrier(barrier_id=self.wg0_bias_bar_id, number_of_threads=128)
                                    else:
                                        cute.arch.barrier(barrier_id=self.wg1_bias_bar_id, number_of_threads=128)
                                else:
                                    epilog_sync_barrier.arrive_and_wait()
                        if cutlass.const_expr(self.with_residual):
                            if has_res != Int32(0):
                                real_idx0 = wg_id if cutlass.const_expr(self.num_epi_wg == 2) else Int32(0)
                                if cutlass.const_expr(self.overlapping_accum):
                                    if reverse_subtile:
                                        real_idx0 = Int32(subtile_cnt - 1) - real_idx0
                                c0_pf = tTR_cC[(None, None, None, real_idx0)][0]
                                m_tile_base_pf = Int32(c0_pf[0]) & Int32(-128)
                                n_col0_pf = Int32(c0_pf[1])
                                res_base = cutlass.Uint64(fso_res.iterator.toint())
                                g_lane = wg_tidx & Int32(3)
                                g_row0 = wg_tidx >> Int32(2)
                                col_g_pf = n_col0_pf + (g_lane << Int32(3))
                                if col_g_pf < n_total:
                                    for p in cutlass.range_constexpr(4):
                                        r_loc = g_row0 + Int32(p * 32)
                                        m_g = m_tile_base_pf + r_loc
                                        if m_g < m_total:
                                            swz_g = g_lane ^ ((r_loc >> Int32(1)) & Int32(3))
                                            dst_smem = sRes_base + cutlass.Uint32(
                                                ((r_loc << Int32(4)) + (swz_g << Int32(2))) << Int32(2)
                                            )
                                            src_gmem = res_base + cutlass.Uint64(
                                                (Int64(m_g) * Int64(n_total) + Int64(col_g_pf)) << Int64(1)
                                            )
                                            cp_async16(dst_smem, src_gmem, Int32(16))
                                cute.arch.cp_async_commit_group()

                        acc_pipeline.consumer_wait(acc_consumer_state)
                        num_prev_subtiles = epi_tiles_executed * Int32(subtile_cnt)

                        # Unroll TMA-store identity epilogue subtiles (REG=63/96); keep GELU & NoSmem rolled!
                        for my_idx in cutlass.range(
                            0, my_subtile_cnt, 1, unroll_full=(not self.with_epilogue and self.use_tma_store)
                        ):
                            subtile_idx = (
                                (Int32(my_idx) * Int32(2) + wg_id)
                                if cutlass.const_expr(self.num_epi_wg == 2)
                                else Int32(my_idx)
                            )
                            real_idx = subtile_idx
                            if cutlass.const_expr(self.overlapping_accum):
                                if reverse_subtile:
                                    real_idx = Int32(subtile_cnt - 1) - subtile_idx

                            # Double-buffered cp.async prefetch for subtile my_idx + 1 (overlaps with TMEM load + ALU + TMA store!)
                            if cutlass.const_expr(self.with_residual):
                                if has_res != Int32(0) and my_idx + Int32(1) < Int32(my_subtile_cnt):
                                    next_sub = (
                                        ((Int32(my_idx) + Int32(1)) * Int32(2) + wg_id)
                                        if cutlass.const_expr(self.num_epi_wg == 2)
                                        else (Int32(my_idx) + Int32(1))
                                    )
                                    next_real = next_sub
                                    if cutlass.const_expr(self.overlapping_accum):
                                        if reverse_subtile:
                                            next_real = Int32(subtile_cnt - 1) - next_sub
                                    c0_nx = tTR_cC[(None, None, None, next_real)][0]
                                    m_tile_base_nx = Int32(c0_nx[0]) & Int32(-128)
                                    n_col0_nx = Int32(c0_nx[1])
                                    res_base = cutlass.Uint64(fso_res.iterator.toint())
                                    g_lane = wg_tidx & Int32(3)
                                    g_row0 = wg_tidx >> Int32(2)
                                    col_g_nx = n_col0_nx + (g_lane << Int32(3))
                                    nx_stage_off = cutlass.Uint32(((Int32(my_idx) + Int32(1)) & Int32(1)) << Int32(13))
                                    if col_g_nx < n_total:
                                        for p in cutlass.range_constexpr(4):
                                            r_loc = g_row0 + Int32(p * 32)
                                            m_g = m_tile_base_nx + r_loc
                                            if m_g < m_total:
                                                swz_g = g_lane ^ ((r_loc >> Int32(1)) & Int32(3))
                                                dst_smem = (
                                                    sRes_base
                                                    + nx_stage_off
                                                    + cutlass.Uint32(((r_loc << Int32(4)) + (swz_g << Int32(2))) << Int32(2))
                                                )
                                                src_gmem = res_base + cutlass.Uint64(
                                                    (Int64(m_g) * Int64(n_total) + Int64(col_g_nx)) << Int64(1)
                                                )
                                                cp_async16(dst_smem, src_gmem, Int32(16))
                                    cute.arch.cp_async_commit_group()

                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, real_idx)], tTR_rAcc)

                            # Early TMEM release so MMA starts next tile immediately!
                            if cutlass.const_expr(self.overlapping_accum):
                                rel_idx = 1 if cutlass.const_expr(self.num_epi_wg == 2) else self.iter_acc_early_release_in_epilogue
                                if my_idx == rel_idx:
                                    cute.arch.fence_view_async_tmem_load()
                                    with cute.arch.elect_one():
                                        acc_pipeline.consumer_release(acc_consumer_state)
                                    acc_consumer_state.advance()
                            else:
                                if my_idx == my_subtile_cnt - 1:
                                    cute.arch.fence_view_async_tmem_load()
                                    with cute.arch.elect_one():
                                        acc_pipeline.consumer_release(acc_consumer_state)
                                    acc_consumer_state.advance()

                            if cutlass.const_expr(self.with_epilogue):
                                if has_bias != Int32(0):
                                    sub_col0 = real_idx * Int32(32)
                                    for p in cutlass.range_constexpr(0, n_vals, 2):
                                        tTR_rAcc[p], tTR_rAcc[p + 1] = add_rn_f32x2(
                                            tTR_rAcc[p],
                                            tTR_rAcc[p + 1],
                                            sBias[(wg_id, sub_col0 + Int32(p))],
                                            sBias[(wg_id, sub_col0 + Int32(p + 1))],
                                        )
                                if act_kind == Int32(1):
                                    for p in cutlass.range_constexpr(0, n_vals, 2):
                                        tTR_rAcc[p], tTR_rAcc[p + 1] = gelu_erf_pair_f32x2(
                                            tTR_rAcc[p], tTR_rAcc[p + 1]
                                        )
                            if cutlass.const_expr(self.with_residual):
                                if has_res != Int32(0):
                                    tTR_cC_sub = tTR_cC[(None, None, None, real_idx)]
                                    # Wait for current stage's prefetched cp.async group (keeping next stage in flight)
                                    if my_idx + Int32(1) < Int32(my_subtile_cnt):
                                        cute.arch.cp_async_wait_group(1)
                                    else:
                                        cute.arch.cp_async_wait_group(0)
                                    epilog_sync_barrier.arrive_and_wait()
                                    c0 = tTR_cC_sub[0]
                                    m_row = Int32(c0[0])
                                    r_my = m_row & Int32(127)
                                    n_col0 = Int32(c0[1])
                                    cur_stage_off = cutlass.Uint32((Int32(my_idx) & Int32(1)) << Int32(13))
                                    if m_row < m_total:
                                        row_swz = (r_my >> Int32(1)) & Int32(3)
                                        row_base_u32 = r_my << Int32(4)
                                        for chunk in cutlass.range_constexpr(4):
                                            q0 = chunk * 8
                                            if n_col0 + Int32(q0) < n_total:
                                                swz_c = Int32(chunk) ^ row_swz
                                                v0, v1, v2, v3 = lds128(
                                                    sRes_base
                                                    + cur_stage_off
                                                    + cutlass.Uint32((row_base_u32 + (swz_c << Int32(2))) << Int32(2))
                                                )
                                                f0, f1 = unpack_bf16x2_to_f32_pair(v0)
                                                tTR_rAcc[q0 + 0], tTR_rAcc[q0 + 1] = add_rn_f32x2(
                                                    tTR_rAcc[q0 + 0], tTR_rAcc[q0 + 1], f0, f1
                                                )
                                                f2, f3 = unpack_bf16x2_to_f32_pair(v1)
                                                tTR_rAcc[q0 + 2], tTR_rAcc[q0 + 3] = add_rn_f32x2(
                                                    tTR_rAcc[q0 + 2], tTR_rAcc[q0 + 3], f2, f3
                                                )
                                                f4, f5 = unpack_bf16x2_to_f32_pair(v2)
                                                tTR_rAcc[q0 + 4], tTR_rAcc[q0 + 5] = add_rn_f32x2(
                                                    tTR_rAcc[q0 + 4], tTR_rAcc[q0 + 5], f4, f5
                                                )
                                                f6, f7 = unpack_bf16x2_to_f32_pair(v3)
                                                tTR_rAcc[q0 + 6], tTR_rAcc[q0 + 7] = add_rn_f32x2(
                                                    tTR_rAcc[q0 + 6], tTR_rAcc[q0 + 7], f6, f7
                                                )
                                    if cutlass.const_expr(not self.use_tma_store):
                                        epilog_sync_barrier.arrive_and_wait()

                            if cutlass.const_expr(self.use_tma_store):
                                acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                                tRS_rC.store(acc_vec.to(self.c_dtype))
                                c_buffer = (num_prev_subtiles + Int32(subtile_idx)) % Int32(self.num_c_stage)
                                cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                                cute.arch.fence_proxy("async.shared", space="cta")
                                if warp_idx == self.epilogue_warp_id[0]:
                                    cute.arch.cp_async_bulk_wait_group(self.num_c_stage - 2, read=True)
                                epilog_sync_barrier.arrive_and_wait()
                                if warp_idx == self.epilogue_warp_id[0]:
                                    cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, real_idx)])
                                    c_pipeline.producer_commit()
                            else:
                                # Predicate EVERY 16B (8 BF16) STG.E.NA.128 chunk independently so
                                # N % 32 == 16 (and any N % 8 == 0) never writes OOB past row end!
                                tTR_rC.store(tTR_rAcc.load().to(self.c_dtype))
                                tTR_cC_sub = tTR_cC[(None, None, None, real_idx)]
                                tTR_gC_sub = tTR_gC[(None, None, None, real_idx)]
                                vec_elems = num_bits // self.c_dtype.width
                                r_flat = cute.logical_divide(cute.coalesce(tTR_rC), (vec_elems,))
                                g_flat = cute.logical_divide(cute.coalesce(tTR_gC_sub), (vec_elems,))
                                n_vecs = cute.size(tTR_rC.shape) // vec_elems
                                for vi in cutlass.range_constexpr(n_vecs):
                                    if cute.elem_less(tTR_cC_sub[vi * vec_elems], mC_mnl.shape):
                                        cute.copy(simt_atom, r_flat[((None, vi),)], g_flat[((None, vi),)])

                        if cutlass.const_expr(self.with_epilogue):
                            # Prevent WG warps from overwriting sBias in tile t+1 before peer warps finish reading tile t
                            if has_bias != Int32(0):
                                if cutlass.const_expr(self.num_epi_wg == 2):
                                    if wg_id == Int32(0):
                                        cute.arch.barrier(barrier_id=self.wg0_bias_bar_id, number_of_threads=128)
                                    else:
                                        cute.arch.barrier(barrier_id=self.wg1_bias_bar_id, number_of_threads=128)
                                else:
                                    epilog_sync_barrier.arrive_and_wait()

                        epi_tiles_executed = epi_tiles_executed + Int32(1)

                    if cutlass.const_expr(self.use_clc):
                        clc_pipeline.consumer_wait(clc_consumer_state)
                        c_resp = clc_response_base + clc_consumer_state.index
                        work_tile = tile_sched.work_tile_info_from_clc_response(c_resp)
                        clc_pipeline.consumer_release(clc_consumer_state)
                        clc_consumer_state.advance()
                    else:
                        tile_sched.advance_to_next_work()
                        work_tile = tile_sched.get_current_work()

                tmem_dealloc_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(acc_tmem_ptr)
                if cutlass.const_expr(self.use_tma_store):
                    c_pipeline.producer_tail()



def make_peak_gemm_entry(
    mma_tiler_mn: Tuple[int, int],
    cluster_shape_mn: Tuple[int, int],
    mma_inst_tile_k: int = 4,
    use_clc: bool = True,
    use_tma_store: bool = True,
    swizzle_size: int = 4,
    raster_along_m: bool = True,
    with_epilogue: bool = False,
    with_residual: bool = True,
    num_epi_wg: int = 1,
    is_persistent: bool = True,
    fp4_weights: bool = False,
    name: Optional[str] = None,
):
    gemm = Sm100PeakGemm(
        fp4_weights=fp4_weights,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        mma_inst_tile_k=mma_inst_tile_k,
        use_clc=use_clc,
        use_tma_store=use_tma_store,
        swizzle_size=swizzle_size,
        raster_along_m=raster_along_m,
        with_epilogue=with_epilogue,
        with_residual=with_residual,
        enable_pdl=True,
        num_epi_wg=num_epi_wg,
        is_persistent=is_persistent,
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
        has_bias: Int32,
        has_res: Int32,
        act_kind: Int32,
        max_active_clusters: Int32,
        pdl: Int32,
        stream: cuda.CUstream,
    ):
        gemm.aot_entry(
            mA, mB, mC, mSFA_u8, mSFB_u8, mBias, mRes,
            has_bias, has_res, act_kind, max_active_clusters, pdl, stream,
        )

    if name is not None:
        if hasattr(entry, "_func"):
            entry._func.__name__ = name
            entry._func.__qualname__ = name
        entry.__name__ = name
        entry.__qualname__ = name
    return entry


# =============================================================================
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
