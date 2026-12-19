"""Hopper (sm_90a) Dense Family 3 (S2): Swap-AB dual-box gate/up fused SwiGLU + 1x128 FP8.

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.utils import LayoutEnum, SmemAllocator, hopper_helpers as hh
from .common import (
    f32x2_to_bf16x2,
    fence_proxy_async_cta,
    fma_rn_f32,
    lds_f32,
    lds_v2_f32,
    mul_rn_f32,
    pdl_wait_fence,
    smem_ptr_to_u32,
    stmatrix_x4_trans_b16,
    sts_f32,
    sync_warp,
)

# =============================================================================
# Family 3 (S2, H200 dense SwiGLU): Swap-AB dual-box gate/up GEMM, epilogue SiLU(gate) * up + 1x128 FP8 quantize
# with keel's V2-path numerics (spec ~/fso-work/opt/specs/S2-h200-fused-swiglu.md r3, section 2.5).
#
# Port of make_moe_contig_swapab_gateup_sm90 (kernels/sm90/moe_gemm.py; not imported, the MoE cubins stay the same)
# to dense addressing: W [2I, K] = gate rows [0, I) | up rows [I, 2I) (the chunked layout keel and fso use on
# sm_90), X [M, K] (TMA zero-fills rows >= M), SX the activation scales [K/128][m_pad] (M fastest; keel's activation
# format and quantize_1x128_contract's), no expert ids. Tile (n_blk, b_blk): 128 gate rows b_blk*128.. and the
# matching 128 up rows I + b_blk*128.. (two TMA boxes per stage) x BLOCK_N tokens n_blk*BLOCK_N..; 1 producer WG +
# 2 math WGs (64 weight rows each), two accumulator sets, promote mul_rn(SW, SX) + fma_rn as V2 dense (bitwise the
# same bf16 gate / up as dense_bsfp8_gemm_*: the FUSED=False "pair" variant writes them for the bit test).
# Fused epilogue (per element; bit-identical to "V2 dense GEMM -> bf16 gu -> keel's sm_90 SiLU kernel"):
#   g = RN_bf16(final_g), u = RN_bf16(final_u); h = RN_bf16(silu_form ? tanh form : exp form) (common.py silu_mul_keel_*;
#   the exp form's division and the quant divisions take the exhaustively verified fast path, div.rn.f32 outside it)
#   amax over the 128 columns of the I block (warp shuffle + 8 x BLOCK_N smem, max.f32), floor bf16(1e-10),
#   qs = div.rn(448, amax), dequant = div.rn(1, qs), e4m3 = cvt.rn.satfinite(mul.rn(h, qs)) -> 128B-swizzled smem ->
#   TMA store (rows >= M clipped); HS[b_blk][tok] = tok < M ? dequant : 0 for tok < m_pad, nothing beyond.
# PDL: every global read / write after griddepcontrol.wait; runtime `trigger` (pdl != 0 only): 0 = never trigger
# dependents, 1 = thread 0 right after the wait, 2 = the producer after issuing its last TMA load.
# =============================================================================

from .common import (  # noqa: E402
    fabs_f32,
    fmax_f32,
    fp8x2_from_floats,
    pdl_launch_dependents_fence,
    quant_scales_keel,
    shfl_bfly_f32,
    shfl_bfly_u32,
    silu_exp_fast_ok,
    silu_mul_keel_exp_f32,
    silu_mul_keel_exp_fast_f32,
    silu_mul_keel_tanh_f32,
    sts_u16,
    sts_v2_f32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)

_SWIGLU_FLOOR_BF16_BITS = 0x2EDC0000  # float32(bf16(1e-10)), keel bsfp8_amax_floor


@cute.jit
def _swiglu_dq_swizzle_128b_offset(row: cutlass.Int32, col: cutlass.Int32) -> cutlass.Uint32:
    """128B swizzle over [ROW, 128] fp8 (the layout of the sOut TMA store box)."""
    swz = ((col >> cutlass.Int32(4)) ^ (row & cutlass.Int32(7))) << cutlass.Int32(4)
    return cutlass.Uint32((row << cutlass.Int32(7)) | swz | (col & cutlass.Int32(15)))


def make_dense_bsfp8_swapab_swiglu_sm90(
    BLOCK_N: int = 16,
    NUM_STAGES: int = 5,
    FUSED: bool = True,
):
    """Factory for the sm_90a dense dual-box Swap-AB gate/up GEMM: fused SwiGLU + 1x128 FP8 (FUSED) or bf16 pair."""
    assert BLOCK_N in (16, 32)
    BM = 128
    BK = 128
    NUM_MATH_THREADS = 256
    NUM_THREADS = 384
    QUADS = BLOCK_N // 8
    PRODUCER_REGS = 40
    MATH_REGS = 232
    SFA_STAGE_STRIDE = 32
    _sOut_annot = cute.ComposedLayout if FUSED else cute.Layout

    class DenseBsFp8SwapAbSwiGluSm90:
        @cute.jit
        def __call__(
            self,
            W: cute.Tensor,            # [2I, K] fp8 (gate rows | up rows)
            X: cute.Tensor,            # [M, K] fp8
            SW: cute.Tensor,           # [(2I/128) * (K/128)] f32
            SX: cute.Tensor,           # [m_pad, K/128] f32 col-major (M fastest)
            OUT: cute.Tensor,          # fused: HQ [M, I] fp8 | pair: GU [M, 2I] bf16
            SD: cute.Tensor,           # fused: HS [(I/128) * m_pad] f32 | pair: dummy [1] f32
            M: cutlass.Int32,
            I_dim: cutlass.Int32,
            K: cutlass.Int32,
            m_pad: cutlass.Int32,
            grid_x: cutlass.Int32,
            silu_form: cutlass.Int32,
            trigger: cutlass.Int32,
            w_cache_policy: cutlass.Int64,
            pdl: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            tiled_mma = hh.make_trivial_tiled_mma(
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                (2, 1, 1),
                (64, BLOCK_N),
            )
            sW_layout = hh.make_smem_layout_a(
                LayoutEnum.ROW_MAJOR, (BM, BLOCK_N, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sX_layout = hh.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (BM, BLOCK_N, BK), cutlass.Float8E4M3FN, NUM_STAGES
            )
            sSX_layout = cute.make_layout((BLOCK_N, 1, NUM_STAGES), stride=(1, BLOCK_N, SFA_STAGE_STRIDE))

            if cutlass.const_expr(FUSED):
                sOut_layout = cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BLOCK_N, BM, 1), stride=(BM, 1, BLOCK_N * BM))
                )
            else:
                sOut_layout = cute.make_layout((BLOCK_N, BM, 2), stride=(BM, 1, BLOCK_N * BM))
            tma_out, gOut_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), OUT, cute.select(sOut_layout, mode=[0, 1]), (BLOCK_N, BM),
                num_multicast=1,
            )
            tma_w, gW_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), W, cute.select(sW_layout, mode=[0, 1]), (BM, BK), num_multicast=1,
            )
            tma_x, gX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), X, cute.select(sX_layout, mode=[0, 1]), (BLOCK_N, BK),
                num_multicast=1,
            )
            tma_sx, gSX_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), SX, cute.select(sSX_layout, mode=[0, 1]), (BLOCK_N, 1),
                num_multicast=1,
            )

            AMAX_F32 = (9 * BLOCK_N) if FUSED else 4  # fused: sAmax[8][BLOCK_N] + per-token qs[BLOCK_N]

            @cute.struct
            class SharedStorage:
                sOut: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float8E4M3FN if FUSED else cutlass.BFloat16,
                        cute.cosize(sOut_layout),
                    ],
                    1024,
                ]
                sAmax: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, AMAX_F32], 128]
                sWg: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sWu: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NUM_STAGES * SFA_STAGE_STRIDE], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            smem_bytes = ((SharedStorage.size_in_bytes() + 1023) // 1024) * 1024
            assert smem_bytes + 1024 <= 232448, f"dense SwapAB-SwiGLU SMEM {smem_bytes} > 232448"

            if pdl != cutlass.Int32(0):
                self._kernel(
                    tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_out, gOut_tma,
                    SW, SD, M, I_dim, K, m_pad, silu_form, trigger, w_cache_policy, pdl,
                    tiled_mma, sW_layout, sX_layout, sSX_layout, sOut_layout,
                ).launch(
                    grid=[grid_x, 1, 1],
                    block=[NUM_THREADS, 1, 1],
                    smem=smem_bytes,
                    stream=stream,
                    use_pdl=True,
                    min_blocks_per_mp=1,
                )
            else:
                self._kernel(
                    tma_w, gW_tma, tma_x, gX_tma, tma_sx, gSX_tma, tma_out, gOut_tma,
                    SW, SD, M, I_dim, K, m_pad, silu_form, trigger, w_cache_policy, pdl,
                    tiled_mma, sW_layout, sX_layout, sSX_layout, sOut_layout,
                ).launch(
                    grid=[grid_x, 1, 1],
                    block=[NUM_THREADS, 1, 1],
                    smem=smem_bytes,
                    stream=stream,
                    use_pdl=False,
                    min_blocks_per_mp=1,
                )

        @cute.kernel
        def _kernel(
            self,
            tma_w: cute.CopyAtom, gW_tma: cute.Tensor,
            tma_x: cute.CopyAtom, gX_tma: cute.Tensor,
            tma_sx: cute.CopyAtom, gSX_tma: cute.Tensor,
            tma_out: cute.CopyAtom, gOut_tma: cute.Tensor,
            SW: cute.Tensor,
            SD: cute.Tensor,
            M: cutlass.Int32,
            I_dim: cutlass.Int32,
            K: cutlass.Int32,
            m_pad: cutlass.Int32,
            silu_form: cutlass.Int32,
            trigger: cutlass.Int32,
            w_cache_policy: cutlass.Int64,
            pdl: cutlass.Int32,
            tiled_mma: cute.TiledMma,
            sW_layout: cute.ComposedLayout,
            sX_layout: cute.ComposedLayout,
            sSX_layout: cute.Layout,
            sOut_layout: _sOut_annot,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdimx, _, _ = cute.arch.grid_dim()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & cutlass.Int32(31)

            AMAX_F32 = (9 * BLOCK_N) if FUSED else 4  # fused: sAmax[8][BLOCK_N] + per-token qs[BLOCK_N]

            @cute.struct
            class SharedStorage:
                sOut: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float8E4M3FN if FUSED else cutlass.BFloat16,
                        cute.cosize(sOut_layout),
                    ],
                    1024,
                ]
                sAmax: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, AMAX_F32], 128]
                sWg: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sWu: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sW_layout)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sX_layout)], 1024]
                sSX: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NUM_STAGES * SFA_STAGE_STRIDE], 128]
                mbar_arr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, NUM_STAGES * 2], 8]

            smem = SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sWg = storage.sWg.get_tensor(sW_layout.outer, swizzle=sW_layout.inner)
            sWu = storage.sWu.get_tensor(sW_layout.outer, swizzle=sW_layout.inner)
            sX = storage.sX.get_tensor(sX_layout.outer, swizzle=sX_layout.inner)
            sSX = storage.sSX.get_tensor(sSX_layout)
            if cutlass.const_expr(FUSED):
                sOut = storage.sOut.get_tensor(sOut_layout.outer, swizzle=sOut_layout.inner)
            else:
                sOut = storage.sOut.get_tensor(sOut_layout)

            if warp_idx == cutlass.Int32(8):
                cpasync.prefetch_descriptor(tma_w)
                cpasync.prefetch_descriptor(tma_x)
                cpasync.prefetch_descriptor(tma_sx)
                cpasync.prefetch_descriptor(tma_out)

            tma_tx_bytes = 2 * BM * BK + BLOCK_N * BK + BLOCK_N * 4
            pipe = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_arr.data_ptr(),
                num_stages=NUM_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                tx_count=tma_tx_bytes,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                mcast_mode_mn=(1, 1),
                enable_multicast_signaling=False,
                defer_sync=True,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            # trigger: bits 0-1 = PDL trigger position (0 none, 1 after the wait, 2 after the last TMA load); bit 2 =
            # W prefetch (the producer issues the static weight tiles of its first NUM_STAGES k-blocks before its
            # griddepcontrol.wait; X / SX, every output and every other warp stay after the wait).
            trig_pos = trigger & cutlass.Int32(3)
            w_pref = (trigger >> cutlass.Int32(2)) & cutlass.Int32(1)
            if pdl != cutlass.Int32(0):
                defer_wait = cutlass.Int32(0)
                if w_pref != cutlass.Int32(0):
                    if warp_idx == cutlass.Int32(8):
                        defer_wait = cutlass.Int32(1)
                if defer_wait == cutlass.Int32(0):
                    pdl_wait_fence()
                if trig_pos == cutlass.Int32(1):
                    if tidx == cutlass.Int32(0):
                        pdl_launch_dependents_fence()

            kb_total = K >> cutlass.Int32(7)
            n_blocks = I_dim >> cutlass.Int32(7)
            tiles_n = (M + cutlass.Int32(BLOCK_N - 1)) // cutlass.Int32(BLOCK_N)
            total_blocks = n_blocks * tiles_n

            if warp_idx >= cutlass.Int32(8):
                cute.arch.setmaxregister_decrease(PRODUCER_REGS)
                if warp_idx == cutlass.Int32(8):
                    gW_tiled = cute.local_tile(gW_tma, (BM, BK), (None, None))
                    gX_tiled = cute.local_tile(gX_tma, (BLOCK_N, BK), (None, None))
                    gSX_tiled = cute.local_tile(gSX_tma, (BLOCK_N, 1), (None, None))
                    tWgs, tWgg = cpasync.tma_partition(
                        tma_w, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sWg, 0, 2), cute.group_modes(gW_tiled, 0, 2),
                    )
                    tWus, tWug = cpasync.tma_partition(
                        tma_w, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sWu, 0, 2), cute.group_modes(gW_tiled, 0, 2),
                    )
                    tXsX, tXgX = cpasync.tma_partition(
                        tma_x, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sX, 0, 2), cute.group_modes(gX_tiled, 0, 2),
                    )
                    tSXs, tSXg = cpasync.tma_partition(
                        tma_sx, cutlass.Int32(0), cute.make_layout(1),
                        cute.group_modes(sSX, 0, 2), cute.group_modes(gSX_tiled, 0, 2),
                    )
                    prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NUM_STAGES)
                    blk_idx = bidx
                    # W prefetch (pdl != 0 and trigger bit 2): the first block's first n_pre stages get their
                    # barrier armed with the full tx count and the two weight tiles issued before the wait; their
                    # X / SX tiles follow after the wait (pre_state walks the same stages again).
                    n_pre = cutlass.Int32(0)
                    if pdl != cutlass.Int32(0):
                        if w_pref != cutlass.Int32(0):
                            if blk_idx < total_blocks:
                                n_pre = cutlass.min(kb_total, cutlass.Int32(NUM_STAGES))
                                p_n_blk = blk_idx // n_blocks
                                p_b_blk = blk_idx - p_n_blk * n_blocks
                                pWg_t = tWgg[(None, p_b_blk, None)]
                                pWu_t = tWug[(None, p_b_blk + n_blocks, None)]
                                for kb in cutlass.range(n_pre, unroll=1):
                                    pipe.producer_acquire(prod_state)
                                    mbar_ptr = pipe.producer_get_barrier(prod_state)
                                    st = prod_state.index
                                    cute.copy(tma_w, pWg_t[(None, kb)], tWgs[(None, st)], tma_bar_ptr=mbar_ptr, cache_policy=w_cache_policy)
                                    cute.copy(tma_w, pWu_t[(None, kb)], tWus[(None, st)], tma_bar_ptr=mbar_ptr, cache_policy=w_cache_policy)
                                    prod_state.advance()
                            pdl_wait_fence()
                    pre_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NUM_STAGES)
                    while blk_idx < total_blocks:
                        n_blk = blk_idx // n_blocks
                        b_blk = blk_idx - n_blk * n_blocks
                        tWg_t = tWgg[(None, b_blk, None)]
                        tWu_t = tWug[(None, b_blk + n_blocks, None)]
                        tXg_t = tXgX[(None, n_blk, None)]
                        tSXg_t = tSXg[(None, n_blk, None)]
                        for kb in cutlass.range(kb_total, unroll=4):
                            if kb < n_pre:
                                mbar_ptr = pipe.producer_get_barrier(pre_state)
                                st = pre_state.index
                                cute.copy(tma_x, tXg_t[(None, kb)], tXsX[(None, st)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_sx, tSXg_t[(None, kb)], tSXs[(None, st)], tma_bar_ptr=mbar_ptr)
                                pre_state.advance()
                            else:
                                pipe.producer_acquire(prod_state)
                                mbar_ptr = pipe.producer_get_barrier(prod_state)
                                st = prod_state.index
                                cute.copy(tma_w, tWg_t[(None, kb)], tWgs[(None, st)], tma_bar_ptr=mbar_ptr, cache_policy=w_cache_policy)
                                cute.copy(tma_w, tWu_t[(None, kb)], tWus[(None, st)], tma_bar_ptr=mbar_ptr, cache_policy=w_cache_policy)
                                cute.copy(tma_x, tXg_t[(None, kb)], tXsX[(None, st)], tma_bar_ptr=mbar_ptr)
                                cute.copy(tma_sx, tSXg_t[(None, kb)], tSXs[(None, st)], tma_bar_ptr=mbar_ptr)
                                pipe.producer_commit(prod_state)
                                prod_state.advance()
                        n_pre = cutlass.Int32(0)
                        blk_idx = blk_idx + gdimx
                    if pdl != cutlass.Int32(0):
                        if trig_pos == cutlass.Int32(2):
                            pdl_launch_dependents_fence()
                    pipe.producer_tail(prod_state)
            else:
                cute.arch.setmaxregister_increase(MATH_REGS)
                wg_u = cute.arch.make_warp_uniform(warp_idx >> cutlass.Int32(2))
                thr_mma = tiled_mma.get_slice(wg_u * cutlass.Int32(128))
                tCsWg = thr_mma.partition_A(sWg)
                tCsWu = thr_mma.partition_A(sWu)
                tCsX = thr_mma.partition_B(sX)
                tCrWg = tiled_mma.make_fragment_A(tCsWg)
                tCrWu = tiled_mma.make_fragment_A(tCsWu)
                tCrX = tiled_mma.make_fragment_B(tCsX)

                acc_shape = tiled_mma.partition_shape_C((BM, BLOCK_N))
                acc_g = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                acc_u = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                final_g = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                final_u = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                r_sg0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                r_sg1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                r_su0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                r_su1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                num_k_sub = BK // 32

                scale_off_b = cutlass.Uint32((lane_idx & cutlass.Int32(3)) << cutlass.Int32(3))
                sSX_lane_base = smem_ptr_to_u32(storage.sSX.data_ptr()) + scale_off_b
                sOut_base = smem_ptr_to_u32(storage.sOut.data_ptr())
                amax_base = smem_ptr_to_u32(storage.sAmax.data_ptr())
                math_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NUM_MATH_THREADS)
                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_STAGES)

                gOut_tiled = cute.local_tile(gOut_tma, (BLOCK_N, BM), (None, None))
                tDsD, tDgD = cpasync.tma_partition(
                    tma_out, cutlass.Int32(0), cute.make_layout(1),
                    cute.group_modes(sOut, 0, 2), cute.group_modes(gOut_tiled, 0, 2),
                )

                if cutlass.const_expr(not FUSED):
                    tid_off = cutlass.Int32(0)
                    if lane_idx < cutlass.Int32(8):
                        tid_off = lane_idx * cutlass.Int32(BM)
                    elif lane_idx < cutlass.Int32(16):
                        tid_off = (lane_idx - cutlass.Int32(8)) * cutlass.Int32(BM) + cutlass.Int32(8)
                    elif lane_idx < cutlass.Int32(24):
                        tid_off = (lane_idx - cutlass.Int32(8)) * cutlass.Int32(BM)
                    else:
                        tid_off = (lane_idx - cutlass.Int32(16)) * cutlass.Int32(BM) + cutlass.Int32(8)
                    stsm_lane_bytes = cutlass.Uint32((warp_idx * cutlass.Int32(16) + tid_off) << cutlass.Int32(1))
                else:
                    j_0 = warp_idx * cutlass.Int32(16) + (lane_idx >> cutlass.Int32(2))
                    tok_lo = (lane_idx & cutlass.Int32(3)) << cutlass.Int32(1)
                    odd_row = ((lane_idx >> cutlass.Int32(2)) & cutlass.Int32(1)) != cutlass.Int32(0)
                    floor_v = u32_as_float(cutlass.Uint32(_SWIGLU_FLOOR_BF16_BITS))

                UNROLL_K = 4
                blk_idx = bidx
                while blk_idx < total_blocks:
                    n_blk = blk_idx // n_blocks
                    b_blk = blk_idx - n_blk * n_blocks
                    n_global = n_blk * cutlass.Int32(BLOCK_N)
                    final_g.fill(0.0)
                    final_u.fill(0.0)
                    sw_g_base = b_blk * kb_total
                    sw_u_base = sw_g_base + n_blocks * kb_total

                    peek = pipe.consumer_try_wait(cons_state)
                    for kb in cutlass.range(kb_total, unroll=UNROLL_K):
                        sw_g = SW[sw_g_base + kb]
                        sw_u = SW[sw_u_base + kb]
                        pipe.consumer_wait(cons_state, peek)
                        st = cute.arch.make_warp_uniform(cons_state.index)
                        warpgroup.fence()
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                        for k_sub in cutlass.range_constexpr(num_k_sub):
                            cute.gemm(tiled_mma, acc_g, tCrWg[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_g)
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                        for k_sub in cutlass.range_constexpr(num_k_sub):
                            cute.gemm(tiled_mma, acc_u, tCrWu[(None, None, k_sub, st)], tCrX[(None, None, k_sub, st)], acc_u)
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                        warpgroup.commit_group()
                        sx_st = sSX_lane_base + cutlass.Uint32(st * cutlass.Int32(SFA_STAGE_STRIDE * 4))
                        for q in cutlass.range_constexpr(QUADS):
                            sx0, sx1 = lds_v2_f32(sx_st + cutlass.Uint32(q * 32))
                            r_sg0[q] = mul_rn_f32(sw_g, sx0)
                            r_sg1[q] = mul_rn_f32(sw_g, sx1)
                            r_su0[q] = mul_rn_f32(sw_u, sx0)
                            r_su1[q] = mul_rn_f32(sw_u, sx1)
                        fence_proxy_async_cta()
                        sync_warp()
                        warpgroup.wait_group(0)
                        pipe.consumer_release(cons_state)
                        cons_state.advance()
                        if kb + cutlass.Int32(1) < kb_total:
                            peek = pipe.consumer_try_wait(cons_state)
                        for q in cutlass.range_constexpr(QUADS):
                            sg0 = r_sg0[q]
                            sg1 = r_sg1[q]
                            su0 = r_su0[q]
                            su1 = r_su1[q]
                            final_g[((0, 0, q), 0, 0)] = fma_rn_f32(sg0, acc_g[((0, 0, q), 0, 0)], final_g[((0, 0, q), 0, 0)])
                            final_g[((1, 0, q), 0, 0)] = fma_rn_f32(sg1, acc_g[((1, 0, q), 0, 0)], final_g[((1, 0, q), 0, 0)])
                            final_g[((0, 1, q), 0, 0)] = fma_rn_f32(sg0, acc_g[((0, 1, q), 0, 0)], final_g[((0, 1, q), 0, 0)])
                            final_g[((1, 1, q), 0, 0)] = fma_rn_f32(sg1, acc_g[((1, 1, q), 0, 0)], final_g[((1, 1, q), 0, 0)])
                            final_u[((0, 0, q), 0, 0)] = fma_rn_f32(su0, acc_u[((0, 0, q), 0, 0)], final_u[((0, 0, q), 0, 0)])
                            final_u[((1, 0, q), 0, 0)] = fma_rn_f32(su1, acc_u[((1, 0, q), 0, 0)], final_u[((1, 0, q), 0, 0)])
                            final_u[((0, 1, q), 0, 0)] = fma_rn_f32(su0, acc_u[((0, 1, q), 0, 0)], final_u[((0, 1, q), 0, 0)])
                            final_u[((1, 1, q), 0, 0)] = fma_rn_f32(su1, acc_u[((1, 1, q), 0, 0)], final_u[((1, 1, q), 0, 0)])

                    if cutlass.const_expr(not FUSED):
                        # Debug "pair" variant: bf16 gate tile -> GU[:, b_blk*128..], up tile -> GU[:, I + b_blk*128..].
                        if tidx == cutlass.Int32(0):
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        math_bar.arrive_and_wait()
                        up_off_b = cutlass.Uint32(BLOCK_N * BM * 2)
                        for i in cutlass.range_constexpr(QUADS // 2):
                            q0 = i * 2
                            q1 = q0 + 1
                            row_b = stsm_lane_bytes + cutlass.Uint32(i * 16 * BM * 2)
                            stmatrix_x4_trans_b16(
                                sOut_base + row_b,
                                f32x2_to_bf16x2(final_g[((0, 0, q0), 0, 0)], final_g[((1, 0, q0), 0, 0)]),
                                f32x2_to_bf16x2(final_g[((0, 1, q0), 0, 0)], final_g[((1, 1, q0), 0, 0)]),
                                f32x2_to_bf16x2(final_g[((0, 0, q1), 0, 0)], final_g[((1, 0, q1), 0, 0)]),
                                f32x2_to_bf16x2(final_g[((0, 1, q1), 0, 0)], final_g[((1, 1, q1), 0, 0)]),
                            )
                            stmatrix_x4_trans_b16(
                                sOut_base + up_off_b + row_b,
                                f32x2_to_bf16x2(final_u[((0, 0, q0), 0, 0)], final_u[((1, 0, q0), 0, 0)]),
                                f32x2_to_bf16x2(final_u[((0, 1, q0), 0, 0)], final_u[((1, 1, q0), 0, 0)]),
                                f32x2_to_bf16x2(final_u[((0, 0, q1), 0, 0)], final_u[((1, 0, q1), 0, 0)]),
                                f32x2_to_bf16x2(final_u[((0, 1, q1), 0, 0)], final_u[((1, 1, q1), 0, 0)]),
                            )
                        cute.arch.fence_view_async_shared()
                        math_bar.arrive_and_wait()
                        if tidx == cutlass.Int32(0):
                            cute.copy(tma_out, tDsD[(None, 0)], tDgD[(None, n_blk, b_blk)])
                            cute.copy(tma_out, tDsD[(None, 1)], tDgD[(None, n_blk, n_blocks + b_blk)])
                            cute.arch.cp_async_bulk_commit_group()
                    else:
                        # h = RN_bf16(SiLU(g) * u) with keel's V2 numerics, g / u the RN_bf16 of the fp32 finals.
                        # Padded tokens (tok >= M: X rows zero-filled by TMA) get g = 1, u = 0 so they stay on the
                        # division fast path; their h is never stored (HQ clips rows >= M, HS writes 0 for them).
                        # Exp form: every element on the verified fast path first, then one exact (div.rn.f32) redo
                        # of the thread's elements when any g is outside the verified range (rare).
                        r_h0 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        r_h1 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        r_g0 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        r_g1 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        r_u0 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        r_u1 = cute.make_rmem_tensor((QUADS,), cutlass.Uint32)
                        for q in cutlass.range_constexpr(QUADS):
                            t0 = n_global + cutlass.Int32(q * 8) + tok_lo
                            keep = cutlass.Uint32(0)
                            if t0 < M:
                                keep = keep | cutlass.Uint32(0x0000FFFF)
                            if (t0 + cutlass.Int32(1)) < M:
                                keep = keep | cutlass.Uint32(0xFFFF0000)
                            pad_g = cutlass.Uint32(0x3F803F80) & (keep ^ cutlass.Uint32(0xFFFFFFFF))
                            r_g0[q] = (f32x2_to_bf16x2(final_g[((0, 0, q), 0, 0)], final_g[((1, 0, q), 0, 0)]) & keep) | pad_g
                            r_g1[q] = (f32x2_to_bf16x2(final_g[((0, 1, q), 0, 0)], final_g[((1, 1, q), 0, 0)]) & keep) | pad_g
                            r_u0[q] = f32x2_to_bf16x2(final_u[((0, 0, q), 0, 0)], final_u[((1, 0, q), 0, 0)]) & keep
                            r_u1[q] = f32x2_to_bf16x2(final_u[((0, 1, q), 0, 0)], final_u[((1, 1, q), 0, 0)]) & keep
                        if silu_form == cutlass.Int32(0):
                            all_ok = cutlass.Int32(1)
                            for q in cutlass.range_constexpr(QUADS):
                                g00, g01 = unpack_bf16x2_to_f32_pair(r_g0[q])
                                g10, g11 = unpack_bf16x2_to_f32_pair(r_g1[q])
                                u00, u01 = unpack_bf16x2_to_f32_pair(r_u0[q])
                                u10, u11 = unpack_bf16x2_to_f32_pair(r_u1[q])
                                r_h0[q] = f32x2_to_bf16x2(silu_mul_keel_exp_fast_f32(g00, u00), silu_mul_keel_exp_fast_f32(g01, u01))
                                r_h1[q] = f32x2_to_bf16x2(silu_mul_keel_exp_fast_f32(g10, u10), silu_mul_keel_exp_fast_f32(g11, u11))
                                all_ok = all_ok & silu_exp_fast_ok(g00) & silu_exp_fast_ok(g01) & silu_exp_fast_ok(g10) & silu_exp_fast_ok(g11)
                            if all_ok == cutlass.Int32(0):
                                for q in cutlass.range_constexpr(QUADS):
                                    g00, g01 = unpack_bf16x2_to_f32_pair(r_g0[q])
                                    g10, g11 = unpack_bf16x2_to_f32_pair(r_g1[q])
                                    u00, u01 = unpack_bf16x2_to_f32_pair(r_u0[q])
                                    u10, u11 = unpack_bf16x2_to_f32_pair(r_u1[q])
                                    r_h0[q] = f32x2_to_bf16x2(silu_mul_keel_exp_f32(g00, u00), silu_mul_keel_exp_f32(g01, u01))
                                    r_h1[q] = f32x2_to_bf16x2(silu_mul_keel_exp_f32(g10, u10), silu_mul_keel_exp_f32(g11, u11))
                        else:
                            for q in cutlass.range_constexpr(QUADS):
                                g00, g01 = unpack_bf16x2_to_f32_pair(r_g0[q])
                                g10, g11 = unpack_bf16x2_to_f32_pair(r_g1[q])
                                u00, u01 = unpack_bf16x2_to_f32_pair(r_u0[q])
                                u10, u11 = unpack_bf16x2_to_f32_pair(r_u1[q])
                                r_h0[q] = f32x2_to_bf16x2(silu_mul_keel_tanh_f32(g00, u00), silu_mul_keel_tanh_f32(g01, u01))
                                r_h1[q] = f32x2_to_bf16x2(silu_mul_keel_tanh_f32(g10, u10), silu_mul_keel_tanh_f32(g11, u11))

                        r_ax0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                        r_ax1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                        for q in cutlass.range_constexpr(QUADS):
                            f00, f01 = unpack_bf16x2_to_f32_pair(r_h0[q])
                            f10, f11 = unpack_bf16x2_to_f32_pair(r_h1[q])
                            a0 = fmax_f32(fabs_f32(f00), fabs_f32(f10))
                            a1 = fmax_f32(fabs_f32(f01), fabs_f32(f11))
                            a0 = fmax_f32(a0, shfl_bfly_f32(a0, cutlass.Int32(4)))
                            a0 = fmax_f32(a0, shfl_bfly_f32(a0, cutlass.Int32(8)))
                            a0 = fmax_f32(a0, shfl_bfly_f32(a0, cutlass.Int32(16)))
                            a1 = fmax_f32(a1, shfl_bfly_f32(a1, cutlass.Int32(4)))
                            a1 = fmax_f32(a1, shfl_bfly_f32(a1, cutlass.Int32(8)))
                            a1 = fmax_f32(a1, shfl_bfly_f32(a1, cutlass.Int32(16)))
                            r_ax0[q] = a0
                            r_ax1[q] = a1

                        if lane_idx < cutlass.Int32(4):
                            w_base_b = amax_base + cutlass.Uint32((warp_idx * cutlass.Int32(BLOCK_N) + tok_lo) << cutlass.Int32(2))
                            for q in cutlass.range_constexpr(QUADS):
                                sts_v2_f32(w_base_b + cutlass.Uint32(q * 32), r_ax0[q], r_ax1[q])
                        if tidx == cutlass.Int32(0):
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        math_bar.arrive_and_wait()

                        # One thread per token (tidx < BLOCK_N, warp 0): amax over the 8 math warps (max.f32, floor
                        # bf16(1e-10)), qs = div.rn(448, amax), dq = div.rn(1, qs) (quant_scales_keel: verified, no call),
                        # qs -> smem, HS[b_blk][tok] = tok < M ? dq : 0 for tok < m_pad (the buffer has
                        # m_pad rows). Each token's scales are computed once, not by every thread that holds the token.
                        qs_base = amax_base + cutlass.Uint32(8 * BLOCK_N * 4)
                        if tidx < cutlass.Int32(BLOCK_N):
                            col_b = cutlass.Uint32(tidx << cutlass.Int32(2))
                            m = lds_f32(amax_base + col_b)
                            for w_i in cutlass.range_constexpr(1, 8):
                                m = fmax_f32(m, lds_f32(amax_base + cutlass.Uint32(w_i * BLOCK_N * 4) + col_b))
                            am = fmax_f32(m, floor_v)
                            qs, dq = quant_scales_keel(am)
                            sts_f32(qs_base + col_b, qs)
                            tok = n_global + tidx
                            if tok < m_pad:
                                SD[cutlass.Int64(b_blk) * cutlass.Int64(m_pad) + cutlass.Int64(tok)] = (
                                    dq if tok < M else cutlass.Float32(0.0)
                                )
                        math_bar.arrive_and_wait()
                        r_qs0 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                        r_qs1 = cute.make_rmem_tensor((QUADS,), cutlass.Float32)
                        tok_qs_b = qs_base + cutlass.Uint32(tok_lo << cutlass.Int32(2))
                        for q in cutlass.range_constexpr(QUADS):
                            qs0, qs1 = lds_v2_f32(tok_qs_b + cutlass.Uint32(q * 32))
                            r_qs0[q] = qs0
                            r_qs1[q] = qs1

                        col0_even = j_0 - (cutlass.Int32(1) if odd_row else cutlass.Int32(0))
                        tok_off_row = tok_lo + (cutlass.Int32(1) if odd_row else cutlass.Int32(0))
                        for q in cutlass.range_constexpr(QUADS):
                            qs0 = r_qs0[q]
                            qs1 = r_qs1[q]
                            tok_q = cutlass.Int32(q * 8) + tok_off_row
                            for s_c in cutlass.range_constexpr(2):
                                f0, f1 = unpack_bf16x2_to_f32_pair(r_h0[q] if cutlass.const_expr(s_c == 0) else r_h1[q])
                                qv = fp8x2_from_floats(mul_rn_f32(f0, qs0), mul_rn_f32(f1, qs1))
                                send_b = (qv & cutlass.Uint32(0xFF)) if odd_row else (qv >> cutlass.Uint32(8))
                                recv_b = shfl_bfly_u32(send_b, cutlass.Int32(4))
                                pair16 = (
                                    (recv_b | (qv & cutlass.Uint32(0xFF00)))
                                    if odd_row
                                    else ((qv & cutlass.Uint32(0xFF)) | (recv_b << cutlass.Uint32(8)))
                                )
                                sts_u16(
                                    sOut_base + _swiglu_dq_swizzle_128b_offset(tok_q, col0_even + cutlass.Int32(s_c * 8)),
                                    cutlass.Uint16(pair16),
                                )

                        cute.arch.fence_view_async_shared()
                        math_bar.arrive_and_wait()
                        if tidx == cutlass.Int32(0):
                            cute.copy(tma_out, tDsD[(None, 0)], tDgD[(None, n_blk, b_blk)])
                            cute.arch.cp_async_bulk_commit_group()
                    blk_idx = blk_idx + gdimx

                if tidx == cutlass.Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                math_bar.arrive_and_wait()

    tag = f"dense_bsfp8_gemm_swapab_{'swiglu' if FUSED else 'pair'}_{BM}x{BLOCK_N}_s{NUM_STAGES}"
    DenseBsFp8SwapAbSwiGluSm90.__name__ = tag
    DenseBsFp8SwapAbSwiGluSm90.__qualname__ = tag
    return DenseBsFp8SwapAbSwiGluSm90()
