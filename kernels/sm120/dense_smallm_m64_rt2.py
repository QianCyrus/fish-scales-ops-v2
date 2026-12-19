"""SM120 small-M m64 and m16_rt2 (bf16x & prequant) kernels."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.sm120.dense_views import smallm_prequant_views
from kernels.common.epilogue import (
    add_rn_f32,
    apply_dense_epilogue,
    bf16_u16_to_f32,
    ldg32_nc,
    ldg64_nc_noalloc,
    lds64,
    lds8,
    lds_f32,
    sts_f32,
)
from kernels.common.mma_sm120 import f32_to_bf16_u16, mma_m16n8k32_mxf8_f32
from kernels.common.sync import pdl_prologue_gated
from .dense_smallm_rings import (
    _KW,
    _M16_RT2_CB,
    _M16_RT2_MTILE,
    _M16_RT2_RS,
    _M16_RT2_SMEM_BYTES,
    _M16_RT2_XB_BYTES,
    _M16_RT2_XQ_BYTES,
    _M64_CB,
    _M64_M16_CB,
    _M64_M16_MTILE,
    _M64_M16_RS,
    _M64_M16_XB_BYTES,
    _M64_M16_XQ_BYTES,
    _M64_MTILE,
    _M64_RS,
    _M64_SMEM_BYTES,
    _M64_XB_BYTES,
    _M64_XQ_BYTES,
    _RED_STRIDE,
    _THREADS,
    _rt1_consume_ring,
    _rt1_preload8,
    _rt2_preload8,
    _smallm_m16_reduce_store,
    _smallm_m32_reduce_store,
    _stage_x_bf16,
    _stage_x_prequant,
)

# 7. dense_smallm_bf16x_sm120 (G2 fused, M in 9..64 via grid.y=1..2, RT=1, 87 KiB)
# =============================================================================

@cute.kernel
def _dense_smallm_bf16x_kernel(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M64_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)
    m_base = bidy << cutlass.Int32(5)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M64_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if m_cur <= cutlass.Int32(_M64_M16_MTILE):
            xs_b_m16 = xs_q_base + cutlass.Uint32(_M64_M16_XQ_BYTES)
            red_m16 = xs_b_m16 + cutlass.Uint32(_M64_M16_XB_BYTES)
            if nb <= cutlass.Int32(_M64_M16_CB):
                b_rem = nb - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

                _stage_x_bf16(
                    X_i64, xs_q_base, xs_b_m16, K,
                    m_base, m_cur, cutlass.Int32(0), nb, tidx,
                    _M64_M16_RS, _M64_M16_CB,
                )
                tg = bidx
                while tg < ntg:
                    tg_next = tg + gdim
                    acc16 = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                    acc16.fill(0.0)
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_m16, acc16,
                        tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                        2, _M64_M16_RS, _M64_M16_CB, True,
                    )
                    need_bar = cutlass.Int32(0)
                    if tg_next < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m16_reduce_store(
                        acc16, red_m16, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg_next
            else:
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
                tg = bidx
                while tg < ntg:
                    acc16 = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                    acc16.fill(0.0)
                    chunk_b0 = cutlass.Int32(0)
                    while chunk_b0 < nb:
                        rem = nb - chunk_b0
                        nbc = cutlass.Int32(_M64_M16_CB)
                        if rem < nbc:
                            nbc = rem
                        b_rem = nbc - wk
                        j_valid = cutlass.Int32(0)
                        if b_rem > cutlass.Int32(0):
                            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                        _rt1_preload8(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        )
                        _stage_x_bf16(
                            X_i64, xs_q_base, xs_b_m16, K,
                            m_base, m_cur, chunk_b0, nbc, tidx,
                            _M64_M16_RS, _M64_M16_CB,
                        )
                        _rt1_consume_ring(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            xs_q_base, xs_b_m16, acc16,
                            tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                            2, _M64_M16_RS, _M64_M16_CB, False,
                        )
                        if chunk_b0 + cutlass.Int32(_M64_M16_CB) < nb:
                            cute.arch.barrier()
                        chunk_b0 = chunk_b0 + cutlass.Int32(_M64_M16_CB)
                    need_bar = cutlass.Int32(0)
                    if tg + gdim < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m16_reduce_store(
                        acc16, red_m16, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg + gdim
        else:
            xs_b_base = xs_q_base + cutlass.Uint32(_M64_XQ_BYTES)
            red_base = xs_b_base + cutlass.Uint32(_M64_XB_BYTES)
            if nb <= cutlass.Int32(_M64_CB):
                b_rem = nb - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

                _stage_x_bf16(
                    X_i64, xs_q_base, xs_b_base, K,
                    m_base, m_cur, cutlass.Int32(0), nb, tidx,
                    _M64_RS, _M64_CB,
                )
                tg = bidx
                while tg < ntg:
                    tg_next = tg + gdim
                    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
                    acc.fill(0.0)
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                        4, _M64_RS, _M64_CB, True,
                    )
                    need_bar = cutlass.Int32(0)
                    if tg_next < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m32_reduce_store(
                        acc, red_base, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg_next
            else:
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
                tg = bidx
                while tg < ntg:
                    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
                    acc.fill(0.0)
                    chunk_b0 = cutlass.Int32(0)
                    while chunk_b0 < nb:
                        rem = nb - chunk_b0
                        nbc = cutlass.Int32(_M64_CB)
                        if rem < nbc:
                            nbc = rem
                        b_rem = nbc - wk
                        j_valid = cutlass.Int32(0)
                        if b_rem > cutlass.Int32(0):
                            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                        _rt1_preload8(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        )
                        _stage_x_bf16(
                            X_i64, xs_q_base, xs_b_base, K,
                            m_base, m_cur, chunk_b0, nbc, tidx,
                            _M64_RS, _M64_CB,
                        )
                        _rt1_consume_ring(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            xs_q_base, xs_b_base, acc,
                            tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                            4, _M64_RS, _M64_CB, False,
                        )
                        if chunk_b0 + cutlass.Int32(_M64_CB) < nb:
                            cute.arch.barrier()
                        chunk_b0 = chunk_b0 + cutlass.Int32(_M64_CB)
                    need_bar = cutlass.Int32(0)
                    if tg + gdim < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m32_reduce_store(
                        acc, red_base, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg + gdim
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_bf16x_sm120(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    grid_y: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_smallm_bf16x_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_bf16x_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 8. dense_smallm_prequant_sm120 (G1 prequant, M in 9..64 via grid.y=1..2, RT=1)
# =============================================================================

@cute.kernel
def _dense_smallm_prequant_kernel(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M64_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)
    m_base = bidy << cutlass.Int32(5)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M64_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if m_cur <= cutlass.Int32(_M64_M16_MTILE):
            xs_b_m16 = xs_q_base + cutlass.Uint32(_M64_M16_XQ_BYTES)
            red_m16 = xs_b_m16 + cutlass.Uint32(_M64_M16_XB_BYTES)
            if nb <= cutlass.Int32(_M64_M16_CB):
                b_rem = nb - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

                _stage_x_prequant(
                    X_u8, SX_i32, xs_q_base, xs_b_m16, K, m_pad,
                    m_base, m_cur, cutlass.Int32(0), nb, tidx,
                    _M64_M16_RS, _M64_M16_CB,
                )
                tg = bidx
                while tg < ntg:
                    tg_next = tg + gdim
                    acc16 = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                    acc16.fill(0.0)
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_m16, acc16,
                        tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                        2, _M64_M16_RS, _M64_M16_CB, True,
                    )
                    need_bar = cutlass.Int32(0)
                    if tg_next < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m16_reduce_store(
                        acc16, red_m16, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg_next
            else:
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
                tg = bidx
                while tg < ntg:
                    acc16 = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                    acc16.fill(0.0)
                    chunk_b0 = cutlass.Int32(0)
                    while chunk_b0 < nb:
                        rem = nb - chunk_b0
                        nbc = cutlass.Int32(_M64_M16_CB)
                        if rem < nbc:
                            nbc = rem
                        b_rem = nbc - wk
                        j_valid = cutlass.Int32(0)
                        if b_rem > cutlass.Int32(0):
                            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                        _rt1_preload8(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        )
                        _stage_x_prequant(
                            X_u8, SX_i32, xs_q_base, xs_b_m16, K, m_pad,
                            m_base, m_cur, chunk_b0, nbc, tidx,
                            _M64_M16_RS, _M64_M16_CB,
                        )
                        _rt1_consume_ring(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            xs_q_base, xs_b_m16, acc16,
                            tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                            2, _M64_M16_RS, _M64_M16_CB, False,
                        )
                        if chunk_b0 + cutlass.Int32(_M64_M16_CB) < nb:
                            cute.arch.barrier()
                        chunk_b0 = chunk_b0 + cutlass.Int32(_M64_M16_CB)
                    need_bar = cutlass.Int32(0)
                    if tg + gdim < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m16_reduce_store(
                        acc16, red_m16, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg + gdim
        else:
            xs_b_base = xs_q_base + cutlass.Uint32(_M64_XQ_BYTES)
            red_base = xs_b_base + cutlass.Uint32(_M64_XB_BYTES)
            if nb <= cutlass.Int32(_M64_CB):
                b_rem = nb - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

                _stage_x_prequant(
                    X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                    m_base, m_cur, cutlass.Int32(0), nb, tidx,
                    _M64_RS, _M64_CB,
                )
                tg = bidx
                while tg < ntg:
                    tg_next = tg + gdim
                    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
                    acc.fill(0.0)
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                        4, _M64_RS, _M64_CB, True,
                    )
                    need_bar = cutlass.Int32(0)
                    if tg_next < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m32_reduce_store(
                        acc, red_base, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg_next
            else:
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
                tg = bidx
                while tg < ntg:
                    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
                    acc.fill(0.0)
                    chunk_b0 = cutlass.Int32(0)
                    while chunk_b0 < nb:
                        rem = nb - chunk_b0
                        nbc = cutlass.Int32(_M64_CB)
                        if rem < nbc:
                            nbc = rem
                        b_rem = nbc - wk
                        j_valid = cutlass.Int32(0)
                        if b_rem > cutlass.Int32(0):
                            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                        _rt1_preload8(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        )
                        _stage_x_prequant(
                            X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                            m_base, m_cur, chunk_b0, nbc, tidx,
                            _M64_RS, _M64_CB,
                        )
                        _rt1_consume_ring(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            xs_q_base, xs_b_base, acc,
                            tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                            4, _M64_RS, _M64_CB, False,
                        )
                        if chunk_b0 + cutlass.Int32(_M64_CB) < nb:
                            cute.arch.barrier()
                        chunk_b0 = chunk_b0 + cutlass.Int32(_M64_CB)
                    need_bar = cutlass.Int32(0)
                    if tg + gdim < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m32_reduce_store(
                        acc, red_base, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg + gdim
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_prequant_sm120(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    grid_y: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    X_u8, W_u8, SX_i32, SW_i32, D_u16 = smallm_prequant_views(X_u8, W_u8, SX_i32, SW_i32, D_u16)
    if pdl != cutlass.Int32(0):
        _dense_smallm_prequant_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_prequant_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.jit
def _rt2_consume_ring_m16(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    ra0: cute.Tensor,
    ra1: cute.Tensor,
    ra2: cute.Tensor,
    ra3: cute.Tensor,
    rws: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    tg: cutlass.Int32,
    tg_next: cutlass.Int32,
    ntg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    j_valid: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
    RS: int,
    CB: int,
    allow_next: bool,
):
    """Consume preloaded 4x2=8-step ring for RT=2, NC=2 (M<=16/CTA, K<=1024 resident, j_valid <= 4)."""
    if j_valid > cutlass.Int32(0):
        g = lane >> cutlass.Int32(2)
        tig = lane & cutlass.Int32(3)
        srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))

        gW_base = cutlass.Uint64(W_u8.iterator.toint())
        gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
        w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(K))
        w_tile16 = w_row8 << cutlass.Uint64(1)
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))

        xq_base0 = xs_q_base + cutlass.Uint32(g * cutlass.Int32(RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xq_base1 = xq_base0 + cutlass.Uint32(8 * RS)
        xb_base0 = xs_b_base + cutlass.Uint32(g * cutlass.Int32(CB) + wk)
        xb_base1 = xb_base0 + cutlass.Uint32(8 * CB)

        has_next = cutlass.Int32(0)
        w_nxt = cutlass.Uint64(0)
        sw_nxt = cutlass.Uint64(0)
        if cutlass.const_expr(allow_next):
            if tg_next < ntg:
                has_next = cutlass.Int32(1)
                n_nxt = tg_next << cutlass.Int32(5)
                w_nxt = gW_base + cutlass.Uint64(
                    cutlass.Int64(n_nxt + g) * cutlass.Int64(K)
                    + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                    + cutlass.Int64(tig << cutlass.Int32(3))
                )
                sw_nxt = gSW_base + cutlass.Uint64(
                    (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                     + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                )

        if j_valid == cutlass.Int32(2):
            for u in cutlass.range_constexpr(2):
                b0_0, b1_0 = lds64(xq_base0 + cutlass.Uint32(u * 256))
                bs_0 = lds8(xb_base0 + cutlass.Uint32(u * 8))
                b0_1, b1_1 = lds64(xq_base1 + cutlass.Uint32(u * 256))
                bs_1 = lds8(xb_base1 + cutlass.Uint32(u * 8))

                a0 = ra0[u, 0]; a1 = ra1[u, 0]; a2 = ra2[u, 0]; a3 = ra3[u, 0]
                ws0 = rws[u, 0] >> shift
                c0 = ra0[u, 1]; c1 = ra1[u, 1]; c2 = ra2[u, 1]; c3 = ra3[u, 1]
                ws1 = rws[u, 1] >> shift
                if cutlass.const_expr(allow_next):
                    if has_next != cutlass.Int32(0):
                        wp0 = w_nxt + cutlass.Uint64(u * 256)
                        sp0 = sw_nxt + cutlass.Uint64(u) * sw_step_j
                        v0, v2 = ldg64_nc_noalloc(wp0)
                        v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                        ra0[u, 0] = v0; ra1[u, 0] = v1; ra2[u, 0] = v2; ra3[u, 0] = v3
                        rws[u, 0] = ldg32_nc(sp0)
                        wp1 = wp0 + w_tile16
                        v0, v2 = ldg64_nc_noalloc(wp1)
                        v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                        ra0[u, 1] = v0; ra1[u, 1] = v1; ra2[u, 1] = v2; ra3[u, 1] = v3
                        rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))

                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3], a0, a1, a2, a3, b0_0, b1_0, ws0, bs_0, 0, 0)
                acc[0, 0, 0] = r0; acc[0, 0, 1] = r1; acc[0, 0, 2] = r2; acc[0, 0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3], a0, a1, a2, a3, b0_1, b1_1, ws0, bs_1, 0, 0)
                acc[0, 1, 0] = r0; acc[0, 1, 1] = r1; acc[0, 1, 2] = r2; acc[0, 1, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3], c0, c1, c2, c3, b0_0, b1_0, ws1, bs_0, 0, 0)
                acc[1, 0, 0] = r0; acc[1, 0, 1] = r1; acc[1, 0, 2] = r2; acc[1, 0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3], c0, c1, c2, c3, b0_1, b1_1, ws1, bs_1, 0, 0)
                acc[1, 1, 0] = r0; acc[1, 1, 1] = r1; acc[1, 1, 2] = r2; acc[1, 1, 3] = r3
        elif j_valid == cutlass.Int32(4):
            for u in cutlass.range_constexpr(4):
                b0_0, b1_0 = lds64(xq_base0 + cutlass.Uint32(u * 256))
                bs_0 = lds8(xb_base0 + cutlass.Uint32(u * 8))
                b0_1, b1_1 = lds64(xq_base1 + cutlass.Uint32(u * 256))
                bs_1 = lds8(xb_base1 + cutlass.Uint32(u * 8))

                a0 = ra0[u, 0]; a1 = ra1[u, 0]; a2 = ra2[u, 0]; a3 = ra3[u, 0]
                ws0 = rws[u, 0] >> shift
                c0 = ra0[u, 1]; c1 = ra1[u, 1]; c2 = ra2[u, 1]; c3 = ra3[u, 1]
                ws1 = rws[u, 1] >> shift
                if cutlass.const_expr(allow_next):
                    if has_next != cutlass.Int32(0):
                        wp0 = w_nxt + cutlass.Uint64(u * 256)
                        sp0 = sw_nxt + cutlass.Uint64(u) * sw_step_j
                        v0, v2 = ldg64_nc_noalloc(wp0)
                        v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                        ra0[u, 0] = v0; ra1[u, 0] = v1; ra2[u, 0] = v2; ra3[u, 0] = v3
                        rws[u, 0] = ldg32_nc(sp0)
                        wp1 = wp0 + w_tile16
                        v0, v2 = ldg64_nc_noalloc(wp1)
                        v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                        ra0[u, 1] = v0; ra1[u, 1] = v1; ra2[u, 1] = v2; ra3[u, 1] = v3
                        rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))

                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3], a0, a1, a2, a3, b0_0, b1_0, ws0, bs_0, 0, 0)
                acc[0, 0, 0] = r0; acc[0, 0, 1] = r1; acc[0, 0, 2] = r2; acc[0, 0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3], a0, a1, a2, a3, b0_1, b1_1, ws0, bs_1, 0, 0)
                acc[0, 1, 0] = r0; acc[0, 1, 1] = r1; acc[0, 1, 2] = r2; acc[0, 1, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3], c0, c1, c2, c3, b0_0, b1_0, ws1, bs_0, 0, 0)
                acc[1, 0, 0] = r0; acc[1, 0, 1] = r1; acc[1, 0, 2] = r2; acc[1, 0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3], c0, c1, c2, c3, b0_1, b1_1, ws1, bs_1, 0, 0)
                acc[1, 1, 0] = r0; acc[1, 1, 1] = r1; acc[1, 1, 2] = r2; acc[1, 1, 3] = r3
        else:
            for u in cutlass.range_constexpr(4):
                if cutlass.Int32(u) < j_valid:
                    b0_0, b1_0 = lds64(xq_base0 + cutlass.Uint32(u * 256))
                    bs_0 = lds8(xb_base0 + cutlass.Uint32(u * 8))
                    b0_1, b1_1 = lds64(xq_base1 + cutlass.Uint32(u * 256))
                    bs_1 = lds8(xb_base1 + cutlass.Uint32(u * 8))

                    a0 = ra0[u, 0]; a1 = ra1[u, 0]; a2 = ra2[u, 0]; a3 = ra3[u, 0]
                    ws0 = rws[u, 0] >> shift
                    c0 = ra0[u, 1]; c1 = ra1[u, 1]; c2 = ra2[u, 1]; c3 = ra3[u, 1]
                    ws1 = rws[u, 1] >> shift
                    if cutlass.const_expr(allow_next):
                        if has_next != cutlass.Int32(0):
                            wp0 = w_nxt + cutlass.Uint64(u * 256)
                            sp0 = sw_nxt + cutlass.Uint64(u) * sw_step_j
                            v0, v2 = ldg64_nc_noalloc(wp0)
                            v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                            ra0[u, 0] = v0; ra1[u, 0] = v1; ra2[u, 0] = v2; ra3[u, 0] = v3
                            rws[u, 0] = ldg32_nc(sp0)
                            wp1 = wp0 + w_tile16
                            v0, v2 = ldg64_nc_noalloc(wp1)
                            v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                            ra0[u, 1] = v0; ra1[u, 1] = v1; ra2[u, 1] = v2; ra3[u, 1] = v3
                            rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))

                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3], a0, a1, a2, a3, b0_0, b1_0, ws0, bs_0, 0, 0)
                    acc[0, 0, 0] = r0; acc[0, 0, 1] = r1; acc[0, 0, 2] = r2; acc[0, 0, 3] = r3
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3], a0, a1, a2, a3, b0_1, b1_1, ws0, bs_1, 0, 0)
                    acc[0, 1, 0] = r0; acc[0, 1, 1] = r1; acc[0, 1, 2] = r2; acc[0, 1, 3] = r3
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3], c0, c1, c2, c3, b0_0, b1_0, ws1, bs_0, 0, 0)
                    acc[1, 0, 0] = r0; acc[1, 0, 1] = r1; acc[1, 0, 2] = r2; acc[1, 0, 3] = r3
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3], c0, c1, c2, c3, b0_1, b1_1, ws1, bs_1, 0, 0)
                    acc[1, 1, 0] = r0; acc[1, 1, 1] = r1; acc[1, 1, 2] = r2; acc[1, 1, 3] = r3


@cute.jit
def _smallm_m16_rt2_reduce_store(
    acc: cute.Tensor,
    red_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    tg: cutlass.Int32,
    m_base: cutlass.Int32,
    m_cur: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    tidx: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
    need_tail_barrier: cutlass.Int32,
):
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    for r in cutlass.range_constexpr(2):
        base_r = (wk * cutlass.Int32(2) + cutlass.Int32(r)) * cutlass.Int32(16)
        for jc in cutlass.range_constexpr(2):
            col0 = cutlass.Int32(jc * 8) + (tig << cutlass.Int32(1))
            col1 = col0 + cutlass.Int32(1)
            base_c0 = (base_r + col0) * cutlass.Int32(_RED_STRIDE)
            base_c1 = (base_r + col1) * cutlass.Int32(_RED_STRIDE)
            sts_f32(red_base + cutlass.Uint32((base_c0 + g) << cutlass.Int32(2)), acc[r, jc, 0])
            sts_f32(red_base + cutlass.Uint32((base_c1 + g) << cutlass.Int32(2)), acc[r, jc, 1])
            sts_f32(red_base + cutlass.Uint32((base_c0 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[r, jc, 2])
            sts_f32(red_base + cutlass.Uint32((base_c1 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[r, jc, 3])
    cute.arch.barrier()

    total_per_r = m_cur << cutlass.Int32(4)
    if tidx < total_per_r:
        mr = tidx >> cutlass.Int32(4)
        r16 = tidx & cutlass.Int32(15)
        m = m_base + mr
        for r in cutlass.range_constexpr(2):
            base0 = (cutlass.Int32(r * 16) + mr) * cutlass.Int32(_RED_STRIDE) + r16
            v = lds_f32(red_base + cutlass.Uint32(base0 << cutlass.Int32(2)))
            for wk2 in cutlass.range_constexpr(1, _KW):
                idx_r = (cutlass.Int32((wk2 * 2 + r) * 16) + mr) * cutlass.Int32(_RED_STRIDE) + r16
                v = add_rn_f32(v, lds_f32(red_base + cutlass.Uint32(idx_r << cutlass.Int32(2))))
            n = (tg << cutlass.Int32(5)) + cutlass.Int32(r * 16) + r16
            out_idx = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(n)
            if (has_bias | has_res | act_code) != cutlass.Int32(0):
                b_val = cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    b_val = bf16_u16_to_f32(bias_u16[n])
                r_val = cutlass.Float32(0.0)
                if has_res != cutlass.Int32(0):
                    r_val = bf16_u16_to_f32(res_u16[out_idx])
                v = apply_dense_epilogue(v, has_bias, b_val, has_res, r_val, act_code)
            D_u16[out_idx] = f32_to_bf16_u16(v)
    if need_tail_barrier != cutlass.Int32(0):
        cute.arch.barrier()


@cute.kernel
def _dense_smallm_bf16x_m16_rt2_kernel(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M16_RT2_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M16_RT2_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M16_RT2_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(5)
    m_base = bidy << cutlass.Int32(4)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M16_RT2_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if nb <= cutlass.Int32(_M16_RT2_CB):
            b_rem = nb - wk
            j_valid = cutlass.Int32(0)
            if b_rem > cutlass.Int32(0):
                j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

            _rt2_preload8(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
            )
            # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
            # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
            # reads W / SW before its wait (REVERT_NOTES.md section 3).
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

            _stage_x_bf16(
                X_i64, xs_q_base, xs_b_base, K,
                m_base, m_cur, cutlass.Int32(0), nb, tidx,
                _M16_RT2_RS, _M16_RT2_CB,
            )

            tg = bidx
            while tg < ntg:
                tg_next = tg + gdim
                acc = cute.make_rmem_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)), cutlass.Float32)
                acc.fill(0.0)
                _rt2_consume_ring_m16(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                    _M16_RT2_RS, _M16_RT2_CB, True,
                )
                need_bar = cutlass.Int32(0)
                if tg_next < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_rt2_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg_next
        else:
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
            tg = bidx
            while tg < ntg:
                acc = cute.make_rmem_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)), cutlass.Float32)
                acc.fill(0.0)
                chunk_b0 = cutlass.Int32(0)
                while chunk_b0 < nb:
                    rem = nb - chunk_b0
                    nbc = cutlass.Int32(_M16_RT2_CB)
                    if rem < nbc:
                        nbc = rem
                    b_rem = nbc - wk
                    j_valid = cutlass.Int32(0)
                    if b_rem > cutlass.Int32(0):
                        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                    _rt2_preload8(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    )
                    _stage_x_bf16(
                        X_i64, xs_q_base, xs_b_base, K,
                        m_base, m_cur, chunk_b0, nbc, tidx,
                        _M16_RT2_RS, _M16_RT2_CB,
                    )
                    _rt2_consume_ring_m16(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        _M16_RT2_RS, _M16_RT2_CB, False,
                    )
                    if chunk_b0 + cutlass.Int32(_M16_RT2_CB) < nb:
                        cute.arch.barrier()
                    chunk_b0 = chunk_b0 + cutlass.Int32(_M16_RT2_CB)
                need_bar = cutlass.Int32(0)
                if tg + gdim < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_rt2_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg + gdim
    else:
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_bf16x_m16_rt2_sm120(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    grid_y: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_smallm_bf16x_m16_rt2_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_bf16x_m16_rt2_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_smallm_prequant_m16_rt2_kernel(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M16_RT2_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M16_RT2_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M16_RT2_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(5)
    m_base = bidy << cutlass.Int32(4)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M16_RT2_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if nb <= cutlass.Int32(_M16_RT2_CB):
            b_rem = nb - wk
            j_valid = cutlass.Int32(0)
            if b_rem > cutlass.Int32(0):
                j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

            _rt2_preload8(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
            )
            # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
            # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
            # reads W / SW before its wait (REVERT_NOTES.md section 3).
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

            _stage_x_prequant(
                X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                m_base, m_cur, cutlass.Int32(0), nb, tidx,
                _M16_RT2_RS, _M16_RT2_CB,
            )

            tg = bidx
            while tg < ntg:
                tg_next = tg + gdim
                acc = cute.make_rmem_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)), cutlass.Float32)
                acc.fill(0.0)
                _rt2_consume_ring_m16(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                    _M16_RT2_RS, _M16_RT2_CB, True,
                )
                need_bar = cutlass.Int32(0)
                if tg_next < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_rt2_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg_next
        else:
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
            tg = bidx
            while tg < ntg:
                acc = cute.make_rmem_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)), cutlass.Float32)
                acc.fill(0.0)
                chunk_b0 = cutlass.Int32(0)
                while chunk_b0 < nb:
                    rem = nb - chunk_b0
                    nbc = cutlass.Int32(_M16_RT2_CB)
                    if rem < nbc:
                        nbc = rem
                    b_rem = nbc - wk
                    j_valid = cutlass.Int32(0)
                    if b_rem > cutlass.Int32(0):
                        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                    _rt2_preload8(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    )
                    _stage_x_prequant(
                        X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                        m_base, m_cur, chunk_b0, nbc, tidx,
                        _M16_RT2_RS, _M16_RT2_CB,
                    )
                    _rt2_consume_ring_m16(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        _M16_RT2_RS, _M16_RT2_CB, False,
                    )
                    if chunk_b0 + cutlass.Int32(_M16_RT2_CB) < nb:
                        cute.arch.barrier()
                    chunk_b0 = chunk_b0 + cutlass.Int32(_M16_RT2_CB)
                need_bar = cutlass.Int32(0)
                if tg + gdim < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_rt2_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg + gdim
    else:
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_prequant_m16_rt2_sm120(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    grid_y: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    X_u8, W_u8, SX_i32, SW_i32, D_u16 = smallm_prequant_views(X_u8, W_u8, SX_i32, SW_i32, D_u16)
    if pdl != cutlass.Int32(0):
        _dense_smallm_prequant_m16_rt2_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_prequant_m16_rt2_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
