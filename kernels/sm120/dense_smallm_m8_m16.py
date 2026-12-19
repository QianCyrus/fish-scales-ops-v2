"""SM120 small-M m8_rt1, m8, and m16_rt1 (bf16x & prequant) kernels."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.sm120.dense_views import smallm_prequant_views
from kernels.common.sync import pdl_prologue_gated
from .dense_smallm_rings import (
    _M16_RT1_CB,
    _M16_RT1_MTILE,
    _M16_RT1_RS,
    _M16_RT1_SMEM_BYTES,
    _M16_RT1_XB_BYTES,
    _M16_RT1_XQ_BYTES,
    _M8_CB,
    _M8_RS,
    _M8_RT,
    _M8_RT1_CB,
    _M8_RT1_RS,
    _M8_RT1_SMEM_BYTES,
    _M8_RT1_XB_BYTES,
    _M8_RT1_XQ_BYTES,
    _M8_SMEM_BYTES,
    _M8_XB_BYTES,
    _M8_XQ_BYTES,
    _THREADS,
    _rt1_consume_ring,
    _rt1_preload8,
    _rt2_consume_ring,
    _rt2_preload8,
    _smallm_m16_reduce_store,
    _smallm_m8_reduce_store,
    _smallm_m8_rt1_reduce_store,
    _stage_x_bf16,
    _stage_x_prequant,
)

# 1. dense_smallm_bf16x_m8_rt1_sm120 (G2 fused, M in 1..8, RT=1, 1 CTA/SM GPC-spread)
# =============================================================================

@cute.kernel
def _dense_smallm_bf16x_m8_rt1_kernel(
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
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_RT1_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_RT1_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_RT1_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if nb <= cutlass.Int32(_M8_RT1_CB):
        b_rem = nb - wk
        j_valid = cutlass.Int32(0)
        if b_rem > cutlass.Int32(0):
            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

        # Pre-PDL: issue all 8 weight steps of first tile group BEFORE waiting & BEFORE X staging!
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
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RT1_RS, _M8_RT1_CB,
        )

        tg = bidx
        while tg < ntg:
            tg_next = tg + gdim
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            acc.fill(0.0)
            _rt1_consume_ring(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                xs_q_base, xs_b_base, acc,
                tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                1, _M8_RT1_RS, _M8_RT1_CB, True,
            )
            need_bar = cutlass.Int32(0)
            if tg_next < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_rt1_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg_next
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M8_RT1_CB)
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
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RT1_RS, _M8_RT1_CB,
                )
                _rt1_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    1, _M8_RT1_RS, _M8_RT1_CB, False,
                )
                if chunk_b0 + cutlass.Int32(_M8_RT1_CB) < nb:
                    cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_RT1_CB)
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_rt1_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg + gdim


@cute.jit
def dense_smallm_bf16x_m8_rt1_sm120(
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
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_smallm_bf16x_m8_rt1_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_bf16x_m8_rt1_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 2. dense_smallm_prequant_m8_rt1_sm120 (G1 prequant, M in 1..8, RT=1, 1 CTA/SM)
# =============================================================================

@cute.kernel
def _dense_smallm_prequant_m8_rt1_kernel(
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
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_RT1_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_RT1_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_RT1_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if nb <= cutlass.Int32(_M8_RT1_CB):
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
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RT1_RS, _M8_RT1_CB,
        )

        tg = bidx
        while tg < ntg:
            tg_next = tg + gdim
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            acc.fill(0.0)
            _rt1_consume_ring(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                xs_q_base, xs_b_base, acc,
                tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                1, _M8_RT1_RS, _M8_RT1_CB, True,
            )
            need_bar = cutlass.Int32(0)
            if tg_next < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_rt1_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg_next
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M8_RT1_CB)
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
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RT1_RS, _M8_RT1_CB,
                )
                _rt1_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    1, _M8_RT1_RS, _M8_RT1_CB, False,
                )
                if chunk_b0 + cutlass.Int32(_M8_RT1_CB) < nb:
                    cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_RT1_CB)
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_rt1_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg + gdim


@cute.jit
def dense_smallm_prequant_m8_rt1_sm120(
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
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    X_u8, W_u8, SX_i32, SW_i32, D_u16 = smallm_prequant_views(X_u8, W_u8, SX_i32, SW_i32, D_u16)
    if pdl != cutlass.Int32(0):
        _dense_smallm_prequant_m8_rt1_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_prequant_m8_rt1_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 3. dense_smallm_bf16x_m8_sm120 (G2 fused, M in 1..8, RT=2 -> 32 N-rows/CTA)
# =============================================================================

@cute.kernel
def _dense_smallm_bf16x_m8_kernel(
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
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(5)

    ra0 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)

    if nb <= cutlass.Int32(_M8_CB):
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
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RS, _M8_CB,
        )

        tg = bidx
        while tg < ntg:
            tg_next = tg + gdim
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4), stride=(4, 1)), cutlass.Float32)
            acc.fill(0.0)
            _rt2_consume_ring(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                xs_q_base, xs_b_base, acc,
                tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                _M8_RS, _M8_CB, True,
            )
            need_bar = cutlass.Int32(0)
            if tg_next < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, xs_q_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, need_bar,
            )
            tg = tg_next
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4), stride=(4, 1)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M8_CB)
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
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RS, _M8_CB,
                )
                _rt2_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    _M8_RS, _M8_CB, False,
                )
                if chunk_b0 + cutlass.Int32(_M8_CB) < nb:
                    cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_CB)
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, xs_q_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, need_bar,
            )
            tg = tg + gdim


@cute.jit
def dense_smallm_bf16x_m8_sm120(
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
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_smallm_bf16x_m8_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_bf16x_m8_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 4. dense_smallm_prequant_m8_sm120 (G1 prequant, M in 1..8, RT=2 -> 32 N-rows/CTA)
# =============================================================================

@cute.kernel
def _dense_smallm_prequant_m8_kernel(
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
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(5)

    ra0 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)

    if nb <= cutlass.Int32(_M8_CB):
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
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RS, _M8_CB,
        )

        tg = bidx
        while tg < ntg:
            tg_next = tg + gdim
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4), stride=(4, 1)), cutlass.Float32)
            acc.fill(0.0)
            _rt2_consume_ring(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                xs_q_base, xs_b_base, acc,
                tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                _M8_RS, _M8_CB, True,
            )
            need_bar = cutlass.Int32(0)
            if tg_next < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, xs_q_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, need_bar,
            )
            tg = tg_next
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4), stride=(4, 1)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M8_CB)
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
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RS, _M8_CB,
                )
                _rt2_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    _M8_RS, _M8_CB, False,
                )
                if chunk_b0 + cutlass.Int32(_M8_CB) < nb:
                    cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_CB)
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, xs_q_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, need_bar,
            )
            tg = tg + gdim


@cute.jit
def dense_smallm_prequant_m8_sm120(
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
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    X_u8, W_u8, SX_i32, SW_i32, D_u16 = smallm_prequant_views(X_u8, W_u8, SX_i32, SW_i32, D_u16)
    if pdl != cutlass.Int32(0):
        _dense_smallm_prequant_m8_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_prequant_m8_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 5. dense_smallm_bf16x_m16_rt1_sm120 (G2 fused, M in 9..64 via grid.y=1..4, RT=1, 2 CTAs/SM)
# =============================================================================

@cute.kernel
def _dense_smallm_bf16x_m16_rt1_kernel(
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
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M16_RT1_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M16_RT1_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M16_RT1_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)
    m_base = bidy << cutlass.Int32(4)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M16_RT1_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if nb <= cutlass.Int32(_M16_RT1_CB):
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
                _M16_RT1_RS, _M16_RT1_CB,
            )

            tg = bidx
            while tg < ntg:
                tg_next = tg + gdim
                acc = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                acc.fill(0.0)
                _rt1_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                    2, _M16_RT1_RS, _M16_RT1_CB, True,
                )
                need_bar = cutlass.Int32(0)
                if tg_next < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_reduce_store(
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
                acc = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                acc.fill(0.0)
                chunk_b0 = cutlass.Int32(0)
                while chunk_b0 < nb:
                    rem = nb - chunk_b0
                    nbc = cutlass.Int32(_M16_RT1_CB)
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
                        _M16_RT1_RS, _M16_RT1_CB,
                    )
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        2, _M16_RT1_RS, _M16_RT1_CB, False,
                    )
                    if chunk_b0 + cutlass.Int32(_M16_RT1_CB) < nb:
                        cute.arch.barrier()
                    chunk_b0 = chunk_b0 + cutlass.Int32(_M16_RT1_CB)
                need_bar = cutlass.Int32(0)
                if tg + gdim < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_reduce_store(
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
def dense_smallm_bf16x_m16_rt1_sm120(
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
        _dense_smallm_bf16x_m16_rt1_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_bf16x_m16_rt1_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 6. dense_smallm_prequant_m16_rt1_sm120 (G1 prequant, M in 9..64 via grid.y=1..4, RT=1, 2 CTAs/SM)
# =============================================================================

@cute.kernel
def _dense_smallm_prequant_m16_rt1_kernel(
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
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M16_RT1_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M16_RT1_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M16_RT1_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)
    m_base = bidy << cutlass.Int32(4)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M16_RT1_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if nb <= cutlass.Int32(_M16_RT1_CB):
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
                _M16_RT1_RS, _M16_RT1_CB,
            )

            tg = bidx
            while tg < ntg:
                tg_next = tg + gdim
                acc = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                acc.fill(0.0)
                _rt1_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                    2, _M16_RT1_RS, _M16_RT1_CB, True,
                )
                need_bar = cutlass.Int32(0)
                if tg_next < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_reduce_store(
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
                acc = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                acc.fill(0.0)
                chunk_b0 = cutlass.Int32(0)
                while chunk_b0 < nb:
                    rem = nb - chunk_b0
                    nbc = cutlass.Int32(_M16_RT1_CB)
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
                        _M16_RT1_RS, _M16_RT1_CB,
                    )
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        2, _M16_RT1_RS, _M16_RT1_CB, False,
                    )
                    if chunk_b0 + cutlass.Int32(_M16_RT1_CB) < nb:
                        cute.arch.barrier()
                    chunk_b0 = chunk_b0 + cutlass.Int32(_M16_RT1_CB)
                need_bar = cutlass.Int32(0)
                if tg + gdim < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_reduce_store(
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
def dense_smallm_prequant_m16_rt1_sm120(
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
        _dense_smallm_prequant_m16_rt1_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_prequant_m16_rt1_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
