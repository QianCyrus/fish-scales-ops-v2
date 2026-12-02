"""SM120 (RTX 5090 / sm_120a) decode-band small-M (M <= 64) MXFP8 dense GEMM kernels.

Implements high-bandwidth Swap-AB tensor-core GEMV/small-M kernels with:
- 8 warps splitting K inside each CTA (deterministic SMEM reduction, zero global workspace)
- K-permuted 64-bit streaming weight loads (ld.global.nc.L1::no_allocate.v2.u32) directly
  into MMA registers with ping-pong/double-buffered software prefetching
- Bank-conflict-free activation staging in SMEM (resident when K fits, chunked for large K)
- G2 fused bf16x (in-kernel Activation Contract v1 quantization) bit-identical to
  quantize_1x32_packed + G1 pre-quantized on every shape and M <= 64
- Full interface v1 epilogue (bias +0.0 -> -0.0 rule, erf-GELU, residual)

Exports:
- dense_smallm_bf16x_m8_sm120    (G2, M in 1..8,  NC=1, RT=2, CB=128, 44 KiB SMEM)
- dense_smallm_prequant_m8_sm120 (G1, M in 1..8,  NC=1, RT=2, CB=128, 44 KiB SMEM)
- dense_smallm_bf16x_sm120       (G2, M in 1..64, NC=4, RT=1, CB=32,  35 KiB SMEM, grid.y=1..2)
- dense_smallm_prequant_sm120    (G1, M in 1..64, NC=4, RT=1, CB=32,  35 KiB SMEM, grid.y=1..2)

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from kernels.common.epilogue import (
    add_rn_f32,
    apply_dense_epilogue,
    bf16_u16_to_f32,
    cp_async16,
    ldg32_nc,
    ldg64_nc_noalloc,
    lds8,
    lds64,
    lds_f32,
    sts32,
    sts_f32,
)
from kernels.common.mma_sm120 import f32_to_bf16_u16, mma_m16n8k32_mxf8_f32
from kernels.common.quant_math import (
    e8m0_from_amax,
    fabs_f32,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32,
    pack_4bytes_from_lanes,
    reduce_max_8lanes,
    unpack_bf16x2_to_f32_pair,
    unpack_u64_to_u32_pair,
)
from kernels.common.sync import pdl_prologue

_THREADS = 256
_KW = 8
_RED_STRIDE = 20

# m8 layout (NC=1, M_TILE=8, RT=2, K_ROWS=32, CB=128 -> K<=4096 resident)
_M8_MTILE = 8
_M8_RT = 2
_M8_KROWS = 32
_M8_CB = 128
_M8_RS = _M8_CB * 32 + 32               # 4128 bytes (% 128 == 32 -> bank-conflict-free)
_M8_XQ_BYTES = _M8_MTILE * _M8_RS       # 33024
_M8_XB_BYTES = _M8_MTILE * _M8_CB       # 1024
_M8_RED_BYTES = _KW * _M8_RT * _M8_MTILE * _RED_STRIDE * 4  # 10240
_M8_SMEM_BYTES = _M8_XQ_BYTES + _M8_XB_BYTES + _M8_RED_BYTES  # 44288 <= 49152

# m64 layout (NC=4, M_TILE=32, RT=1, K_ROWS=16, CB=32, red aliases xs_q)
_M64_MTILE = 32
_M64_RT = 1
_M64_KROWS = 16
_M64_CB = 32
_M64_RS = _M64_CB * 32 + 32             # 1056 bytes (% 128 == 32 -> bank-conflict-free)
_M64_XQ_BYTES = _M64_MTILE * _M64_RS    # 33792
_M64_XB_BYTES = _M64_MTILE * _M64_CB    # 1024
_M64_SMEM_BYTES = _M64_XQ_BYTES + _M64_XB_BYTES  # 34816 <= 49152 (red = 20480 aliases 0)


# =============================================================================
# Shared Activation Staging Helpers (G1 pre-quantized and G2 fused bf16x)
# =============================================================================

@cute.jit
def _stage_x_prequant(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    m_base: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    tidx: cutlass.Int32,
    M_TILE: int,
    RS: int,
    CB: int,
):
    units_per_row = nbc << cutlass.Int32(1)
    total_units = cutlass.Int32(M_TILE) * units_per_row
    gX_base = cutlass.Uint64(X_u8.iterator.toint())
    k_b0_bytes = cutlass.Int64(chunk_b0 << cutlass.Int32(5))

    it = tidx
    while it < total_units:
        mr = it // units_per_row
        u = it - mr * units_per_row
        m = m_base + mr
        src_m = cutlass.Int32(0)
        src_bytes = cutlass.Int32(0)
        if m < M:
            src_m = m
            src_bytes = cutlass.Int32(16)
        g_addr = gX_base + cutlass.Uint64(cutlass.Int64(src_m) * cutlass.Int64(K) + k_b0_bytes + cutlass.Int64(u << cutlass.Int32(4)))
        s_addr = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(RS) + (u << cutlass.Int32(4)))
        cp_async16(s_addr, g_addr, src_bytes)
        it = it + cutlass.Int32(_THREADS)
    cute.arch.cp_async_commit_group()

    wpr = nbc >> cutlass.Int32(2)
    total_words = cutlass.Int32(M_TILE) * wpr
    kp0 = chunk_b0 >> cutlass.Int32(2)
    it = tidx
    while it < total_words:
        mr = it // wpr
        q = it - mr * wpr
        m = m_base + mr
        word = cutlass.Uint32(0x7F7F7F7F)
        if m < M:
            word = cutlass.Uint32(SX_i32[cutlass.Int64(kp0 + q) * cutlass.Int64(m_pad) + cutlass.Int64(m)])
        sts32(xs_b_base + cutlass.Uint32(mr * cutlass.Int32(CB) + (q << cutlass.Int32(2))), word)
        it = it + cutlass.Int32(_THREADS)

    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()


@cute.jit
def _stage_x_bf16(
    X_i64: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_base: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    tidx: cutlass.Int32,
    M_TILE: int,
    RS: int,
    CB: int,
):
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    wpr = nbc >> cutlass.Int32(2)
    total_warps = cutlass.Int32(M_TILE) * wpr
    kp0 = chunk_b0 >> cutlass.Int32(2)
    k_i64 = cutlass.Int64(K >> cutlass.Int32(2))

    w = warp_id
    while w < total_warps:
        mr = w // wpr
        q = w - mr * wpr
        m = m_base + mr
        q_addr = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(RS) + (q << cutlass.Int32(7)) + (lane << cutlass.Int32(2)))
        if m >= M:
            sts32(q_addr, cutlass.Uint32(0))
            if lane == cutlass.Int32(0):
                sts32(xs_b_base + cutlass.Uint32(mr * cutlass.Int32(CB) + (q << cutlass.Int32(2))), cutlass.Uint32(0x7F7F7F7F))
        else:
            kp = kp0 + q
            idx_i64 = cutlass.Int64(m) * k_i64 + cutlass.Int64((kp << cutlass.Int32(5)) + lane)
            w64 = X_i64[idx_i64]
            lo32, hi32 = unpack_u64_to_u32_pair(w64)
            x0, x1 = unpack_bf16x2_to_f32_pair(lo32)
            x2, x3 = unpack_bf16x2_to_f32_pair(hi32)
            my_ax = fmax_f32(
                fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                fmax_f32(fabs_f32(x2), fabs_f32(x3)),
            )
            amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
            qs, byte_v, _ = e8m0_from_amax(amax, cutlass.Int32(1))
            fp_word = fp8x4_from_floats(
                mul_rn_f32(x0, qs),
                mul_rn_f32(x1, qs),
                mul_rn_f32(x2, qs),
                mul_rn_f32(x3, qs),
            )
            sts32(q_addr, fp_word)
            packed_w = pack_4bytes_from_lanes(byte_v)
            if lane == cutlass.Int32(0):
                sts32(xs_b_base + cutlass.Uint32(mr * cutlass.Int32(CB) + (q << cutlass.Int32(2))), cutlass.Uint32(packed_w))
        w = w + cutlass.Int32(_KW)
    cute.arch.barrier()


# =============================================================================
# Shared Compute + Deterministic SMEM Reduction Helpers
# =============================================================================

@cute.jit
def _smallm_m8_chunk_mma(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    tg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))

    b_rem = nbc - wk
    j_valid = cutlass.Int32(0)
    if b_rem > cutlass.Int32(0):
        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

    if j_valid > cutlass.Int32(0):
        gW_base = cutlass.Uint64(W_u8.iterator.toint())
        gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
        n0 = tg * cutlass.Int32(_M8_KROWS)
        w_ptr = gW_base + cutlass.Uint64(
            cutlass.Int64(n0 + g) * cutlass.Int64(K)
            + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
            + cutlass.Int64(tig << cutlass.Int32(3))
        )
        sw_ptr = gSW_base + cutlass.Uint64(
            (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
             + cutlass.Int64(n0 + srow)) << cutlass.Int64(2)
        )
        w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(K))
        w_tile16 = cutlass.Uint64(cutlass.Int64(16) * cutlass.Int64(K))
        w_step_j = cutlass.Uint64(256)
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))  # 2 * N * 4 bytes

        xq_ptr = xs_q_base + cutlass.Uint32(g * cutlass.Int32(_M8_RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(g * cutlass.Int32(_M8_CB) + wk)

        # Ping-pong preload (jj=0, tile 0)
        w0_a0, w0_a2 = ldg64_nc_noalloc(w_ptr)
        w0_a1, w0_a3 = ldg64_nc_noalloc(w_ptr + w_row8)
        ws0 = ldg32_nc(sw_ptr) >> shift

        jj = cutlass.Int32(0)
        while jj < j_valid:
            # Prefetch (jj, tile 1)
            w1_a0, w1_a2 = ldg64_nc_noalloc(w_ptr + w_tile16)
            w1_a1, w1_a3 = ldg64_nc_noalloc(w_ptr + w_tile16 + w_row8)
            ws1 = ldg32_nc(sw_ptr + cutlass.Uint64(64)) >> shift

            b0, b1 = lds64(xq_ptr)
            bs = lds8(xb_ptr)

            # MMA tile 0
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                w0_a0, w0_a1, w0_a2, w0_a3, b0, b1, ws0, bs, 0, 0,
            )
            acc[0, 0] = r0
            acc[0, 1] = r1
            acc[0, 2] = r2
            acc[0, 3] = r3

            w_ptr = w_ptr + w_step_j
            sw_ptr = sw_ptr + sw_step_j
            xq_ptr = xq_ptr + cutlass.Uint32(256)
            xb_ptr = xb_ptr + cutlass.Uint32(8)
            jj_next = jj + cutlass.Int32(1)
            if jj_next < j_valid:
                w0_a0, w0_a2 = ldg64_nc_noalloc(w_ptr)
                w0_a1, w0_a3 = ldg64_nc_noalloc(w_ptr + w_row8)
                ws0 = ldg32_nc(sw_ptr) >> shift

            # MMA tile 1
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                w1_a0, w1_a1, w1_a2, w1_a3, b0, b1, ws1, bs, 0, 0,
            )
            acc[1, 0] = r0
            acc[1, 1] = r1
            acc[1, 2] = r2
            acc[1, 3] = r3
            jj = jj_next


@cute.jit
def _smallm_m8_reduce_store(
    acc: cute.Tensor,
    red_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    tg: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    tidx: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    col0 = tig << cutlass.Int32(1)
    col1 = col0 + cutlass.Int32(1)

    for t in cutlass.range_constexpr(_M8_RT):
        wt = wk * cutlass.Int32(_M8_RT) + cutlass.Int32(t)
        base_c0 = (wt * cutlass.Int32(_M8_MTILE) + col0) * cutlass.Int32(_RED_STRIDE)
        base_c1 = (wt * cutlass.Int32(_M8_MTILE) + col1) * cutlass.Int32(_RED_STRIDE)
        sts_f32(red_base + cutlass.Uint32((base_c0 + g) << cutlass.Int32(2)), acc[t, 0])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g) << cutlass.Int32(2)), acc[t, 1])
        sts_f32(red_base + cutlass.Uint32((base_c0 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[t, 2])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[t, 3])
    cute.arch.barrier()

    total_out = M * cutlass.Int32(_M8_KROWS)
    n_base = tg * cutlass.Int32(_M8_KROWS)
    o = tidx
    while o < total_out:
        m = o >> cutlass.Int32(5)
        r = o & cutlass.Int32(31)
        t = r >> cutlass.Int32(4)
        r16 = r & cutlass.Int32(15)
        v = lds_f32(red_base + cutlass.Uint32(((t * cutlass.Int32(_M8_MTILE) + m) * cutlass.Int32(_RED_STRIDE) + r16) << cutlass.Int32(2)))
        for wk2 in cutlass.range_constexpr(1, _KW):
            idx_r = ((cutlass.Int32(wk2 * _M8_RT) + t) * cutlass.Int32(_M8_MTILE) + m) * cutlass.Int32(_RED_STRIDE) + r16
            v = add_rn_f32(v, lds_f32(red_base + cutlass.Uint32(idx_r << cutlass.Int32(2))))
        n = n_base + r
        out_idx = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(n)
        b_val = cutlass.Float32(0.0)
        if has_bias != cutlass.Int32(0):
            b_val = bf16_u16_to_f32(bias_u16[n])
        r_val = cutlass.Float32(0.0)
        if has_res != cutlass.Int32(0):
            r_val = bf16_u16_to_f32(res_u16[out_idx])
        v = apply_dense_epilogue(v, has_bias, b_val, has_res, r_val, act_code)
        D_u16[out_idx] = f32_to_bf16_u16(v)
        o = o + cutlass.Int32(_THREADS)
    cute.arch.barrier()


@cute.jit
def _smallm_m64_chunk_mma(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    tg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))

    b_rem = nbc - wk
    j_valid = cutlass.Int32(0)
    if b_rem > cutlass.Int32(0):
        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

    if j_valid > cutlass.Int32(0):
        gW_base = cutlass.Uint64(W_u8.iterator.toint())
        gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
        n0 = tg * cutlass.Int32(_M64_KROWS)
        w_ptr = gW_base + cutlass.Uint64(
            cutlass.Int64(n0 + g) * cutlass.Int64(K)
            + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
            + cutlass.Int64(tig << cutlass.Int32(3))
        )
        sw_ptr = gSW_base + cutlass.Uint64(
            (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
             + cutlass.Int64(n0 + srow)) << cutlass.Int64(2)
        )
        w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(K))
        w_step_j = cutlass.Uint64(256)
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))

        xq_ptr = xs_q_base + cutlass.Uint32(g * cutlass.Int32(_M64_RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(g * cutlass.Int32(_M64_CB) + wk)

        w0_a0, w0_a2 = ldg64_nc_noalloc(w_ptr)
        w0_a1, w0_a3 = ldg64_nc_noalloc(w_ptr + w_row8)
        ws0 = ldg32_nc(sw_ptr) >> shift

        jj = cutlass.Int32(0)
        while jj < j_valid:
            w_ptr = w_ptr + w_step_j
            sw_ptr = sw_ptr + sw_step_j
            jj_next = jj + cutlass.Int32(1)
            n_a0 = cutlass.Uint32(0)
            n_a2 = cutlass.Uint32(0)
            n_a1 = cutlass.Uint32(0)
            n_a3 = cutlass.Uint32(0)
            n_ws = cutlass.Uint32(0)
            if jj_next < j_valid:
                n_a0, n_a2 = ldg64_nc_noalloc(w_ptr)
                n_a1, n_a3 = ldg64_nc_noalloc(w_ptr + w_row8)
                n_ws = ldg32_nc(sw_ptr) >> shift

            for jc in cutlass.range_constexpr(4):
                b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * _M64_RS))
                bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * _M64_CB))
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                    w0_a0, w0_a1, w0_a2, w0_a3, b0, b1, ws0, bs, 0, 0,
                )
                acc[jc, 0] = r0
                acc[jc, 1] = r1
                acc[jc, 2] = r2
                acc[jc, 3] = r3

            xq_ptr = xq_ptr + cutlass.Uint32(256)
            xb_ptr = xb_ptr + cutlass.Uint32(8)
            w0_a0 = n_a0
            w0_a2 = n_a2
            w0_a1 = n_a1
            w0_a3 = n_a3
            ws0 = n_ws
            jj = jj_next


@cute.jit
def _smallm_m64_reduce_store(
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
):
    # red_base aliases xs_q_base: barrier before writing red!
    cute.arch.barrier()
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    for jc in cutlass.range_constexpr(4):
        col0 = cutlass.Int32(jc * 8) + (tig << cutlass.Int32(1))
        col1 = col0 + cutlass.Int32(1)
        base_c0 = (wk * cutlass.Int32(_M64_MTILE) + col0) * cutlass.Int32(_RED_STRIDE)
        base_c1 = (wk * cutlass.Int32(_M64_MTILE) + col1) * cutlass.Int32(_RED_STRIDE)
        sts_f32(red_base + cutlass.Uint32((base_c0 + g) << cutlass.Int32(2)), acc[jc, 0])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g) << cutlass.Int32(2)), acc[jc, 1])
        sts_f32(red_base + cutlass.Uint32((base_c0 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[jc, 2])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[jc, 3])
    cute.arch.barrier()

    total_out = m_cur * cutlass.Int32(_M64_KROWS)
    n_base = tg * cutlass.Int32(_M64_KROWS)
    o = tidx
    while o < total_out:
        mr = o >> cutlass.Int32(4)
        r16 = o & cutlass.Int32(15)
        v = lds_f32(red_base + cutlass.Uint32((mr * cutlass.Int32(_RED_STRIDE) + r16) << cutlass.Int32(2)))
        for wk2 in cutlass.range_constexpr(1, _KW):
            idx_r = (cutlass.Int32(wk2 * _M64_MTILE) + mr) * cutlass.Int32(_RED_STRIDE) + r16
            v = add_rn_f32(v, lds_f32(red_base + cutlass.Uint32(idx_r << cutlass.Int32(2))))
        m = m_base + mr
        n = n_base + r16
        out_idx = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(n)
        b_val = cutlass.Float32(0.0)
        if has_bias != cutlass.Int32(0):
            b_val = bf16_u16_to_f32(bias_u16[n])
        r_val = cutlass.Float32(0.0)
        if has_res != cutlass.Int32(0):
            r_val = bf16_u16_to_f32(res_u16[out_idx])
        v = apply_dense_epilogue(v, has_bias, b_val, has_res, r_val, act_code)
        D_u16[out_idx] = f32_to_bf16_u16(v)
        o = o + cutlass.Int32(_THREADS)
    cute.arch.barrier()


# =============================================================================
# 1. dense_smallm_bf16x_m8_sm120 (G2 fused, M in 1..8)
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N // cutlass.Int32(_M8_KROWS)

    if nb <= cutlass.Int32(_M8_CB):
        # Resident path: stage X once per CTA for all tile groups!
        _stage_x_bf16(
            X_i64, xs_q_base, xs_b_base, M, K,
            cutlass.Int32(0), cutlass.Int32(0), nb, tidx,
            _M8_MTILE, _M8_RS, _M8_CB,
        )
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4)), cutlass.Float32)
            acc.fill(0.0)
            _smallm_m8_chunk_mma(
                W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                tg, N, K, cutlass.Int32(0), nb, wk, lane,
            )
            _smallm_m8_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane,
            )
            tg = tg + gdim
    else:
        # Chunked path for K > 4096 (e.g. K=5120, 7680, 9728)
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M8_CB)
                if rem < nbc:
                    nbc = rem
                _stage_x_bf16(
                    X_i64, xs_q_base, xs_b_base, M, K,
                    cutlass.Int32(0), chunk_b0, nbc, tidx,
                    _M8_MTILE, _M8_RS, _M8_CB,
                )
                _smallm_m8_chunk_mma(
                    W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                    tg, N, K, chunk_b0, nbc, wk, lane,
                )
                cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_CB)
            _smallm_m8_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane,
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
    _dense_smallm_bf16x_m8_kernel(
        X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
        M, N, K, has_bias, has_res, act_code, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 2. dense_smallm_prequant_m8_sm120 (G1 pre-quantized, M in 1..8)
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N // cutlass.Int32(_M8_KROWS)

    if nb <= cutlass.Int32(_M8_CB):
        _stage_x_prequant(
            X_u8, SX_i32, xs_q_base, xs_b_base, M, K, m_pad,
            cutlass.Int32(0), cutlass.Int32(0), nb, tidx,
            _M8_MTILE, _M8_RS, _M8_CB,
        )
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4)), cutlass.Float32)
            acc.fill(0.0)
            _smallm_m8_chunk_mma(
                W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                tg, N, K, cutlass.Int32(0), nb, wk, lane,
            )
            _smallm_m8_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane,
            )
            tg = tg + gdim
    else:
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M8_CB)
                if rem < nbc:
                    nbc = rem
                _stage_x_prequant(
                    X_u8, SX_i32, xs_q_base, xs_b_base, M, K, m_pad,
                    cutlass.Int32(0), chunk_b0, nbc, tidx,
                    _M8_MTILE, _M8_RS, _M8_CB,
                )
                _smallm_m8_chunk_mma(
                    W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                    tg, N, K, chunk_b0, nbc, wk, lane,
                )
                cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_CB)
            _smallm_m8_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane,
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
    _dense_smallm_prequant_m8_kernel(
        X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
        M, N, K, m_pad, has_bias, has_res, act_code, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 3. dense_smallm_bf16x_sm120 (G2 fused, M in 1..64 via grid.y=1..2)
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M64_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M64_XQ_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N // cutlass.Int32(_M64_KROWS)
    m_base = bidy << cutlass.Int32(5)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M64_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    if m_cur > cutlass.Int32(0):
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((4, 4)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M64_CB)
                if rem < nbc:
                    nbc = rem
                _stage_x_bf16(
                    X_i64, xs_q_base, xs_b_base, M, K,
                    m_base, chunk_b0, nbc, tidx,
                    _M64_MTILE, _M64_RS, _M64_CB,
                )
                _smallm_m64_chunk_mma(
                    W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                    tg, N, K, chunk_b0, nbc, wk, lane,
                )
                cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M64_CB)
            _smallm_m64_reduce_store(
                acc, xs_q_base, bias_u16, res_u16, D_u16,
                tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane,
            )
            tg = tg + gdim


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
    _dense_smallm_bf16x_kernel(
        X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
        M, N, K, has_bias, has_res, act_code, pdl,
    ).launch(
        grid=[grid_x, grid_y, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 4. dense_smallm_prequant_sm120 (G1 pre-quantized, M in 1..64 via grid.y=1..2)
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M64_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M64_XQ_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N // cutlass.Int32(_M64_KROWS)
    m_base = bidy << cutlass.Int32(5)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M64_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    if m_cur > cutlass.Int32(0):
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((4, 4)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M64_CB)
                if rem < nbc:
                    nbc = rem
                _stage_x_prequant(
                    X_u8, SX_i32, xs_q_base, xs_b_base, M, K, m_pad,
                    m_base, chunk_b0, nbc, tidx,
                    _M64_MTILE, _M64_RS, _M64_CB,
                )
                _smallm_m64_chunk_mma(
                    W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                    tg, N, K, chunk_b0, nbc, wk, lane,
                )
                cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M64_CB)
            _smallm_m64_reduce_store(
                acc, xs_q_base, bias_u16, res_u16, D_u16,
                tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane,
            )
            tg = tg + gdim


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
    _dense_smallm_prequant_kernel(
        X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
        M, N, K, m_pad, has_bias, has_res, act_code, pdl,
    ).launch(
        grid=[grid_x, grid_y, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )
