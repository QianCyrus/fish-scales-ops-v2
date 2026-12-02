"""SM120 (RTX 5090 / sm_120a) CuTe-DSL quantization and scale-repack kernels (Phase 2).

All kernels are AOT-compiled to .o/.cubin with --enable-tvm-ffi and
use_tvm_ffi_env_stream=True (caller's active/captured CUDA stream).
Zero runtime compilation; bit-exact with fish-scales-ops 0.3.0.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from kernels.common.quant_math import (
    byte_perm,
    e8m0_from_amax,
    fabs_f32,
    float_as_u32,
    fmax_f32,
    fp8_from_float,
    fp8x4_from_floats,
    mul_rn_f32,
    pack_4bytes_from_lanes,
    reduce_max_8lanes,
    reduce_max_32lanes,
    silu2_mul_bf16x2,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
    unpack_u64_to_u32_pair,
)
from kernels.common.sync import pdl_prologue

_THREADS = 256
_WARPS = _THREADS // 32


# =============================================================================
# 1. quantize_1x32 (FP32 K-major scales, arbitrary K % 32 == 0, any alignment)
# =============================================================================

@cute.kernel
def _quantize_1x32_fp32_kernel(
    x_u16: cute.Tensor,
    out_u8: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    k_blocks = K >> cutlass.Int32(5)
    total_warps = cutlass.Int64(m_pad) * cutlass.Int64(k_blocks)
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w_start = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

    w = w_start
    while w < total_warps:
        m = cutlass.Int32(w // cutlass.Int64(k_blocks))
        kb = cutlass.Int32(w - cutlass.Int64(m) * cutlass.Int64(k_blocks))
        sf_idx = cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)
        if m >= M:
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = cutlass.Float32(0.0)
        else:
            elem_idx = cutlass.Int64(m) * cutlass.Int64(K) + cutlass.Int64((kb << cutlass.Int32(5)) + lane)
            h_u16 = x_u16[elem_idx]
            xv = u32_as_float(cutlass.Uint32(h_u16) << cutlass.Uint32(16))
            amax = reduce_max_32lanes(fabs_f32(xv))
            amax = fmax_f32(amax, cutlass.Float32(1e-10))
            qs, _, ds = e8m0_from_amax(amax, use_ue8m0)
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = ds
            out_u8[elem_idx] = fp8_from_float(mul_rn_f32(xv, qs))
        w = w + n_warps


@cute.jit
def quantize_1x32_fp32_sm120(
    x_u16: cute.Tensor,
    out_u8: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _quantize_1x32_fp32_kernel(x_u16, out_u8, out_sf, M, K, m_pad, use_ue8m0, pdl).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 2. quantize_1x32_packed (int32 M-fastest scales, K % 128 == 0, coalesced LDG.64/STG.32)
# =============================================================================

@cute.kernel
def _quantize_1x32_packed_kernel(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = K >> cutlass.Int32(7)
    k_groups = num_kp // iters
    k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
    total_warps = cutlass.Int64(m_pad) * cutlass.Int64(k_groups)
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

    while w < total_warps:
        m = cutlass.Int32(w // cutlass.Int64(k_groups))
        kg = cutlass.Int32(w - cutlass.Int64(m) * cutlass.Int64(k_groups))
        kp_base = kg * iters

        if m >= M:
            if lane == cutlass.Int32(0):
                it = cutlass.Int32(0)
                while it < iters:
                    out_sf[cutlass.Int64(kp_base + it) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = cutlass.Int32(0)
                    it = it + cutlass.Int32(1)
        else:
            row_base = cutlass.Int64(m) * k_i64
            it = cutlass.Int32(0)
            while it < iters:
                kp = kp_base + it
                idx = row_base + cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                w64 = x_i64[idx]
                lo32, hi32 = unpack_u64_to_u32_pair(w64)
                x0, x1 = unpack_bf16x2_to_f32_pair(lo32)
                x2, x3 = unpack_bf16x2_to_f32_pair(hi32)

                my_ax = fmax_f32(
                    fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                    fmax_f32(fabs_f32(x2), fabs_f32(x3)),
                )
                amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                fp_word = fp8x4_from_floats(
                    mul_rn_f32(x0, qs),
                    mul_rn_f32(x1, qs),
                    mul_rn_f32(x2, qs),
                    mul_rn_f32(x3, qs),
                )
                out_i32[idx] = cutlass.Int32(fp_word)

                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[cutlass.Int64(kp) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = packed_w
                it = it + cutlass.Int32(1)
        w = w + n_warps


@cute.jit
def quantize_1x32_packed_sm120(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _quantize_1x32_packed_kernel(x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, iters, pdl).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 3. silu_chunk_mul_quantize_1x32 (dense SwiGLU + MXFP8 1x32 packed)
# =============================================================================

@cute.kernel
def _silu_chunk_mul_quantize_1x32_kernel(
    gu_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = inter >> cutlass.Int32(7)
    k_groups = num_kp // iters
    inter_i64 = cutlass.Int64(inter >> cutlass.Int32(2))
    gu_stride_i64 = inter_i64 << cutlass.Int64(1)
    total_warps = cutlass.Int64(m_pad) * cutlass.Int64(k_groups)
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

    while w < total_warps:
        m = cutlass.Int32(w // cutlass.Int64(k_groups))
        kg = cutlass.Int32(w - cutlass.Int64(m) * cutlass.Int64(k_groups))
        kp_base = kg * iters

        if m >= M:
            if lane == cutlass.Int32(0):
                it = cutlass.Int32(0)
                while it < iters:
                    out_sf[cutlass.Int64(kp_base + it) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = cutlass.Int32(0)
                    it = it + cutlass.Int32(1)
        else:
            gu_row = cutlass.Int64(m) * gu_stride_i64
            out_row = cutlass.Int64(m) * inter_i64
            it = cutlass.Int32(0)
            while it < iters:
                kp = kp_base + it
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                g_w64 = gu_i64[gu_row + col_i64]
                u_w64 = gu_i64[gu_row + inter_i64 + col_i64]
                g_lo, g_hi = unpack_u64_to_u32_pair(g_w64)
                u_lo, u_hi = unpack_u64_to_u32_pair(u_w64)
                h01 = silu2_mul_bf16x2(g_lo, u_lo)
                h23 = silu2_mul_bf16x2(g_hi, u_hi)
                h0, h1 = unpack_bf16x2_to_f32_pair(h01)
                h2, h3 = unpack_bf16x2_to_f32_pair(h23)

                my_ax = fmax_f32(
                    fmax_f32(fabs_f32(h0), fabs_f32(h1)),
                    fmax_f32(fabs_f32(h2), fabs_f32(h3)),
                )
                amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                fp_word = fp8x4_from_floats(
                    mul_rn_f32(h0, qs),
                    mul_rn_f32(h1, qs),
                    mul_rn_f32(h2, qs),
                    mul_rn_f32(h3, qs),
                )
                out_i32[out_row + col_i64] = cutlass.Int32(fp_word)

                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[cutlass.Int64(kp) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = packed_w
                it = it + cutlass.Int32(1)
        w = w + n_warps


@cute.jit
def silu_chunk_mul_quantize_1x32_sm120(
    gu_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _silu_chunk_mul_quantize_1x32_kernel(
        gu_i64, out_i32, out_sf, M, inter, m_pad, use_ue8m0, iters, pdl
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 4. quantize_1x128_fp32 (BSFP8 1x128, FP32 K-major scales, K % 128 == 0)
# =============================================================================

@cute.kernel
def _quantize_1x128_fp32_kernel(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    k_blocks = K >> cutlass.Int32(7)
    k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
    rows_to_run = M
    if zero_pad_rows != cutlass.Int32(0):
        rows_to_run = m_pad
    total_warps = cutlass.Int64(rows_to_run) * cutlass.Int64(k_blocks)
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

    amax_floor = cutlass.Float32(1e-10)
    if bf16_floor != cutlass.Int32(0):
        amax_floor = u32_as_float(cutlass.Uint32(0x2EDC0000))

    while w < total_warps:
        m = cutlass.Int32(w // cutlass.Int64(k_blocks))
        kb = cutlass.Int32(w - cutlass.Int64(m) * cutlass.Int64(k_blocks))
        sf_idx = cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)
        if m >= M:
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = cutlass.Float32(0.0)
        else:
            idx = cutlass.Int64(m) * k_i64 + cutlass.Int64((kb << cutlass.Int32(5)) + lane)
            w64 = x_i64[idx]
            lo32, hi32 = unpack_u64_to_u32_pair(w64)
            x0, x1 = unpack_bf16x2_to_f32_pair(lo32)
            x2, x3 = unpack_bf16x2_to_f32_pair(hi32)

            my_ax = fmax_f32(
                fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                fmax_f32(fabs_f32(x2), fabs_f32(x3)),
            )
            amax = fmax_f32(reduce_max_32lanes(my_ax), amax_floor)
            qs, _, ds = e8m0_from_amax(amax, use_ue8m0)
            fp_word = fp8x4_from_floats(
                mul_rn_f32(x0, qs),
                mul_rn_f32(x1, qs),
                mul_rn_f32(x2, qs),
                mul_rn_f32(x3, qs),
            )
            out_i32[idx] = cutlass.Int32(fp_word)
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = ds
        w = w + n_warps


@cute.jit
def quantize_1x128_fp32_sm120(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _quantize_1x128_fp32_kernel(
        x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows, pdl
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 5. quantize_1x128_packed (BSFP8 1x128, int32 K-major scales, ANY K % 128 == 0)
# =============================================================================

@cute.kernel
def _quantize_1x128_packed_kernel(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    k_blocks_in = K >> cutlass.Int32(7)
    k_words = (k_blocks_in + cutlass.Int32(3)) >> cutlass.Int32(2)
    k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
    total_warps = cutlass.Int64(m_pad) * cutlass.Int64(k_words)
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

    amax_floor = cutlass.Float32(1e-10)
    if bf16_floor != cutlass.Int32(0):
        amax_floor = u32_as_float(cutlass.Uint32(0x2EDC0000))

    while w < total_warps:
        m = cutlass.Int32(w // cutlass.Int64(k_words))
        kp = cutlass.Int32(w - cutlass.Int64(m) * cutlass.Int64(k_words))
        sf_idx = cutlass.Int64(kp) * cutlass.Int64(m_pad) + cutlass.Int64(m)

        if m >= M:
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = cutlass.Int32(0)
        else:
            row_base = cutlass.Int64(m) * k_i64
            packed = cutlass.Uint32(0)
            for it in cutlass.range_constexpr(4):
                kb = (kp << cutlass.Int32(2)) + cutlass.Int32(it)
                if kb < k_blocks_in:
                    idx = row_base + cutlass.Int64((kb << cutlass.Int32(5)) + lane)
                    w64 = x_i64[idx]
                    lo32, hi32 = unpack_u64_to_u32_pair(w64)
                    x0, x1 = unpack_bf16x2_to_f32_pair(lo32)
                    x2, x3 = unpack_bf16x2_to_f32_pair(hi32)
                    my_ax = fmax_f32(
                        fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                        fmax_f32(fabs_f32(x2), fabs_f32(x3)),
                    )
                    amax = fmax_f32(reduce_max_32lanes(my_ax), amax_floor)
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    fp_word = fp8x4_from_floats(
                        mul_rn_f32(x0, qs),
                        mul_rn_f32(x1, qs),
                        mul_rn_f32(x2, qs),
                        mul_rn_f32(x3, qs),
                    )
                    out_i32[idx] = cutlass.Int32(fp_word)
                    if lane == cutlass.Int32(0):
                        packed = packed | (byte_v << cutlass.Uint32(it * 8))
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = cutlass.Int32(packed)
        w = w + n_warps


@cute.jit
def quantize_1x128_packed_sm120(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _quantize_1x128_packed_kernel(
        x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, bf16_floor, pdl
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 6. quantize_128x128 (arbitrary N, K; 1 CTA = 128 threads per 128x128 block)
# =============================================================================

@cute.kernel
def _quantize_128x128_kernel(
    w_u16: cute.Tensor,
    out_u8: cute.Tensor,
    out_sf: cute.Tensor,
    N: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    n_blocks = (N + cutlass.Int32(127)) >> cutlass.Int32(7)
    k_blocks = (K + cutlass.Int32(127)) >> cutlass.Int32(7)
    total_tiles = n_blocks * k_blocks
    bf16_floor = u32_as_float(cutlass.Uint32(0x2EDC0000))

    tile = bidx
    while tile < total_tiles:
        nb = tile // k_blocks
        kb = tile - nb * k_blocks
        r0 = nb << cutlass.Int32(7)
        c0 = kb << cutlass.Int32(7)

        # Pass 1: find amax across all valid elements in the 128x128 tile
        my_max = cutlass.Float32(0.0)
        ri = warp_id
        while ri < cutlass.Int32(128):
            r = r0 + ri
            if r < N:
                row_off = cutlass.Int64(r) * cutlass.Int64(K)
                for j in cutlass.range_constexpr(4):
                    c = c0 + (cutlass.Int32(j) << cutlass.Int32(5)) + lane
                    if c < K:
                        hv = w_u16[row_off + cutlass.Int64(c)]
                        fv = u32_as_float(cutlass.Uint32(hv) << cutlass.Uint32(16))
                        my_max = fmax_f32(my_max, fabs_f32(fv))
            ri = ri + cutlass.Int32(4)

        w_max = reduce_max_32lanes(my_max)
        if lane == cutlass.Int32(0):
            s_buf[warp_id] = w_max
        cute.arch.barrier()

        if tidx == cutlass.Int32(0):
            bmax = fmax_f32(
                fmax_f32(s_buf[0], s_buf[1]),
                fmax_f32(s_buf[2], s_buf[3]),
            )
            bmax = fmax_f32(bmax, bf16_floor)
            qs, _, ds = e8m0_from_amax(bmax, use_ue8m0)
            out_sf[cutlass.Int64(nb) * cutlass.Int64(k_blocks) + cutlass.Int64(kb)] = ds
            s_buf[0] = qs
        cute.arch.barrier()

        qs_bcast = s_buf[0]

        # Pass 2: quantize and store
        ri = warp_id
        while ri < cutlass.Int32(128):
            r = r0 + ri
            if r < N:
                row_off = cutlass.Int64(r) * cutlass.Int64(K)
                for j in cutlass.range_constexpr(4):
                    c = c0 + (cutlass.Int32(j) << cutlass.Int32(5)) + lane
                    if c < K:
                        idx = row_off + cutlass.Int64(c)
                        hv = w_u16[idx]
                        fv = u32_as_float(cutlass.Uint32(hv) << cutlass.Uint32(16))
                        out_u8[idx] = fp8_from_float(mul_rn_f32(fv, qs_bcast))
            ri = ri + cutlass.Int32(4)
        cute.arch.barrier()
        tile = tile + gdim


@cute.jit
def quantize_128x128_sm120(
    w_u16: cute.Tensor,
    out_u8: cute.Tensor,
    out_sf: cute.Tensor,
    N: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    grid_x: cutlass.Int32,
    stream: cuda.CUstream,
):
    _quantize_128x128_kernel(w_u16, out_u8, out_sf, N, K, use_ue8m0).launch(
        grid=[grid_x, 1, 1],
        block=[128, 1, 1],
        stream=stream,
    )


# =============================================================================
# 7. repack_ue8m0_per_row (repack_mxfp8_scales & repack_fp8_act_scales)
# =============================================================================

@cute.kernel
def _repack_ue8m0_per_row_kernel(
    dst_i32: cute.Tensor,
    src_f32: cute.Tensor,
    outer_pad: cutlass.Int32,
    k_blocks_in: cutlass.Int32,
    k_blocks_out: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    total = cutlass.Int64(outer_pad) * cutlass.Int64(k_blocks_out)
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    idx = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    while idx < total:
        kp = cutlass.Int32(idx // cutlass.Int64(outer_pad))
        o = cutlass.Int32(idx - cutlass.Int64(kp) * cutlass.Int64(outer_pad))
        packed = cutlass.Uint32(0)
        for i in cutlass.range_constexpr(4):
            kb = (kp << cutlass.Int32(2)) + cutlass.Int32(i)
            if kb < k_blocks_in:
                s = src_f32[cutlass.Int64(kb) * cutlass.Int64(outer_pad) + cutlass.Int64(o)]
                e8m0 = (float_as_u32(s) >> cutlass.Uint32(23)) & cutlass.Uint32(0xFF)
                packed = packed | (e8m0 << cutlass.Uint32(i * 8))
        dst_i32[cutlass.Int64(kp) * cutlass.Int64(outer_pad) + cutlass.Int64(o)] = cutlass.Int32(packed)
        idx = idx + stride


@cute.jit
def repack_ue8m0_per_row_sm120(
    dst_i32: cute.Tensor,
    src_f32: cute.Tensor,
    outer_pad: cutlass.Int32,
    k_blocks_in: cutlass.Int32,
    k_blocks_out: cutlass.Int32,
    grid_x: cutlass.Int32,
    stream: cuda.CUstream,
):
    _repack_ue8m0_per_row_kernel(dst_i32, src_f32, outer_pad, k_blocks_in, k_blocks_out).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
    )


# =============================================================================
# 8. repack_ue8m0_expand_n (repack_fp8_wgt_scales: [N/128, K/128] -> [N_pad, ceil(K/512)])
# =============================================================================

@cute.kernel
def _repack_ue8m0_expand_n_kernel(
    dst_i32: cute.Tensor,
    src_f32: cute.Tensor,
    n_pad: cutlass.Int32,
    n_blocks_in: cutlass.Int32,
    k_blocks_in: cutlass.Int32,
    k_blocks_out: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    total = cutlass.Int64(n_pad) * cutlass.Int64(k_blocks_out)
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    idx = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    while idx < total:
        kp = cutlass.Int32(idx // cutlass.Int64(n_pad))
        n = cutlass.Int32(idx - cutlass.Int64(kp) * cutlass.Int64(n_pad))
        nb = n >> cutlass.Int32(7)
        packed = cutlass.Uint32(0)
        if nb < n_blocks_in:
            src_row = cutlass.Int64(nb) * cutlass.Int64(k_blocks_in)
            for i in cutlass.range_constexpr(4):
                kb = (kp << cutlass.Int32(2)) + cutlass.Int32(i)
                if kb < k_blocks_in:
                    s = src_f32[src_row + cutlass.Int64(kb)]
                    e8m0 = (float_as_u32(s) >> cutlass.Uint32(23)) & cutlass.Uint32(0xFF)
                    packed = packed | (e8m0 << cutlass.Uint32(i * 8))
        dst_i32[cutlass.Int64(kp) * cutlass.Int64(n_pad) + cutlass.Int64(n)] = cutlass.Int32(packed)
        idx = idx + stride


@cute.jit
def repack_ue8m0_expand_n_sm120(
    dst_i32: cute.Tensor,
    src_f32: cute.Tensor,
    n_pad: cutlass.Int32,
    n_blocks_in: cutlass.Int32,
    k_blocks_in: cutlass.Int32,
    k_blocks_out: cutlass.Int32,
    grid_x: cutlass.Int32,
    stream: cuda.CUstream,
):
    _repack_ue8m0_expand_n_kernel(dst_i32, src_f32, n_pad, n_blocks_in, k_blocks_in, k_blocks_out).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
    )


# =============================================================================
# 9. quantize_1x32_grouped_gather (MoE masked + compact, hybrid pair/scatter)
# =============================================================================

@cute.kernel
def _quantize_1x32_grouped_gather_kernel(
    x_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = K >> cutlass.Int32(7)
    k_groups = num_kp // iters
    k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

    if scatter_mode != cutlass.Int32(0):
        total_warps = cutlass.Int64(num_tokens) * cutlass.Int64(k_groups)
        while w < total_warps:
            src = cutlass.Int32(w // cutlass.Int64(k_groups))
            kg = cutlass.Int32(w - cutlass.Int64(src) * cutlass.Int64(k_groups))
            kp_base = kg * iters
            src_row = cutlass.Int64(src) * k_i64

            # Quantize once per (token, kp), scatter to all topk slots
            it = cutlass.Int32(0)
            while it < iters:
                kp = kp_base + it
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                w64 = x_i64[src_row + col_i64]
                lo32, hi32 = unpack_u64_to_u32_pair(w64)
                x0, x1 = unpack_bf16x2_to_f32_pair(lo32)
                x2, x3 = unpack_bf16x2_to_f32_pair(hi32)
                my_ax = fmax_f32(
                    fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                    fmax_f32(fabs_f32(x2), fabs_f32(x3)),
                )
                amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                fp_word = cutlass.Int32(
                    fp8x4_from_floats(
                        mul_rn_f32(x0, qs),
                        mul_rn_f32(x1, qs),
                        mul_rn_f32(x2, qs),
                        mul_rn_f32(x3, qs),
                    )
                )
                packed_w = pack_4bytes_from_lanes(byte_v)

                t = cutlass.Int32(0)
                pair_base = src * topk
                while t < topk:
                    slot = slot_of_flat[pair_base + t]
                    if slot >= cutlass.Int32(0):
                        out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = fp_word
                        if lane == cutlass.Int32(0):
                            g = slot // m_cap
                            m_in = slot - g * m_cap
                            sf_idx = (
                                cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap)
                                + cutlass.Int64(kp) * cutlass.Int64(m_cap)
                                + cutlass.Int64(m_in)
                            )
                            out_sf[sf_idx] = packed_w
                    t = t + cutlass.Int32(1)
                it = it + cutlass.Int32(1)
            w = w + n_warps
    else:
        total_warps = cutlass.Int64(n_pairs) * cutlass.Int64(k_groups)
        while w < total_warps:
            pair_i = cutlass.Int32(w // cutlass.Int64(k_groups))
            kg = cutlass.Int32(w - cutlass.Int64(pair_i) * cutlass.Int64(k_groups))
            slot = slot_of_flat[pair_i]
            if slot >= cutlass.Int32(0):
                src = pair_i // topk
                g = slot // m_cap
                m_in = slot - g * m_cap
                kp_base = kg * iters
                src_row = cutlass.Int64(src) * k_i64
                dst_row = cutlass.Int64(slot) * k_i64
                g_sf_base = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap) + cutlass.Int64(m_in)

                it = cutlass.Int32(0)
                while it < iters:
                    kp = kp_base + it
                    col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                    w64 = x_i64[src_row + col_i64]
                    lo32, hi32 = unpack_u64_to_u32_pair(w64)
                    x0, x1 = unpack_bf16x2_to_f32_pair(lo32)
                    x2, x3 = unpack_bf16x2_to_f32_pair(hi32)
                    my_ax = fmax_f32(
                        fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                        fmax_f32(fabs_f32(x2), fabs_f32(x3)),
                    )
                    amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    fp_word = fp8x4_from_floats(
                        mul_rn_f32(x0, qs),
                        mul_rn_f32(x1, qs),
                        mul_rn_f32(x2, qs),
                        mul_rn_f32(x3, qs),
                    )
                    out_i32[dst_row + col_i64] = cutlass.Int32(fp_word)
                    packed_w = pack_4bytes_from_lanes(byte_v)
                    if lane == cutlass.Int32(0):
                        out_sf[g_sf_base + cutlass.Int64(kp) * cutlass.Int64(m_cap)] = packed_w
                    it = it + cutlass.Int32(1)
            w = w + n_warps


@cute.jit
def quantize_1x32_grouped_gather_sm120(
    x_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _quantize_1x32_grouped_gather_kernel(
        x_i64,
        slot_of_flat,
        out_i32,
        out_sf,
        n_pairs,
        num_tokens,
        topk,
        m_cap,
        K,
        use_ue8m0,
        iters,
        scatter_mode,
        pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 10. silu_chunk_mul_quantize_1x32_grouped (MoE masked + compact, pairwise=0/1)
# =============================================================================

@cute.kernel
def _silu_chunk_mul_quantize_1x32_grouped_kernel(
    gu_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    m_cap: cutlass.Int32,
    inter: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    pairwise: cutlass.Int32,
    iters: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = inter >> cutlass.Int32(7)
    k_groups = num_kp // iters
    inter_i64 = cutlass.Int64(inter >> cutlass.Int32(2))
    gu_stride_i64 = inter_i64 << cutlass.Int64(1)
    total_warps = cutlass.Int64(n_pairs) * cutlass.Int64(k_groups)
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

    while w < total_warps:
        pair_i = cutlass.Int32(w // cutlass.Int64(k_groups))
        kg = cutlass.Int32(w - cutlass.Int64(pair_i) * cutlass.Int64(k_groups))
        slot = slot_of_flat[pair_i]
        if slot >= cutlass.Int32(0):
            g = slot // m_cap
            m_in = slot - g * m_cap
            kp_base = kg * iters
            gu_row = cutlass.Int64(slot) * gu_stride_i64
            out_row = cutlass.Int64(slot) * inter_i64
            g_sf_base = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap) + cutlass.Int64(m_in)

            it = cutlass.Int32(0)
            while it < iters:
                kp = kp_base + it
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                g_lo = cutlass.Uint32(0)
                g_hi = cutlass.Uint32(0)
                u_lo = cutlass.Uint32(0)
                u_hi = cutlass.Uint32(0)

                if pairwise != cutlass.Int32(0):
                    p_idx = gu_row + (col_i64 << cutlass.Int64(1))
                    w0 = gu_i64[p_idx]
                    w1 = gu_i64[p_idx + cutlass.Int64(1)]
                    wx, wy = unpack_u64_to_u32_pair(w0)
                    wz, ww = unpack_u64_to_u32_pair(w1)
                    g_lo = byte_perm(wx, wy, cutlass.Uint32(0x5410))
                    u_lo = byte_perm(wx, wy, cutlass.Uint32(0x7632))
                    g_hi = byte_perm(wz, ww, cutlass.Uint32(0x5410))
                    u_hi = byte_perm(wz, ww, cutlass.Uint32(0x7632))
                else:
                    g_w64 = gu_i64[gu_row + col_i64]
                    u_w64 = gu_i64[gu_row + inter_i64 + col_i64]
                    g_lo, g_hi = unpack_u64_to_u32_pair(g_w64)
                    u_lo, u_hi = unpack_u64_to_u32_pair(u_w64)

                h01 = silu2_mul_bf16x2(g_lo, u_lo)
                h23 = silu2_mul_bf16x2(g_hi, u_hi)
                h0, h1 = unpack_bf16x2_to_f32_pair(h01)
                h2, h3 = unpack_bf16x2_to_f32_pair(h23)

                my_ax = fmax_f32(
                    fmax_f32(fabs_f32(h0), fabs_f32(h1)),
                    fmax_f32(fabs_f32(h2), fabs_f32(h3)),
                )
                amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                fp_word = fp8x4_from_floats(
                    mul_rn_f32(h0, qs),
                    mul_rn_f32(h1, qs),
                    mul_rn_f32(h2, qs),
                    mul_rn_f32(h3, qs),
                )
                out_i32[out_row + col_i64] = cutlass.Int32(fp_word)
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[g_sf_base + cutlass.Int64(kp) * cutlass.Int64(m_cap)] = packed_w
                it = it + cutlass.Int32(1)
        w = w + n_warps


@cute.jit
def silu_chunk_mul_quantize_1x32_grouped_sm120(
    gu_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    m_cap: cutlass.Int32,
    inter: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    pairwise: cutlass.Int32,
    iters: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _silu_chunk_mul_quantize_1x32_grouped_kernel(
        gu_i64,
        slot_of_flat,
        out_i32,
        out_sf,
        n_pairs,
        m_cap,
        inter,
        use_ue8m0,
        pairwise,
        iters,
        pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )
