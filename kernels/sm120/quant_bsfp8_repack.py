"""SM120 1x128 / 128x128 block-FP8 quantizers and UE8M0 scale repacks."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.common.epilogue import (
    ldg128_nc,
    shfl_down_u32,
    stg64_u32,
)
from kernels.common.quant_math import (
    abs_max_bf16x4_f32,
    e8m0_from_amax,
    fabs_f32,
    float_as_u32,
    fmax_f32,
    fp8_from_float,
    mul_rn_f32,
    reduce_max_32lanes,
    u32_as_float,
)
from kernels.common.sync import pdl_prologue_gated, sync_warp
from .quant_mxfp8_1x32 import (
    _THREADS,
    _WARPS,
    _abs_max_bf16x8_f32,
    _bfind_u32,
    _divmod_u32,
    _fp8x4_from_bf16x4_scaled,
    _fp8x8_from_bf16x8_scaled,
    _ldg64_nc,
    _reduce_max_16lanes,
)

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
    # Match 0.3.0 Weight-Handle Rule: wait for predecessors, plain completion for dependents.
    # May produce weights: must stay release 0 (never trigger early) -- T5 invariant, dense_smallm reads
    # W / SW before its wait.
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    k_blocks = K >> cutlass.Int32(7)
    rows_to_run = M
    if zero_pad_rows != cutlass.Int32(0):
        rows_to_run = m_pad

    x_base = cutlass.Uint64(x_i64.iterator.toint())
    out_base = cutlass.Uint64(out_i32.iterator.toint())
    align_bad = (x_base & cutlass.Uint64(15)) | (out_base & cutlass.Uint64(7))
    vec16 = cutlass.Int32(0)
    if (k_blocks & cutlass.Int32(1)) == cutlass.Int32(0):
        if align_bad == cutlass.Uint64(0):
            vec16 = cutlass.Int32(1)

    rows_u = cutlass.Uint32(rows_to_run)
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    amax_floor = cutlass.Float32(1e-10)
    if bf16_floor != cutlass.Int32(0):
        amax_floor = u32_as_float(cutlass.Uint32(0x2EDC0000))

    if vec16 != cutlass.Int32(0):
        k_groups_u = cutlass.Uint32(k_blocks >> cutlass.Int32(1))
        total_u = rows_u * k_groups_u
        use_m_fast = cutlass.Int32(0)
        if total_u <= cutlass.Uint32(4096):
            if (rows_u & (rows_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
                use_m_fast = cutlass.Int32(1)
        den_u = k_groups_u
        if use_m_fast != cutlass.Int32(0):
            den_u = rows_u
        den_mask = den_u - cutlass.Uint32(1)
        den_pow2 = cutlass.Int32(0)
        if (den_u & den_mask) == cutlass.Uint32(0):
            den_pow2 = cutlass.Int32(1)
        den_shift = _bfind_u32(den_u)
        while w_u < total_u:
            q_u, r_u = _divmod_u32(w_u, den_u, den_pow2, den_shift, den_mask)
            m_u = q_u
            kp_u = r_u
            if use_m_fast != cutlass.Int32(0):
                m_u = r_u
                kp_u = q_u
            m = cutlass.Int32(m_u)
            kp = cutlass.Int32(kp_u)
            if m >= M:
                if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                    kb = (kp << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                    out_sf[cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = cutlass.Float32(0.0)
            else:
                elem = cutlass.Int64(m) * cutlass.Int64(K) + cutlass.Int64((kp << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))
                w0, w1, w2, w3 = ldg128_nc(x_base + cutlass.Uint64(elem << cutlass.Int64(1)))
                my_ax = _abs_max_bf16x8_f32(w0, w1, w2, w3)
                amax = fmax_f32(_reduce_max_16lanes(my_ax), amax_floor)
                qs, _, ds = e8m0_from_amax(amax, use_ue8m0)
                c0, c1 = _fp8x8_from_bf16x8_scaled(w0, w1, w2, w3, qs)
                stg64_u32(out_base + cutlass.Uint64(elem), c0, c1)
                if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                    kb = (kp << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                    out_sf[cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = ds
            w_u = w_u + n_warps_u
    else:
        kb_cnt_u = cutlass.Uint32(k_blocks)
        total_u = rows_u * kb_cnt_u
        k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
        while w_u < total_u:
            m_u = w_u // kb_cnt_u
            kb = cutlass.Int32(w_u - m_u * kb_cnt_u)
            m = cutlass.Int32(m_u)
            sf_idx = cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)
            if m >= M:
                if lane == cutlass.Int32(0):
                    out_sf[sf_idx] = cutlass.Float32(0.0)
            else:
                idx = cutlass.Int64(m) * k_i64 + cutlass.Int64((kb << cutlass.Int32(5)) + lane)
                lo32, hi32 = _ldg64_nc(x_base + cutlass.Uint64(idx << cutlass.Int64(3)))
                my_ax = abs_max_bf16x4_f32(lo32, hi32)
                amax = fmax_f32(reduce_max_32lanes(my_ax), amax_floor)
                qs, _, ds = e8m0_from_amax(amax, use_ue8m0)
                fp_word = _fp8x4_from_bf16x4_scaled(lo32, hi32, qs)
                out_i32[idx] = cutlass.Int32(fp_word)
                if lane == cutlass.Int32(0):
                    out_sf[sf_idx] = ds
            sync_warp()
            w_u = w_u + n_warps_u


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
    if pdl != cutlass.Int32(0):
        _quantize_1x128_fp32_kernel(
            x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x128_fp32_kernel(
            x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 5. quantize_1x128_packed (BSFP8 1x128, int32 K-major scales, LDG.128/STG.64)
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
    # Match 0.3.0 Weight-Handle Rule: wait for predecessors, plain completion for dependents.
    # May produce weights: must stay release 0 (never trigger early) -- T5 invariant, dense_smallm reads
    # W / SW before its wait.
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    k_blocks_in = K >> cutlass.Int32(7)
    k_words = (k_blocks_in + cutlass.Int32(3)) >> cutlass.Int32(2)

    x_base = cutlass.Uint64(x_i64.iterator.toint())
    out_base = cutlass.Uint64(out_i32.iterator.toint())
    align_bad = (x_base & cutlass.Uint64(15)) | (out_base & cutlass.Uint64(7))
    vec16 = cutlass.Int32(0)
    if (k_blocks_in & cutlass.Int32(1)) == cutlass.Int32(0):
        if align_bad == cutlass.Uint64(0):
            vec16 = cutlass.Int32(1)

    m_pad_u = cutlass.Uint32(m_pad)
    k_words_u = cutlass.Uint32(k_words)
    total_u = m_pad_u * k_words_u
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    amax_floor = cutlass.Float32(1e-10)
    if bf16_floor != cutlass.Int32(0):
        amax_floor = u32_as_float(cutlass.Uint32(0x2EDC0000))

    if vec16 != cutlass.Int32(0):
        use_m_fast = cutlass.Int32(0)
        if total_u <= cutlass.Uint32(4096):
            if (m_pad_u & (m_pad_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
                use_m_fast = cutlass.Int32(1)
        den_u = k_words_u
        if use_m_fast != cutlass.Int32(0):
            den_u = m_pad_u
        den_mask = den_u - cutlass.Uint32(1)
        den_pow2 = cutlass.Int32(0)
        if (den_u & den_mask) == cutlass.Uint32(0):
            den_pow2 = cutlass.Int32(1)
        den_shift = _bfind_u32(den_u)
        while w_u < total_u:
            q_u, r_u = _divmod_u32(w_u, den_u, den_pow2, den_shift, den_mask)
            m_u = q_u
            kp_u = r_u
            if use_m_fast != cutlass.Int32(0):
                m_u = r_u
                kp_u = q_u
            m = cutlass.Int32(m_u)
            kp = cutlass.Int32(kp_u)
            sf_idx = cutlass.Int64(kp) * cutlass.Int64(m_pad) + cutlass.Int64(m)
            if m >= M:
                if lane == cutlass.Int32(0):
                    out_sf[sf_idx] = cutlass.Int32(0)
            else:
                elem0 = cutlass.Int64(m) * cutlass.Int64(K) + cutlass.Int64((kp << cutlass.Int32(9)) + (lane << cutlass.Int32(3)))

                # Pair 0: kb0 = kp*4 (lanes 0..15), kb1 = kp*4+1 (lanes 16..31)
                w0, w1, w2, w3 = ldg128_nc(x_base + cutlass.Uint64(elem0 << cutlass.Int64(1)))
                my_ax = _abs_max_bf16x8_f32(w0, w1, w2, w3)
                amax = fmax_f32(_reduce_max_16lanes(my_ax), amax_floor)
                qs, byte_v0, _ = e8m0_from_amax(amax, use_ue8m0)
                c0, c1 = _fp8x8_from_bf16x8_scaled(w0, w1, w2, w3, qs)
                stg64_u32(out_base + cutlass.Uint64(elem0), c0, c1)
                b1 = shfl_down_u32(byte_v0, cutlass.Int32(16))
                packed = byte_v0 | (b1 << cutlass.Uint32(8))

                # Pair 1: kb2 = kp*4+2, kb3 = kp*4+3
                if ((kp << cutlass.Int32(2)) + cutlass.Int32(2)) < k_blocks_in:
                    elem1 = elem0 + cutlass.Int64(256)
                    w0, w1, w2, w3 = ldg128_nc(x_base + cutlass.Uint64(elem1 << cutlass.Int64(1)))
                    my_ax = _abs_max_bf16x8_f32(w0, w1, w2, w3)
                    amax = fmax_f32(_reduce_max_16lanes(my_ax), amax_floor)
                    qs, byte_v1, _ = e8m0_from_amax(amax, use_ue8m0)
                    c0, c1 = _fp8x8_from_bf16x8_scaled(w0, w1, w2, w3, qs)
                    stg64_u32(out_base + cutlass.Uint64(elem1), c0, c1)
                    b3 = shfl_down_u32(byte_v1, cutlass.Int32(16))
                    packed = packed | (byte_v1 << cutlass.Uint32(16)) | (b3 << cutlass.Uint32(24))

                if lane == cutlass.Int32(0):
                    out_sf[sf_idx] = cutlass.Int32(packed)
            w_u = w_u + n_warps_u
    else:
        k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
        while w_u < total_u:
            m_u = w_u // k_words_u
            kp = cutlass.Int32(w_u - m_u * k_words_u)
            m = cutlass.Int32(m_u)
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
                        lo32, hi32 = _ldg64_nc(x_base + cutlass.Uint64(idx << cutlass.Int64(3)))
                        my_ax = abs_max_bf16x4_f32(lo32, hi32)
                        amax = fmax_f32(reduce_max_32lanes(my_ax), amax_floor)
                        qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                        fp_word = _fp8x4_from_bf16x4_scaled(lo32, hi32, qs)
                        out_i32[idx] = cutlass.Int32(fp_word)
                        if lane == cutlass.Int32(0):
                            packed = packed | (byte_v << cutlass.Uint32(it * 8))
                if lane == cutlass.Int32(0):
                    out_sf[sf_idx] = cutlass.Int32(packed)
            sync_warp()
            w_u = w_u + n_warps_u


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
    if pdl != cutlass.Int32(0):
        _quantize_1x128_packed_kernel(
            x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, bf16_floor, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x128_packed_kernel(
            x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, bf16_floor, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 6. quantize_128x128 (arbitrary N, K; 1 CTA = 128 threads per 128x128 block)
# =============================================================================

@cute.kernel
# Weight producer: no PDL prologue and never griddepcontrol.launch_dependents (T5 invariant: dense_smallm
# reads W / SW before its wait, so a kernel that may write them must not let its successor start early).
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

        sync_warp()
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
# Weight producer: no PDL prologue and never griddepcontrol.launch_dependents (T5 invariant: dense_smallm
# reads W / SW before its wait, so a kernel that may write them must not let its successor start early).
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

    outer_u = cutlass.Uint32(outer_pad)
    k_out_u = cutlass.Uint32(k_blocks_out)
    idx_u = cutlass.Uint32(bidx) * cutlass.Uint32(_THREADS) + cutlass.Uint32(tidx)
    stride_u = cutlass.Uint32(gdim) * cutlass.Uint32(_THREADS)
    kp_u = idx_u // outer_u
    o_u = idx_u - kp_u * outer_u
    d_kp = stride_u // outer_u
    d_o = stride_u - d_kp * outer_u

    while kp_u < k_out_u:
        kp = cutlass.Int32(kp_u)
        o = cutlass.Int32(o_u)
        packed = cutlass.Uint32(0)
        for i in cutlass.range_constexpr(4):
            kb = (kp << cutlass.Int32(2)) + cutlass.Int32(i)
            if kb < k_blocks_in:
                s = src_f32[cutlass.Int64(kb) * cutlass.Int64(outer_pad) + cutlass.Int64(o)]
                e8m0 = (float_as_u32(s) >> cutlass.Uint32(23)) & cutlass.Uint32(0xFF)
                packed = packed | (e8m0 << cutlass.Uint32(i * 8))
        dst_i32[cutlass.Int64(kp) * cutlass.Int64(outer_pad) + cutlass.Int64(o)] = cutlass.Int32(packed)
        kp_u = kp_u + d_kp
        o_u = o_u + d_o
        if o_u >= outer_u:
            o_u = o_u - outer_u
            kp_u = kp_u + cutlass.Uint32(1)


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
# Weight producer: no PDL prologue and never griddepcontrol.launch_dependents (T5 invariant: dense_smallm
# reads W / SW before its wait, so a kernel that may write them must not let its successor start early).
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

    n_pad_u = cutlass.Uint32(n_pad)
    k_out_u = cutlass.Uint32(k_blocks_out)
    idx_u = cutlass.Uint32(bidx) * cutlass.Uint32(_THREADS) + cutlass.Uint32(tidx)
    stride_u = cutlass.Uint32(gdim) * cutlass.Uint32(_THREADS)
    kp_u = idx_u // n_pad_u
    n_u = idx_u - kp_u * n_pad_u
    d_kp = stride_u // n_pad_u
    d_n = stride_u - d_kp * n_pad_u

    while kp_u < k_out_u:
        kp = cutlass.Int32(kp_u)
        n = cutlass.Int32(n_u)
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
        kp_u = kp_u + d_kp
        n_u = n_u + d_n
        if n_u >= n_pad_u:
            n_u = n_u - n_pad_u
            kp_u = kp_u + cutlass.Uint32(1)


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
