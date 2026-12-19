"""SM100 1x128 / 128x128 block-FP8 quantizers and UE8M0 atom repacks."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.common.quant_math import (
    abs_max_bf16x4_f32,
    div_rn_f32,
    e8m0_from_amax,
    e8m0_from_amax_ue8m0,
    fabs_f32,
    float_as_u32,
    fmax_f32,
    fp8_from_float,
    mul_rn_f32,
    reduce_max_32lanes,
    u32_as_float,
    unpack_u64_to_u32_pair,
)
from kernels.common.sync import (
    pdl_launch_dependents_fence,
    pdl_prologue_gated,
    pdl_wait_fence,
)
from .quant_ptx import (
    _FLOOR_BF16_BITS,
    _FLOOR_F32_BITS,
    _THREADS,
    _WARPS,
    _abs_max_bf16x8_f32,
    _fast_divmod_u32,
    _fp8x4_from_bf16x4_scaled,
    _fp8x8_from_bf16x8_scaled,
    _ldg_nc_u32_off,
    _ldg_v2_u32_addr,
    _ldg_v4_u32,
    _ldg_v4_u32_addr,
    _pack_4exp_u32,
    _reduce_max_8lanes_w8,
    _stg_cs_v4_u32_addr,
    _stg_v4_u32,
    _stg_v4_u32_addr,
    sm100_atom_word_index,
)

# 6. quantize_1x128_lanes_sm100 & quantize_1x128_fp32_sm100 (BSFP8 1x128, FP32/UE8M0)
# =============================================================================

@cute.kernel
def _quantize_1x128_lanes_sm100_kernel(
    x_u32: cute.Tensor,       # [M * K // 2] uint32 (16B aligned)
    out_u32: cute.Tensor,     # [M * K // 4] uint32 (16B aligned)
    scales_f32: cute.Tensor,  # [k_groups * m_pad] float32 (K-major)
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    kg_mul: cutlass.Int32,
    kg_slo: cutlass.Int32,
    kg_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    k_groups = K >> cutlass.Int32(7)
    m_pad64 = cutlass.Int64(m_pad)
    real_groups = M * k_groups
    num_groups = (m_pad * k_groups) if zero_pad_rows != cutlass.Int32(0) else real_groups

    sub = tidx & cutlass.Int32(7)
    sub_in = cutlass.Int64(sub << cutlass.Int32(3))
    sub_out = cutlass.Int64(sub << cutlass.Int32(2))
    sub_mask = cutlass.Uint32(0xFF) << cutlass.Uint32(tidx & cutlass.Int32(24))
    floor_bits = (
        cutlass.Uint32(_FLOOR_BF16_BITS)
        if bf16_floor != cutlass.Int32(0)
        else cutlass.Uint32(_FLOOR_F32_BITS)
    )
    amax_floor = u32_as_float(floor_bits)

    stride = gdimx << cutlass.Int32(5)
    g = (bidx << cutlass.Int32(5)) + (tidx >> cutlass.Int32(3))

    if use_ue8m0 != cutlass.Int32(0):
        while g < num_groups:
            g64 = cutlass.Int64(g)
            u0 = cutlass.Uint32(0)
            u1 = cutlass.Uint32(0)
            u2 = cutlass.Uint32(0)
            u3 = cutlass.Uint32(0)
            v0 = cutlass.Uint32(0)
            v1 = cutlass.Uint32(0)
            v2 = cutlass.Uint32(0)
            v3 = cutlass.Uint32(0)
            if g < real_groups:
                in_u32_off = (g64 << cutlass.Int64(6)) + sub_in
                u0, u1, u2, u3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                v0, v1, v2, v3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))

            # Overlap 32-bit fast-divmod with the two LDG.128 loads in flight!
            m, kb = _fast_divmod_u32(g, k_groups, kg_mul, kg_slo, kg_shi)
            scale_index = cutlass.Int64(kb) * m_pad64 + cutlass.Int64(m)

            if g >= real_groups:
                if sub == cutlass.Int32(0):
                    scales_f32[scale_index] = cutlass.Float32(0.0)
            else:
                mx = fmax_f32(_abs_max_bf16x8_f32(u0, u1, u2, u3), _abs_max_bf16x8_f32(v0, v1, v2, v3))
                amax = fmax_f32(_reduce_max_8lanes_w8(mx, sub_mask), amax_floor)
                qs, _, ds = e8m0_from_amax_ue8m0(amax)
                o0, o1 = _fp8x8_from_bf16x8_scaled(u0, u1, u2, u3, qs)
                o2, o3 = _fp8x8_from_bf16x8_scaled(v0, v1, v2, v3, qs)
                out_u32_off = (g64 << cutlass.Int64(5)) + sub_out
                _stg_v4_u32(out_u32.iterator + out_u32_off, o0, o1, o2, o3)
                if sub == cutlass.Int32(0):
                    scales_f32[scale_index] = ds
            g = g + stride
    else:
        while g < num_groups:
            g64 = cutlass.Int64(g)
            u0 = cutlass.Uint32(0)
            u1 = cutlass.Uint32(0)
            u2 = cutlass.Uint32(0)
            u3 = cutlass.Uint32(0)
            v0 = cutlass.Uint32(0)
            v1 = cutlass.Uint32(0)
            v2 = cutlass.Uint32(0)
            v3 = cutlass.Uint32(0)
            if g < real_groups:
                in_u32_off = (g64 << cutlass.Int64(6)) + sub_in
                u0, u1, u2, u3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                v0, v1, v2, v3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))

            m, kb = _fast_divmod_u32(g, k_groups, kg_mul, kg_slo, kg_shi)
            scale_index = cutlass.Int64(kb) * m_pad64 + cutlass.Int64(m)

            if g >= real_groups:
                if sub == cutlass.Int32(0):
                    scales_f32[scale_index] = cutlass.Float32(0.0)
            else:
                mx = fmax_f32(_abs_max_bf16x8_f32(u0, u1, u2, u3), _abs_max_bf16x8_f32(v0, v1, v2, v3))
                amax = fmax_f32(_reduce_max_8lanes_w8(mx, sub_mask), amax_floor)
                qs = div_rn_f32(cutlass.Float32(448.0), amax)
                o0, o1 = _fp8x8_from_bf16x8_scaled(u0, u1, u2, u3, qs)
                o2, o3 = _fp8x8_from_bf16x8_scaled(v0, v1, v2, v3, qs)
                out_u32_off = (g64 << cutlass.Int64(5)) + sub_out
                _stg_v4_u32(out_u32.iterator + out_u32_off, o0, o1, o2, o3)
                if sub == cutlass.Int32(0):
                    scales_f32[scale_index] = div_rn_f32(cutlass.Float32(1.0), qs)
            g = g + stride


@cute.jit
def quantize_1x128_lanes_sm100(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    scales_f32: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    zero_pad_rows: cutlass.Int32,
    kg_mul: cutlass.Int32,
    kg_slo: cutlass.Int32,
    kg_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_lanes_sm100_kernel(
            x_u32, out_u32, scales_f32, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows,
            kg_mul, kg_slo, kg_shi, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x128_lanes_sm100_kernel(
            x_u32, out_u32, scales_f32, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows,
            kg_mul, kg_slo, kg_shi, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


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
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    k_blocks_u = cutlass.Uint32(K >> cutlass.Int32(7))
    rows_to_run = m_pad if zero_pad_rows != cutlass.Int32(0) else M
    total_u = cutlass.Uint32(rows_to_run) * k_blocks_u
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    amax_floor = (
        u32_as_float(cutlass.Uint32(_FLOOR_BF16_BITS))
        if bf16_floor != cutlass.Int32(0)
        else u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
    )

    while w_u < total_u:
        m_u = w_u // k_blocks_u
        kb = cutlass.Int32(w_u - m_u * k_blocks_u)
        m = cutlass.Int32(m_u)
        sf_idx = cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)
        if m >= M:
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = cutlass.Float32(0.0)
        else:
            idx = (cutlass.Int64(w_u) << cutlass.Int64(5)) + cutlass.Int64(lane)
            lo32, hi32 = unpack_u64_to_u32_pair(x_i64[idx])
            my_ax = abs_max_bf16x4_f32(lo32, hi32)
            amax = fmax_f32(reduce_max_32lanes(my_ax), amax_floor)
            qs, _, ds = e8m0_from_amax(amax, use_ue8m0)
            out_i32[idx] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = ds
        w_u = w_u + n_warps_u


@cute.jit
def quantize_1x128_fp32_sm100(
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
# 7. quantize_1x128_packed_sm100 (16B LDG.128/STG.128 + 8B fallback, SM100 atom)
# =============================================================================

@cute.kernel
def _quantize_1x128_packed_atom_kernel(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad128: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    kp_mul: cutlass.Int32,
    kp_slo: cutlass.Int32,
    kp_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    num_kp = K >> cutlass.Int32(7)
    if num_kp > cutlass.Int32(0):
        amax_floor = (
            u32_as_float(cutlass.Uint32(_FLOOR_BF16_BITS))
            if bf16_floor != cutlass.Int32(0)
            else u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS))
        )
        x_base = cutlass.Uint64(x_i64.iterator.toint())
        out_base = cutlass.Uint64(out_i32.iterator.toint())
        align_bad = (x_base & cutlass.Uint64(15)) | (out_base & cutlass.Uint64(15))

        if align_bad == cutlass.Uint64(0):
            # Fast 16B LDG.NC.128 / STG.128 path (8 lanes per 1x128 block = 32 blocks/CTA)
            total_groups = m_pad128 * num_kp
            real_groups = M * num_kp
            sub = tidx & cutlass.Int32(7)
            sub_in_bytes = cutlass.Uint64(sub << cutlass.Int32(5))
            sub_out_bytes = cutlass.Uint64(sub << cutlass.Int32(4))
            sub_mask = cutlass.Uint32(0xFF) << cutlass.Uint32(tidx & cutlass.Int32(24))
            stride = gdim << cutlass.Int32(5)
            g = (bidx << cutlass.Int32(5)) + (tidx >> cutlass.Int32(3))

            if use_ue8m0 != cutlass.Int32(0):
                while g < total_groups:
                    gu64 = cutlass.Uint64(g)
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    v0 = cutlass.Uint32(0)
                    v1 = cutlass.Uint32(0)
                    v2 = cutlass.Uint32(0)
                    v3 = cutlass.Uint32(0)
                    if g < real_groups:
                        in_addr = x_base + (gu64 << cutlass.Uint64(8)) + sub_in_bytes
                        u0, u1, u2, u3 = _ldg_v4_u32_addr(in_addr)
                        v0, v1, v2, v3 = _ldg_v4_u32_addr(in_addr + cutlass.Uint64(16))

                    m, kb = _fast_divmod_u32(g, num_kp, kp_mul, kp_slo, kp_shi)
                    sf_idx = sm100_atom_word_index(m, kb, num_kp)
                    if g >= real_groups:
                        if sub == cutlass.Int32(0):
                            out_sf[sf_idx] = cutlass.Int32(0)
                    else:
                        mx = fmax_f32(_abs_max_bf16x8_f32(u0, u1, u2, u3), _abs_max_bf16x8_f32(v0, v1, v2, v3))
                        amax = fmax_f32(_reduce_max_8lanes_w8(mx, sub_mask), amax_floor)
                        qs, byte_v, _ = e8m0_from_amax_ue8m0(amax)
                        o0, o1 = _fp8x8_from_bf16x8_scaled(u0, u1, u2, u3, qs)
                        o2, o3 = _fp8x8_from_bf16x8_scaled(v0, v1, v2, v3, qs)
                        out_addr = out_base + (gu64 << cutlass.Uint64(7)) + sub_out_bytes
                        _stg_v4_u32_addr(out_addr, o0, o1, o2, o3)
                        if sub == cutlass.Int32(0):
                            out_sf[sf_idx] = cutlass.Int32(byte_v * cutlass.Uint32(0x01010101))
                    g = g + stride
            else:
                while g < total_groups:
                    gu64 = cutlass.Uint64(g)
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    v0 = cutlass.Uint32(0)
                    v1 = cutlass.Uint32(0)
                    v2 = cutlass.Uint32(0)
                    v3 = cutlass.Uint32(0)
                    if g < real_groups:
                        in_addr = x_base + (gu64 << cutlass.Uint64(8)) + sub_in_bytes
                        u0, u1, u2, u3 = _ldg_v4_u32_addr(in_addr)
                        v0, v1, v2, v3 = _ldg_v4_u32_addr(in_addr + cutlass.Uint64(16))

                    m, kb = _fast_divmod_u32(g, num_kp, kp_mul, kp_slo, kp_shi)
                    sf_idx = sm100_atom_word_index(m, kb, num_kp)
                    if g >= real_groups:
                        if sub == cutlass.Int32(0):
                            out_sf[sf_idx] = cutlass.Int32(0)
                    else:
                        mx = fmax_f32(_abs_max_bf16x8_f32(u0, u1, u2, u3), _abs_max_bf16x8_f32(v0, v1, v2, v3))
                        amax = fmax_f32(_reduce_max_8lanes_w8(mx, sub_mask), amax_floor)
                        qs, byte_v, _ = e8m0_from_amax(amax, cutlass.Int32(0))
                        o0, o1 = _fp8x8_from_bf16x8_scaled(u0, u1, u2, u3, qs)
                        o2, o3 = _fp8x8_from_bf16x8_scaled(v0, v1, v2, v3, qs)
                        out_addr = out_base + (gu64 << cutlass.Uint64(7)) + sub_out_bytes
                        _stg_v4_u32_addr(out_addr, o0, o1, o2, o3)
                        if sub == cutlass.Int32(0):
                            out_sf[sf_idx] = cutlass.Int32(byte_v * cutlass.Uint32(0x01010101))
                    g = g + stride
        else:
            # 8B-aligned fallback (32 lanes per 1x128 block = 8 blocks/CTA)
            lane = tidx & cutlass.Int32(31)
            total_warps = m_pad128 * num_kp
            real_warps = M * num_kp
            n_warps = gdim * cutlass.Int32(_WARPS)
            w = bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5))

            while w < total_warps:
                m, kb = _fast_divmod_u32(w, num_kp, kp_mul, kp_slo, kp_shi)
                sf_idx = sm100_atom_word_index(m, kb, num_kp)
                if w >= real_warps:
                    if lane == cutlass.Int32(0):
                        out_sf[sf_idx] = cutlass.Int32(0)
                else:
                    idx = (cutlass.Int64(w) << cutlass.Int64(5)) + cutlass.Int64(lane)
                    lo32, hi32 = _ldg_v2_u32_addr(x_base + (cutlass.Uint64(idx) << cutlass.Uint64(3)))
                    my_ax = abs_max_bf16x4_f32(lo32, hi32)
                    amax = fmax_f32(reduce_max_32lanes(my_ax), amax_floor)
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    out_i32[idx] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                    if lane == cutlass.Int32(0):
                        out_sf[sf_idx] = cutlass.Int32(byte_v * cutlass.Uint32(0x01010101))
                w = w + n_warps


@cute.jit
def quantize_1x128_packed_sm100(
    x_i64: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad128: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    bf16_floor: cutlass.Int32,
    kp_mul: cutlass.Int32,
    kp_slo: cutlass.Int32,
    kp_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x128_packed_atom_kernel(
            x_i64, out_i32, out_sf, M, K, m_pad128, use_ue8m0, bf16_floor, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x128_packed_atom_kernel(
            x_i64, out_i32, out_sf, M, K, m_pad128, use_ue8m0, bf16_floor, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 8. quantize_128x128 (arbitrary N, K; 1 CTA = 128 threads per 128x128 block)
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
    bf16_floor = u32_as_float(cutlass.Uint32(_FLOOR_BF16_BITS))

    tile = bidx
    while tile < total_tiles:
        nb = tile // k_blocks
        kb = tile - nb * k_blocks
        r0 = nb << cutlass.Int32(7)
        c0 = kb << cutlass.Int32(7)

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
            bmax = fmax_f32(fmax_f32(s_buf[0], s_buf[1]), fmax_f32(s_buf[2], s_buf[3]))
            bmax = fmax_f32(bmax, bf16_floor)
            qs, _, ds = e8m0_from_amax(bmax, use_ue8m0)
            out_sf[cutlass.Int64(nb) * cutlass.Int64(k_blocks) + cutlass.Int64(kb)] = ds
            s_buf[0] = qs
        cute.arch.barrier()

        qs = s_buf[0]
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
                        out_u8[row_off + cutlass.Int64(c)] = fp8_from_float(mul_rn_f32(fv, qs))
            ri = ri + cutlass.Int32(4)
        cute.arch.barrier()
        tile = tile + gdim


@cute.jit
def quantize_128x128_sm100(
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
# 9. Scale Repacks (SM100 128x4 MXFP8 atom + 1x128 & 128x128 FP8 atom)
# =============================================================================

_REPACK_ATOM_THREADS = 128  # 4 warps/CTA -> 4 atoms/CTA; 16 CTAs/SM = 64 warps/SM (100% occ, 50% CTA slots for PDL)
_REPACK_ATOM_WARPS = _REPACK_ATOM_THREADS // 32


@cute.kernel
def _repack_ue8m0_atom128x4_kernel(
    dst: cute.Tensor,
    src: cute.Tensor,
    m_in: cutlass.Int32,
    m_blocks: cutlass.Int32,
    k_blocks_in: cutlass.Int32,
    k_blocks_out: cutlass.Int32,
    mb_mul: cutlass.Int32,
    mb_slo: cutlass.Int32,
    mb_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    """Single-pass warp-per-atom MXFP8 scale repack into SM100 128x4 (SWIZZLE_32_4_4) layout.

    Each warp (32 lanes, lane = r32 in [0..31]) owns one 128x4 atom tile (m_blk, kp):
      - Reads 16 coalesced 128B warp segments from K-major src[kb * m_in + m] via LDG.E.NC.
      - Packs 4 consecutive K/32 IEEE-754 exponents into little-endian u32 via add+prmt.
      - Zero-pads any out-of-bounds m >= m_in or kb >= k_blocks_in slots in-kernel.
      - Writes 512 contiguous bytes (16 full 32B sectors) in a single STG.E.CS.128.
      - Zero SMEM, zero shuffles, zero IDIV (Granlund-Montgomery fast_divmod_u32), safe late PDL.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    if pdl != cutlass.Int32(0):
        pdl_wait_fence()

    if m_blocks > cutlass.Int32(0) and k_blocks_out > cutlass.Int32(0):
        lane = tidx & cutlass.Int32(31)
        warp = tidx >> cutlass.Int32(5)
        total_atoms_u = cutlass.Uint32(m_blocks) * cutlass.Uint32(k_blocks_out)
        stride_u = cutlass.Uint32(gdim * cutlass.Int32(_REPACK_ATOM_WARPS))
        atom_u = cutlass.Uint32(bidx * cutlass.Int32(_REPACK_ATOM_WARPS) + warp)

        src_base = cutlass.Uint64(src.iterator.toint())
        dst_base = cutlass.Uint64(dst.iterator.toint())
        m_in_64 = cutlass.Uint64(m_in)
        m_in_bytes = m_in_64 << cutlass.Uint64(2)
        k_out_64 = cutlass.Uint64(k_blocks_out)
        lane_16b = cutlass.Uint64(lane) << cutlass.Uint64(4)
        lane_64 = cutlass.Uint64(lane)

        while atom_u < total_atoms_u:
            # m_blk fastest -> adjacent warps stream contiguously across K-major src (80% of traffic).
            kp, m_blk = _fast_divmod_u32(
                cutlass.Int32(atom_u), m_blocks, mb_mul, mb_slo, mb_shi
            )
            m_base = m_blk << cutlass.Int32(7)
            kb_base = kp << cutlass.Int32(2)

            p0 = src_base + (
                (cutlass.Uint64(kb_base) * m_in_64 + cutlass.Uint64(m_base) + lane_64)
                << cutlass.Uint64(2)
            )
            p1 = p0 + m_in_bytes
            p2 = p1 + m_in_bytes
            p3 = p2 + m_in_bytes

            w0 = cutlass.Uint32(0)
            w1 = cutlass.Uint32(0)
            w2 = cutlass.Uint32(0)
            w3 = cutlass.Uint32(0)

            if (m_base + cutlass.Int32(128) <= m_in) and (kb_base + cutlass.Int32(4) <= k_blocks_in):
                # Interior fast path (warp-uniform): issue all 16 coalesced 128B loads for max MLP.
                a0 = _ldg_nc_u32_off(p0, 0)
                b0 = _ldg_nc_u32_off(p0, 128)
                c0 = _ldg_nc_u32_off(p0, 256)
                d0 = _ldg_nc_u32_off(p0, 384)

                a1 = _ldg_nc_u32_off(p1, 0)
                b1 = _ldg_nc_u32_off(p1, 128)
                c1 = _ldg_nc_u32_off(p1, 256)
                d1 = _ldg_nc_u32_off(p1, 384)

                a2 = _ldg_nc_u32_off(p2, 0)
                b2 = _ldg_nc_u32_off(p2, 128)
                c2 = _ldg_nc_u32_off(p2, 256)
                d2 = _ldg_nc_u32_off(p2, 384)

                a3 = _ldg_nc_u32_off(p3, 0)
                b3 = _ldg_nc_u32_off(p3, 128)
                c3 = _ldg_nc_u32_off(p3, 256)
                d3 = _ldg_nc_u32_off(p3, 384)

                w0 = _pack_4exp_u32(a0, a1, a2, a3)
                w1 = _pack_4exp_u32(b0, b1, b2, b3)
                w2 = _pack_4exp_u32(c0, c1, c2, c3)
                w3 = _pack_4exp_u32(d0, d1, d2, d3)
            else:
                # Boundary atom path: strictly guard every read and zero-pad OOB M/K_sf slots.
                k0_ok = kb_base < k_blocks_in
                k1_ok = (kb_base + cutlass.Int32(1)) < k_blocks_in
                k2_ok = (kb_base + cutlass.Int32(2)) < k_blocks_in
                k3_ok = (kb_base + cutlass.Int32(3)) < k_blocks_in
                m0 = m_base + lane

                if m0 < m_in:
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    if k0_ok:
                        u0 = _ldg_nc_u32_off(p0, 0)
                    if k1_ok:
                        u1 = _ldg_nc_u32_off(p1, 0)
                    if k2_ok:
                        u2 = _ldg_nc_u32_off(p2, 0)
                    if k3_ok:
                        u3 = _ldg_nc_u32_off(p3, 0)
                    w0 = _pack_4exp_u32(u0, u1, u2, u3)

                if (m0 + cutlass.Int32(32)) < m_in:
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    if k0_ok:
                        u0 = _ldg_nc_u32_off(p0, 128)
                    if k1_ok:
                        u1 = _ldg_nc_u32_off(p1, 128)
                    if k2_ok:
                        u2 = _ldg_nc_u32_off(p2, 128)
                    if k3_ok:
                        u3 = _ldg_nc_u32_off(p3, 128)
                    w1 = _pack_4exp_u32(u0, u1, u2, u3)

                if (m0 + cutlass.Int32(64)) < m_in:
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    if k0_ok:
                        u0 = _ldg_nc_u32_off(p0, 256)
                    if k1_ok:
                        u1 = _ldg_nc_u32_off(p1, 256)
                    if k2_ok:
                        u2 = _ldg_nc_u32_off(p2, 256)
                    if k3_ok:
                        u3 = _ldg_nc_u32_off(p3, 256)
                    w2 = _pack_4exp_u32(u0, u1, u2, u3)

                if (m0 + cutlass.Int32(96)) < m_in:
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    if k0_ok:
                        u0 = _ldg_nc_u32_off(p0, 384)
                    if k1_ok:
                        u1 = _ldg_nc_u32_off(p1, 384)
                    if k2_ok:
                        u2 = _ldg_nc_u32_off(p2, 384)
                    if k3_ok:
                        u3 = _ldg_nc_u32_off(p3, 384)
                    w3 = _pack_4exp_u32(u0, u1, u2, u3)

            dst_atom = cutlass.Uint64(m_blk) * k_out_64 + cutlass.Uint64(kp)
            dst_addr = dst_base + (dst_atom << cutlass.Uint64(9)) + lane_16b
            _stg_cs_v4_u32_addr(dst_addr, w0, w1, w2, w3)

            atom_u = atom_u + stride_u

    if pdl != cutlass.Int32(0):
        cute.arch.barrier()
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


@cute.jit
def repack_ue8m0_atom128x4_sm100(
    dst: cute.Tensor,
    src: cute.Tensor,
    m_in: cutlass.Int32,
    m_blocks: cutlass.Int32,
    k_blocks_in: cutlass.Int32,
    k_blocks_out: cutlass.Int32,
    mb_mul: cutlass.Int32,
    mb_slo: cutlass.Int32,
    mb_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _repack_ue8m0_atom128x4_kernel(
            dst, src, m_in, m_blocks, k_blocks_in, k_blocks_out,
            mb_mul, mb_slo, mb_shi, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_REPACK_ATOM_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _repack_ue8m0_atom128x4_kernel(
            dst, src, m_in, m_blocks, k_blocks_in, k_blocks_out,
            mb_mul, mb_slo, mb_shi, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_REPACK_ATOM_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def _repack_ue8m0_1x128_atom_kernel(
    dst: cute.Tensor,
    src: cute.Tensor,
    M: cutlass.Int32,
    m_pad4: cutlass.Int32,
    m_pad128: cutlass.Int32,
    k_blocks: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    m_pad128_u = cutlass.Uint32(m_pad128)
    total_u = m_pad128_u * cutlass.Uint32(k_blocks)
    stride_u = cutlass.Uint32(gdim * cutlass.Int32(_THREADS))
    idx_u = cutlass.Uint32(bidx * cutlass.Int32(_THREADS) + tidx)

    while idx_u < total_u:
        kb_u = idx_u // m_pad128_u
        m = cutlass.Int32(idx_u - kb_u * m_pad128_u)
        kb = cutlass.Int32(kb_u)
        word = cutlass.Uint32(0)
        if m < M:
            fb = float_as_u32(src[cutlass.Int64(kb) * cutlass.Int64(m_pad4) + cutlass.Int64(m)])
            word = ((fb >> cutlass.Uint32(23)) & cutlass.Uint32(0xFF)) * cutlass.Uint32(0x01010101)
        dst[sm100_atom_word_index(m, kb, k_blocks)] = cutlass.Int32(word)
        idx_u = idx_u + stride_u


@cute.jit
def repack_ue8m0_1x128_atom_sm100(
    dst: cute.Tensor,
    src: cute.Tensor,
    M: cutlass.Int32,
    m_pad4: cutlass.Int32,
    m_pad128: cutlass.Int32,
    k_blocks: cutlass.Int32,
    grid_x: cutlass.Int32,
    stream: cuda.CUstream,
):
    _repack_ue8m0_1x128_atom_kernel(dst, src, M, m_pad4, m_pad128, k_blocks).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
    )


@cute.kernel
def _repack_ue8m0_128x128_atom_kernel(
    dst: cute.Tensor,
    src: cute.Tensor,
    N: cutlass.Int32,
    n_blocks: cutlass.Int32,
    n_pad128: cutlass.Int32,
    k_blocks: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    n_pad128_u = cutlass.Uint32(n_pad128)
    total_u = n_pad128_u * cutlass.Uint32(k_blocks)
    stride_u = cutlass.Uint32(gdim * cutlass.Int32(_THREADS))
    idx_u = cutlass.Uint32(bidx * cutlass.Int32(_THREADS) + tidx)

    while idx_u < total_u:
        kb_u = idx_u // n_pad128_u
        n = cutlass.Int32(idx_u - kb_u * n_pad128_u)
        kb = cutlass.Int32(kb_u)
        word = cutlass.Uint32(0)
        nb = n >> cutlass.Int32(7)
        if n < N and nb < n_blocks:
            fb = float_as_u32(src[cutlass.Int64(nb) * cutlass.Int64(k_blocks) + cutlass.Int64(kb)])
            word = ((fb >> cutlass.Uint32(23)) & cutlass.Uint32(0xFF)) * cutlass.Uint32(0x01010101)
        dst[sm100_atom_word_index(n, kb, k_blocks)] = cutlass.Int32(word)
        idx_u = idx_u + stride_u


@cute.jit
def repack_ue8m0_128x128_atom_sm100(
    dst: cute.Tensor,
    src: cute.Tensor,
    N: cutlass.Int32,
    n_blocks: cutlass.Int32,
    n_pad128: cutlass.Int32,
    k_blocks: cutlass.Int32,
    grid_x: cutlass.Int32,
    stream: cuda.CUstream,
):
    _repack_ue8m0_128x128_atom_kernel(dst, src, N, n_blocks, n_pad128, k_blocks).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
    )
