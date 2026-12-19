"""SM100 dense 1x32 MXFP8 and fused SwiGLU + 1x32 quantizers."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from kernels.common.quant_math import (
    abs_max_bf16x4_f32,
    e8m0_from_amax,
    fabs_f32,
    fmax_f32,
    fp8_from_float,
    mul_rn_f32,
    pack_4bytes_from_lanes,
    reduce_max_32lanes,
    reduce_max_8lanes,
    shfl_bfly_f32,
    silu2_mul_bf16x2,
    u32_as_float,
    unpack_u64_to_u32_pair,
)
from kernels.common.sync import pdl_prologue_gated
from .quant_ptx import (
    _FLOOR_F32_BITS,
    _THREADS,
    _WARPS,
    _abs_max_bf16x8_f32,
    _fast_divmod_u32,
    _fast_ue8m0_from_bf16_amax,
    _fp8x4_from_bf16x4_scaled,
    _fp8x8_from_bf16x8_scaled,
    _ldg_v4_u32,
    _ldg_v4_u32_addr,
    _pack_4bytes_even_lanes_w8,
    _quantize16_packed_bf16_uniform_and_store,
    _sm100_atom_word_index_u32,
    _stg_v4_u32_addr,
    sm100_atom_word_index,
)

# 1. quantize_1x32_fp32 (arbitrary K % 32 == 0, FP32 K-major scales)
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
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    k_blocks_u = cutlass.Uint32(K >> cutlass.Int32(5))
    total_u = cutlass.Uint32(m_pad) * k_blocks_u
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    while w_u < total_u:
        m_u = w_u // k_blocks_u
        kb = cutlass.Int32(w_u - m_u * k_blocks_u)
        m = cutlass.Int32(m_u)
        sf_idx = cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)
        if m >= M:
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = cutlass.Float32(0.0)
        else:
            elem_idx = (cutlass.Int64(w_u) << cutlass.Int64(5)) + cutlass.Int64(lane)
            h_u16 = x_u16[elem_idx]
            xv = u32_as_float(cutlass.Uint32(h_u16) << cutlass.Uint32(16))
            amax = fmax_f32(reduce_max_32lanes(fabs_f32(xv)), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
            qs, _, ds = e8m0_from_amax(amax, use_ue8m0)
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = ds
            out_u8[elem_idx] = fp8_from_float(mul_rn_f32(xv, qs))
        w_u = w_u + n_warps_u


@cute.jit
def quantize_1x32_fp32_sm100(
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
    if pdl != cutlass.Int32(0):
        _quantize_1x32_fp32_kernel(x_u16, out_u8, out_sf, M, K, m_pad, use_ue8m0, pdl).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_fp32_kernel(x_u16, out_u8, out_sf, M, K, m_pad, use_ue8m0, pdl).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 2. quantize_1x32_packed_wide (16B LDG.NC.128 / STG.128, packed BF16x2, zero div)
# =============================================================================

@cute.kernel
def _quantize_1x32_packed_wide_kernel(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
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
        total_words = m_pad * num_kp
        loop_words = (total_words + cutlass.Int32(3)) & ~cutlass.Int32(3)
        real_words = M * num_kp
        word_stride = gdim << cutlass.Int32(5)
        word = (bidx << cutlass.Int32(5)) + (tidx >> cutlass.Int32(3))
        warp_word_base = word & ~cutlass.Int32(3)
        j = tidx & cutlass.Int32(7)

        if use_ue8m0 != cutlass.Int32(0):
            while warp_word_base < loop_words:
                if warp_word_base >= real_words:
                    if j == cutlass.Int32(0) and word < total_words:
                        m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
                        sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
                        out_sf[cutlass.Int64(sf_u32)] = cutlass.Int32(0)
                else:
                    a0 = cutlass.Uint32(0)
                    a1 = cutlass.Uint32(0)
                    a2 = cutlass.Uint32(0)
                    a3 = cutlass.Uint32(0)
                    b0 = cutlass.Uint32(0)
                    b1 = cutlass.Uint32(0)
                    b2 = cutlass.Uint32(0)
                    b3 = cutlass.Uint32(0)
                    if word < real_words:
                        in_u32_off = (cutlass.Int64(word) << cutlass.Int64(6)) + cutlass.Int64(j << cutlass.Int32(3))
                        a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                        b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))

                    # Overlap 32-bit fast-divmod + 32-bit atom index with the two LDG.128 loads in flight!
                    m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
                    sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
                    _quantize16_packed_bf16_uniform_and_store(
                        a0, a1, a2, a3, b0, b1, b2, b3,
                        out_u32, word, real_words, total_words, out_sf, sf_u32, j, True,
                    )
                word = word + word_stride
                warp_word_base = warp_word_base + word_stride
        else:
            while warp_word_base < loop_words:
                if warp_word_base >= real_words:
                    if j == cutlass.Int32(0) and word < total_words:
                        m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
                        sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
                        out_sf[cutlass.Int64(sf_u32)] = cutlass.Int32(0)
                else:
                    a0 = cutlass.Uint32(0)
                    a1 = cutlass.Uint32(0)
                    a2 = cutlass.Uint32(0)
                    a3 = cutlass.Uint32(0)
                    b0 = cutlass.Uint32(0)
                    b1 = cutlass.Uint32(0)
                    b2 = cutlass.Uint32(0)
                    b3 = cutlass.Uint32(0)
                    if word < real_words:
                        in_u32_off = (cutlass.Int64(word) << cutlass.Int64(6)) + cutlass.Int64(j << cutlass.Int32(3))
                        a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                        b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))

                    m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
                    sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
                    _quantize16_packed_bf16_uniform_and_store(
                        a0, a1, a2, a3, b0, b1, b2, b3,
                        out_u32, word, real_words, total_words, out_sf, sf_u32, j, False,
                    )
                word = word + word_stride
                warp_word_base = warp_word_base + word_stride


@cute.jit
def quantize_1x32_packed_wide_sm100(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    kp_mul: cutlass.Int32,
    kp_slo: cutlass.Int32,
    kp_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x32_packed_wide_kernel(
            x_u32, out_u32, out_sf, M, K, m_pad, use_ue8m0, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            min_blocks_per_mp=8,
            preferred_smem_carveout=0,
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_packed_wide_kernel(
            x_u32, out_u32, out_sf, M, K, m_pad, use_ue8m0, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            min_blocks_per_mp=8,
            preferred_smem_carveout=0,
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 3. quantize_1x32_packed_narrow (8B LDG.64 / STG.32 fallback, SM100 1-D atom)
# =============================================================================

@cute.kernel
def _quantize_1x32_packed_narrow_kernel(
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
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = K >> cutlass.Int32(7)
    k_groups_u = cutlass.Uint32(num_kp // iters)
    k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
    total_u = cutlass.Uint32(m_pad) * k_groups_u
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    while w_u < total_u:
        m_u = w_u // k_groups_u
        kg = cutlass.Int32(w_u - m_u * k_groups_u)
        m = cutlass.Int32(m_u)
        kp_base = kg * iters

        if m >= M:
            if lane == cutlass.Int32(0):
                it = cutlass.Int32(0)
                while it < iters:
                    out_sf[sm100_atom_word_index(m, kp_base + it, num_kp)] = cutlass.Int32(0)
                    it = it + cutlass.Int32(1)
        else:
            row_base = cutlass.Int64(m) * k_i64
            it = cutlass.Int32(0)
            while it < iters:
                kp = kp_base + it
                idx = row_base + cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                lo32, hi32 = unpack_u64_to_u32_pair(x_i64[idx])
                my_ax = abs_max_bf16x4_f32(lo32, hi32)
                amax = fmax_f32(reduce_max_8lanes(my_ax), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                out_i32[idx] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[sm100_atom_word_index(m, kp, num_kp)] = packed_w
                it = it + cutlass.Int32(1)
        w_u = w_u + n_warps_u


@cute.jit
def quantize_1x32_packed_narrow_sm100(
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
    if pdl != cutlass.Int32(0):
        _quantize_1x32_packed_narrow_kernel(x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, iters, pdl).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_packed_narrow_kernel(x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, iters, pdl).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 4. silu_chunk_mul_quantize_1x32_wide (non-persistent 4x LDG.NC.128 / 1x STG.128)
# =============================================================================

@dsl_user_op
def _silu_bf16x2(g_u32: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Bit-exact bf16x2 SiLU(g) = 0.5*g * tanh.approx(0.5*g) + 0.5*g (decoupled from up load)."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(g_u32).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 half2, xh, t;\n"
        "  mov.b32 half2, 0x3f003f00;\n"
        "  mul.rn.bf16x2 xh, $1, half2;\n"
        "  tanh.approx.bf16x2 t, xh;\n"
        "  fma.rn.bf16x2 $0, xh, t, xh;\n"
        "}",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _mul_bf16x2(a_u32: cutlass.Uint32, b_u32: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Bit-exact bf16x2 elementwise product (mul.rn.bf16x2)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(a_u32).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b_u32).ir_value(loc=loc, ip=ip),
        ],
        "mul.rn.bf16x2 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _decode_ue8m0(amax: cutlass.Float32, *, loc=None, ip=None):
    """Power-of-two quantization after max(amax, 1e-10), including +inf."""
    pair = llvm.StructType.get_literal([T.f32(), T.i32()])
    res = llvm.inline_asm(
        pair,
        [cutlass.Float32(amax).ir_value(loc=loc, ip=ip)],
        # 448 = 1.75 * 2^8. Adding 0x1fffff carries into the exponent iff
        # the mantissa exceeds 0x600000. A floored, finite amax always gives
        # a scale byte in [1,247]. +inf uses 254 and a subnormal reciprocal.
        "{\n"
        "  .reg .u32 x, b, r; .reg .pred finite;\n"
        "  mov.b32 x, $2;\n"
        "  setp.lt.u32 finite, x, 0x7f800000;\n"
        "  add.u32 b, x, 0x1fffff;\n"
        "  shr.u32 b, b, 23;\n"
        "  sub.u32 b, b, 8;\n"
        "  selp.u32 $1, b, 254, finite;\n"
        "  sub.u32 r, 254, b;\n"
        "  shl.b32 r, r, 23;\n"
        "  selp.b32 r, r, 0x00400000, finite;\n"
        "  mov.b32 $0, r;\n"
        "}",
        "=f,=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@cute.kernel
def _silu_chunk_mul_quantize_1x32_decode_kernel(
    gu: cute.Tensor,
    out: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    pdl: cutlass.Int32,
):
    """One 128-column block and eight rows per CTA, for the first column of an MX scale atom."""
    tid, _, _ = cute.arch.thread_idx()
    kp, tile, _ = cute.arch.block_idx()
    m = (tile << 3) + (tid >> 4)
    j = tid & 15
    # Each lane consumes eight consecutive BF16 pairs (gate, up). Keep address
    # arithmetic independent of the upstream GEMM, then wait before any loads.
    offset = cutlass.Int64(m) * cutlass.Int64(inter) + cutlass.Int64((kp << 6) + (j << 2))
    pdl_prologue_gated(pdl, tid, cutlass.Int32(1))

    g0, g1, g2, g3 = (cutlass.Uint32(0),) * 4
    u0, u1, u2, u3 = (cutlass.Uint32(0),) * 4
    if m < M:
        gu_u32 = cute.recast_ptr(gu.iterator, dtype=cutlass.Uint32)
        g0, g1, g2, g3 = _ldg_v4_u32(gu_u32 + offset)
        u0, u1, u2, u3 = _ldg_v4_u32(gu_u32 + offset + cutlass.Int64(inter >> 1))

    # The first CTA clears whole inactive rows while the two input loads are
    # outstanding. The other CTAs never touch any byte belonging to these rows.
    base = kp << 7
    if tile == 0 and (tid >> 2) >= M:
        out_sf[base + tid] = cutlass.Int32(0)

    # Both half-warps participate even when the final row is unpaired.
    if (m & ~1) < M:
        h0 = silu2_mul_bf16x2(g0, u0)
        h1 = silu2_mul_bf16x2(g1, u1)
        h2 = silu2_mul_bf16x2(g2, u2)
        h3 = silu2_mul_bf16x2(g3, u3)
        ax = _abs_max_bf16x8_f32(h0, h1, h2, h3)
        ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(1)))
        ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(2)))
        ax = fmax_f32(ax, u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
        qs, scale = _decode_ue8m0(ax)
        if m < M:
            lo, hi = _fp8x8_from_bf16x8_scaled(h0, h1, h2, h3, qs)
            dst = cute.make_tensor(
                cute.recast_ptr(out.iterator, dtype=cutlass.Uint64),
                cute.make_layout((cute.size(out) // 8,)),
            )
            dst[cutlass.Int64(m) * cutlass.Int64(inter >> 3) + cutlass.Int64((kp << 4) + j)] = (
                cutlass.Uint64(lo) | (cutlass.Uint64(hi) << cutlass.Uint64(32))
            )
            # A half-warp covers exactly one 16-byte row of the scale atom.
            # Map the four group leaders to the four live bytes, and siblings
            # to the three padding words. Each warp writes one complete sector.
            sf = cute.make_tensor(
                cute.recast_ptr(out_sf.iterator, dtype=cutlass.Uint8),
                cute.make_layout((cutlass.Int64(cute.size(out_sf)) * 4,)),
            )
            col = ((j & 3) << 2) + (j >> 2)
            v = scale if (j & 3) == 0 else cutlass.Uint32(0)
            sf[cutlass.Int64(base + (m << 2)) * 4 + col] = cutlass.Uint8(v)


@cute.jit
def silu_chunk_mul_quantize_1x32_decode_sm100(
    gu: cute.Tensor,
    out: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    grid = [inter >> 7, (M + 7) >> 3, 1]
    if pdl != cutlass.Int32(0):
        _silu_chunk_mul_quantize_1x32_decode_kernel(
            gu, out, out_sf, M, inter, pdl
        ).launch(grid=grid, block=[128, 1, 1], stream=stream, use_pdl=True)
    else:
        _silu_chunk_mul_quantize_1x32_decode_kernel(
            gu, out, out_sf, M, inter, pdl
        ).launch(grid=grid, block=[128, 1, 1], stream=stream, use_pdl=False)


@cute.kernel
def _silu_chunk_mul_quantize_1x32_wide_kernel(
    gu_u32: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    kp_mul: cutlass.Int32,
    kp_slo: cutlass.Int32,
    kp_shi: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    num_kp = inter >> cutlass.Int32(7)
    if num_kp > cutlass.Int32(0):
        total_words = m_pad * num_kp
        real_words = M * num_kp
        full_real_words = real_words & ~cutlass.Int32(3)
        word = (bidx << cutlass.Int32(5)) + (tidx >> cutlass.Int32(3))
        warp_word_base = word & ~cutlass.Int32(3)
        j = tidx & cutlass.Int32(7)

        if warp_word_base < full_real_words:
            m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
            row_u32 = cutlass.Uint32(inter)
            col_u32 = (cutlass.Uint32(kp) << cutlass.Uint32(6)) | cutlass.Uint32(j << cutlass.Int32(3))
            in_u32_off = cutlass.Uint64(cutlass.Uint32(m)) * cutlass.Uint64(row_u32) + cutlass.Uint64(col_u32)
            gu_base = cutlass.Uint64(gu_u32.iterator.toint())
            gate_addr = gu_base + (in_u32_off << cutlass.Uint64(2))
            up_addr = gate_addr + (cutlass.Uint64(row_u32) << cutlass.Uint64(1))

            # Unpredicated 4x LDG.NC.128 in a single basic block with _silu_bf16x2(gate):
            # ptxas assigns separate dependency barriers to gate vs up so all 16 MUFU.TANH.BF16
            # execute while up is still in flight from HBM.
            g0, g1, g2, g3 = _ldg_v4_u32_addr(gate_addr)
            g4, g5, g6, g7 = _ldg_v4_u32_addr(gate_addr + cutlass.Uint64(16))
            u0, u1, u2, u3 = _ldg_v4_u32_addr(up_addr)
            u4, u5, u6, u7 = _ldg_v4_u32_addr(up_addr + cutlass.Uint64(16))

            sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
            out_base = cutlass.Uint64(out_u32.iterator.toint())
            out_addr = (
                out_base
                + (cutlass.Uint64(cutlass.Uint32(word)) << cutlass.Uint64(7))
                + cutlass.Uint64(cutlass.Uint32(j << cutlass.Int32(4)))
            )

            s0 = _silu_bf16x2(g0)
            s1 = _silu_bf16x2(g1)
            s2 = _silu_bf16x2(g2)
            s3 = _silu_bf16x2(g3)
            s4 = _silu_bf16x2(g4)
            s5 = _silu_bf16x2(g5)
            s6 = _silu_bf16x2(g6)
            s7 = _silu_bf16x2(g7)

            h0 = _mul_bf16x2(s0, u0)
            h1 = _mul_bf16x2(s1, u1)
            h2 = _mul_bf16x2(s2, u2)
            h3 = _mul_bf16x2(s3, u3)
            h4 = _mul_bf16x2(s4, u4)
            h5 = _mul_bf16x2(s5, u5)
            h6 = _mul_bf16x2(s6, u6)
            h7 = _mul_bf16x2(s7, u7)

            ax = fmax_f32(_abs_max_bf16x8_f32(h0, h1, h2, h3), _abs_max_bf16x8_f32(h4, h5, h6, h7))
            ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(1)))
            ax = fmax_f32(ax, u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))

            qs = cutlass.Float32(0.0)
            sb0 = cutlass.Uint32(0)
            if use_ue8m0 != cutlass.Int32(0):
                qs, sb0 = _fast_ue8m0_from_bf16_amax(ax)
            else:
                qs, sb0, _ = e8m0_from_amax(ax, cutlass.Int32(0))

            packed_sf = _pack_4bytes_even_lanes_w8(sb0)
            o0, o1 = _fp8x8_from_bf16x8_scaled(h0, h1, h2, h3, qs)
            o2, o3 = _fp8x8_from_bf16x8_scaled(h4, h5, h6, h7, qs)
            _stg_v4_u32_addr(out_addr, o0, o1, o2, o3)
            if j == cutlass.Int32(0):
                out_sf[cutlass.Int64(cutlass.Uint64(sf_u32))] = packed_sf
        elif warp_word_base < real_words:
            # Rare boundary warp when (M * num_kp) % 4 != 0 (at most 1 warp per grid).
            m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
            g0 = cutlass.Uint32(0)
            g1 = cutlass.Uint32(0)
            g2 = cutlass.Uint32(0)
            g3 = cutlass.Uint32(0)
            g4 = cutlass.Uint32(0)
            g5 = cutlass.Uint32(0)
            g6 = cutlass.Uint32(0)
            g7 = cutlass.Uint32(0)
            u0 = cutlass.Uint32(0)
            u1 = cutlass.Uint32(0)
            u2 = cutlass.Uint32(0)
            u3 = cutlass.Uint32(0)
            u4 = cutlass.Uint32(0)
            u5 = cutlass.Uint32(0)
            u6 = cutlass.Uint32(0)
            u7 = cutlass.Uint32(0)
            if word < real_words:
                row_u32 = cutlass.Uint32(inter)
                col_u32 = (cutlass.Uint32(kp) << cutlass.Uint32(6)) | cutlass.Uint32(j << cutlass.Int32(3))
                in_u32_off = cutlass.Uint64(cutlass.Uint32(m)) * cutlass.Uint64(row_u32) + cutlass.Uint64(col_u32)
                gu_base = cutlass.Uint64(gu_u32.iterator.toint())
                gate_addr = gu_base + (in_u32_off << cutlass.Uint64(2))
                up_addr = gate_addr + (cutlass.Uint64(row_u32) << cutlass.Uint64(1))
                g0, g1, g2, g3 = _ldg_v4_u32_addr(gate_addr)
                g4, g5, g6, g7 = _ldg_v4_u32_addr(gate_addr + cutlass.Uint64(16))
                u0, u1, u2, u3 = _ldg_v4_u32_addr(up_addr)
                u4, u5, u6, u7 = _ldg_v4_u32_addr(up_addr + cutlass.Uint64(16))

            sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
            h0 = silu2_mul_bf16x2(g0, u0)
            h1 = silu2_mul_bf16x2(g1, u1)
            h2 = silu2_mul_bf16x2(g2, u2)
            h3 = silu2_mul_bf16x2(g3, u3)
            h4 = silu2_mul_bf16x2(g4, u4)
            h5 = silu2_mul_bf16x2(g5, u5)
            h6 = silu2_mul_bf16x2(g6, u6)
            h7 = silu2_mul_bf16x2(g7, u7)
            if use_ue8m0 != cutlass.Int32(0):
                _quantize16_packed_bf16_uniform_and_store(
                    h0, h1, h2, h3, h4, h5, h6, h7,
                    out_u32, word, real_words, total_words, out_sf, sf_u32, j, True,
                )
            else:
                _quantize16_packed_bf16_uniform_and_store(
                    h0, h1, h2, h3, h4, h5, h6, h7,
                    out_u32, word, real_words, total_words, out_sf, sf_u32, j, False,
                )
        else:
            if j == cutlass.Int32(0) and word < total_words:
                m, kp = _fast_divmod_u32(word, num_kp, kp_mul, kp_slo, kp_shi)
                sf_u32 = _sm100_atom_word_index_u32(m, kp, num_kp)
                out_sf[cutlass.Int64(cutlass.Uint64(sf_u32))] = cutlass.Int32(0)


@cute.jit
def silu_chunk_mul_quantize_1x32_wide_sm100(
    gu_u32: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    kp_mul: cutlass.Int32,
    kp_slo: cutlass.Int32,
    kp_shi: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _silu_chunk_mul_quantize_1x32_wide_kernel(
            gu_u32, out_u32, out_sf, M, inter, m_pad, use_ue8m0, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            min_blocks_per_mp=6,
            preferred_smem_carveout=0,
            stream=stream,
            use_pdl=True,
        )
    else:
        _silu_chunk_mul_quantize_1x32_wide_kernel(
            gu_u32, out_u32, out_sf, M, inter, m_pad, use_ue8m0, kp_mul, kp_slo, kp_shi, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            min_blocks_per_mp=6,
            preferred_smem_carveout=0,
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 5. silu_chunk_mul_quantize_1x32_narrow (8B fallback, SM100 atom, PDL)
# =============================================================================

@cute.kernel
def _silu_chunk_mul_quantize_1x32_narrow_kernel(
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
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = inter >> cutlass.Int32(7)
    k_groups_u = cutlass.Uint32(num_kp // iters)
    inter_i64 = cutlass.Int64(inter >> cutlass.Int32(2))
    gu_stride_i64 = inter_i64 << cutlass.Int64(1)
    total_u = cutlass.Uint32(m_pad) * k_groups_u
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    while w_u < total_u:
        m_u = w_u // k_groups_u
        kg = cutlass.Int32(w_u - m_u * k_groups_u)
        m = cutlass.Int32(m_u)
        kp_base = kg * iters

        if m >= M:
            if lane == cutlass.Int32(0):
                it = cutlass.Int32(0)
                while it < iters:
                    out_sf[sm100_atom_word_index(m, kp_base + it, num_kp)] = cutlass.Int32(0)
                    it = it + cutlass.Int32(1)
        else:
            gu_row = cutlass.Int64(m) * gu_stride_i64
            out_row = cutlass.Int64(m) * inter_i64
            it = cutlass.Int32(0)
            while it < iters:
                kp = kp_base + it
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                g_lo, g_hi = unpack_u64_to_u32_pair(gu_i64[gu_row + col_i64])
                u_lo, u_hi = unpack_u64_to_u32_pair(gu_i64[gu_row + inter_i64 + col_i64])
                h_lo = silu2_mul_bf16x2(g_lo, u_lo)
                h_hi = silu2_mul_bf16x2(g_hi, u_hi)
                my_ax = abs_max_bf16x4_f32(h_lo, h_hi)
                amax = fmax_f32(reduce_max_8lanes(my_ax), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                out_i32[out_row + col_i64] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(h_lo, h_hi, qs))
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[sm100_atom_word_index(m, kp, num_kp)] = packed_w
                it = it + cutlass.Int32(1)
        w_u = w_u + n_warps_u


@cute.jit
def silu_chunk_mul_quantize_1x32_narrow_sm100(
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
    if pdl != cutlass.Int32(0):
        _silu_chunk_mul_quantize_1x32_narrow_kernel(
            gu_i64, out_i32, out_sf, M, inter, m_pad, use_ue8m0, iters, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _silu_chunk_mul_quantize_1x32_narrow_kernel(
            gu_i64, out_i32, out_sf, M, inter, m_pad, use_ue8m0, iters, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
