"""SM120 PTX helpers and dense 1x32 MXFP8 / SwiGLU quantizers."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import (
    gather_scale_word_16lanes,
    ldg128_nc,
    stg64_u32,
)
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
)
from kernels.common.sync import pdl_prologue_gated, sync_warp

_THREADS = 256
_WARPS = _THREADS // 32


# =============================================================================
# Local SM120 PTX / warp helpers (0-ULP bit-exact)
# =============================================================================

@dsl_user_op
def _ldg64_nc(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """64-bit cached non-coherent global load (ld.global.nc.v2.u32) -> (lo32, hi32)."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )



@dsl_user_op
def _abs_max_bf16x8_f32(
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """Exact max(|x0|..|x7|) on 4 packed bf16x2 words via sign-mask LOP3 + max.bf16x2 + prmt."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 a0, a1, a2, a3, m0, m1, mx, u0, u1, z;\n"
        "  .reg .f32 f0, f1;\n"
        "  and.b32 a0, $1, 0x7fff7fff;\n"
        "  and.b32 a1, $2, 0x7fff7fff;\n"
        "  and.b32 a2, $3, 0x7fff7fff;\n"
        "  and.b32 a3, $4, 0x7fff7fff;\n"
        "  max.bf16x2 m0, a0, a1;\n"
        "  max.bf16x2 m1, a2, a3;\n"
        "  max.bf16x2 mx, m0, m1;\n"
        "  mov.b32 z, 0;\n"
        "  prmt.b32 u0, mx, z, 0x1044;\n"
        "  prmt.b32 u1, mx, z, 0x3244;\n"
        "  mov.b32 f0, u0;\n"
        "  mov.b32 f1, u1;\n"
        "  max.f32 $0, f0, f1;\n"
        "}",
        "=f,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _fp8x4_from_bf16x4_scaled(
    lo32: cutlass.Uint32,
    hi32: cutlass.Uint32,
    qs: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Bit-exact unpack 4 bf16 -> fp32, scale via Blackwell mul.rn.f32x2, pack to e4m3x4."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(lo32).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(hi32).ir_value(loc=loc, ip=ip),
            cutlass.Float32(qs).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 z, u0, u1, u2, u3;\n"
        "  .reg .b64 p01, p23, pqs, r01, r23;\n"
        "  .reg .f32 s0, s1, s2, s3;\n"
        "  .reg .b16 lo, hi;\n"
        "  mov.b32 z, 0;\n"
        "  prmt.b32 u0, $1, z, 0x1044;\n"
        "  prmt.b32 u1, $1, z, 0x3244;\n"
        "  prmt.b32 u2, $2, z, 0x1044;\n"
        "  prmt.b32 u3, $2, z, 0x3244;\n"
        "  mov.b64 p01, {u0, u1};\n"
        "  mov.b64 p23, {u2, u3};\n"
        "  mov.b64 pqs, {$3, $3};\n"
        "  mul.rn.f32x2 r01, p01, pqs;\n"
        "  mul.rn.f32x2 r23, p23, pqs;\n"
        "  mov.b64 {s0, s1}, r01;\n"
        "  mov.b64 {s2, s3}, r23;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, s1, s0;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, s3, s2;\n"
        "  mov.b32 $0, {lo, hi};\n"
        "}",
        "=r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _fp8x8_from_bf16x8_scaled(
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    qs: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Bit-exact unpack 8 bf16 -> fp32, scale via Blackwell mul.rn.f32x2, pack to (c0, c1) e4m3x8."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
            cutlass.Float32(qs).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 z, u0, u1, u2, u3;\n"
        "  .reg .b64 p01, p23, pqs, r01, r23;\n"
        "  .reg .f32 s0, s1, s2, s3;\n"
        "  .reg .b16 lo, hi;\n"
        "  mov.b32 z, 0;\n"
        "  mov.b64 pqs, {$6, $6};\n"
        "  prmt.b32 u0, $2, z, 0x1044;\n"
        "  prmt.b32 u1, $2, z, 0x3244;\n"
        "  prmt.b32 u2, $3, z, 0x1044;\n"
        "  prmt.b32 u3, $3, z, 0x3244;\n"
        "  mov.b64 p01, {u0, u1};\n"
        "  mov.b64 p23, {u2, u3};\n"
        "  mul.rn.f32x2 r01, p01, pqs;\n"
        "  mul.rn.f32x2 r23, p23, pqs;\n"
        "  mov.b64 {s0, s1}, r01;\n"
        "  mov.b64 {s2, s3}, r23;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, s1, s0;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, s3, s2;\n"
        "  mov.b32 $0, {lo, hi};\n"
        "  prmt.b32 u0, $4, z, 0x1044;\n"
        "  prmt.b32 u1, $4, z, 0x3244;\n"
        "  prmt.b32 u2, $5, z, 0x1044;\n"
        "  prmt.b32 u3, $5, z, 0x3244;\n"
        "  mov.b64 p01, {u0, u1};\n"
        "  mov.b64 p23, {u2, u3};\n"
        "  mul.rn.f32x2 r01, p01, pqs;\n"
        "  mul.rn.f32x2 r23, p23, pqs;\n"
        "  mov.b64 {s0, s1}, r01;\n"
        "  mov.b64 {s2, s3}, r23;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, s1, s0;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, s3, s2;\n"
        "  mov.b32 $1, {lo, hi};\n"
        "}",
        "=r,=r,r,r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bfind_u32(val: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Index of highest set bit (bfind.u32): equals log2(val) for powers of 2."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
        "bfind.u32 $0, $1;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@cute.jit
def _divmod_u32(
    num: cutlass.Uint32,
    den: cutlass.Uint32,
    is_pow2: cutlass.Int32,
    shift: cutlass.Uint32,
    mask: cutlass.Uint32,
):
    """Exact unsigned (num // den, num % den) with 2-cycle shift/mask fast path for power-of-2 den."""
    q = cutlass.Uint32(0)
    r = cutlass.Uint32(0)
    if is_pow2 != cutlass.Int32(0):
        q = num >> shift
        r = num & mask
    else:
        q = num // den
        r = num - q * den
    return q, r


@cute.jit
def _reduce_max_4lanes(val: cutlass.Float32) -> cutlass.Float32:
    """4-lane sub-warp exact max reduction (offsets 2, 1 stay inside each 4-lane group)."""
    v = fmax_f32(val, shfl_bfly_f32(val, cutlass.Int32(2)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(1)))
    return v


@cute.jit
def _reduce_max_16lanes(val: cutlass.Float32) -> cutlass.Float32:
    """16-lane half-warp exact max reduction (offsets 8, 4, 2, 1 stay inside [0..15] and [16..31])."""
    v = fmax_f32(val, shfl_bfly_f32(val, cutlass.Int32(8)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(4)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(2)))
    v = fmax_f32(v, shfl_bfly_f32(v, cutlass.Int32(1)))
    return v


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
    # Match 0.3.0 Weight-Handle Rule (CHANGELOG.md): standalone SM120 quantizers
    # wait for predecessors but do NOT early-release dependents before weight/scale writes finish.
    # May produce weights: must stay release 0 (never trigger early) -- T5 invariant, dense_smallm reads
    # W / SW before its wait.
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    x_base = cutlass.Uint64(x_u16.iterator.toint())
    out_base = cutlass.Uint64(out_u8.iterator.toint())
    align_bad = (x_base & cutlass.Uint64(15)) | (out_base & cutlass.Uint64(7))
    vec16 = cutlass.Int32(0)
    if (K & cutlass.Int32(255)) == cutlass.Int32(0):
        if align_bad == cutlass.Uint64(0):
            vec16 = cutlass.Int32(1)

    m_pad_u = cutlass.Uint32(m_pad)
    m_pad_mask = m_pad_u - cutlass.Uint32(1)
    m_pad_pow2 = cutlass.Int32(0)
    if (m_pad_u & m_pad_mask) == cutlass.Uint32(0):
        m_pad_pow2 = cutlass.Int32(1)
    m_pad_shift = _bfind_u32(m_pad_u)
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    if vec16 != cutlass.Int32(0):
        total_u = m_pad_u * cutlass.Uint32(K >> cutlass.Int32(8))
        while w_u < total_u:
            kg_u, m_u = _divmod_u32(w_u, m_pad_u, m_pad_pow2, m_pad_shift, m_pad_mask)
            m = cutlass.Int32(m_u)
            kg = cutlass.Int32(kg_u)
            if m >= M:
                if (lane & cutlass.Int32(3)) == cutlass.Int32(0):
                    kb = (kg << cutlass.Int32(3)) + (lane >> cutlass.Int32(2))
                    out_sf[cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = cutlass.Float32(0.0)
            else:
                elem = cutlass.Int64(m) * cutlass.Int64(K) + cutlass.Int64((kg << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))
                w0, w1, w2, w3 = ldg128_nc(x_base + cutlass.Uint64(elem << cutlass.Int64(1)))
                my_ax = _abs_max_bf16x8_f32(w0, w1, w2, w3)
                amax = fmax_f32(_reduce_max_4lanes(my_ax), cutlass.Float32(1e-10))
                qs, _, ds = e8m0_from_amax(amax, use_ue8m0)
                c0, c1 = _fp8x8_from_bf16x8_scaled(w0, w1, w2, w3, qs)
                stg64_u32(out_base + cutlass.Uint64(elem), c0, c1)
                if (lane & cutlass.Int32(3)) == cutlass.Int32(0):
                    kb = (kg << cutlass.Int32(3)) + (lane >> cutlass.Int32(2))
                    out_sf[cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = ds
            sync_warp()
            w_u = w_u + n_warps_u
    else:
        total_u = m_pad_u * cutlass.Uint32(K >> cutlass.Int32(5))
        while w_u < total_u:
            kb_u = w_u // m_pad_u
            m = cutlass.Int32(w_u - kb_u * m_pad_u)
            kb = cutlass.Int32(kb_u)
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
            sync_warp()
            w_u = w_u + n_warps_u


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
# 2. quantize_1x32_packed (int32 M-fastest scales, K % 128 == 0, LDG.128/STG.64)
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
    # Match 0.3.0 Weight-Handle Rule: do NOT early-release dependents (safe for prepare_weight & raw quant->gemm).
    # May produce weights: must stay release 0 (never trigger early) -- T5 invariant, dense_smallm reads
    # W / SW before its wait.
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    num_kp = K >> cutlass.Int32(7)
    x_base = cutlass.Uint64(x_i64.iterator.toint())
    out_base = cutlass.Uint64(out_i32.iterator.toint())
    align_bad = (x_base & cutlass.Uint64(15)) | (out_base & cutlass.Uint64(7))
    vec16 = cutlass.Int32(0)
    if iters == cutlass.Int32(2):
        if align_bad == cutlass.Uint64(0):
            vec16 = cutlass.Int32(1)

    # Adaptive warp assignment: M-fastest pow2 shift/mask for small L2-resident tensors,
    # K-fastest contiguous row streaming for large DRAM-streaming tensors.
    m_pad_u = cutlass.Uint32(m_pad)
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    if vec16 != cutlass.Int32(0):
        k_groups_u = cutlass.Uint32(num_kp >> cutlass.Int32(1))
        total_u = m_pad_u * k_groups_u
        use_m_fast = cutlass.Int32(0)
        if total_u <= cutlass.Uint32(4096):
            if (m_pad_u & (m_pad_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
                use_m_fast = cutlass.Int32(1)
        den_u = k_groups_u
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
            kg_u = r_u
            if use_m_fast != cutlass.Int32(0):
                m_u = r_u
                kg_u = q_u
            m = cutlass.Int32(m_u)
            kg = cutlass.Int32(kg_u)
            if m >= M:
                if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                    kp = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                    out_sf[cutlass.Int64(kp) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = cutlass.Int32(0)
            else:
                elem = cutlass.Int64(m) * cutlass.Int64(K) + cutlass.Int64((kg << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))
                w0, w1, w2, w3 = ldg128_nc(x_base + cutlass.Uint64(elem << cutlass.Int64(1)))
                my_ax = _abs_max_bf16x8_f32(w0, w1, w2, w3)
                amax = fmax_f32(_reduce_max_4lanes(my_ax), cutlass.Float32(1e-10))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                c0, c1 = _fp8x8_from_bf16x8_scaled(w0, w1, w2, w3, qs)
                stg64_u32(out_base + cutlass.Uint64(elem), c0, c1)
                packed_w = gather_scale_word_16lanes(byte_v)
                if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                    kp = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                    out_sf[cutlass.Int64(kp) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = cutlass.Int32(packed_w)
            w_u = w_u + n_warps_u
    else:
        # Flat 1-kp-per-iter fallback (handles odd K/128 and unaligned pointers without nested unroll)
        num_kp_u = cutlass.Uint32(num_kp)
        total_u = m_pad_u * num_kp_u
        k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
        while w_u < total_u:
            m_u = w_u // num_kp_u
            kp = cutlass.Int32(w_u - m_u * num_kp_u)
            m = cutlass.Int32(m_u)
            sf_idx = cutlass.Int64(kp) * cutlass.Int64(m_pad) + cutlass.Int64(m)
            if m >= M:
                if lane == cutlass.Int32(0):
                    out_sf[sf_idx] = cutlass.Int32(0)
            else:
                idx = cutlass.Int64(m) * k_i64 + cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                lo32, hi32 = _ldg64_nc(x_base + cutlass.Uint64(idx << cutlass.Int64(3)))
                my_ax = abs_max_bf16x4_f32(lo32, hi32)
                amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                fp_word = _fp8x4_from_bf16x4_scaled(lo32, hi32, qs)
                out_i32[idx] = cutlass.Int32(fp_word)
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[sf_idx] = packed_w
            sync_warp()
            w_u = w_u + n_warps_u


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
    if pdl != cutlass.Int32(0):
        _quantize_1x32_packed_kernel(x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, iters, pdl).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_packed_kernel(x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, iters, pdl).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 3. silu_chunk_mul_quantize_1x32 (dense SwiGLU + MXFP8 1x32 packed, LDG.128/STG.64)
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
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = inter >> cutlass.Int32(7)
    gu_base = cutlass.Uint64(gu_i64.iterator.toint())
    out_base = cutlass.Uint64(out_i32.iterator.toint())
    align_bad = (gu_base & cutlass.Uint64(15)) | (out_base & cutlass.Uint64(7))
    vec16 = cutlass.Int32(0)
    if iters == cutlass.Int32(2):
        if align_bad == cutlass.Uint64(0):
            vec16 = cutlass.Int32(1)

    # K-fastest warp assignment: 8 consecutive warps stream contiguous gate/up/fp8 along K.
    m_pad_u = cutlass.Uint32(m_pad)
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    if vec16 != cutlass.Int32(0):
        k_groups_u = cutlass.Uint32(num_kp >> cutlass.Int32(1))
        total_u = m_pad_u * k_groups_u
        use_m_fast = cutlass.Int32(0)
        if total_u <= cutlass.Uint32(4096):
            if (m_pad_u & (m_pad_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
                use_m_fast = cutlass.Int32(1)
        den_u = k_groups_u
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
            kg_u = r_u
            if use_m_fast != cutlass.Int32(0):
                m_u = r_u
                kg_u = q_u
            m = cutlass.Int32(m_u)
            kg = cutlass.Int32(kg_u)
            if m >= M:
                if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                    kp = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                    out_sf[cutlass.Int64(kp) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = cutlass.Int32(0)
            else:
                col_elem = cutlass.Int64((kg << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))
                row_inter = cutlass.Int64(m) * cutlass.Int64(inter)
                gate_addr = gu_base + cutlass.Uint64(((row_inter << cutlass.Int64(1)) + col_elem) << cutlass.Int64(1))
                up_addr = gate_addr + cutlass.Uint64(cutlass.Int64(inter) << cutlass.Int64(1))
                g0, g1, g2, g3 = ldg128_nc(gate_addr)
                u0, u1, u2, u3 = ldg128_nc(up_addr)
                h01 = silu2_mul_bf16x2(g0, u0)
                h23 = silu2_mul_bf16x2(g1, u1)
                h45 = silu2_mul_bf16x2(g2, u2)
                h67 = silu2_mul_bf16x2(g3, u3)
                my_ax = _abs_max_bf16x8_f32(h01, h23, h45, h67)
                amax = fmax_f32(_reduce_max_4lanes(my_ax), cutlass.Float32(1e-10))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                c0, c1 = _fp8x8_from_bf16x8_scaled(h01, h23, h45, h67, qs)
                stg64_u32(out_base + cutlass.Uint64(row_inter + col_elem), c0, c1)
                packed_w = gather_scale_word_16lanes(byte_v)
                if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                    kp = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                    out_sf[cutlass.Int64(kp) * cutlass.Int64(m_pad) + cutlass.Int64(m)] = cutlass.Int32(packed_w)
            w_u = w_u + n_warps_u
    else:
        num_kp_u = cutlass.Uint32(num_kp)
        total_u = m_pad_u * num_kp_u
        inter_i64 = cutlass.Int64(inter >> cutlass.Int32(2))
        while w_u < total_u:
            m_u = w_u // num_kp_u
            kp = cutlass.Int32(w_u - m_u * num_kp_u)
            m = cutlass.Int32(m_u)
            sf_idx = cutlass.Int64(kp) * cutlass.Int64(m_pad) + cutlass.Int64(m)
            if m >= M:
                if lane == cutlass.Int32(0):
                    out_sf[sf_idx] = cutlass.Int32(0)
            else:
                out_row = cutlass.Int64(m) * inter_i64
                gu_row = out_row << cutlass.Int64(1)
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                g_lo, g_hi = _ldg64_nc(gu_base + cutlass.Uint64((gu_row + col_i64) << cutlass.Int64(3)))
                u_lo, u_hi = _ldg64_nc(gu_base + cutlass.Uint64((gu_row + inter_i64 + col_i64) << cutlass.Int64(3)))
                h01 = silu2_mul_bf16x2(g_lo, u_lo)
                h23 = silu2_mul_bf16x2(g_hi, u_hi)
                my_ax = abs_max_bf16x4_f32(h01, h23)
                amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                fp_word = _fp8x4_from_bf16x4_scaled(h01, h23, qs)
                out_i32[out_row + col_i64] = cutlass.Int32(fp_word)
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[sf_idx] = packed_w
            sync_warp()
            w_u = w_u + n_warps_u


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
    if pdl != cutlass.Int32(0):
        _silu_chunk_mul_quantize_1x32_kernel(
            gu_i64, out_i32, out_sf, M, inter, m_pad, use_ue8m0, iters, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _silu_chunk_mul_quantize_1x32_kernel(
            gu_i64, out_i32, out_sf, M, inter, m_pad, use_ue8m0, iters, pdl
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
