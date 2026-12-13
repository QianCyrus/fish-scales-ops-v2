"""SM120 (RTX 5090 / sm_120a) CuTe-DSL quantization and scale-repack kernels (Phase 2).

All kernels are AOT-compiled to .o/.cubin with --enable-tvm-ffi and
use_tvm_ffi_env_stream=True (caller's active/captured CUDA stream).
Zero runtime compilation; 0-ULP bit-exact with fish-scales-ops 0.3.0.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    gather_scale_word_16lanes,
    ldg128_nc,
    shfl_down_u32,
    stg64_u32,
)
from kernels.common.quant_math import (
    abs_max_bf16x4_f32,
    byte_perm,
    e8m0_from_amax,
    e8m0_from_amax_ue8m0,
    fabs_f32,
    float_as_u32,
    fmax_f32,
    fp8_from_float,
    mul_rn_f32,
    pack_4bytes_from_lanes,
    reduce_max_8lanes,
    reduce_max_32lanes,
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


# =============================================================================
# 9. quantize_1x32_grouped_gather (MoE masked + compact, hybrid pair/scatter)
# =============================================================================

@dsl_user_op
def _shfl_idx_i32_gg(val: cutlass.Int32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _ballot_sync_gg(pred: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(pred).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, $1, 0;\n"
        "  vote.sync.ballot.b32 $0, p, 0xffffffff;\n"
        "}",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _ctz_u32_gg(val: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Int32:
    """Index of lowest set bit in non-zero uint32 via brev + clz."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 r;\n"
        "  brev.b32 r, $1;\n"
        "  clz.b32 $0, r;\n"
        "}",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.jit
def _sf_idx_gg(
    slot: cutlass.Int32,
    m_cap: cutlass.Int32,
    m_cap_u: cutlass.Uint32,
    num_kp: cutlass.Int32,
    kp_val: cutlass.Int32,
) -> cutlass.Int64:
    slot_u = cutlass.Uint32(slot)
    sf_idx = cutlass.Int64(0)
    if slot_u < m_cap_u:
        sf_idx = cutlass.Int64(kp_val) * cutlass.Int64(m_cap) + cutlass.Int64(slot)
    else:
        g_u = slot_u // m_cap_u
        m_in = cutlass.Int32(slot_u - g_u * m_cap_u)
        sf_idx = (
            cutlass.Int64(cutlass.Int32(g_u) * num_kp + kp_val) * cutlass.Int64(m_cap)
            + cutlass.Int64(m_in)
        )
    return sf_idx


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
    # Early trigger right after the wait (bb8a72c / prototype pFM2). With D2' the MoE layer's grouped FC1 runs on
    # pdl == 2, and this trigger is what lets it run its routing scan / expert-weight prefetch while this kernel
    # finishes. (Without pdl == 2 this trigger made qwen3-30a3 ep2 layer M=1 3 % slower, so e763f94 had removed it.)
    # D2' invariant (T5, REVERT_NOTES.md): this kernel sits between the routing kernel and the grouped GEMMs, which
    # read masked_m / blk0 before their wait; it must release its dependents only after its own griddepcontrol.wait
    # (checked in SASS: no PREEXIT / EXIT before the wait).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = K >> cutlass.Int32(7)
    x_base = cutlass.Uint64(x_i64.iterator.toint())
    out_base = cutlass.Uint64(out_i32.iterator.toint())
    align_bad = (x_base & cutlass.Uint64(15)) | (out_base & cutlass.Uint64(7))
    vec16 = cutlass.Int32(0)
    if iters == cutlass.Int32(2):
        if align_bad == cutlass.Uint64(0):
            vec16 = cutlass.Int32(1)

    m_cap_u = cutlass.Uint32(m_cap)
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    if scatter_mode != cutlass.Int32(0):
        if vec16 != cutlass.Int32(0):
            kg_dim_u = cutlass.Uint32(num_kp >> cutlass.Int32(1))
            kg_mask = kg_dim_u - cutlass.Uint32(1)
            kg_pow2 = cutlass.Int32(0)
            if (kg_dim_u & kg_mask) == cutlass.Uint32(0):
                kg_pow2 = cutlass.Int32(1)
            kg_shift = _bfind_u32(kg_dim_u)
            total_u = cutlass.Uint32(num_tokens) * kg_dim_u
            while w_u < total_u:
                src_u, kg_u = _divmod_u32(w_u, kg_dim_u, kg_pow2, kg_shift, kg_mask)
                kg = cutlass.Int32(kg_u)
                src = cutlass.Int32(src_u)
                pair_base = src * topk
                kp_lane = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                col_elem = cutlass.Int64((kg << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))

                if topk <= cutlass.Int32(32):
                    # Coalesced warp load of all topk slots + ballot early-exit for padded/remote tokens
                    my_slot = cutlass.Int32(-1)
                    if lane < topk:
                        my_slot = slot_of_flat[pair_base + lane]
                    valid_pred = cutlass.Int32(0)
                    if my_slot >= cutlass.Int32(0):
                        valid_pred = cutlass.Int32(1)
                    sync_warp()
                    rem_mask = _ballot_sync_gg(valid_pred)
                    if rem_mask != cutlass.Uint32(0):
                        x_elem = cutlass.Int64(src) * cutlass.Int64(K) + col_elem
                        w0, w1, w2, w3 = ldg128_nc(x_base + cutlass.Uint64(x_elem << cutlass.Int64(1)))
                        my_ax = _abs_max_bf16x8_f32(w0, w1, w2, w3)
                        amax = fmax_f32(_reduce_max_4lanes(my_ax), cutlass.Float32(1e-10))
                        qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                        c0, c1 = _fp8x8_from_bf16x8_scaled(w0, w1, w2, w3, qs)
                        packed_w = gather_scale_word_16lanes(byte_v)
                        while rem_mask != cutlass.Uint32(0):
                            t_bit = _ctz_u32_gg(rem_mask)
                            rem_mask = rem_mask & (rem_mask - cutlass.Uint32(1))
                            slot = _shfl_idx_i32_gg(my_slot, t_bit)
                            dst_elem = cutlass.Int64(slot) * cutlass.Int64(K) + col_elem
                            stg64_u32(out_base + cutlass.Uint64(dst_elem), c0, c1)
                            if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                                out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp_lane)] = cutlass.Int32(packed_w)
                            sync_warp()
                else:
                    x_elem = cutlass.Int64(src) * cutlass.Int64(K) + col_elem
                    w0, w1, w2, w3 = ldg128_nc(x_base + cutlass.Uint64(x_elem << cutlass.Int64(1)))
                    my_ax = _abs_max_bf16x8_f32(w0, w1, w2, w3)
                    amax = fmax_f32(_reduce_max_4lanes(my_ax), cutlass.Float32(1e-10))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    c0, c1 = _fp8x8_from_bf16x8_scaled(w0, w1, w2, w3, qs)
                    packed_w = gather_scale_word_16lanes(byte_v)
                    t = cutlass.Int32(0)
                    while t < topk:
                        slot = slot_of_flat[pair_base + t]
                        if slot >= cutlass.Int32(0):
                            dst_elem = cutlass.Int64(slot) * cutlass.Int64(K) + col_elem
                            stg64_u32(out_base + cutlass.Uint64(dst_elem), c0, c1)
                            if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                                out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp_lane)] = cutlass.Int32(packed_w)
                            sync_warp()
                        t = t + cutlass.Int32(1)
                sync_warp()
                w_u = w_u + n_warps_u
        else:
            kp_dim_u = cutlass.Uint32(num_kp)
            total_u = cutlass.Uint32(num_tokens) * kp_dim_u
            k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
            while w_u < total_u:
                src_u = w_u // kp_dim_u
                kp = cutlass.Int32(w_u - src_u * kp_dim_u)
                src = cutlass.Int32(src_u)
                pair_base = src * topk
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)

                if topk <= cutlass.Int32(32):
                    my_slot = cutlass.Int32(-1)
                    if lane < topk:
                        my_slot = slot_of_flat[pair_base + lane]
                    valid_pred = cutlass.Int32(0)
                    if my_slot >= cutlass.Int32(0):
                        valid_pred = cutlass.Int32(1)
                    sync_warp()
                    rem_mask = _ballot_sync_gg(valid_pred)
                    if rem_mask != cutlass.Uint32(0):
                        src_idx = cutlass.Int64(src) * k_i64 + col_i64
                        lo32, hi32 = _ldg64_nc(x_base + cutlass.Uint64(src_idx << cutlass.Int64(3)))
                        my_ax = abs_max_bf16x4_f32(lo32, hi32)
                        amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                        qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                        fp_word = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                        packed_w = pack_4bytes_from_lanes(byte_v)
                        while rem_mask != cutlass.Uint32(0):
                            t_bit = _ctz_u32_gg(rem_mask)
                            rem_mask = rem_mask & (rem_mask - cutlass.Uint32(1))
                            slot = _shfl_idx_i32_gg(my_slot, t_bit)
                            out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = fp_word
                            if lane == cutlass.Int32(0):
                                out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp)] = packed_w
                            sync_warp()
                else:
                    src_idx = cutlass.Int64(src) * k_i64 + col_i64
                    lo32, hi32 = _ldg64_nc(x_base + cutlass.Uint64(src_idx << cutlass.Int64(3)))
                    my_ax = abs_max_bf16x4_f32(lo32, hi32)
                    amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    fp_word = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                    packed_w = pack_4bytes_from_lanes(byte_v)
                    t = cutlass.Int32(0)
                    while t < topk:
                        slot = slot_of_flat[pair_base + t]
                        if slot >= cutlass.Int32(0):
                            out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = fp_word
                            if lane == cutlass.Int32(0):
                                out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp)] = packed_w
                            sync_warp()
                        t = t + cutlass.Int32(1)
                sync_warp()
                w_u = w_u + n_warps_u
    else:
        topk_u = cutlass.Uint32(topk)
        topk_mask = topk_u - cutlass.Uint32(1)
        topk_pow2 = cutlass.Int32(0)
        if (topk_u & topk_mask) == cutlass.Uint32(0):
            topk_pow2 = cutlass.Int32(1)
        topk_shift = _bfind_u32(topk_u)

        if vec16 != cutlass.Int32(0):
            kg_dim_u = cutlass.Uint32(num_kp >> cutlass.Int32(1))
            kg_mask = kg_dim_u - cutlass.Uint32(1)
            kg_pow2 = cutlass.Int32(0)
            if (kg_dim_u & kg_mask) == cutlass.Uint32(0):
                kg_pow2 = cutlass.Int32(1)
            kg_shift = _bfind_u32(kg_dim_u)
            total_u = cutlass.Uint32(n_pairs) * kg_dim_u
            while w_u < total_u:
                pair_u, kg_u = _divmod_u32(w_u, kg_dim_u, kg_pow2, kg_shift, kg_mask)
                kg = cutlass.Int32(kg_u)
                slot = slot_of_flat[cutlass.Int32(pair_u)]
                if slot >= cutlass.Int32(0):
                    src = cutlass.Int32(0)
                    if topk_pow2 != cutlass.Int32(0):
                        src = cutlass.Int32(pair_u >> topk_shift)
                    else:
                        src = cutlass.Int32(pair_u // topk_u)
                    col_elem = cutlass.Int64((kg << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))
                    x_elem = cutlass.Int64(src) * cutlass.Int64(K) + col_elem
                    dst_elem = cutlass.Int64(slot) * cutlass.Int64(K) + col_elem
                    w0, w1, w2, w3 = ldg128_nc(x_base + cutlass.Uint64(x_elem << cutlass.Int64(1)))
                    my_ax = _abs_max_bf16x8_f32(w0, w1, w2, w3)
                    amax = fmax_f32(_reduce_max_4lanes(my_ax), cutlass.Float32(1e-10))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    c0, c1 = _fp8x8_from_bf16x8_scaled(w0, w1, w2, w3, qs)
                    stg64_u32(out_base + cutlass.Uint64(dst_elem), c0, c1)
                    packed_w = gather_scale_word_16lanes(byte_v)
                    if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                        kp_lane = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                        out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp_lane)] = cutlass.Int32(packed_w)
                sync_warp()
                w_u = w_u + n_warps_u
        else:
            kp_dim_u = cutlass.Uint32(num_kp)
            total_u = cutlass.Uint32(n_pairs) * kp_dim_u
            k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
            while w_u < total_u:
                pair_u = w_u // kp_dim_u
                kp = cutlass.Int32(w_u - pair_u * kp_dim_u)
                slot = slot_of_flat[cutlass.Int32(pair_u)]
                if slot >= cutlass.Int32(0):
                    src = cutlass.Int32(0)
                    if topk_pow2 != cutlass.Int32(0):
                        src = cutlass.Int32(pair_u >> topk_shift)
                    else:
                        src = cutlass.Int32(pair_u // topk_u)
                    col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                    src_idx = cutlass.Int64(src) * k_i64 + col_i64
                    lo32, hi32 = _ldg64_nc(x_base + cutlass.Uint64(src_idx << cutlass.Int64(3)))
                    my_ax = abs_max_bf16x4_f32(lo32, hi32)
                    amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    fp_word = _fp8x4_from_bf16x4_scaled(lo32, hi32, qs)
                    out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = cutlass.Int32(fp_word)
                    packed_w = pack_4bytes_from_lanes(byte_v)
                    if lane == cutlass.Int32(0):
                        out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp)] = packed_w
                sync_warp()
                w_u = w_u + n_warps_u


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
    if pdl != cutlass.Int32(0):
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
    else:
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
            use_pdl=False,
        )


# =============================================================================
# 10. silu_chunk_mul_quantize_1x32_grouped (MoE masked + compact, pairwise=0/1)
# =============================================================================

@cute.jit
def _e8m0_silu_grouped(ax: cutlass.Float32, use_ue8m0: cutlass.Int32):
    """Derive (quant_scale, e8m0_byte) for grouped SwiGLU quant.

    use_ue8m0 == 2: subnormal-safe no-floor UE8M0 (SM120 MXFP4A8 MoE unfused path)
    use_ue8m0 == 1: frozen 0.3.0 Activation Contract v1 UE8M0 (1e-10 floor)
    use_ue8m0 == 0: fp32 reciprocal scale (1e-10 floor)
    """
    qs = cutlass.Float32(0.0)
    byte_v = cutlass.Uint32(0)
    if use_ue8m0 == cutlass.Int32(2):
        qs, byte_v, _ = e8m0_from_amax_ue8m0(ax, allow_min_scale=True)
    else:
        amax = fmax_f32(ax, cutlass.Float32(1e-10))
        qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
    return qs, byte_v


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
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    # D2' (T5, REVERT_NOTES.md): in fso's MoE layer this kernel sits between the routing kernel and the grouped
    # GEMMs, which read masked_m / blk0 before their wait. It must keep releasing its dependents only after its own
    # griddepcontrol.wait (checked in SASS: no PREEXIT / EXIT before the wait).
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

    m_cap_u = cutlass.Uint32(m_cap)
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    if vec16 != cutlass.Int32(0):
        kg_dim_u = cutlass.Uint32(num_kp >> cutlass.Int32(1))
        kg_mask = kg_dim_u - cutlass.Uint32(1)
        kg_pow2 = cutlass.Int32(0)
        if (kg_dim_u & kg_mask) == cutlass.Uint32(0):
            kg_pow2 = cutlass.Int32(1)
        kg_shift = _bfind_u32(kg_dim_u)
        total_u = cutlass.Uint32(n_pairs) * kg_dim_u
        if pairwise != cutlass.Int32(0):
            while w_u < total_u:
                pair_u, kg_u = _divmod_u32(w_u, kg_dim_u, kg_pow2, kg_shift, kg_mask)
                kg = cutlass.Int32(kg_u)
                slot = slot_of_flat[cutlass.Int32(pair_u)]
                if slot >= cutlass.Int32(0):
                    col_elem = cutlass.Int64((kg << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))
                    row_inter = cutlass.Int64(slot) * cutlass.Int64(inter)
                    p_addr = gu_base + cutlass.Uint64((row_inter + col_elem) << cutlass.Int64(2))
                    a0, a1, a2, a3 = ldg128_nc(p_addr)
                    b0, b1, b2, b3 = ldg128_nc(p_addr + cutlass.Uint64(16))
                    h01 = silu2_mul_bf16x2(
                        byte_perm(a0, a1, cutlass.Uint32(0x5410)),
                        byte_perm(a0, a1, cutlass.Uint32(0x7632)),
                    )
                    h23 = silu2_mul_bf16x2(
                        byte_perm(a2, a3, cutlass.Uint32(0x5410)),
                        byte_perm(a2, a3, cutlass.Uint32(0x7632)),
                    )
                    h45 = silu2_mul_bf16x2(
                        byte_perm(b0, b1, cutlass.Uint32(0x5410)),
                        byte_perm(b0, b1, cutlass.Uint32(0x7632)),
                    )
                    h67 = silu2_mul_bf16x2(
                        byte_perm(b2, b3, cutlass.Uint32(0x5410)),
                        byte_perm(b2, b3, cutlass.Uint32(0x7632)),
                    )
                    my_ax = _abs_max_bf16x8_f32(h01, h23, h45, h67)
                    qs, byte_v = _e8m0_silu_grouped(_reduce_max_4lanes(my_ax), use_ue8m0)
                    c0, c1 = _fp8x8_from_bf16x8_scaled(h01, h23, h45, h67, qs)
                    stg64_u32(out_base + cutlass.Uint64(row_inter + col_elem), c0, c1)
                    packed_w = gather_scale_word_16lanes(byte_v)
                    if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                        g_u = cutlass.Uint32(slot) // m_cap_u
                        m_in = cutlass.Int32(cutlass.Uint32(slot) - g_u * m_cap_u)
                        kp_lane = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                        sf_idx = (
                            cutlass.Int64(cutlass.Int32(g_u) * num_kp + kp_lane) * cutlass.Int64(m_cap)
                            + cutlass.Int64(m_in)
                        )
                        out_sf[sf_idx] = cutlass.Int32(packed_w)
                sync_warp()
                w_u = w_u + n_warps_u
        else:
            while w_u < total_u:
                pair_u, kg_u = _divmod_u32(w_u, kg_dim_u, kg_pow2, kg_shift, kg_mask)
                kg = cutlass.Int32(kg_u)
                slot = slot_of_flat[cutlass.Int32(pair_u)]
                if slot >= cutlass.Int32(0):
                    col_elem = cutlass.Int64((kg << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))
                    row_inter = cutlass.Int64(slot) * cutlass.Int64(inter)
                    g_addr = gu_base + cutlass.Uint64(((row_inter << cutlass.Int64(1)) + col_elem) << cutlass.Int64(1))
                    u_addr = g_addr + cutlass.Uint64(cutlass.Int64(inter) << cutlass.Int64(1))
                    g0, g1, g2, g3 = ldg128_nc(g_addr)
                    u0, u1, u2, u3 = ldg128_nc(u_addr)
                    h01 = silu2_mul_bf16x2(g0, u0)
                    h23 = silu2_mul_bf16x2(g1, u1)
                    h45 = silu2_mul_bf16x2(g2, u2)
                    h67 = silu2_mul_bf16x2(g3, u3)
                    my_ax = _abs_max_bf16x8_f32(h01, h23, h45, h67)
                    qs, byte_v = _e8m0_silu_grouped(_reduce_max_4lanes(my_ax), use_ue8m0)
                    c0, c1 = _fp8x8_from_bf16x8_scaled(h01, h23, h45, h67, qs)
                    stg64_u32(out_base + cutlass.Uint64(row_inter + col_elem), c0, c1)
                    packed_w = gather_scale_word_16lanes(byte_v)
                    if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                        g_u = cutlass.Uint32(slot) // m_cap_u
                        m_in = cutlass.Int32(cutlass.Uint32(slot) - g_u * m_cap_u)
                        kp_lane = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                        sf_idx = (
                            cutlass.Int64(cutlass.Int32(g_u) * num_kp + kp_lane) * cutlass.Int64(m_cap)
                            + cutlass.Int64(m_in)
                        )
                        out_sf[sf_idx] = cutlass.Int32(packed_w)
                sync_warp()
                w_u = w_u + n_warps_u
    else:
        kp_dim_u = cutlass.Uint32(num_kp)
        total_u = cutlass.Uint32(n_pairs) * kp_dim_u
        inter_i64 = cutlass.Int64(inter >> cutlass.Int32(2))
        while w_u < total_u:
            pair_u = w_u // kp_dim_u
            kp = cutlass.Int32(w_u - pair_u * kp_dim_u)
            slot = slot_of_flat[cutlass.Int32(pair_u)]
            if slot >= cutlass.Int32(0):
                out_row = cutlass.Int64(slot) * inter_i64
                gu_row = out_row << cutlass.Int64(1)
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)

                g_lo = cutlass.Uint32(0)
                g_hi = cutlass.Uint32(0)
                u_lo = cutlass.Uint32(0)
                u_hi = cutlass.Uint32(0)
                if pairwise != cutlass.Int32(0):
                    p_idx = gu_row + (col_i64 << cutlass.Int64(1))
                    wx, wy, wz, ww = ldg128_nc(gu_base + cutlass.Uint64(p_idx << cutlass.Int64(3)))
                    g_lo = byte_perm(wx, wy, cutlass.Uint32(0x5410))
                    u_lo = byte_perm(wx, wy, cutlass.Uint32(0x7632))
                    g_hi = byte_perm(wz, ww, cutlass.Uint32(0x5410))
                    u_hi = byte_perm(wz, ww, cutlass.Uint32(0x7632))
                else:
                    g_lo, g_hi = _ldg64_nc(gu_base + cutlass.Uint64((gu_row + col_i64) << cutlass.Int64(3)))
                    u_lo, u_hi = _ldg64_nc(
                        gu_base + cutlass.Uint64((gu_row + inter_i64 + col_i64) << cutlass.Int64(3))
                    )

                h01 = silu2_mul_bf16x2(g_lo, u_lo)
                h23 = silu2_mul_bf16x2(g_hi, u_hi)
                my_ax = abs_max_bf16x4_f32(h01, h23)
                qs, byte_v = _e8m0_silu_grouped(reduce_max_8lanes(my_ax), use_ue8m0)
                fp_word = _fp8x4_from_bf16x4_scaled(h01, h23, qs)
                out_i32[out_row + col_i64] = cutlass.Int32(fp_word)
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    g_u = cutlass.Uint32(slot) // m_cap_u
                    m_in = cutlass.Int32(cutlass.Uint32(slot) - g_u * m_cap_u)
                    sf_idx = (
                        cutlass.Int64(cutlass.Int32(g_u) * num_kp + kp) * cutlass.Int64(m_cap)
                        + cutlass.Int64(m_in)
                    )
                    out_sf[sf_idx] = packed_w
            sync_warp()
            w_u = w_u + n_warps_u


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
    if pdl != cutlass.Int32(0):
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
    else:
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
            use_pdl=False,
        )
