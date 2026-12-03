"""SM100/SM103 (B200 / B300) CuTe-DSL quantization and scale-repack kernels (Stage B1).

All kernels are AOT-compiled to .o/.cubin with --enable-tvm-ffi and
use_tvm_ffi_env_stream=True (caller's active/captured CUDA stream).
Zero runtime compilation; bit-exact with fish-scales-ops 0.3.0:
  - SM100 1-D Sm1xxBlockScaledConfig<32> atom scale layout:
        sf_word_index(m, kp, num_kp) =
            ((m >> 7) * num_kp + kp) * 128 + (m & 31) * 4 + ((m & 127) >> 5)
    byte-identical to cuBLAS scaled_mm SWIZZLE_32_4_4.
  - Wide 16-byte vectorized LDG.128 / STG.128 kernels for dense 1x32 MXFP8 &
    SwiGLU+MXFP8 (8 threads per 128-K atom word, single width-8 warp shuffle,
    wide PDL wait -> thread 0 launch_dependents) targeting peak B300 HBM3e MBU.
  - Narrow 8-byte aligned fallbacks for 8B-aligned views (test_misaligned_x.py).
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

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
# Local SM100 PTX helpers: 128-bit LDG/STG, width-8 shuffles, SM100 atom index
# =============================================================================

@dsl_user_op
def _ldg_v4_u32(ptr: cute.Pointer, *, loc=None, ip=None):
    """Single 128-bit global load (LDG.E.128) returning (w0, w1, w2, w3) as Uint32."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [addr],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    w0 = llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)
    w1 = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    w2 = llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)
    w3 = llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)
    return cutlass.Uint32(w0), cutlass.Uint32(w1), cutlass.Uint32(w2), cutlass.Uint32(w3)


@dsl_user_op
def _stg_v4_u32(
    ptr: cute.Pointer,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Single 128-bit global store (STG.E.128) of 4 Uint32 words."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [
            addr,
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _shfl_bfly_f32_w8(
    val: cutlass.Float32,
    offset: cutlass.Int32,
    mask: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """Width-8 sub-warp butterfly shuffle for float32 (segMask=24, maxLane=31 -> 0x181f)."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(mask).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.bfly.b32 $0, $1, $2, 0x181f, $3;",
        "=f,f,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _shfl_idx_u32_w8(
    val: cutlass.Uint32,
    src_lane: cutlass.Int32,
    mask: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Width-8 sub-warp indexed shuffle for uint32 (segMask=24, maxLane=31 -> 0x181f)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(mask).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 0x181f, $3;",
        "=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@cute.jit
def sm100_atom_word_index(m: cutlass.Int32, kp: cutlass.Int32, num_kp: cutlass.Int32) -> cutlass.Int64:
    """1-D int32 word offset in CUTLASS Sm1xxBlockScaledConfig<32> atom layout."""
    r = m & cutlass.Int32(127)
    blk = cutlass.Int64(m >> cutlass.Int32(7)) * cutlass.Int64(num_kp) + cutlass.Int64(kp)
    return blk * cutlass.Int64(128) + cutlass.Int64(((r & cutlass.Int32(31)) << cutlass.Int32(2)) + (r >> cutlass.Int32(5)))


@dsl_user_op
def _fast_ue8m0_from_bf16_amax(amax: cutlass.Float32, *, loc=None, ip=None):
    """Provably bit-exact zero-division UE8M0 for BF16 amax >= 1e-10 (0/65280 diffs vs div.rn.f32).

    448.0 = 1.75 * 2^8 (mantissa 0x600000). For every finite BF16 amax >= 1e-10:
      b_ue = min((exp - 8) + (mant > 0x600000), 254), with exp==255 -> 254 (+Inf).
    Returns (quant_scale: Float32, e8m0_byte: Uint32).
    """
    ret_ty = llvm.StructType.get_literal([T.f32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [cutlass.Float32(amax).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 bits, exp_f, mant, inc, b_ue, inv_e, q_u;\n"
        "  .reg .pred p_gt, p_inf, p0, p254;\n"
        "  mov.b32 bits, $2;\n"
        "  shr.u32 exp_f, bits, 23;\n"
        "  and.b32 exp_f, exp_f, 255;\n"
        "  and.b32 mant, bits, 0x7fffff;\n"
        "  setp.gt.u32 p_gt, mant, 0x600000;\n"
        "  selp.u32 inc, 1, 0, p_gt;\n"
        "  sub.u32 b_ue, exp_f, 8;\n"
        "  add.u32 b_ue, b_ue, inc;\n"
        "  min.u32 b_ue, b_ue, 254;\n"
        "  setp.eq.u32 p_inf, exp_f, 255;\n"
        "  selp.u32 $1, 254, b_ue, p_inf;\n"
        "  sub.u32 inv_e, 254, $1;\n"
        "  shl.b32 q_u, inv_e, 23;\n"
        "  setp.eq.u32 p0, $1, 0;\n"
        "  setp.eq.u32 p254, $1, 254;\n"
        "  selp.u32 q_u, 0x3f800000, q_u, p0;\n"
        "  selp.u32 q_u, 0x00400000, q_u, p254;\n"
        "  mov.b32 $0, q_u;\n"
        "}",
        "=f,=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    qs = llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)
    bv = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    return cutlass.Float32(qs), cutlass.Uint32(bv)


@cute.jit
def _quantize16_fast_ue8m0(
    f0: cutlass.Float32, f1: cutlass.Float32, f2: cutlass.Float32, f3: cutlass.Float32,
    f4: cutlass.Float32, f5: cutlass.Float32, f6: cutlass.Float32, f7: cutlass.Float32,
    f8: cutlass.Float32, f9: cutlass.Float32, f10: cutlass.Float32, f11: cutlass.Float32,
    f12: cutlass.Float32, f13: cutlass.Float32, f14: cutlass.Float32, f15: cutlass.Float32,
    group_mask: cutlass.Uint32,
):
    """Quantize 16 FP32 values (half of a 1x32 MXFP8 block) with bit-exact zero-div UE8M0."""
    a0 = fmax_f32(fmax_f32(fabs_f32(f0), fabs_f32(f1)), fmax_f32(fabs_f32(f2), fabs_f32(f3)))
    a1 = fmax_f32(fmax_f32(fabs_f32(f4), fabs_f32(f5)), fmax_f32(fabs_f32(f6), fabs_f32(f7)))
    a2 = fmax_f32(fmax_f32(fabs_f32(f8), fabs_f32(f9)), fmax_f32(fabs_f32(f10), fabs_f32(f11)))
    a3 = fmax_f32(fmax_f32(fabs_f32(f12), fabs_f32(f13)), fmax_f32(fabs_f32(f14), fabs_f32(f15)))
    ax = fmax_f32(fmax_f32(a0, a1), fmax_f32(a2, a3))
    ax = fmax_f32(ax, _shfl_bfly_f32_w8(ax, cutlass.Int32(1), group_mask))
    ax = fmax_f32(ax, cutlass.Float32(1e-10))

    qs, b0 = _fast_ue8m0_from_bf16_amax(ax)
    o0 = fp8x4_from_floats(mul_rn_f32(f0, qs), mul_rn_f32(f1, qs), mul_rn_f32(f2, qs), mul_rn_f32(f3, qs))
    o1 = fp8x4_from_floats(mul_rn_f32(f4, qs), mul_rn_f32(f5, qs), mul_rn_f32(f6, qs), mul_rn_f32(f7, qs))
    o2 = fp8x4_from_floats(mul_rn_f32(f8, qs), mul_rn_f32(f9, qs), mul_rn_f32(f10, qs), mul_rn_f32(f11, qs))
    o3 = fp8x4_from_floats(mul_rn_f32(f12, qs), mul_rn_f32(f13, qs), mul_rn_f32(f14, qs), mul_rn_f32(f15, qs))

    b1 = _shfl_idx_u32_w8(b0, cutlass.Int32(2), group_mask)
    b2 = _shfl_idx_u32_w8(b0, cutlass.Int32(4), group_mask)
    b3 = _shfl_idx_u32_w8(b0, cutlass.Int32(6), group_mask)
    packed_sf = cutlass.Int32(
        b0 | (b1 << cutlass.Uint32(8)) | (b2 << cutlass.Uint32(16)) | (b3 << cutlass.Uint32(24))
    )
    return o0, o1, o2, o3, packed_sf


@cute.jit
def _quantize16_and_store(
    f0: cutlass.Float32, f1: cutlass.Float32, f2: cutlass.Float32, f3: cutlass.Float32,
    f4: cutlass.Float32, f5: cutlass.Float32, f6: cutlass.Float32, f7: cutlass.Float32,
    f8: cutlass.Float32, f9: cutlass.Float32, f10: cutlass.Float32, f11: cutlass.Float32,
    f12: cutlass.Float32, f13: cutlass.Float32, f14: cutlass.Float32, f15: cutlass.Float32,
    out_u32: cute.Tensor,
    out_u32_off: cutlass.Int64,
    out_sf: cute.Tensor,
    sf_idx: cutlass.Int64,
    group_mask: cutlass.Uint32,
    j: cutlass.Int32,
    fast_ue8m0: cutlass.Constexpr[bool],
):
    if cutlass.const_expr(fast_ue8m0):
        o0, o1, o2, o3, packed_sf = _quantize16_fast_ue8m0(
            f0, f1, f2, f3, f4, f5, f6, f7,
            f8, f9, f10, f11, f12, f13, f14, f15,
            group_mask,
        )
        _stg_v4_u32(out_u32.iterator + out_u32_off, o0, o1, o2, o3)
        if j == cutlass.Int32(0):
            out_sf[sf_idx] = packed_sf
    else:
        a0 = fmax_f32(fmax_f32(fabs_f32(f0), fabs_f32(f1)), fmax_f32(fabs_f32(f2), fabs_f32(f3)))
        a1 = fmax_f32(fmax_f32(fabs_f32(f4), fabs_f32(f5)), fmax_f32(fabs_f32(f6), fabs_f32(f7)))
        a2 = fmax_f32(fmax_f32(fabs_f32(f8), fabs_f32(f9)), fmax_f32(fabs_f32(f10), fabs_f32(f11)))
        a3 = fmax_f32(fmax_f32(fabs_f32(f12), fabs_f32(f13)), fmax_f32(fabs_f32(f14), fabs_f32(f15)))
        ax = fmax_f32(fmax_f32(a0, a1), fmax_f32(a2, a3))
        ax = fmax_f32(ax, _shfl_bfly_f32_w8(ax, cutlass.Int32(1), group_mask))
        ax = fmax_f32(ax, cutlass.Float32(1e-10))

        qs, b0, _ = e8m0_from_amax(ax, cutlass.Int32(0))
        o0 = fp8x4_from_floats(mul_rn_f32(f0, qs), mul_rn_f32(f1, qs), mul_rn_f32(f2, qs), mul_rn_f32(f3, qs))
        o1 = fp8x4_from_floats(mul_rn_f32(f4, qs), mul_rn_f32(f5, qs), mul_rn_f32(f6, qs), mul_rn_f32(f7, qs))
        o2 = fp8x4_from_floats(mul_rn_f32(f8, qs), mul_rn_f32(f9, qs), mul_rn_f32(f10, qs), mul_rn_f32(f11, qs))
        o3 = fp8x4_from_floats(mul_rn_f32(f12, qs), mul_rn_f32(f13, qs), mul_rn_f32(f14, qs), mul_rn_f32(f15, qs))
        _stg_v4_u32(out_u32.iterator + out_u32_off, o0, o1, o2, o3)

        b1 = _shfl_idx_u32_w8(b0, cutlass.Int32(2), group_mask)
        b2 = _shfl_idx_u32_w8(b0, cutlass.Int32(4), group_mask)
        b3 = _shfl_idx_u32_w8(b0, cutlass.Int32(6), group_mask)
        if j == cutlass.Int32(0):
            out_sf[sf_idx] = cutlass.Int32(
                b0 | (b1 << cutlass.Uint32(8)) | (b2 << cutlass.Uint32(16)) | (b3 << cutlass.Uint32(24))
            )


# =============================================================================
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    k_blocks = K >> cutlass.Int32(5)
    total_warps = cutlass.Int64(m_pad) * cutlass.Int64(k_blocks)
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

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
            amax = fmax_f32(reduce_max_32lanes(fabs_f32(xv)), cutlass.Float32(1e-10))
            qs, _, ds = e8m0_from_amax(amax, use_ue8m0)
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = ds
            out_u8[elem_idx] = fp8_from_float(mul_rn_f32(xv, qs))
        w = w + n_warps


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
    _quantize_1x32_fp32_kernel(x_u16, out_u8, out_sf, M, K, m_pad, use_ue8m0, pdl).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 2. quantize_1x32_packed_wide (16B LDG.128 / STG.128, SM100 1-D atom scales, PDL)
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
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    num_kp = K >> cutlass.Int32(7)
    if num_kp > cutlass.Int32(0):
        total_words = cutlass.Int64(m_pad) * cutlass.Int64(num_kp)
        word_stride = cutlass.Int64(gdim) << cutlass.Int64(5)
        word = (cutlass.Int64(bidx) << cutlass.Int64(5)) + cutlass.Int64(tidx >> cutlass.Int32(3))
        j = tidx & cutlass.Int32(7)
        group_mask = cutlass.Uint32(0xFF) << cutlass.Uint32(tidx & cutlass.Int32(24))
        if use_ue8m0 != cutlass.Int32(0):
            while word < total_words:
                m = cutlass.Int32(word // cutlass.Int64(num_kp))
                kp = cutlass.Int32(word - cutlass.Int64(m) * cutlass.Int64(num_kp))
                sf_idx = sm100_atom_word_index(m, kp, num_kp)
                if m >= M:
                    if j == cutlass.Int32(0):
                        out_sf[sf_idx] = cutlass.Int32(0)
                else:
                    in_u32_off = cutlass.Int64(m) * cutlass.Int64(K >> cutlass.Int32(1)) + cutlass.Int64(
                        (kp << cutlass.Int32(6)) + (j << cutlass.Int32(3))
                    )
                    a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                    b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                    f0, f1 = unpack_bf16x2_to_f32_pair(a0)
                    f2, f3 = unpack_bf16x2_to_f32_pair(a1)
                    f4, f5 = unpack_bf16x2_to_f32_pair(a2)
                    f6, f7 = unpack_bf16x2_to_f32_pair(a3)
                    f8, f9 = unpack_bf16x2_to_f32_pair(b0)
                    f10, f11 = unpack_bf16x2_to_f32_pair(b1)
                    f12, f13 = unpack_bf16x2_to_f32_pair(b2)
                    f14, f15 = unpack_bf16x2_to_f32_pair(b3)

                    out_u32_off = cutlass.Int64(m) * cutlass.Int64(K >> cutlass.Int32(2)) + cutlass.Int64(
                        (kp << cutlass.Int32(5)) + (j << cutlass.Int32(2))
                    )
                    _quantize16_and_store(
                        f0, f1, f2, f3, f4, f5, f6, f7,
                        f8, f9, f10, f11, f12, f13, f14, f15,
                        out_u32, out_u32_off, out_sf, sf_idx, group_mask, j, True,
                    )
                word = word + word_stride
        else:
            while word < total_words:
                m = cutlass.Int32(word // cutlass.Int64(num_kp))
                kp = cutlass.Int32(word - cutlass.Int64(m) * cutlass.Int64(num_kp))
                sf_idx = sm100_atom_word_index(m, kp, num_kp)
                if m >= M:
                    if j == cutlass.Int32(0):
                        out_sf[sf_idx] = cutlass.Int32(0)
                else:
                    in_u32_off = cutlass.Int64(m) * cutlass.Int64(K >> cutlass.Int32(1)) + cutlass.Int64(
                        (kp << cutlass.Int32(6)) + (j << cutlass.Int32(3))
                    )
                    a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                    b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                    f0, f1 = unpack_bf16x2_to_f32_pair(a0)
                    f2, f3 = unpack_bf16x2_to_f32_pair(a1)
                    f4, f5 = unpack_bf16x2_to_f32_pair(a2)
                    f6, f7 = unpack_bf16x2_to_f32_pair(a3)
                    f8, f9 = unpack_bf16x2_to_f32_pair(b0)
                    f10, f11 = unpack_bf16x2_to_f32_pair(b1)
                    f12, f13 = unpack_bf16x2_to_f32_pair(b2)
                    f14, f15 = unpack_bf16x2_to_f32_pair(b3)

                    out_u32_off = cutlass.Int64(m) * cutlass.Int64(K >> cutlass.Int32(2)) + cutlass.Int64(
                        (kp << cutlass.Int32(5)) + (j << cutlass.Int32(2))
                    )
                    _quantize16_and_store(
                        f0, f1, f2, f3, f4, f5, f6, f7,
                        f8, f9, f10, f11, f12, f13, f14, f15,
                        out_u32, out_u32_off, out_sf, sf_idx, group_mask, j, False,
                    )
                word = word + word_stride


@cute.jit
def quantize_1x32_packed_wide_sm100(
    x_u32: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _quantize_1x32_packed_wide_kernel(x_u32, out_u32, out_sf, M, K, m_pad, use_ue8m0, pdl).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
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
                    out_sf[sm100_atom_word_index(m, kp_base + it, num_kp)] = cutlass.Int32(0)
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
                    mul_rn_f32(x0, qs), mul_rn_f32(x1, qs), mul_rn_f32(x2, qs), mul_rn_f32(x3, qs)
                )
                out_i32[idx] = cutlass.Int32(fp_word)
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[sm100_atom_word_index(m, kp, num_kp)] = packed_w
                it = it + cutlass.Int32(1)
        w = w + n_warps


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
    _quantize_1x32_packed_narrow_kernel(x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, iters, pdl).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 4. silu_chunk_mul_quantize_1x32_wide (4x LDG.128 / 1x STG.128, SM100 atom, PDL)
# =============================================================================

@cute.kernel
def _silu_chunk_mul_quantize_1x32_wide_kernel(
    gu_u32: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    num_kp = inter >> cutlass.Int32(7)
    if num_kp > cutlass.Int32(0):
        total_words = cutlass.Int64(m_pad) * cutlass.Int64(num_kp)
        word_stride = cutlass.Int64(gdim) << cutlass.Int64(5)
        word = (cutlass.Int64(bidx) << cutlass.Int64(5)) + cutlass.Int64(tidx >> cutlass.Int32(3))
        j = tidx & cutlass.Int32(7)
        group_mask = cutlass.Uint32(0xFF) << cutlass.Uint32(tidx & cutlass.Int32(24))
        inter_u32 = cutlass.Int64(inter >> cutlass.Int32(1))
        if use_ue8m0 != cutlass.Int32(0):
            while word < total_words:
                m = cutlass.Int32(word // cutlass.Int64(num_kp))
                kp = cutlass.Int32(word - cutlass.Int64(m) * cutlass.Int64(num_kp))
                sf_idx = sm100_atom_word_index(m, kp, num_kp)
                if m >= M:
                    if j == cutlass.Int32(0):
                        out_sf[sf_idx] = cutlass.Int32(0)
                else:
                    in_u32_off = cutlass.Int64(m) * (inter_u32 << cutlass.Int64(1)) + cutlass.Int64(
                        (kp << cutlass.Int32(6)) + (j << cutlass.Int32(3))
                    )
                    g0, g1, g2, g3 = _ldg_v4_u32(gu_u32.iterator + in_u32_off)
                    g4, g5, g6, g7 = _ldg_v4_u32(gu_u32.iterator + in_u32_off + cutlass.Int64(4))
                    u0, u1, u2, u3 = _ldg_v4_u32(gu_u32.iterator + in_u32_off + inter_u32)
                    u4, u5, u6, u7 = _ldg_v4_u32(gu_u32.iterator + in_u32_off + inter_u32 + cutlass.Int64(4))

                    f0, f1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g0, u0))
                    f2, f3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g1, u1))
                    f4, f5 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g2, u2))
                    f6, f7 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g3, u3))
                    f8, f9 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g4, u4))
                    f10, f11 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g5, u5))
                    f12, f13 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g6, u6))
                    f14, f15 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g7, u7))

                    out_u32_off = cutlass.Int64(m) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64(
                        (kp << cutlass.Int32(5)) + (j << cutlass.Int32(2))
                    )
                    _quantize16_and_store(
                        f0, f1, f2, f3, f4, f5, f6, f7,
                        f8, f9, f10, f11, f12, f13, f14, f15,
                        out_u32, out_u32_off, out_sf, sf_idx, group_mask, j, True,
                    )
                word = word + word_stride
        else:
            while word < total_words:
                m = cutlass.Int32(word // cutlass.Int64(num_kp))
                kp = cutlass.Int32(word - cutlass.Int64(m) * cutlass.Int64(num_kp))
                sf_idx = sm100_atom_word_index(m, kp, num_kp)
                if m >= M:
                    if j == cutlass.Int32(0):
                        out_sf[sf_idx] = cutlass.Int32(0)
                else:
                    in_u32_off = cutlass.Int64(m) * (inter_u32 << cutlass.Int64(1)) + cutlass.Int64(
                        (kp << cutlass.Int32(6)) + (j << cutlass.Int32(3))
                    )
                    g0, g1, g2, g3 = _ldg_v4_u32(gu_u32.iterator + in_u32_off)
                    g4, g5, g6, g7 = _ldg_v4_u32(gu_u32.iterator + in_u32_off + cutlass.Int64(4))
                    u0, u1, u2, u3 = _ldg_v4_u32(gu_u32.iterator + in_u32_off + inter_u32)
                    u4, u5, u6, u7 = _ldg_v4_u32(gu_u32.iterator + in_u32_off + inter_u32 + cutlass.Int64(4))

                    f0, f1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g0, u0))
                    f2, f3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g1, u1))
                    f4, f5 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g2, u2))
                    f6, f7 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g3, u3))
                    f8, f9 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g4, u4))
                    f10, f11 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g5, u5))
                    f12, f13 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g6, u6))
                    f14, f15 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g7, u7))

                    out_u32_off = cutlass.Int64(m) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64(
                        (kp << cutlass.Int32(5)) + (j << cutlass.Int32(2))
                    )
                    _quantize16_and_store(
                        f0, f1, f2, f3, f4, f5, f6, f7,
                        f8, f9, f10, f11, f12, f13, f14, f15,
                        out_u32, out_u32_off, out_sf, sf_idx, group_mask, j, False,
                    )
                word = word + word_stride


@cute.jit
def silu_chunk_mul_quantize_1x32_wide_sm100(
    gu_u32: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    M: cutlass.Int32,
    inter: cutlass.Int32,
    m_pad: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _silu_chunk_mul_quantize_1x32_wide_kernel(gu_u32, out_u32, out_sf, M, inter, m_pad, use_ue8m0, pdl).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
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
                h0, h1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g_lo, u_lo))
                h2, h3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g_hi, u_hi))
                my_ax = fmax_f32(
                    fmax_f32(fabs_f32(h0), fabs_f32(h1)),
                    fmax_f32(fabs_f32(h2), fabs_f32(h3)),
                )
                amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                fp_word = fp8x4_from_floats(
                    mul_rn_f32(h0, qs), mul_rn_f32(h1, qs), mul_rn_f32(h2, qs), mul_rn_f32(h3, qs)
                )
                out_i32[out_row + col_i64] = cutlass.Int32(fp_word)
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[sm100_atom_word_index(m, kp, num_kp)] = packed_w
                it = it + cutlass.Int32(1)
        w = w + n_warps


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
    _silu_chunk_mul_quantize_1x32_narrow_kernel(
        gu_i64, out_i32, out_sf, M, inter, m_pad, use_ue8m0, iters, pdl
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 6. quantize_1x128_fp32 (BSFP8 1x128, FP32 K-major scales, K % 128 == 0)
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
    rows_to_run = m_pad if zero_pad_rows != cutlass.Int32(0) else M
    total_warps = cutlass.Int64(rows_to_run) * cutlass.Int64(k_blocks)
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

    amax_floor = u32_as_float(cutlass.Uint32(0x2EDC0000)) if bf16_floor != cutlass.Int32(0) else cutlass.Float32(1e-10)

    while w < total_warps:
        m = cutlass.Int32(w // cutlass.Int64(k_blocks))
        kb = cutlass.Int32(w - cutlass.Int64(m) * cutlass.Int64(k_blocks))
        sf_idx = cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)
        if m >= M:
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = cutlass.Float32(0.0)
        else:
            idx = cutlass.Int64(m) * k_i64 + cutlass.Int64((kb << cutlass.Int32(5)) + lane)
            lo32, hi32 = unpack_u64_to_u32_pair(x_i64[idx])
            x0, x1 = unpack_bf16x2_to_f32_pair(lo32)
            x2, x3 = unpack_bf16x2_to_f32_pair(hi32)
            my_ax = fmax_f32(
                fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                fmax_f32(fabs_f32(x2), fabs_f32(x3)),
            )
            amax = fmax_f32(reduce_max_32lanes(my_ax), amax_floor)
            qs, _, ds = e8m0_from_amax(amax, use_ue8m0)
            out_i32[idx] = cutlass.Int32(
                fp8x4_from_floats(mul_rn_f32(x0, qs), mul_rn_f32(x1, qs), mul_rn_f32(x2, qs), mul_rn_f32(x3, qs))
            )
            if lane == cutlass.Int32(0):
                out_sf[sf_idx] = ds
        w = w + n_warps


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
    _quantize_1x128_fp32_kernel(
        x_i64, out_i32, out_sf, M, K, m_pad, use_ue8m0, bf16_floor, zero_pad_rows, pdl
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 7. quantize_1x128_packed_sm100 (BSFP8 1x128, SM100 1-D atom replicated x4)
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
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = K >> cutlass.Int32(7)
    k_groups = (num_kp + cutlass.Int32(3)) >> cutlass.Int32(2)
    k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
    total_warps = cutlass.Int64(m_pad128) * cutlass.Int64(k_groups)
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

    amax_floor = u32_as_float(cutlass.Uint32(0x2EDC0000)) if bf16_floor != cutlass.Int32(0) else cutlass.Float32(1e-10)

    while w < total_warps:
        m = cutlass.Int32(w // cutlass.Int64(k_groups))
        kg = cutlass.Int32(w - cutlass.Int64(m) * cutlass.Int64(k_groups))

        if m >= M:
            if lane == cutlass.Int32(0):
                for it in cutlass.range_constexpr(4):
                    kb = (kg << cutlass.Int32(2)) + cutlass.Int32(it)
                    if kb < num_kp:
                        out_sf[sm100_atom_word_index(m, kb, num_kp)] = cutlass.Int32(0)
        else:
            row_base = cutlass.Int64(m) * k_i64
            for it in cutlass.range_constexpr(4):
                kb = (kg << cutlass.Int32(2)) + cutlass.Int32(it)
                if kb < num_kp:
                    idx = row_base + cutlass.Int64((kb << cutlass.Int32(5)) + lane)
                    lo32, hi32 = unpack_u64_to_u32_pair(x_i64[idx])
                    x0, x1 = unpack_bf16x2_to_f32_pair(lo32)
                    x2, x3 = unpack_bf16x2_to_f32_pair(hi32)
                    my_ax = fmax_f32(
                        fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                        fmax_f32(fabs_f32(x2), fabs_f32(x3)),
                    )
                    amax = fmax_f32(reduce_max_32lanes(my_ax), amax_floor)
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    out_i32[idx] = cutlass.Int32(
                        fp8x4_from_floats(mul_rn_f32(x0, qs), mul_rn_f32(x1, qs), mul_rn_f32(x2, qs), mul_rn_f32(x3, qs))
                    )
                    if lane == cutlass.Int32(0):
                        rep = byte_v * cutlass.Uint32(0x01010101)
                        out_sf[sm100_atom_word_index(m, kb, num_kp)] = cutlass.Int32(rep)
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
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _quantize_1x128_packed_atom_kernel(
        x_i64, out_i32, out_sf, M, K, m_pad128, use_ue8m0, bf16_floor, pdl
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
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
    bf16_floor = u32_as_float(cutlass.Uint32(0x2EDC0000))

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
# 9. Scale Repacks (legacy per-row K-major + SM100 1x128 & 128x128 atom)
# =============================================================================

@cute.kernel
def _repack_ue8m0_per_row_kernel(
    dst: cute.Tensor,
    src: cute.Tensor,
    m_pad: cutlass.Int32,
    k_blocks_in: cutlass.Int32,
    k_blocks_out: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    total = cutlass.Int64(m_pad) * cutlass.Int64(k_blocks_out)
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    idx = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    while idx < total:
        kp = cutlass.Int32(idx // cutlass.Int64(m_pad))
        m = cutlass.Int32(idx - cutlass.Int64(kp) * cutlass.Int64(m_pad))
        packed = cutlass.Uint32(0)
        for j in cutlass.range_constexpr(4):
            kb = (kp << cutlass.Int32(2)) + cutlass.Int32(j)
            if kb < k_blocks_in:
                fb = float_as_u32(src[cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(m)])
                exp_b = (fb >> cutlass.Uint32(23)) & cutlass.Uint32(0xFF)
                packed = packed | (exp_b << cutlass.Uint32(j * 8))
        dst[idx] = cutlass.Int32(packed)
        idx = idx + stride


@cute.jit
def repack_ue8m0_per_row_sm100(
    dst: cute.Tensor,
    src: cute.Tensor,
    m_pad: cutlass.Int32,
    k_blocks_in: cutlass.Int32,
    k_blocks_out: cutlass.Int32,
    grid_x: cutlass.Int32,
    stream: cuda.CUstream,
):
    _repack_ue8m0_per_row_kernel(dst, src, m_pad, k_blocks_in, k_blocks_out).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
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
    total = cutlass.Int64(m_pad128) * cutlass.Int64(k_blocks)
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    idx = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    while idx < total:
        kb = cutlass.Int32(idx // cutlass.Int64(m_pad128))
        m = cutlass.Int32(idx - cutlass.Int64(kb) * cutlass.Int64(m_pad128))
        word = cutlass.Uint32(0)
        if m < M:
            fb = float_as_u32(src[cutlass.Int64(kb) * cutlass.Int64(m_pad4) + cutlass.Int64(m)])
            word = ((fb >> cutlass.Uint32(23)) & cutlass.Uint32(0xFF)) * cutlass.Uint32(0x01010101)
        dst[sm100_atom_word_index(m, kb, k_blocks)] = cutlass.Int32(word)
        idx = idx + stride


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
    total = cutlass.Int64(n_pad128) * cutlass.Int64(k_blocks)
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    idx = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    while idx < total:
        kb = cutlass.Int32(idx // cutlass.Int64(n_pad128))
        n = cutlass.Int32(idx - cutlass.Int64(kb) * cutlass.Int64(n_pad128))
        word = cutlass.Uint32(0)
        nb = n >> cutlass.Int32(7)
        if n < N and nb < n_blocks:
            fb = float_as_u32(src[cutlass.Int64(nb) * cutlass.Int64(k_blocks) + cutlass.Int64(kb)])
            word = ((fb >> cutlass.Uint32(23)) & cutlass.Uint32(0xFF)) * cutlass.Uint32(0x01010101)
        dst[sm100_atom_word_index(n, kb, k_blocks)] = cutlass.Int32(word)
        idx = idx + stride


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


# =============================================================================
# 10. quantize_1x32_grouped_gather_sm100 (MoE masked + compact, SM100 atom slab)
# =============================================================================

@cute.kernel
def _quantize_1x32_grouped_gather_sm100_kernel(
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
    m_cap_pad128 = ((m_cap + cutlass.Int32(127)) >> cutlass.Int32(7)) << cutlass.Int32(7)
    slab_words = cutlass.Int64(m_cap_pad128) * cutlass.Int64(num_kp)
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

    if scatter_mode != cutlass.Int32(0):
        total_warps = cutlass.Int64(num_tokens) * cutlass.Int64(k_groups)
        while w < total_warps:
            src = cutlass.Int32(w // cutlass.Int64(k_groups))
            kg = cutlass.Int32(w - cutlass.Int64(src) * cutlass.Int64(k_groups))
            kp_base = kg * iters
            src_row = cutlass.Int64(src) * k_i64

            it = cutlass.Int32(0)
            while it < iters:
                kp = kp_base + it
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                lo32, hi32 = unpack_u64_to_u32_pair(x_i64[src_row + col_i64])
                x0, x1 = unpack_bf16x2_to_f32_pair(lo32)
                x2, x3 = unpack_bf16x2_to_f32_pair(hi32)
                my_ax = fmax_f32(
                    fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                    fmax_f32(fabs_f32(x2), fabs_f32(x3)),
                )
                amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                fp_word = cutlass.Int32(
                    fp8x4_from_floats(mul_rn_f32(x0, qs), mul_rn_f32(x1, qs), mul_rn_f32(x2, qs), mul_rn_f32(x3, qs))
                )
                packed_w = pack_4bytes_from_lanes(byte_v)

                t = cutlass.Int32(0)
                pair_base = cutlass.Int64(src) * cutlass.Int64(topk)
                while t < topk:
                    slot = slot_of_flat[pair_base + cutlass.Int64(t)]
                    if slot >= cutlass.Int32(0):
                        out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = fp_word
                        if lane == cutlass.Int32(0):
                            g = slot // m_cap
                            m_in = slot - g * m_cap
                            sf_idx = cutlass.Int64(g) * slab_words + sm100_atom_word_index(m_in, kp, num_kp)
                            out_sf[sf_idx] = packed_w
                    t = t + cutlass.Int32(1)
                it = it + cutlass.Int32(1)
            w = w + n_warps
    else:
        total_warps = cutlass.Int64(n_pairs) * cutlass.Int64(k_groups)
        while w < total_warps:
            pair_i = w // cutlass.Int64(k_groups)
            kg = cutlass.Int32(w - pair_i * cutlass.Int64(k_groups))
            slot = slot_of_flat[pair_i]
            if slot >= cutlass.Int32(0):
                src = cutlass.Int32(pair_i // cutlass.Int64(topk))
                g = slot // m_cap
                m_in = slot - g * m_cap
                kp_base = kg * iters
                src_row = cutlass.Int64(src) * k_i64
                dst_row = cutlass.Int64(slot) * k_i64
                g_sf_base = cutlass.Int64(g) * slab_words

                it = cutlass.Int32(0)
                while it < iters:
                    kp = kp_base + it
                    col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                    lo32, hi32 = unpack_u64_to_u32_pair(x_i64[src_row + col_i64])
                    x0, x1 = unpack_bf16x2_to_f32_pair(lo32)
                    x2, x3 = unpack_bf16x2_to_f32_pair(hi32)
                    my_ax = fmax_f32(
                        fmax_f32(fabs_f32(x0), fabs_f32(x1)),
                        fmax_f32(fabs_f32(x2), fabs_f32(x3)),
                    )
                    amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    out_i32[dst_row + col_i64] = cutlass.Int32(
                        fp8x4_from_floats(mul_rn_f32(x0, qs), mul_rn_f32(x1, qs), mul_rn_f32(x2, qs), mul_rn_f32(x3, qs))
                    )
                    packed_w = pack_4bytes_from_lanes(byte_v)
                    if lane == cutlass.Int32(0):
                        out_sf[g_sf_base + sm100_atom_word_index(m_in, kp, num_kp)] = packed_w
                    it = it + cutlass.Int32(1)
            w = w + n_warps


@cute.jit
def _scatter_slot_wide_store(
    slot: cutlass.Int32,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    o0: cutlass.Uint32,
    o1: cutlass.Uint32,
    o2: cutlass.Uint32,
    o3: cutlass.Uint32,
    packed_sf: cutlass.Int32,
    k_out_u32: cutlass.Int64,
    col_out_u32: cutlass.Int64,
    kp: cutlass.Int32,
    num_kp: cutlass.Int32,
    j: cutlass.Int32,
    is_single_group: cutlass.Constexpr[bool],
    m_cap: cutlass.Int32,
    slab_words: cutlass.Int64,
):
    if slot >= cutlass.Int32(0):
        _stg_v4_u32(out_u32.iterator + cutlass.Int64(slot) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
        if j == cutlass.Int32(0):
            if cutlass.const_expr(is_single_group):
                out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_sf
            else:
                g = slot // m_cap
                m_in = slot - g * m_cap
                out_sf[cutlass.Int64(g) * slab_words + sm100_atom_word_index(m_in, kp, num_kp)] = packed_sf


@cute.kernel
def _quantize_1x32_grouped_gather_wide_sm100_kernel(
    x_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    pdl: cutlass.Int32,
):
    """Wide 16B LDG.128 + STG.128 grouped MXFP8 gather-quantizer (UE8M0 fast path, SM100 atom)."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    num_kp = K >> cutlass.Int32(7)
    if num_kp > cutlass.Int32(0):
        j = tidx & cutlass.Int32(7)
        group_mask = cutlass.Uint32(0xFF) << cutlass.Uint32(tidx & cutlass.Int32(24))
        k_in_u32 = cutlass.Int64(K >> cutlass.Int32(1))
        k_out_u32 = cutlass.Int64(K >> cutlass.Int32(2))
        m_cap_pad128 = ((m_cap + cutlass.Int32(127)) >> cutlass.Int32(7)) << cutlass.Int32(7)
        slab_words = cutlass.Int64(m_cap_pad128) * cutlass.Int64(num_kp)
        # 128 threads / CTA = 16 groups of 8 threads
        word_stride = cutlass.Int64(gdim) << cutlass.Int64(4)
        word = (cutlass.Int64(bidx) << cutlass.Int64(4)) + cutlass.Int64(tidx >> cutlass.Int32(3))

        if scatter_mode != cutlass.Int32(0):
            total_words = cutlass.Int64(num_tokens) * cutlass.Int64(num_kp)
            if num_groups == cutlass.Int32(1) and topk == cutlass.Int32(8):
                # Hot compact topk=8 fast path: prefetch all 8 slots while x loads, zero div!
                while word < total_words:
                    src = cutlass.Int32(word // cutlass.Int64(num_kp))
                    kp = cutlass.Int32(word - cutlass.Int64(src) * cutlass.Int64(num_kp))
                    in_u32_off = cutlass.Int64(src) * k_in_u32 + cutlass.Int64(
                        (kp << cutlass.Int32(6)) + (j << cutlass.Int32(3))
                    )
                    a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                    b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                    pb = cutlass.Int64(src) << cutlass.Int64(3)
                    s0 = slot_of_flat[pb + cutlass.Int64(0)]
                    s1 = slot_of_flat[pb + cutlass.Int64(1)]
                    s2 = slot_of_flat[pb + cutlass.Int64(2)]
                    s3 = slot_of_flat[pb + cutlass.Int64(3)]
                    s4 = slot_of_flat[pb + cutlass.Int64(4)]
                    s5 = slot_of_flat[pb + cutlass.Int64(5)]
                    s6 = slot_of_flat[pb + cutlass.Int64(6)]
                    s7 = slot_of_flat[pb + cutlass.Int64(7)]

                    f0, f1 = unpack_bf16x2_to_f32_pair(a0)
                    f2, f3 = unpack_bf16x2_to_f32_pair(a1)
                    f4, f5 = unpack_bf16x2_to_f32_pair(a2)
                    f6, f7 = unpack_bf16x2_to_f32_pair(a3)
                    f8, f9 = unpack_bf16x2_to_f32_pair(b0)
                    f10, f11 = unpack_bf16x2_to_f32_pair(b1)
                    f12, f13 = unpack_bf16x2_to_f32_pair(b2)
                    f14, f15 = unpack_bf16x2_to_f32_pair(b3)

                    o0, o1, o2, o3, packed_sf = _quantize16_fast_ue8m0(
                        f0, f1, f2, f3, f4, f5, f6, f7,
                        f8, f9, f10, f11, f12, f13, f14, f15,
                        group_mask,
                    )
                    col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                    _scatter_slot_wide_store(s0, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                    _scatter_slot_wide_store(s1, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                    _scatter_slot_wide_store(s2, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                    _scatter_slot_wide_store(s3, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                    _scatter_slot_wide_store(s4, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                    _scatter_slot_wide_store(s5, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                    _scatter_slot_wide_store(s6, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                    _scatter_slot_wide_store(s7, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                    word = word + word_stride
            else:
                while word < total_words:
                    src = cutlass.Int32(word // cutlass.Int64(num_kp))
                    kp = cutlass.Int32(word - cutlass.Int64(src) * cutlass.Int64(num_kp))
                    in_u32_off = cutlass.Int64(src) * k_in_u32 + cutlass.Int64(
                        (kp << cutlass.Int32(6)) + (j << cutlass.Int32(3))
                    )
                    a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                    b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                    f0, f1 = unpack_bf16x2_to_f32_pair(a0)
                    f2, f3 = unpack_bf16x2_to_f32_pair(a1)
                    f4, f5 = unpack_bf16x2_to_f32_pair(a2)
                    f6, f7 = unpack_bf16x2_to_f32_pair(a3)
                    f8, f9 = unpack_bf16x2_to_f32_pair(b0)
                    f10, f11 = unpack_bf16x2_to_f32_pair(b1)
                    f12, f13 = unpack_bf16x2_to_f32_pair(b2)
                    f14, f15 = unpack_bf16x2_to_f32_pair(b3)

                    o0, o1, o2, o3, packed_sf = _quantize16_fast_ue8m0(
                        f0, f1, f2, f3, f4, f5, f6, f7,
                        f8, f9, f10, f11, f12, f13, f14, f15,
                        group_mask,
                    )
                    col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                    pb = cutlass.Int64(src) * cutlass.Int64(topk)
                    t = cutlass.Int32(0)
                    if num_groups == cutlass.Int32(1):
                        while t < topk:
                            _scatter_slot_wide_store(
                                slot_of_flat[pb + cutlass.Int64(t)], out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words,
                            )
                            t = t + cutlass.Int32(1)
                    else:
                        while t < topk:
                            _scatter_slot_wide_store(
                                slot_of_flat[pb + cutlass.Int64(t)], out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words,
                            )
                            t = t + cutlass.Int32(1)
                    word = word + word_stride
        else:
            total_words = cutlass.Int64(n_pairs) * cutlass.Int64(num_kp)
            if num_groups == cutlass.Int32(1):
                while word < total_words:
                    pair_i = cutlass.Int32(word // cutlass.Int64(num_kp))
                    kp = cutlass.Int32(word - cutlass.Int64(pair_i) * cutlass.Int64(num_kp))
                    slot = slot_of_flat[pair_i]
                    if slot >= cutlass.Int32(0):
                        src = pair_i // topk
                        in_u32_off = cutlass.Int64(src) * k_in_u32 + cutlass.Int64(
                            (kp << cutlass.Int32(6)) + (j << cutlass.Int32(3))
                        )
                        a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                        b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                        f0, f1 = unpack_bf16x2_to_f32_pair(a0)
                        f2, f3 = unpack_bf16x2_to_f32_pair(a1)
                        f4, f5 = unpack_bf16x2_to_f32_pair(a2)
                        f6, f7 = unpack_bf16x2_to_f32_pair(a3)
                        f8, f9 = unpack_bf16x2_to_f32_pair(b0)
                        f10, f11 = unpack_bf16x2_to_f32_pair(b1)
                        f12, f13 = unpack_bf16x2_to_f32_pair(b2)
                        f14, f15 = unpack_bf16x2_to_f32_pair(b3)

                        o0, o1, o2, o3, packed_sf = _quantize16_fast_ue8m0(
                            f0, f1, f2, f3, f4, f5, f6, f7,
                            f8, f9, f10, f11, f12, f13, f14, f15,
                            group_mask,
                        )
                        col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                        _stg_v4_u32(out_u32.iterator + cutlass.Int64(slot) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
                        if j == cutlass.Int32(0):
                            out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_sf
                    word = word + word_stride
            else:
                while word < total_words:
                    pair_i = cutlass.Int32(word // cutlass.Int64(num_kp))
                    kp = cutlass.Int32(word - cutlass.Int64(pair_i) * cutlass.Int64(num_kp))
                    slot = slot_of_flat[pair_i]
                    if slot >= cutlass.Int32(0):
                        src = pair_i // topk
                        in_u32_off = cutlass.Int64(src) * k_in_u32 + cutlass.Int64(
                            (kp << cutlass.Int32(6)) + (j << cutlass.Int32(3))
                        )
                        a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                        b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                        f0, f1 = unpack_bf16x2_to_f32_pair(a0)
                        f2, f3 = unpack_bf16x2_to_f32_pair(a1)
                        f4, f5 = unpack_bf16x2_to_f32_pair(a2)
                        f6, f7 = unpack_bf16x2_to_f32_pair(a3)
                        f8, f9 = unpack_bf16x2_to_f32_pair(b0)
                        f10, f11 = unpack_bf16x2_to_f32_pair(b1)
                        f12, f13 = unpack_bf16x2_to_f32_pair(b2)
                        f14, f15 = unpack_bf16x2_to_f32_pair(b3)

                        o0, o1, o2, o3, packed_sf = _quantize16_fast_ue8m0(
                            f0, f1, f2, f3, f4, f5, f6, f7,
                            f8, f9, f10, f11, f12, f13, f14, f15,
                            group_mask,
                        )
                        col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                        _stg_v4_u32(out_u32.iterator + cutlass.Int64(slot) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
                        if j == cutlass.Int32(0):
                            g = slot // m_cap
                            m_in = slot - g * m_cap
                            out_sf[cutlass.Int64(g) * slab_words + sm100_atom_word_index(m_in, kp, num_kp)] = packed_sf
                    word = word + word_stride


@cute.jit
def quantize_1x32_grouped_gather_wide_sm100(
    x_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _quantize_1x32_grouped_gather_wide_sm100_kernel(
        x_u32, slot_of_flat, out_u32, out_sf,
        n_pairs, num_tokens, topk, num_groups, m_cap, K, scatter_mode, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[128, 1, 1],
        stream=stream,
        use_pdl=True,
    )


@cute.jit
def quantize_1x32_grouped_gather_sm100(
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
    _quantize_1x32_grouped_gather_sm100_kernel(
        x_i64, slot_of_flat, out_i32, out_sf,
        n_pairs, num_tokens, topk, m_cap, K, use_ue8m0, iters, scatter_mode, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 11. silu_chunk_mul_quantize_1x32_grouped_sm100 (masked + compact, SM100 atom)
# =============================================================================

@cute.kernel
def _silu_chunk_mul_quantize_1x32_grouped_sm100_kernel(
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
    m_cap_pad128 = ((m_cap + cutlass.Int32(127)) >> cutlass.Int32(7)) << cutlass.Int32(7)
    slab_words = cutlass.Int64(m_cap_pad128) * cutlass.Int64(num_kp)
    total_warps = cutlass.Int64(n_pairs) * cutlass.Int64(k_groups)
    n_warps = cutlass.Int64(gdim) * cutlass.Int64(_WARPS)
    w = cutlass.Int64(bidx) * cutlass.Int64(_WARPS) + cutlass.Int64(tidx >> cutlass.Int32(5))

    while w < total_warps:
        pair_i = w // cutlass.Int64(k_groups)
        kg = cutlass.Int32(w - pair_i * cutlass.Int64(k_groups))
        slot = slot_of_flat[pair_i]
        if slot >= cutlass.Int32(0):
            g = slot // m_cap
            m_in = slot - g * m_cap
            kp_base = kg * iters
            gu_row = cutlass.Int64(slot) * gu_stride_i64
            out_row = cutlass.Int64(slot) * inter_i64
            g_sf_base = cutlass.Int64(g) * slab_words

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
                    wx, wy = unpack_u64_to_u32_pair(gu_i64[p_idx])
                    wz, ww = unpack_u64_to_u32_pair(gu_i64[p_idx + cutlass.Int64(1)])
                    g_lo = byte_perm(wx, wy, cutlass.Uint32(0x5410))
                    u_lo = byte_perm(wx, wy, cutlass.Uint32(0x7632))
                    g_hi = byte_perm(wz, ww, cutlass.Uint32(0x5410))
                    u_hi = byte_perm(wz, ww, cutlass.Uint32(0x7632))
                else:
                    g_lo, g_hi = unpack_u64_to_u32_pair(gu_i64[gu_row + col_i64])
                    u_lo, u_hi = unpack_u64_to_u32_pair(gu_i64[gu_row + inter_i64 + col_i64])

                h0, h1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g_lo, u_lo))
                h2, h3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g_hi, u_hi))
                my_ax = fmax_f32(
                    fmax_f32(fabs_f32(h0), fabs_f32(h1)),
                    fmax_f32(fabs_f32(h2), fabs_f32(h3)),
                )
                amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                out_i32[out_row + col_i64] = cutlass.Int32(
                    fp8x4_from_floats(mul_rn_f32(h0, qs), mul_rn_f32(h1, qs), mul_rn_f32(h2, qs), mul_rn_f32(h3, qs))
                )
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[g_sf_base + sm100_atom_word_index(m_in, kp, num_kp)] = packed_w
                it = it + cutlass.Int32(1)
        w = w + n_warps


@cute.jit
def silu_chunk_mul_quantize_1x32_grouped_sm100(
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
    _silu_chunk_mul_quantize_1x32_grouped_sm100_kernel(
        gu_i64, slot_of_flat, out_i32, out_sf,
        n_pairs, m_cap, inter, use_ue8m0, pairwise, iters, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )
