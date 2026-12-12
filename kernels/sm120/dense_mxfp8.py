"""SM120 (RTX 5090 / sm_120a) MXFP8 block-scaled dense GEMM kernels (Round 5: Persistent Hybrid Stream-K WS-TMA + Reg-Direct Quant).

Provides:
- dense_mxfp8_bf16_sm120:          Persistent Hybrid Stream-K 2-stage WS 2D TMA 128x128x128 + 1D TMA scales (67.6 KiB, 9 warps) -> BF16
- dense_mxfp8_bf16_256x128_sm120:  Persistent Hybrid Stream-K 3-stage 8-warp 2D TMA 256x128x64 + 1D TMA scales (78.6 KiB, 8 warps) -> BF16
- dense_mxfp8_quant_sm120:         Persistent Hybrid Stream-K 2-stage WS 2D TMA 128x128x128 + 1D TMA scales -> reg-direct quant v1
- dense_mxfp8_quant_128x64_sm120:  2-stage WS 2D TMA BM=128, BN=64,  BK=128 + 1D TMA scales (50.7 KiB, 9 warps) -> reg-direct quant v1
- dense_mxfp8_quant_64x64_sm120:   4-stage WS 2D TMA BM=64,  BN=64,  BK=64  + 1D TMA scales (33.9 KiB, 2 CTAs/SM) -> reg-direct quant v1
- dense_mxfp8_quant_32x64_sm120:   6-stage WS 2D TMA BM=32,  BN=64,  BK=64  + 1D TMA scales (38.1 KiB, 2 CTAs/SM) -> reg-direct quant v1
- dense_mxfp8_bf16_128x64_sm120:   2-stage WS 2D TMA BM=128, BN=64,  BK=128 + 1D TMA scales (50.7 KiB, 9 warps) -> BF16
- dense_mxfp8_bf16_64x64_sm120:    4-stage WS 2D TMA BM=64,  BN=64,  BK=64  + 1D TMA scales (33.9 KiB, 2 CTAs/SM) -> BF16
- dense_mxfp8_bf16_32x64_sm120:    6-stage WS 2D TMA BM=32,  BN=64,  BK=64  + 1D TMA scales (38.1 KiB, 2 CTAs/SM) -> BF16
- dense_mxfp8_splitk_sm120:        4-stage WS 2D TMA BM=64,  BN=64,  BK=64  + 1D TMA scales (33.9 KiB, 2 CTAs/SM) -> FP32
- dense_splitk_reduce_bf16_sm120:  vectorized ldg128_nc + add.rn.f32x2 + stg128_u32 deterministic reducer -> BF16
- dense_splitk_reduce_quant_sm120: vectorized ldg128_nc + add.rn.f32x2 deterministic reducer -> quantized v1
- dense_splitk_reduce_rmsnorm_sm120: S1-D split-K reducer + residual add + RMSNorm [+ BF16] + 1x32 MXFP8 quant (one CTA per row)

Every DP tile (256x128, 128x128, 128x64, 64x64, 32x64) accumulates along k = 0, 32, 64, ... in exact identical order,
and Hybrid Stream-K reduces partial slices deterministically in ascending kp order with self-resetting flags.
Every TMA consumer executes fence_proxy_async_cta() before every mbar_empty arrive (Issue #11 invariant).

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.sm120.dense_views import mxfp8_bf16_views
from kernels.common.epilogue import (
    add_rn_f32,
    apply_dense_epilogue_pair,
    bf16_u16_to_f32,
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    gather_scale_word_16lanes,
    ldg128_nc,
    ldg32_nc,
    ldmatrix_x4,
    lds32,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_arrive_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    named_barrier_sync,
    quantize_8f32_to_fp8x8,
    stg128_u32,
    stg64_f32,
    stg64_u32,
    sts32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import (
    f32_to_bf16_u16,
    f32x2_to_bf16x2,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import (
    add_rn_f32x2,
    div_rn_f32,
    mul_rn_f32,
    e8m0_from_amax_ue8m0,
    fmax_f32,
    shfl_bfly_f32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue_gated, sync_warp

_THREADS = 256
_THREADS_WS9 = 288   # 8 math warps + 1 TMA warp (BM=128/96/160, BN=128 or BN=64)
_THREADS_WS5 = 160   # 4 math warps + 1 TMA warp (BM=64/32, BN=64 or BM=16, BN=128)
_THREADS_WS3 = 96    # 2 math warps + 1 TMA warp (BM=16, BN=64)


@dsl_user_op
def _stg8_u8(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
    """1-byte global store (st.global.u8) via hardware L2 byte-enable mask."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u8 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg32_u32(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
    """Coalesced 32-bit (u32) global store (2 packed bf16)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _transpose_4x4_bf16x2_u32(
    p0: cutlass.Uint32,
    p1: cutlass.Uint32,
    p2: cutlass.Uint32,
    p3: cutlass.Uint32,
    tid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Zero-SMEM 4-lane 4x4 transpose of packed bf16x2 words for coalesced STG.128 / 1x32 quant."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [
            cutlass.Uint32(p0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(p1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(p2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(p3).ir_value(loc=loc, ip=ip),
            cutlass.Int32(tid).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  bar.warp.sync 0xffffffff;\n"
        "  .reg .u32 sA, sB, rA, rB, a0, a1, b0, b1, t0, t1, u0, u1, m1, m2;\n"
        "  .reg .pred p_odd, p_hi;\n"
        "  and.b32 m1, $8, 1;\n"
        "  and.b32 m2, $8, 2;\n"
        "  setp.ne.u32 p_odd, m1, 0;\n"
        "  setp.ne.u32 p_hi,  m2, 0;\n"
        "  selp.b32 sA, $4, $5, p_odd;\n"
        "  selp.b32 sB, $6, $7, p_odd;\n"
        "  shfl.sync.bfly.b32 rA, sA, 1, 31, 0xffffffff;\n"
        "  shfl.sync.bfly.b32 rB, sB, 1, 31, 0xffffffff;\n"
        "  selp.b32 a0, rA, $4, p_odd;\n"
        "  selp.b32 a1, $5, rA, p_odd;\n"
        "  selp.b32 b0, rB, $6, p_odd;\n"
        "  selp.b32 b1, $7, rB, p_odd;\n"
        "  selp.b32 t0, a0, b0, p_hi;\n"
        "  selp.b32 t1, a1, b1, p_hi;\n"
        "  shfl.sync.bfly.b32 u0, t0, 2, 31, 0xffffffff;\n"
        "  shfl.sync.bfly.b32 u1, t1, 2, 31, 0xffffffff;\n"
        "  selp.b32 $0, u0, a0, p_hi;\n"
        "  selp.b32 $1, u1, a1, p_hi;\n"
        "  selp.b32 $2, b0, u0, p_hi;\n"
        "  selp.b32 $3, b1, u1, p_hi;\n"
        "}",
        "=r,=r,=r,=r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _stg64_f32_pair(gmem_addr: cutlass.Uint64, v0: cutlass.Float32, v1: cutlass.Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _store_splitk_partials_bf16_32cols_mi(
    acc: cute.Tensor,
    MI: int,
    gP_base: cutlass.Uint64,
    slice_base: cutlass.Int64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM coalesced STG.64 FP32 split-K partial store (32B/quad, single-rounding FP32 exactness!)."""
    lane_byte = cutlass.Uint64(tid << cutlass.Int32(3))
    n64 = cutlass.Int64(N)
    for mi in cutlass.range_constexpr(MI):
        if m_base + cutlass.Int32(mi * 16) < M:
            rA = m_base + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            if rA < M:
                baseA = gP_base + cutlass.Uint64((slice_base + cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(2)) + lane_byte
                for ni in cutlass.range_constexpr(4):
                    _stg64_f32_pair(baseA + cutlass.Uint64(ni * 32), acc[mi, ni, 0], acc[mi, ni, 1])
            if rB < M:
                baseB = gP_base + cutlass.Uint64((slice_base + cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(2)) + lane_byte
                for ni in cutlass.range_constexpr(4):
                    _stg64_f32_pair(baseB + cutlass.Uint64(ni * 32), acc[mi, ni, 2], acc[mi, ni, 3])


@cute.jit
def _store_splitk_partials_bf16_32x64(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    slice_base: cutlass.Int64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM coalesced STG.64 FP32 split-K partial store for 16x32/warp 2D acc[4, 4]."""
    if m_base < M:
        lane_byte = cutlass.Uint64(tid << cutlass.Int32(3))
        n64 = cutlass.Int64(N)
        rA = m_base + group
        rB = rA + cutlass.Int32(8)
        if rA < M:
            baseA = gP_base + cutlass.Uint64((slice_base + cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(2)) + lane_byte
            for ni in cutlass.range_constexpr(4):
                _stg64_f32_pair(baseA + cutlass.Uint64(ni * 32), acc[ni, 0], acc[ni, 1])
        if rB < M:
            baseB = gP_base + cutlass.Uint64((slice_base + cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(2)) + lane_byte
            for ni in cutlass.range_constexpr(4):
                _stg64_f32_pair(baseB + cutlass.Uint64(ni * 32), acc[ni, 2], acc[ni, 3])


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
    """Exact max(|x0|..|x7|) on 4 packed bf16x2 words via sign-mask + max.bf16x2 + prmt."""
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


@cute.jit
def _quant_row_bf16x8_store(
    p0: cutlass.Uint32,
    p1: cutlass.Uint32,
    p2: cutlass.Uint32,
    p3: cutlass.Uint32,
    gQ_base: cutlass.Uint64,
    gSF_base: cutlass.Uint64,
    r: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM register-direct 1x32 MXFP8 quantization of one 4-lane row quad (bit-exact with quantize_1x32_packed)."""
    o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
    my_ax = _abs_max_bf16x8_f32(o0, o1, o2, o3)
    ax = fmax_f32(my_ax, shfl_bfly_f32(my_ax, cutlass.Int32(2)))
    ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(1)))
    amax = fmax_f32(ax, cutlass.Float32(1e-10))
    qs, byte_v, _ = e8m0_from_amax_ue8m0(amax)
    c0, c1 = _fp8x8_from_bf16x8_scaled(o0, o1, o2, o3, qs)
    if r < M:
        q_off = cutlass.Int64(r) * cutlass.Int64(N) + cutlass.Int64(col_w + (tid << cutlass.Int32(3)))
        stg64_u32(gQ_base + cutlass.Uint64(q_off), c0, c1)
    if tid == cutlass.Int32(0):
        if r < m_pad:
            sf_b = cutlass.Uint32(0)
            if r < M:
                sf_b = byte_v
            blk = col_w >> cutlass.Int32(5)
            kp_out = cutlass.Int64(blk >> cutlass.Int32(2))
            b_lane = cutlass.Int64(blk & cutlass.Int32(3))
            sf_off = ((kp_out * cutlass.Int64(m_pad) + cutlass.Int64(r)) << cutlass.Int64(2)) + b_lane
            _stg8_u8(gSF_base + cutlass.Uint64(sf_off), sf_b)


@cute.jit
def _epilogue_reg_bf16_32cols_mi(
    acc: cute.Tensor,
    MI: cutlass.Constexpr[int],
    n_base: cutlass.Constexpr[int],
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier BF16 epilogue for MI x 4 ni (16*MI rows x 32 cols/warp)."""
    has_epi = has_bias | has_res | act_code
    lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
    n64 = cutlass.Int64(N)
    if has_epi == cutlass.Int32(0):
        for mi in cutlass.range_constexpr(MI):
            rA = m_base + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(
                f32x2_to_bf16x2(acc[mi, n_base, 0], acc[mi, n_base, 1]),
                f32x2_to_bf16x2(acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1]),
                f32x2_to_bf16x2(acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1]),
                f32x2_to_bf16x2(acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1]),
                tid,
            )
            if rA < M:
                offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(
                f32x2_to_bf16x2(acc[mi, n_base, 2], acc[mi, n_base, 3]),
                f32x2_to_bf16x2(acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3]),
                f32x2_to_bf16x2(acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3]),
                f32x2_to_bf16x2(acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3]),
                tid,
            )
            if rB < M:
                offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)
    else:
        c_tid = col_w + (tid << cutlass.Int32(1))
        b_reg = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        b_reg.fill(0.0)
        if has_bias != cutlass.Int32(0):
            for j in cutlass.range_constexpr(4):
                b_reg[2 * j] = bf16_u16_to_f32(bias_u16[c_tid + cutlass.Int32(j * 8)])
                b_reg[2 * j + 1] = bf16_u16_to_f32(bias_u16[c_tid + cutlass.Int32(j * 8 + 1)])
        for mi in cutlass.range_constexpr(MI):
            rA = m_base + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rA < M:
                rowA = cutlass.Int64(rA) * n64 + cutlass.Int64(c_tid)
                for j in cutlass.range_constexpr(4):
                    r0 = cutlass.Float32(0.0)
                    r1 = cutlass.Float32(0.0)
                    if has_res != cutlass.Int32(0):
                        r0 = bf16_u16_to_f32(res_u16[rowA + cutlass.Int64(j * 8)])
                        r1 = bf16_u16_to_f32(res_u16[rowA + cutlass.Int64(j * 8 + 1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        acc[mi, n_base + j, 0], acc[mi, n_base + j, 1],
                        has_bias, b_reg[2 * j], b_reg[2 * j + 1], has_res, r0, r1, act_code,
                    )
                    pk = f32x2_to_bf16x2(v0, v1)
                    if cutlass.const_expr(j == 0):
                        p0 = pk
                    elif cutlass.const_expr(j == 1):
                        p1 = pk
                    elif cutlass.const_expr(j == 2):
                        p2 = pk
                    else:
                        p3 = pk
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
            if rA < M:
                offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)

            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rB < M:
                rowB = cutlass.Int64(rB) * n64 + cutlass.Int64(c_tid)
                for j in cutlass.range_constexpr(4):
                    r0 = cutlass.Float32(0.0)
                    r1 = cutlass.Float32(0.0)
                    if has_res != cutlass.Int32(0):
                        r0 = bf16_u16_to_f32(res_u16[rowB + cutlass.Int64(j * 8)])
                        r1 = bf16_u16_to_f32(res_u16[rowB + cutlass.Int64(j * 8 + 1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        acc[mi, n_base + j, 2], acc[mi, n_base + j, 3],
                        has_bias, b_reg[2 * j], b_reg[2 * j + 1], has_res, r0, r1, act_code,
                    )
                    pk = f32x2_to_bf16x2(v0, v1)
                    if cutlass.const_expr(j == 0):
                        p0 = pk
                    elif cutlass.const_expr(j == 1):
                        p1 = pk
                    elif cutlass.const_expr(j == 2):
                        p2 = pk
                    else:
                        p3 = pk
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
            if rB < M:
                offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _epilogue_reg_quant_32cols_mi(
    acc: cute.Tensor,
    MI: cutlass.Constexpr[int],
    bias_u16: cute.Tensor,
    gQ_base: cutlass.Uint64,
    gSF_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier register-direct 1x32 MXFP8 quantized epilogue for MI x 4 ni."""
    has_epi = has_bias | act_code
    if has_epi == cutlass.Int32(0):
        for mi in cutlass.range_constexpr(MI):
            rA = m_base + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rA < M:
                p0 = f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1])
                p1 = f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1])
                p2 = f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1])
                p3 = f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1])
            _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rA, col_w, M, N, m_pad, tid)

            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rB < M:
                p0 = f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3])
                p1 = f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3])
                p2 = f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3])
                p3 = f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3])
            _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rB, col_w, M, N, m_pad, tid)
    else:
        c_tid = col_w + (tid << cutlass.Int32(1))
        b_reg = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        b_reg.fill(0.0)
        if has_bias != cutlass.Int32(0):
            for j in cutlass.range_constexpr(4):
                b_reg[2 * j] = bf16_u16_to_f32(bias_u16[c_tid + cutlass.Int32(j * 8)])
                b_reg[2 * j + 1] = bf16_u16_to_f32(bias_u16[c_tid + cutlass.Int32(j * 8 + 1)])
        for mi in cutlass.range_constexpr(MI):
            rA = m_base + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rA < M:
                for j in cutlass.range_constexpr(4):
                    v0, v1 = apply_dense_epilogue_pair(
                        acc[mi, j, 0], acc[mi, j, 1],
                        has_bias, b_reg[2 * j], b_reg[2 * j + 1],
                        cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                        act_code,
                    )
                    pk = f32x2_to_bf16x2(v0, v1)
                    if cutlass.const_expr(j == 0):
                        p0 = pk
                    elif cutlass.const_expr(j == 1):
                        p1 = pk
                    elif cutlass.const_expr(j == 2):
                        p2 = pk
                    else:
                        p3 = pk
            _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rA, col_w, M, N, m_pad, tid)

            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rB < M:
                for j in cutlass.range_constexpr(4):
                    v0, v1 = apply_dense_epilogue_pair(
                        acc[mi, j, 2], acc[mi, j, 3],
                        has_bias, b_reg[2 * j], b_reg[2 * j + 1],
                        cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                        act_code,
                    )
                    pk = f32x2_to_bf16x2(v0, v1)
                    if cutlass.const_expr(j == 0):
                        p0 = pk
                    elif cutlass.const_expr(j == 1):
                        p1 = pk
                    elif cutlass.const_expr(j == 2):
                        p2 = pk
                    else:
                        p3 = pk
            _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rB, col_w, M, N, m_pad, tid)


@cute.jit
def _epilogue_reg_bf16_32x64(
    acc: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier BF16 epilogue for 32x64 (16 rows x 32 cols/warp, 2D acc[4, 4])."""
    has_epi = has_bias | has_res | act_code
    lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
    n64 = cutlass.Int64(N)
    rA = m_base + group
    rB = rA + cutlass.Int32(8)
    if has_epi == cutlass.Int32(0):
        o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[0, 0], acc[0, 1]),
            f32x2_to_bf16x2(acc[1, 0], acc[1, 1]),
            f32x2_to_bf16x2(acc[2, 0], acc[2, 1]),
            f32x2_to_bf16x2(acc[3, 0], acc[3, 1]),
            tid,
        )
        if rA < M:
            offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
        o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[0, 2], acc[0, 3]),
            f32x2_to_bf16x2(acc[1, 2], acc[1, 3]),
            f32x2_to_bf16x2(acc[2, 2], acc[2, 3]),
            f32x2_to_bf16x2(acc[3, 2], acc[3, 3]),
            tid,
        )
        if rB < M:
            offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)
    else:
        c_tid = col_w + (tid << cutlass.Int32(1))
        b_reg = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        b_reg.fill(0.0)
        if has_bias != cutlass.Int32(0):
            for j in cutlass.range_constexpr(4):
                b_reg[2 * j] = bf16_u16_to_f32(bias_u16[c_tid + cutlass.Int32(j * 8)])
                b_reg[2 * j + 1] = bf16_u16_to_f32(bias_u16[c_tid + cutlass.Int32(j * 8 + 1)])
        p0 = cutlass.Uint32(0)
        p1 = cutlass.Uint32(0)
        p2 = cutlass.Uint32(0)
        p3 = cutlass.Uint32(0)
        if rA < M:
            rowA = cutlass.Int64(rA) * n64 + cutlass.Int64(c_tid)
            for j in cutlass.range_constexpr(4):
                r0 = cutlass.Float32(0.0)
                r1 = cutlass.Float32(0.0)
                if has_res != cutlass.Int32(0):
                    r0 = bf16_u16_to_f32(res_u16[rowA + cutlass.Int64(j * 8)])
                    r1 = bf16_u16_to_f32(res_u16[rowA + cutlass.Int64(j * 8 + 1)])
                v0, v1 = apply_dense_epilogue_pair(
                    acc[j, 0], acc[j, 1],
                    has_bias, b_reg[2 * j], b_reg[2 * j + 1], has_res, r0, r1, act_code,
                )
                pk = f32x2_to_bf16x2(v0, v1)
                if cutlass.const_expr(j == 0):
                    p0 = pk
                elif cutlass.const_expr(j == 1):
                    p1 = pk
                elif cutlass.const_expr(j == 2):
                    p2 = pk
                else:
                    p3 = pk
        o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
        if rA < M:
            offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)

        p0 = cutlass.Uint32(0)
        p1 = cutlass.Uint32(0)
        p2 = cutlass.Uint32(0)
        p3 = cutlass.Uint32(0)
        if rB < M:
            rowB = cutlass.Int64(rB) * n64 + cutlass.Int64(c_tid)
            for j in cutlass.range_constexpr(4):
                r0 = cutlass.Float32(0.0)
                r1 = cutlass.Float32(0.0)
                if has_res != cutlass.Int32(0):
                    r0 = bf16_u16_to_f32(res_u16[rowB + cutlass.Int64(j * 8)])
                    r1 = bf16_u16_to_f32(res_u16[rowB + cutlass.Int64(j * 8 + 1)])
                v0, v1 = apply_dense_epilogue_pair(
                    acc[j, 2], acc[j, 3],
                    has_bias, b_reg[2 * j], b_reg[2 * j + 1], has_res, r0, r1, act_code,
                )
                pk = f32x2_to_bf16x2(v0, v1)
                if cutlass.const_expr(j == 0):
                    p0 = pk
                elif cutlass.const_expr(j == 1):
                    p1 = pk
                elif cutlass.const_expr(j == 2):
                    p2 = pk
                else:
                    p3 = pk
        o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
        if rB < M:
            offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _epilogue_reg_quant_32x64(
    acc: cute.Tensor,
    bias_u16: cute.Tensor,
    gQ_base: cutlass.Uint64,
    gSF_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier register-direct 1x32 MXFP8 quantized epilogue for 32x64 (2D acc[4, 4])."""
    has_epi = has_bias | act_code
    rA = m_base + group
    rB = rA + cutlass.Int32(8)
    if has_epi == cutlass.Int32(0):
        p0 = cutlass.Uint32(0)
        p1 = cutlass.Uint32(0)
        p2 = cutlass.Uint32(0)
        p3 = cutlass.Uint32(0)
        if rA < M:
            p0 = f32x2_to_bf16x2(acc[0, 0], acc[0, 1])
            p1 = f32x2_to_bf16x2(acc[1, 0], acc[1, 1])
            p2 = f32x2_to_bf16x2(acc[2, 0], acc[2, 1])
            p3 = f32x2_to_bf16x2(acc[3, 0], acc[3, 1])
        _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rA, col_w, M, N, m_pad, tid)

        p0 = cutlass.Uint32(0)
        p1 = cutlass.Uint32(0)
        p2 = cutlass.Uint32(0)
        p3 = cutlass.Uint32(0)
        if rB < M:
            p0 = f32x2_to_bf16x2(acc[0, 2], acc[0, 3])
            p1 = f32x2_to_bf16x2(acc[1, 2], acc[1, 3])
            p2 = f32x2_to_bf16x2(acc[2, 2], acc[2, 3])
            p3 = f32x2_to_bf16x2(acc[3, 2], acc[3, 3])
        _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rB, col_w, M, N, m_pad, tid)
    else:
        c_tid = col_w + (tid << cutlass.Int32(1))
        b_reg = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        b_reg.fill(0.0)
        if has_bias != cutlass.Int32(0):
            for j in cutlass.range_constexpr(4):
                b_reg[2 * j] = bf16_u16_to_f32(bias_u16[c_tid + cutlass.Int32(j * 8)])
                b_reg[2 * j + 1] = bf16_u16_to_f32(bias_u16[c_tid + cutlass.Int32(j * 8 + 1)])
        p0 = cutlass.Uint32(0)
        p1 = cutlass.Uint32(0)
        p2 = cutlass.Uint32(0)
        p3 = cutlass.Uint32(0)
        if rA < M:
            for j in cutlass.range_constexpr(4):
                v0, v1 = apply_dense_epilogue_pair(
                    acc[j, 0], acc[j, 1],
                    has_bias, b_reg[2 * j], b_reg[2 * j + 1],
                    cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                    act_code,
                )
                pk = f32x2_to_bf16x2(v0, v1)
                if cutlass.const_expr(j == 0):
                    p0 = pk
                elif cutlass.const_expr(j == 1):
                    p1 = pk
                elif cutlass.const_expr(j == 2):
                    p2 = pk
                else:
                    p3 = pk
        _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rA, col_w, M, N, m_pad, tid)

        p0 = cutlass.Uint32(0)
        p1 = cutlass.Uint32(0)
        p2 = cutlass.Uint32(0)
        p3 = cutlass.Uint32(0)
        if rB < M:
            for j in cutlass.range_constexpr(4):
                v0, v1 = apply_dense_epilogue_pair(
                    acc[j, 2], acc[j, 3],
                    has_bias, b_reg[2 * j], b_reg[2 * j + 1],
                    cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                    act_code,
                )
                pk = f32x2_to_bf16x2(v0, v1)
                if cutlass.const_expr(j == 0):
                    p0 = pk
                elif cutlass.const_expr(j == 1):
                    p1 = pk
                elif cutlass.const_expr(j == 2):
                    p2 = pk
                else:
                    p3 = pk
        _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rB, col_w, M, N, m_pad, tid)


@cute.jit
def _prefetch_bias_4x_u32(
    bias_u16: cute.Tensor,
    col_w: cutlass.Int32,
    tid: cutlass.Int32,
    has_bias: cutlass.Int32,
):
    """Prefetch 4 packed bf16x2 bias words (8 bf16) before mainloop to hide Cold-DRAM latency."""
    bw0 = cutlass.Uint32(0)
    bw1 = cutlass.Uint32(0)
    bw2 = cutlass.Uint32(0)
    bw3 = cutlass.Uint32(0)
    if has_bias != cutlass.Int32(0):
        c_tid = col_w + (tid << cutlass.Int32(1))
        g_b = cutlass.Uint64(bias_u16.iterator.toint())
        if (g_b & cutlass.Uint64(3)) == cutlass.Uint64(0):
            p_b = g_b + cutlass.Uint64(cutlass.Int64(c_tid) << cutlass.Int64(1))
            bw0 = ldg32_nc(p_b)
            bw1 = ldg32_nc(p_b + cutlass.Uint64(16))
            bw2 = ldg32_nc(p_b + cutlass.Uint64(32))
            bw3 = ldg32_nc(p_b + cutlass.Uint64(48))
        else:
            bw0 = cutlass.Uint32(bias_u16[c_tid]) | (cutlass.Uint32(bias_u16[c_tid + cutlass.Int32(1)]) << cutlass.Uint32(16))
            bw1 = cutlass.Uint32(bias_u16[c_tid + cutlass.Int32(8)]) | (cutlass.Uint32(bias_u16[c_tid + cutlass.Int32(9)]) << cutlass.Uint32(16))
            bw2 = cutlass.Uint32(bias_u16[c_tid + cutlass.Int32(16)]) | (cutlass.Uint32(bias_u16[c_tid + cutlass.Int32(17)]) << cutlass.Uint32(16))
            bw3 = cutlass.Uint32(bias_u16[c_tid + cutlass.Int32(24)]) | (cutlass.Uint32(bias_u16[c_tid + cutlass.Int32(25)]) << cutlass.Uint32(16))
    return bw0, bw1, bw2, bw3


@cute.jit
def _epilogue_reg_bf16_32cols_mi_pb(
    acc: cute.Tensor,
    MI: cutlass.Constexpr[int],
    n_base: cutlass.Constexpr[int],
    bw0: cutlass.Uint32,
    bw1: cutlass.Uint32,
    bw2: cutlass.Uint32,
    bw3: cutlass.Uint32,
    res_u16: cute.Tensor,
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier BF16 epilogue for MI x 4 ni using prologue-prefetched bias words."""
    if m_base < M:
        has_epi = has_bias | has_res | act_code
        lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
        n64 = cutlass.Int64(N)
        if has_epi == cutlass.Int32(0):
            for mi in cutlass.range_constexpr(MI):
                if m_base + cutlass.Int32(mi * 16) < M:
                    rA = m_base + cutlass.Int32(mi * 16) + group
                    rB = rA + cutlass.Int32(8)
                    o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(
                        f32x2_to_bf16x2(acc[mi, n_base, 0], acc[mi, n_base, 1]),
                        f32x2_to_bf16x2(acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1]),
                        f32x2_to_bf16x2(acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1]),
                        f32x2_to_bf16x2(acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1]),
                        tid,
                    )
                    if rA < M:
                        offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                        stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
                    o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(
                        f32x2_to_bf16x2(acc[mi, n_base, 2], acc[mi, n_base, 3]),
                        f32x2_to_bf16x2(acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3]),
                        f32x2_to_bf16x2(acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3]),
                        f32x2_to_bf16x2(acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3]),
                        tid,
                    )
                    if rB < M:
                        offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                        stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)
        else:
            c_tid = col_w + (tid << cutlass.Int32(1))
            b0, b1 = unpack_bf16x2_to_f32_pair(bw0)
            b2, b3 = unpack_bf16x2_to_f32_pair(bw1)
            b4, b5 = unpack_bf16x2_to_f32_pair(bw2)
            b6, b7 = unpack_bf16x2_to_f32_pair(bw3)
            b_reg = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
            b_reg[0], b_reg[1] = b0, b1
            b_reg[2], b_reg[3] = b2, b3
            b_reg[4], b_reg[5] = b4, b5
            b_reg[6], b_reg[7] = b6, b7
            for mi in cutlass.range_constexpr(MI):
                if m_base + cutlass.Int32(mi * 16) < M:
                    rA = m_base + cutlass.Int32(mi * 16) + group
                    rB = rA + cutlass.Int32(8)
                    p0 = cutlass.Uint32(0)
                    p1 = cutlass.Uint32(0)
                    p2 = cutlass.Uint32(0)
                    p3 = cutlass.Uint32(0)
                    if rA < M:
                        rowA = cutlass.Int64(rA) * n64 + cutlass.Int64(c_tid)
                        for j in cutlass.range_constexpr(4):
                            r0 = cutlass.Float32(0.0)
                            r1 = cutlass.Float32(0.0)
                            if has_res != cutlass.Int32(0):
                                r0 = bf16_u16_to_f32(res_u16[rowA + cutlass.Int64(j * 8)])
                                r1 = bf16_u16_to_f32(res_u16[rowA + cutlass.Int64(j * 8 + 1)])
                            v0, v1 = apply_dense_epilogue_pair(
                                acc[mi, n_base + j, 0], acc[mi, n_base + j, 1],
                                has_bias, b_reg[2 * j], b_reg[2 * j + 1], has_res, r0, r1, act_code,
                            )
                            pk = f32x2_to_bf16x2(v0, v1)
                            if cutlass.const_expr(j == 0):
                                p0 = pk
                            elif cutlass.const_expr(j == 1):
                                p1 = pk
                            elif cutlass.const_expr(j == 2):
                                p2 = pk
                            else:
                                p3 = pk
                    o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
                    if rA < M:
                        offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                        stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)

                    p0 = cutlass.Uint32(0)
                    p1 = cutlass.Uint32(0)
                    p2 = cutlass.Uint32(0)
                    p3 = cutlass.Uint32(0)
                    if rB < M:
                        rowB = cutlass.Int64(rB) * n64 + cutlass.Int64(c_tid)
                        for j in cutlass.range_constexpr(4):
                            r0 = cutlass.Float32(0.0)
                            r1 = cutlass.Float32(0.0)
                            if has_res != cutlass.Int32(0):
                                r0 = bf16_u16_to_f32(res_u16[rowB + cutlass.Int64(j * 8)])
                                r1 = bf16_u16_to_f32(res_u16[rowB + cutlass.Int64(j * 8 + 1)])
                            v0, v1 = apply_dense_epilogue_pair(
                                acc[mi, n_base + j, 2], acc[mi, n_base + j, 3],
                                has_bias, b_reg[2 * j], b_reg[2 * j + 1], has_res, r0, r1, act_code,
                            )
                            pk = f32x2_to_bf16x2(v0, v1)
                            if cutlass.const_expr(j == 0):
                                p0 = pk
                            elif cutlass.const_expr(j == 1):
                                p1 = pk
                            elif cutlass.const_expr(j == 2):
                                p2 = pk
                            else:
                                p3 = pk
                    o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
                    if rB < M:
                        offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                        stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _epilogue_reg_quant_32cols_mi_pb(
    acc: cute.Tensor,
    MI: cutlass.Constexpr[int],
    bw0: cutlass.Uint32,
    bw1: cutlass.Uint32,
    bw2: cutlass.Uint32,
    bw3: cutlass.Uint32,
    gQ_base: cutlass.Uint64,
    gSF_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM register-direct 1x32 MXFP8 quant epilogue using prologue-prefetched bias words."""
    if m_base < m_pad:
        has_epi = has_bias | act_code
        if has_epi == cutlass.Int32(0):
            for mi in cutlass.range_constexpr(MI):
                if m_base + cutlass.Int32(mi * 16) < m_pad:
                    rA = m_base + cutlass.Int32(mi * 16) + group
                    rB = rA + cutlass.Int32(8)
                    p0 = cutlass.Uint32(0)
                    p1 = cutlass.Uint32(0)
                    p2 = cutlass.Uint32(0)
                    p3 = cutlass.Uint32(0)
                    if rA < M:
                        p0 = f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1])
                        p1 = f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1])
                        p2 = f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1])
                        p3 = f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1])
                    _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rA, col_w, M, N, m_pad, tid)

                    p0 = cutlass.Uint32(0)
                    p1 = cutlass.Uint32(0)
                    p2 = cutlass.Uint32(0)
                    p3 = cutlass.Uint32(0)
                    if rB < M:
                        p0 = f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3])
                        p1 = f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3])
                        p2 = f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3])
                        p3 = f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3])
                    _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rB, col_w, M, N, m_pad, tid)
        else:
            b0, b1 = unpack_bf16x2_to_f32_pair(bw0)
            b2, b3 = unpack_bf16x2_to_f32_pair(bw1)
            b4, b5 = unpack_bf16x2_to_f32_pair(bw2)
            b6, b7 = unpack_bf16x2_to_f32_pair(bw3)
            b_reg = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
            b_reg[0], b_reg[1] = b0, b1
            b_reg[2], b_reg[3] = b2, b3
            b_reg[4], b_reg[5] = b4, b5
            b_reg[6], b_reg[7] = b6, b7
            for mi in cutlass.range_constexpr(MI):
                if m_base + cutlass.Int32(mi * 16) < m_pad:
                    rA = m_base + cutlass.Int32(mi * 16) + group
                    rB = rA + cutlass.Int32(8)
                    p0 = cutlass.Uint32(0)
                    p1 = cutlass.Uint32(0)
                    p2 = cutlass.Uint32(0)
                    p3 = cutlass.Uint32(0)
                    if rA < M:
                        for j in cutlass.range_constexpr(4):
                            v0, v1 = apply_dense_epilogue_pair(
                                acc[mi, j, 0], acc[mi, j, 1],
                                has_bias, b_reg[2 * j], b_reg[2 * j + 1],
                                cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                                act_code,
                            )
                            pk = f32x2_to_bf16x2(v0, v1)
                            if cutlass.const_expr(j == 0):
                                p0 = pk
                            elif cutlass.const_expr(j == 1):
                                p1 = pk
                            elif cutlass.const_expr(j == 2):
                                p2 = pk
                            else:
                                p3 = pk
                    _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rA, col_w, M, N, m_pad, tid)

                    p0 = cutlass.Uint32(0)
                    p1 = cutlass.Uint32(0)
                    p2 = cutlass.Uint32(0)
                    p3 = cutlass.Uint32(0)
                    if rB < M:
                        for j in cutlass.range_constexpr(4):
                            v0, v1 = apply_dense_epilogue_pair(
                                acc[mi, j, 2], acc[mi, j, 3],
                                has_bias, b_reg[2 * j], b_reg[2 * j + 1],
                                cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                                act_code,
                            )
                            pk = f32x2_to_bf16x2(v0, v1)
                            if cutlass.const_expr(j == 0):
                                p0 = pk
                            elif cutlass.const_expr(j == 1):
                                p1 = pk
                            elif cutlass.const_expr(j == 2):
                                p2 = pk
                            else:
                                p3 = pk
                    _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rB, col_w, M, N, m_pad, tid)


@cute.jit
def _epilogue_reg_bf16_32x64_pb(
    acc: cute.Tensor,
    bw0: cutlass.Uint32,
    bw1: cutlass.Uint32,
    bw2: cutlass.Uint32,
    bw3: cutlass.Uint32,
    res_u16: cute.Tensor,
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier BF16 epilogue for 16 rows x 32 cols/warp using prefetched bias words."""
    if m_base < M:
        has_epi = has_bias | has_res | act_code
        lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
        n64 = cutlass.Int64(N)
        rA = m_base + group
        rB = rA + cutlass.Int32(8)
        if has_epi == cutlass.Int32(0):
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(
                f32x2_to_bf16x2(acc[0, 0], acc[0, 1]),
                f32x2_to_bf16x2(acc[1, 0], acc[1, 1]),
                f32x2_to_bf16x2(acc[2, 0], acc[2, 1]),
                f32x2_to_bf16x2(acc[3, 0], acc[3, 1]),
                tid,
            )
            if rA < M:
                offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(
                f32x2_to_bf16x2(acc[0, 2], acc[0, 3]),
                f32x2_to_bf16x2(acc[1, 2], acc[1, 3]),
                f32x2_to_bf16x2(acc[2, 2], acc[2, 3]),
                f32x2_to_bf16x2(acc[3, 2], acc[3, 3]),
                tid,
            )
            if rB < M:
                offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)
        else:
            c_tid = col_w + (tid << cutlass.Int32(1))
            b0, b1 = unpack_bf16x2_to_f32_pair(bw0)
            b2, b3 = unpack_bf16x2_to_f32_pair(bw1)
            b4, b5 = unpack_bf16x2_to_f32_pair(bw2)
            b6, b7 = unpack_bf16x2_to_f32_pair(bw3)
            b_reg = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
            b_reg[0], b_reg[1] = b0, b1
            b_reg[2], b_reg[3] = b2, b3
            b_reg[4], b_reg[5] = b4, b5
            b_reg[6], b_reg[7] = b6, b7
            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rA < M:
                rowA = cutlass.Int64(rA) * n64 + cutlass.Int64(c_tid)
                for j in cutlass.range_constexpr(4):
                    r0 = cutlass.Float32(0.0)
                    r1 = cutlass.Float32(0.0)
                    if has_res != cutlass.Int32(0):
                        r0 = bf16_u16_to_f32(res_u16[rowA + cutlass.Int64(j * 8)])
                        r1 = bf16_u16_to_f32(res_u16[rowA + cutlass.Int64(j * 8 + 1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        acc[j, 0], acc[j, 1],
                        has_bias, b_reg[2 * j], b_reg[2 * j + 1], has_res, r0, r1, act_code,
                    )
                    pk = f32x2_to_bf16x2(v0, v1)
                    if cutlass.const_expr(j == 0):
                        p0 = pk
                    elif cutlass.const_expr(j == 1):
                        p1 = pk
                    elif cutlass.const_expr(j == 2):
                        p2 = pk
                    else:
                        p3 = pk
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
            if rA < M:
                offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)

            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rB < M:
                rowB = cutlass.Int64(rB) * n64 + cutlass.Int64(c_tid)
                for j in cutlass.range_constexpr(4):
                    r0 = cutlass.Float32(0.0)
                    r1 = cutlass.Float32(0.0)
                    if has_res != cutlass.Int32(0):
                        r0 = bf16_u16_to_f32(res_u16[rowB + cutlass.Int64(j * 8)])
                        r1 = bf16_u16_to_f32(res_u16[rowB + cutlass.Int64(j * 8 + 1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        acc[j, 2], acc[j, 3],
                        has_bias, b_reg[2 * j], b_reg[2 * j + 1], has_res, r0, r1, act_code,
                    )
                    pk = f32x2_to_bf16x2(v0, v1)
                    if cutlass.const_expr(j == 0):
                        p0 = pk
                    elif cutlass.const_expr(j == 1):
                        p1 = pk
                    elif cutlass.const_expr(j == 2):
                        p2 = pk
                    else:
                        p3 = pk
            o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
            if rB < M:
                offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _epilogue_reg_quant_32x64_pb(
    acc: cute.Tensor,
    bw0: cutlass.Uint32,
    bw1: cutlass.Uint32,
    bw2: cutlass.Uint32,
    bw3: cutlass.Uint32,
    gQ_base: cutlass.Uint64,
    gSF_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM register-direct 1x32 MXFP8 quant epilogue for 16 rows x 32 cols/warp using prefetched bias words."""
    if m_base < m_pad:
        has_epi = has_bias | act_code
        rA = m_base + group
        rB = rA + cutlass.Int32(8)
        if has_epi == cutlass.Int32(0):
            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rA < M:
                p0 = f32x2_to_bf16x2(acc[0, 0], acc[0, 1])
                p1 = f32x2_to_bf16x2(acc[1, 0], acc[1, 1])
                p2 = f32x2_to_bf16x2(acc[2, 0], acc[2, 1])
                p3 = f32x2_to_bf16x2(acc[3, 0], acc[3, 1])
            _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rA, col_w, M, N, m_pad, tid)

            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rB < M:
                p0 = f32x2_to_bf16x2(acc[0, 2], acc[0, 3])
                p1 = f32x2_to_bf16x2(acc[1, 2], acc[1, 3])
                p2 = f32x2_to_bf16x2(acc[2, 2], acc[2, 3])
                p3 = f32x2_to_bf16x2(acc[3, 2], acc[3, 3])
            _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rB, col_w, M, N, m_pad, tid)
        else:
            b0, b1 = unpack_bf16x2_to_f32_pair(bw0)
            b2, b3 = unpack_bf16x2_to_f32_pair(bw1)
            b4, b5 = unpack_bf16x2_to_f32_pair(bw2)
            b6, b7 = unpack_bf16x2_to_f32_pair(bw3)
            b_reg = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
            b_reg[0], b_reg[1] = b0, b1
            b_reg[2], b_reg[3] = b2, b3
            b_reg[4], b_reg[5] = b4, b5
            b_reg[6], b_reg[7] = b6, b7
            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rA < M:
                for j in cutlass.range_constexpr(4):
                    v0, v1 = apply_dense_epilogue_pair(
                        acc[j, 0], acc[j, 1],
                        has_bias, b_reg[2 * j], b_reg[2 * j + 1],
                        cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                        act_code,
                    )
                    pk = f32x2_to_bf16x2(v0, v1)
                    if cutlass.const_expr(j == 0):
                        p0 = pk
                    elif cutlass.const_expr(j == 1):
                        p1 = pk
                    elif cutlass.const_expr(j == 2):
                        p2 = pk
                    else:
                        p3 = pk
            _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rA, col_w, M, N, m_pad, tid)

            p0 = cutlass.Uint32(0)
            p1 = cutlass.Uint32(0)
            p2 = cutlass.Uint32(0)
            p3 = cutlass.Uint32(0)
            if rB < M:
                for j in cutlass.range_constexpr(4):
                    v0, v1 = apply_dense_epilogue_pair(
                        acc[j, 2], acc[j, 3],
                        has_bias, b_reg[2 * j], b_reg[2 * j + 1],
                        cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                        act_code,
                    )
                    pk = f32x2_to_bf16x2(v0, v1)
                    if cutlass.const_expr(j == 0):
                        p0 = pk
                    elif cutlass.const_expr(j == 1):
                        p1 = pk
                    elif cutlass.const_expr(j == 2):
                        p2 = pk
                    else:
                        p3 = pk
            _quant_row_bf16x8_store(p0, p1, p2, p3, gQ_base, gSF_base, rB, col_w, M, N, m_pad, tid)


# =============================================================================
# Shared MMA Row Helpers
# =============================================================================

@cute.jit
def _mma_row4_128(
    acc: cute.Tensor,
    mi: int,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    b1_1: cutlass.Uint32,
    b2_0: cutlass.Uint32,
    b2_1: cutlass.Uint32,
    b3_0: cutlass.Uint32,
    b3_1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    byte_sel: int,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 0, 0], acc[mi, 0, 1], acc[mi, 0, 2], acc[mi, 0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, byte_sel, byte_sel,
    )
    acc[mi, 0, 0] = r0
    acc[mi, 0, 1] = r1
    acc[mi, 0, 2] = r2
    acc[mi, 0, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 1, 0], acc[mi, 1, 1], acc[mi, 1, 2], acc[mi, 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, byte_sel, byte_sel,
    )
    acc[mi, 1, 0] = r0
    acc[mi, 1, 1] = r1
    acc[mi, 1, 2] = r2
    acc[mi, 1, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 2, 0], acc[mi, 2, 1], acc[mi, 2, 2], acc[mi, 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, byte_sel, byte_sel,
    )
    acc[mi, 2, 0] = r0
    acc[mi, 2, 1] = r1
    acc[mi, 2, 2] = r2
    acc[mi, 2, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 3, 0], acc[mi, 3, 1], acc[mi, 3, 2], acc[mi, 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, byte_sel, byte_sel,
    )
    acc[mi, 3, 0] = r0
    acc[mi, 3, 1] = r1
    acc[mi, 3, 2] = r2
    acc[mi, 3, 3] = r3


@cute.jit
def _mma_row4_1d(
    acc: cute.Tensor,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    b1_1: cutlass.Uint32,
    b2_0: cutlass.Uint32,
    b2_1: cutlass.Uint32,
    b3_0: cutlass.Uint32,
    b3_1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    byte_sel: int,
):
    """4-wide ni=0..3 MMA helper for single-M-tile warps (BM=32 -> 16 rows/warp)."""
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, byte_sel, byte_sel,
    )
    acc[0, 0] = r0
    acc[0, 1] = r1
    acc[0, 2] = r2
    acc[0, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, byte_sel, byte_sel,
    )
    acc[1, 0] = r0
    acc[1, 1] = r1
    acc[1, 2] = r2
    acc[1, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[2, 0], acc[2, 1], acc[2, 2], acc[2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, byte_sel, byte_sel,
    )
    acc[2, 0] = r0
    acc[2, 1] = r1
    acc[2, 2] = r2
    acc[2, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[3, 0], acc[3, 1], acc[3, 2], acc[3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, byte_sel, byte_sel,
    )
    acc[3, 0] = r0
    acc[3, 1] = r1
    acc[3, 2] = r2
    acc[3, 3] = r3


# =============================================================================
# PART 2: BM=64, BN=64, BK=64 4-Stage WS 2D TMA Mainloop (32.8 KiB, 2 CTAs/SM!)
# =============================================================================

@cute.jit
def _mxfp8_compute_stage_64x64_k64(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
    b_lo: int,
    b_hi: int,
):
    """Compute one BK=64 stage (16 QMMA.SF.16832/warp) over Swizzle<2,4,3> 64x64 SMEM."""
    ldA_off1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB_off1 = ldB_off0 ^ cutlass.Uint32(32)

    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(1024))

    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_lo)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off1)

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_lo)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off1 + cutlass.Uint32(1024))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off1)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off1 + cutlass.Uint32(1024))

    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_hi)

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_hi)


@cute.jit
def _mxfp8_ws_tma_producer_64x64_4stage(
    tma_a,
    mA_tma: cute.Tensor,
    tma_b,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    sA0: cute.Tensor,
    sB0: cute.Tensor,
    sA1: cute.Tensor,
    sB1: cute.Tensor,
    sA2: cute.Tensor,
    sB2: cute.Tensor,
    sA3: cute.Tensor,
    sB3: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr,
    mbar_full_1_ptr,
    mbar_full_2_ptr,
    mbar_full_3_ptr,
    mbar_full_0: cutlass.Uint32,
    mbar_full_1: cutlass.Uint32,
    mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32,
    mbar_empty_1: cutlass.Uint32,
    mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32,
    tm: cutlass.Int32,
    tn: cutlass.Int32,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    kp_start: cutlass.Int32,
    kp_end: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warp 4 (lane 0) 4-stage 2D TMA A/B + 1D bulk TMA scale producer for BM=BN=BK=64 (33.9 KiB)."""
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (64, 64), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (64, 64), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tAsA1, _ = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tAsA2, _ = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tAsA3, _ = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA3, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tBsB0, tBgB = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )
        tBsB1, _ = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )
        tBsB2, _ = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )
        tBsB3, _ = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB3, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )

        sa_rows = min_i32(cutlass.Int32(64), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(256)
        tx_ab = cutlass.Uint32(8192)
        tx_sf = cutlass.Uint32(8192 + 256) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp_start) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2)
        )
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2)
        )
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(256)
        sf1_a = sf_base + cutlass.Uint32(512)
        sf1_b = sf_base + cutlass.Uint32(768)

        empty_parity = cutlass.Int32(1)
        kp = kp_start
        while kp + cutlass.Int32(1) < kp_end:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)

            k2 = k0 + cutlass.Int32(2)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_sf)
            cute.copy(tma_a, tAgA[(None, k2)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, k2)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_2)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k3 = k0 + cutlass.Int32(3)
            mbarrier_wait_u32(mbar_empty_3, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_3, tx_ab)
            cute.copy(tma_a, tAgA[(None, k3)], tAsA3, tma_bar_ptr=mbar_full_3_ptr)
            cute.copy(tma_b, tBgB[(None, k3)], tBsB3, tma_bar_ptr=mbar_full_3_ptr)

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(2)

        if kp < kp_end:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)


@cute.jit
def _mxfp8_ws_tma_consumer_64x64_4stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32,
    mbar_full_1: cutlass.Uint32,
    mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32,
    mbar_empty_1: cutlass.Uint32,
    mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32,
    kp_start: cutlass.Int32,
    kp_end: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..3 (2x2 layout, 32x32/warp) 4-stage BK=64 consumer with 1D bulk TMA scales in SMEM."""
    warp_m = warp_id >> cutlass.Int32(1)
    warp_n = warp_id & cutlass.Int32(1)

    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(256 + (lb_row << cutlass.Int32(2)))

    # Exact Swizzle<2,4,3> bank-conflict-free ldmatrix.x4 base offsets for (64, 64)
    a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ ((a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldB_off0 = cutlass.Uint32(4096 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(8192)
    st2 = smem_base + cutlass.Uint32(16384)
    st3 = smem_base + cutlass.Uint32(24576)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(512) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(512) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = kp_start
    while kp + cutlass.Int32(1) < kp_end:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_64x64_k64(
            st0, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1,
        )
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_64x64_k64(
            st1, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3,
        )

        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf1_a)
        sfa1 = lds32(sf1_a + cutlass.Uint32(64))
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_64x64_k64(
            st2, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc, 0, 1,
        )
        mbarrier_wait_u32(mbar_full_3, full_parity)
        _mxfp8_compute_stage_64x64_k64(
            st3, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_3, acc, 2, 3,
        )

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(2)

    if kp < kp_end:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_64x64_k64(
            st0, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1,
        )
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_64x64_k64(
            st1, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3,
        )

    return acc


# =============================================================================
# PART 3: BM=32, BN=64, BK=64 6-Stage WS 2D TMA Mainloop (37.0 KiB, 2 CTAs/SM!)
# =============================================================================

@cute.jit
def _mxfp8_compute_stage_32x64_k64(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
    b_lo: int,
    b_hi: int,
):
    """Compute one BK=64 stage (8 QMMA.SF.16832/warp) over Swizzle<2,4,3> 32x64 SMEM."""
    ldA_off1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB_off1 = ldB_off0 ^ cutlass.Uint32(32)

    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(1024))

    _mma_row4_1d(acc, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                 sfa0, sfb0, sfb1, sfb2, sfb3, b_lo)

    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off1)
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off1)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off1 + cutlass.Uint32(1024))

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_1d(acc, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                 sfa0, sfb0, sfb1, sfb2, sfb3, b_hi)


@cute.jit
def _mxfp8_ws_tma_producer_32x64_6stage(
    tma_a,
    mA_tma: cute.Tensor,
    tma_b,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    sA0: cute.Tensor,
    sB0: cute.Tensor,
    sA1: cute.Tensor,
    sB1: cute.Tensor,
    sA2: cute.Tensor,
    sB2: cute.Tensor,
    sA3: cute.Tensor,
    sB3: cute.Tensor,
    sA4: cute.Tensor,
    sB4: cute.Tensor,
    sA5: cute.Tensor,
    sB5: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr,
    mbar_full_1_ptr,
    mbar_full_2_ptr,
    mbar_full_3_ptr,
    mbar_full_4_ptr,
    mbar_full_5_ptr,
    mbar_full_0: cutlass.Uint32,
    mbar_full_1: cutlass.Uint32,
    mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32,
    mbar_full_4: cutlass.Uint32,
    mbar_full_5: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32,
    mbar_empty_1: cutlass.Uint32,
    mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32,
    mbar_empty_4: cutlass.Uint32,
    mbar_empty_5: cutlass.Uint32,
    tm: cutlass.Int32,
    tn: cutlass.Int32,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    total_kp: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warp 4 (lane 0) 6-stage 2D TMA A/B + 1D bulk TMA scale producer for BM=32, BN=64, BK=64 (38.1 KiB)."""
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (32, 64), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (64, 64), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tAsA1, _ = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tAsA2, _ = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tAsA3, _ = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA3, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tAsA4, _ = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA4, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tAsA5, _ = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA5, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tBsB0, tBgB = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )
        tBsB1, _ = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )
        tBsB2, _ = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )
        tBsB3, _ = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB3, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )
        tBsB4, _ = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB4, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )
        tBsB5, _ = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB5, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )

        sa_rows = min_i32(cutlass.Int32(32), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(256)
        tx_ab = cutlass.Uint32(6144)
        tx_sf = cutlass.Uint32(6144 + 256) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(128)
        sf1_a = sf_base + cutlass.Uint32(384)
        sf1_b = sf_base + cutlass.Uint32(512)
        sf2_a = sf_base + cutlass.Uint32(768)
        sf2_b = sf_base + cutlass.Uint32(896)

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(2) < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)

            k2 = k0 + cutlass.Int32(2)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_sf)
            cute.copy(tma_a, tAgA[(None, k2)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, k2)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_2)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k3 = k0 + cutlass.Int32(3)
            mbarrier_wait_u32(mbar_empty_3, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_3, tx_ab)
            cute.copy(tma_a, tAgA[(None, k3)], tAsA3, tma_bar_ptr=mbar_full_3_ptr)
            cute.copy(tma_b, tBgB[(None, k3)], tBsB3, tma_bar_ptr=mbar_full_3_ptr)

            k4 = k0 + cutlass.Int32(4)
            mbarrier_wait_u32(mbar_empty_4, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_4, tx_sf)
            cute.copy(tma_a, tAgA[(None, k4)], tAsA4, tma_bar_ptr=mbar_full_4_ptr)
            cute.copy(tma_b, tBgB[(None, k4)], tBsB4, tma_bar_ptr=mbar_full_4_ptr)
            cp_async_bulk_1d(sf2_a, gSA_p, sa_bytes, mbar_full_4)
            cp_async_bulk_1d(sf2_b, gSB_p, sb_bytes, mbar_full_4)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k5 = k0 + cutlass.Int32(5)
            mbarrier_wait_u32(mbar_empty_5, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_5, tx_ab)
            cute.copy(tma_a, tAgA[(None, k5)], tAsA5, tma_bar_ptr=mbar_full_5_ptr)
            cute.copy(tma_b, tBgB[(None, k5)], tBsB5, tma_bar_ptr=mbar_full_5_ptr)

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(3)

        if kp < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            kp = kp + cutlass.Int32(1)

        if kp < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_2)

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_3, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_3, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA3, tma_bar_ptr=mbar_full_3_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB3, tma_bar_ptr=mbar_full_3_ptr)


@cute.jit
def _mxfp8_ws_tma_consumer_32x64_6stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32,
    mbar_full_1: cutlass.Uint32,
    mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32,
    mbar_full_4: cutlass.Uint32,
    mbar_full_5: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32,
    mbar_empty_1: cutlass.Uint32,
    mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32,
    mbar_empty_4: cutlass.Uint32,
    mbar_empty_5: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..3 (2x2 layout, 16x32/warp -> 16 FP32 acc/thread) 6-stage BK=64 consumer with SMEM TMA scales."""
    warp_m = warp_id >> cutlass.Int32(1)
    warp_n = warp_id & cutlass.Int32(1)

    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(4)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(128 + (lb_row << cutlass.Int32(2)))

    a_row0 = (warp_m << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ ((a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldB_off0 = cutlass.Uint32(2048 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(6144)
    st2 = smem_base + cutlass.Uint32(12288)
    st3 = smem_base + cutlass.Uint32(18432)
    st4 = smem_base + cutlass.Uint32(24576)
    st5 = smem_base + cutlass.Uint32(30720)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(384) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(384) + sf_b_off
    sf2_a = sf_base + cutlass.Uint32(768) + sf_a_off
    sf2_b = sf_base + cutlass.Uint32(768) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(2) < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st0, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_32x64_k64(st1, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3)

        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf1_a)
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st2, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_3, full_parity)
        _mxfp8_compute_stage_32x64_k64(st3, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_3, acc, 2, 3)

        mbarrier_wait_u32(mbar_full_4, full_parity)
        sfa0 = lds32(sf2_a)
        sfb0 = lds32(sf2_b)
        sfb1 = lds32(sf2_b + cutlass.Uint32(32))
        sfb2 = lds32(sf2_b + cutlass.Uint32(64))
        sfb3 = lds32(sf2_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st4, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_4, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_5, full_parity)
        _mxfp8_compute_stage_32x64_k64(st5, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_5, acc, 2, 3)

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(3)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st0, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_32x64_k64(st1, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3)
        kp = kp + cutlass.Int32(1)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf1_a)
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st2, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_3, full_parity)
        _mxfp8_compute_stage_32x64_k64(st3, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_3, acc, 2, 3)

    return acc


# =============================================================================
# 3. dense_mxfp8_bf16_64x64_sm120 (4-stage WS 2D TMA 64x64x64 + 1D TMA scales -> BF16)
# =============================================================================

@cute.kernel
def _dense_mxfp8_bf16_64x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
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
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    s_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1024,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(32768)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_64x64_4stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3,
            tm, tn, m0, n0, N, m_pad, cutlass.Int32(0), total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_64x64_4stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3,
            cutlass.Int32(0), total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32cols_mi_pb(
            acc, 2, 0, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_64x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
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
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    s_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (64, 64),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (64, 64),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_64x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_64x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_64x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    s_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1024,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(32768)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_64x64_4stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3,
            tm, tn, m0, n0, N, m_pad, cutlass.Int32(0), total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_64x64_4stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3,
            cutlass.Int32(0), total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32cols_mi_pb(
            acc, 2, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_64x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (64, 64),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (64, 64),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_64x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_64x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 4. dense_mxfp8_bf16_32x64_sm120 (6-stage WS 2D TMA 32x64x64 + 1D TMA scales -> BF16)
# =============================================================================

@cute.kernel
def _dense_mxfp8_bf16_32x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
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
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1152,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(36864)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_4_ptr = s_mbar_f4.iterator
    mbar_full_5_ptr = s_mbar_f5.iterator
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_32x64_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x64_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32x64_pb(
            acc, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_32x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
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
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 64),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 64),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_32x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1152,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(36864)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_4_ptr = s_mbar_f4.iterator
    mbar_full_5_ptr = s_mbar_f5.iterator
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_32x64_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x64_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32x64_pb(
            acc, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_32x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 64),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 64),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


# =============================================================================

# 4b. dense_mxfp8_bf16_32x64_bk128_sm120 (6-stage WS 2D TMA 32x64x128 + 1D TMA scales -> BF16)
# =============================================================================

@cute.kernel
def _dense_mxfp8_bf16_32x64_bk128_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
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
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_4_ptr = s_mbar_f4.iterator
    mbar_full_5_ptr = s_mbar_f5.iterator
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_32x64_bk128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x64_bk128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32x64_pb(
            acc, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_32x64_bk128_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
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
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 128),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_32x64_bk128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_32x64_bk128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_32x64_bk128_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_4_ptr = s_mbar_f4.iterator
    mbar_full_5_ptr = s_mbar_f5.iterator
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_32x64_bk128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x64_bk128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32x64_pb(
            acc, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_32x64_bk128_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 128),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_32x64_bk128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_32x64_bk128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 5. dense_mxfp8_splitk_sm120 (4-stage WS 2D TMA 64x64x64 -> BF16 partials)
#    & dense_mxfp8_splitk_32x64_sm120 (3-stage WS 2D TMA 32x64x128 -> BF16 partials)
# =============================================================================

@cute.kernel
def _dense_mxfp8_splitk_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    s_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1024,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(32768)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_2_ptr = s_mbar_f2.iterator
    mbar_full_3_ptr = s_mbar_f3.iterator
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(6)

    total_kp = K >> cutlass.Int32(7)
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_64x64_4stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3,
            tm, tn, m0, n0, N, m_pad, kp_start, kp_end, lane,
        )
    else:
        acc = _mxfp8_ws_tma_consumer_64x64_4stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3,
            kp_start, kp_end, warp_id, lane,
        )
        warp_m = warp_id >> cutlass.Int32(1)
        warp_n = warp_id & cutlass.Int32(1)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)
        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _store_splitk_partials_bf16_32cols_mi(
            acc, 2, gP_base, slice_base,
            m0 + (warp_m << cutlass.Int32(5)),
            n0 + (warp_n << cutlass.Int32(5)),
            M, N, group, tid,
        )


@cute.jit
def dense_mxfp8_splitk_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((64, 64), stride=(64, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (64, 64),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (64, 64),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_splitk_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_splitk_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_splitk_32x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    """3-stage WS 2D TMA 32x64x128 (38.1 KiB, 160 thr 2x2+1, 2 CTAs/SM) -> BF16 STG.128 partials."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1152,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(36864)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)

    total_kp = K >> cutlass.Int32(7)
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (32, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(32), m_pad - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(12288 + 256) + sa_bytes

            gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2))
            gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
            gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2))
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

            empty_parity = cutlass.Int32(1)
            kp = kp_start
            while kp + cutlass.Int32(2) < kp_end:
                _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_p, gSB_p, sa_bytes, tx_bytes, s_mbar_f0.iterator, mbar_full_0, mbar_empty_0, empty_parity, kp)
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
                _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_p, gSB_p, sa_bytes, tx_bytes, s_mbar_f1.iterator, mbar_full_1, mbar_empty_1, empty_parity, kp + cutlass.Int32(1))
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
                _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_p, gSB_p, sa_bytes, tx_bytes, s_mbar_f2.iterator, mbar_full_2, mbar_empty_2, empty_parity, kp + cutlass.Int32(2))
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
                empty_parity = empty_parity ^ cutlass.Int32(1)
                kp = kp + cutlass.Int32(3)
            if kp < kp_end:
                _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_p, gSB_p, sa_bytes, tx_bytes, s_mbar_f0.iterator, mbar_full_0, mbar_empty_0, empty_parity, kp)
                gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
            if kp < kp_end:
                _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_p, gSB_p, sa_bytes, tx_bytes, s_mbar_f1.iterator, mbar_full_1, mbar_empty_1, empty_parity, kp)
    else:
        warp_m = warp_id >> cutlass.Int32(1)
        warp_n = warp_id & cutlass.Int32(1)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
        acc.fill(0.0)

        la_row = (warp_m << cutlass.Int32(4)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = (warp_n << cutlass.Int32(5)) + group
        sf_a = sf_base + cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b = sf_base + cutlass.Uint32(128 + (lb_row << cutlass.Int32(2)))

        a_row0 = (warp_m << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(4096 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        full_parity = cutlass.Int32(0)
        kp = kp_start
        while kp + cutlass.Int32(2) < kp_end:
            _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_full_0, mbar_empty_0, full_parity, acc)
            _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(12288), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_full_1, mbar_empty_1, full_parity, acc)
            _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(24576), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_full_2, mbar_empty_2, full_parity, acc)
            full_parity = full_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(3)
        if kp < kp_end:
            _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_full_0, mbar_empty_0, full_parity, acc)
            kp = kp + cutlass.Int32(1)
        if kp < kp_end:
            _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(12288), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_full_1, mbar_empty_1, full_parity, acc)

        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _store_splitk_partials_bf16_32x64(
            acc, gP_base, slice_base,
            m0 + (warp_m << cutlass.Int32(4)),
            n0 + (warp_n << cutlass.Int32(5)),
            M, N, group, tid,
        )


@cute.jit
def dense_mxfp8_splitk_32x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 128),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_splitk_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_splitk_32x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 6. dense_splitk_reduce_bf16_sm120 (ldg128_nc + add.rn.f32x2 + stg128_u32 -> BF16)
# =============================================================================

@cute.kernel
def _dense_splitk_reduce_bf16_kernel(
    partials_f32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    mn = cutlass.Int64(M) * cutlass.Int64(N)
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    gP_base = cutlass.Uint64(partials_f32.iterator.toint())
    gD_base = cutlass.Uint64(D_u16.iterator.toint())
    has_epi = has_bias | has_res | act_code
    t = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    if (N & cutlass.Int32(7)) == cutlass.Int32(0):
        # 8-wide vectorized path: 2x ldg128_nc per split_k slice + 1x stg128_u32!
        mn_octs = mn >> cutlass.Int64(3)
        mn_bytes = cutlass.Uint64(mn << cutlass.Int64(2))
        while t < mn_octs:
            idx = t << cutlass.Int64(3)
            p_ptr = gP_base + cutlass.Uint64(idx << cutlass.Int64(2))
            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            acc2 = cutlass.Float32(0.0)
            acc3 = cutlass.Float32(0.0)
            acc4 = cutlass.Float32(0.0)
            acc5 = cutlass.Float32(0.0)
            acc6 = cutlass.Float32(0.0)
            acc7 = cutlass.Float32(0.0)
            s = cutlass.Int32(0)
            while s < split_k:
                u0, u1, u2, u3 = ldg128_nc(p_ptr)
                u4, u5, u6, u7 = ldg128_nc(p_ptr + cutlass.Uint64(16))
                acc0, acc1 = add_rn_f32x2(acc0, acc1, u32_as_float(u0), u32_as_float(u1))
                acc2, acc3 = add_rn_f32x2(acc2, acc3, u32_as_float(u2), u32_as_float(u3))
                acc4, acc5 = add_rn_f32x2(acc4, acc5, u32_as_float(u4), u32_as_float(u5))
                acc6, acc7 = add_rn_f32x2(acc6, acc7, u32_as_float(u6), u32_as_float(u7))
                p_ptr = p_ptr + mn_bytes
                s = s + cutlass.Int32(1)

            if has_epi != cutlass.Int32(0):
                col = cutlass.Int32(0)
                if has_bias != cutlass.Int32(0):
                    col = cutlass.Int32(idx % cutlass.Int64(N))
                b0 = cutlass.Float32(0.0)
                b1 = cutlass.Float32(0.0)
                b2 = cutlass.Float32(0.0)
                b3 = cutlass.Float32(0.0)
                b4 = cutlass.Float32(0.0)
                b5 = cutlass.Float32(0.0)
                b6 = cutlass.Float32(0.0)
                b7 = cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    b0 = bf16_u16_to_f32(bias_u16[col])
                    b1 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(1)])
                    b2 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(2)])
                    b3 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(3)])
                    b4 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(4)])
                    b5 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(5)])
                    b6 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(6)])
                    b7 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(7)])
                r0 = cutlass.Float32(0.0)
                r1 = cutlass.Float32(0.0)
                r2 = cutlass.Float32(0.0)
                r3 = cutlass.Float32(0.0)
                r4 = cutlass.Float32(0.0)
                r5 = cutlass.Float32(0.0)
                r6 = cutlass.Float32(0.0)
                r7 = cutlass.Float32(0.0)
                if has_res != cutlass.Int32(0):
                    r0 = bf16_u16_to_f32(res_u16[idx])
                    r1 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(1)])
                    r2 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(2)])
                    r3 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(3)])
                    r4 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(4)])
                    r5 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(5)])
                    r6 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(6)])
                    r7 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(7)])
                acc0, acc1 = apply_dense_epilogue_pair(acc0, acc1, has_bias, b0, b1, has_res, r0, r1, act_code)
                acc2, acc3 = apply_dense_epilogue_pair(acc2, acc3, has_bias, b2, b3, has_res, r2, r3, act_code)
                acc4, acc5 = apply_dense_epilogue_pair(acc4, acc5, has_bias, b4, b5, has_res, r4, r5, act_code)
                acc6, acc7 = apply_dense_epilogue_pair(acc6, acc7, has_bias, b6, b7, has_res, r6, r7, act_code)

            p0 = f32x2_to_bf16x2(acc0, acc1)
            p1 = f32x2_to_bf16x2(acc2, acc3)
            p2 = f32x2_to_bf16x2(acc4, acc5)
            p3 = f32x2_to_bf16x2(acc6, acc7)
            stg128_u32(gD_base + cutlass.Uint64(idx << cutlass.Int64(1)), p0, p1, p2, p3)
            t = t + stride
    elif (N & cutlass.Int32(1)) == cutlass.Int32(0):
        mn_pairs = mn >> cutlass.Int64(1)
        while t < mn_pairs:
            idx = t << cutlass.Int64(1)
            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            s = cutlass.Int32(0)
            while s < split_k:
                p_off = cutlass.Int64(s) * mn + idx
                acc0 = add_rn_f32(acc0, partials_f32[p_off])
                acc1 = add_rn_f32(acc1, partials_f32[p_off + cutlass.Int64(1)])
                s = s + cutlass.Int32(1)

            if has_epi != cutlass.Int32(0):
                b0 = cutlass.Float32(0.0)
                b1 = cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    col = cutlass.Int32(idx % cutlass.Int64(N))
                    b0 = bf16_u16_to_f32(bias_u16[col])
                    b1 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(1)])
                r0 = cutlass.Float32(0.0)
                r1 = cutlass.Float32(0.0)
                if has_res != cutlass.Int32(0):
                    r0 = bf16_u16_to_f32(res_u16[idx])
                    r1 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(1)])
                acc0, acc1 = apply_dense_epilogue_pair(acc0, acc1, has_bias, b0, b1, has_res, r0, r1, act_code)

            _stg32_u32(gD_base + cutlass.Uint64(idx << cutlass.Int64(1)), f32x2_to_bf16x2(acc0, acc1))
            t = t + stride
    else:
        while t < mn:
            acc0 = cutlass.Float32(0.0)
            s = cutlass.Int32(0)
            while s < split_k:
                acc0 = add_rn_f32(acc0, partials_f32[cutlass.Int64(s) * mn + t])
                s = s + cutlass.Int32(1)
            if has_epi != cutlass.Int32(0):
                b0 = cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    col = cutlass.Int32(t % cutlass.Int64(N))
                    b0 = bf16_u16_to_f32(bias_u16[col])
                r0 = cutlass.Float32(0.0)
                if has_res != cutlass.Int32(0):
                    r0 = bf16_u16_to_f32(res_u16[t])
                acc0, _ = apply_dense_epilogue_pair(
                    acc0, cutlass.Float32(0.0),
                    has_bias, b0, cutlass.Float32(0.0),
                    has_res, r0, cutlass.Float32(0.0),
                    act_code,
                )
            D_u16[t] = f32_to_bf16_u16(acc0)
            t = t + stride


@cute.jit
def dense_splitk_reduce_bf16_sm120(
    partials_f32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_splitk_reduce_bf16_kernel(
            partials_f32, bias_u16, res_u16, D_u16,
            M, N, split_k, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _dense_splitk_reduce_bf16_kernel(
            partials_f32, bias_u16, res_u16, D_u16,
            M, N, split_k, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 7. dense_splitk_reduce_quant_sm120 (ldg128_nc + 2-wide epi + RN_bf16 + quant)
# =============================================================================

@cute.kernel
def _dense_splitk_reduce_quant_kernel(
    partials_f32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    mn = cutlass.Int64(M) * cutlass.Int64(N)
    mn_bytes = cutlass.Uint64(mn << cutlass.Int64(2))
    total_chunks = cutlass.Int64(m_pad) * cutlass.Int64(N >> cutlass.Int32(3))
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    gP_base = cutlass.Uint64(partials_f32.iterator.toint())
    gQ_base = cutlass.Uint64(out_q_u8.iterator.toint())
    has_epi = has_bias | act_code
    t_base = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx & ~cutlass.Int32(31))

    while t_base < total_chunks:
        t = t_base + cutlass.Int64(lane)
        in_range = t < total_chunks
        e = t << cutlass.Int64(3)
        m = cutlass.Int32(0)
        n = cutlass.Int32(0)
        if in_range:
            m = cutlass.Int32(e // cutlass.Int64(N))
            n = cutlass.Int32(e - cutlass.Int64(m) * cutlass.Int64(N))

        f0 = cutlass.Float32(0.0)
        f1 = cutlass.Float32(0.0)
        f2 = cutlass.Float32(0.0)
        f3 = cutlass.Float32(0.0)
        f4 = cutlass.Float32(0.0)
        f5 = cutlass.Float32(0.0)
        f6 = cutlass.Float32(0.0)
        f7 = cutlass.Float32(0.0)

        if in_range and m < M:
            p_ptr = gP_base + cutlass.Uint64(e << cutlass.Int64(2))
            s = cutlass.Int32(0)
            while s < split_k:
                u0, u1, u2, u3 = ldg128_nc(p_ptr)
                u4, u5, u6, u7 = ldg128_nc(p_ptr + cutlass.Uint64(16))
                f0, f1 = add_rn_f32x2(f0, f1, u32_as_float(u0), u32_as_float(u1))
                f2, f3 = add_rn_f32x2(f2, f3, u32_as_float(u2), u32_as_float(u3))
                f4, f5 = add_rn_f32x2(f4, f5, u32_as_float(u4), u32_as_float(u5))
                f6, f7 = add_rn_f32x2(f6, f7, u32_as_float(u6), u32_as_float(u7))
                p_ptr = p_ptr + mn_bytes
                s = s + cutlass.Int32(1)
            if has_epi != cutlass.Int32(0):
                b0, b1 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                b2, b3 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                b4, b5 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                b6, b7 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    b0 = bf16_u16_to_f32(bias_u16[n])
                    b1 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(1)])
                    b2 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(2)])
                    b3 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(3)])
                    b4 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(4)])
                    b5 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(5)])
                    b6 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(6)])
                    b7 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(7)])
                z0 = cutlass.Float32(0.0)
                zi = cutlass.Int32(0)
                f0, f1 = apply_dense_epilogue_pair(f0, f1, has_bias, b0, b1, zi, z0, z0, act_code)
                f2, f3 = apply_dense_epilogue_pair(f2, f3, has_bias, b2, b3, zi, z0, z0, act_code)
                f4, f5 = apply_dense_epilogue_pair(f4, f5, has_bias, b4, b5, zi, z0, z0, act_code)
                f6, f7 = apply_dense_epilogue_pair(f6, f7, has_bias, b6, b7, zi, z0, z0, act_code)
            f0, f1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(f0, f1))
            f2, f3 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(f2, f3))
            f4, f5 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(f4, f5))
            f6, f7 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(f6, f7))

        sync_warp()
        c0, c1, byte_v = quantize_8f32_to_fp8x8(f0, f1, f2, f3, f4, f5, f6, f7)
        if in_range and m < M:
            stg64_u32(gQ_base + cutlass.Uint64(e), c0, c1)
        sync_warp()
        word = gather_scale_word_16lanes(byte_v)
        if in_range and (lane & cutlass.Int32(15)) == cutlass.Int32(0):
            kp = cutlass.Int64(n >> cutlass.Int32(7))
            sf_val = cutlass.Int32(0)
            if m < M:
                sf_val = cutlass.Int32(word)
            out_sf_i32[kp * cutlass.Int64(m_pad) + cutlass.Int64(m)] = sf_val
        t_base = t_base + stride


@cute.jit
def dense_splitk_reduce_quant_sm120(
    partials_f32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_splitk_reduce_quant_kernel(
            partials_f32, bias_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, has_bias, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _dense_splitk_reduce_quant_kernel(
            partials_f32, bias_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, has_bias, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 8. dense_splitk_reduce_rmsnorm_sm120 (S1-D: split-K reduce + residual add + RMSNorm [+ BF16] + 1x32 MXFP8 quant)
# =============================================================================
#
# One CTA per output row (grid = m_pad rows; rows >= M only zero their scale words), N / 8 threads, thread t owns the
# columns [8t, 8t + 8). Bit-for-bit the composition of today's two kernels on the same row:
#   1. dense_splitk_reduce_bf16_sm120 (section 6): acc = 0; acc += partials[s] for s = 0..split_k-1 (add.rn), y =
#      RN_bf16(acc);
#   2. keel's rmsnorm_quantize_kernel<1, true, kOffset, kWriteBf16> (keel kernels/fso/fso_api.cu:718-814), which keel's
#      V2 backend runs after the projection today: s = RN_bf16(y + r) written back to the residual; per thread
#      part = (((0 + t0) + t1) + t2) + t3 with t_p = RN(s_2p^2 + s_2p+1^2) computed as FMUL(s_2p+1, s_2p+1) then
#      FFMA(s_2p, s_2p, .) (keel's SASS; the operand assignment matters only for subnormal squares); warp butterfly
#      16..1, cross-warp butterfly over lanes < N/256 (other lanes +0.0); inv = rsqrt.approx.f32(div.rn(tot, N) + eps)
#      (no .ftz); out = RN_bf16(RN(RN(s * inv) * g)), g = RN(1 + w) when is_offset else w; the 1x32 UE8M0 quantizer
#      on the bf16-rounded out (quantize_8f32_to_fp8x8: same bits as keel's keel_fp8_quant::quantize_8_elems<1>).
# Every fp32 operation is an explicit .rn PTX instruction (no contraction, no packed f32x2 in the sum of squares:
# ptxas contracts mul.rn.f32x2 + add.rn.f32x2 into FFMA2). N must be a multiple of 256 (whole warps in the quantizer
# shuffles) and N / 8 <= 512; the route (select_dense_norm_route_sm120) only takes N in {2048, 2560}.

@dsl_user_op
def _ldg128_coherent(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """16-byte coherent global load (ld.global.v4.u32, not .nc): the residual is read and then written in place."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _fma_rn_f32(a: cutlass.Float32, b: cutlass.Float32, c: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """fma.rn.f32 a * b + c (one rounding)."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c).ir_value(loc=loc, ip=ip),
        ],
        "fma.rn.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _rsqrt_approx_f32(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """rsqrt.approx.f32 without .ftz (what nvcc emits for rsqrtf without -ftz: MUFU.RSQ + subnormal scaling)."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "rsqrt.approx.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@cute.jit
def _rms_res_pair(y_pair: cutlass.Uint32, r_pair: cutlass.Uint32):
    """s = RN_bf16(y + r) for one bf16x2 pair; returns (s_pair_u32, s_lo_f32, s_hi_f32)."""
    y0, y1 = unpack_bf16x2_to_f32_pair(y_pair)
    r0, r1 = unpack_bf16x2_to_f32_pair(r_pair)
    s_pair = f32x2_to_bf16x2(add_rn_f32(y0, r0), add_rn_f32(y1, r1))
    s0, s1 = unpack_bf16x2_to_f32_pair(s_pair)
    return s_pair, s0, s1


@cute.jit
def _rms_sq_pair(s0: cutlass.Float32, s1: cutlass.Float32) -> cutlass.Float32:
    """t = RN(s0^2 + s1^2) as keel's SASS computes it: FMUL(s1, s1), then FFMA(s0, s0, .)."""
    return _fma_rn_f32(s0, s0, mul_rn_f32(s1, s1))


@cute.jit
def _rms_out_pair(
    s0: cutlass.Float32,
    s1: cutlass.Float32,
    w_pair: cutlass.Uint32,
    inv: cutlass.Float32,
    is_offset: cutlass.Int32,
) -> cutlass.Uint32:
    """out = RN_bf16(RN(RN(s * inv) * g)) for one pair, g = RN(1 + w) when is_offset else w."""
    w0, w1 = unpack_bf16x2_to_f32_pair(w_pair)
    g0 = w0
    g1 = w1
    if is_offset != cutlass.Int32(0):
        g0 = add_rn_f32(cutlass.Float32(1.0), w0)
        g1 = add_rn_f32(cutlass.Float32(1.0), w1)
    return f32x2_to_bf16x2(mul_rn_f32(mul_rn_f32(s0, inv), g0), mul_rn_f32(mul_rn_f32(s1, inv), g1))


@cute.kernel
def _dense_splitk_reduce_rmsnorm_kernel(
    partials_f32: cute.Tensor,
    res_u16: cute.Tensor,
    norm_w_u16: cute.Tensor,
    out_bf16_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    is_offset: cutlass.Int32,
    write_bf16: cutlass.Int32,
    eps: cutlass.Float32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)
    nwarps = N >> cutlass.Int32(8)

    smem = cutlass.utils.SmemAllocator()
    s_warp = smem.allocate_tensor(cutlass.Float32, cute.make_layout((16,)), byte_alignment=16)

    col0 = cutlass.Int64(tidx) << cutlass.Int64(3)
    # Static RMSNorm weight: read before griddepcontrol.wait (keel's norm kernel does the same; it is never written
    # by the producer grid).
    w0 = cutlass.Uint32(0)
    w1 = cutlass.Uint32(0)
    w2 = cutlass.Uint32(0)
    w3 = cutlass.Uint32(0)
    if row < M:
        w0, w1, w2, w3 = ldg128_nc(cutlass.Uint64(norm_w_u16.iterator.toint()) + cutlass.Uint64(col0 << cutlass.Int64(1)))
    # Wait for the split-K GEMM, then release the next kernel right away (as keel's norm kernel does): it reads our
    # outputs only after its own griddepcontrol.wait, i.e. after this grid completed.
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    if row >= M:
        if (tidx & cutlass.Int32(15)) == cutlass.Int32(0):
            out_sf_i32[cutlass.Int64(tidx >> cutlass.Int32(4)) * cutlass.Int64(m_pad) + cutlass.Int64(row)] = cutlass.Int32(0)
    else:
        mn = cutlass.Int64(M) * cutlass.Int64(N)
        mn_bytes = cutlass.Uint64(mn << cutlass.Int64(2))
        e = cutlass.Int64(row) * cutlass.Int64(N) + col0
        # Phase 1 (registers): the split-K sum in ascending s from +0.0, as dense_splitk_reduce_bf16_sm120.
        p_ptr = cutlass.Uint64(partials_f32.iterator.toint()) + cutlass.Uint64(e << cutlass.Int64(2))
        acc0 = cutlass.Float32(0.0)
        acc1 = cutlass.Float32(0.0)
        acc2 = cutlass.Float32(0.0)
        acc3 = cutlass.Float32(0.0)
        acc4 = cutlass.Float32(0.0)
        acc5 = cutlass.Float32(0.0)
        acc6 = cutlass.Float32(0.0)
        acc7 = cutlass.Float32(0.0)
        s = cutlass.Int32(0)
        while s < split_k:
            u0, u1, u2, u3 = ldg128_nc(p_ptr)
            u4, u5, u6, u7 = ldg128_nc(p_ptr + cutlass.Uint64(16))
            acc0, acc1 = add_rn_f32x2(acc0, acc1, u32_as_float(u0), u32_as_float(u1))
            acc2, acc3 = add_rn_f32x2(acc2, acc3, u32_as_float(u2), u32_as_float(u3))
            acc4, acc5 = add_rn_f32x2(acc4, acc5, u32_as_float(u4), u32_as_float(u5))
            acc6, acc7 = add_rn_f32x2(acc6, acc7, u32_as_float(u6), u32_as_float(u7))
            p_ptr = p_ptr + mn_bytes
            s = s + cutlass.Int32(1)
        y0 = f32x2_to_bf16x2(acc0, acc1)
        y1 = f32x2_to_bf16x2(acc2, acc3)
        y2 = f32x2_to_bf16x2(acc4, acc5)
        y3 = f32x2_to_bf16x2(acc6, acc7)

        # Phase 2 (registers): residual add, written back in place; per-thread sum of squares.
        r_addr = cutlass.Uint64(res_u16.iterator.toint()) + cutlass.Uint64(e << cutlass.Int64(1))
        r0, r1, r2, r3 = _ldg128_coherent(r_addr)
        sp0, x0, x1 = _rms_res_pair(y0, r0)
        sp1, x2, x3 = _rms_res_pair(y1, r1)
        sp2, x4, x5 = _rms_res_pair(y2, r2)
        sp3, x6, x7 = _rms_res_pair(y3, r3)
        stg128_u32(r_addr, sp0, sp1, sp2, sp3)
        part = add_rn_f32(cutlass.Float32(0.0), _rms_sq_pair(x0, x1))
        part = add_rn_f32(part, _rms_sq_pair(x2, x3))
        part = add_rn_f32(part, _rms_sq_pair(x4, x5))
        part = add_rn_f32(part, _rms_sq_pair(x6, x7))

        # Phase 3 (shuffles + 10 floats of smem): warp butterfly, then the same butterfly over the warp sums.
        part = add_rn_f32(part, shfl_bfly_f32(part, cutlass.Int32(16)))
        part = add_rn_f32(part, shfl_bfly_f32(part, cutlass.Int32(8)))
        part = add_rn_f32(part, shfl_bfly_f32(part, cutlass.Int32(4)))
        part = add_rn_f32(part, shfl_bfly_f32(part, cutlass.Int32(2)))
        part = add_rn_f32(part, shfl_bfly_f32(part, cutlass.Int32(1)))
        if lane == cutlass.Int32(0):
            s_warp[warp] = part
        cute.arch.barrier()
        tot = cutlass.Float32(0.0)
        if lane < nwarps:
            tot = s_warp[lane]
        tot = add_rn_f32(tot, shfl_bfly_f32(tot, cutlass.Int32(16)))
        tot = add_rn_f32(tot, shfl_bfly_f32(tot, cutlass.Int32(8)))
        tot = add_rn_f32(tot, shfl_bfly_f32(tot, cutlass.Int32(4)))
        tot = add_rn_f32(tot, shfl_bfly_f32(tot, cutlass.Int32(2)))
        tot = add_rn_f32(tot, shfl_bfly_f32(tot, cutlass.Int32(1)))

        # Phase 4 (registers): inv_rms and the normalized bf16 row slice.
        inv = _rsqrt_approx_f32(add_rn_f32(div_rn_f32(tot, cutlass.Float32(N)), eps))
        o0 = _rms_out_pair(x0, x1, w0, inv, is_offset)
        o1 = _rms_out_pair(x2, x3, w1, inv, is_offset)
        o2 = _rms_out_pair(x4, x5, w2, inv, is_offset)
        o3 = _rms_out_pair(x6, x7, w3, inv, is_offset)
        if write_bf16 != cutlass.Int32(0):
            stg128_u32(cutlass.Uint64(out_bf16_u16.iterator.toint()) + cutlass.Uint64(e << cutlass.Int64(1)), o0, o1, o2, o3)

        # Phase 5: 1x32 UE8M0 MXFP8 quant of the bf16-rounded output (4 lanes = one 32-element block), int32 scale
        # words M-fastest [N/128][m_pad] (lane & 15 == 0 owns the word of its 128 columns).
        q0, q1 = unpack_bf16x2_to_f32_pair(o0)
        q2, q3 = unpack_bf16x2_to_f32_pair(o1)
        q4, q5 = unpack_bf16x2_to_f32_pair(o2)
        q6, q7 = unpack_bf16x2_to_f32_pair(o3)
        c0, c1, byte_v = quantize_8f32_to_fp8x8(q0, q1, q2, q3, q4, q5, q6, q7)
        stg64_u32(cutlass.Uint64(out_q_u8.iterator.toint()) + cutlass.Uint64(e), c0, c1)
        word = gather_scale_word_16lanes(byte_v)
        if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
            out_sf_i32[cutlass.Int64(tidx >> cutlass.Int32(4)) * cutlass.Int64(m_pad) + cutlass.Int64(row)] = cutlass.Int32(word)


@cute.jit
def dense_splitk_reduce_rmsnorm_sm120(
    partials_f32: cute.Tensor,
    res_u16: cute.Tensor,
    norm_w_u16: cute.Tensor,
    out_bf16_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    is_offset: cutlass.Int32,
    write_bf16: cutlass.Int32,
    grid_x: cutlass.Int32,
    eps: cutlass.Float32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_splitk_reduce_rmsnorm_kernel(
            partials_f32, res_u16, norm_w_u16, out_bf16_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, is_offset, write_bf16, eps, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[N >> cutlass.Int32(3), 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _dense_splitk_reduce_rmsnorm_kernel(
            partials_f32, res_u16, norm_w_u16, out_bf16_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, is_offset, write_bf16, eps, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[N >> cutlass.Int32(3), 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# PART 4: BM=128, BN=64, BK=128 2-Stage WS 2D TMA + 1D TMA Scales (50.7 KiB)
# =============================================================================

@cute.jit
def _mxfp8_compute_stage_128x64_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """Compute one BK=128 stage (32 QMMA.SF.16832/warp) over Swizzle<3,4,3> 128x64 SMEM."""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa0, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, k32, k32,
        )
        acc[1, 0, 0] = r0
        acc[1, 0, 1] = r1
        acc[1, 0, 2] = r2
        acc[1, 0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, k32, k32,
        )
        acc[1, 1, 0] = r0
        acc[1, 1, 1] = r1
        acc[1, 1, 2] = r2
        acc[1, 1, 3] = r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 2, 0], acc[1, 2, 1], acc[1, 2, 2], acc[1, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa1, sfb2, k32, k32,
        )
        acc[1, 2, 0] = r0
        acc[1, 2, 1] = r1
        acc[1, 2, 2] = r2
        acc[1, 2, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 3, 0], acc[1, 3, 1], acc[1, 3, 2], acc[1, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa1, sfb3, k32, k32,
        )
        acc[1, 3, 0] = r0
        acc[1, 3, 1] = r1
        acc[1, 3, 2] = r2
        acc[1, 3, 3] = r3

        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, 3)

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, 3)


@cute.jit
def _mxfp8_ws_tma_producer_128x64_2stage(
    tma_a,
    mA_tma: cute.Tensor,
    tma_b,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    sA0: cute.Tensor,
    sB0: cute.Tensor,
    sA1: cute.Tensor,
    sB1: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr,
    mbar_full_1_ptr,
    mbar_full_0: cutlass.Uint32,
    mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32,
    mbar_empty_1: cutlass.Uint32,
    tm: cutlass.Int32,
    tn: cutlass.Int32,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    kp_start: cutlass.Int32,
    kp_end: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warp 8 (lane 0) 2-stage 2D TMA A/B + 1D bulk TMA scale producer for BM=128, BN=64, BK=128."""
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tAsA1, _ = cpasync.tma_partition(
            tma_a, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2),
        )
        tBsB0, tBgB = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )
        tBsB1, _ = cpasync.tma_partition(
            tma_b, cutlass.Int32(0), cute.make_layout(1),
            cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2),
        )

        sa_rows = min_i32(cutlass.Int32(128), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(256)
        tx_bytes = cutlass.Uint32(16384 + 8192 + 256) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp_start) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2)
        )
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2)
        )
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(512)
        sf1_a = sf_base + cutlass.Uint32(768)
        sf1_b = sf_base + cutlass.Uint32(1280)

        empty_parity = cutlass.Int32(1)
        kp = kp_start
        kp_even_end = kp_end - cutlass.Int32(1)
        while kp < kp_even_end:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            kp1 = kp + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, kp1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_1)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(2)

        if kp < kp_end:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)


@cute.jit
def _mxfp8_ws_tma_consumer_128x64_2stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32,
    mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32,
    mbar_empty_1: cutlass.Uint32,
    kp_start: cutlass.Int32,
    kp_end: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..7 (4x2 layout, 32x32/warp -> 32 FP32 acc/thread) 2-stage BK=128 consumer."""
    warp_m = warp_id >> cutlass.Int32(1)
    warp_n = warp_id & cutlass.Int32(1)

    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

    a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
    ldB_off0 = cutlass.Uint32(16384 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

    stage0_base = smem_base
    stage1_base = smem_base + cutlass.Uint32(24576)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(768) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(768) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = kp_start
    kp_even_end = kp_end - cutlass.Int32(1)
    while kp < kp_even_end:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(
            stage0_base, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

        mbarrier_wait_u32(mbar_full_1, full_parity)
        sfa0 = lds32(sf1_a)
        sfa1 = lds32(sf1_a + cutlass.Uint32(64))
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(
            stage1_base, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc,
        )

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(2)

    if kp < kp_end:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(
            stage0_base, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

    return acc


@cute.kernel
def _dense_mxfp8_bf16_128x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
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
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1536,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(49152)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_128x64_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, cutlass.Int32(0), total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_128x64_2stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            cutlass.Int32(0), total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32cols_mi_pb(
            acc, 2, 0, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_128x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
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
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (128, 128),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_128x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_128x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_128x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1536,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(49152)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_128x64_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, cutlass.Int32(0), total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_128x64_2stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            cutlass.Int32(0), total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32cols_mi_pb(
            acc, 2, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_128x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (128, 128),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_128x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_128x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# PART 5 (Round 4): Persistent Continuous-Ring Hybrid Stream-K WS-TMA Engines
#   - Zero-SMEM Register Epilogue (_transpose_4x4_bf16x2_u32 + STG.128)
#   - Continuous cross-tile TMA ring (ZERO drain between tiles/slices!)
#   - Deadlock-free Reverse-CTA Hybrid Stream-K + self-resetting flags
#   - dense_mxfp8_bf16_sm120:         9-warp 128x128x128 2-stage (67.6 KiB, 1D TMA scales)
#   - dense_mxfp8_bf16_256x128_sm120: 8-warp 256x128x64  3-stage (78.6 KiB, 1D TMA scales, 4.0 QMMA/LDSM)
# =============================================================================

@cute.jit
def _mma_row4_160(
    acc: cute.Tensor,
    mi: int,
    n_base: int,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    b1_1: cutlass.Uint32,
    b2_0: cutlass.Uint32,
    b2_1: cutlass.Uint32,
    b3_0: cutlass.Uint32,
    b3_1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    byte_sel: int,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base, 0], acc[mi, n_base, 1], acc[mi, n_base, 2], acc[mi, n_base, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, byte_sel, byte_sel,
    )
    acc[mi, n_base, 0] = r0
    acc[mi, n_base, 1] = r1
    acc[mi, n_base, 2] = r2
    acc[mi, n_base, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1], acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, byte_sel, byte_sel,
    )
    acc[mi, n_base + 1, 0] = r0
    acc[mi, n_base + 1, 1] = r1
    acc[mi, n_base + 1, 2] = r2
    acc[mi, n_base + 1, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1], acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, byte_sel, byte_sel,
    )
    acc[mi, n_base + 2, 0] = r0
    acc[mi, n_base + 2, 1] = r1
    acc[mi, n_base + 2, 2] = r2
    acc[mi, n_base + 2, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1], acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, byte_sel, byte_sel,
    )
    acc[mi, n_base + 3, 0] = r0
    acc[mi, n_base + 3, 1] = r1
    acc[mi, n_base + 3, 2] = r2
    acc[mi, n_base + 3, 3] = r3


@dsl_user_op
def _st_release_gpu_u32(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
    """GPU-scope release store of 32-bit flag (publishes preceding CTA global stores)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_gpu_u32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    """GPU-scope acquire load of 32-bit flag."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.acquire.gpu.global.u32 $0, [$1];",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _stg128_f32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Coalesced 128-bit (v4.f32) global store for Stream-K partials."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg128_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """Coalesced coherent 128-bit (v4.f32) global load for Stream-K partials."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@cute.jit
def _sk_store_partials(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    gF_base: cutlass.Uint64,
    bidx: cutlass.Int32,
    tidx: cutlass.Int32,
    NI: cutlass.Constexpr[int],
):
    """Write peer CTA's partial FP32 acc to partials[bidx] and release-signal flags[bidx] = 1."""
    slot_bytes = cutlass.Int64(4 * NI * 256 * 16)
    base = gP_base + cutlass.Uint64(cutlass.Int64(bidx) * slot_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
    for mi in cutlass.range_constexpr(4):
        for ni in cutlass.range_constexpr(NI):
            off = cutlass.Uint64((mi * NI + ni) * 4096)
            _stg128_f32(base + off, acc[mi, ni, 0], acc[mi, ni, 1], acc[mi, ni, 2], acc[mi, ni, 3])
    named_barrier_sync(1, 256)
    if tidx == cutlass.Int32(0):
        _st_release_gpu_u32(gF_base + cutlass.Uint64(cutlass.Int64(bidx) << cutlass.Int64(2)), cutlass.Uint32(1))


@cute.jit
def _sk_reduce_peers(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    gF_base: cutlass.Uint64,
    grid_x: cutlass.Int32,
    rank: cutlass.Int32,
    iter_end: cutlass.Int32,
    tile_iter_end: cutlass.Int32,
    base_iters: cutlass.Int32,
    extra: cutlass.Int32,
    tidx: cutlass.Int32,
    NI: cutlass.Constexpr[int],
):
    """Owner CTA waits for strictly lower-bidx peers in ascending kp order and reduces partials deterministically."""
    slot_bytes = cutlass.Int64(4 * NI * 256 * 16)
    mi_end = min_i32(cutlass.Int32(4), grid_x + cutlass.Int32(4))
    peer_iter = iter_end
    peer_rank = rank + cutlass.Int32(1)
    while peer_iter < tile_iter_end:
        peer_bidx = (grid_x - cutlass.Int32(1)) - peer_rank
        if tidx == cutlass.Int32(0):
            f_addr = gF_base + cutlass.Uint64(cutlass.Int64(peer_bidx) << cutlass.Int64(2))
            ready = cutlass.Uint32(0)
            while ready == cutlass.Uint32(0):
                ready = _ld_acquire_gpu_u32(f_addr)
        named_barrier_sync(1, 256)
        base = gP_base + cutlass.Uint64(cutlass.Int64(peer_bidx) * slot_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
        mi_r = cutlass.Int32(0)
        while mi_r < mi_end:
            if mi_r == cutlass.Int32(0):
                for ni in cutlass.range_constexpr(NI):
                    p0, p1, p2, p3 = _ldg128_f32(base + cutlass.Uint64(ni * 4096))
                    acc[0, ni, 0], acc[0, ni, 1] = add_rn_f32x2(acc[0, ni, 0], acc[0, ni, 1], p0, p1)
                    acc[0, ni, 2], acc[0, ni, 3] = add_rn_f32x2(acc[0, ni, 2], acc[0, ni, 3], p2, p3)
            elif mi_r == cutlass.Int32(1):
                for ni in cutlass.range_constexpr(NI):
                    p0, p1, p2, p3 = _ldg128_f32(base + cutlass.Uint64((NI + ni) * 4096))
                    acc[1, ni, 0], acc[1, ni, 1] = add_rn_f32x2(acc[1, ni, 0], acc[1, ni, 1], p0, p1)
                    acc[1, ni, 2], acc[1, ni, 3] = add_rn_f32x2(acc[1, ni, 2], acc[1, ni, 3], p2, p3)
            elif mi_r == cutlass.Int32(2):
                for ni in cutlass.range_constexpr(NI):
                    p0, p1, p2, p3 = _ldg128_f32(base + cutlass.Uint64((2 * NI + ni) * 4096))
                    acc[2, ni, 0], acc[2, ni, 1] = add_rn_f32x2(acc[2, ni, 0], acc[2, ni, 1], p0, p1)
                    acc[2, ni, 2], acc[2, ni, 3] = add_rn_f32x2(acc[2, ni, 2], acc[2, ni, 3], p2, p3)
            else:
                for ni in cutlass.range_constexpr(NI):
                    p0, p1, p2, p3 = _ldg128_f32(base + cutlass.Uint64((3 * NI + ni) * 4096))
                    acc[3, ni, 0], acc[3, ni, 1] = add_rn_f32x2(acc[3, ni, 0], acc[3, ni, 1], p0, p1)
                    acc[3, ni, 2], acc[3, ni, 3] = add_rn_f32x2(acc[3, ni, 2], acc[3, ni, 3], p2, p3)
            mi_r = mi_r + cutlass.Int32(1)
        named_barrier_sync(1, 256)
        if tidx == cutlass.Int32(0):
            _st_release_gpu_u32(gF_base + cutlass.Uint64(cutlass.Int64(peer_bidx) << cutlass.Int64(2)), cutlass.Uint32(0))
        peer_len = base_iters
        if peer_rank < extra:
            peer_len = base_iters + cutlass.Int32(1)
        peer_iter = peer_iter + peer_len
        peer_rank = peer_rank + cutlass.Int32(1)


@cute.jit
def _sk_decode_cta_range(
    sk_tiles: cutlass.Int32,
    total_kp: cutlass.Int32,
    gdim: cutlass.Int32,
    rank: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
):
    """Decode CTA Stream-K slice (iter_start, iter_end, base_eff, extra_eff) from packed args.

    sk_p0 == 0: uniform split of [0, sk_tiles * total_kp) across gdim CTAs.
    sk_p0 > 0:  tile-boundary-aligned 2-region + tail partition (15-bit non-negative fields):
      nA = sk_p0 & 0x7FFF, cA = sk_p0 >> 15
      tA = sk_p1 & 0x7FFF, nB = sk_p1 >> 15
      cB = sk_p2 & 0x7FFF, tB = sk_p2 >> 15
      cR = sk_p3,          tR = sk_tiles - nA * tA - nB * tB
    Because every group starts and ends on an exact tile boundary, every split tile's peers
    lie strictly inside the owner's group and `_sk_reduce_peers` runs unmodified with
    `(base_eff = grp_base, extra_eff = grp_rank_start + grp_extra)`.
    """
    iter_start = cutlass.Int32(0)
    iter_end = cutlass.Int32(0)
    base_eff = cutlass.Int32(0)
    extra_eff = cutlass.Int32(0)
    if sk_tiles > cutlass.Int32(0):
        sk_iters = sk_tiles * total_kp
        if sk_p0 == cutlass.Int32(0):
            base_eff = sk_iters // gdim
            extra_eff = sk_iters - base_eff * gdim
            if rank < extra_eff:
                iter_start = rank * (base_eff + cutlass.Int32(1))
                iter_end = iter_start + base_eff + cutlass.Int32(1)
            else:
                iter_start = extra_eff * (base_eff + cutlass.Int32(1)) + (rank - extra_eff) * base_eff
                iter_end = iter_start + base_eff
        else:
            mask = cutlass.Int32(0x7FFF)
            nA = sk_p0 & mask
            cA = sk_p0 >> cutlass.Int32(15)
            tA = sk_p1 & mask
            nB = sk_p1 >> cutlass.Int32(15)
            cB = sk_p2 & mask
            tB = sk_p2 >> cutlass.Int32(15)
            cR = sk_p3

            c_a_tot = nA * cA
            c_ab_tot = c_a_tot + nB * cB
            c_act = c_ab_tot + cR
            if rank >= c_act:
                iter_start = sk_iters
                iter_end = sk_iters
            else:
                pos = cutlass.Int32(0)
                grp_rank_start = cutlass.Int32(0)
                grp_iter_start = cutlass.Int32(0)
                grp_w = cutlass.Int32(0)
                grp_c = cutlass.Int32(1)
                if rank < c_a_tot:
                    gid = rank // cA
                    pos = rank - gid * cA
                    grp_rank_start = gid * cA
                    grp_iter_start = gid * tA * total_kp
                    grp_w = tA * total_kp
                    grp_c = cA
                elif rank < c_ab_tot:
                    rB = rank - c_a_tot
                    gid = rB // cB
                    pos = rB - gid * cB
                    grp_rank_start = c_a_tot + gid * cB
                    grp_iter_start = (nA * tA + gid * tB) * total_kp
                    grp_w = tB * total_kp
                    grp_c = cB
                else:
                    pos = rank - c_ab_tot
                    grp_rank_start = c_ab_tot
                    tR = sk_tiles - nA * tA - nB * tB
                    grp_iter_start = (nA * tA + nB * tB) * total_kp
                    grp_w = tR * total_kp
                    grp_c = cR
                grp_base = grp_w // grp_c
                grp_extra = grp_w - grp_base * grp_c
                base_eff = grp_base
                extra_eff = grp_rank_start + grp_extra
                if pos < grp_extra:
                    iter_start = grp_iter_start + pos * (grp_base + cutlass.Int32(1))
                    iter_end = iter_start + grp_base + cutlass.Int32(1)
                else:
                    iter_start = (
                        grp_iter_start
                        + grp_extra * (grp_base + cutlass.Int32(1))
                        + (pos - grp_extra) * grp_base
                    )
                    iter_end = iter_start + grp_base
    return iter_start, iter_end, base_eff, extra_eff


@cute.jit
def _compute_stage_128x128_bk128_contig(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfa2: cutlass.Uint32,
    sfa3: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """64 QMMA.SF.16832/warp over contiguous-M (64 rows/warp) Swizzle<3,4,3> 128x128 stage; early mbar_empty!"""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        if cutlass.const_expr(k32 == 0):
            ldA_k = ldA_off0
        else:
            ldA_k = ldA_off0 ^ cutlass.Uint32(k32 * 32)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa0, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(4096))

        _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa1, sfb0, sfb1, sfb2, sfb3, k32)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(6144))

        _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa2, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 0, 0], acc[3, 0, 1], acc[3, 0, 2], acc[3, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa3, sfb0, k32, k32,
        )
        acc[3, 0, 0] = r0
        acc[3, 0, 1] = r1
        acc[3, 0, 2] = r2
        acc[3, 0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 1, 0], acc[3, 1, 1], acc[3, 1, 2], acc[3, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa3, sfb1, k32, k32,
        )
        acc[3, 1, 0] = r0
        acc[3, 1, 1] = r1
        acc[3, 1, 2] = r2
        acc[3, 1, 3] = r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 2, 0], acc[3, 2, 1], acc[3, 2, 2], acc[3, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa3, sfb2, k32, k32,
        )
        acc[3, 2, 0] = r0
        acc[3, 2, 1] = r1
        acc[3, 2, 2] = r2
        acc[3, 2, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 3, 0], acc[3, 3, 1], acc[3, 3, 2], acc[3, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa3, sfb3, k32, k32,
        )
        acc[3, 3, 0] = r0
        acc[3, 3, 1] = r1
        acc[3, 3, 2] = r2
        acc[3, 3, 3] = r3

        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, 3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, 3)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(6144))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4 (8 QMMAs early!)
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, 3)
    _mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, 3)


# --- 1. dense_mxfp8_bf16_sm120: Persistent Hybrid Stream-K 128x128x128 2-stage (9-warp, 1D TMA scales) ---

@cute.jit
def _p1_prod_slice(
    tma_a, mA_tma, tma_b, mB_tma,
    sA0, sB0, sA1, sB1,
    gSA_base: cutlass.Uint64, gSB_base: cutlass.Uint64,
    gSA_step: cutlass.Uint64, gSB_step: cutlass.Uint64,
    sf_base: cutlass.Uint32,
    mbar_f0_ptr, mbar_f1_ptr,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m_pad: cutlass.Int32, N: cutlass.Int32,
    kp_lo: cutlass.Int32, kp_hi: cutlass.Int32,
    stage: cutlass.Int32, empty_parity: cutlass.Int32,
):
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(7)
    gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
    gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
    tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
    tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
    tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
    tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

    sa_rows = min_i32(cutlass.Int32(128), m_pad - m0)
    sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
    tx_bytes = cutlass.Uint32(33280) + sa_bytes
    gSA_p = gSA_base + cutlass.Uint64((cutlass.Int64(kp_lo) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2))
    gSB_p = gSB_base + cutlass.Uint64((cutlass.Int64(kp_lo) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2))

    kp = kp_lo
    while kp < kp_hi:
        if stage == cutlass.Int32(0):
            mbarrier_wait_u32(mbar_e0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_f0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_f0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_f0_ptr)
            cp_async_bulk_1d(sf_base, gSA_p, sa_bytes, mbar_f0)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p, cutlass.Uint32(512), mbar_f0)
        else:
            mbarrier_wait_u32(mbar_e1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_f1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA1, tma_bar_ptr=mbar_f1_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB1, tma_bar_ptr=mbar_f1_ptr)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(1024), gSA_p, sa_bytes, mbar_f1)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(1536), gSB_p, cutlass.Uint32(512), mbar_f1)
        gSA_p = gSA_p + gSA_step
        gSB_p = gSB_p + gSB_step
        stage = stage ^ cutlass.Int32(1)
        if stage == cutlass.Int32(0):
            empty_parity = empty_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(1)
    return stage, empty_parity


@cute.kernel
def _dense_mxfp8_bf16_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    s_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(65536)
    mbar_f0_ptr = s_mbar.iterator
    mbar_f1_ptr = s_mbar.iterator + 1
    mbar_f0 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f1 = mbar_f0 + cutlass.Uint32(8)
    mbar_e0 = mbar_f0 + cutlass.Uint32(16)
    mbar_e1 = mbar_f0 + cutlass.Uint32(24)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    rank = (gdim - cutlass.Int32(1)) - bidx
    iter_start, iter_end, base_iters, extra = _sk_decode_cta_range(
        sk_tiles, total_kp, gdim, rank, sk_p0, sk_p1, sk_p2, sk_p3,
    )

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))
            stage = cutlass.Int32(0)
            empty_parity = cutlass.Int32(1)
            tile_id = bidx
            cur = iter_start
            while (tile_id < dp_tiles) or (cur < iter_end):
                work_tile = tile_id
                kp_lo = cutlass.Int32(0)
                kp_hi = total_kp
                if tile_id < dp_tiles:
                    tile_id = tile_id + gdim
                else:
                    sk_idx = cur // total_kp
                    kp_lo = cur - sk_idx * total_kp
                    kp_hi = kp_lo + (iter_end - cur)
                    if kp_hi > total_kp:
                        kp_hi = total_kp
                    work_tile = dp_tiles + sk_idx
                    cur = cur + (kp_hi - kp_lo)
                tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
                stage, empty_parity = _p1_prod_slice(
                    tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1,
                    gSA_base, gSB_base, gSA_step, gSB_step, sf_base,
                    mbar_f0_ptr, mbar_f1_ptr, mbar_f0, mbar_f1, mbar_e0, mbar_e1,
                    tm, tn, m_pad, N, kp_lo, kp_hi, stage, empty_parity,
                )
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)
        m_w_base = warp_m << cutlass.Int32(6)
        n_w_base = warp_n << cutlass.Int32(5)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(16384 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        gD_base = cutlass.Uint64(D_u16.iterator.toint())
        gP_base = cutlass.Uint64(partials_f32.iterator.toint())
        gF_base = cutlass.Uint64(flags_i32.iterator.toint())
        acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)

        stage = cutlass.Int32(0)
        full_parity = cutlass.Int32(0)
        tile_id = bidx
        cur = iter_start
        while (tile_id < dp_tiles) or (cur < iter_end):
            is_dp = cutlass.Int32(1)
            sk_idx = cutlass.Int32(0)
            work_tile = tile_id
            kp_lo = cutlass.Int32(0)
            kp_hi = total_kp
            if tile_id < dp_tiles:
                tile_id = tile_id + gdim
            else:
                is_dp = cutlass.Int32(0)
                sk_idx = cur // total_kp
                kp_lo = cur - sk_idx * total_kp
                kp_hi = kp_lo + (iter_end - cur)
                if kp_hi > total_kp:
                    kp_hi = total_kp
                work_tile = dp_tiles + sk_idx
                cur = cur + (kp_hi - kp_lo)

            tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
            acc.fill(0.0)
            kp = kp_lo
            while kp < kp_hi:
                st_b = smem_base + cutlass.Uint32(stage << cutlass.Int32(15))
                sf_s = sf_base + cutlass.Uint32(stage << cutlass.Int32(10))
                mf = mbar_f0 + cutlass.Uint32(stage << cutlass.Int32(3))
                me = mbar_e0 + cutlass.Uint32(stage << cutlass.Int32(3))
                mbarrier_wait_u32(mf, full_parity)
                sfa_p = sf_s + sf_a_off
                sfb_p = sf_s + sf_b_off
                sfa0 = lds32(sfa_p)
                sfa1 = lds32(sfa_p + cutlass.Uint32(64))
                sfa2 = lds32(sfa_p + cutlass.Uint32(128))
                sfa3 = lds32(sfa_p + cutlass.Uint32(192))
                sfb0 = lds32(sfb_p)
                sfb1 = lds32(sfb_p + cutlass.Uint32(32))
                sfb2 = lds32(sfb_p + cutlass.Uint32(64))
                sfb3 = lds32(sfb_p + cutlass.Uint32(96))
                _compute_stage_128x128_bk128_contig(
                    st_b, ldA_off0, ldB_off0,
                    sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
                    me, acc,
                )
                stage = stage ^ cutlass.Int32(1)
                if stage == cutlass.Int32(0):
                    full_parity = full_parity ^ cutlass.Int32(1)
                kp = kp + cutlass.Int32(1)

            if (is_dp == cutlass.Int32(0)) and (kp_lo > cutlass.Int32(0)):
                _sk_store_partials(acc, gP_base, gF_base, bidx, tidx, 4)
            else:
                if (is_dp == cutlass.Int32(0)) and (kp_hi < total_kp):
                    _sk_reduce_peers(
                        acc, gP_base, gF_base, gdim, rank, iter_end,
                        (sk_idx + cutlass.Int32(1)) * total_kp, base_iters, extra, tidx, 4,
                    )
                _epilogue_reg_bf16_32cols_mi(
                    acc, 4, 0, bias_u16, res_u16, gD_base,
                    (tm << cutlass.Int32(7)) + m_w_base, (tn << cutlass.Int32(7)) + n_w_base,
                    M, N, has_bias, has_res, act_code, group, tid,
                )


@cute.jit
def dense_mxfp8_bf16_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    s_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    s_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(65536)
    mbar_f0_ptr = s_mbar.iterator
    mbar_f1_ptr = s_mbar.iterator + 1
    mbar_f0 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f1 = mbar_f0 + cutlass.Uint32(8)
    mbar_e0 = mbar_f0 + cutlass.Uint32(16)
    mbar_e1 = mbar_f0 + cutlass.Uint32(24)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    rank = (gdim - cutlass.Int32(1)) - bidx
    iter_start, iter_end, base_iters, extra = _sk_decode_cta_range(
        sk_tiles, total_kp, gdim, rank, sk_p0, sk_p1, sk_p2, sk_p3,
    )

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))
            stage = cutlass.Int32(0)
            empty_parity = cutlass.Int32(1)
            tile_id = bidx
            cur = iter_start
            while (tile_id < dp_tiles) or (cur < iter_end):
                work_tile = tile_id
                kp_lo = cutlass.Int32(0)
                kp_hi = total_kp
                if tile_id < dp_tiles:
                    tile_id = tile_id + gdim
                else:
                    sk_idx = cur // total_kp
                    kp_lo = cur - sk_idx * total_kp
                    kp_hi = kp_lo + (iter_end - cur)
                    if kp_hi > total_kp:
                        kp_hi = total_kp
                    work_tile = dp_tiles + sk_idx
                    cur = cur + (kp_hi - kp_lo)
                tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
                stage, empty_parity = _p1_prod_slice(
                    tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1,
                    gSA_base, gSB_base, gSA_step, gSB_step, sf_base,
                    mbar_f0_ptr, mbar_f1_ptr, mbar_f0, mbar_f1, mbar_e0, mbar_e1,
                    tm, tn, m_pad, N, kp_lo, kp_hi, stage, empty_parity,
                )
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)
        m_w_base = warp_m << cutlass.Int32(6)
        n_w_base = warp_n << cutlass.Int32(5)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(16384 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        gQ_base = cutlass.Uint64(out_q_u8.iterator.toint())
        gSF_base = cutlass.Uint64(out_sf_i32.iterator.toint())
        gP_base = cutlass.Uint64(partials_f32.iterator.toint())
        gF_base = cutlass.Uint64(flags_i32.iterator.toint())
        acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)

        stage = cutlass.Int32(0)
        full_parity = cutlass.Int32(0)
        tile_id = bidx
        cur = iter_start
        while (tile_id < dp_tiles) or (cur < iter_end):
            is_dp = cutlass.Int32(1)
            sk_idx = cutlass.Int32(0)
            work_tile = tile_id
            kp_lo = cutlass.Int32(0)
            kp_hi = total_kp
            if tile_id < dp_tiles:
                tile_id = tile_id + gdim
            else:
                is_dp = cutlass.Int32(0)
                sk_idx = cur // total_kp
                kp_lo = cur - sk_idx * total_kp
                kp_hi = kp_lo + (iter_end - cur)
                if kp_hi > total_kp:
                    kp_hi = total_kp
                work_tile = dp_tiles + sk_idx
                cur = cur + (kp_hi - kp_lo)

            tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
            acc.fill(0.0)
            kp = kp_lo
            while kp < kp_hi:
                st_b = smem_base + cutlass.Uint32(stage << cutlass.Int32(15))
                sf_s = sf_base + cutlass.Uint32(stage << cutlass.Int32(10))
                mf = mbar_f0 + cutlass.Uint32(stage << cutlass.Int32(3))
                me = mbar_e0 + cutlass.Uint32(stage << cutlass.Int32(3))
                mbarrier_wait_u32(mf, full_parity)
                sfa_p = sf_s + sf_a_off
                sfb_p = sf_s + sf_b_off
                sfa0 = lds32(sfa_p)
                sfa1 = lds32(sfa_p + cutlass.Uint32(64))
                sfa2 = lds32(sfa_p + cutlass.Uint32(128))
                sfa3 = lds32(sfa_p + cutlass.Uint32(192))
                sfb0 = lds32(sfb_p)
                sfb1 = lds32(sfb_p + cutlass.Uint32(32))
                sfb2 = lds32(sfb_p + cutlass.Uint32(64))
                sfb3 = lds32(sfb_p + cutlass.Uint32(96))
                _compute_stage_128x128_bk128_contig(
                    st_b, ldA_off0, ldB_off0,
                    sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
                    me, acc,
                )
                stage = stage ^ cutlass.Int32(1)
                if stage == cutlass.Int32(0):
                    full_parity = full_parity ^ cutlass.Int32(1)
                kp = kp + cutlass.Int32(1)

            if (is_dp == cutlass.Int32(0)) and (kp_lo > cutlass.Int32(0)):
                _sk_store_partials(acc, gP_base, gF_base, bidx, tidx, 4)
            else:
                if (is_dp == cutlass.Int32(0)) and (kp_hi < total_kp):
                    _sk_reduce_peers(
                        acc, gP_base, gF_base, gdim, rank, iter_end,
                        (sk_idx + cutlass.Int32(1)) * total_kp, base_iters, extra, tidx, 4,
                    )
                _epilogue_reg_quant_32cols_mi(
                    acc, 4, bias_u16, gQ_base, gSF_base,
                    (tm << cutlass.Int32(7)) + m_w_base, (tn << cutlass.Int32(7)) + n_w_base,
                    M, N, m_pad, has_bias, act_code, group, tid,
                )


@cute.jit
def dense_mxfp8_quant_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# --- 2. dense_mxfp8_bf16_256x128_sm120: 8-Warp Persistent Hybrid Stream-K 256x128x64 3-Stage (1D TMA Scales) ---

@cute.jit
def _compute_stage_256x128_bk64(
    stage_base: cutlass.Uint32,
    ldAB_off0: cutlass.Uint32,
    sf_s: cutlass.Uint32,
    sf_ab_off: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
    b_lo: int,
    b_hi: int,
):
    """64 QMMA.SF.16832/warp over 256x128x64 Swizzle<2,4,3> (16 LDSM -> 4.0 QMMA/LDSM, zero spills!)."""
    ldA_off0 = ldAB_off0 & cutlass.Uint32(0xFFFF)
    ldB_off0 = ldAB_off0 >> cutlass.Uint32(16)
    sfa_p = sf_s + (sf_ab_off & cutlass.Uint32(0xFFFF))
    sfb_p = sf_s + (sf_ab_off >> cutlass.Uint32(16))
    sfa0 = lds32(sfa_p)
    sfa1 = lds32(sfa_p + cutlass.Uint32(64))
    sfa2 = lds32(sfa_p + cutlass.Uint32(128))
    sfa3 = lds32(sfa_p + cutlass.Uint32(192))
    sfb0 = lds32(sfb_p)
    sfb1 = lds32(sfb_p + cutlass.Uint32(32))
    sfb2 = lds32(sfb_p + cutlass.Uint32(64))
    sfb3 = lds32(sfb_p + cutlass.Uint32(96))

    ldA1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB1 = ldB_off0 ^ cutlass.Uint32(32)

    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    a3_0, a3_1, a3_2, a3_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(3072))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(1024))

    _mma_row4_160(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_lo)
    _mma_row4_160(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_lo)
    _mma_row4_160(acc, 2, 0, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_lo)
    _mma_row4_160(acc, 3, 0, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_lo)

    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(3072))
    sfb0 = lds32(sfb_p + cutlass.Uint32(128))
    sfb1 = lds32(sfb_p + cutlass.Uint32(160))
    sfb2 = lds32(sfb_p + cutlass.Uint32(192))
    sfb3 = lds32(sfb_p + cutlass.Uint32(224))

    _mma_row4_160(acc, 0, 4, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_lo)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA1)
    _mma_row4_160(acc, 1, 4, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_lo)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(1024))
    _mma_row4_160(acc, 2, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_lo)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(2048))
    _mma_row4_160(acc, 3, 4, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_lo)
    a3_0, a3_1, a3_2, a3_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(3072))

    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB1)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB1 + cutlass.Uint32(1024))
    sfb0 = lds32(sfb_p)
    sfb1 = lds32(sfb_p + cutlass.Uint32(32))
    sfb2 = lds32(sfb_p + cutlass.Uint32(64))
    sfb3 = lds32(sfb_p + cutlass.Uint32(96))

    _mma_row4_160(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 2, 0, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 3, 0, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_hi)

    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB1 + cutlass.Uint32(2048))
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB1 + cutlass.Uint32(3072))
    sfb0 = lds32(sfb_p + cutlass.Uint32(128))
    sfb1 = lds32(sfb_p + cutlass.Uint32(160))
    sfb2 = lds32(sfb_p + cutlass.Uint32(192))
    sfb3 = lds32(sfb_p + cutlass.Uint32(224))

    # Issue #11 MANDATORY: ALL ldmatrix_x4 & lds32 done -> release stage 16 QMMAs early!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_160(acc, 0, 4, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 1, 4, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 2, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_160(acc, 3, 4, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_hi)


@cute.jit
def _p3_8w_prod_step(
    tma_a, mA_tma, tma_b, mB_tma,
    sA0, sB0, sA1, sB1, sA2, sB2,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr,
    smem_base: cutlass.Uint32,
    m_pad: cutlass.Int32, N: cutlass.Int32,
    tiles_m: cutlass.Int32, tiles_n: cutlass.Int32,
    total_kp: cutlass.Int32, swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32, gdim: cutlass.Int32,
    stage: cutlass.Int32, empty_par: cutlass.Int32, need_wait: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Single-step cross-tile TMA producer (convergent Warp 0, zero division in hot path!)."""
    sf_base = smem_base + cutlass.Uint32(73728)
    mbar_f0 = smem_base + cutlass.Uint32(78336)
    mbar_e0 = smem_base + cutlass.Uint32(78360)
    pstate_base = smem_base + cutlass.Uint32(78464)
    p_done = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(32)))
    if p_done == cutlass.Int32(0):
        p_tile_id = cutlass.Int32(lds32(pstate_base))
        p_sk_idx = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(4)))
        p_kp = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(8)))
        p_kp_hi = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(12)))
        p_sub = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(16)))
        p_tm = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(20)))
        p_tn = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(24)))
        p_sf = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(28)))
        p_sk_kp = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(48)))
        p_sk_rem = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(52)))

        if p_kp >= p_kp_hi:
            p_work = p_tile_id
            if p_tile_id < dp_tiles:
                p_kp = cutlass.Int32(0)
                p_kp_hi = total_kp
                p_tile_id = p_tile_id + gdim
            elif p_sk_rem > cutlass.Int32(0):
                p_kp = p_sk_kp
                p_kp_hi = p_kp + p_sk_rem
                if p_kp_hi > total_kp:
                    p_kp_hi = total_kp
                p_work = dp_tiles + p_sk_idx
                p_sk_rem = p_sk_rem - (p_kp_hi - p_kp)
                p_sk_idx = p_sk_idx + cutlass.Int32(1)
                p_sk_kp = cutlass.Int32(0)
            else:
                p_done = cutlass.Int32(1)
            if p_done == cutlass.Int32(0):
                p_tm, p_tn = swizzle_tile_mn(p_work, tiles_m, tiles_n, swizzle_log2)
                p_sub = cutlass.Int32(0)

        if p_done == cutlass.Int32(0):
            mf = mbar_f0 + cutlass.Uint32(stage << cutlass.Int32(3))
            if need_wait != cutlass.Int32(0):
                me = mbar_e0 + cutlass.Uint32(stage << cutlass.Int32(3))
                mbarrier_wait_u32(me, empty_par)
            k_blk = (p_kp << cutlass.Int32(1)) + p_sub
            gA_tile = cute.local_tile(mA_tma, (256, 64), (p_tm, None))
            gB_tile = cute.local_tile(mB_tma, (128, 64), (p_tn, None))

            tx_bytes = cutlass.Uint32(24576)
            sa_bytes = cutlass.Uint32(0)
            p_m0 = p_tm << cutlass.Int32(8)
            p_n0 = p_tn << cutlass.Int32(7)
            if p_sub == cutlass.Int32(0):
                sa_rows = min_i32(cutlass.Int32(256), m_pad - p_m0)
                sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
                tx_bytes = cutlass.Uint32(24576 + 512) + sa_bytes
            if lane == cutlass.Int32(0):
                mbarrier_arrive_expect_tx_u32(mf, tx_bytes)
            cute.arch.sync_warp()
            if stage == cutlass.Int32(0):
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f0_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f0_ptr)
            elif stage == cutlass.Int32(1):
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f1_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f1_ptr)
            else:
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f2_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f2_ptr)
            if p_sub == cutlass.Int32(0):
                if lane == cutlass.Int32(0):
                    sf_s = sf_base + cutlass.Uint32(p_sf * cutlass.Int32(1536))
                    gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(p_kp) * cutlass.Int64(m_pad) + cutlass.Int64(p_m0)) << cutlass.Int64(2))
                    gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(p_kp) * cutlass.Int64(N) + cutlass.Int64(p_n0)) << cutlass.Int64(2))
                    cp_async_bulk_1d(sf_s, gSA_p, sa_bytes, mf)
                    cp_async_bulk_1d(sf_s + cutlass.Uint32(1024), gSB_p, cutlass.Uint32(512), mf)
                p_sub = cutlass.Int32(1)
            else:
                p_sub = cutlass.Int32(0)
                p_kp = p_kp + cutlass.Int32(1)
                p_sf = p_sf + cutlass.Int32(1)
                if p_sf == cutlass.Int32(3):
                    p_sf = cutlass.Int32(0)

        cute.arch.sync_warp()
        if lane == cutlass.Int32(0):
            sts32(pstate_base, cutlass.Uint32(p_tile_id))
            sts32(pstate_base + cutlass.Uint32(4), cutlass.Uint32(p_sk_idx))
            sts32(pstate_base + cutlass.Uint32(8), cutlass.Uint32(p_kp))
            sts32(pstate_base + cutlass.Uint32(12), cutlass.Uint32(p_kp_hi))
            sts32(pstate_base + cutlass.Uint32(16), cutlass.Uint32(p_sub))
            sts32(pstate_base + cutlass.Uint32(20), cutlass.Uint32(p_tm))
            sts32(pstate_base + cutlass.Uint32(24), cutlass.Uint32(p_tn))
            sts32(pstate_base + cutlass.Uint32(28), cutlass.Uint32(p_sf))
            sts32(pstate_base + cutlass.Uint32(32), cutlass.Uint32(p_done))
            sts32(pstate_base + cutlass.Uint32(48), cutlass.Uint32(p_sk_kp))
            sts32(pstate_base + cutlass.Uint32(52), cutlass.Uint32(p_sk_rem))
        cute.arch.sync_warp()


@cute.kernel
def _dense_mxfp8_bf16_256x128_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((256, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((4608,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((6,)), byte_alignment=128)
    s_pstate = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((32,)), byte_alignment=128)

    smem_base = cutlass.Uint32(s_sf.iterator.toint()) - cutlass.Uint32(73728)
    mbar_f0_ptr = s_mbar.iterator
    mbar_f1_ptr = s_mbar.iterator + 1
    mbar_f2_ptr = s_mbar.iterator + 2

    tiles_m = (M + cutlass.Int32(255)) >> cutlass.Int32(8)
    tiles_n = N >> cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbar_f0_i = smem_base + cutlass.Uint32(78336)
        mbar_e0_i = smem_base + cutlass.Uint32(78360)
        pstate_i = smem_base + cutlass.Uint32(78464)
        for i in cutlass.range_constexpr(3):
            mbarrier_init_u32(mbar_f0_i + cutlass.Uint32(i * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_e0_i + cutlass.Uint32(i * 8), cutlass.Int32(256))
        fence_mbarrier_init_release()
        rank = (gdim - cutlass.Int32(1)) - bidx
        iter_start, iter_end, base_iters, extra = _sk_decode_cta_range(
            sk_tiles, total_kp, gdim, rank, sk_p0, sk_p1, sk_p2, sk_p3,
        )
        sk_idx0 = iter_start // total_kp
        sk_kp0 = iter_start - sk_idx0 * total_kp
        sk_rem0 = iter_end - iter_start
        # Producer state [0..14]
        sts32(pstate_i, cutlass.Uint32(bidx))
        sts32(pstate_i + cutlass.Uint32(4), cutlass.Uint32(sk_idx0))
        sts32(pstate_i + cutlass.Uint32(8), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(12), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(16), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(20), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(24), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(28), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(32), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(48), cutlass.Uint32(sk_kp0))
        sts32(pstate_i + cutlass.Uint32(52), cutlass.Uint32(sk_rem0))
        # Consumer outer-loop state [16..23] (SMEM-backed -> 0 live outer regs across inner MMA!)
        sts32(pstate_i + cutlass.Uint32(64), cutlass.Uint32(bidx))
        sts32(pstate_i + cutlass.Uint32(68), cutlass.Uint32(sk_idx0))
        sts32(pstate_i + cutlass.Uint32(72), cutlass.Uint32(sk_kp0))
        sts32(pstate_i + cutlass.Uint32(76), cutlass.Uint32(sk_rem0))
        # Read-only Stream-K constants [24..27] (16B-aligned, disjoint from Warp-0 mutable pstate [0..15]!)
        sts32(pstate_i + cutlass.Uint32(96), cutlass.Uint32(rank))
        sts32(pstate_i + cutlass.Uint32(100), cutlass.Uint32(base_iters))
        sts32(pstate_i + cutlass.Uint32(104), cutlass.Uint32(extra))
        sts32(pstate_i + cutlass.Uint32(108), cutlass.Uint32(iter_end))
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    # Prologue: Warp 0 (convergent!) prefetches up to 3 BK=64 stages (0, 1, 2) immediately!
    if warp_id == cutlass.Int32(0):
        s_init = cutlass.Int32(0)
        while s_init < cutlass.Int32(3):
            _p3_8w_prod_step(
                tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                SA_i32, SB_i32,
                mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                m_pad, N, tiles_m, tiles_n,
                total_kp, swizzle_log2, dp_tiles, gdim,
                s_init, cutlass.Int32(0), cutlass.Int32(0), lane,
            )
            s_init = s_init + cutlass.Int32(1)

    m_w_0 = (warp_id >> cutlass.Int32(1)) << cutlass.Int32(6)
    n_w_0 = (warp_id & cutlass.Int32(1)) << cutlass.Int32(6)
    grp_0 = lane >> cutlass.Int32(2)

    la_row = m_w_0 + grp_0 + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = n_w_0 + grp_0
    sf_ab_off = cutlass.Uint32((la_row << cutlass.Int32(2)) | ((1024 + (lb_row << cutlass.Int32(2))) << cutlass.Int32(16)))

    a_row0 = m_w_0 + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ ((a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldA_0 = (a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4))

    b_row0 = n_w_0 + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldB_0 = 16384 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4))
    ldAB_off0 = cutlass.Uint32(ldA_0 | (ldB_0 << cutlass.Int32(16)))

    acc = cute.make_rmem_tensor(cute.make_layout((4, 8, 4), stride=(32, 4, 1)), cutlass.Float32)

    # Pack consumer ring state: bits 0..1 = c_stage (0..2), bits 2..3 = c_sf (0..2), bit 4 = c_par (0..1)
    c_state = cutlass.Int32(0)
    keep_going = cutlass.Int32(1)

    while keep_going != cutlass.Int32(0):
        cstate_p = smem_base + cutlass.Uint32(78464 + 64)
        if tidx == cutlass.Int32(0):
            tid_c = cutlass.Int32(lds32(cstate_p))
            sk_i_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(4)))
            sk_k_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(8)))
            sk_r_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(12)))
            w_tile = tid_c
            w_mode = cutlass.Int32(0)
            k_rem = cutlass.Int32(0)
            if tid_c < dp_tiles:
                k_rem = total_kp
                tid_c = tid_c + gdim
            elif sk_r_c > cutlass.Int32(0):
                k_lo = sk_k_c
                k_hi = k_lo + sk_r_c
                if k_hi > total_kp:
                    k_hi = total_kp
                k_rem = k_hi - k_lo
                w_tile = dp_tiles + sk_i_c
                sk_r_c = sk_r_c - k_rem
                sk_i_c = sk_i_c + cutlass.Int32(1)
                sk_k_c = cutlass.Int32(0)
                if k_lo > cutlass.Int32(0):
                    w_mode = cutlass.Int32(1)
                elif k_hi < total_kp:
                    w_mode = cutlass.Int32(2)
            sts32(cstate_p, cutlass.Uint32(tid_c))
            sts32(cstate_p + cutlass.Uint32(4), cutlass.Uint32(sk_i_c))
            sts32(cstate_p + cutlass.Uint32(8), cutlass.Uint32(sk_k_c))
            sts32(cstate_p + cutlass.Uint32(12), cutlass.Uint32(sk_r_c))
            sts32(cstate_p + cutlass.Uint32(16), cutlass.Uint32(w_tile))
            sts32(cstate_p + cutlass.Uint32(20), cutlass.Uint32(w_mode))
            sts32(cstate_p + cutlass.Uint32(24), cutlass.Uint32(k_rem))
        cute.arch.barrier()
        kp_rem = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(24)))
        if kp_rem == cutlass.Int32(0):
            keep_going = cutlass.Int32(0)
        else:
            acc.fill(0.0)

            while kp_rem > cutlass.Int32(0):
                c_stage = c_state & cutlass.Int32(3)
                c_sf = (c_state >> cutlass.Int32(2)) & cutlass.Int32(3)
                c_par = c_state >> cutlass.Int32(4)
                sf_s = smem_base + cutlass.Uint32(73728) + cutlass.Uint32(c_sf * cutlass.Int32(1536))

                # Sub-step 0 (b_lo=0, b_hi=1)
                st_b = smem_base + cutlass.Uint32(c_stage * cutlass.Int32(24576))
                mf = smem_base + cutlass.Uint32(78336) + cutlass.Uint32(c_stage << cutlass.Int32(3))
                me = mf + cutlass.Uint32(24)
                mbarrier_wait_u32(mf, c_par)
                _compute_stage_256x128_bk64(
                    st_b, ldAB_off0, sf_s, sf_ab_off, me, acc, 0, 1,
                )
                if warp_id == cutlass.Int32(0):
                    _p3_8w_prod_step(
                        tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                        SA_i32, SB_i32,
                        mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                        m_pad, N, tiles_m, tiles_n,
                        total_kp, swizzle_log2, dp_tiles, gdim,
                        c_stage, c_par, cutlass.Int32(1), lane,
                    )
                c_stage = c_stage + cutlass.Int32(1)
                if c_stage == cutlass.Int32(3):
                    c_stage = cutlass.Int32(0)
                    c_par = c_par ^ cutlass.Int32(1)

                # Sub-step 1 (b_lo=2, b_hi=3)
                st_b = smem_base + cutlass.Uint32(c_stage * cutlass.Int32(24576))
                mf = smem_base + cutlass.Uint32(78336) + cutlass.Uint32(c_stage << cutlass.Int32(3))
                me = mf + cutlass.Uint32(24)
                mbarrier_wait_u32(mf, c_par)
                _compute_stage_256x128_bk64(
                    st_b, ldAB_off0, sf_s, sf_ab_off, me, acc, 2, 3,
                )
                if warp_id == cutlass.Int32(0):
                    _p3_8w_prod_step(
                        tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                        SA_i32, SB_i32,
                        mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                        m_pad, N, tiles_m, tiles_n,
                        total_kp, swizzle_log2, dp_tiles, gdim,
                        c_stage, c_par, cutlass.Int32(1), lane,
                    )
                c_stage = c_stage + cutlass.Int32(1)
                if c_stage == cutlass.Int32(3):
                    c_stage = cutlass.Int32(0)
                    c_par = c_par ^ cutlass.Int32(1)
                c_sf = c_sf + cutlass.Int32(1)
                if c_sf == cutlass.Int32(3):
                    c_sf = cutlass.Int32(0)
                c_state = (c_par << cutlass.Int32(4)) | (c_sf << cutlass.Int32(2)) | c_stage
                kp_rem = kp_rem - cutlass.Int32(1)

            work_tile = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(16)))
            work_mode = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(20)))
            if work_mode == cutlass.Int32(1):
                _sk_store_partials(acc, cutlass.Uint64(partials_f32.iterator.toint()), cutlass.Uint64(flags_i32.iterator.toint()), bidx, tidx, 8)
            else:
                if work_mode == cutlass.Int32(2):
                    sk_ro = smem_base + cutlass.Uint32(78464 + 96)
                    _sk_reduce_peers(
                        acc, cutlass.Uint64(partials_f32.iterator.toint()), cutlass.Uint64(flags_i32.iterator.toint()), gdim,
                        cutlass.Int32(lds32(sk_ro)),
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(12))),
                        (work_tile - dp_tiles + cutlass.Int32(1)) * total_kp,
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(4))),
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(8))),
                        tidx, 8,
                    )
                tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
                m0 = (tm << cutlass.Int32(8)) + ((tidx >> cutlass.Int32(6)) << cutlass.Int32(6))
                n0 = (tn << cutlass.Int32(7)) + (((tidx >> cutlass.Int32(5)) & cutlass.Int32(1)) << cutlass.Int32(6))
                gD_base = cutlass.Uint64(D_u16.iterator.toint())
                grp_e = (tidx & cutlass.Int32(31)) >> cutlass.Int32(2)
                tid_e = tidx & cutlass.Int32(3)
                _epilogue_reg_bf16_32cols_mi(
                    acc, 4, 0, bias_u16, res_u16, gD_base,
                    m0, n0, M, N, has_bias, has_res, act_code, grp_e, tid_e,
                )
                _epilogue_reg_bf16_32cols_mi(
                    acc, 4, 4, bias_u16, res_u16, gD_base,
                    m0, n0 + cutlass.Int32(32), M, N, has_bias, has_res, act_code, grp_e, tid_e,
                )
            cute.arch.barrier()


@cute.jit
def dense_mxfp8_bf16_256x128_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    sk_p0: cutlass.Int32,
    sk_p1: cutlass.Int32,
    sk_p2: cutlass.Int32,
    sk_p3: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((256, 64), stride=(64, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (256, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 64))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_256x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[256, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_256x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16, partials_f32, flags_i32,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, dp_tiles, sk_tiles,
            sk_p0, sk_p1, sk_p2, sk_p3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[256, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# PART 6 (Round 6): Dedicated 128x64 WS-TMA Split-K & Wave-Matched 128-Col DP Tiles
#   - dense_mxfp8_splitk_128x64_sm120:     2-stage WS 2D TMA 128x64x128  -> FP32 partials
#   - dense_mxfp8_{bf16,quant}_16x128_sm120:  6-stage WS 2D TMA 16x128x64   (1x4 math + 1 TMA, 1 CTA/SM)
#   - dense_mxfp8_{bf16,quant}_32x128_sm120:  6-stage WS 2D TMA 32x128x64   (2x4 math + 1 TMA, 1 CTA/SM)
#   - dense_mxfp8_{bf16,quant}_64x128_sm120:  3-stage WS 2D TMA 64x128x128  (2x4 math + 1 TMA, 1 CTA/SM)
#   - dense_mxfp8_{bf16,quant}_96x128_sm120:  2-stage WS 2D TMA 96x128x128  (2x4 math + 1 TMA, MI=3)
#   - dense_mxfp8_{bf16,quant}_160x128_sm120: 2-stage WS 2D TMA 160x128x128 (2x4 math + 1 TMA, MI=5)
# =============================================================================

@cute.kernel
def _dense_mxfp8_splitk_128x64_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1536,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(49152)
    mbar_full_0_ptr = s_mbar_f0.iterator
    mbar_full_1_ptr = s_mbar_f1.iterator
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(6)

    total_kp = K >> cutlass.Int32(7)
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_128x64_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            mbar_full_0_ptr, mbar_full_1_ptr,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, kp_start, kp_end, lane,
        )
    else:
        acc = _mxfp8_ws_tma_consumer_128x64_2stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1,
            mbar_empty_0, mbar_empty_1,
            kp_start, kp_end, warp_id, lane,
        )
        warp_m = warp_id >> cutlass.Int32(1)
        warp_n = warp_id & cutlass.Int32(1)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)
        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _store_splitk_partials_bf16_32cols_mi(
            acc, 2, gP_base, slice_base,
            m0 + (warp_m << cutlass.Int32(5)),
            n0 + (warp_n << cutlass.Int32(5)),
            M, N, group, tid,
        )


@cute.jit
def dense_mxfp8_splitk_128x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    sB_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (128, 128),
    )
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128),
    )
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_splitk_128x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_splitk_128x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# -----------------------------------------------------------------------------
# BM=16, BN=128, BK=64 6-Stage WS 2D TMA (56.0 KiB, 160 threads 1x4+1, 1 CTA/SM)
# -----------------------------------------------------------------------------

@cute.jit
def _mxfp8_ws_tma_producer_16x128_6stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sA2: cute.Tensor, sB2: cute.Tensor,
    sA3: cute.Tensor, sB3: cute.Tensor,
    sA4: cute.Tensor, sB4: cute.Tensor,
    sA5: cute.Tensor, sB5: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32, mbar_full_4: cutlass.Uint32, mbar_full_5: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32, mbar_empty_4: cutlass.Uint32, mbar_empty_5: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (16, 64), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (128, 64), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA3, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA3, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA4, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA4, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA5, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA5, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB3, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB3, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB4, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB4, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB5, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB5, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(16), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(512)
        tx_ab = cutlass.Uint32(9216)
        tx_sf = cutlass.Uint32(9216 + 512) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(64)
        sf1_a = sf_base + cutlass.Uint32(640)
        sf1_b = sf_base + cutlass.Uint32(704)
        sf2_a = sf_base + cutlass.Uint32(1280)
        sf2_b = sf_base + cutlass.Uint32(1344)

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(2) < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)

            k2 = k0 + cutlass.Int32(2)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_sf)
            cute.copy(tma_a, tAgA[(None, k2)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, k2)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_2)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k3 = k0 + cutlass.Int32(3)
            mbarrier_wait_u32(mbar_empty_3, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_3, tx_ab)
            cute.copy(tma_a, tAgA[(None, k3)], tAsA3, tma_bar_ptr=mbar_full_3_ptr)
            cute.copy(tma_b, tBgB[(None, k3)], tBsB3, tma_bar_ptr=mbar_full_3_ptr)

            k4 = k0 + cutlass.Int32(4)
            mbarrier_wait_u32(mbar_empty_4, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_4, tx_sf)
            cute.copy(tma_a, tAgA[(None, k4)], tAsA4, tma_bar_ptr=mbar_full_4_ptr)
            cute.copy(tma_b, tBgB[(None, k4)], tBsB4, tma_bar_ptr=mbar_full_4_ptr)
            cp_async_bulk_1d(sf2_a, gSA_p, sa_bytes, mbar_full_4)
            cp_async_bulk_1d(sf2_b, gSB_p, sb_bytes, mbar_full_4)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k5 = k0 + cutlass.Int32(5)
            mbarrier_wait_u32(mbar_empty_5, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_5, tx_ab)
            cute.copy(tma_a, tAgA[(None, k5)], tAsA5, tma_bar_ptr=mbar_full_5_ptr)
            cute.copy(tma_b, tBgB[(None, k5)], tBsB5, tma_bar_ptr=mbar_full_5_ptr)

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(3)

        if kp < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            kp = kp + cutlass.Int32(1)

        if kp < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_2)

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_3, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_3, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA3, tma_bar_ptr=mbar_full_3_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB3, tma_bar_ptr=mbar_full_3_ptr)


@cute.jit
def _mxfp8_ws_tma_consumer_16x128_6stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32, mbar_full_4: cutlass.Uint32, mbar_full_5: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32, mbar_empty_4: cutlass.Uint32, mbar_empty_5: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..3 (1x4 layout, 16x32/warp -> 16 FP32 acc/thread) 6-stage BK=64 consumer."""
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_id << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(64 + (lb_row << cutlass.Int32(2)))

    a_row0 = lane & cutlass.Int32(15)
    a_c0 = (lane >> cutlass.Int32(4)) ^ ((a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_id << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldB_off0 = cutlass.Uint32(1024 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(9216)
    st2 = smem_base + cutlass.Uint32(18432)
    st3 = smem_base + cutlass.Uint32(27648)
    st4 = smem_base + cutlass.Uint32(36864)
    st5 = smem_base + cutlass.Uint32(46080)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(640) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(640) + sf_b_off
    sf2_a = sf_base + cutlass.Uint32(1280) + sf_a_off
    sf2_b = sf_base + cutlass.Uint32(1280) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(2) < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st0, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_32x64_k64(st1, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3)

        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf1_a)
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st2, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_3, full_parity)
        _mxfp8_compute_stage_32x64_k64(st3, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_3, acc, 2, 3)

        mbarrier_wait_u32(mbar_full_4, full_parity)
        sfa0 = lds32(sf2_a)
        sfb0 = lds32(sf2_b)
        sfb1 = lds32(sf2_b + cutlass.Uint32(32))
        sfb2 = lds32(sf2_b + cutlass.Uint32(64))
        sfb3 = lds32(sf2_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st4, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_4, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_5, full_parity)
        _mxfp8_compute_stage_32x64_k64(st5, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_5, acc, 2, 3)

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(3)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st0, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_32x64_k64(st1, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3)
        kp = kp + cutlass.Int32(1)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf1_a)
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st2, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_3, full_parity)
        _mxfp8_compute_stage_32x64_k64(st3, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_3, acc, 2, 3)

    return acc


@cute.kernel
def _dense_mxfp8_bf16_16x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((16, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1920,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(55296)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_16x128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            s_mbar_f3.iterator, s_mbar_f4.iterator, s_mbar_f5.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + (warp_id << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_16x128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32x64_pb(
            acc, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0, col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_16x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((16, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 64))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_16x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((16, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1920,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(55296)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(128))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(128))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(4):
        _mxfp8_ws_tma_producer_16x128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            s_mbar_f3.iterator, s_mbar_f4.iterator, s_mbar_f5.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + (warp_id << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_16x128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32x64_pb(
            acc, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0, col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_16x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((16, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 64))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_16x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS5, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# -----------------------------------------------------------------------------
# BM=32, BN=128, BK=64 6-Stage WS 2D TMA (62.0 KiB, 288 threads 2x4+1, 1 CTA/SM)
# -----------------------------------------------------------------------------

@cute.jit
def _mxfp8_ws_tma_producer_32x128_6stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sA2: cute.Tensor, sB2: cute.Tensor,
    sA3: cute.Tensor, sB3: cute.Tensor,
    sA4: cute.Tensor, sB4: cute.Tensor,
    sA5: cute.Tensor, sB5: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr, mbar_full_3_ptr, mbar_full_4_ptr, mbar_full_5_ptr,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32, mbar_full_4: cutlass.Uint32, mbar_full_5: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32, mbar_empty_4: cutlass.Uint32, mbar_empty_5: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (32, 64), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (128, 64), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA3, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA3, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA4, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA4, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA5, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA5, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB3, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB3, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB4, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB4, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB5, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB5, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(32), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(512)
        tx_ab = cutlass.Uint32(10240)
        tx_sf = cutlass.Uint32(10240 + 512) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(128)
        sf1_a = sf_base + cutlass.Uint32(640)
        sf1_b = sf_base + cutlass.Uint32(768)
        sf2_a = sf_base + cutlass.Uint32(1280)
        sf2_b = sf_base + cutlass.Uint32(1408)

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(2) < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)

            k2 = k0 + cutlass.Int32(2)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_sf)
            cute.copy(tma_a, tAgA[(None, k2)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, k2)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_2)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k3 = k0 + cutlass.Int32(3)
            mbarrier_wait_u32(mbar_empty_3, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_3, tx_ab)
            cute.copy(tma_a, tAgA[(None, k3)], tAsA3, tma_bar_ptr=mbar_full_3_ptr)
            cute.copy(tma_b, tBgB[(None, k3)], tBsB3, tma_bar_ptr=mbar_full_3_ptr)

            k4 = k0 + cutlass.Int32(4)
            mbarrier_wait_u32(mbar_empty_4, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_4, tx_sf)
            cute.copy(tma_a, tAgA[(None, k4)], tAsA4, tma_bar_ptr=mbar_full_4_ptr)
            cute.copy(tma_b, tBgB[(None, k4)], tBsB4, tma_bar_ptr=mbar_full_4_ptr)
            cp_async_bulk_1d(sf2_a, gSA_p, sa_bytes, mbar_full_4)
            cp_async_bulk_1d(sf2_b, gSB_p, sb_bytes, mbar_full_4)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k5 = k0 + cutlass.Int32(5)
            mbarrier_wait_u32(mbar_empty_5, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_5, tx_ab)
            cute.copy(tma_a, tAgA[(None, k5)], tAsA5, tma_bar_ptr=mbar_full_5_ptr)
            cute.copy(tma_b, tBgB[(None, k5)], tBsB5, tma_bar_ptr=mbar_full_5_ptr)

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(3)

        if kp < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            kp = kp + cutlass.Int32(1)

        if kp < total_kp:
            k0 = kp << cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_sf)
            cute.copy(tma_a, tAgA[(None, k0)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, k0)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_2)

            k1 = k0 + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_3, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_3, tx_ab)
            cute.copy(tma_a, tAgA[(None, k1)], tAsA3, tma_bar_ptr=mbar_full_3_ptr)
            cute.copy(tma_b, tBgB[(None, k1)], tBsB3, tma_bar_ptr=mbar_full_3_ptr)


@cute.jit
def _mxfp8_ws_tma_consumer_32x128_6stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_full_3: cutlass.Uint32, mbar_full_4: cutlass.Uint32, mbar_full_5: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    mbar_empty_3: cutlass.Uint32, mbar_empty_4: cutlass.Uint32, mbar_empty_5: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..7 (2x4 layout, 16x32/warp -> 16 FP32 acc/thread) 6-stage BK=64 consumer."""
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)

    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(4)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(128 + (lb_row << cutlass.Int32(2)))

    a_row0 = (warp_m << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ ((a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldB_off0 = cutlass.Uint32(2048 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(10240)
    st2 = smem_base + cutlass.Uint32(20480)
    st3 = smem_base + cutlass.Uint32(30720)
    st4 = smem_base + cutlass.Uint32(40960)
    st5 = smem_base + cutlass.Uint32(51200)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(640) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(640) + sf_b_off
    sf2_a = sf_base + cutlass.Uint32(1280) + sf_a_off
    sf2_b = sf_base + cutlass.Uint32(1280) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(2) < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st0, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_32x64_k64(st1, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3)

        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf1_a)
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st2, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_3, full_parity)
        _mxfp8_compute_stage_32x64_k64(st3, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_3, acc, 2, 3)

        mbarrier_wait_u32(mbar_full_4, full_parity)
        sfa0 = lds32(sf2_a)
        sfb0 = lds32(sf2_b)
        sfb1 = lds32(sf2_b + cutlass.Uint32(32))
        sfb2 = lds32(sf2_b + cutlass.Uint32(64))
        sfb3 = lds32(sf2_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st4, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_4, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_5, full_parity)
        _mxfp8_compute_stage_32x64_k64(st5, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_5, acc, 2, 3)

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(3)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st0, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_1, full_parity)
        _mxfp8_compute_stage_32x64_k64(st1, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc, 2, 3)
        kp = kp + cutlass.Int32(1)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf1_a)
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_32x64_k64(st2, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc, 0, 1)
        mbarrier_wait_u32(mbar_full_3, full_parity)
        _mxfp8_compute_stage_32x64_k64(st3, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty_3, acc, 2, 3)

    return acc


@cute.kernel
def _dense_mxfp8_bf16_32x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1920,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(61440)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_32x128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            s_mbar_f3.iterator, s_mbar_f4.iterator, s_mbar_f5.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32x64_pb(
            acc, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(4)),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_32x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 64))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_32x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_32x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_32x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1920,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e3 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e5 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(61440)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_full_3 = cutlass.Uint32(s_mbar_f3.iterator.toint())
    mbar_full_4 = cutlass.Uint32(s_mbar_f4.iterator.toint())
    mbar_full_5 = cutlass.Uint32(s_mbar_f5.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())
    mbar_empty_3 = cutlass.Uint32(s_mbar_e3.iterator.toint())
    mbar_empty_4 = cutlass.Uint32(s_mbar_e4.iterator.toint())
    mbar_empty_5 = cutlass.Uint32(s_mbar_e5.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_3, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_4, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_5, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_32x128_6stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            s_mbar_f3.iterator, s_mbar_f4.iterator, s_mbar_f5.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_32x128_6stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2, mbar_full_3, mbar_full_4, mbar_full_5,
            mbar_empty_0, mbar_empty_1, mbar_empty_2, mbar_empty_3, mbar_empty_4, mbar_empty_5,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32x64_pb(
            acc, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(4)),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_32x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 64))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_32x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_32x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# -----------------------------------------------------------------------------
# BM=64, BN=128, BK=128 3-Stage WS 2D TMA (74.4 KiB, 288 threads 2x4+1, 1 CTA/SM)
# -----------------------------------------------------------------------------

@cute.jit
def _mxfp8_ws_tma_producer_64x128_3stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sA2: cute.Tensor, sB2: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr, mbar_full_1_ptr, mbar_full_2_ptr,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (64, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(64), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(512)
        tx_bytes = cutlass.Uint32(24576 + 512) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(256)
        sf1_a = sf_base + cutlass.Uint32(768)
        sf1_b = sf_base + cutlass.Uint32(1024)
        sf2_a = sf_base + cutlass.Uint32(1536)
        sf2_b = sf_base + cutlass.Uint32(1792)

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(2) < total_kp:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            kp1 = kp + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, kp1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_1)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            kp2 = kp + cutlass.Int32(2)
            mbarrier_wait_u32(mbar_empty_2, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_2, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp2)], tAsA2, tma_bar_ptr=mbar_full_2_ptr)
            cute.copy(tma_b, tBgB[(None, kp2)], tBsB2, tma_bar_ptr=mbar_full_2_ptr)
            cp_async_bulk_1d(sf2_a, gSA_p, sa_bytes, mbar_full_2)
            cp_async_bulk_1d(sf2_b, gSB_p, sb_bytes, mbar_full_2)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(3)

        if kp < total_kp:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step
            kp = kp + cutlass.Int32(1)

        if kp < total_kp:
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_1)


@cute.jit
def _mxfp8_ws_tma_consumer_64x128_3stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32, mbar_full_2: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32, mbar_empty_2: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..7 (2x4 layout, 32x32/warp -> 32 FP32 acc/thread) 3-stage BK=128 consumer."""
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)

    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(256 + (lb_row << cutlass.Int32(2)))

    a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
    ldB_off0 = cutlass.Uint32(8192 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(24576)
    st2 = smem_base + cutlass.Uint32(49152)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(768) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(768) + sf_b_off
    sf2_a = sf_base + cutlass.Uint32(1536) + sf_a_off
    sf2_b = sf_base + cutlass.Uint32(1536) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(2) < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

        mbarrier_wait_u32(mbar_full_1, full_parity)
        sfa0 = lds32(sf1_a)
        sfa1 = lds32(sf1_a + cutlass.Uint32(64))
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(st1, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc)

        mbarrier_wait_u32(mbar_full_2, full_parity)
        sfa0 = lds32(sf2_a)
        sfa1 = lds32(sf2_a + cutlass.Uint32(64))
        sfb0 = lds32(sf2_b)
        sfb1 = lds32(sf2_b + cutlass.Uint32(32))
        sfb2 = lds32(sf2_b + cutlass.Uint32(64))
        sfb3 = lds32(sf2_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(st2, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_2, acc)

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(3)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)
        kp = kp + cutlass.Int32(1)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_1, full_parity)
        sfa0 = lds32(sf1_a)
        sfa1 = lds32(sf1_a + cutlass.Uint32(64))
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_128x64_bk128(st1, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc)

    return acc


@cute.kernel
def _dense_mxfp8_bf16_64x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_64x128_3stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2,
            mbar_empty_0, mbar_empty_1, mbar_empty_2,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_64x128_3stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2,
            mbar_empty_0, mbar_empty_1, mbar_empty_2,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32cols_mi_pb(
            acc, 2, 0, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(5)),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_64x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_64x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_64x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_64x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_f2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e2 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_full_2 = cutlass.Uint32(s_mbar_f2.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())
    mbar_empty_2 = cutlass.Uint32(s_mbar_e2.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_2, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_64x128_3stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator, s_mbar_f2.iterator,
            mbar_full_0, mbar_full_1, mbar_full_2,
            mbar_empty_0, mbar_empty_1, mbar_empty_2,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_64x128_3stage(
            smem_base, sf_base,
            mbar_full_0, mbar_full_1, mbar_full_2,
            mbar_empty_0, mbar_empty_1, mbar_empty_2,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32cols_mi_pb(
            acc, 2, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(5)),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_64x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_64x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_64x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# -----------------------------------------------------------------------------
# BM=96, BN=128, BK=128 2-Stage WS 2D TMA (57.9 KiB, 288 threads 2x4+1, MI=3)
# -----------------------------------------------------------------------------

@cute.jit
def _mxfp8_compute_stage_96x128_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfa2: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """48 QMMA.SF.16832/warp over Swizzle<3,4,3> 96x128x128 stage (MI=3); early mbar_empty!"""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        if cutlass.const_expr(k32 == 0):
            ldA_k = ldA_off0
        else:
            ldA_k = ldA_off0 ^ cutlass.Uint32(k32 * 32)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa0, sfb0, sfb1, sfb2, sfb3, k32)
        a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(4096))

        _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa1, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 0, 0], acc[2, 0, 1], acc[2, 0, 2], acc[2, 0, 3],
            a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, sfa2, sfb0, k32, k32,
        )
        acc[2, 0, 0], acc[2, 0, 1], acc[2, 0, 2], acc[2, 0, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 1, 0], acc[2, 1, 1], acc[2, 1, 2], acc[2, 1, 3],
            a2_0, a2_1, a2_2, a2_3, b1_0, b1_1, sfa2, sfb1, k32, k32,
        )
        acc[2, 1, 0], acc[2, 1, 1], acc[2, 1, 2], acc[2, 1, 3] = r0, r1, r2, r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 2, 0], acc[2, 2, 1], acc[2, 2, 2], acc[2, 2, 3],
            a2_0, a2_1, a2_2, a2_3, b2_0, b2_1, sfa2, sfb2, k32, k32,
        )
        acc[2, 2, 0], acc[2, 2, 1], acc[2, 2, 2], acc[2, 2, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 3, 0], acc[2, 3, 1], acc[2, 3, 2], acc[2, 3, 3],
            a2_0, a2_1, a2_2, a2_3, b3_0, b3_1, sfa2, sfb3, k32, k32,
        )
        acc[2, 3, 0], acc[2, 3, 1], acc[2, 3, 2], acc[2, 3, 3] = r0, r1, r2, r3
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, 3)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, 3)
    _mma_row4_128(acc, 2, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, 3)


@cute.jit
def _mxfp8_ws_tma_producer_96x128_2stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr, mbar_full_1_ptr,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (96, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(96), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(512)
        tx_bytes = cutlass.Uint32(28672 + 512) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(384)
        sf1_a = sf_base + cutlass.Uint32(896)
        sf1_b = sf_base + cutlass.Uint32(1280)

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        kp_even_end = total_kp - cutlass.Int32(1)
        while kp < kp_even_end:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            kp1 = kp + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, kp1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_1)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(2)

        if kp < total_kp:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)


@cute.jit
def _mxfp8_ws_tma_consumer_96x128_2stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..7 (2x4 layout, 48x32/warp -> 48 FP32 acc/thread) 2-stage BK=128 consumer."""
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)
    m_w_base = warp_m * cutlass.Int32(48)

    acc = cute.make_rmem_tensor(cute.make_layout((3, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(384 + (lb_row << cutlass.Int32(2)))

    a_row0 = m_w_base + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
    ldB_off0 = cutlass.Uint32(12288 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(28672)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(896) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(896) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    kp_even_end = total_kp - cutlass.Int32(1)
    while kp < kp_even_end:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfa2 = lds32(sf0_a + cutlass.Uint32(128))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_96x128_bk128(
            st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

        mbarrier_wait_u32(mbar_full_1, full_parity)
        sfa0 = lds32(sf1_a)
        sfa1 = lds32(sf1_a + cutlass.Uint32(64))
        sfa2 = lds32(sf1_a + cutlass.Uint32(128))
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_96x128_bk128(
            st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc,
        )

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(2)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfa2 = lds32(sf0_a + cutlass.Uint32(128))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_96x128_bk128(
            st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

    return acc


@cute.kernel
def _dense_mxfp8_bf16_96x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1792,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(57344)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(95)) // cutlass.Int32(96)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(96)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_96x128_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator,
            mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_96x128_2stage(
            smem_base, sf_base, mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32cols_mi_pb(
            acc, 3, 0, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(48),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_96x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (96, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_96x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1792,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(57344)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(95)) // cutlass.Int32(96)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(96)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_96x128_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator,
            mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_96x128_2stage(
            smem_base, sf_base, mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32cols_mi_pb(
            acc, 3, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(48),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_96x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (96, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# -----------------------------------------------------------------------------
# BM=160, BN=128, BK=128 2-Stage WS 2D TMA (74.4 KiB, 288 threads 2x4+1, MI=5)
# -----------------------------------------------------------------------------

@cute.jit
def _mxfp8_compute_stage_160x128_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfa2: cutlass.Uint32,
    sfa3: cutlass.Uint32,
    sfa4: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """80 QMMA.SF.16832/warp over Swizzle<3,4,3> 160x128x128 stage (MI=5); early mbar_empty!"""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        if cutlass.const_expr(k32 == 0):
            ldA_k = ldA_off0
        else:
            ldA_k = ldA_off0 ^ cutlass.Uint32(k32 * 32)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa0, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(4096))

        _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa1, sfb0, sfb1, sfb2, sfb3, k32)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(6144))

        _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa2, sfb0, sfb1, sfb2, sfb3, k32)
        a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(8192))

        _mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                      sfa3, sfb0, sfb1, sfb2, sfb3, k32)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 0, 0], acc[4, 0, 1], acc[4, 0, 2], acc[4, 0, 3],
            a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, sfa4, sfb0, k32, k32,
        )
        acc[4, 0, 0], acc[4, 0, 1], acc[4, 0, 2], acc[4, 0, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 1, 0], acc[4, 1, 1], acc[4, 1, 2], acc[4, 1, 3],
            a2_0, a2_1, a2_2, a2_3, b1_0, b1_1, sfa4, sfb1, k32, k32,
        )
        acc[4, 1, 0], acc[4, 1, 1], acc[4, 1, 2], acc[4, 1, 3] = r0, r1, r2, r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 2, 0], acc[4, 2, 1], acc[4, 2, 2], acc[4, 2, 3],
            a2_0, a2_1, a2_2, a2_3, b2_0, b2_1, sfa4, sfb2, k32, k32,
        )
        acc[4, 2, 0], acc[4, 2, 1], acc[4, 2, 2], acc[4, 2, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 3, 0], acc[4, 3, 1], acc[4, 3, 2], acc[4, 3, 3],
            a2_0, a2_1, a2_2, a2_3, b3_0, b3_1, sfa4, sfb3, k32, k32,
        )
        acc[4, 3, 0], acc[4, 3, 1], acc[4, 3, 2], acc[4, 3, 3] = r0, r1, r2, r3
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, 3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, 3)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(6144))

    _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, 3)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(8192))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, 3)
    _mma_row4_128(acc, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa4, sfb0, sfb1, sfb2, sfb3, 3)


@cute.jit
def _mxfp8_ws_tma_producer_160x128_2stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_full_0_ptr, mbar_full_1_ptr,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (160, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(160), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        sb_bytes = cutlass.Uint32(512)
        tx_bytes = cutlass.Uint32(36864 + 512) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        sf0_a = sf_base
        sf0_b = sf_base + cutlass.Uint32(640)
        sf1_a = sf_base + cutlass.Uint32(1152)
        sf1_b = sf_base + cutlass.Uint32(1792)

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        kp_even_end = total_kp - cutlass.Int32(1)
        while kp < kp_even_end:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            kp1 = kp + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_empty_1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp1)], tAsA1, tma_bar_ptr=mbar_full_1_ptr)
            cute.copy(tma_b, tBgB[(None, kp1)], tBsB1, tma_bar_ptr=mbar_full_1_ptr)
            cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
            cp_async_bulk_1d(sf1_b, gSB_p, sb_bytes, mbar_full_1)
            gSA_p = gSA_p + gSA_step
            gSB_p = gSB_p + gSB_step

            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(2)

        if kp < total_kp:
            mbarrier_wait_u32(mbar_empty_0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=mbar_full_0_ptr)
            cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=mbar_full_0_ptr)
            cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
            cp_async_bulk_1d(sf0_b, gSB_p, sb_bytes, mbar_full_0)


@cute.jit
def _mxfp8_ws_tma_consumer_160x128_2stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_full_0: cutlass.Uint32, mbar_full_1: cutlass.Uint32,
    mbar_empty_0: cutlass.Uint32, mbar_empty_1: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..7 (2x4 layout, 80x32/warp -> 80 FP32 acc/thread) 2-stage BK=128 consumer."""
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)
    m_w_base = warp_m * cutlass.Int32(80)

    acc = cute.make_rmem_tensor(cute.make_layout((5, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b_off = cutlass.Uint32(640 + (lb_row << cutlass.Int32(2)))

    a_row0 = m_w_base + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
    ldB_off0 = cutlass.Uint32(20480 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

    st0 = smem_base
    st1 = smem_base + cutlass.Uint32(36864)
    sf0_a = sf_base + sf_a_off
    sf0_b = sf_base + sf_b_off
    sf1_a = sf_base + cutlass.Uint32(1152) + sf_a_off
    sf1_b = sf_base + cutlass.Uint32(1152) + sf_b_off

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    kp_even_end = total_kp - cutlass.Int32(1)
    while kp < kp_even_end:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfa2 = lds32(sf0_a + cutlass.Uint32(128))
        sfa3 = lds32(sf0_a + cutlass.Uint32(192))
        sfa4 = lds32(sf0_a + cutlass.Uint32(256))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_160x128_bk128(
            st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

        mbarrier_wait_u32(mbar_full_1, full_parity)
        sfa0 = lds32(sf1_a)
        sfa1 = lds32(sf1_a + cutlass.Uint32(64))
        sfa2 = lds32(sf1_a + cutlass.Uint32(128))
        sfa3 = lds32(sf1_a + cutlass.Uint32(192))
        sfa4 = lds32(sf1_a + cutlass.Uint32(256))
        sfb0 = lds32(sf1_b)
        sfb1 = lds32(sf1_b + cutlass.Uint32(32))
        sfb2 = lds32(sf1_b + cutlass.Uint32(64))
        sfb3 = lds32(sf1_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_160x128_bk128(
            st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc,
        )

        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(2)

    if kp < total_kp:
        mbarrier_wait_u32(mbar_full_0, full_parity)
        sfa0 = lds32(sf0_a)
        sfa1 = lds32(sf0_a + cutlass.Uint32(64))
        sfa2 = lds32(sf0_a + cutlass.Uint32(128))
        sfa3 = lds32(sf0_a + cutlass.Uint32(192))
        sfa4 = lds32(sf0_a + cutlass.Uint32(256))
        sfb0 = lds32(sf0_b)
        sfb1 = lds32(sf0_b + cutlass.Uint32(32))
        sfb2 = lds32(sf0_b + cutlass.Uint32(64))
        sfb3 = lds32(sf0_b + cutlass.Uint32(96))
        _mxfp8_compute_stage_160x128_bk128(
            st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
        )

    return acc


@cute.kernel
def _dense_mxfp8_bf16_160x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((160, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(159)) // cutlass.Int32(160)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(160)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_160x128_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator,
            mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_160x128_2stage(
            smem_base, sf_base, mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32cols_mi_pb(
            acc, 5, 0, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(80),
            col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_160x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((160, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (160, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_160x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((160, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(159)) // cutlass.Int32(160)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(160)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        _mxfp8_ws_tma_producer_160x128_2stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sf_base,
            s_mbar_f0.iterator, s_mbar_f1.iterator,
            mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_160x128_2stage(
            smem_base, sf_base, mbar_full_0, mbar_full_1, mbar_empty_0, mbar_empty_1,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32cols_mi_pb(
            acc, 5, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(80),
            col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_160x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((160, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (160, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# Pass 3 Polish Kernels:
#   - dense_mxfp8_{bf16,quant}_16x64_sm120: 8-stage WS 2D TMA 16x64x128 (1x2 math + 1 TMA, 83.1 KiB, 1 CTA/SM)
#   - dense_mxfp8_splitk_96x128_sm120:      2-stage WS 2D TMA 96x128x128  (2x4 math + 1 TMA, MI=3) -> BF16 partials
#   - dense_mxfp8_splitk_128x128_sm120:     2-stage WS 2D TMA 128x128x128 (2x4 math + 1 TMA, MI=4) -> BF16 partials
#   - dense_splitk_reduce_{bf16p,quant_bf16p}_sm120: 1x ldg128_nc/slice BF16-partial Split-K reducers
# =============================================================================

@cute.jit
def _mxfp8_compute_stage_16x64_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """16 QMMA.SF.16832/warp over Swizzle<3,4,3> 16x64x128 stage; early mbar_empty!"""
    a0, a1, a2, a3 = ldmatrix_x4(stage_base + ldA_off0)
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        _mma_row4_1d(
            acc, a0, a1, a2, a3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa0, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a0, a1, a2, a3 = ldmatrix_x4(stage_base + ldA_nxt)
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _mma_row4_1d(
        acc, a0, a1, a2, a3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa0, sfb0, sfb1, sfb2, sfb3, 3,
    )


@cute.jit
def _mxfp8_prod_16x64_step(
    tma_a, tAgA, tAsA,
    tma_b, tBgB, tBsB,
    sf_a: cutlass.Uint32, sf_b: cutlass.Uint32,
    gSA_p: cutlass.Uint64, gSB_p: cutlass.Uint64,
    sa_bytes: cutlass.Uint32, tx_bytes: cutlass.Uint32,
    mbar_full_ptr, mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32, empty_parity: cutlass.Int32,
    kp: cutlass.Int32,
):
    mbarrier_wait_u32(mbar_empty, empty_parity)
    mbarrier_arrive_expect_tx_u32(mbar_full, tx_bytes)
    cute.copy(tma_a, tAgA[(None, kp)], tAsA, tma_bar_ptr=mbar_full_ptr)
    cute.copy(tma_b, tBgB[(None, kp)], tBsB, tma_bar_ptr=mbar_full_ptr)
    cp_async_bulk_1d(sf_a, gSA_p, sa_bytes, mbar_full)
    cp_async_bulk_1d(sf_b, gSB_p, cutlass.Uint32(256), mbar_full)


@cute.jit
def _mxfp8_cons_16x64_step(
    st_base: cutlass.Uint32,
    sf_a: cutlass.Uint32,
    sf_b: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    full_parity: cutlass.Int32,
    acc: cute.Tensor,
):
    mbarrier_wait_u32(mbar_full, full_parity)
    sfa0 = lds32(sf_a)
    sfb0 = lds32(sf_b)
    sfb1 = lds32(sf_b + cutlass.Uint32(32))
    sfb2 = lds32(sf_b + cutlass.Uint32(64))
    sfb3 = lds32(sf_b + cutlass.Uint32(96))
    _mxfp8_compute_stage_16x64_bk128(
        st_base, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty, acc,
    )


@cute.jit
def _mxfp8_ws_tma_producer_32x64_bk128_6stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sA2: cute.Tensor, sB2: cute.Tensor,
    sA3: cute.Tensor, sB3: cute.Tensor,
    sA4: cute.Tensor, sB4: cute.Tensor,
    sA5: cute.Tensor, sB5: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, mbar_f3_ptr, mbar_f4_ptr, mbar_f5_ptr,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32, mbar_f2: cutlass.Uint32,
    mbar_f3: cutlass.Uint32, mbar_f4: cutlass.Uint32, mbar_f5: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32, mbar_e2: cutlass.Uint32,
    mbar_e3: cutlass.Uint32, mbar_e4: cutlass.Uint32, mbar_e5: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    """6-stage 32x64x128 WS-TMA producer (128B full-cache-line TMA + 1D bulk scales, 768-K in flight)."""
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (32, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA3, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA3, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA4, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA4, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA5, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA5, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB3, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB3, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB4, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB4, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB5, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB5, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(32), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        tx_bytes = cutlass.Uint32(12544) + sa_bytes  # 4096 (sA) + 8192 (sB) + 256 (sB_sf) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(5) < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f0_ptr, mbar_f0, mbar_e0, empty_parity, kp)
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f1_ptr, mbar_f1, mbar_e1, empty_parity, kp + cutlass.Int32(1))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f2_ptr, mbar_f2, mbar_e2, empty_parity, kp + cutlass.Int32(2))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA3, tma_b, tBgB, tBsB3, sf_base + cutlass.Uint32(1152), sf_base + cutlass.Uint32(1280), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f3_ptr, mbar_f3, mbar_e3, empty_parity, kp + cutlass.Int32(3))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA4, tma_b, tBgB, tBsB4, sf_base + cutlass.Uint32(1536), sf_base + cutlass.Uint32(1664), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f4_ptr, mbar_f4, mbar_e4, empty_parity, kp + cutlass.Int32(4))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA5, tma_b, tBgB, tBsB5, sf_base + cutlass.Uint32(1920), sf_base + cutlass.Uint32(2048), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f5_ptr, mbar_f5, mbar_e5, empty_parity, kp + cutlass.Int32(5))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(6)

        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f0_ptr, mbar_f0, mbar_e0, empty_parity, kp)
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            kp = kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f1_ptr, mbar_f1, mbar_e1, empty_parity, kp)
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            kp = kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f2_ptr, mbar_f2, mbar_e2, empty_parity, kp)
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            kp = kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA3, tma_b, tBgB, tBsB3, sf_base + cutlass.Uint32(1152), sf_base + cutlass.Uint32(1280), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f3_ptr, mbar_f3, mbar_e3, empty_parity, kp)
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            kp = kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA4, tma_b, tBgB, tBsB4, sf_base + cutlass.Uint32(1536), sf_base + cutlass.Uint32(1664), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f4_ptr, mbar_f4, mbar_e4, empty_parity, kp)


@cute.jit
def _mxfp8_ws_tma_consumer_32x64_bk128_6stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32, mbar_f2: cutlass.Uint32,
    mbar_f3: cutlass.Uint32, mbar_f4: cutlass.Uint32, mbar_f5: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32, mbar_e2: cutlass.Uint32,
    mbar_e3: cutlass.Uint32, mbar_e4: cutlass.Uint32, mbar_e5: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Warps 0..3 (2x2 layout, 16x32/warp) 6-stage BK=128 consumer reusing _mxfp8_cons_16x64_step."""
    warp_m = warp_id >> cutlass.Int32(1)
    warp_n = warp_id & cutlass.Int32(1)

    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(4)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sf_a = sf_base + cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b = sf_base + cutlass.Uint32(128 + (lb_row << cutlass.Int32(2)))

    a_row0 = (warp_m << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
    ldB_off0 = cutlass.Uint32(4096 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(5) < total_kp:
        _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(12288), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(24576), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(36864), sf_a + cutlass.Uint32(1152), sf_b + cutlass.Uint32(1152), ldA_off0, ldB_off0, mbar_f3, mbar_e3, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(49152), sf_a + cutlass.Uint32(1536), sf_b + cutlass.Uint32(1536), ldA_off0, ldB_off0, mbar_f4, mbar_e4, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(61440), sf_a + cutlass.Uint32(1920), sf_b + cutlass.Uint32(1920), ldA_off0, ldB_off0, mbar_f5, mbar_e5, full_parity, acc)
        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(6)

    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(12288), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(24576), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(36864), sf_a + cutlass.Uint32(1152), sf_b + cutlass.Uint32(1152), ldA_off0, ldB_off0, mbar_f3, mbar_e3, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(49152), sf_a + cutlass.Uint32(1536), sf_b + cutlass.Uint32(1536), ldA_off0, ldB_off0, mbar_f4, mbar_e4, full_parity, acc)

    return acc


@cute.jit
def _mxfp8_ws_tma_producer_16x64_8stage(
    tma_a, mA_tma: cute.Tensor,
    tma_b, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    sA0: cute.Tensor, sB0: cute.Tensor,
    sA1: cute.Tensor, sB1: cute.Tensor,
    sA2: cute.Tensor, sB2: cute.Tensor,
    sA3: cute.Tensor, sB3: cute.Tensor,
    sA4: cute.Tensor, sB4: cute.Tensor,
    sA5: cute.Tensor, sB5: cute.Tensor,
    sA6: cute.Tensor, sB6: cute.Tensor,
    sA7: cute.Tensor, sB7: cute.Tensor,
    sf_base: cutlass.Uint32,
    mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, mbar_f3_ptr,
    mbar_f4_ptr, mbar_f5_ptr, mbar_f6_ptr, mbar_f7_ptr,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32, mbar_f2: cutlass.Uint32, mbar_f3: cutlass.Uint32,
    mbar_f4: cutlass.Uint32, mbar_f5: cutlass.Uint32, mbar_f6: cutlass.Uint32, mbar_f7: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32, mbar_e2: cutlass.Uint32, mbar_e3: cutlass.Uint32,
    mbar_e4: cutlass.Uint32, mbar_e5: cutlass.Uint32, mbar_e6: cutlass.Uint32, mbar_e7: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    N: cutlass.Int32, m_pad: cutlass.Int32,
    total_kp: cutlass.Int32, lane: cutlass.Int32,
):
    if lane == cutlass.Int32(0):
        gA_tile = cute.local_tile(mA_tma, (16, 128), (tm, None))
        gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
        tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA3, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA3, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA4, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA4, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA5, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA5, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA6, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA6, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tAsA7, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA7, 0, 2), cute.group_modes(gA_tile, 0, 2))
        tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB3, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB3, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB4, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB4, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB5, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB5, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB6, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB6, 0, 2), cute.group_modes(gB_tile, 0, 2))
        tBsB7, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB7, 0, 2), cute.group_modes(gB_tile, 0, 2))

        sa_rows = min_i32(cutlass.Int32(16), m_pad - m0)
        sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
        tx_bytes = cutlass.Uint32(10496) + sa_bytes

        gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(m0) << cutlass.Int64(2))
        gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
        gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(n0) << cutlass.Int64(2))
        gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        empty_parity = cutlass.Int32(1)
        kp = cutlass.Int32(0)
        while kp + cutlass.Int32(7) < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f0_ptr, mbar_f0, mbar_e0, empty_parity, kp)
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f1_ptr, mbar_f1, mbar_e1, empty_parity, kp + cutlass.Int32(1))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f2_ptr, mbar_f2, mbar_e2, empty_parity, kp + cutlass.Int32(2))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA3, tma_b, tBgB, tBsB3, sf_base + cutlass.Uint32(1152), sf_base + cutlass.Uint32(1280), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f3_ptr, mbar_f3, mbar_e3, empty_parity, kp + cutlass.Int32(3))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA4, tma_b, tBgB, tBsB4, sf_base + cutlass.Uint32(1536), sf_base + cutlass.Uint32(1664), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f4_ptr, mbar_f4, mbar_e4, empty_parity, kp + cutlass.Int32(4))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA5, tma_b, tBgB, tBsB5, sf_base + cutlass.Uint32(1920), sf_base + cutlass.Uint32(2048), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f5_ptr, mbar_f5, mbar_e5, empty_parity, kp + cutlass.Int32(5))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA6, tma_b, tBgB, tBsB6, sf_base + cutlass.Uint32(2304), sf_base + cutlass.Uint32(2432), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f6_ptr, mbar_f6, mbar_e6, empty_parity, kp + cutlass.Int32(6))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA7, tma_b, tBgB, tBsB7, sf_base + cutlass.Uint32(2688), sf_base + cutlass.Uint32(2816), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f7_ptr, mbar_f7, mbar_e7, empty_parity, kp + cutlass.Int32(7))
            gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step
            empty_parity = empty_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(8)

        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f0_ptr, mbar_f0, mbar_e0, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f1_ptr, mbar_f1, mbar_e1, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f2_ptr, mbar_f2, mbar_e2, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA3, tma_b, tBgB, tBsB3, sf_base + cutlass.Uint32(1152), sf_base + cutlass.Uint32(1280), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f3_ptr, mbar_f3, mbar_e3, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA4, tma_b, tBgB, tBsB4, sf_base + cutlass.Uint32(1536), sf_base + cutlass.Uint32(1664), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f4_ptr, mbar_f4, mbar_e4, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA5, tma_b, tBgB, tBsB5, sf_base + cutlass.Uint32(1920), sf_base + cutlass.Uint32(2048), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f5_ptr, mbar_f5, mbar_e5, empty_parity, kp)
            gSA_p, gSB_p, kp = gSA_p + gSA_step, gSB_p + gSB_step, kp + cutlass.Int32(1)
        if kp < total_kp:
            _mxfp8_prod_16x64_step(tma_a, tAgA, tAsA6, tma_b, tBgB, tBsB6, sf_base + cutlass.Uint32(2304), sf_base + cutlass.Uint32(2432), gSA_p, gSB_p, sa_bytes, tx_bytes, mbar_f6_ptr, mbar_f6, mbar_e6, empty_parity, kp)


@cute.jit
def _mxfp8_ws_tma_consumer_16x64_8stage(
    smem_base: cutlass.Uint32,
    sf_base: cutlass.Uint32,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32, mbar_f2: cutlass.Uint32, mbar_f3: cutlass.Uint32,
    mbar_f4: cutlass.Uint32, mbar_f5: cutlass.Uint32, mbar_f6: cutlass.Uint32, mbar_f7: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32, mbar_e2: cutlass.Uint32, mbar_e3: cutlass.Uint32,
    mbar_e4: cutlass.Uint32, mbar_e5: cutlass.Uint32, mbar_e6: cutlass.Uint32, mbar_e7: cutlass.Uint32,
    total_kp: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
):
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_id << cutlass.Int32(5)) + group
    sf_a = sf_base + cutlass.Uint32(la_row << cutlass.Int32(2))
    sf_b = sf_base + cutlass.Uint32(128 + (lb_row << cutlass.Int32(2)))

    a_row0 = lane & cutlass.Int32(15)
    a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_id << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
    ldB_off0 = cutlass.Uint32(2048 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

    full_parity = cutlass.Int32(0)
    kp = cutlass.Int32(0)
    while kp + cutlass.Int32(7) < total_kp:
        _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(10240), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(20480), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(30720), sf_a + cutlass.Uint32(1152), sf_b + cutlass.Uint32(1152), ldA_off0, ldB_off0, mbar_f3, mbar_e3, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(40960), sf_a + cutlass.Uint32(1536), sf_b + cutlass.Uint32(1536), ldA_off0, ldB_off0, mbar_f4, mbar_e4, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(51200), sf_a + cutlass.Uint32(1920), sf_b + cutlass.Uint32(1920), ldA_off0, ldB_off0, mbar_f5, mbar_e5, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(61440), sf_a + cutlass.Uint32(2304), sf_b + cutlass.Uint32(2304), ldA_off0, ldB_off0, mbar_f6, mbar_e6, full_parity, acc)
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(71680), sf_a + cutlass.Uint32(2688), sf_b + cutlass.Uint32(2688), ldA_off0, ldB_off0, mbar_f7, mbar_e7, full_parity, acc)
        full_parity = full_parity ^ cutlass.Int32(1)
        kp = kp + cutlass.Int32(8)

    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(10240), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(20480), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(30720), sf_a + cutlass.Uint32(1152), sf_b + cutlass.Uint32(1152), ldA_off0, ldB_off0, mbar_f3, mbar_e3, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(40960), sf_a + cutlass.Uint32(1536), sf_b + cutlass.Uint32(1536), ldA_off0, ldB_off0, mbar_f4, mbar_e4, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(51200), sf_a + cutlass.Uint32(1920), sf_b + cutlass.Uint32(1920), ldA_off0, ldB_off0, mbar_f5, mbar_e5, full_parity, acc)
        kp = kp + cutlass.Int32(1)
    if kp < total_kp:
        _mxfp8_cons_16x64_step(smem_base + cutlass.Uint32(61440), sf_a + cutlass.Uint32(2304), sf_b + cutlass.Uint32(2304), ldA_off0, ldB_off0, mbar_f6, mbar_e6, full_parity, acc)

    return acc


@cute.kernel
def _dense_mxfp8_bf16_16x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA6 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB6 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA7 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB7 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((3072,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((16,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(81920)
    mb_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f0, mbar_f1 = mb_base, mb_base + cutlass.Uint32(8)
    mbar_f2, mbar_f3 = mb_base + cutlass.Uint32(16), mb_base + cutlass.Uint32(24)
    mbar_f4, mbar_f5 = mb_base + cutlass.Uint32(32), mb_base + cutlass.Uint32(40)
    mbar_f6, mbar_f7 = mb_base + cutlass.Uint32(48), mb_base + cutlass.Uint32(56)
    mbar_e0, mbar_e1 = mb_base + cutlass.Uint32(64), mb_base + cutlass.Uint32(72)
    mbar_e2, mbar_e3 = mb_base + cutlass.Uint32(80), mb_base + cutlass.Uint32(88)
    mbar_e4, mbar_e5 = mb_base + cutlass.Uint32(96), mb_base + cutlass.Uint32(104)
    mbar_e6, mbar_e7 = mb_base + cutlass.Uint32(112), mb_base + cutlass.Uint32(120)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f6, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f7, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e2, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e3, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e4, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e5, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e6, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e7, cutlass.Int32(64))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(2):
        it = s_mbar.iterator
        _mxfp8_ws_tma_producer_16x64_8stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sA6, sB6, sA7, sB7, sf_base,
            it, it + 1, it + 2, it + 3, it + 4, it + 5, it + 6, it + 7,
            mbar_f0, mbar_f1, mbar_f2, mbar_f3, mbar_f4, mbar_f5, mbar_f6, mbar_f7,
            mbar_e0, mbar_e1, mbar_e2, mbar_e3, mbar_e4, mbar_e5, mbar_e6, mbar_e7,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + (warp_id << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_16x64_8stage(
            smem_base, sf_base,
            mbar_f0, mbar_f1, mbar_f2, mbar_f3, mbar_f4, mbar_f5, mbar_f6, mbar_f7,
            mbar_e0, mbar_e1, mbar_e2, mbar_e3, mbar_e4, mbar_e5, mbar_e6, mbar_e7,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_bf16_32x64_pb(
            acc, bw0, bw1, bw2, bw3, res_u16, cutlass.Uint64(D_u16.iterator.toint()),
            m0, col_w, M, N, has_bias, has_res, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_bf16_16x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, res_u16: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, has_res: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    A_u8, B_u8, SA_i32, SB_i32, D_u16 = mxfp8_bf16_views(A_u8, B_u8, SA_i32, SB_i32, D_u16)
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_bf16_16x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS3, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_bf16_16x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS3, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_quant_16x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA4 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB4 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA5 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB5 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA6 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB6 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA7 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB7 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((3072,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((16,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(81920)
    mb_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f0, mbar_f1 = mb_base, mb_base + cutlass.Uint32(8)
    mbar_f2, mbar_f3 = mb_base + cutlass.Uint32(16), mb_base + cutlass.Uint32(24)
    mbar_f4, mbar_f5 = mb_base + cutlass.Uint32(32), mb_base + cutlass.Uint32(40)
    mbar_f6, mbar_f7 = mb_base + cutlass.Uint32(48), mb_base + cutlass.Uint32(56)
    mbar_e0, mbar_e1 = mb_base + cutlass.Uint32(64), mb_base + cutlass.Uint32(72)
    mbar_e2, mbar_e3 = mb_base + cutlass.Uint32(80), mb_base + cutlass.Uint32(88)
    mbar_e4, mbar_e5 = mb_base + cutlass.Uint32(96), mb_base + cutlass.Uint32(104)
    mbar_e6, mbar_e7 = mb_base + cutlass.Uint32(112), mb_base + cutlass.Uint32(120)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f4, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f5, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f6, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f7, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e2, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e3, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e4, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e5, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e6, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e7, cutlass.Int32(64))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(6)
    total_kp = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(2):
        it = s_mbar.iterator
        _mxfp8_ws_tma_producer_16x64_8stage(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
            sA0, sB0, sA1, sB1, sA2, sB2, sA3, sB3, sA4, sB4, sA5, sB5, sA6, sB6, sA7, sB7, sf_base,
            it, it + 1, it + 2, it + 3, it + 4, it + 5, it + 6, it + 7,
            mbar_f0, mbar_f1, mbar_f2, mbar_f3, mbar_f4, mbar_f5, mbar_f6, mbar_f7,
            mbar_e0, mbar_e1, mbar_e2, mbar_e3, mbar_e4, mbar_e5, mbar_e6, mbar_e7,
            tm, tn, m0, n0, N, m_pad, total_kp, lane,
        )
    else:
        col_w = n0 + (warp_id << cutlass.Int32(5))
        tid = lane & cutlass.Int32(3)
        bw0, bw1, bw2, bw3 = _prefetch_bias_4x_u32(bias_u16, col_w, tid, has_bias)
        acc = _mxfp8_ws_tma_consumer_16x64_8stage(
            smem_base, sf_base,
            mbar_f0, mbar_f1, mbar_f2, mbar_f3, mbar_f4, mbar_f5, mbar_f6, mbar_f7,
            mbar_e0, mbar_e1, mbar_e2, mbar_e3, mbar_e4, mbar_e5, mbar_e6, mbar_e7,
            total_kp, warp_id, lane,
        )
        _epilogue_reg_quant_32x64_pb(
            acc, bw0, bw1, bw2, bw3,
            cutlass.Uint64(out_q_u8.iterator.toint()),
            cutlass.Uint64(out_sf_i32.iterator.toint()),
            m0, col_w, M, N, m_pad, has_bias, act_code,
            lane >> cutlass.Int32(2), tid,
        )


@cute.jit
def dense_mxfp8_quant_16x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    bias_u16: cute.Tensor, out_q_u8: cute.Tensor, out_sf_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32, m_pad: cutlass.Int32,
    has_bias: cutlass.Int32, act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_quant_16x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS3, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_quant_16x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
            M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS3, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_splitk_96x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    m_pad: cutlass.Int32, split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1792,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(57344)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(95)) // cutlass.Int32(96)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(96)
    n0 = tn << cutlass.Int32(7)

    total_kp = K >> cutlass.Int32(7)
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (96, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(96), m_pad - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(28672 + 512) + sa_bytes

            gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2))
            gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
            gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2))
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

            sf0_a = sf_base
            sf0_b = sf_base + cutlass.Uint32(384)
            sf1_a = sf_base + cutlass.Uint32(896)
            sf1_b = sf_base + cutlass.Uint32(1280)

            empty_parity = cutlass.Int32(1)
            kp = kp_start
            kp_even_end = kp_end - cutlass.Int32(1)
            while kp < kp_even_end:
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf0_b, gSB_p, cutlass.Uint32(512), mbar_full_0)
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step

                kp1 = kp + cutlass.Int32(1)
                mbarrier_wait_u32(mbar_empty_1, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp1)], tAsA1, tma_bar_ptr=s_mbar_f1.iterator)
                cute.copy(tma_b, tBgB[(None, kp1)], tBsB1, tma_bar_ptr=s_mbar_f1.iterator)
                cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
                cp_async_bulk_1d(sf1_b, gSB_p, cutlass.Uint32(512), mbar_full_1)
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step

                empty_parity = empty_parity ^ cutlass.Int32(1)
                kp = kp + cutlass.Int32(2)

            if kp < kp_end:
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf0_b, gSB_p, cutlass.Uint32(512), mbar_full_0)
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        m_w_base = warp_m * cutlass.Int32(48)
        n_w_base = warp_n << cutlass.Int32(5)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        acc = cute.make_rmem_tensor(cute.make_layout((3, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
        acc.fill(0.0)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(384 + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(12288 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        st0 = smem_base
        st1 = smem_base + cutlass.Uint32(28672)
        sf0_a = sf_base + sf_a_off
        sf0_b = sf_base + sf_b_off
        sf1_a = sf_base + cutlass.Uint32(896) + sf_a_off
        sf1_b = sf_base + cutlass.Uint32(896) + sf_b_off

        full_parity = cutlass.Int32(0)
        kp = kp_start
        kp_even_end = kp_end - cutlass.Int32(1)
        while kp < kp_even_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sfa0 = lds32(sf0_a)
            sfa1 = lds32(sf0_a + cutlass.Uint32(64))
            sfa2 = lds32(sf0_a + cutlass.Uint32(128))
            sfb0 = lds32(sf0_b)
            sfb1 = lds32(sf0_b + cutlass.Uint32(32))
            sfb2 = lds32(sf0_b + cutlass.Uint32(64))
            sfb3 = lds32(sf0_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_96x128_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

            mbarrier_wait_u32(mbar_full_1, full_parity)
            sfa0 = lds32(sf1_a)
            sfa1 = lds32(sf1_a + cutlass.Uint32(64))
            sfa2 = lds32(sf1_a + cutlass.Uint32(128))
            sfb0 = lds32(sf1_b)
            sfb1 = lds32(sf1_b + cutlass.Uint32(32))
            sfb2 = lds32(sf1_b + cutlass.Uint32(64))
            sfb3 = lds32(sf1_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_96x128_bk128(st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc)

            full_parity = full_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(2)

        if kp < kp_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sfa0 = lds32(sf0_a)
            sfa1 = lds32(sf0_a + cutlass.Uint32(64))
            sfa2 = lds32(sf0_a + cutlass.Uint32(128))
            sfb0 = lds32(sf0_b)
            sfb1 = lds32(sf0_b + cutlass.Uint32(32))
            sfb2 = lds32(sf0_b + cutlass.Uint32(64))
            sfb3 = lds32(sf0_b + cutlass.Uint32(96))
            _mxfp8_compute_stage_96x128_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _store_splitk_partials_bf16_32cols_mi(
            acc, 3, gP_base, slice_base, m0 + m_w_base, n0 + n_w_base, M, N, group, tid,
        )


@cute.jit
def dense_mxfp8_splitk_96x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    m_pad: cutlass.Int32, split_k: cutlass.Int32, swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (96, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_splitk_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_splitk_96x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_mxfp8_splitk_128x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    m_pad: cutlass.Int32, split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    s_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(65536)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(7)

    total_kp = K >> cutlass.Int32(7)
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(128), m_pad - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(33280) + sa_bytes

            gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(m_pad) + cutlass.Int64(m0)) << cutlass.Int64(2))
            gSA_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
            gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64((cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n0)) << cutlass.Int64(2))
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

            sf0_a = sf_base
            sf0_b = sf_base + cutlass.Uint32(512)
            sf1_a = sf_base + cutlass.Uint32(1024)
            sf1_b = sf_base + cutlass.Uint32(1536)

            empty_parity = cutlass.Int32(1)
            kp = kp_start
            kp_even_end = kp_end - cutlass.Int32(1)
            while kp < kp_even_end:
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf0_b, gSB_p, cutlass.Uint32(512), mbar_full_0)
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step

                kp1 = kp + cutlass.Int32(1)
                mbarrier_wait_u32(mbar_empty_1, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp1)], tAsA1, tma_bar_ptr=s_mbar_f1.iterator)
                cute.copy(tma_b, tBgB[(None, kp1)], tBsB1, tma_bar_ptr=s_mbar_f1.iterator)
                cp_async_bulk_1d(sf1_a, gSA_p, sa_bytes, mbar_full_1)
                cp_async_bulk_1d(sf1_b, gSB_p, cutlass.Uint32(512), mbar_full_1)
                gSA_p, gSB_p = gSA_p + gSA_step, gSB_p + gSB_step

                empty_parity = empty_parity ^ cutlass.Int32(1)
                kp = kp + cutlass.Int32(2)

            if kp < kp_end:
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kp)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kp)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf0_a, gSA_p, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf0_b, gSB_p, cutlass.Uint32(512), mbar_full_0)
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        m_w_base = warp_m << cutlass.Int32(6)
        n_w_base = warp_n << cutlass.Int32(5)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
        acc.fill(0.0)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(16384 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        st0 = smem_base
        st1 = smem_base + cutlass.Uint32(32768)
        sf0_a = sf_base + sf_a_off
        sf0_b = sf_base + sf_b_off
        sf1_a = sf_base + cutlass.Uint32(1024) + sf_a_off
        sf1_b = sf_base + cutlass.Uint32(1024) + sf_b_off

        full_parity = cutlass.Int32(0)
        kp = kp_start
        kp_even_end = kp_end - cutlass.Int32(1)
        while kp < kp_even_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sfa0 = lds32(sf0_a)
            sfa1 = lds32(sf0_a + cutlass.Uint32(64))
            sfa2 = lds32(sf0_a + cutlass.Uint32(128))
            sfa3 = lds32(sf0_a + cutlass.Uint32(192))
            sfb0 = lds32(sf0_b)
            sfb1 = lds32(sf0_b + cutlass.Uint32(32))
            sfb2 = lds32(sf0_b + cutlass.Uint32(64))
            sfb3 = lds32(sf0_b + cutlass.Uint32(96))
            _compute_stage_128x128_bk128_contig(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

            mbarrier_wait_u32(mbar_full_1, full_parity)
            sfa0 = lds32(sf1_a)
            sfa1 = lds32(sf1_a + cutlass.Uint32(64))
            sfa2 = lds32(sf1_a + cutlass.Uint32(128))
            sfa3 = lds32(sf1_a + cutlass.Uint32(192))
            sfb0 = lds32(sf1_b)
            sfb1 = lds32(sf1_b + cutlass.Uint32(32))
            sfb2 = lds32(sf1_b + cutlass.Uint32(64))
            sfb3 = lds32(sf1_b + cutlass.Uint32(96))
            _compute_stage_128x128_bk128_contig(st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc)

            full_parity = full_parity ^ cutlass.Int32(1)
            kp = kp + cutlass.Int32(2)

        if kp < kp_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sfa0 = lds32(sf0_a)
            sfa1 = lds32(sf0_a + cutlass.Uint32(64))
            sfa2 = lds32(sf0_a + cutlass.Uint32(128))
            sfa3 = lds32(sf0_a + cutlass.Uint32(192))
            sfb0 = lds32(sf0_b)
            sfb1 = lds32(sf0_b + cutlass.Uint32(32))
            sfb2 = lds32(sf0_b + cutlass.Uint32(64))
            sfb3 = lds32(sf0_b + cutlass.Uint32(96))
            _compute_stage_128x128_bk128_contig(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _store_splitk_partials_bf16_32cols_mi(
            acc, 4, gP_base, slice_base, m0 + m_w_base, n0 + n_w_base, M, N, group, tid,
        )


@cute.jit
def dense_mxfp8_splitk_128x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    m_pad: cutlass.Int32, split_k: cutlass.Int32, swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_mxfp8_splitk_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_mxfp8_splitk_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, m_pad, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_splitk_reduce_bf16p_kernel(
    partials_u16: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    """BF16-partial Split-K reducer (1x ldg128_nc per slice = 50% traffic & 50% loads vs FP32 partials)."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    mn = cutlass.Int64(M) * cutlass.Int64(N)
    mn_octs = mn >> cutlass.Int64(3)
    mn_bytes = cutlass.Uint64(mn << cutlass.Int64(1))
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    gP_base = cutlass.Uint64(partials_u16.iterator.toint())
    gD_base = cutlass.Uint64(D_u16.iterator.toint())
    has_epi = has_bias | has_res | act_code
    t = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    while t < mn_octs:
        idx = t << cutlass.Int64(3)
        p_ptr = gP_base + cutlass.Uint64(idx << cutlass.Int64(1))
        acc0 = cutlass.Float32(0.0)
        acc1 = cutlass.Float32(0.0)
        acc2 = cutlass.Float32(0.0)
        acc3 = cutlass.Float32(0.0)
        acc4 = cutlass.Float32(0.0)
        acc5 = cutlass.Float32(0.0)
        acc6 = cutlass.Float32(0.0)
        acc7 = cutlass.Float32(0.0)
        if split_k == cutlass.Int32(4):
            p1_ptr = p_ptr + mn_bytes
            p2_ptr = p1_ptr + mn_bytes
            p3_ptr = p2_ptr + mn_bytes
            a0, a1, a2, a3 = ldg128_nc(p_ptr)
            b0, b1, b2, b3 = ldg128_nc(p1_ptr)
            c0, c1, c2, c3 = ldg128_nc(p2_ptr)
            d0, d1, d2, d3 = ldg128_nc(p3_ptr)
            x0, x1 = unpack_bf16x2_to_f32_pair(a0)
            x2, x3 = unpack_bf16x2_to_f32_pair(a1)
            x4, x5 = unpack_bf16x2_to_f32_pair(a2)
            x6, x7 = unpack_bf16x2_to_f32_pair(a3)
            y0, y1 = unpack_bf16x2_to_f32_pair(b0)
            y2, y3 = unpack_bf16x2_to_f32_pair(b1)
            y4, y5 = unpack_bf16x2_to_f32_pair(b2)
            y6, y7 = unpack_bf16x2_to_f32_pair(b3)
            acc0, acc1 = add_rn_f32x2(x0, x1, y0, y1)
            acc2, acc3 = add_rn_f32x2(x2, x3, y2, y3)
            acc4, acc5 = add_rn_f32x2(x4, x5, y4, y5)
            acc6, acc7 = add_rn_f32x2(x6, x7, y6, y7)
            y0, y1 = unpack_bf16x2_to_f32_pair(c0)
            y2, y3 = unpack_bf16x2_to_f32_pair(c1)
            y4, y5 = unpack_bf16x2_to_f32_pair(c2)
            y6, y7 = unpack_bf16x2_to_f32_pair(c3)
            acc0, acc1 = add_rn_f32x2(acc0, acc1, y0, y1)
            acc2, acc3 = add_rn_f32x2(acc2, acc3, y2, y3)
            acc4, acc5 = add_rn_f32x2(acc4, acc5, y4, y5)
            acc6, acc7 = add_rn_f32x2(acc6, acc7, y6, y7)
            y0, y1 = unpack_bf16x2_to_f32_pair(d0)
            y2, y3 = unpack_bf16x2_to_f32_pair(d1)
            y4, y5 = unpack_bf16x2_to_f32_pair(d2)
            y6, y7 = unpack_bf16x2_to_f32_pair(d3)
            acc0, acc1 = add_rn_f32x2(acc0, acc1, y0, y1)
            acc2, acc3 = add_rn_f32x2(acc2, acc3, y2, y3)
            acc4, acc5 = add_rn_f32x2(acc4, acc5, y4, y5)
            acc6, acc7 = add_rn_f32x2(acc6, acc7, y6, y7)
        elif split_k == cutlass.Int32(2):
            p1_ptr = p_ptr + mn_bytes
            a0, a1, a2, a3 = ldg128_nc(p_ptr)
            b0, b1, b2, b3 = ldg128_nc(p1_ptr)
            x0, x1 = unpack_bf16x2_to_f32_pair(a0)
            x2, x3 = unpack_bf16x2_to_f32_pair(a1)
            x4, x5 = unpack_bf16x2_to_f32_pair(a2)
            x6, x7 = unpack_bf16x2_to_f32_pair(a3)
            y0, y1 = unpack_bf16x2_to_f32_pair(b0)
            y2, y3 = unpack_bf16x2_to_f32_pair(b1)
            y4, y5 = unpack_bf16x2_to_f32_pair(b2)
            y6, y7 = unpack_bf16x2_to_f32_pair(b3)
            acc0, acc1 = add_rn_f32x2(x0, x1, y0, y1)
            acc2, acc3 = add_rn_f32x2(x2, x3, y2, y3)
            acc4, acc5 = add_rn_f32x2(x4, x5, y4, y5)
            acc6, acc7 = add_rn_f32x2(x6, x7, y6, y7)
        else:
            s = cutlass.Int32(0)
            while s < split_k:
                u0, u1, u2, u3 = ldg128_nc(p_ptr)
                v0, v1 = unpack_bf16x2_to_f32_pair(u0)
                v2, v3 = unpack_bf16x2_to_f32_pair(u1)
                v4, v5 = unpack_bf16x2_to_f32_pair(u2)
                v6, v7 = unpack_bf16x2_to_f32_pair(u3)
                acc0, acc1 = add_rn_f32x2(acc0, acc1, v0, v1)
                acc2, acc3 = add_rn_f32x2(acc2, acc3, v2, v3)
                acc4, acc5 = add_rn_f32x2(acc4, acc5, v4, v5)
                acc6, acc7 = add_rn_f32x2(acc6, acc7, v6, v7)
                p_ptr = p_ptr + mn_bytes
                s = s + cutlass.Int32(1)

        if has_epi != cutlass.Int32(0):
            col = cutlass.Int32(0)
            if has_bias != cutlass.Int32(0):
                col = cutlass.Int32(idx % cutlass.Int64(N))
            b0 = cutlass.Float32(0.0)
            b1 = cutlass.Float32(0.0)
            b2 = cutlass.Float32(0.0)
            b3 = cutlass.Float32(0.0)
            b4 = cutlass.Float32(0.0)
            b5 = cutlass.Float32(0.0)
            b6 = cutlass.Float32(0.0)
            b7 = cutlass.Float32(0.0)
            if has_bias != cutlass.Int32(0):
                b0 = bf16_u16_to_f32(bias_u16[col])
                b1 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(1)])
                b2 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(2)])
                b3 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(3)])
                b4 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(4)])
                b5 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(5)])
                b6 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(6)])
                b7 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(7)])
            r0 = cutlass.Float32(0.0)
            r1 = cutlass.Float32(0.0)
            r2 = cutlass.Float32(0.0)
            r3 = cutlass.Float32(0.0)
            r4 = cutlass.Float32(0.0)
            r5 = cutlass.Float32(0.0)
            r6 = cutlass.Float32(0.0)
            r7 = cutlass.Float32(0.0)
            if has_res != cutlass.Int32(0):
                r0 = bf16_u16_to_f32(res_u16[idx])
                r1 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(1)])
                r2 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(2)])
                r3 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(3)])
                r4 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(4)])
                r5 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(5)])
                r6 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(6)])
                r7 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(7)])
            acc0, acc1 = apply_dense_epilogue_pair(acc0, acc1, has_bias, b0, b1, has_res, r0, r1, act_code)
            acc2, acc3 = apply_dense_epilogue_pair(acc2, acc3, has_bias, b2, b3, has_res, r2, r3, act_code)
            acc4, acc5 = apply_dense_epilogue_pair(acc4, acc5, has_bias, b4, b5, has_res, r4, r5, act_code)
            acc6, acc7 = apply_dense_epilogue_pair(acc6, acc7, has_bias, b6, b7, has_res, r6, r7, act_code)

        p0 = f32x2_to_bf16x2(acc0, acc1)
        p1 = f32x2_to_bf16x2(acc2, acc3)
        p2 = f32x2_to_bf16x2(acc4, acc5)
        p3 = f32x2_to_bf16x2(acc6, acc7)
        stg128_u32(gD_base + cutlass.Uint64(idx << cutlass.Int64(1)), p0, p1, p2, p3)
        t = t + stride


@cute.jit
def dense_splitk_reduce_bf16p_sm120(
    partials_u16: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_splitk_reduce_bf16p_kernel(
            partials_u16, bias_u16, res_u16, D_u16,
            M, N, split_k, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _dense_splitk_reduce_bf16p_kernel(
            partials_u16, bias_u16, res_u16, D_u16,
            M, N, split_k, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def _dense_splitk_reduce_quant_bf16p_kernel(
    partials_u16: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    mn = cutlass.Int64(M) * cutlass.Int64(N)
    mn_bytes = cutlass.Uint64(mn << cutlass.Int64(1))
    total_chunks = cutlass.Int64(m_pad) * cutlass.Int64(N >> cutlass.Int32(3))
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    gP_base = cutlass.Uint64(partials_u16.iterator.toint())
    gQ_base = cutlass.Uint64(out_q_u8.iterator.toint())
    has_epi = has_bias | act_code
    t_base = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx & ~cutlass.Int32(31))

    while t_base < total_chunks:
        t = t_base + cutlass.Int64(lane)
        in_range = t < total_chunks
        e = t << cutlass.Int64(3)
        m = cutlass.Int32(0)
        n = cutlass.Int32(0)
        if in_range:
            m = cutlass.Int32(e // cutlass.Int64(N))
            n = cutlass.Int32(e - cutlass.Int64(m) * cutlass.Int64(N))

        f = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        f.fill(0.0)

        if in_range and m < M:
            p_ptr = gP_base + cutlass.Uint64(e << cutlass.Int64(1))
            s = cutlass.Int32(0)
            while s < split_k:
                u0, u1, u2, u3 = ldg128_nc(p_ptr)
                v0, v1 = unpack_bf16x2_to_f32_pair(u0)
                v2, v3 = unpack_bf16x2_to_f32_pair(u1)
                v4, v5 = unpack_bf16x2_to_f32_pair(u2)
                v6, v7 = unpack_bf16x2_to_f32_pair(u3)
                f[0], f[1] = add_rn_f32x2(f[0], f[1], v0, v1)
                f[2], f[3] = add_rn_f32x2(f[2], f[3], v2, v3)
                f[4], f[5] = add_rn_f32x2(f[4], f[5], v4, v5)
                f[6], f[7] = add_rn_f32x2(f[6], f[7], v6, v7)
                p_ptr = p_ptr + mn_bytes
                s = s + cutlass.Int32(1)
            for j in cutlass.range_constexpr(4):
                v0 = f[2 * j]
                v1 = f[2 * j + 1]
                if has_epi != cutlass.Int32(0):
                    b0 = cutlass.Float32(0.0)
                    b1 = cutlass.Float32(0.0)
                    if has_bias != cutlass.Int32(0):
                        b0 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(2 * j)])
                        b1 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(2 * j + 1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        v0, v1, has_bias, b0, b1,
                        cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                        act_code,
                    )
                r0, r1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(v0, v1))
                f[2 * j] = r0
                f[2 * j + 1] = r1

        sync_warp()
        c0, c1, byte_v = quantize_8f32_to_fp8x8(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7])
        if in_range and m < M:
            stg64_u32(gQ_base + cutlass.Uint64(e), c0, c1)
        sync_warp()
        word = gather_scale_word_16lanes(byte_v)
        if in_range and (lane & cutlass.Int32(15)) == cutlass.Int32(0):
            kp = cutlass.Int64(n >> cutlass.Int32(7))
            sf_val = cutlass.Int32(0)
            if m < M:
                sf_val = cutlass.Int32(word)
            out_sf_i32[kp * cutlass.Int64(m_pad) + cutlass.Int64(m)] = sf_val
        t_base = t_base + stride


@cute.jit
def dense_splitk_reduce_quant_bf16p_sm120(
    partials_u16: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_splitk_reduce_quant_bf16p_kernel(
            partials_u16, bias_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, has_bias, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _dense_splitk_reduce_quant_bf16p_kernel(
            partials_u16, bias_u16, out_q_u8, out_sf_i32,
            M, N, m_pad, split_k, has_bias, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
