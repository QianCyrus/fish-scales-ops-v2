"""SM120 Dense MXFP8 shared register BF16/Quant epilogues and MMA row helpers."""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import (
    apply_dense_epilogue_pair,
    bf16_u16_to_f32,
    ldg32_nc,
    stg128_u32,
    stg64_u32,
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2, mma_m16n8k32_mxf8_f32
from kernels.common.quant_math import (
    e8m0_from_amax_ue8m0,
    fmax_f32,
    shfl_bfly_f32,
    unpack_bf16x2_to_f32_pair,
)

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
