"""Verified SM120 (RTX 5090 / sm_120a) warp-level MMA, conversion, and math primitives.

Shared single source of truth for Phase 3 (Dense GEMM), Phase 4 (MoE Grouped GEMM),
and Phase 5 (MXFP8 Attention). Never add `from __future__ import annotations` here.
"""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm


@dsl_user_op
def mma_m16n8k32_mxf8_f32(
    d0: cutlass.Float32,
    d1: cutlass.Float32,
    d2: cutlass.Float32,
    d3: cutlass.Float32,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0: cutlass.Uint32,
    b1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb: cutlass.Uint32,
    byte_a: int = 0,
    byte_b: int = 0,
    *,
    loc=None,
    ip=None,
):
    """SM120 block-scaled MXFP8 MMA (m16n8k32, e4m3 x e4m3 -> f32, ue8m0 scale_vec::1X).

    Verified bit-exact on RTX 5090 in Phase 0 PoC 1.
    Scale lane contract for {byte_id, 0}:
      - lane l supplies A scale word for row (l // 4) + 8 * (l & 1) in byte `byte_a` of `sfa`
      - lane l supplies B scale word for row (l // 4) in byte `byte_b` of `sfb`
    Output fragment D (m16n8):
      - group = lane >> 2 (0..7), tid = lane & 3 (0..3)
      - d0: (group,     2*tid),   d1: (group,     2*tid+1)
      - d2: (group + 8, 2*tid),   d3: (group + 8, 2*tid+1)
    A fragment (m16k32, 4 u32 = 16 bytes/lane):
      - a0: row group,     cols [4*tid .. 4*tid+3]
      - a1: row group + 8, cols [4*tid .. 4*tid+3]
      - a2: row group,     cols [16 + 4*tid .. 16 + 4*tid+3]
      - a3: row group + 8, cols [16 + 4*tid .. 16 + 4*tid+3]
    B fragment (n8k32 col-major = B[N, K] row-major, 2 u32 = 8 bytes/lane):
      - b0: row group, cols [4*tid .. 4*tid+3]
      - b1: row group, cols [16 + 4*tid .. 16 + 4*tid+3]
    """
    ba = int(byte_a) & 3
    bb = int(byte_b) & 3
    asm_str = (
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13}, "
        f"$14, {{{ba}, 0}}, $15, {{{bb}, 0}};"
    )
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [
            cutlass.Uint32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a3).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d3).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(sfa).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(sfb).ir_value(loc=loc, ip=ip),
        ],
        asm_str,
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip))
    r1 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip))
    r2 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [2], loc=loc, ip=ip))
    r3 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [3], loc=loc, ip=ip))
    return r0, r1, r2, r3


@dsl_user_op
def mma_m16n8k32_mxf8_mxf4_f32(
    d0: cutlass.Float32,
    d1: cutlass.Float32,
    d2: cutlass.Float32,
    d3: cutlass.Float32,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0: cutlass.Uint32,
    b1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb: cutlass.Uint32,
    byte_a: int = 0,
    byte_b: int = 0,
    *,
    loc=None,
    ip=None,
):
    """SM120 native mixed-precision MXFP8 x MXFP4 MMA (m16n8k32, e4m3 x e2m1 -> f32, ue8m0 1X).

    Emits full-rate `QMMA.SF.16832.F32.E4M3.E2M1.E8` on sm_120a (RTX 5090 / RTX PRO 6000).
    Verified at 0 ULP across all 16 OCP E2M1 codes, all 32 K positions, and UE8M0 scales b in [0..254].
    Scale lane contract and D/A fragment layouts are identical to `mma_m16n8k32_mxf8_f32`.
    B fragment (n8k32 col-major = B[N, K] row-major, 2 u32 = 8 E2M1 elements/lane):
      - Each byte holds one 4-bit OCP E2M1 code shifted left by 2 into bits [5:2] (`(code & 0xF) << 2`),
        with bits [1:0] == 0 (hardware treats bits [1:0] as lower mantissa bits; bits [7:6] are ignored).
      - b0: row group, cols [4*tid .. 4*tid+3]      (bytes 0..3)
      - b1: row group, cols [16 + 4*tid .. 16+4*tid+3] (bytes 0..3)
    """
    ba = int(byte_a) & 3
    bb = int(byte_b) & 3
    asm_str = (
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13}, "
        f"$14, {{{ba}, 0}}, $15, {{{bb}, 0}};"
    )
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [
            cutlass.Uint32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a3).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d3).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(sfa).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(sfb).ir_value(loc=loc, ip=ip),
        ],
        asm_str,
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip))
    r1 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip))
    r2 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [2], loc=loc, ip=ip))
    r3 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [3], loc=loc, ip=ip))
    return r0, r1, r2, r3


@dsl_user_op
def mma_m16n8k32_mxf4_mxf8_f32(
    d0: cutlass.Float32,
    d1: cutlass.Float32,
    d2: cutlass.Float32,
    d3: cutlass.Float32,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0: cutlass.Uint32,
    b1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb: cutlass.Uint32,
    byte_a: int = 0,
    byte_b: int = 0,
    *,
    loc=None,
    ip=None,
):
    """SM120 native Swap-AB MXFP4 x MXFP8 MMA (m16n8k32, e2m1 x e4m3 -> f32, ue8m0 1X).

    Emits full-rate `QMMA.SF.16832.F32.E2M1.E4M3.E8` on sm_120a (used by Swap-AB small-M decode).
    Verified at 0 ULP across all 16 OCP E2M1 codes, all 32 K positions, and UE8M0 scales b in [0..254].
    Scale lane contract and D/B fragment layouts are identical to `mma_m16n8k32_mxf8_f32`.
    A fragment (m16k32, 4 u32 = 16 E2M1 elements/lane):
      - Each byte holds one 4-bit OCP E2M1 code in bits [5:2] (`(code & 0xF) << 2`), bits [1:0] == 0.
      - a0: row group,     cols [4*tid .. 4*tid+3]
      - a1: row group + 8, cols [4*tid .. 4*tid+3]
      - a2: row group,     cols [16 + 4*tid .. 16 + 4*tid+3]
      - a3: row group + 8, cols [16 + 4*tid .. 16 + 4*tid+3]
    """
    ba = int(byte_a) & 3
    bb = int(byte_b) & 3
    asm_str = (
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13}, "
        f"$14, {{{ba}, 0}}, $15, {{{bb}, 0}};"
    )
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [
            cutlass.Uint32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a3).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d3).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(sfa).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(sfb).ir_value(loc=loc, ip=ip),
        ],
        asm_str,
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip))
    r1 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip))
    r2 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [2], loc=loc, ip=ip))
    r3 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [3], loc=loc, ip=ip))
    return r0, r1, r2, r3


@dsl_user_op
def unpack_fp4x8_to_e2m1x4_pair(w: cutlass.Uint32, *, loc=None, ip=None):
    """Unpack 8 packed E2M1 nibbles (uint32, low=even/high=odd) into 2 MMA operand u32s (bits [5:2] per byte).

    Returns (r_lo, r_hi) where r_lo holds nibbles [0..3] and r_hi holds nibbles [4..7], each shifted
    left by 2 with bits [1:0] cleared (`& 0x3C3C3C3C`) for direct QMMA.SF.16832.*.E2M1 consumption.
    """
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [cutlass.Uint32(w).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 e, o;\n"
        "  shl.b32 e, $2, 2;\n"
        "  shr.u32 o, $2, 2;\n"
        "  and.b32 e, e, 0x3c3c3c3c;\n"
        "  and.b32 o, o, 0x3c3c3c3c;\n"
        "  prmt.b32 $0, e, o, 0x5140;\n"
        "  prmt.b32 $1, e, o, 0x7362;\n"
        "}",
        "=r,=r,r",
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
def unpack_fp4x16_ldg64_block(
    w_lo: cutlass.Uint32,
    w_hi: cutlass.Uint32,
    src_lane: cutlass.Int32,
    is_odd_tig: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Extract one K=32 block (8 nibbles/lane) from a warp-coalesced 2-block LDG.64 (32B/row) and unpack to (a0, a2).

    Lanes tig=0..3 load 8 contiguous bytes each via `ldg64_nc_noalloc` (32 bytes = two consecutive K=32 blocks):
      - tig=0: (W0, W1)  [blk0 bytes 0..7]
      - tig=1: (W2, W3)  [blk0 bytes 8..15]
      - tig=2: (W4, W5)  [blk1 bytes 0..7]
      - tig=3: (W6, W7)  [blk1 bytes 8..15]
    For block 0: pass `src_lane = (lane & ~3) | ((lane & 3) >> 1)` -> lane tig gets W_{tig}.
    For block 1: pass `src_lane = ((lane & ~3) | ((lane & 3) >> 1)) | 2` -> lane tig gets W_{4+tig}.
    Unpacks into (r_lo, r_hi) with E2M1 codes in bits [5:2] (`& 0x3C3C3C3C`), directly matching
    Swap-AB `b0, b1 = lds64(xq_ptr)` for `mma_m16n8k32_mxf4_mxf8_f32`.
    """
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            cutlass.Uint32(w_lo).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w_hi).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
            cutlass.Int32(is_odd_tig).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .u32 t0, t1, w, e, o;\n"
        "  .reg .pred p_odd;\n"
        "  shfl.sync.idx.b32 t0, $2, $4, 31, 0xffffffff;\n"
        "  shfl.sync.idx.b32 t1, $3, $4, 31, 0xffffffff;\n"
        "  setp.ne.u32 p_odd, $5, 0;\n"
        "  selp.b32 w, t1, t0, p_odd;\n"
        "  shl.b32 e, w, 2;\n"
        "  shr.u32 o, w, 2;\n"
        "  and.b32 e, e, 0x3c3c3c3c;\n"
        "  and.b32 o, o, 0x3c3c3c3c;\n"
        "  prmt.b32 $0, e, o, 0x5140;\n"
        "  prmt.b32 $1, e, o, 0x7362;\n"
        "}",
        "=r,=r,r,r,r,r",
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
def unpack_ldsm_fp4_n8k32(
    w: cutlass.Uint32,
    src_lo: cutlass.Int32,
    src_hi: cutlass.Int32,
    sel_pmt: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Convert one `ldmatrix_x4` register `w` (8x16B packed FP4 tile) into `(b0, b1)` for `mma_m16n8k32_mxf8_mxf4_f32`.

    Caller precomputes per-lane constants once before K-loop:
      - `src_lo = (lane & ~3) | ((lane & 3) >> 1)`
      - `src_hi = src_lo | 2`
      - `sel_pmt = 0x7632` if `(lane & 1)` else `0x5410`
    """
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            cutlass.Uint32(w).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lo).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_hi).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(sel_pmt).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .u32 t0, t1, p, e, o;\n"
        "  shfl.sync.idx.b32 t0, $2, $3, 31, 0xffffffff;\n"
        "  shfl.sync.idx.b32 t1, $2, $4, 31, 0xffffffff;\n"
        "  prmt.b32 p, t0, t1, $5;\n"
        "  shl.b32 e, p, 2;\n"
        "  shr.u32 o, p, 2;\n"
        "  and.b32 e, e, 0x3c3c3c3c;\n"
        "  and.b32 o, o, 0x3c3c3c3c;\n"
        "  prmt.b32 $0, e, o, 0x5140;\n"
        "  prmt.b32 $1, e, o, 0x7362;\n"
        "}",
        "=r,=r,r,r,r,r",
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
def fp4_ldsm_constants(lane: cutlass.Int32):
    """Single source of truth for per-lane shuffle/prmt constants of `unpack_ldsm_fp4_n8k32`."""
    src_lo = (lane & cutlass.Int32(~3)) | ((lane & cutlass.Int32(3)) >> cutlass.Int32(1))
    src_hi = src_lo | cutlass.Int32(2)
    sel_pmt = cutlass.Uint32(0x5410)
    if (lane & cutlass.Int32(1)) != cutlass.Int32(0):
        sel_pmt = cutlass.Uint32(0x7632)
    return src_lo, src_hi, sel_pmt


@dsl_user_op
def mma_m16n8k32_fp8_f32(
    d0: cutlass.Float32,
    d1: cutlass.Float32,
    d2: cutlass.Float32,
    d3: cutlass.Float32,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0: cutlass.Uint32,
    b1: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Unscaled FP8 e4m3 MMA (m16n8k32, e4m3 x e4m3 -> f32) for BSFP8 or FP8 PV."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [
            cutlass.Uint32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a3).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip))
    r1 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip))
    r2 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [2], loc=loc, ip=ip))
    r3 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [3], loc=loc, ip=ip))
    return r0, r1, r2, r3


@dsl_user_op
def mma_m16n8k16_bf16_f32(
    d0: cutlass.Float32,
    d1: cutlass.Float32,
    d2: cutlass.Float32,
    d3: cutlass.Float32,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0: cutlass.Uint32,
    b1: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """BF16 MMA (m16n8k16, bf16 x bf16 -> f32) for linear_bf16."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [
            cutlass.Uint32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(a3).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(b1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip))
    r1 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip))
    r2 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [2], loc=loc, ip=ip))
    r3 = cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [3], loc=loc, ip=ip))
    return r0, r1, r2, r3


@dsl_user_op
def f32x2_to_bf16x2(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Pack (a, b) float32 -> bf16x2 uint32 (a in low 16 bits, b in high 16 bits)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def f32_to_bf16_u16(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint16:
    """Convert single float32 to bf16 uint16 (round-to-nearest-even)."""
    res = llvm.inline_asm(
        T.i16(),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16.f32 $0, $1;",
        "=h,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint16(res)


@dsl_user_op
def ex2_approx_f32(x: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Fast hardware 2^x (ex2.approx.ftz.f32) for FlashAttention softmax."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def rcp_approx_f32(x: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Fast hardware 1/x (rcp.approx.ftz.f32)."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def fma_rn_f32(a: cutlass.Float32, b: cutlass.Float32, c: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Fused multiply-add a * b + c in fp32 (round-to-nearest-even)."""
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
def ue8m0_byte_to_f32(b: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    """Decode UE8M0 byte b (0..254) -> fp32 2^(b - 127) via shift left 23."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint32(b).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 tmp;\n"
        "  and.b32 tmp, $1, 255;\n"
        "  shl.b32 tmp, tmp, 23;\n"
        "  mov.b32 $0, tmp;\n"
        "}",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)
