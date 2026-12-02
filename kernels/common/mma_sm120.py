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
        has_side_effects=False,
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
        has_side_effects=False,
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
        has_side_effects=False,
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
