"""SM100/SM103 CuTe-DSL MoE router top-k, compact routing, and combine kernels.

Extends the shared CuTe-DSL compact routing builder with the exact SM100/SM103
`slot_sched` contract required by 0.3.0 tests (`test_mxfp8_compact_sm100.py`) and
the fused FC1 + FC2 persistent MoE kernel:
  - slot_sched[0..1]: work-stealing counters (zero)
  - slot_sched[2 .. 2 + G): zeroed per-slot FC1 completion counters
  - slot_sched[2 + G .. 2 + 2*G): packed per-slot facts `expert | (rows << 16)` (-1 past active)
  - slot_sched[2 + 2*G .. 2 + 2*G + num_blocks) (when with_tiles=1): `h << 20` for live
    128-row block b, where h in {1, 2} is the number of live 64-row halves in block b.

Performance optimizations (Stage P0-6 & P0-8):
  - Zero-SMEM register-resident `moe_topk_from_logits_{u16,f32}_{reg128,reg256}_sm100`
    (`if is_fp16 == 0:` kept outside loads so `STACK=0`, vectorized LDG.128/64 fast path).
  - 4-pair register caching (`ev0..ev3, rk0..rk3`) in `moe_build_routing_compact_sm100`
    eliminating global `slot_of_flat` spill/reload for `num_pairs <= 4096`.
  - 256-thread `moe_combine_sm100` with pre-PDL routing prefetch, `vmask == 0` padded-token
    skip, and 8x back-to-back non-clobbering `LDG.NC.128` before `fma.rn.f32x2` reduction.
  - Runtime-gated PDL (`pdl_prologue_gated` + `if pdl != 0:` host `.launch(use_pdl=True/False)`).
"""
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from kernels.common.mma_sm120 import f32x2_to_bf16x2
from kernels.common.quant_math import (
    div_rn_f32,
    fmax_f32,
    mul_rn_f32,
    reduce_max_32lanes,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import pdl_launch_dependents_fence, pdl_prologue_gated
from kernels.sm100.quant import (
    _ldg_v2_u32_addr,
    _ldg_v4_u32,
    _ldg_v4_u32_addr,
    _stg_v4_u32,
)
from kernels.sm120.moe_glue import (
    _COMPACT_CTA_THREADS,
    _COMPACT_SMALL_THREADS,
    _MAX_GROUPS,
    _ROUTER_THREADS,
    _ROUTER_WARPS,
    _block_excl_scan_1024,
    _emit_problem_shapes,
    _emit_ptr_arrays_set,
    _exp_f32,
    _f16_u16_to_f32,
    _reduce_sum_32lanes,
    _shfl_bfly_i32,
    _shfl_idx_f32,
    _shfl_idx_i32,
    _shfl_idx_u32_local,
    _shfl_up_i32,
    shfl_bfly_f32,
)


# =============================================================================
# Local SM100 inline PTX helpers for pre-PDL prefetch & fma.rn.f32x2 combine
# =============================================================================

@dsl_user_op
def _ldg_nc_i32(ptr: cute.Pointer, *, loc=None, ip=None) -> cutlass.Int32:
    """Read-only L1-broadcast int32 global load (no ~{memory} clobber, sideeffect-ordered)."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.i32(),
        [addr],
        "ld.global.nc.s32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _ldg_nc_f32(ptr: cute.Pointer, *, loc=None, ip=None) -> cutlass.Float32:
    """Read-only L1-broadcast float32 global load (no ~{memory} clobber, sideeffect-ordered)."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.f32(),
        [addr],
        "ld.global.nc.f32 $0, [$1];",
        "=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _max_zero_i32(val: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """Branchless max(val, 0) clamping negative slots to row 0."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "max.s32 $0, $1, 0;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _ballot_ge0_8(val: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Warp-convergent ballot of (val >= 0) across lanes 0..7 (returns 8-bit mask in Uint32)."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .pred p;\n"
        "  .reg .u32 m;\n"
        "  setp.ge.s32 p, $1, 0;\n"
        "  vote.sync.ballot.b32 m, p, 0xffffffff;\n"
        "  and.b32 $0, m, 255;\n"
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
def _ldg4_v4_u32_rows(
    dn_base: cutlass.Uint64,
    col_bytes: cutlass.Uint32,
    my_s: cutlass.Int32,
    row_bytes: cutlass.Uint32,
    zmask: cutlass.Uint32,
    lane_base: int,
    *,
    loc=None,
    ip=None,
):
    """Issue 4 non-clobbering 128-bit LDG.NC loads back-to-back in flight keeping REG <= 56."""
    l0, l1, l2, l3 = lane_base, lane_base + 1, lane_base + 2, lane_base + 3
    ret_ty = llvm.StructType.get_literal([T.i32()] * 16)
    res = llvm.inline_asm(
        ret_ty,
        [
            cutlass.Uint64(dn_base).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(col_bytes).ir_value(loc=loc, ip=ip),
            cutlass.Int32(my_s).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(row_bytes).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(zmask).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .u64 base, col64, a0, a1, a2, a3;\n"
        "  .reg .u32 ms, rb, zm, s0, s1, s2, s3, d0;\n"
        "  mov.u64 base, $16;\n"
        "  cvt.u64.u32 col64, $17;\n"
        "  mov.u32 ms, $18;\n"
        "  mov.u32 rb, $19;\n"
        "  mov.u32 zm, $20;\n"
        f"  shfl.sync.idx.b32 s0, ms, {l0}, 0x1f, 0xffffffff;\n"
        f"  shfl.sync.idx.b32 s1, ms, {l1}, 0x1f, 0xffffffff;\n"
        f"  shfl.sync.idx.b32 s2, ms, {l2}, 0x1f, 0xffffffff;\n"
        f"  shfl.sync.idx.b32 s3, ms, {l3}, 0x1f, 0xffffffff;\n"
        "  mad.wide.u32 a0, s0, rb, col64; add.u64 a0, base, a0;\n"
        "  mad.wide.u32 a1, s1, rb, col64; add.u64 a1, base, a1;\n"
        "  mad.wide.u32 a2, s2, rb, col64; add.u64 a2, base, a2;\n"
        "  mad.wide.u32 a3, s3, rb, col64; add.u64 a3, base, a3;\n"
        "  ld.global.nc.v4.u32 {$0,  $1,  $2,  $3},  [a0];\n"
        "  ld.global.nc.v4.u32 {$4,  $5,  $6,  $7},  [a1];\n"
        "  ld.global.nc.v4.u32 {$8,  $9,  $10, $11}, [a2];\n"
        "  ld.global.nc.v4.u32 {$12, $13, $14, $15}, [a3];\n"
        "  lop3.b32 d0, $0, $4, $8, 0x96;\n"
        "  xor.b32 d0, d0, $12;\n"
        "  and.b32 d0, d0, zm;\n"
        "  xor.b32 $0, $0, d0;\n"
        "}",
        ",".join(["=r"] * 16 + ["l", "r", "r", "r", "r"]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [idx], loc=loc, ip=ip))
        for idx in range(16)
    )


@dsl_user_op
def _fma_bf16x2_f32x2(
    u_pair: cutlass.Uint32,
    w: cutlass.Float32,
    c0: cutlass.Float32,
    c1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    """Unpack packed bf16x2 word to fp32x2 and accumulate via Blackwell fma.rn.f32x2 (0-ULP exact)."""
    ret_ty = llvm.StructType.get_literal([T.f32(), T.f32()])
    res = llvm.inline_asm(
        ret_ty,
        [
            cutlass.Uint32(u_pair).ir_value(loc=loc, ip=ip),
            cutlass.Float32(w).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c1).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 z, u0, u1;\n"
        "  .reg .b64 pf, pw, pc, pd;\n"
        "  mov.b32 z, 0;\n"
        "  prmt.b32 u0, $2, z, 0x1044;\n"
        "  prmt.b32 u1, $2, z, 0x3244;\n"
        "  mov.b64 pf, {u0, u1};\n"
        "  mov.b64 pw, {$3, $3};\n"
        "  mov.b64 pc, {$4, $5};\n"
        "  fma.rn.f32x2 pd, pw, pf, pc;\n"
        "  mov.b64 {$0, $1}, pd;\n"
        "}",
        "=f,=f,r,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _accum_bf16x8_f32x2(
    u0: cutlass.Uint32,
    u1: cutlass.Uint32,
    u2: cutlass.Uint32,
    u3: cutlass.Uint32,
    w: cutlass.Float32,
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    a2: cutlass.Float32,
    a3: cutlass.Float32,
    a4: cutlass.Float32,
    a5: cutlass.Float32,
    a6: cutlass.Float32,
    a7: cutlass.Float32,
):
    a0, a1 = _fma_bf16x2_f32x2(u0, w, a0, a1)
    a2, a3 = _fma_bf16x2_f32x2(u1, w, a2, a3)
    a4, a5 = _fma_bf16x2_f32x2(u2, w, a4, a5)
    a6, a7 = _fma_bf16x2_f32x2(u3, w, a6, a7)
    return a0, a1, a2, a3, a4, a5, a6, a7


@cute.jit
def _fill_neg1_i32_vec_glue(
    dst: cute.Tensor,
    start: cutlass.Int32,
    end: cutlass.Int32,
    tidx: cutlass.Int32,
    nthreads: cutlass.Int32,
):
    """Fill dst[start:end] with -1 using disjoint aligned 16B STG.128 stores."""
    if start < end:
        base_addr = cutlass.Uint64(dst.iterator.toint())
        s_vec = (start + cutlass.Int32(3)) & cutlass.Int32(-4)
        e_vec = end & cutlass.Int32(-4)
        if (base_addr & cutlass.Uint64(15)) == cutlass.Uint64(0) and s_vec < e_vec:
            ih = start + tidx
            if ih < s_vec:
                dst[ih] = cutlass.Int32(-1)
            neg1_u = cutlass.Uint32(0xFFFFFFFF)
            iv = s_vec + (tidx << cutlass.Int32(2))
            stride_v = nthreads << cutlass.Int32(2)
            while iv < e_vec:
                _stg_v4_u32(dst.iterator + iv, neg1_u, neg1_u, neg1_u, neg1_u)
                iv = iv + stride_v
            it = e_vec + tidx
            if it < end:
                dst[it] = cutlass.Int32(-1)
        else:
            i = start + tidx
            while i < end:
                dst[i] = cutlass.Int32(-1)
                i = i + nthreads


@cute.jit
def _fill_zero_f32_vec_glue(
    dst: cute.Tensor,
    start: cutlass.Int32,
    end: cutlass.Int32,
    tidx: cutlass.Int32,
    nthreads: cutlass.Int32,
):
    """Fill dst[start:end] with +0.0f using disjoint aligned 16B STG.128 stores."""
    if start < end:
        base_addr = cutlass.Uint64(dst.iterator.toint())
        s_vec = (start + cutlass.Int32(3)) & cutlass.Int32(-4)
        e_vec = end & cutlass.Int32(-4)
        if (base_addr & cutlass.Uint64(15)) == cutlass.Uint64(0) and s_vec < e_vec:
            ih = start + tidx
            if ih < s_vec:
                dst[ih] = cutlass.Float32(0.0)
            z_u = cutlass.Uint32(0)
            iv = s_vec + (tidx << cutlass.Int32(2))
            stride_v = nthreads << cutlass.Int32(2)
            while iv < e_vec:
                _stg_v4_u32(dst.iterator + iv, z_u, z_u, z_u, z_u)
                iv = iv + stride_v
            it = e_vec + tidx
            if it < end:
                dst[it] = cutlass.Float32(0.0)
        else:
            i = start + tidx
            while i < end:
                dst[i] = cutlass.Float32(0.0)
                i = i + nthreads


@cute.jit
def _warp_incl_scan_i32_glue(val: cutlass.Int32, lane: cutlass.Int32) -> cutlass.Int32:
    x = val
    for sh in cutlass.range_constexpr(5):
        off = 1 << sh
        v = _shfl_up_i32(x, cutlass.Int32(off))
        if lane >= cutlass.Int32(off):
            x = x + v
    return x


@cute.jit
def _block_excl_scan1_256_glue(
    v0: cutlass.Int32,
    s_w0: cute.Tensor,
    lane: cutlass.Int32,
    warp: cutlass.Int32,
):
    i0 = _warp_incl_scan_i32_glue(v0, lane)
    if lane == cutlass.Int32(31):
        s_w0[warp] = i0
    cute.arch.barrier()
    w0 = s_w0[lane] if lane < cutlass.Int32(8) else cutlass.Int32(0)
    for sh in cutlass.range_constexpr(3):
        off = 1 << sh
        a0 = _shfl_up_i32(w0, cutlass.Int32(off))
        if lane >= cutlass.Int32(off):
            w0 = w0 + a0
    base0 = _shfl_idx_i32(w0, warp - cutlass.Int32(1)) if warp > cutlass.Int32(0) else cutlass.Int32(0)
    tot0 = _shfl_idx_i32(w0, cutlass.Int32(7))
    return base0 + i0 - v0, tot0


@cute.jit
def _block_excl_scan3_256_glue(
    v0: cutlass.Int32,
    v1: cutlass.Int32,
    v2: cutlass.Int32,
    s_w0: cute.Tensor,
    s_w1: cute.Tensor,
    s_w2: cute.Tensor,
    lane: cutlass.Int32,
    warp: cutlass.Int32,
):
    i0 = _warp_incl_scan_i32_glue(v0, lane)
    i1 = _warp_incl_scan_i32_glue(v1, lane)
    i2 = _warp_incl_scan_i32_glue(v2, lane)
    if lane == cutlass.Int32(31):
        s_w0[warp] = i0
        s_w1[warp] = i1
        s_w2[warp] = i2
    cute.arch.barrier()
    w0 = s_w0[lane] if lane < cutlass.Int32(8) else cutlass.Int32(0)
    w1 = s_w1[lane] if lane < cutlass.Int32(8) else cutlass.Int32(0)
    w2 = s_w2[lane] if lane < cutlass.Int32(8) else cutlass.Int32(0)
    for sh in cutlass.range_constexpr(3):
        off = 1 << sh
        a0 = _shfl_up_i32(w0, cutlass.Int32(off))
        a1 = _shfl_up_i32(w1, cutlass.Int32(off))
        a2 = _shfl_up_i32(w2, cutlass.Int32(off))
        if lane >= cutlass.Int32(off):
            w0 = w0 + a0
            w1 = w1 + a1
            w2 = w2 + a2
    base0 = _shfl_idx_i32(w0, warp - cutlass.Int32(1)) if warp > cutlass.Int32(0) else cutlass.Int32(0)
    base1 = _shfl_idx_i32(w1, warp - cutlass.Int32(1)) if warp > cutlass.Int32(0) else cutlass.Int32(0)
    base2 = _shfl_idx_i32(w2, warp - cutlass.Int32(1)) if warp > cutlass.Int32(0) else cutlass.Int32(0)
    tot0 = _shfl_idx_i32(w0, cutlass.Int32(7))
    tot1 = _shfl_idx_i32(w1, cutlass.Int32(7))
    tot2 = _shfl_idx_i32(w2, cutlass.Int32(7))
    return base0 + i0 - v0, tot0, base1 + i1 - v1, tot1, base2 + i2 - v2, tot2


# =============================================================================
# 1. Compact Routing Builders (small, 4-pair register CTA, 8-CTA DSMEM cluster)
# =============================================================================

@cute.kernel
def _moe_routing_compact_small_sm100_kernel(
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    problem_shapes: Optional[cute.Tensor],
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    n_valid_ptr: Optional[cute.Tensor],
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    has_slots: cutlass.Int32,
    has_row_map: cutlass.Int32,
    has_weights: cutlass.Int32,
    num_ps: cutlass.Int32,
    ps_n0: cutlass.Int32,
    ps_k0: cutlass.Int32,
    ps_n1: cutlass.Int32,
    ps_k1: cutlass.Int32,
    ps_n2: cutlass.Int32,
    ps_k2: cutlass.Int32,
    ps_n3: cutlass.Int32,
    ps_k3: cutlass.Int32,
    num_se: cutlass.Int32,
    num_tokens: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    pdl: cutlass.Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
    s_bits = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((8,)), byte_alignment=16)

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)
    if tidx < cutlass.Int32(8):
        s_bits[tidx] = cutlass.Uint32(0)

    active_pairs = num_pairs
    n_se = cutlass.Int32(0)
    if cutlass.const_expr(enable_se):
        n_live_tok = num_tokens
        if has_n_valid != cutlass.Int32(0):
            nv = n_valid_ptr[0]
            if nv < cutlass.Int32(0):
                nv = cutlass.Int32(0)
            if nv < n_live_tok:
                n_live_tok = nv
            ap = n_live_tok * topk
            if ap < active_pairs:
                active_pairs = ap
        if num_se > cutlass.Int32(0):
            n_se = n_live_tok

    e = cutlass.Int32(-1)
    if tidx < active_pairs:
        eid = topk_ids[tidx]
        if eid >= cutlass.Int32(0) and eid < num_groups:
            e = eid
    cute.arch.barrier()

    rank = cutlass.Int32(0)
    if e >= cutlass.Int32(0):
        rank = cute.arch.atomic_add(s_cnt.iterator + e, cutlass.Int32(1))
        bit_mask = cutlass.Uint32(1) << cutlass.Uint32(e & cutlass.Int32(31))
        cute.arch.atomic_or(s_bits.iterator + (e >> cutlass.Int32(5)), bit_mask)
    cute.arch.barrier()

    num_words = (num_groups + cutlass.Int32(31)) >> cutlass.Int32(5)
    word = s_bits[lane] if lane < num_words else cutlass.Uint32(0)
    pc = cutlass.Int32(cute.arch.popc(word))
    incl = pc
    for sh in cutlass.range_constexpr(3):
        off = 1 << sh
        v = _shfl_up_i32(incl, cutlass.Int32(off))
        if lane >= cutlass.Int32(off):
            incl = incl + v
    excl = incl - pc
    active = _shfl_idx_i32(incl, num_words - cutlass.Int32(1))

    ew = (e >> cutlass.Int32(5)) if e >= cutlass.Int32(0) else cutlass.Int32(0)
    word_e = _shfl_idx_u32_local(word, ew)
    excl_e = _shfl_idx_i32(excl, ew)

    if tidx < num_pairs:
        if e < cutlass.Int32(0):
            slot_of_flat[tidx] = cutlass.Int32(-1)
        else:
            below_mask_e = (cutlass.Uint32(1) << cutlass.Uint32(e & cutlass.Int32(31))) - cutlass.Uint32(1)
            b0_e = excl_e + cutlass.Int32(cute.arch.popc(word_e & below_mask_e))
            row = (b0_e << cutlass.Int32(7)) + rank
            slot_of_flat[tidx] = row
            if has_row_map != cutlass.Int32(0):
                row_map[row] = tidx // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row] = topk_w[tidx]

    G_eff = (num_groups + num_se) if cutlass.const_expr(enable_se) else num_groups
    nb_se = cutlass.Int32(0)
    active_all = active
    blocks_all = active
    if cutlass.const_expr(enable_se):
        nb_se = (n_se + cutlass.Int32(127)) >> cutlass.Int32(7)
        act_se = num_se if n_se > cutlass.Int32(0) else cutlass.Int32(0)
        active_all = active + act_se
        blocks_all = active + num_se * nb_se

    word_g = _shfl_idx_u32_local(word, warp)
    excl_g = _shfl_idx_i32(excl, warp)
    if tidx < num_groups:
        below_mask_g = (cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1)
        b0_g = excl_g + cutlass.Int32(cute.arch.popc(word_g & below_mask_g))
        cnt = s_cnt[tidx]
        masked_m[tidx] = cnt
        blk0[tidx] = b0_g
        if cutlass.const_expr(not enable_se):
            if num_ps > cutlass.Int32(0):
                _emit_problem_shapes(
                    problem_shapes, tidx, num_groups, cnt, num_ps,
                    ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
                )
        if has_slots != cutlass.Int32(0):
            slot_sched[cutlass.Int32(2) + tidx] = cutlass.Int32(0)
            if cnt > cutlass.Int32(0):
                c_clamp = cnt if cnt < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                slot_to_expert[b0_g] = tidx
                slot_sched[cutlass.Int32(2) + G_eff + b0_g] = tidx | (c_clamp << cutlass.Int32(16))
            if tidx >= active_all:
                slot_to_expert[tidx] = cutlass.Int32(-1)
                slot_sched[cutlass.Int32(2) + G_eff + tidx] = cutlass.Int32(-1)

    if cutlass.const_expr(enable_se):
        if num_se > cutlass.Int32(0):
            s = tidx
            while s < num_se:
                g = num_groups + s
                b0_s = active + s * nb_se
                masked_m[g] = n_se
                blk0[g] = b0_s
                if has_slots != cutlass.Int32(0):
                    slot_sched[cutlass.Int32(2) + g] = cutlass.Int32(0)
                    if n_se > cutlass.Int32(0):
                        c_se = n_se if n_se < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                        slot_to_expert[active + s] = g
                        slot_sched[cutlass.Int32(2) + G_eff + active + s] = g | (c_se << cutlass.Int32(16))
                    if g >= active_all:
                        slot_to_expert[g] = cutlass.Int32(-1)
                        slot_sched[cutlass.Int32(2) + G_eff + g] = cutlass.Int32(-1)
                s = s + cutlass.Int32(_COMPACT_SMALL_THREADS)

    if tidx == cutlass.Int32(0):
        blk0[G_eff] = blocks_all
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)


@cute.jit
def moe_build_routing_compact_small_sm100(
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    problem_shapes: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    has_slots: cutlass.Int32,
    has_row_map: cutlass.Int32,
    has_weights: cutlass.Int32,
    num_ps: cutlass.Int32,
    ps_n0: cutlass.Int32,
    ps_k0: cutlass.Int32,
    ps_n1: cutlass.Int32,
    ps_k1: cutlass.Int32,
    ps_n2: cutlass.Int32,
    ps_k2: cutlass.Int32,
    ps_n3: cutlass.Int32,
    ps_k3: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    if pdl != cutlass.Int32(0):
        _moe_routing_compact_small_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, row_map, weight_of_slot, None, num_pairs, topk, num_groups,
            has_slots, has_row_map, has_weights, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            z32, z32, z32, pdl, False,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_SMALL_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_small_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, row_map, weight_of_slot, None, num_pairs, topk, num_groups,
            has_slots, has_row_map, has_weights, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            z32, z32, z32, pdl, False,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_SMALL_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def moe_build_routing_compact_small_se_sm100(
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    n_valid_ptr: cute.Tensor,
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    has_slots: cutlass.Int32,
    has_row_map: cutlass.Int32,
    has_weights: cutlass.Int32,
    num_se: cutlass.Int32,
    num_tokens: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    if pdl != cutlass.Int32(0):
        _moe_routing_compact_small_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            None, row_map, weight_of_slot, n_valid_ptr, num_pairs, topk, num_groups,
            has_slots, has_row_map, has_weights, z32,
            z32, z32, z32, z32, z32, z32, z32, z32,
            num_se, num_tokens, has_n_valid, pdl, True,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_SMALL_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_small_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            None, row_map, weight_of_slot, n_valid_ptr, num_pairs, topk, num_groups,
            has_slots, has_row_map, has_weights, z32,
            z32, z32, z32, z32, z32, z32, z32, z32,
            num_se, num_tokens, has_n_valid, pdl, True,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_SMALL_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def _moe_routing_compact_cta_sm100_kernel(
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    problem_shapes: Optional[cute.Tensor],
    ptr_arrays: Optional[cute.Tensor],
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    slot_tiles: cute.Tensor,
    n_valid_ptr: Optional[cute.Tensor],
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
    has_row_map: cutlass.Int32,
    has_weights: cutlass.Int32,
    want_ptrs: cutlass.Int32,
    with_tiles: cutlass.Int32,
    num_ps: cutlass.Int32,
    ps_n0: cutlass.Int32,
    ps_k0: cutlass.Int32,
    ps_n1: cutlass.Int32,
    ps_k1: cutlass.Int32,
    ps_n2: cutlass.Int32,
    ps_k2: cutlass.Int32,
    ps_n3: cutlass.Int32,
    ps_k3: cutlass.Int32,
    pb00: cutlass.Int64,
    pb01: cutlass.Int64,
    pb02: cutlass.Int64,
    pb10: cutlass.Int64,
    pb11: cutlass.Int64,
    pb12: cutlass.Int64,
    pb20: cutlass.Int64,
    pb21: cutlass.Int64,
    pb22: cutlass.Int64,
    pb30: cutlass.Int64,
    pb31: cutlass.Int64,
    pb32: cutlass.Int64,
    st00: cutlass.Int64,
    st01: cutlass.Int64,
    st02: cutlass.Int64,
    st10: cutlass.Int64,
    st11: cutlass.Int64,
    st12: cutlass.Int64,
    st20: cutlass.Int64,
    st21: cutlass.Int64,
    st22: cutlass.Int64,
    st30: cutlass.Int64,
    st31: cutlass.Int64,
    st32: cutlass.Int64,
    num_se: cutlass.Int32,
    num_tokens: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    pdl: cutlass.Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_wsum_b = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_a = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_t = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)

    active_pairs = num_pairs
    n_se = cutlass.Int32(0)
    if cutlass.const_expr(enable_se):
        n_live_tok = num_tokens
        if has_n_valid != cutlass.Int32(0):
            nv = n_valid_ptr[0]
            if nv < cutlass.Int32(0):
                nv = cutlass.Int32(0)
            if nv < n_live_tok:
                n_live_tok = nv
            ap = n_live_tok * topk
            if ap < active_pairs:
                active_pairs = ap
        if num_se > cutlass.Int32(0):
            n_se = n_live_tok

    # Cache up to 4 pairs/thread in registers (covers active_pairs <= 4096 with zero global spill!)
    ev0 = cutlass.Int32(-1)
    ev1 = cutlass.Int32(-1)
    ev2 = cutlass.Int32(-1)
    ev3 = cutlass.Int32(-1)
    i0 = tidx
    i1 = i0 + cutlass.Int32(_COMPACT_CTA_THREADS)
    i2 = i1 + cutlass.Int32(_COMPACT_CTA_THREADS)
    i3 = i2 + cutlass.Int32(_COMPACT_CTA_THREADS)
    if i0 < active_pairs:
        e = topk_ids[i0]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev0 = e
    if i1 < active_pairs:
        e = topk_ids[i1]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev1 = e
    if i2 < active_pairs:
        e = topk_ids[i2]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev2 = e
    if i3 < active_pairs:
        e = topk_ids[i3]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev3 = e
    cute.arch.barrier()

    rk0 = cutlass.Int32(0)
    rk1 = cutlass.Int32(0)
    rk2 = cutlass.Int32(0)
    rk3 = cutlass.Int32(0)
    if ev0 >= cutlass.Int32(0):
        rk0 = cute.arch.atomic_add(s_cnt.iterator + ev0, cutlass.Int32(1))
    if ev1 >= cutlass.Int32(0):
        rk1 = cute.arch.atomic_add(s_cnt.iterator + ev1, cutlass.Int32(1))
    if ev2 >= cutlass.Int32(0):
        rk2 = cute.arch.atomic_add(s_cnt.iterator + ev2, cutlass.Int32(1))
    if ev3 >= cutlass.Int32(0):
        rk3 = cute.arch.atomic_add(s_cnt.iterator + ev3, cutlass.Int32(1))

    i = i3 + cutlass.Int32(_COMPACT_CTA_THREADS)
    while i < active_pairs:
        eid = topk_ids[i]
        if eid >= cutlass.Int32(0) and eid < num_groups:
            rk = cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
            slot_of_flat[i] = rk
        else:
            slot_of_flat[i] = cutlass.Int32(-1)
        i = i + cutlass.Int32(_COMPACT_CTA_THREADS)
    cute.arch.barrier()

    cnt = s_cnt[tidx] if tidx < num_groups else cutlass.Int32(0)
    nb = (cnt + cutlass.Int32(127)) >> cutlass.Int32(7)
    act = cutlass.Int32(1) if cnt > cutlass.Int32(0) else cutlass.Int32(0)

    b0, blocks_total = _block_excl_scan_1024(nb, s_wsum_b, lane, warp)
    a0, active_total = _block_excl_scan_1024(act, s_wsum_a, lane, warp)

    t0 = cutlass.Int32(0)
    tiles_total = cutlass.Int32(0)
    if with_tiles != cutlass.Int32(0):
        nt_i = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
        t0, tiles_total = _block_excl_scan_1024(nt_i, s_wsum_t, lane, warp)

    G_eff = (num_groups + num_se) if cutlass.const_expr(enable_se) else num_groups
    nb_se = cutlass.Int32(0)
    nt_se = cutlass.Int32(0)
    active_all = active_total
    blocks_all = blocks_total
    tiles_all = tiles_total
    if cutlass.const_expr(enable_se):
        nb_se = (n_se + cutlass.Int32(127)) >> cutlass.Int32(7)
        nt_se = ((n_se + cutlass.Int32(63)) >> cutlass.Int32(6)) if with_tiles != cutlass.Int32(0) else cutlass.Int32(0)
        act_se = num_se if n_se > cutlass.Int32(0) else cutlass.Int32(0)
        active_all = active_total + act_se
        blocks_all = blocks_total + num_se * nb_se
        tiles_all = tiles_total + num_se * nt_se

    if tidx < num_groups:
        s_blk0[tidx] = b0
        masked_m[tidx] = cnt
        blk0[tidx] = b0
        if cutlass.const_expr(not enable_se):
            if num_ps > cutlass.Int32(0):
                _emit_problem_shapes(
                    problem_shapes, tidx, num_groups, cnt, num_ps,
                    ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
                )
            if want_ptrs != cutlass.Int32(0):
                b0_i64 = cutlass.Int64(b0)
                if num_ps > cutlass.Int32(0):
                    _emit_ptr_arrays_set(ptr_arrays, cutlass.Int32(0), tidx, num_groups, b0_i64, pb00, st00, pb01, st01, pb02, st02)
                if num_ps > cutlass.Int32(1):
                    _emit_ptr_arrays_set(ptr_arrays, cutlass.Int32(1), tidx, num_groups, b0_i64, pb10, st10, pb11, st11, pb12, st12)
                if num_ps > cutlass.Int32(2):
                    _emit_ptr_arrays_set(ptr_arrays, cutlass.Int32(2), tidx, num_groups, b0_i64, pb20, st20, pb21, st21, pb22, st22)
                if num_ps > cutlass.Int32(3):
                    _emit_ptr_arrays_set(ptr_arrays, cutlass.Int32(3), tidx, num_groups, b0_i64, pb30, st30, pb31, st31, pb32, st32)
        if has_slots != cutlass.Int32(0):
            slot_sched[cutlass.Int32(2) + tidx] = cutlass.Int32(0)
            if cnt > cutlass.Int32(0):
                c_clamp = cnt if cnt < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                slot_to_expert[a0] = tidx
                slot_sched[cutlass.Int32(2) + G_eff + a0] = tidx | (c_clamp << cutlass.Int32(16))
            if tidx >= active_all:
                slot_to_expert[tidx] = cutlass.Int32(-1)
                slot_sched[cutlass.Int32(2) + G_eff + tidx] = cutlass.Int32(-1)
        if with_tiles != cutlass.Int32(0):
            nt = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
            k = cutlass.Int32(0)
            while k < nt:
                ti = t0 + k
                left = cnt - k * cutlass.Int32(64)
                rr = left if left < cutlass.Int32(64) else cutlass.Int32(64)
                if ti < tiles_cap:
                    packed_tile = (
                        ((b0 << cutlass.Int32(1)) + k)
                        | (tidx << cutlass.Int32(14))
                        | ((rr - cutlass.Int32(1)) << cutlass.Int32(24))
                    )
                    slot_tiles[ti] = packed_tile
                k = k + cutlass.Int32(1)
            # SM100 fused FC1+FC2 token-tile mode block counters: h << 20 (h in {1, 2})
            if has_slots != cutlass.Int32(0):
                blk_base = cutlass.Int32(2) + (G_eff << cutlass.Int32(1))
                bl = cutlass.Int32(0)
                while bl < nb:
                    rem_b = cnt - (bl << cutlass.Int32(7))
                    h = cutlass.Int32(2) if rem_b > cutlass.Int32(64) else cutlass.Int32(1)
                    slot_sched[blk_base + b0 + bl] = h << cutlass.Int32(20)
                    bl = bl + cutlass.Int32(1)

    if cutlass.const_expr(enable_se):
        if num_se > cutlass.Int32(0):
            s = tidx
            while s < num_se:
                g = num_groups + s
                b0_s = blocks_total + s * nb_se
                masked_m[g] = n_se
                blk0[g] = b0_s
                if has_slots != cutlass.Int32(0):
                    slot_sched[cutlass.Int32(2) + g] = cutlass.Int32(0)
                    if n_se > cutlass.Int32(0):
                        c_se = n_se if n_se < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                        slot_to_expert[active_total + s] = g
                        slot_sched[cutlass.Int32(2) + G_eff + active_total + s] = g | (c_se << cutlass.Int32(16))
                    if g >= active_all:
                        slot_to_expert[g] = cutlass.Int32(-1)
                        slot_sched[cutlass.Int32(2) + G_eff + g] = cutlass.Int32(-1)
                s = s + cutlass.Int32(_COMPACT_CTA_THREADS)
            if with_tiles != cutlass.Int32(0) and n_se > cutlass.Int32(0):
                se_tiles_total = num_se * nt_se
                idx_t = tidx
                while idx_t < se_tiles_total:
                    s_t = cutlass.Int32(0)
                    k_t = idx_t
                    if num_se != cutlass.Int32(1):
                        s_t = idx_t // nt_se
                        k_t = idx_t - s_t * nt_se
                    ti = tiles_total + idx_t
                    b0_st = blocks_total + s_t * nb_se
                    left_t = n_se - (k_t << cutlass.Int32(6))
                    rr_t = left_t if left_t < cutlass.Int32(64) else cutlass.Int32(64)
                    if ti < tiles_cap:
                        slot_tiles[ti] = (
                            ((b0_st << cutlass.Int32(1)) + k_t)
                            | ((num_groups + s_t) << cutlass.Int32(14))
                            | ((rr_t - cutlass.Int32(1)) << cutlass.Int32(24))
                        )
                    idx_t = idx_t + cutlass.Int32(_COMPACT_CTA_THREADS)
                if has_slots != cutlass.Int32(0):
                    blk_base_se = cutlass.Int32(2) + (G_eff << cutlass.Int32(1))
                    se_blks_total = num_se * nb_se
                    idx_b = tidx
                    while idx_b < se_blks_total:
                        s_b = cutlass.Int32(0)
                        bl_b = idx_b
                        if num_se != cutlass.Int32(1):
                            s_b = idx_b // nb_se
                            bl_b = idx_b - s_b * nb_se
                        b0_sb = blocks_total + s_b * nb_se
                        rem_bs = n_se - (bl_b << cutlass.Int32(7))
                        h_s = cutlass.Int32(2) if rem_bs > cutlass.Int32(64) else cutlass.Int32(1)
                        slot_sched[blk_base_se + b0_sb + bl_b] = h_s << cutlass.Int32(20)
                        idx_b = idx_b + cutlass.Int32(_COMPACT_CTA_THREADS)

    if with_tiles != cutlass.Int32(0):
        tf = tiles_all + tidx
        while tf < tiles_cap:
            slot_tiles[tf] = cutlass.Int32(-1)
            tf = tf + cutlass.Int32(_COMPACT_CTA_THREADS)
        if tidx == cutlass.Int32(0):
            tt = tiles_cap if tiles_all > tiles_cap else tiles_all
            slot_tiles[tiles_cap] = tt

    if tidx == cutlass.Int32(0):
        blk0[G_eff] = blocks_all
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)
    cute.arch.barrier()

    if i0 < active_pairs:
        if ev0 < cutlass.Int32(0):
            slot_of_flat[i0] = cutlass.Int32(-1)
        else:
            row0 = (s_blk0[ev0] << cutlass.Int32(7)) + rk0
            slot_of_flat[i0] = row0
            if has_row_map != cutlass.Int32(0):
                row_map[row0] = i0 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row0] = topk_w[i0]
    if i1 < active_pairs:
        if ev1 < cutlass.Int32(0):
            slot_of_flat[i1] = cutlass.Int32(-1)
        else:
            row1 = (s_blk0[ev1] << cutlass.Int32(7)) + rk1
            slot_of_flat[i1] = row1
            if has_row_map != cutlass.Int32(0):
                row_map[row1] = i1 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row1] = topk_w[i1]
    if i2 < active_pairs:
        if ev2 < cutlass.Int32(0):
            slot_of_flat[i2] = cutlass.Int32(-1)
        else:
            row2 = (s_blk0[ev2] << cutlass.Int32(7)) + rk2
            slot_of_flat[i2] = row2
            if has_row_map != cutlass.Int32(0):
                row_map[row2] = i2 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row2] = topk_w[i2]
    if i3 < active_pairs:
        if ev3 < cutlass.Int32(0):
            slot_of_flat[i3] = cutlass.Int32(-1)
        else:
            row3 = (s_blk0[ev3] << cutlass.Int32(7)) + rk3
            slot_of_flat[i3] = row3
            if has_row_map != cutlass.Int32(0):
                row_map[row3] = i3 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row3] = topk_w[i3]

    io = i3 + cutlass.Int32(_COMPACT_CTA_THREADS)
    while io < active_pairs:
        rko = slot_of_flat[io]
        if rko >= cutlass.Int32(0):
            eo = topk_ids[io]
            rowo = (s_blk0[eo] << cutlass.Int32(7)) + rko
            slot_of_flat[io] = rowo
            if has_row_map != cutlass.Int32(0):
                row_map[rowo] = io // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[rowo] = topk_w[io]
        io = io + cutlass.Int32(_COMPACT_CTA_THREADS)

    if cutlass.const_expr(enable_se):
        if active_pairs < num_pairs:
            _fill_neg1_i32_vec_glue(slot_of_flat, active_pairs, num_pairs, tidx, cutlass.Int32(_COMPACT_CTA_THREADS))


@cute.jit
def moe_build_routing_compact_sm100(
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    problem_shapes: cute.Tensor,
    ptr_arrays: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    slot_tiles: cute.Tensor,
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
    has_row_map: cutlass.Int32,
    has_weights: cutlass.Int32,
    want_ptrs: cutlass.Int32,
    with_tiles: cutlass.Int32,
    num_ps: cutlass.Int32,
    ps_n0: cutlass.Int32,
    ps_k0: cutlass.Int32,
    ps_n1: cutlass.Int32,
    ps_k1: cutlass.Int32,
    ps_n2: cutlass.Int32,
    ps_k2: cutlass.Int32,
    ps_n3: cutlass.Int32,
    ps_k3: cutlass.Int32,
    pb00: cutlass.Int64,
    pb01: cutlass.Int64,
    pb02: cutlass.Int64,
    pb10: cutlass.Int64,
    pb11: cutlass.Int64,
    pb12: cutlass.Int64,
    pb20: cutlass.Int64,
    pb21: cutlass.Int64,
    pb22: cutlass.Int64,
    pb30: cutlass.Int64,
    pb31: cutlass.Int64,
    pb32: cutlass.Int64,
    st00: cutlass.Int64,
    st01: cutlass.Int64,
    st02: cutlass.Int64,
    st10: cutlass.Int64,
    st11: cutlass.Int64,
    st12: cutlass.Int64,
    st20: cutlass.Int64,
    st21: cutlass.Int64,
    st22: cutlass.Int64,
    st30: cutlass.Int64,
    st31: cutlass.Int64,
    st32: cutlass.Int64,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    if pdl != cutlass.Int32(0):
        _moe_routing_compact_cta_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles, None,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            z32, z32, z32, pdl, False,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_cta_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles, None,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            z32, z32, z32, pdl, False,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def moe_build_routing_compact_se_sm100(
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    slot_tiles: cute.Tensor,
    n_valid_ptr: cute.Tensor,
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
    has_row_map: cutlass.Int32,
    has_weights: cutlass.Int32,
    with_tiles: cutlass.Int32,
    num_se: cutlass.Int32,
    num_tokens: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    z64 = cutlass.Int64(0)
    if pdl != cutlass.Int32(0):
        _moe_routing_compact_cta_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            None, None, row_map, weight_of_slot, slot_tiles, n_valid_ptr,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, z32, with_tiles, z32,
            z32, z32, z32, z32, z32, z32, z32, z32,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            num_se, num_tokens, has_n_valid, pdl, True,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_cta_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            None, None, row_map, weight_of_slot, slot_tiles, n_valid_ptr,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, z32, with_tiles, z32,
            z32, z32, z32, z32, z32, z32, z32, z32,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            num_se, num_tokens, has_n_valid, pdl, True,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 2. SM100 Router Top-K from Logits (Zero-SMEM reg128/reg256 + SMEM E<=1024)
# =============================================================================

@cute.jit
def _router_token_select_and_write_sm100(
    s_v: cute.Tensor,
    s_best_v: cute.Tensor,
    s_best_e: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    token: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    E: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    row_max_in: cutlass.Float32,
):
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    w_off = warp * cutlass.Int32(_MAX_GROUPS)
    b_off = warp * cutlass.Int32(16)

    full_denom = cutlass.Float32(0.0)
    if renormalize == cutlass.Int32(0):
        rmax = reduce_max_32lanes(row_max_in)
        acc = cutlass.Float32(0.0)
        e = lane
        while e < E:
            acc = acc + _exp_f32(s_v[w_off + e] - rmax)
            e = e + cutlass.Int32(32)
        full_denom = _reduce_sum_32lanes(acc)

    j = cutlass.Int32(0)
    while j < topk:
        bv = neg_inf
        be = cutlass.Int32(0x7FFFFFFF)
        e = lane
        while e < E:
            val = s_v[w_off + e]
            if val > bv:
                bv = val
                be = e
            e = e + cutlass.Int32(32)

        for s_off in cutlass.range_constexpr(5):
            d = 16 >> s_off
            ov = shfl_bfly_f32(bv, cutlass.Int32(d))
            oe = _shfl_bfly_i32(be, cutlass.Int32(d))
            if ov > bv:
                bv = ov
                be = oe
            else:
                if ov == bv:
                    if oe < be:
                        be = oe

        if lane == cutlass.Int32(0):
            s_best_v[b_off + j] = bv
            # Preserve INT32_MAX (0x7FFFFFFF) on all-NaN / all--Inf rows (matching 0.3.0!)
            s_best_e[b_off + j] = be
            if be < E:
                s_v[w_off + be] = neg_inf
        cute.arch.sync_warp()
        j = j + cutlass.Int32(1)

    if lane == cutlass.Int32(0):
        shift = s_best_v[b_off]
        denom = cutlass.Float32(0.0)
        j2 = cutlass.Int32(0)
        while j2 < topk:
            ex = _exp_f32(s_best_v[b_off + j2] - shift)
            s_best_v[b_off + j2] = ex
            denom = denom + ex
            j2 = j2 + cutlass.Int32(1)
        if renormalize == cutlass.Int32(0):
            denom = full_denom
        inv = div_rn_f32(cutlass.Float32(1.0), denom)
        out_base = cutlass.Int64(token) * cutlass.Int64(topk)
        j3 = cutlass.Int32(0)
        while j3 < topk:
            eid = s_best_e[b_off + j3]
            if has_expert_map != cutlass.Int32(0):
                if eid < E:
                    eid = expert_map[eid]
            topk_ids[out_base + cutlass.Int64(j3)] = eid
            topk_w[out_base + cutlass.Int64(j3)] = mul_rn_f32(s_best_v[b_off + j3], inv)
            j3 = j3 + cutlass.Int32(1)


@cute.kernel
def _moe_topk_from_logits_u16_sm100_kernel(
    logits_u16: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_v = smem.allocate_tensor(cutlass.Float32, cute.make_layout((_ROUTER_WARPS * _MAX_GROUPS,)), byte_alignment=16)
    s_best_v = smem.allocate_tensor(cutlass.Float32, cute.make_layout((_ROUTER_WARPS * 16,)), byte_alignment=16)
    s_best_e = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_ROUTER_WARPS * 16,)), byte_alignment=16)

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    token_stride = gdim * cutlass.Int32(_ROUTER_WARPS)
    token = bidx * cutlass.Int32(_ROUTER_WARPS) + warp
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    w_off = warp * cutlass.Int32(_MAX_GROUPS)

    while token < M:
        if has_shared_gate != cutlass.Int32(0):
            if lane == cutlass.Int32(0):
                raw_g = logits_u16[token, E]
                lg = cutlass.Float32(0.0)
                if is_fp16 != cutlass.Int32(0):
                    lg = _f16_u16_to_f32(raw_g)
                else:
                    lg = u32_as_float(cutlass.Uint32(raw_g) << cutlass.Uint32(16))
                shared_gate[token] = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) + _exp_f32(-lg))

        masked = cutlass.Int32(0)
        if has_n_valid != cutlass.Int32(0):
            nv = n_valid[0]
            if token >= nv:
                masked = cutlass.Int32(1)

        if masked != cutlass.Int32(0):
            if lane == cutlass.Int32(0):
                sid = E
                if has_expert_map != cutlass.Int32(0):
                    sid = expert_map[E]
                out_base = cutlass.Int64(token) * cutlass.Int64(topk)
                jm = cutlass.Int32(0)
                while jm < topk:
                    topk_ids[out_base + cutlass.Int64(jm)] = sid
                    topk_w[out_base + cutlass.Int64(jm)] = cutlass.Float32(0.0)
                    jm = jm + cutlass.Int32(1)
        else:
            row_max = neg_inf
            e = lane
            while e < E:
                raw = logits_u16[token, e]
                fv = cutlass.Float32(0.0)
                if is_fp16 != cutlass.Int32(0):
                    fv = _f16_u16_to_f32(raw)
                else:
                    fv = u32_as_float(cutlass.Uint32(raw) << cutlass.Uint32(16))
                s_v[w_off + e] = fv
                row_max = fmax_f32(row_max, fv)
                e = e + cutlass.Int32(32)
            _router_token_select_and_write_sm100(
                s_v, s_best_v, s_best_e, expert_map, topk_ids, topk_w,
                token, warp, lane, E, topk, renormalize, has_expert_map, row_max,
            )
        token = token + token_stride


@cute.jit
def moe_topk_from_logits_u16_sm100(
    logits_u16: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_from_logits_u16_sm100_kernel(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_topk_from_logits_u16_sm100_kernel(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def _moe_topk_from_logits_f32_sm100_kernel(
    logits_f32: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_v = smem.allocate_tensor(cutlass.Float32, cute.make_layout((_ROUTER_WARPS * _MAX_GROUPS,)), byte_alignment=16)
    s_best_v = smem.allocate_tensor(cutlass.Float32, cute.make_layout((_ROUTER_WARPS * 16,)), byte_alignment=16)
    s_best_e = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_ROUTER_WARPS * 16,)), byte_alignment=16)

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    token_stride = gdim * cutlass.Int32(_ROUTER_WARPS)
    token = bidx * cutlass.Int32(_ROUTER_WARPS) + warp
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    w_off = warp * cutlass.Int32(_MAX_GROUPS)

    while token < M:
        if has_shared_gate != cutlass.Int32(0):
            if lane == cutlass.Int32(0):
                lg = logits_f32[token, E]
                shared_gate[token] = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) + _exp_f32(-lg))

        masked = cutlass.Int32(0)
        if has_n_valid != cutlass.Int32(0):
            nv = n_valid[0]
            if token >= nv:
                masked = cutlass.Int32(1)

        if masked != cutlass.Int32(0):
            if lane == cutlass.Int32(0):
                sid = E
                if has_expert_map != cutlass.Int32(0):
                    sid = expert_map[E]
                out_base = cutlass.Int64(token) * cutlass.Int64(topk)
                jm = cutlass.Int32(0)
                while jm < topk:
                    topk_ids[out_base + cutlass.Int64(jm)] = sid
                    topk_w[out_base + cutlass.Int64(jm)] = cutlass.Float32(0.0)
                    jm = jm + cutlass.Int32(1)
        else:
            row_max = neg_inf
            e = lane
            while e < E:
                fv = logits_f32[token, e]
                s_v[w_off + e] = fv
                row_max = fmax_f32(row_max, fv)
                e = e + cutlass.Int32(32)
            _router_token_select_and_write_sm100(
                s_v, s_best_v, s_best_e, expert_map, topk_ids, topk_w,
                token, warp, lane, E, topk, renormalize, has_expert_map, row_max,
            )
        token = token + token_stride


@cute.jit
def moe_topk_from_logits_f32_sm100(
    logits_f32: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_from_logits_f32_sm100_kernel(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_topk_from_logits_f32_sm100_kernel(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


def _make_topk_reg_sm100(k_slots: int, is_f32: bool):
    """Zero-SMEM register-resident router top-k for E <= 128 (k_slots=4) / E <= 256 (k_slots=8)."""
    assert k_slots in (4, 8)
    _eight = k_slots == 8
    _e_full = 256 if _eight else 128

    @cute.kernel
    def _kernel(
        logits: cute.Tensor,
        n_valid: cute.Tensor,
        expert_map: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        shared_gate: cute.Tensor,
        M: cutlass.Int32,
        E: cutlass.Int32,
        topk: cutlass.Int32,
        renormalize: cutlass.Int32,
        is_fp16: cutlass.Int32,
        has_n_valid: cutlass.Int32,
        has_expert_map: cutlass.Int32,
        has_shared_gate: cutlass.Int32,
        pdl: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

        warp = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        token_stride = gdim * cutlass.Int32(_ROUTER_WARPS)
        token = bidx * cutlass.Int32(_ROUTER_WARPS) + warp
        neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))

        g_base = cutlass.Uint64(logits.iterator.toint())
        ld_elems = cutlass.Int64(logits.stride[0])
        vec_ok = cutlass.Int32(0)
        if cutlass.const_expr(is_f32):
            if (
                E == cutlass.Int32(_e_full)
                and (g_base & cutlass.Uint64(15)) == cutlass.Uint64(0)
                and (ld_elems & cutlass.Int64(3)) == cutlass.Int64(0)
            ):
                vec_ok = cutlass.Int32(1)
        elif cutlass.const_expr(_eight):
            if (
                E == cutlass.Int32(256)
                and (g_base & cutlass.Uint64(15)) == cutlass.Uint64(0)
                and (ld_elems & cutlass.Int64(7)) == cutlass.Int64(0)
            ):
                vec_ok = cutlass.Int32(1)
        else:
            if (
                E == cutlass.Int32(128)
                and (g_base & cutlass.Uint64(7)) == cutlass.Uint64(0)
                and (ld_elems & cutlass.Int64(3)) == cutlass.Int64(0)
            ):
                vec_ok = cutlass.Int32(1)

        base_e = lane
        step_e = cutlass.Int32(32)
        if vec_ok != cutlass.Int32(0):
            base_e = lane << cutlass.Int32(3 if _eight else 2)
            step_e = cutlass.Int32(1)

        e0 = base_e
        e1 = base_e + step_e
        e2 = e1 + step_e
        e3 = e2 + step_e
        e4 = e3 + step_e
        e5 = e4 + step_e
        e6 = e5 + step_e
        e7 = e6 + step_e

        while token < M:
            if has_shared_gate != cutlass.Int32(0):
                if lane == cutlass.Int32(0):
                    lg = cutlass.Float32(0.0)
                    if cutlass.const_expr(is_f32):
                        lg = logits[token, E]
                    else:
                        raw_g = logits[token, E]
                        if is_fp16 != cutlass.Int32(0):
                            lg = _f16_u16_to_f32(raw_g)
                        else:
                            lg = u32_as_float(cutlass.Uint32(raw_g) << cutlass.Uint32(16))
                    shared_gate[token] = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) + _exp_f32(-lg))

            masked = cutlass.Int32(0)
            if has_n_valid != cutlass.Int32(0):
                if token >= n_valid[0]:
                    masked = cutlass.Int32(1)

            if masked != cutlass.Int32(0):
                if lane < topk:
                    sid = E
                    if has_expert_map != cutlass.Int32(0):
                        sid = expert_map[E]
                    out_base = cutlass.Int64(token) * cutlass.Int64(topk)
                    topk_ids[out_base + cutlass.Int64(lane)] = sid
                    topk_w[out_base + cutlass.Int64(lane)] = cutlass.Float32(0.0)
            else:
                v0 = neg_inf
                v1 = neg_inf
                v2 = neg_inf
                v3 = neg_inf
                v4 = neg_inf
                v5 = neg_inf
                v6 = neg_inf
                v7 = neg_inf
                if vec_ok != cutlass.Int32(0):
                    if cutlass.const_expr(is_f32):
                        row_addr = (
                            g_base
                            + cutlass.Uint64((cutlass.Int64(token) * ld_elems) << cutlass.Int64(2))
                            + cutlass.Uint64(lane << cutlass.Int32(5 if _eight else 4))
                        )
                        u0, u1, u2, u3 = _ldg_v4_u32_addr(row_addr)
                        v0 = u32_as_float(u0)
                        v1 = u32_as_float(u1)
                        v2 = u32_as_float(u2)
                        v3 = u32_as_float(u3)
                        if cutlass.const_expr(_eight):
                            u4, u5, u6, u7 = _ldg_v4_u32_addr(row_addr + cutlass.Uint64(16))
                            v4 = u32_as_float(u4)
                            v5 = u32_as_float(u5)
                            v6 = u32_as_float(u6)
                            v7 = u32_as_float(u7)
                    elif cutlass.const_expr(_eight):
                        row_addr = (
                            g_base
                            + cutlass.Uint64((cutlass.Int64(token) * ld_elems) << cutlass.Int64(1))
                            + cutlass.Uint64(lane << cutlass.Int32(4))
                        )
                        w0, w1, w2, w3 = _ldg_v4_u32_addr(row_addr)
                        if is_fp16 == cutlass.Int32(0):
                            v0, v1 = unpack_bf16x2_to_f32_pair(w0)
                            v2, v3 = unpack_bf16x2_to_f32_pair(w1)
                            v4, v5 = unpack_bf16x2_to_f32_pair(w2)
                            v6, v7 = unpack_bf16x2_to_f32_pair(w3)
                        else:
                            v0 = _f16_u16_to_f32(cutlass.Uint16(w0 & cutlass.Uint32(0xFFFF)))
                            v1 = _f16_u16_to_f32(cutlass.Uint16(w0 >> cutlass.Uint32(16)))
                            v2 = _f16_u16_to_f32(cutlass.Uint16(w1 & cutlass.Uint32(0xFFFF)))
                            v3 = _f16_u16_to_f32(cutlass.Uint16(w1 >> cutlass.Uint32(16)))
                            v4 = _f16_u16_to_f32(cutlass.Uint16(w2 & cutlass.Uint32(0xFFFF)))
                            v5 = _f16_u16_to_f32(cutlass.Uint16(w2 >> cutlass.Uint32(16)))
                            v6 = _f16_u16_to_f32(cutlass.Uint16(w3 & cutlass.Uint32(0xFFFF)))
                            v7 = _f16_u16_to_f32(cutlass.Uint16(w3 >> cutlass.Uint32(16)))
                    else:
                        row_addr = (
                            g_base
                            + cutlass.Uint64((cutlass.Int64(token) * ld_elems) << cutlass.Int64(1))
                            + cutlass.Uint64(lane << cutlass.Int32(3))
                        )
                        w0, w1 = _ldg_v2_u32_addr(row_addr)
                        if is_fp16 == cutlass.Int32(0):
                            v0, v1 = unpack_bf16x2_to_f32_pair(w0)
                            v2, v3 = unpack_bf16x2_to_f32_pair(w1)
                        else:
                            v0 = _f16_u16_to_f32(cutlass.Uint16(w0 & cutlass.Uint32(0xFFFF)))
                            v1 = _f16_u16_to_f32(cutlass.Uint16(w0 >> cutlass.Uint32(16)))
                            v2 = _f16_u16_to_f32(cutlass.Uint16(w1 & cutlass.Uint32(0xFFFF)))
                            v3 = _f16_u16_to_f32(cutlass.Uint16(w1 >> cutlass.Uint32(16)))
                else:
                    # Keep `if is_fp16 == 0:` strictly OUTSIDE loads so raw u16 temporaries never
                    # overlap live v0..v7 registers across all 8 predicates (guarantees STACK=0!).
                    if cutlass.const_expr(is_f32):
                        if lane < E:
                            v0 = logits[token, lane]
                        if lane + cutlass.Int32(32) < E:
                            v1 = logits[token, lane + cutlass.Int32(32)]
                        if lane + cutlass.Int32(64) < E:
                            v2 = logits[token, lane + cutlass.Int32(64)]
                        if lane + cutlass.Int32(96) < E:
                            v3 = logits[token, lane + cutlass.Int32(96)]
                        if cutlass.const_expr(_eight):
                            if lane + cutlass.Int32(128) < E:
                                v4 = logits[token, lane + cutlass.Int32(128)]
                            if lane + cutlass.Int32(160) < E:
                                v5 = logits[token, lane + cutlass.Int32(160)]
                            if lane + cutlass.Int32(192) < E:
                                v6 = logits[token, lane + cutlass.Int32(192)]
                            if lane + cutlass.Int32(224) < E:
                                v7 = logits[token, lane + cutlass.Int32(224)]
                    else:
                        if is_fp16 == cutlass.Int32(0):
                            if lane < E:
                                v0 = u32_as_float(cutlass.Uint32(logits[token, lane]) << cutlass.Uint32(16))
                            if lane + cutlass.Int32(32) < E:
                                v1 = u32_as_float(cutlass.Uint32(logits[token, lane + cutlass.Int32(32)]) << cutlass.Uint32(16))
                            if lane + cutlass.Int32(64) < E:
                                v2 = u32_as_float(cutlass.Uint32(logits[token, lane + cutlass.Int32(64)]) << cutlass.Uint32(16))
                            if lane + cutlass.Int32(96) < E:
                                v3 = u32_as_float(cutlass.Uint32(logits[token, lane + cutlass.Int32(96)]) << cutlass.Uint32(16))
                            if cutlass.const_expr(_eight):
                                if lane + cutlass.Int32(128) < E:
                                    v4 = u32_as_float(cutlass.Uint32(logits[token, lane + cutlass.Int32(128)]) << cutlass.Uint32(16))
                                if lane + cutlass.Int32(160) < E:
                                    v5 = u32_as_float(cutlass.Uint32(logits[token, lane + cutlass.Int32(160)]) << cutlass.Uint32(16))
                                if lane + cutlass.Int32(192) < E:
                                    v6 = u32_as_float(cutlass.Uint32(logits[token, lane + cutlass.Int32(192)]) << cutlass.Uint32(16))
                                if lane + cutlass.Int32(224) < E:
                                    v7 = u32_as_float(cutlass.Uint32(logits[token, lane + cutlass.Int32(224)]) << cutlass.Uint32(16))
                        else:
                            if lane < E:
                                v0 = _f16_u16_to_f32(logits[token, lane])
                            if lane + cutlass.Int32(32) < E:
                                v1 = _f16_u16_to_f32(logits[token, lane + cutlass.Int32(32)])
                            if lane + cutlass.Int32(64) < E:
                                v2 = _f16_u16_to_f32(logits[token, lane + cutlass.Int32(64)])
                            if lane + cutlass.Int32(96) < E:
                                v3 = _f16_u16_to_f32(logits[token, lane + cutlass.Int32(96)])
                            if cutlass.const_expr(_eight):
                                if lane + cutlass.Int32(128) < E:
                                    v4 = _f16_u16_to_f32(logits[token, lane + cutlass.Int32(128)])
                                if lane + cutlass.Int32(160) < E:
                                    v5 = _f16_u16_to_f32(logits[token, lane + cutlass.Int32(160)])
                                if lane + cutlass.Int32(192) < E:
                                    v6 = _f16_u16_to_f32(logits[token, lane + cutlass.Int32(192)])
                                if lane + cutlass.Int32(224) < E:
                                    v7 = _f16_u16_to_f32(logits[token, lane + cutlass.Int32(224)])

                full_denom = cutlass.Float32(0.0)
                if renormalize == cutlass.Int32(0):
                    rmax = fmax_f32(fmax_f32(v0, v1), fmax_f32(v2, v3))
                    if cutlass.const_expr(_eight):
                        rmax = fmax_f32(rmax, fmax_f32(fmax_f32(v4, v5), fmax_f32(v6, v7)))
                    rmax = reduce_max_32lanes(rmax)
                    acc = cutlass.Float32(0.0)
                    if e0 < E:
                        acc = acc + _exp_f32(v0 - rmax)
                    if e1 < E:
                        acc = acc + _exp_f32(v1 - rmax)
                    if e2 < E:
                        acc = acc + _exp_f32(v2 - rmax)
                    if e3 < E:
                        acc = acc + _exp_f32(v3 - rmax)
                    if cutlass.const_expr(_eight):
                        if e4 < E:
                            acc = acc + _exp_f32(v4 - rmax)
                        if e5 < E:
                            acc = acc + _exp_f32(v5 - rmax)
                        if e6 < E:
                            acc = acc + _exp_f32(v6 - rmax)
                        if e7 < E:
                            acc = acc + _exp_f32(v7 - rmax)
                    full_denom = _reduce_sum_32lanes(acc)

                my_bv = neg_inf
                my_be = cutlass.Int32(0x7FFFFFFF)
                j = cutlass.Int32(0)
                while j < topk:
                    bv = neg_inf
                    be = cutlass.Int32(0x7FFFFFFF)
                    if v0 > bv:
                        bv = v0
                        be = e0
                    if v1 > bv:
                        bv = v1
                        be = e1
                    if v2 > bv:
                        bv = v2
                        be = e2
                    if v3 > bv:
                        bv = v3
                        be = e3
                    if cutlass.const_expr(_eight):
                        if v4 > bv:
                            bv = v4
                            be = e4
                        if v5 > bv:
                            bv = v5
                            be = e5
                        if v6 > bv:
                            bv = v6
                            be = e6
                        if v7 > bv:
                            bv = v7
                            be = e7

                    for s_off in cutlass.range_constexpr(5):
                        d = 16 >> s_off
                        ov = shfl_bfly_f32(bv, cutlass.Int32(d))
                        oe = _shfl_bfly_i32(be, cutlass.Int32(d))
                        if ov > bv:
                            bv = ov
                            be = oe
                        else:
                            if ov == bv:
                                if oe < be:
                                    be = oe

                    if be == e0:
                        v0 = neg_inf
                    if be == e1:
                        v1 = neg_inf
                    if be == e2:
                        v2 = neg_inf
                    if be == e3:
                        v3 = neg_inf
                    if cutlass.const_expr(_eight):
                        if be == e4:
                            v4 = neg_inf
                        if be == e5:
                            v5 = neg_inf
                        if be == e6:
                            v6 = neg_inf
                        if be == e7:
                            v7 = neg_inf

                    if lane == j:
                        my_bv = bv
                        my_be = be
                    j = j + cutlass.Int32(1)

                shift = _shfl_idx_f32(my_bv, cutlass.Int32(0))
                my_ex = cutlass.Float32(0.0)
                if lane < topk:
                    my_ex = _exp_f32(my_bv - shift)

                denom = full_denom
                if renormalize != cutlass.Int32(0):
                    denom = cutlass.Float32(0.0)
                    j2 = cutlass.Int32(0)
                    while j2 < topk:
                        denom = denom + _shfl_idx_f32(my_ex, j2)
                        j2 = j2 + cutlass.Int32(1)
                inv = div_rn_f32(cutlass.Float32(1.0), denom)

                if lane < topk:
                    eid = my_be
                    if has_expert_map != cutlass.Int32(0):
                        if eid < E:
                            eid = expert_map[eid]
                    out_base = cutlass.Int64(token) * cutlass.Int64(topk)
                    topk_ids[out_base + cutlass.Int64(lane)] = eid
                    topk_w[out_base + cutlass.Int64(lane)] = mul_rn_f32(my_ex, inv)
            token = token + token_stride

    return _kernel


_moe_topk_u16_reg128_sm100_k = _make_topk_reg_sm100(4, False)
_moe_topk_f32_reg128_sm100_k = _make_topk_reg_sm100(4, True)
_moe_topk_u16_reg256_sm100_k = _make_topk_reg_sm100(8, False)
_moe_topk_f32_reg256_sm100_k = _make_topk_reg_sm100(8, True)


@cute.jit
def moe_topk_from_logits_u16_reg128_sm100(
    logits_u16: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_u16_reg128_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_u16_reg128_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_from_logits_f32_reg128_sm100(
    logits_f32: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_f32_reg128_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, cutlass.Int32(0), has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_f32_reg128_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, cutlass.Int32(0), has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_from_logits_u16_reg256_sm100(
    logits_u16: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_u16_reg256_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_u16_reg256_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_from_logits_f32_reg256_sm100(
    logits_f32: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_f32_reg256_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, cutlass.Int32(0), has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_f32_reg256_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, cutlass.Int32(0), has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=False)


# =============================================================================
# 3. 8-CTA DSMEM Cluster Compact Routing Builder
# =============================================================================

@dsl_user_op
def _ld_shared_cluster_i32(
    smem_ptr: cute.Pointer,
    peer_rank: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int32:
    """Read an int32 from a peer CTA's shared memory in the same SM100 cluster (DSMEM)."""
    smem_u32 = smem_ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.i32(),
        [smem_u32, cutlass.Int32(peer_rank).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 raddr;\n"
        "  mapa.shared::cluster.u32 raddr, $1, $2;\n"
        "  ld.shared::cluster.u32 $0, [raddr];\n"
        "}",
        "=r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.kernel
def _moe_routing_compact_cluster8_sm100_kernel(
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    problem_shapes: Optional[cute.Tensor],
    ptr_arrays: Optional[cute.Tensor],
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    slot_tiles: cute.Tensor,
    n_valid_ptr: Optional[cute.Tensor],
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
    has_row_map: cutlass.Int32,
    has_weights: cutlass.Int32,
    want_ptrs: cutlass.Int32,
    with_tiles: cutlass.Int32,
    num_ps: cutlass.Int32,
    ps_n0: cutlass.Int32,
    ps_k0: cutlass.Int32,
    ps_n1: cutlass.Int32,
    ps_k1: cutlass.Int32,
    ps_n2: cutlass.Int32,
    ps_k2: cutlass.Int32,
    ps_n3: cutlass.Int32,
    ps_k3: cutlass.Int32,
    pb00: cutlass.Int64,
    pb01: cutlass.Int64,
    pb02: cutlass.Int64,
    pb10: cutlass.Int64,
    pb11: cutlass.Int64,
    pb12: cutlass.Int64,
    pb20: cutlass.Int64,
    pb21: cutlass.Int64,
    pb22: cutlass.Int64,
    pb30: cutlass.Int64,
    pb31: cutlass.Int64,
    pb32: cutlass.Int64,
    st00: cutlass.Int64,
    st01: cutlass.Int64,
    st02: cutlass.Int64,
    st10: cutlass.Int64,
    st11: cutlass.Int64,
    st12: cutlass.Int64,
    st20: cutlass.Int64,
    st21: cutlass.Int64,
    st22: cutlass.Int64,
    st30: cutlass.Int64,
    st31: cutlass.Int64,
    st32: cutlass.Int64,
    num_se: cutlass.Int32,
    num_tokens: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    pdl: cutlass.Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    """8-CTA DSMEM cluster compact routing builder (zero extra global memory, exact SM100 contract)."""
    tidx, _, _ = cute.arch.thread_idx()
    rank, _, _ = cute.arch.block_idx()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_wsum_b = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_a = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_t = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)

    active_pairs = num_pairs
    n_se = cutlass.Int32(0)
    if cutlass.const_expr(enable_se):
        n_live_tok = num_tokens
        if has_n_valid != cutlass.Int32(0):
            nv = n_valid_ptr[0]
            if nv < cutlass.Int32(0):
                nv = cutlass.Int32(0)
            if nv < n_live_tok:
                n_live_tok = nv
            ap = n_live_tok * topk
            if ap < active_pairs:
                active_pairs = ap
        if num_se > cutlass.Int32(0):
            n_se = n_live_tok

    chunk = (active_pairs + cutlass.Int32(7)) >> cutlass.Int32(3)
    start = rank * chunk
    end = start + chunk
    if end > active_pairs:
        end = active_pairs

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)

    ev0 = cutlass.Int32(-1)
    ev1 = cutlass.Int32(-1)
    ev2 = cutlass.Int32(-1)
    ev3 = cutlass.Int32(-1)
    i0 = start + tidx
    i1 = i0 + cutlass.Int32(_COMPACT_CTA_THREADS)
    i2 = i1 + cutlass.Int32(_COMPACT_CTA_THREADS)
    i3 = i2 + cutlass.Int32(_COMPACT_CTA_THREADS)
    if i0 < end:
        e = topk_ids[i0]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev0 = e
    if i1 < end:
        e = topk_ids[i1]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev1 = e
    if i2 < end:
        e = topk_ids[i2]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev2 = e
    if i3 < end:
        e = topk_ids[i3]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev3 = e
    cute.arch.barrier()

    rk0 = cutlass.Int32(0)
    rk1 = cutlass.Int32(0)
    rk2 = cutlass.Int32(0)
    rk3 = cutlass.Int32(0)
    if ev0 >= cutlass.Int32(0):
        rk0 = cute.arch.atomic_add(s_cnt.iterator + ev0, cutlass.Int32(1))
    if ev1 >= cutlass.Int32(0):
        rk1 = cute.arch.atomic_add(s_cnt.iterator + ev1, cutlass.Int32(1))
    if ev2 >= cutlass.Int32(0):
        rk2 = cute.arch.atomic_add(s_cnt.iterator + ev2, cutlass.Int32(1))
    if ev3 >= cutlass.Int32(0):
        rk3 = cute.arch.atomic_add(s_cnt.iterator + ev3, cutlass.Int32(1))

    i = i3 + cutlass.Int32(_COMPACT_CTA_THREADS)
    while i < end:
        eid = topk_ids[i]
        if eid >= cutlass.Int32(0) and eid < num_groups:
            rk = cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
            slot_of_flat[i] = rk
        else:
            slot_of_flat[i] = cutlass.Int32(-1)
        i = i + cutlass.Int32(_COMPACT_CTA_THREADS)
    cute.arch.barrier()
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()

    cnt = cutlass.Int32(0)
    my_off = cutlass.Int32(0)
    if tidx < num_groups:
        c0 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(0))
        c1 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(1))
        c2 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(2))
        c3 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(3))
        c4 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(4))
        c5 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(5))
        c6 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(6))
        c7 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(7))
        cnt = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7
        if rank > cutlass.Int32(0):
            my_off = my_off + c0
        if rank > cutlass.Int32(1):
            my_off = my_off + c1
        if rank > cutlass.Int32(2):
            my_off = my_off + c2
        if rank > cutlass.Int32(3):
            my_off = my_off + c3
        if rank > cutlass.Int32(4):
            my_off = my_off + c4
        if rank > cutlass.Int32(5):
            my_off = my_off + c5
        if rank > cutlass.Int32(6):
            my_off = my_off + c6
        s_off[tidx] = my_off
    cute.arch.cluster_arrive()

    nb = ((cnt + cutlass.Int32(127)) >> cutlass.Int32(7)) if tidx < num_groups else cutlass.Int32(0)
    b0, blocks_total = _block_excl_scan_1024(nb, s_wsum_b, lane, warp)
    if tidx < num_groups:
        s_blk0[tidx] = b0

    if rank == cutlass.Int32(0):
        act = cutlass.Int32(1) if (tidx < num_groups and cnt > cutlass.Int32(0)) else cutlass.Int32(0)
        a0, active_total = _block_excl_scan_1024(act, s_wsum_a, lane, warp)
        t0 = cutlass.Int32(0)
        tiles_total = cutlass.Int32(0)
        if with_tiles != cutlass.Int32(0):
            nt_i = ((cnt + cutlass.Int32(63)) >> cutlass.Int32(6)) if tidx < num_groups else cutlass.Int32(0)
            t0, tiles_total = _block_excl_scan_1024(nt_i, s_wsum_t, lane, warp)

        G_eff = (num_groups + num_se) if cutlass.const_expr(enable_se) else num_groups
        nb_se = cutlass.Int32(0)
        nt_se = cutlass.Int32(0)
        active_all = active_total
        blocks_all = blocks_total
        tiles_all = tiles_total
        if cutlass.const_expr(enable_se):
            nb_se = (n_se + cutlass.Int32(127)) >> cutlass.Int32(7)
            nt_se = ((n_se + cutlass.Int32(63)) >> cutlass.Int32(6)) if with_tiles != cutlass.Int32(0) else cutlass.Int32(0)
            act_se = num_se if n_se > cutlass.Int32(0) else cutlass.Int32(0)
            active_all = active_total + act_se
            blocks_all = blocks_total + num_se * nb_se
            tiles_all = tiles_total + num_se * nt_se

        if tidx < num_groups:
            masked_m[tidx] = cnt
            blk0[tidx] = b0
            if cutlass.const_expr(not enable_se):
                if num_ps > cutlass.Int32(0):
                    _emit_problem_shapes(
                        problem_shapes, tidx, num_groups, cnt, num_ps,
                        ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
                    )
                if want_ptrs != cutlass.Int32(0):
                    b0_i64 = cutlass.Int64(b0)
                    if num_ps > cutlass.Int32(0):
                        _emit_ptr_arrays_set(ptr_arrays, cutlass.Int32(0), tidx, num_groups, b0_i64, pb00, st00, pb01, st01, pb02, st02)
                    if num_ps > cutlass.Int32(1):
                        _emit_ptr_arrays_set(ptr_arrays, cutlass.Int32(1), tidx, num_groups, b0_i64, pb10, st10, pb11, st11, pb12, st12)
                    if num_ps > cutlass.Int32(2):
                        _emit_ptr_arrays_set(ptr_arrays, cutlass.Int32(2), tidx, num_groups, b0_i64, pb20, st20, pb21, st21, pb22, st22)
                    if num_ps > cutlass.Int32(3):
                        _emit_ptr_arrays_set(ptr_arrays, cutlass.Int32(3), tidx, num_groups, b0_i64, pb30, st30, pb31, st31, pb32, st32)
            if has_slots != cutlass.Int32(0):
                slot_sched[cutlass.Int32(2) + tidx] = cutlass.Int32(0)
                if cnt > cutlass.Int32(0):
                    c_clamp = cnt if cnt < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                    slot_to_expert[a0] = tidx
                    slot_sched[cutlass.Int32(2) + G_eff + a0] = tidx | (c_clamp << cutlass.Int32(16))
                if tidx >= active_all:
                    slot_to_expert[tidx] = cutlass.Int32(-1)
                    slot_sched[cutlass.Int32(2) + G_eff + tidx] = cutlass.Int32(-1)
            if with_tiles != cutlass.Int32(0):
                nt = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
                k = cutlass.Int32(0)
                while k < nt:
                    ti = t0 + k
                    left = cnt - k * cutlass.Int32(64)
                    rr = left if left < cutlass.Int32(64) else cutlass.Int32(64)
                    if ti < tiles_cap:
                        packed_tile = (
                            ((b0 << cutlass.Int32(1)) + k)
                            | (tidx << cutlass.Int32(14))
                            | ((rr - cutlass.Int32(1)) << cutlass.Int32(24))
                        )
                        slot_tiles[ti] = packed_tile
                    k = k + cutlass.Int32(1)
                if has_slots != cutlass.Int32(0):
                    blk_base = cutlass.Int32(2) + (G_eff << cutlass.Int32(1))
                    bl = cutlass.Int32(0)
                    while bl < nb:
                        rem_b = cnt - (bl << cutlass.Int32(7))
                        h = cutlass.Int32(2) if rem_b > cutlass.Int32(64) else cutlass.Int32(1)
                        slot_sched[blk_base + b0 + bl] = h << cutlass.Int32(20)
                        bl = bl + cutlass.Int32(1)

        if cutlass.const_expr(enable_se):
            if num_se > cutlass.Int32(0):
                s = tidx
                while s < num_se:
                    g = num_groups + s
                    b0_s = blocks_total + s * nb_se
                    masked_m[g] = n_se
                    blk0[g] = b0_s
                    if has_slots != cutlass.Int32(0):
                        slot_sched[cutlass.Int32(2) + g] = cutlass.Int32(0)
                        if n_se > cutlass.Int32(0):
                            c_se = n_se if n_se < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                            slot_to_expert[active_total + s] = g
                            slot_sched[cutlass.Int32(2) + G_eff + active_total + s] = g | (c_se << cutlass.Int32(16))
                        if g >= active_all:
                            slot_to_expert[g] = cutlass.Int32(-1)
                            slot_sched[cutlass.Int32(2) + G_eff + g] = cutlass.Int32(-1)
                    s = s + cutlass.Int32(_COMPACT_CTA_THREADS)
                if with_tiles != cutlass.Int32(0) and n_se > cutlass.Int32(0):
                    se_tiles_total = num_se * nt_se
                    idx_t = tidx
                    while idx_t < se_tiles_total:
                        s_t = cutlass.Int32(0)
                        k_t = idx_t
                        if num_se != cutlass.Int32(1):
                            s_t = idx_t // nt_se
                            k_t = idx_t - s_t * nt_se
                        ti = tiles_total + idx_t
                        b0_st = blocks_total + s_t * nb_se
                        left_t = n_se - (k_t << cutlass.Int32(6))
                        rr_t = left_t if left_t < cutlass.Int32(64) else cutlass.Int32(64)
                        if ti < tiles_cap:
                            slot_tiles[ti] = (
                                ((b0_st << cutlass.Int32(1)) + k_t)
                                | ((num_groups + s_t) << cutlass.Int32(14))
                                | ((rr_t - cutlass.Int32(1)) << cutlass.Int32(24))
                            )
                        idx_t = idx_t + cutlass.Int32(_COMPACT_CTA_THREADS)
                    if has_slots != cutlass.Int32(0):
                        blk_base_se = cutlass.Int32(2) + (G_eff << cutlass.Int32(1))
                        se_blks_total = num_se * nb_se
                        idx_b = tidx
                        while idx_b < se_blks_total:
                            s_b = cutlass.Int32(0)
                            bl_b = idx_b
                            if num_se != cutlass.Int32(1):
                                s_b = idx_b // nb_se
                                bl_b = idx_b - s_b * nb_se
                            b0_sb = blocks_total + s_b * nb_se
                            rem_bs = n_se - (bl_b << cutlass.Int32(7))
                            h_s = cutlass.Int32(2) if rem_bs > cutlass.Int32(64) else cutlass.Int32(1)
                            slot_sched[blk_base_se + b0_sb + bl_b] = h_s << cutlass.Int32(20)
                            idx_b = idx_b + cutlass.Int32(_COMPACT_CTA_THREADS)

        if with_tiles != cutlass.Int32(0):
            tf = tiles_all + tidx
            while tf < tiles_cap:
                slot_tiles[tf] = cutlass.Int32(-1)
                tf = tf + cutlass.Int32(_COMPACT_CTA_THREADS)
            if tidx == cutlass.Int32(0):
                tt = tiles_cap if tiles_all > tiles_cap else tiles_all
                slot_tiles[tiles_cap] = tt

        if tidx == cutlass.Int32(0):
            blk0[G_eff] = blocks_all
            if has_slots != cutlass.Int32(0):
                slot_sched[0] = cutlass.Int32(0)
                slot_sched[1] = cutlass.Int32(0)
    cute.arch.barrier()

    if i0 < end:
        if ev0 < cutlass.Int32(0):
            slot_of_flat[i0] = cutlass.Int32(-1)
        else:
            row0 = (s_blk0[ev0] << cutlass.Int32(7)) + s_off[ev0] + rk0
            slot_of_flat[i0] = row0
            if has_row_map != cutlass.Int32(0):
                row_map[row0] = i0 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row0] = topk_w[i0]
    if i1 < end:
        if ev1 < cutlass.Int32(0):
            slot_of_flat[i1] = cutlass.Int32(-1)
        else:
            row1 = (s_blk0[ev1] << cutlass.Int32(7)) + s_off[ev1] + rk1
            slot_of_flat[i1] = row1
            if has_row_map != cutlass.Int32(0):
                row_map[row1] = i1 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row1] = topk_w[i1]
    if i2 < end:
        if ev2 < cutlass.Int32(0):
            slot_of_flat[i2] = cutlass.Int32(-1)
        else:
            row2 = (s_blk0[ev2] << cutlass.Int32(7)) + s_off[ev2] + rk2
            slot_of_flat[i2] = row2
            if has_row_map != cutlass.Int32(0):
                row_map[row2] = i2 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row2] = topk_w[i2]
    if i3 < end:
        if ev3 < cutlass.Int32(0):
            slot_of_flat[i3] = cutlass.Int32(-1)
        else:
            row3 = (s_blk0[ev3] << cutlass.Int32(7)) + s_off[ev3] + rk3
            slot_of_flat[i3] = row3
            if has_row_map != cutlass.Int32(0):
                row_map[row3] = i3 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row3] = topk_w[i3]

    io = i3 + cutlass.Int32(_COMPACT_CTA_THREADS)
    while io < end:
        rko = slot_of_flat[io]
        if rko >= cutlass.Int32(0):
            eo = topk_ids[io]
            rowo = (s_blk0[eo] << cutlass.Int32(7)) + s_off[eo] + rko
            slot_of_flat[io] = rowo
            if has_row_map != cutlass.Int32(0):
                row_map[rowo] = io // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[rowo] = topk_w[io]
        io = io + cutlass.Int32(_COMPACT_CTA_THREADS)

    if cutlass.const_expr(enable_se):
        if active_pairs < num_pairs:
            p_cnt = num_pairs - active_pairs
            p_chunk = (p_cnt + cutlass.Int32(7)) >> cutlass.Int32(3)
            p_start = active_pairs + rank * p_chunk
            p_end = p_start + p_chunk
            if p_end > num_pairs:
                p_end = num_pairs
            _fill_neg1_i32_vec_glue(slot_of_flat, p_start, p_end, tidx, cutlass.Int32(_COMPACT_CTA_THREADS))
    cute.arch.cluster_wait()


@cute.jit
def moe_build_routing_compact_cluster8_sm100(
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    problem_shapes: cute.Tensor,
    ptr_arrays: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    slot_tiles: cute.Tensor,
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
    has_row_map: cutlass.Int32,
    has_weights: cutlass.Int32,
    want_ptrs: cutlass.Int32,
    with_tiles: cutlass.Int32,
    num_ps: cutlass.Int32,
    ps_n0: cutlass.Int32,
    ps_k0: cutlass.Int32,
    ps_n1: cutlass.Int32,
    ps_k1: cutlass.Int32,
    ps_n2: cutlass.Int32,
    ps_k2: cutlass.Int32,
    ps_n3: cutlass.Int32,
    ps_k3: cutlass.Int32,
    pb00: cutlass.Int64,
    pb01: cutlass.Int64,
    pb02: cutlass.Int64,
    pb10: cutlass.Int64,
    pb11: cutlass.Int64,
    pb12: cutlass.Int64,
    pb20: cutlass.Int64,
    pb21: cutlass.Int64,
    pb22: cutlass.Int64,
    pb30: cutlass.Int64,
    pb31: cutlass.Int64,
    pb32: cutlass.Int64,
    st00: cutlass.Int64,
    st01: cutlass.Int64,
    st02: cutlass.Int64,
    st10: cutlass.Int64,
    st11: cutlass.Int64,
    st12: cutlass.Int64,
    st20: cutlass.Int64,
    st21: cutlass.Int64,
    st22: cutlass.Int64,
    st30: cutlass.Int64,
    st31: cutlass.Int64,
    st32: cutlass.Int64,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    if pdl != cutlass.Int32(0):
        _moe_routing_compact_cluster8_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles, None,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            z32, z32, z32, pdl, False,
        ).launch(
            grid=[8, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[8, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_cluster8_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles, None,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            z32, z32, z32, pdl, False,
        ).launch(
            grid=[8, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[8, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def moe_build_routing_compact_cluster8_se_sm100(
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    slot_tiles: cute.Tensor,
    n_valid_ptr: cute.Tensor,
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
    has_row_map: cutlass.Int32,
    has_weights: cutlass.Int32,
    with_tiles: cutlass.Int32,
    num_se: cutlass.Int32,
    num_tokens: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    z64 = cutlass.Int64(0)
    if pdl != cutlass.Int32(0):
        _moe_routing_compact_cluster8_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            None, None, row_map, weight_of_slot, slot_tiles, n_valid_ptr,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, z32, with_tiles, z32,
            z32, z32, z32, z32, z32, z32, z32, z32,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            num_se, num_tokens, has_n_valid, pdl, True,
        ).launch(
            grid=[8, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[8, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_cluster8_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            None, None, row_map, weight_of_slot, slot_tiles, n_valid_ptr,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, z32, with_tiles, z32,
            z32, z32, z32, z32, z32, z32, z32, z32,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            num_se, num_tokens, has_n_valid, pdl, True,
        ).launch(
            grid=[8, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[8, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 4. SM100 Vectorized 128-bit MoE Combine (256 threads, pre-PDL prefetch, 8x LDG.128)
# =============================================================================
_COMBINE_SM100_THREADS = 256


@cute.jit
def _decode_combine_tile(tile_idx: cutlass.Int64, tiles_per_tok: cutlass.Int32):
    t = cutlass.Int32(0)
    tc = cutlass.Int32(0)
    if tiles_per_tok == cutlass.Int32(1):
        t = cutlass.Int32(tile_idx)
        tc = cutlass.Int32(0)
    elif tiles_per_tok == cutlass.Int32(2):
        t = cutlass.Int32(tile_idx >> cutlass.Int64(1))
        tc = cutlass.Int32(tile_idx & cutlass.Int64(1))
    elif tiles_per_tok == cutlass.Int32(4):
        t = cutlass.Int32(tile_idx >> cutlass.Int64(2))
        tc = cutlass.Int32(tile_idx & cutlass.Int64(3))
    elif tiles_per_tok == cutlass.Int32(8):
        t = cutlass.Int32(tile_idx >> cutlass.Int64(3))
        tc = cutlass.Int32(tile_idx & cutlass.Int64(7))
    else:
        t_u = cutlass.Uint32(tile_idx) // cutlass.Uint32(tiles_per_tok)
        tc = cutlass.Int32(cutlass.Uint32(tile_idx) - t_u * cutlass.Uint32(tiles_per_tok))
        t = cutlass.Int32(t_u)
    return t, tc


@cute.jit
def _combine_accum_slot(
    dn_u32: cute.Tensor,
    slot: cutlass.Int32,
    w: cutlass.Float32,
    h_u32: cutlass.Int64,
    col_u32: cutlass.Int64,
    a0: cutlass.Float32, a1: cutlass.Float32, a2: cutlass.Float32, a3: cutlass.Float32,
    a4: cutlass.Float32, a5: cutlass.Float32, a6: cutlass.Float32, a7: cutlass.Float32,
):
    if slot >= cutlass.Int32(0):
        row_off = cutlass.Int64(slot) * h_u32 + col_u32
        u0, u1, u2, u3 = _ldg_v4_u32(dn_u32.iterator + row_off)
        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(
            u0, u1, u2, u3, w, a0, a1, a2, a3, a4, a5, a6, a7,
        )
    return a0, a1, a2, a3, a4, a5, a6, a7


@cute.kernel
def _moe_combine_sm100_kernel(
    dn_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_u32: cute.Tensor,
    bias_u32: cute.Tensor,
    bias_scale: cute.Tensor,
    mBlk0: Optional[cute.Tensor],
    mMaskedM: Optional[cute.Tensor],
    se_gate: Optional[cute.Tensor],
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    se_flags: cutlass.Int32,
    pdl: cutlass.Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    lane = tidx & cutlass.Int32(31)
    num_hvec = H >> cutlass.Int32(3)   # 8 bf16 = 4 uint32 per thread (256 threads = 2048 bf16/CTA)
    h_u32 = cutlass.Int64(H >> cutlass.Int32(1))
    row_bytes = cutlass.Uint32(H << cutlass.Int32(1))
    dn_base_addr = cutlass.Uint64(dn_u32.iterator.toint())
    tiles_per_tok = (num_hvec + cutlass.Int32(255)) >> cutlass.Int32(8)
    total_tiles = cutlass.Int64(M) * cutlass.Int64(tiles_per_tok)
    tile_idx = cutlass.Int64(bidx)
    stride = cutlass.Int64(gdim)

    # Phase 1: Warp-cooperative pre-PDL routing prefetch (runs concurrently with FC2 GEMM epilogue!)
    # All 32 lanes in a warp share the CTA-uniform token t_cur, so lanes 0..7 prefetch s0..s7 & w0..w7
    # into 2 warp-distributed registers (my_s, my_w) + 1 ballot mask (vmask), keeping REG <= 64!
    my_s = cutlass.Int32(0)
    my_w = cutlass.Float32(0.0)
    vmask = cutlass.Uint32(0)
    t_cur = cutlass.Int32(0)
    tc_cur = cutlass.Int32(0)
    if tile_idx < total_tiles:
        t_cur, tc_cur = _decode_combine_tile(tile_idx, tiles_per_tok)
        if topk == cutlass.Int32(8):
            my_rs = cutlass.Int32(-1)
            if lane < cutlass.Int32(8):
                pb_pre = (cutlass.Int64(t_cur) << cutlass.Int64(3)) + cutlass.Int64(lane)
                my_rs = _ldg_nc_i32(slot_of_flat.iterator + pb_pre)
                my_w = _ldg_nc_f32(topk_w.iterator + pb_pre)
            vmask = _ballot_ge0_8(my_rs)
            my_s = _max_zero_i32(my_rs)

    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    num_se = cutlass.Int32(0)
    has_se_gate = cutlass.Int32(0)
    se_n_live = cutlass.Int32(0)
    se_b0 = cutlass.Int32(0)
    se_nb = cutlass.Int32(0)
    if cutlass.const_expr(enable_se):
        se_expert0 = se_flags & cutlass.Int32(0x3FF)
        num_se = (se_flags >> cutlass.Int32(10)) & cutlass.Int32(0x3FF)
        has_se_gate = (se_flags >> cutlass.Int32(20)) & cutlass.Int32(1)
        if num_se > cutlass.Int32(0):
            se_n_live = _ldg_nc_i32(mMaskedM.iterator + cutlass.Int64(se_expert0))
            se_b0 = _ldg_nc_i32(mBlk0.iterator + cutlass.Int64(se_expert0))
            se_nb = (se_n_live + cutlass.Int32(127)) >> cutlass.Int32(7)

    first_iter = cutlass.Int32(1)
    while tile_idx < total_tiles:
        if first_iter == cutlass.Int32(0):
            t_cur, tc_cur = _decode_combine_tile(tile_idx, tiles_per_tok)
            if topk == cutlass.Int32(8):
                my_rs = cutlass.Int32(-1)
                my_w = cutlass.Float32(0.0)
                if lane < cutlass.Int32(8):
                    pb = (cutlass.Int64(t_cur) << cutlass.Int64(3)) + cutlass.Int64(lane)
                    my_rs = _ldg_nc_i32(slot_of_flat.iterator + pb)
                    my_w = _ldg_nc_f32(topk_w.iterator + pb)
                vmask = _ballot_ge0_8(my_rs)
                my_s = _max_zero_i32(my_rs)

        hv = (tc_cur << cutlass.Int32(8)) + tidx
        col_u32 = cutlass.Int64(hv) << cutlass.Int64(2)

        if topk == cutlass.Int32(8):
            a0 = cutlass.Float32(0.0)
            a1 = cutlass.Float32(0.0)
            a2 = cutlass.Float32(0.0)
            a3 = cutlass.Float32(0.0)
            a4 = cutlass.Float32(0.0)
            a5 = cutlass.Float32(0.0)
            a6 = cutlass.Float32(0.0)
            a7 = cutlass.Float32(0.0)

            if vmask != cutlass.Uint32(0):
                # Phase 2A + 3A: Issue 4 back-to-back non-clobbering LDG.NC.128 loads (slots 0..3)
                # keeping REG <= 56 (5 CTAs/SM = 40 warps/SM), then reduce slots 0..3
                hv_clamped = hv if hv < num_hvec else (num_hvec - cutlass.Int32(1))
                col_bytes = cutlass.Uint32(hv_clamped << cutlass.Int32(4))
                zmask = cutlass.Uint32(H & cutlass.Int32(7))
                if (vmask & cutlass.Uint32(0x0F)) != cutlass.Uint32(0):
                    (
                        u00, u01, u02, u03,
                        u10, u11, u12, u13,
                        u20, u21, u22, u23,
                        u30, u31, u32, u33,
                    ) = _ldg4_v4_u32_rows(dn_base_addr, col_bytes, my_s, row_bytes, zmask, 0)
                    w0 = _shfl_idx_f32(my_w, cutlass.Int32(0))
                    if (vmask & cutlass.Uint32(1)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u00, u01, u02, u03, w0, a0, a1, a2, a3, a4, a5, a6, a7)
                    w1 = _shfl_idx_f32(my_w, cutlass.Int32(1))
                    if (vmask & cutlass.Uint32(2)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u10, u11, u12, u13, w1, a0, a1, a2, a3, a4, a5, a6, a7)
                    w2 = _shfl_idx_f32(my_w, cutlass.Int32(2))
                    if (vmask & cutlass.Uint32(4)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u20, u21, u22, u23, w2, a0, a1, a2, a3, a4, a5, a6, a7)
                    w3 = _shfl_idx_f32(my_w, cutlass.Int32(3))
                    if (vmask & cutlass.Uint32(8)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u30, u31, u32, u33, w3, a0, a1, a2, a3, a4, a5, a6, a7)

                # Phase 2B + 3B: Issue 4 back-to-back non-clobbering LDG.NC.128 loads (slots 4..7)
                if (vmask & cutlass.Uint32(0xF0)) != cutlass.Uint32(0):
                    (
                        u40, u41, u42, u43,
                        u50, u51, u52, u53,
                        u60, u61, u62, u63,
                        u70, u71, u72, u73,
                    ) = _ldg4_v4_u32_rows(dn_base_addr, col_bytes, my_s, row_bytes, zmask, 4)
                    w4 = _shfl_idx_f32(my_w, cutlass.Int32(4))
                    if (vmask & cutlass.Uint32(16)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u40, u41, u42, u43, w4, a0, a1, a2, a3, a4, a5, a6, a7)
                    w5 = _shfl_idx_f32(my_w, cutlass.Int32(5))
                    if (vmask & cutlass.Uint32(32)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u50, u51, u52, u53, w5, a0, a1, a2, a3, a4, a5, a6, a7)
                    w6 = _shfl_idx_f32(my_w, cutlass.Int32(6))
                    if (vmask & cutlass.Uint32(64)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u60, u61, u62, u63, w6, a0, a1, a2, a3, a4, a5, a6, a7)
                    w7 = _shfl_idx_f32(my_w, cutlass.Int32(7))
                    if (vmask & cutlass.Uint32(128)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u70, u71, u72, u73, w7, a0, a1, a2, a3, a4, a5, a6, a7)

            if hv < num_hvec:
                if cutlass.const_expr(enable_se):
                    if num_se > cutlass.Int32(0) and t_cur < se_n_live:
                        sg = cutlass.Float32(1.0)
                        if has_se_gate != cutlass.Int32(0):
                            sg = _ldg_nc_f32(se_gate.iterator + cutlass.Int64(t_cur))
                        if num_se == cutlass.Int32(1):
                            se_row0 = (se_b0 << cutlass.Int32(7)) + t_cur
                            a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(
                                dn_u32, se_row0, sg, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7,
                            )
                        else:
                            s_idx = cutlass.Int32(0)
                            while s_idx < num_se:
                                se_row = ((se_b0 + s_idx * se_nb) << cutlass.Int32(7)) + t_cur
                                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(
                                    dn_u32, se_row, sg, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7,
                                )
                                s_idx = s_idx + cutlass.Int32(1)
                if has_bias != cutlass.Int32(0):
                    bs = cutlass.Float32(1.0)
                    if has_bias_scale != cutlass.Int32(0):
                        bs = bias_scale[t_cur]
                    b_off = cutlass.Int64(t_cur) * h_u32 + col_u32
                    bu0, bu1, bu2, bu3 = _ldg_v4_u32(bias_u32.iterator + b_off)
                    a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(
                        bu0, bu1, bu2, bu3, bs, a0, a1, a2, a3, a4, a5, a6, a7,
                    )
                p0 = f32x2_to_bf16x2(a0, a1)
                p1 = f32x2_to_bf16x2(a2, a3)
                p2 = f32x2_to_bf16x2(a4, a5)
                p3 = f32x2_to_bf16x2(a6, a7)
                out_off = cutlass.Int64(t_cur) * h_u32 + col_u32
                _stg_v4_u32(out_u32.iterator + out_off, p0, p1, p2, p3)
        else:
            if hv < num_hvec:
                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)
                a2 = cutlass.Float32(0.0)
                a3 = cutlass.Float32(0.0)
                a4 = cutlass.Float32(0.0)
                a5 = cutlass.Float32(0.0)
                a6 = cutlass.Float32(0.0)
                a7 = cutlass.Float32(0.0)
                pair_base = cutlass.Int64(t_cur) * cutlass.Int64(topk)
                j = cutlass.Int32(0)
                while j < topk:
                    slot = slot_of_flat[pair_base + cutlass.Int64(j)]
                    w = topk_w[pair_base + cutlass.Int64(j)]
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(
                        dn_u32, slot, w, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7,
                    )
                    j = j + cutlass.Int32(1)
                if cutlass.const_expr(enable_se):
                    if num_se > cutlass.Int32(0) and t_cur < se_n_live:
                        sg = cutlass.Float32(1.0)
                        if has_se_gate != cutlass.Int32(0):
                            sg = _ldg_nc_f32(se_gate.iterator + cutlass.Int64(t_cur))
                        s_idx = cutlass.Int32(0)
                        while s_idx < num_se:
                            se_row = ((se_b0 + s_idx * se_nb) << cutlass.Int32(7)) + t_cur
                            a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(
                                dn_u32, se_row, sg, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7,
                            )
                            s_idx = s_idx + cutlass.Int32(1)
                if has_bias != cutlass.Int32(0):
                    bs = cutlass.Float32(1.0)
                    if has_bias_scale != cutlass.Int32(0):
                        bs = bias_scale[t_cur]
                    b_off = cutlass.Int64(t_cur) * h_u32 + col_u32
                    bu0, bu1, bu2, bu3 = _ldg_v4_u32(bias_u32.iterator + b_off)
                    a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(
                        bu0, bu1, bu2, bu3, bs, a0, a1, a2, a3, a4, a5, a6, a7,
                    )
                p0 = f32x2_to_bf16x2(a0, a1)
                p1 = f32x2_to_bf16x2(a2, a3)
                p2 = f32x2_to_bf16x2(a4, a5)
                p3 = f32x2_to_bf16x2(a6, a7)
                out_off = cutlass.Int64(t_cur) * h_u32 + col_u32
                _stg_v4_u32(out_u32.iterator + out_off, p0, p1, p2, p3)

        first_iter = cutlass.Int32(0)
        tile_idx = tile_idx + stride


@cute.jit
def moe_combine_sm100(
    dn_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_u32: cute.Tensor,
    bias_u32: cute.Tensor,
    bias_scale: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_combine_sm100_kernel(
            dn_u32, slot_of_flat, topk_w, out_u32, bias_u32, bias_scale,
            None, None, None,
            M, topk, H, has_bias, has_bias_scale, cutlass.Int32(0), pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SM100_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_combine_sm100_kernel(
            dn_u32, slot_of_flat, topk_w, out_u32, bias_u32, bias_scale,
            None, None, None,
            M, topk, H, has_bias, has_bias_scale, cutlass.Int32(0), pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SM100_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def moe_combine_se_sm100(
    dn_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_u32: cute.Tensor,
    bias_u32: cute.Tensor,
    bias_scale: cute.Tensor,
    mBlk0: cute.Tensor,
    mMaskedM: cute.Tensor,
    se_gate: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    se_flags: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_combine_sm100_kernel(
            dn_u32, slot_of_flat, topk_w, out_u32, bias_u32, bias_scale,
            mBlk0, mMaskedM, se_gate,
            M, topk, H, has_bias, has_bias_scale, se_flags, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SM100_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_combine_sm100_kernel(
            dn_u32, slot_of_flat, topk_w, out_u32, bias_u32, bias_scale,
            mBlk0, mMaskedM, se_gate,
            M, topk, H, has_bias, has_bias_scale, se_flags, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SM100_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 5. SM100 Token-Tile List Builder (for compact slot calls with slot_tiles=None)
# =============================================================================
@cute.kernel
def _moe_build_slot_tiles_sm100_kernel(
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_tiles: cute.Tensor,
    num_groups: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    idx = tidx
    while idx < tiles_cap:
        slot_tiles[idx] = cutlass.Int32(-1)
        idx = idx + cutlass.Int32(128)
    cute.arch.barrier()

    if tidx == cutlass.Int32(0):
        t = cutlass.Int32(0)
        g = cutlass.Int32(0)
        while g < num_groups:
            cnt = masked_m[g]
            if cnt > cutlass.Int32(0):
                b0 = blk0[g]
                nt = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
                k = cutlass.Int32(0)
                while k < nt:
                    rem = cnt - (k << cutlass.Int32(6))
                    rows = cutlass.Int32(64) if rem > cutlass.Int32(64) else rem
                    ent = ((b0 << cutlass.Int32(1)) + k) | (g << cutlass.Int32(14)) | ((rows - cutlass.Int32(1)) << cutlass.Int32(24))
                    if t < tiles_cap:
                        slot_tiles[t] = ent
                    t = t + cutlass.Int32(1)
                    k = k + cutlass.Int32(1)
            g = g + cutlass.Int32(1)
        slot_tiles[tiles_cap] = tiles_cap if t > tiles_cap else t


@cute.jit
def moe_build_slot_tiles_sm100(
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_tiles: cute.Tensor,
    num_groups: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_build_slot_tiles_sm100_kernel(
            masked_m, blk0, slot_tiles, num_groups, tiles_cap, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_build_slot_tiles_sm100_kernel(
            masked_m, blk0, slot_tiles, num_groups, tiles_cap, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 6. Fused SM100 Router Top-K + Compact Routing (1-CTA & 8-CTA DSMEM Cluster)
#    Eliminates 1 launch + topk_ids HBM roundtrip for E <= 256, E_local <= 256.
#    Supports routed-only (num_se=0) & S7 fused SE (num_se>0), bf16/fp16/fp32,
#    expert_map, shared_gate, padded-token skip (n_valid), and PDL pre-wait.
# =============================================================================
_FUSED_TOPK_THREADS = 256
_FUSED_TOPK_WARPS = 8
_FUSED_CTA_PAIR_CAP = 4096
_FUSED_C8_PAIR_CAP = 2048


@cute.jit
def _u16_to_sort_key(raw_u16: cutlass.Uint32, idx: cutlass.Int32, nan_thresh: cutlass.Uint32, neg_inf_u16: cutlass.Uint32) -> cutlass.Uint32:
    """Biject non-NaN, > -inf BF16/FP16 u16 + expert idx [0..255] into a monotonic u32 max key.

    Higher float value -> higher key; exact ties (including -0.0 vs +0.0) -> lower idx wins.
    NaN and -inf map to 0 (never beat any finite/+inf value).
    """
    abs_u = raw_u16 & cutlass.Uint32(0x7FFF)
    key = cutlass.Uint32(0)
    if abs_u <= nan_thresh and raw_u16 != neg_inf_u16:
        u = cutlass.Uint32(0) if raw_u16 == cutlass.Uint32(0x8000) else raw_u16
        s = (u ^ cutlass.Uint32(0x8000)) if (u & cutlass.Uint32(0x8000)) == cutlass.Uint32(0) else ((~u) & cutlass.Uint32(0xFFFF))
        key = (s << cutlass.Uint32(16)) | cutlass.Uint32(cutlass.Int32(255) - idx)
    return key


@cute.jit
def _u32_max(a: cutlass.Uint32, b: cutlass.Uint32) -> cutlass.Uint32:
    return a if a > b else b


@cute.jit
def _fused_warp_topk_e256(
    logits: cute.Tensor,
    expert_map: cute.Tensor,
    shared_gate: cute.Tensor,
    g_base: cutlass.Uint64,
    ld_elems: cutlass.Int64,
    tok: cutlass.Int32,
    lane: cutlass.Int32,
    E: cutlass.Int32,
    num_groups: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    is_f32: cutlass.Constexpr[bool],
):
    """Warp-resident top-k selection for 1 token (E <= 256), bit-faithful to moe_topk_from_logits.

    For BF16/FP16 (is_f32=False), packs (sortable_u16 << 16) | (255 - idx) into a single u32 key:
      - Halves warp-butterfly SHFL instructions (5 vs 10 per top-k iteration)
      - Eliminates tie-break branches via u32 max (VIMNMX)
      - Uses exact-bijection 31-lane LDG.128 + lane-31 boundary load even for odd ld_elems (e.g. E+1=257)
      - Uses 4-step SHFL.BFLY tree reduction for softmax denominator
    """
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))

    if has_shared_gate != cutlass.Int32(0):
        if lane == cutlass.Int32(0):
            lg = cutlass.Float32(0.0)
            if cutlass.const_expr(is_f32):
                lg = logits[tok, E]
            else:
                raw_g = logits[tok, E]
                if is_fp16 != cutlass.Int32(0):
                    lg = _f16_u16_to_f32(raw_g)
                else:
                    lg = u32_as_float(cutlass.Uint32(raw_g) << cutlass.Uint32(16))
            shared_gate[tok] = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) + _exp_f32(-lg))

    my_bv = neg_inf
    my_be = cutlass.Int32(0x7FFFFFFF)
    full_denom = cutlass.Float32(0.0)

    if cutlass.const_expr(is_f32):
        v0 = neg_inf
        v1 = neg_inf
        v2 = neg_inf
        v3 = neg_inf
        v4 = neg_inf
        v5 = neg_inf
        v6 = neg_inf
        v7 = neg_inf
        base_e = lane
        step_e = cutlass.Int32(32)
        row_addr = g_base + cutlass.Uint64((cutlass.Int64(tok) * ld_elems) << cutlass.Int64(2))
        if E == cutlass.Int32(256) and (row_addr & cutlass.Uint64(15)) == cutlass.Uint64(0):
            base_e = lane << cutlass.Int32(3)
            step_e = cutlass.Int32(1)
            a_lane = row_addr + cutlass.Uint64(lane << cutlass.Int32(5))
            u0, u1, u2, u3 = _ldg_v4_u32_addr(a_lane)
            u4, u5, u6, u7 = _ldg_v4_u32_addr(a_lane + cutlass.Uint64(16))
            v0 = u32_as_float(u0)
            v1 = u32_as_float(u1)
            v2 = u32_as_float(u2)
            v3 = u32_as_float(u3)
            v4 = u32_as_float(u4)
            v5 = u32_as_float(u5)
            v6 = u32_as_float(u6)
            v7 = u32_as_float(u7)
        elif E == cutlass.Int32(128) and (row_addr & cutlass.Uint64(15)) == cutlass.Uint64(0):
            base_e = lane << cutlass.Int32(2)
            step_e = cutlass.Int32(1)
            a_lane = row_addr + cutlass.Uint64(lane << cutlass.Int32(4))
            u0, u1, u2, u3 = _ldg_v4_u32_addr(a_lane)
            v0 = u32_as_float(u0)
            v1 = u32_as_float(u1)
            v2 = u32_as_float(u2)
            v3 = u32_as_float(u3)
        else:
            if lane < E:
                v0 = logits[tok, lane]
            if lane + cutlass.Int32(32) < E:
                v1 = logits[tok, lane + cutlass.Int32(32)]
            if lane + cutlass.Int32(64) < E:
                v2 = logits[tok, lane + cutlass.Int32(64)]
            if lane + cutlass.Int32(96) < E:
                v3 = logits[tok, lane + cutlass.Int32(96)]
            if E > cutlass.Int32(128):
                if lane + cutlass.Int32(128) < E:
                    v4 = logits[tok, lane + cutlass.Int32(128)]
                if lane + cutlass.Int32(160) < E:
                    v5 = logits[tok, lane + cutlass.Int32(160)]
                if lane + cutlass.Int32(192) < E:
                    v6 = logits[tok, lane + cutlass.Int32(192)]
                if lane + cutlass.Int32(224) < E:
                    v7 = logits[tok, lane + cutlass.Int32(224)]

        e0 = base_e
        e1 = e0 + step_e
        e2 = e1 + step_e
        e3 = e2 + step_e
        e4 = e3 + step_e
        e5 = e4 + step_e
        e6 = e5 + step_e
        e7 = e6 + step_e

        if renormalize == cutlass.Int32(0):
            rmax = fmax_f32(fmax_f32(v0, v1), fmax_f32(v2, v3))
            if E > cutlass.Int32(128):
                rmax = fmax_f32(rmax, fmax_f32(fmax_f32(v4, v5), fmax_f32(v6, v7)))
            rmax = reduce_max_32lanes(rmax)
            acc = cutlass.Float32(0.0)
            if e0 < E:
                acc = acc + _exp_f32(v0 - rmax)
            if e1 < E:
                acc = acc + _exp_f32(v1 - rmax)
            if e2 < E:
                acc = acc + _exp_f32(v2 - rmax)
            if e3 < E:
                acc = acc + _exp_f32(v3 - rmax)
            if E > cutlass.Int32(128):
                if e4 < E:
                    acc = acc + _exp_f32(v4 - rmax)
                if e5 < E:
                    acc = acc + _exp_f32(v5 - rmax)
                if e6 < E:
                    acc = acc + _exp_f32(v6 - rmax)
                if e7 < E:
                    acc = acc + _exp_f32(v7 - rmax)
            full_denom = _reduce_sum_32lanes(acc)

        j = cutlass.Int32(0)
        while j < topk:
            bv = neg_inf
            be = cutlass.Int32(0x7FFFFFFF)
            if v0 > bv:
                bv = v0
                be = e0
            if v1 > bv:
                bv = v1
                be = e1
            if v2 > bv:
                bv = v2
                be = e2
            if v3 > bv:
                bv = v3
                be = e3
            if E > cutlass.Int32(128):
                if v4 > bv:
                    bv = v4
                    be = e4
                if v5 > bv:
                    bv = v5
                    be = e5
                if v6 > bv:
                    bv = v6
                    be = e6
                if v7 > bv:
                    bv = v7
                    be = e7

            for s_off in cutlass.range_constexpr(5):
                d = 16 >> s_off
                ov = shfl_bfly_f32(bv, cutlass.Int32(d))
                oe = _shfl_bfly_i32(be, cutlass.Int32(d))
                if ov > bv:
                    bv = ov
                    be = oe
                else:
                    if ov == bv:
                        if oe < be:
                            be = oe

            if be == e0:
                v0 = neg_inf
            if be == e1:
                v1 = neg_inf
            if be == e2:
                v2 = neg_inf
            if be == e3:
                v3 = neg_inf
            if E > cutlass.Int32(128):
                if be == e4:
                    v4 = neg_inf
                if be == e5:
                    v5 = neg_inf
                if be == e6:
                    v6 = neg_inf
                if be == e7:
                    v7 = neg_inf

            if lane == j:
                my_bv = bv
                my_be = be
            j = j + cutlass.Int32(1)
    else:
        # Packed u32 sortable key path for BF16 & FP16
        nan_thresh = cutlass.Uint32(0x7C00) if is_fp16 != cutlass.Int32(0) else cutlass.Uint32(0x7F80)
        neg_inf_u16 = nan_thresh | cutlass.Uint32(0x8000)

        k0 = cutlass.Uint32(0)
        k1 = cutlass.Uint32(0)
        k2 = cutlass.Uint32(0)
        k3 = cutlass.Uint32(0)
        k4 = cutlass.Uint32(0)
        k5 = cutlass.Uint32(0)
        k6 = cutlass.Uint32(0)
        k7 = cutlass.Uint32(0)

        row_addr = g_base + cutlass.Uint64((cutlass.Int64(tok) * ld_elems) << cutlass.Int64(1))
        if E == cutlass.Int32(256) and (row_addr & cutlass.Uint64(15)) == cutlass.Uint64(0):
            be0 = lane << cutlass.Int32(3)
            w0, w1, w2, w3 = _ldg_v4_u32_addr(row_addr + cutlass.Uint64(lane << cutlass.Int32(4)))
            k0 = _u16_to_sort_key(w0 & cutlass.Uint32(0xFFFF), be0, nan_thresh, neg_inf_u16)
            k1 = _u16_to_sort_key(w0 >> cutlass.Uint32(16), be0 + cutlass.Int32(1), nan_thresh, neg_inf_u16)
            k2 = _u16_to_sort_key(w1 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(2), nan_thresh, neg_inf_u16)
            k3 = _u16_to_sort_key(w1 >> cutlass.Uint32(16), be0 + cutlass.Int32(3), nan_thresh, neg_inf_u16)
            k4 = _u16_to_sort_key(w2 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(4), nan_thresh, neg_inf_u16)
            k5 = _u16_to_sort_key(w2 >> cutlass.Uint32(16), be0 + cutlass.Int32(5), nan_thresh, neg_inf_u16)
            k6 = _u16_to_sort_key(w3 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(6), nan_thresh, neg_inf_u16)
            k7 = _u16_to_sort_key(w3 >> cutlass.Uint32(16), be0 + cutlass.Int32(7), nan_thresh, neg_inf_u16)
        elif E == cutlass.Int32(256) and (row_addr & cutlass.Uint64(1)) == cutlass.Uint64(0):
            # Exact-bijection 31-lane aligned LDG.128 + lane-31 8-elem boundary load (handles ld_elems=257!)
            byte_off = cutlass.Int32(row_addr & cutlass.Uint64(15))
            head_bytes = cutlass.Int32(16) - byte_off
            head_elems = head_bytes >> cutlass.Int32(1)
            if lane < cutlass.Int32(31):
                be0 = head_elems + (lane << cutlass.Int32(3))
                aligned_addr = row_addr + cutlass.Uint64(head_bytes) + cutlass.Uint64(lane << cutlass.Int32(4))
                w0, w1, w2, w3 = _ldg_v4_u32_addr(aligned_addr)
                k0 = _u16_to_sort_key(w0 & cutlass.Uint32(0xFFFF), be0, nan_thresh, neg_inf_u16)
                k1 = _u16_to_sort_key(w0 >> cutlass.Uint32(16), be0 + cutlass.Int32(1), nan_thresh, neg_inf_u16)
                k2 = _u16_to_sort_key(w1 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(2), nan_thresh, neg_inf_u16)
                k3 = _u16_to_sort_key(w1 >> cutlass.Uint32(16), be0 + cutlass.Int32(3), nan_thresh, neg_inf_u16)
                k4 = _u16_to_sort_key(w2 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(4), nan_thresh, neg_inf_u16)
                k5 = _u16_to_sort_key(w2 >> cutlass.Uint32(16), be0 + cutlass.Int32(5), nan_thresh, neg_inf_u16)
                k6 = _u16_to_sort_key(w3 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(6), nan_thresh, neg_inf_u16)
                k7 = _u16_to_sort_key(w3 >> cutlass.Uint32(16), be0 + cutlass.Int32(7), nan_thresh, neg_inf_u16)
            else:
                idx0 = cutlass.Int32(0) if cutlass.Int32(0) < head_elems else cutlass.Int32(248)
                idx1 = cutlass.Int32(1) if cutlass.Int32(1) < head_elems else cutlass.Int32(249)
                idx2 = cutlass.Int32(2) if cutlass.Int32(2) < head_elems else cutlass.Int32(250)
                idx3 = cutlass.Int32(3) if cutlass.Int32(3) < head_elems else cutlass.Int32(251)
                idx4 = cutlass.Int32(4) if cutlass.Int32(4) < head_elems else cutlass.Int32(252)
                idx5 = cutlass.Int32(5) if cutlass.Int32(5) < head_elems else cutlass.Int32(253)
                idx6 = cutlass.Int32(6) if cutlass.Int32(6) < head_elems else cutlass.Int32(254)
                idx7 = cutlass.Int32(7) if cutlass.Int32(7) < head_elems else cutlass.Int32(255)
                k0 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx0]), idx0, nan_thresh, neg_inf_u16)
                k1 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx1]), idx1, nan_thresh, neg_inf_u16)
                k2 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx2]), idx2, nan_thresh, neg_inf_u16)
                k3 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx3]), idx3, nan_thresh, neg_inf_u16)
                k4 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx4]), idx4, nan_thresh, neg_inf_u16)
                k5 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx5]), idx5, nan_thresh, neg_inf_u16)
                k6 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx6]), idx6, nan_thresh, neg_inf_u16)
                k7 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx7]), idx7, nan_thresh, neg_inf_u16)
        elif E == cutlass.Int32(128) and (row_addr & cutlass.Uint64(7)) == cutlass.Uint64(0):
            be0 = lane << cutlass.Int32(2)
            w0, w1 = _ldg_v2_u32_addr(row_addr + cutlass.Uint64(lane << cutlass.Int32(3)))
            k0 = _u16_to_sort_key(w0 & cutlass.Uint32(0xFFFF), be0, nan_thresh, neg_inf_u16)
            k1 = _u16_to_sort_key(w0 >> cutlass.Uint32(16), be0 + cutlass.Int32(1), nan_thresh, neg_inf_u16)
            k2 = _u16_to_sort_key(w1 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(2), nan_thresh, neg_inf_u16)
            k3 = _u16_to_sort_key(w1 >> cutlass.Uint32(16), be0 + cutlass.Int32(3), nan_thresh, neg_inf_u16)
        else:
            if lane < E:
                k0 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane]), lane, nan_thresh, neg_inf_u16)
            if lane + cutlass.Int32(32) < E:
                k1 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(32)]), lane + cutlass.Int32(32), nan_thresh, neg_inf_u16)
            if lane + cutlass.Int32(64) < E:
                k2 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(64)]), lane + cutlass.Int32(64), nan_thresh, neg_inf_u16)
            if lane + cutlass.Int32(96) < E:
                k3 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(96)]), lane + cutlass.Int32(96), nan_thresh, neg_inf_u16)
            if E > cutlass.Int32(128):
                if lane + cutlass.Int32(128) < E:
                    k4 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(128)]), lane + cutlass.Int32(128), nan_thresh, neg_inf_u16)
                if lane + cutlass.Int32(160) < E:
                    k5 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(160)]), lane + cutlass.Int32(160), nan_thresh, neg_inf_u16)
                if lane + cutlass.Int32(192) < E:
                    k6 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(192)]), lane + cutlass.Int32(192), nan_thresh, neg_inf_u16)
                if lane + cutlass.Int32(224) < E:
                    k7 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(224)]), lane + cutlass.Int32(224), nan_thresh, neg_inf_u16)

        if renormalize == cutlass.Int32(0):
            # Cold path: compute full softmax denominator over all E logits
            km = _u32_max(_u32_max(k0, k1), _u32_max(k2, k3))
            if E > cutlass.Int32(128):
                km = _u32_max(km, _u32_max(_u32_max(k4, k5), _u32_max(k6, k7)))
            for s_off in cutlass.range_constexpr(5):
                d = 16 >> s_off
                ok = cutlass.Uint32(_shfl_bfly_i32(cutlass.Int32(km), cutlass.Int32(d)))
                km = _u32_max(km, ok)
            rmax = neg_inf
            if km != cutlass.Uint32(0):
                sm = km >> cutlass.Uint32(16)
                rm_u16 = (sm ^ cutlass.Uint32(0x8000)) if (sm & cutlass.Uint32(0x8000)) != cutlass.Uint32(0) else ((~sm) & cutlass.Uint32(0xFFFF))
                if is_fp16 != cutlass.Int32(0):
                    rmax = _f16_u16_to_f32(cutlass.Uint16(rm_u16))
                else:
                    rmax = u32_as_float(rm_u16 << cutlass.Uint32(16))
            acc = cutlass.Float32(0.0)
            c_idx = lane
            while c_idx < E:
                raw_c = logits[tok, c_idx]
                vc = _f16_u16_to_f32(raw_c) if is_fp16 != cutlass.Int32(0) else u32_as_float(cutlass.Uint32(raw_c) << cutlass.Uint32(16))
                acc = acc + _exp_f32(vc - rmax)
                c_idx = c_idx + cutlass.Int32(32)
            full_denom = _reduce_sum_32lanes(acc)

        my_bk = cutlass.Uint32(0)
        j = cutlass.Int32(0)
        while j < topk:
            bk = _u32_max(_u32_max(k0, k1), _u32_max(k2, k3))
            if E > cutlass.Int32(128):
                bk = _u32_max(bk, _u32_max(_u32_max(k4, k5), _u32_max(k6, k7)))
            for s_off in cutlass.range_constexpr(5):
                d = 16 >> s_off
                ok = cutlass.Uint32(_shfl_bfly_i32(cutlass.Int32(bk), cutlass.Int32(d)))
                bk = _u32_max(bk, ok)

            if k0 == bk:
                k0 = cutlass.Uint32(0)
            if k1 == bk:
                k1 = cutlass.Uint32(0)
            if k2 == bk:
                k2 = cutlass.Uint32(0)
            if k3 == bk:
                k3 = cutlass.Uint32(0)
            if E > cutlass.Int32(128):
                if k4 == bk:
                    k4 = cutlass.Uint32(0)
                if k5 == bk:
                    k5 = cutlass.Uint32(0)
                if k6 == bk:
                    k6 = cutlass.Uint32(0)
                if k7 == bk:
                    k7 = cutlass.Uint32(0)

            if lane == j:
                my_bk = bk
            j = j + cutlass.Int32(1)

        if lane < topk and my_bk != cutlass.Uint32(0):
            my_be = cutlass.Int32(255) - cutlass.Int32(my_bk & cutlass.Uint32(0xFF))
            sb = my_bk >> cutlass.Uint32(16)
            raw_win = (sb ^ cutlass.Uint32(0x8000)) if (sb & cutlass.Uint32(0x8000)) != cutlass.Uint32(0) else ((~sb) & cutlass.Uint32(0xFFFF))
            if is_fp16 != cutlass.Int32(0):
                my_bv = _f16_u16_to_f32(cutlass.Uint16(raw_win))
            else:
                my_bv = u32_as_float(raw_win << cutlass.Uint32(16))

    shift = _shfl_idx_f32(my_bv, cutlass.Int32(0))
    my_ex = cutlass.Float32(0.0)
    if lane < topk:
        my_ex = _exp_f32(my_bv - shift)

    denom = full_denom
    if renormalize != cutlass.Int32(0):
        # 4-step parallel SHFL.BFLY tree sum over lanes 0..15 (topk <= 16; lanes >= topk hold 0.0)
        denom = my_ex
        denom = denom + shfl_bfly_f32(denom, cutlass.Int32(1))
        denom = denom + shfl_bfly_f32(denom, cutlass.Int32(2))
        denom = denom + shfl_bfly_f32(denom, cutlass.Int32(4))
        denom = denom + shfl_bfly_f32(denom, cutlass.Int32(8))
    inv = div_rn_f32(cutlass.Float32(1.0), denom)
    my_w = mul_rn_f32(my_ex, inv)

    mapped_e = my_be
    if lane < topk and has_expert_map != cutlass.Int32(0) and my_be < E:
        mapped_e = expert_map[my_be]
    local_e = mapped_e if (lane < topk and mapped_e >= cutlass.Int32(0) and mapped_e < num_groups) else cutlass.Int32(-1)
    return local_e, mapped_e, my_w

@cute.jit
def _emit_fused_routing_meta_256(
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    slot_tiles: cute.Tensor,
    tidx: cutlass.Int32,
    cnt: cutlass.Int32,
    b0: cutlass.Int32,
    a0: cutlass.Int32,
    t0: cutlass.Int32,
    nb: cutlass.Int32,
    nt_i: cutlass.Int32,
    active_total: cutlass.Int32,
    blocks_total: cutlass.Int32,
    tiles_total: cutlass.Int32,
    num_groups: cutlass.Int32,
    num_se: cutlass.Int32,
    n_se: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
    with_tiles: cutlass.Int32,
):
    """Emit SM100 compact routing metadata + optional virtual shared experts E..E+S-1."""
    G_eff = num_groups + num_se
    nb_se = ((n_se + cutlass.Int32(127)) >> cutlass.Int32(7)) if num_se > cutlass.Int32(0) else cutlass.Int32(0)
    nt_se = (
        ((n_se + cutlass.Int32(63)) >> cutlass.Int32(6))
        if (num_se > cutlass.Int32(0) and with_tiles != cutlass.Int32(0))
        else cutlass.Int32(0)
    )
    act_se = num_se if (num_se > cutlass.Int32(0) and n_se > cutlass.Int32(0)) else cutlass.Int32(0)
    active_all = active_total + act_se
    blocks_all = blocks_total + num_se * nb_se
    tiles_all = tiles_total + num_se * nt_se

    if tidx < num_groups:
        masked_m[tidx] = cnt
        blk0[tidx] = b0
        if has_slots != cutlass.Int32(0):
            slot_sched[cutlass.Int32(2) + tidx] = cutlass.Int32(0)
            if cnt > cutlass.Int32(0):
                c_clamp = cnt if cnt < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                slot_to_expert[a0] = tidx
                slot_sched[cutlass.Int32(2) + G_eff + a0] = tidx | (c_clamp << cutlass.Int32(16))
            if tidx >= active_all:
                slot_to_expert[tidx] = cutlass.Int32(-1)
                slot_sched[cutlass.Int32(2) + G_eff + tidx] = cutlass.Int32(-1)
        if with_tiles != cutlass.Int32(0) and cnt > cutlass.Int32(0):
            if nt_i == cutlass.Int32(1):
                if t0 < tiles_cap:
                    slot_tiles[t0] = (b0 << cutlass.Int32(1)) | (tidx << cutlass.Int32(14)) | ((cnt - cutlass.Int32(1)) << cutlass.Int32(24))
                if has_slots != cutlass.Int32(0):
                    slot_sched[cutlass.Int32(2) + (G_eff << cutlass.Int32(1)) + b0] = cutlass.Int32(1) << cutlass.Int32(20)
            else:
                k = cutlass.Int32(0)
                while k < nt_i:
                    ti = t0 + k
                    left = cnt - (k << cutlass.Int32(6))
                    rr = left if left < cutlass.Int32(64) else cutlass.Int32(64)
                    if ti < tiles_cap:
                        slot_tiles[ti] = (
                            ((b0 << cutlass.Int32(1)) + k)
                            | (tidx << cutlass.Int32(14))
                            | ((rr - cutlass.Int32(1)) << cutlass.Int32(24))
                        )
                    k = k + cutlass.Int32(1)
                if has_slots != cutlass.Int32(0):
                    blk_base = cutlass.Int32(2) + (G_eff << cutlass.Int32(1))
                    bl = cutlass.Int32(0)
                    while bl < nb:
                        rem_b = cnt - (bl << cutlass.Int32(7))
                        h = cutlass.Int32(2) if rem_b > cutlass.Int32(64) else cutlass.Int32(1)
                        slot_sched[blk_base + b0 + bl] = h << cutlass.Int32(20)
                        bl = bl + cutlass.Int32(1)

    if num_se > cutlass.Int32(0):
        s = tidx
        while s < num_se:
            g = num_groups + s
            b0_s = blocks_total + s * nb_se
            masked_m[g] = n_se
            blk0[g] = b0_s
            if has_slots != cutlass.Int32(0):
                slot_sched[cutlass.Int32(2) + g] = cutlass.Int32(0)
                if n_se > cutlass.Int32(0):
                    c_se = n_se if n_se < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                    slot_to_expert[active_total + s] = g
                    slot_sched[cutlass.Int32(2) + G_eff + active_total + s] = g | (c_se << cutlass.Int32(16))
                if g >= active_all:
                    slot_to_expert[g] = cutlass.Int32(-1)
                    slot_sched[cutlass.Int32(2) + G_eff + g] = cutlass.Int32(-1)
            s = s + cutlass.Int32(_FUSED_TOPK_THREADS)
        if with_tiles != cutlass.Int32(0) and n_se > cutlass.Int32(0):
            se_tiles_total = num_se * nt_se
            idx_t = tidx
            while idx_t < se_tiles_total:
                s_t = cutlass.Int32(0)
                k_t = idx_t
                if num_se != cutlass.Int32(1):
                    s_t = idx_t // nt_se
                    k_t = idx_t - s_t * nt_se
                ti = tiles_total + idx_t
                b0_st = blocks_total + s_t * nb_se
                left_t = n_se - (k_t << cutlass.Int32(6))
                rr_t = left_t if left_t < cutlass.Int32(64) else cutlass.Int32(64)
                if ti < tiles_cap:
                    slot_tiles[ti] = (
                        ((b0_st << cutlass.Int32(1)) + k_t)
                        | ((num_groups + s_t) << cutlass.Int32(14))
                        | ((rr_t - cutlass.Int32(1)) << cutlass.Int32(24))
                    )
                idx_t = idx_t + cutlass.Int32(_FUSED_TOPK_THREADS)
            if has_slots != cutlass.Int32(0):
                blk_base_se = cutlass.Int32(2) + (G_eff << cutlass.Int32(1))
                se_blks_total = num_se * nb_se
                idx_b = tidx
                while idx_b < se_blks_total:
                    s_b = cutlass.Int32(0)
                    bl_b = idx_b
                    if num_se != cutlass.Int32(1):
                        s_b = idx_b // nb_se
                        bl_b = idx_b - s_b * nb_se
                    b0_sb = blocks_total + s_b * nb_se
                    rem_bs = n_se - (bl_b << cutlass.Int32(7))
                    h_s = cutlass.Int32(2) if rem_bs > cutlass.Int32(64) else cutlass.Int32(1)
                    slot_sched[blk_base_se + b0_sb + bl_b] = h_s << cutlass.Int32(20)
                    idx_b = idx_b + cutlass.Int32(_FUSED_TOPK_THREADS)

    if with_tiles != cutlass.Int32(0):
        tf = tiles_all + tidx
        while tf < tiles_cap:
            slot_tiles[tf] = cutlass.Int32(-1)
            tf = tf + cutlass.Int32(_FUSED_TOPK_THREADS)
        if tidx == cutlass.Int32(0):
            tt = tiles_cap if tiles_all > tiles_cap else tiles_all
            slot_tiles[tiles_cap] = tt

    if tidx == cutlass.Int32(0):
        blk0[G_eff] = blocks_all
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)


def _make_topk_routing_cta_sm100(is_f32: bool):
    @cute.kernel
    def _kernel(
        logits: cute.Tensor,
        n_valid: cute.Tensor,
        expert_map: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        shared_gate: cute.Tensor,
        masked_m: cute.Tensor,
        blk0: cute.Tensor,
        slot_of_flat: cute.Tensor,
        slot_to_expert: cute.Tensor,
        slot_sched: cute.Tensor,
        slot_tiles: cute.Tensor,
        M: cutlass.Int32,
        E: cutlass.Int32,
        num_groups: cutlass.Int32,
        topk: cutlass.Int32,
        tiles_cap: cutlass.Int32,
        renormalize: cutlass.Int32,
        is_fp16: cutlass.Int32,
        has_n_valid: cutlass.Int32,
        has_expert_map: cutlass.Int32,
        has_shared_gate: cutlass.Int32,
        has_slots: cutlass.Int32,
        with_tiles: cutlass.Int32,
        write_topk_ids: cutlass.Int32,
        num_se: cutlass.Int32,
        pdl: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
        s_bits = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((8,)), byte_alignment=16)
        s_gt64 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=16)
        s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
        s_w0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_w1 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_w2 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_pair = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_FUSED_CTA_PAIR_CAP,)), byte_alignment=16)

        # Pre-PDL SMEM zeroing (overlaps prior router GEMM tail!)
        if tidx < num_groups:
            s_cnt[tidx] = cutlass.Int32(0)
        if tidx < cutlass.Int32(8):
            s_bits[tidx] = cutlass.Uint32(0)
        if tidx == cutlass.Int32(0):
            s_gt64[0] = cutlass.Int32(0)

        pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))
        cute.arch.barrier()

        lane = tidx & cutlass.Int32(31)
        warp = tidx >> cutlass.Int32(5)

        n_live_tok = M
        if has_n_valid != cutlass.Int32(0):
            nv = n_valid[0]
            if nv < cutlass.Int32(0):
                nv = cutlass.Int32(0)
            if nv < n_live_tok:
                n_live_tok = nv
        num_pairs = M * topk
        active_pairs = n_live_tok * topk
        n_se = n_live_tok if num_se > cutlass.Int32(0) else cutlass.Int32(0)

        g_base = cutlass.Uint64(logits.iterator.toint())
        ld_elems = cutlass.Int64(logits.stride[0])

        my_pk0 = cutlass.Int32(-1)

        tok = warp
        while tok < n_live_tok:
            local_e, mapped_e, my_w = _fused_warp_topk_e256(
                logits, expert_map, shared_gate, g_base, ld_elems,
                tok, lane, E, num_groups, topk, renormalize, is_fp16,
                has_expert_map, has_shared_gate, is_f32,
            )
            if lane < topk:
                p_idx = tok * topk + lane
                topk_w[p_idx] = my_w
                if write_topk_ids != cutlass.Int32(0):
                    topk_ids[p_idx] = mapped_e
                rk = cutlass.Int32(0)
                if local_e >= cutlass.Int32(0):
                    rk = cute.arch.atomic_add(s_cnt.iterator + local_e, cutlass.Int32(1))
                    if rk == cutlass.Int32(0):
                        cute.arch.atomic_or(
                            s_bits.iterator + (local_e >> cutlass.Int32(5)),
                            cutlass.Uint32(1) << cutlass.Uint32(local_e & cutlass.Int32(31)),
                        )
                    elif rk == cutlass.Int32(64):
                        s_gt64[0] = cutlass.Int32(1)
                if tok < cutlass.Int32(_FUSED_TOPK_WARPS):
                    my_pk0 = ((rk << cutlass.Int32(8)) | local_e) if local_e >= cutlass.Int32(0) else cutlass.Int32(-1)
                else:
                    s_idx = (tok - cutlass.Int32(_FUSED_TOPK_WARPS)) * topk + lane
                    if s_idx < cutlass.Int32(_FUSED_CTA_PAIR_CAP):
                        if local_e >= cutlass.Int32(0):
                            s_pair[s_idx] = (rk << cutlass.Int32(8)) | local_e
                        else:
                            s_pair[s_idx] = cutlass.Int32(-1)
            tok = tok + cutlass.Int32(_FUSED_TOPK_WARPS)
        cute.arch.barrier()
        if pdl != cutlass.Int32(0) and tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()

        cnt = s_cnt[tidx] if tidx < num_groups else cutlass.Int32(0)
        b0 = cutlass.Int32(0)
        a0 = cutlass.Int32(0)
        t0 = cutlass.Int32(0)
        nb = cutlass.Int32(0)
        nt_i = cutlass.Int32(0)
        blocks_total = cutlass.Int32(0)
        active_total = cutlass.Int32(0)
        tiles_total = cutlass.Int32(0)

        if s_gt64[0] == cutlass.Int32(0):
            num_words = (num_groups + cutlass.Int32(31)) >> cutlass.Int32(5)
            word = s_bits[lane] if lane < num_words else cutlass.Uint32(0)
            pc = cutlass.Int32(cute.arch.popc(word))
            incl = pc
            for sh in cutlass.range_constexpr(3):
                off = 1 << sh
                v = _shfl_up_i32(incl, cutlass.Int32(off))
                if lane >= cutlass.Int32(off):
                    incl = incl + v
            excl = incl - pc
            active_total = _shfl_idx_i32(incl, num_words - cutlass.Int32(1))
            blocks_total = active_total
            tiles_total = active_total if with_tiles != cutlass.Int32(0) else cutlass.Int32(0)

            # Register-resident scatter for tokens [0 .. min(8, n_live_tok))
            my_e0 = (my_pk0 & cutlass.Int32(0xFF)) if my_pk0 >= cutlass.Int32(0) else cutlass.Int32(-1)
            my_rk0 = (my_pk0 >> cutlass.Int32(8)) if my_pk0 >= cutlass.Int32(0) else cutlass.Int32(0)
            ew0 = (my_e0 >> cutlass.Int32(5)) if my_e0 >= cutlass.Int32(0) else cutlass.Int32(0)
            w_e0 = _shfl_idx_u32_local(word, ew0)
            ex_e0 = _shfl_idx_i32(excl, ew0)
            if warp < n_live_tok and lane < topk:
                p0 = warp * topk + lane
                if my_e0 < cutlass.Int32(0):
                    slot_of_flat[p0] = cutlass.Int32(-1)
                else:
                    bm0 = (cutlass.Uint32(1) << cutlass.Uint32(my_e0 & cutlass.Int32(31))) - cutlass.Uint32(1)
                    slot_of_flat[p0] = ((ex_e0 + cutlass.Int32(cute.arch.popc(w_e0 & bm0))) << cutlass.Int32(7)) + my_rk0

            # SMEM-cached scatter for tokens [8 .. n_live_tok)
            if n_live_tok > cutlass.Int32(_FUSED_TOPK_WARPS):
                n_extra = (n_live_tok - cutlass.Int32(_FUSED_TOPK_WARPS)) * topk
                base_p = cutlass.Int32(_FUSED_TOPK_WARPS) * topk
                n_it = (n_extra + cutlass.Int32(255)) >> cutlass.Int32(8)
                it = cutlass.Int32(0)
                while it < n_it:
                    si = (it << cutlass.Int32(8)) + tidx
                    pk = s_pair[si] if si < n_extra else cutlass.Int32(-1)
                    eh = (pk & cutlass.Int32(0xFF)) if pk >= cutlass.Int32(0) else cutlass.Int32(-1)
                    rkh = (pk >> cutlass.Int32(8)) if pk >= cutlass.Int32(0) else cutlass.Int32(0)
                    ewh = (eh >> cutlass.Int32(5)) if eh >= cutlass.Int32(0) else cutlass.Int32(0)
                    w_eh = _shfl_idx_u32_local(word, ewh)
                    ex_eh = _shfl_idx_i32(excl, ewh)
                    if si < n_extra:
                        if eh < cutlass.Int32(0):
                            slot_of_flat[base_p + si] = cutlass.Int32(-1)
                        else:
                            bmh = (cutlass.Uint32(1) << cutlass.Uint32(eh & cutlass.Int32(31))) - cutlass.Uint32(1)
                            slot_of_flat[base_p + si] = ((ex_eh + cutlass.Int32(cute.arch.popc(w_eh & bmh))) << cutlass.Int32(7)) + rkh
                    it = it + cutlass.Int32(1)

            word_g = _shfl_idx_u32_local(word, warp)
            excl_g = _shfl_idx_i32(excl, warp)
            bm_g = (cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1)
            b0 = excl_g + cutlass.Int32(cute.arch.popc(word_g & bm_g))
            nb = cutlass.Int32(1) if cnt > cutlass.Int32(0) else cutlass.Int32(0)
            nt_i = nb if with_tiles != cutlass.Int32(0) else cutlass.Int32(0)
            a0 = b0
            t0 = b0
        else:
            nb = (cnt + cutlass.Int32(127)) >> cutlass.Int32(7)
            act = cutlass.Int32(1) if cnt > cutlass.Int32(0) else cutlass.Int32(0)
            nt_i = ((cnt + cutlass.Int32(63)) >> cutlass.Int32(6)) if with_tiles != cutlass.Int32(0) else cutlass.Int32(0)
            b0, blocks_total, a0, active_total, t0, tiles_total = _block_excl_scan3_256_glue(
                nb, act, nt_i, s_w0, s_w1, s_w2, lane, warp,
            )
            if tidx < num_groups:
                s_blk0[tidx] = b0
            cute.arch.barrier()

            if warp < n_live_tok and lane < topk:
                p0 = warp * topk + lane
                if my_pk0 < cutlass.Int32(0):
                    slot_of_flat[p0] = cutlass.Int32(-1)
                else:
                    slot_of_flat[p0] = (s_blk0[my_pk0 & cutlass.Int32(0xFF)] << cutlass.Int32(7)) + (my_pk0 >> cutlass.Int32(8))

            if n_live_tok > cutlass.Int32(_FUSED_TOPK_WARPS):
                n_extra = (n_live_tok - cutlass.Int32(_FUSED_TOPK_WARPS)) * topk
                base_p = cutlass.Int32(_FUSED_TOPK_WARPS) * topk
                si = tidx
                while si < n_extra:
                    pk = s_pair[si]
                    if pk < cutlass.Int32(0):
                        slot_of_flat[base_p + si] = cutlass.Int32(-1)
                    else:
                        eh = pk & cutlass.Int32(0xFF)
                        rkh = pk >> cutlass.Int32(8)
                        slot_of_flat[base_p + si] = (s_blk0[eh] << cutlass.Int32(7)) + rkh
                    si = si + cutlass.Int32(_FUSED_TOPK_THREADS)

        # Padded tail fills (disjoint vectorized STG.128, initcheck clean!)
        if active_pairs < num_pairs:
            _fill_neg1_i32_vec_glue(slot_of_flat, active_pairs, num_pairs, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))
            _fill_zero_f32_vec_glue(topk_w, active_pairs, num_pairs, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))
            if write_topk_ids != cutlass.Int32(0):
                sid = expert_map[E] if has_expert_map != cutlass.Int32(0) else E
                ip = active_pairs + tidx
                while ip < num_pairs:
                    topk_ids[ip] = sid
                    ip = ip + cutlass.Int32(_FUSED_TOPK_THREADS)
        if has_shared_gate != cutlass.Int32(0) and n_live_tok < M:
            _fill_zero_f32_vec_glue(shared_gate, n_live_tok, M, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))

        _emit_fused_routing_meta_256(
            masked_m, blk0, slot_to_expert, slot_sched, slot_tiles,
            tidx, cnt, b0, a0, t0, nb, nt_i,
            active_total, blocks_total, tiles_total,
            num_groups, num_se, n_se, tiles_cap, has_slots, with_tiles,
        )

    return _kernel


def _make_topk_routing_cluster8_sm100(is_f32: bool):
    @cute.kernel
    def _kernel(
        logits: cute.Tensor,
        n_valid: cute.Tensor,
        expert_map: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        shared_gate: cute.Tensor,
        masked_m: cute.Tensor,
        blk0: cute.Tensor,
        slot_of_flat: cute.Tensor,
        slot_to_expert: cute.Tensor,
        slot_sched: cute.Tensor,
        slot_tiles: cute.Tensor,
        M: cutlass.Int32,
        E: cutlass.Int32,
        num_groups: cutlass.Int32,
        topk: cutlass.Int32,
        tiles_cap: cutlass.Int32,
        renormalize: cutlass.Int32,
        is_fp16: cutlass.Int32,
        has_n_valid: cutlass.Int32,
        has_expert_map: cutlass.Int32,
        has_shared_gate: cutlass.Int32,
        has_slots: cutlass.Int32,
        with_tiles: cutlass.Int32,
        write_topk_ids: cutlass.Int32,
        num_se: cutlass.Int32,
        pdl: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        rank, _, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
        s_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
        s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
        s_w0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_w1 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_w2 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_pair = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_FUSED_C8_PAIR_CAP,)), byte_alignment=16)

        # Pre-PDL SMEM zeroing
        if tidx < num_groups:
            s_cnt[tidx] = cutlass.Int32(0)

        pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))
        cute.arch.barrier()

        lane = tidx & cutlass.Int32(31)
        warp = tidx >> cutlass.Int32(5)

        n_live_tok = M
        if has_n_valid != cutlass.Int32(0):
            nv = n_valid[0]
            if nv < cutlass.Int32(0):
                nv = cutlass.Int32(0)
            if nv < n_live_tok:
                n_live_tok = nv
        num_pairs = M * topk
        active_pairs = n_live_tok * topk
        n_se = n_live_tok if num_se > cutlass.Int32(0) else cutlass.Int32(0)

        tok_chunk = (n_live_tok + cutlass.Int32(7)) >> cutlass.Int32(3)
        tok_start = rank * tok_chunk
        tok_end = tok_start + tok_chunk
        if tok_end > n_live_tok:
            tok_end = n_live_tok

        g_base = cutlass.Uint64(logits.iterator.toint())
        ld_elems = cutlass.Int64(logits.stride[0])

        tok = tok_start + warp
        while tok < tok_end:
            local_e, mapped_e, my_w = _fused_warp_topk_e256(
                logits, expert_map, shared_gate, g_base, ld_elems,
                tok, lane, E, num_groups, topk, renormalize, is_fp16,
                has_expert_map, has_shared_gate, is_f32,
            )
            if lane < topk:
                p_global = tok * topk + lane
                p_local = (tok - tok_start) * topk + lane
                topk_w[p_global] = my_w
                if write_topk_ids != cutlass.Int32(0):
                    topk_ids[p_global] = mapped_e
                if local_e >= cutlass.Int32(0):
                    rk = cute.arch.atomic_add(s_cnt.iterator + local_e, cutlass.Int32(1))
                    if p_local < cutlass.Int32(_FUSED_C8_PAIR_CAP):
                        s_pair[p_local] = (rk << cutlass.Int32(8)) | local_e
                else:
                    if p_local < cutlass.Int32(_FUSED_C8_PAIR_CAP):
                        s_pair[p_local] = cutlass.Int32(-1)
            tok = tok + cutlass.Int32(_FUSED_TOPK_WARPS)

        cute.arch.barrier()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if pdl != cutlass.Int32(0) and rank == cutlass.Int32(0) and tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()

        cnt = cutlass.Int32(0)
        my_off = cutlass.Int32(0)
        if tidx < num_groups:
            c0 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(0))
            c1 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(1))
            c2 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(2))
            c3 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(3))
            c4 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(4))
            c5 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(5))
            c6 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(6))
            c7 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(7))
            cnt = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7
            if rank > cutlass.Int32(0):
                my_off = my_off + c0
            if rank > cutlass.Int32(1):
                my_off = my_off + c1
            if rank > cutlass.Int32(2):
                my_off = my_off + c2
            if rank > cutlass.Int32(3):
                my_off = my_off + c3
            if rank > cutlass.Int32(4):
                my_off = my_off + c4
            if rank > cutlass.Int32(5):
                my_off = my_off + c5
            if rank > cutlass.Int32(6):
                my_off = my_off + c6
            s_off[tidx] = my_off
        cute.arch.cluster_arrive()

        nb = ((cnt + cutlass.Int32(127)) >> cutlass.Int32(7)) if tidx < num_groups else cutlass.Int32(0)
        if rank == cutlass.Int32(0):
            act = cutlass.Int32(1) if (tidx < num_groups and cnt > cutlass.Int32(0)) else cutlass.Int32(0)
            nt_i = ((cnt + cutlass.Int32(63)) >> cutlass.Int32(6)) if (tidx < num_groups and with_tiles != cutlass.Int32(0)) else cutlass.Int32(0)
            b0, blocks_total, a0, active_total, t0, tiles_total = _block_excl_scan3_256_glue(
                nb, act, nt_i, s_w0, s_w1, s_w2, lane, warp,
            )
            if tidx < num_groups:
                s_blk0[tidx] = b0
            _emit_fused_routing_meta_256(
                masked_m, blk0, slot_to_expert, slot_sched, slot_tiles,
                tidx, cnt, b0, a0, t0, nb, nt_i,
                active_total, blocks_total, tiles_total,
                num_groups, num_se, n_se, tiles_cap, has_slots, with_tiles,
            )
        else:
            b0, _ = _block_excl_scan1_256_glue(nb, s_w0, lane, warp)
            if tidx < num_groups:
                s_blk0[tidx] = b0
        cute.arch.barrier()

        if tok_start < tok_end:
            n_local_pairs = (tok_end - tok_start) * topk
            base_g = tok_start * topk
            pl = tidx
            while pl < n_local_pairs:
                pk = s_pair[pl]
                if pk < cutlass.Int32(0):
                    slot_of_flat[base_g + pl] = cutlass.Int32(-1)
                else:
                    eh = pk & cutlass.Int32(0xFF)
                    rkh = pk >> cutlass.Int32(8)
                    slot_of_flat[base_g + pl] = (s_blk0[eh] << cutlass.Int32(7)) + s_off[eh] + rkh
                pl = pl + cutlass.Int32(_FUSED_TOPK_THREADS)

        if active_pairs < num_pairs:
            p_cnt = num_pairs - active_pairs
            p_chunk = (p_cnt + cutlass.Int32(7)) >> cutlass.Int32(3)
            p_start = active_pairs + rank * p_chunk
            p_end = p_start + p_chunk
            if p_end > num_pairs:
                p_end = num_pairs
            _fill_neg1_i32_vec_glue(slot_of_flat, p_start, p_end, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))
            _fill_zero_f32_vec_glue(topk_w, p_start, p_end, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))
            if write_topk_ids != cutlass.Int32(0):
                sid = expert_map[E] if has_expert_map != cutlass.Int32(0) else E
                ip = p_start + tidx
                while ip < p_end:
                    topk_ids[ip] = sid
                    ip = ip + cutlass.Int32(_FUSED_TOPK_THREADS)

        if has_shared_gate != cutlass.Int32(0) and n_live_tok < M:
            g_cnt = M - n_live_tok
            g_chunk = (g_cnt + cutlass.Int32(7)) >> cutlass.Int32(3)
            g_start = n_live_tok + rank * g_chunk
            g_end = g_start + g_chunk
            if g_end > M:
                g_end = M
            _fill_zero_f32_vec_glue(shared_gate, g_start, g_end, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))

        cute.arch.cluster_wait()

    return _kernel


_moe_topk_routing_cta_u16_sm100_k = _make_topk_routing_cta_sm100(False)
_moe_topk_routing_cta_f32_sm100_k = _make_topk_routing_cta_sm100(True)
_moe_topk_routing_cluster8_u16_sm100_k = _make_topk_routing_cluster8_sm100(False)
_moe_topk_routing_cluster8_f32_sm100_k = _make_topk_routing_cluster8_sm100(True)


@cute.jit
def moe_topk_routing_compact_cta_u16_sm100(
    logits_u16: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    slot_tiles: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    num_groups: cutlass.Int32,
    topk: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    has_slots: cutlass.Int32,
    with_tiles: cutlass.Int32,
    write_topk_ids: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_routing_cta_u16_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, is_fp16,
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[1, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_routing_cta_u16_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, is_fp16,
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[1, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_routing_compact_cta_f32_sm100(
    logits_f32: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    slot_tiles: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    num_groups: cutlass.Int32,
    topk: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    renormalize: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    has_slots: cutlass.Int32,
    with_tiles: cutlass.Int32,
    write_topk_ids: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_routing_cta_f32_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, cutlass.Int32(0),
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[1, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_routing_cta_f32_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, cutlass.Int32(0),
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[1, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_routing_compact_cluster8_u16_sm100(
    logits_u16: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    slot_tiles: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    num_groups: cutlass.Int32,
    topk: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    has_slots: cutlass.Int32,
    with_tiles: cutlass.Int32,
    write_topk_ids: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_routing_cluster8_u16_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, is_fp16,
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[8, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], cluster=[8, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_routing_cluster8_u16_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, is_fp16,
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[8, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], cluster=[8, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_routing_compact_cluster8_f32_sm100(
    logits_f32: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    slot_tiles: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    num_groups: cutlass.Int32,
    topk: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    renormalize: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    has_slots: cutlass.Int32,
    with_tiles: cutlass.Int32,
    write_topk_ids: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_routing_cluster8_f32_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, cutlass.Int32(0),
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[8, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], cluster=[8, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_routing_cluster8_f32_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, cutlass.Int32(0),
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[8, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], cluster=[8, 1, 1], stream=stream, use_pdl=False)
