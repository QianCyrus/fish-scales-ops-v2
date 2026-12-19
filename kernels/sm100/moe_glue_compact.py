"""SM100 MoE glue PTX helpers and small/CTA compact routing builders."""
from typing import Optional
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from kernels.common.sync import pdl_prologue_gated
from kernels.sm100.quant import _stg_v4_u32
from kernels.sm120.moe_glue import (
    _COMPACT_CTA_THREADS,
    _COMPACT_SMALL_THREADS,
    _MAX_GROUPS,
    _block_excl_scan_1024,
    _emit_problem_shapes,
    _emit_ptr_arrays_set,
    _shfl_idx_i32,
    _shfl_idx_u32_local,
    _shfl_up_i32,
)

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
