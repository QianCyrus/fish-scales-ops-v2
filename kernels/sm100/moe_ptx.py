"""SM100 MoE PTX primitives, TMA L2 hints, and GPU-scope atomics."""
from __future__ import annotations
import cutlass.cute as cute
from cutlass import (
    Float32,
    Int32,
    Int64,
    Uint16,
    Uint32,
    Uint8,
)
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

# =============================================================================
# Low-level PTX helpers (exact 0.3.0 SwiGLU, GPU-scope atomics, L2 policies)
# =============================================================================
@dsl_user_op
def _tma_l2_evict_first(*, loc=None, ip=None) -> Int64:
    res = llvm.inline_asm(
        T.i64(),
        [Float32(1.0).ir_value(loc=loc, ip=ip)],
        "createpolicy.fractional.L2::evict_first.b64 $0, $1;",
        "=l,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(res)


@dsl_user_op
def _tma_l2_evict_last(*, loc=None, ip=None) -> Int64:
    res = llvm.inline_asm(
        T.i64(),
        [Float32(1.0).ir_value(loc=loc, ip=ip)],
        "createpolicy.fractional.L2::evict_last.b64 $0, $1;",
        "=l,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(res)


@dsl_user_op
def _tma_l2_evict_normal(*, loc=None, ip=None) -> Int64:
    res = llvm.inline_asm(
        T.i64(),
        [Float32(1.0).ir_value(loc=loc, ip=ip)],
        "createpolicy.fractional.L2::evict_normal.b64 $0, $1;",
        "=l,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(res)


@dsl_user_op
def _silu_tanh_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Exact 0.3.0 fused SwiGLU SiLU: 0.5*x * (1 + tanh.approx.f32(0.5*x)) with explicit .rn."""
    res = llvm.inline_asm(
        T.f32(),
        [Float32(x).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .f32 hx, t, one_t;\n"
        "  mul.rn.f32 hx, $1, 0f3F000000;\n"
        "  tanh.approx.f32 t, hx;\n"
        "  add.rn.f32 one_t, 0f3F800000, t;\n"
        "  mul.rn.f32 $0, hx, one_t;\n"
        "}",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _fp8_from_float(v: Float32, *, loc=None, ip=None) -> Uint8:
    """Scalar FP32 -> FP8 E4M3FN byte matching cvt.rn.satfinite.e4m3x2.f32 bit-for-bit."""
    res = llvm.inline_asm(
        T.i32(),
        [Float32(v).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b16 p;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 p, 0f00000000, $1;\n"
        "  cvt.u32.u16 $0, p;\n"
        "  and.b32 $0, $0, 255;\n"
        "}",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint8(Int32(res))


@dsl_user_op
def _redux_max_nonneg_f32(v: Float32, *, loc=None, ip=None) -> Float32:
    """Warp-wide max of non-negative float via single redux.sync.max.u32 instruction."""
    res = llvm.inline_asm(
        T.f32(),
        [Float32(v).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 bi, bo;\n"
        "  mov.b32 bi, $1;\n"
        "  redux.sync.max.u32 bo, bi, 0xffffffff;\n"
        "  mov.b32 $0, bo;\n"
        "}",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _shfl_xor_f32(v: Float32, mask: Int32, *, loc=None, ip=None) -> Float32:
    res = llvm.inline_asm(
        T.f32(),
        [Float32(v).ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        "=f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _shfl_idx_f32(v: Float32, src_lane: Int32, *, loc=None, ip=None) -> Float32:
    res = llvm.inline_asm(
        T.f32(),
        [Float32(v).ir_value(loc=loc, ip=ip), Int32(src_lane).ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _shfl_idx_i32(v: Int32, src_lane: Int32, *, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [Int32(v).ir_value(loc=loc, ip=ip), Int32(src_lane).ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _shfl_xor_i32(v: Int32, mask: Int32, *, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [Int32(v).ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _popc_ballot_ne_neg1(v: Int32, *, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [Int32(v).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .pred p;\n"
        "  .reg .u32 m;\n"
        "  setp.ne.s32 p, $1, -1;\n"
        "  vote.sync.ballot.b32 m, p, 0xffffffff;\n"
        "  popc.b32 $0, m;\n"
        "}",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _shfl_up_i32_moe(v: Int32, delta: Int32, *, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [Int32(v).ir_value(loc=loc, ip=ip), Int32(delta).ir_value(loc=loc, ip=ip)],
        "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _bf16x2_pack_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(Int32(res))


@dsl_user_op
def _bf16_u16_from_f32(v: Float32, *, loc=None, ip=None) -> Uint16:
    res = llvm.inline_asm(
        T.i16(),
        [Float32(v).ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16.f32 $0, $1;",
        "=h,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint16(res)


@dsl_user_op
def _st_global_v4_u32(ptr: cute.Pointer, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, *, loc=None, ip=None) -> None:
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [
            addr,
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Uint32(w2).ir_value(loc=loc, ip=ip),
            Uint32(w3).ir_value(loc=loc, ip=ip),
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
def _st_global_cs_v4_u32(ptr: cute.Pointer, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, *, loc=None, ip=None) -> None:
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [
            addr,
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Uint32(w2).ir_value(loc=loc, ip=ip),
            Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None) -> None:
    """PTX ISA §9.7.12: order prior generic-proxy global stores before TMA async-proxy loads."""
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.global;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_relaxed_gpu_s32(ptr: cute.Pointer, val: Int32, *, loc=None, ip=None) -> Int32:
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.i32(),
        [addr, Int32(val).ir_value(loc=loc, ip=ip)],
        "atom.relaxed.gpu.global.add.s32 $0, [$1], $2;",
        "=r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _red_add_release_gpu_u32(ptr: cute.Pointer, val: Int32, *, loc=None, ip=None) -> None:
    """Fire-and-forget GPU-scope release atomic add (no return-value stall)."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [addr, Int32(val).ir_value(loc=loc, ip=ip)],
        "red.release.gpu.global.add.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_release_gpu_s32(ptr: cute.Pointer, val: Int32, *, loc=None, ip=None) -> Int32:
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.i32(),
        [addr, Int32(val).ir_value(loc=loc, ip=ip)],
        "atom.release.gpu.global.add.s32 $0, [$1], $2;",
        "=r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _atom_add_acq_rel_gpu_s32(ptr: cute.Pointer, val: Int32, *, loc=None, ip=None) -> Int32:
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.i32(),
        [addr, Int32(val).ir_value(loc=loc, ip=ip)],
        "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
        "=r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _ld_acquire_gpu_s32(ptr: cute.Pointer, *, loc=None, ip=None) -> Int32:
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.i32(),
        [addr],
        "ld.acquire.gpu.global.s32 $0, [$1];",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _ld_relaxed_gpu_s32(ptr: cute.Pointer, *, loc=None, ip=None) -> Int32:
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.i32(),
        [addr],
        "ld.relaxed.gpu.global.s32 $0, [$1];",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _st_release_gpu_s32(ptr: cute.Pointer, val: Int32, *, loc=None, ip=None) -> None:
    addr = ptr.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [addr, Int32(val).ir_value(loc=loc, ip=ip)],
        "st.release.gpu.global.s32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _nanosleep(ns: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _fast_divmod_pos(x: Int32, d: Int32):
    """Exact (x // d, x % d) for non-negative x with zero-div fast paths for d in {8, 12, 16}."""
    q = Int32(0)
    r = Int32(0)
    if d == Int32(16):
        q = x >> Int32(4)
        r = x & Int32(15)
    elif d == Int32(8):
        q = x >> Int32(3)
        r = x & Int32(7)
    elif d == Int32(12):
        # ceil(2^33 / 12) = 0x2AAAAAAB; exact for 0 <= x < 2^28
        q = Int32((Int64(x) * Int64(0x2AAAAAAB)) >> Int64(33))
        r = x - q * Int32(12)
    else:
        q = x // d
        r = x - q * d
    return q, r


@cute.jit
def _wait_fc1_done(
    mSched: cute.Tensor,
    sched_word_idx: Int32,
    t1: Int32,
    list_mode: Int32,
    lane: Int32,
) -> None:
    """Warp-uniform GPU-acquire spin until FC1 tiles for sched_word_idx finish."""
    waiting = Int32(1)
    while waiting != Int32(0):
        done_w = Int32(0)
        if lane == Int32(0):
            if list_mode != Int32(0):
                w_val = _ld_acquire_gpu_s32(mSched.iterator + sched_word_idx)
                target = ((w_val >> Int32(20)) & Int32(3)) * t1
                if (w_val & Int32(0xFFFFF)) >= target:
                    done_w = Int32(1)
            else:
                if _ld_acquire_gpu_s32(mSched.iterator + sched_word_idx) >= t1:
                    done_w = Int32(1)
        done_w = cute.arch.make_warp_uniform(_shfl_idx_i32(done_w, Int32(0)))
        if done_w != Int32(0):
            waiting = Int32(0)
        else:
            _nanosleep(Int32(16))


@cute.jit
def _wait_deferred_draw_or_exhausted(
    mSched: cute.Tensor,
    sched_word_idx: Int32,
    t1: Int32,
    ticket_limit: Int32,
    list_mode: Int32,
    lane: Int32,
) -> None:
    """Hold Round-2 draw only while unclaimed Round-2 tiles remain AND FC1 is unready."""
    waiting = Int32(1)
    fc1_done = Int32(0)
    while waiting != Int32(0):
        stop_w = Int32(0)
        exh_w = Int32(0)
        if lane == Int32(0):
            if _ld_relaxed_gpu_s32(mSched.iterator) >= ticket_limit:
                stop_w = Int32(1)
                exh_w = Int32(1)
            elif list_mode != Int32(0):
                w_val = _ld_acquire_gpu_s32(mSched.iterator + sched_word_idx)
                target = ((w_val >> Int32(20)) & Int32(3)) * t1
                if (w_val & Int32(0xFFFFF)) >= target:
                    stop_w = Int32(1)
            else:
                if _ld_acquire_gpu_s32(mSched.iterator + sched_word_idx) >= t1:
                    stop_w = Int32(1)
        stop_w = cute.arch.make_warp_uniform(_shfl_idx_i32(stop_w, Int32(0)))
        exh_w = cute.arch.make_warp_uniform(_shfl_idx_i32(exh_w, Int32(0)))
        if stop_w != Int32(0):
            waiting = Int32(0)
            fc1_done = Int32(1) - exh_w
        else:
            _nanosleep(Int32(256))
    if fc1_done != Int32(0):
        _nanosleep(Int32(256))


@cute.jit
def _sm100_atom_word_index(row: Int32, kp: Int32, num_kp: Int32) -> Int64:
    r = row & Int32(127)
    return (
        (Int64(row >> Int32(7)) * Int64(num_kp) + Int64(kp)) * Int64(128)
        + Int64(((r & Int32(31)) << Int32(2)) + (r >> Int32(5)))
    )


# =============================================================================
