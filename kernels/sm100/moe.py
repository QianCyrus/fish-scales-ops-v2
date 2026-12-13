"""SM100/SM103 (B200/B300) Grouped MoE MXFP8 AOT CuTe-DSL kernels.

Zero pointer arrays, zero tensormap.replace, zero runtime JIT, STACK=0 LOCAL=0.
All kernels use tcgen05 CtaGroup.ONE TileK=128 MXFP8 MMA with identical K-reduction
order and identical IEEE-RN FP32 SwiGLU + UE8M0 quantization math so that:
  - Compact slot == Compact token-tile == Compact prefill == Masked slot == Masked prefill
  - Fused FC1+FC2 == Separate FC1_swiglu + FC2
  BIT FOR BIT (torch.equal) at every live routed row, with zero writes outside live rows.

Kernel families:
  1. Sm100MoESlotGemm        (Swap-AB 128x64, 8 AB stages, 3 Acc stages, NoSmem 32dp32b):
       - sm100_moe_slot_plain   (FC2 & unfused FC1; masked + compact slot + compact token-tile)
       - sm100_moe_slot_swiglu  (fused-SwiGLU FC1; masked + compact slot + compact token-tile)
  2. Sm100MoEFusedFc1Fc2Gemm (Swap-AB 128x64, 8 AB stages, 3 Acc stages, NoSmem 32dp32b):
       - sm100_moe_fused_fc1_fc2 (single persistent FC1+FC2; compact slot & token-tile modes,
                                  exact 0.3.0 slot_sched / slot_tiles contract, GPU-scope
                                  fence.proxy.async.global + release/acquire handoff, L2 W2 prefetch)
  3. Sm100MoEPrefillGemm     (Non-swapped 128x128 & 128x256, 6/4 AB stages, NoSmem 32dp32b):
       - sm100_moe_prefill_128x128_plain  / sm100_moe_prefill_128x128_swiglu
       - sm100_moe_prefill_128x256_plain  / sm100_moe_prefill_128x256_swiglu
"""
from __future__ import annotations

from typing import Optional, Tuple

import cuda.bindings.driver as _cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Boolean, Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync

from kernels.common.quant_math import (
    e8m0_from_amax_ue8m0,
    fabs_f32,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32,
)
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_common import (
    _Sm100BlockScaledGemmCommon,
)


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
# 1. Sm100MoESlotGemm: Swap-AB 128x64, 8 AB stages, 3 Acc stages, NoSmem 32dp32b
#    Handles masked slot, compact slot, and compact token-tile modes.
# =============================================================================
class Sm100MoESlotGemm(_Sm100BlockScaledGemmCommon):
    """Swap-AB 128x64 persistent grouped MXFP8 GEMM (plain BF16 or fused SwiGLU FP8+SF).

    Orientation:
      A  = W   [G, N_w, K]    (TileM = 128 weight rows)
      B  = Act [R, K] or [G, m_cap, K] (TileN = 64 token rows)
      SFA = SW, SFB = SA (Sm1xx 128x4 atom layout; half=1 shifts TMEM SFB col by +2)
    """

    MMA_INST_BITS_K = 256
    MMA_INST_TILE_K = 4
    Q_STAGES = 4
    META_STRIDE = 5  # (w_m_tile, expert, tok_tile_q, live_rows, out_group)

    def __init__(self, fused_swiglu: bool = False, enable_pdl: bool = True, fp4_weights: bool = False):
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.use_2cta_instrs = False
        self.cluster_shape_mn = (1, 1)
        self.mma_tiler = (128, 64, 1)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.occupancy = 1

        self.fused_swiglu = bool(fused_swiglu)
        self.enable_pdl = bool(enable_pdl)
        self.fp4_weights = bool(fp4_weights)
        self._fso_set_epilogue(None)
        self._fso_set_weights_first(False, None)

        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * 6

        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3
        self.cta_sync_bar_id = 4

        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = 512

    def _setup_attributes(self):
        # Mixed kind::mxf8f6f4 (FP4xFP8) and MXFP8 both use Mma-K = 32; TMA U4_UNPACK_U8 expands FP4 into Uint8 SMEM.
        self.a_smem_dtype = cutlass.Uint8 if self.fp4_weights else self.a_dtype
        self.mma_inst_shape_mnk = (128, 64, self.MMA_INST_BITS_K // 8)
        self.mma_inst_shape_mnk_sfb = (128, 128, self.mma_inst_shape_mnk[2])

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
        self.mma_tiler = (128, 64, self.mma_inst_shape_mnk[2] * self.MMA_INST_TILE_K)
        self.mma_tiler_sfb = (128, 128, self.mma_inst_shape_mnk_sfb[2] * self.MMA_INST_TILE_K)
        self.cta_tile_shape_mnk = (128, 64, self.mma_tiler[2])
        self.cta_tile_shape_mnk_sfb = (128, 128, self.mma_tiler_sfb[2])

        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma_sfb.thr_id.shape,)
        )
        self.num_mcast_ctas_a = 1
        self.num_mcast_ctas_b = 1
        self.num_mcast_ctas_sfb = 1
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.is_sfb_mcast = False

        # NoSmem epilogue: 2 subtiles of (128, 32) using Ld32x32bOp(x32)
        self.epi_tile = (128, 32)
        self.epi_tile_n = 32
        self.num_acc_stage = 3  # 3 * 64 + 8 = 200 <= 512 TMEM cols
        self.num_ab_stage = 8   # 8 * 25.6 KB = 204.8 KB << 227 KB SMEM!
        self.num_c_stage = 0
        self.overlapping_accum = False

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_smem_dtype, self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage,
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage,
        )

        self.num_sfa_tmem_cols = 4
        self.num_sfb_tmem_cols = 4
        self.num_sf_tmem_cols = 8
        self.num_accumulator_tmem_cols = 64 * self.num_acc_stage

    @cute.jit
    def aot_entry(
        self,
        mAct: cute.Tensor,          # 1-D fp8_e4m3fn ([R*K] compact or [G*m_cap*K] masked)
        mW: cute.Tensor,            # 1-D fp8_e4m3fn ([G*N_w*K])
        mSAct_u8: cute.Tensor,      # 1-D uint8 (Sm1xx atom scales)
        mSW_u8: cute.Tensor,        # 1-D uint8 (Sm1xx atom scales)
        mOut0: cute.Tensor,         # 1-D uint16 (plain bf16 D) or uint8 (swiglu fp8 DQ)
        mOut1: cute.Tensor,         # 1-D uint8 (dummy [1] for plain, or SD_u8 for swiglu)
        mMaskedM: cute.Tensor,      # [G] int32
        mBlk0: cute.Tensor,         # [G+1] int32 (or dummy [1] if masked)
        mSlots: cute.Tensor,        # [G] int32 (slot_to_expert, or dummy [1] if use_slots==0)
        mSched: cute.Tensor,        # [>=2] int32 (work-stealing counter, or dummy [1])
        mTiles: cute.Tensor,        # [tiles_cap+1] int32 (slot_tiles, or dummy [1])
        N_w: Int32,                 # weight rows per expert (2*I for FC1, H for FC2)
        K: Int32,                   # contraction dim (H for FC1, I for FC2)
        G: Int32,                   # num_groups
        b_rows: Int32,              # R (compact) or m_cap (masked)
        b_groups: Int32,            # 1 (compact) or G (masked)
        sf_b_m: Int64,              # R//128 (compact) or ceil_div(m_cap,128) (masked)
        m_cap: Int32,               # row capacity (clamps masked_m in masked mode)
        max_active: Int32,          # slot bound S (<= G)
        tiles_cap: Int32,           # T (list_mode==1: mTiles[T] = live tile count)
        is_compact: Int32,          # 1 compact, 0 masked
        list_mode: Int32,           # 1 token-tile list, 0 slot/expert mode
        use_slots: Int32,           # 1 read mSlots[s], 0 direct expert s
        use_sched: Int32,           # 1 dynamic work-stealing via mSched[0..1], 0 static grid-stride
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        self.a_dtype = cutlass.Float4E2M1FN if self.fp4_weights else mW.element_type
        self.b_dtype = mAct.element_type
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.c_dtype = cutlass.BFloat16
        self.a_major_mode = tcgen05.OperandMajorMode.K
        self.b_major_mode = tcgen05.OperandMajorMode.K
        self.c_layout = utils.LayoutEnum.ROW_MAJOR
        self._setup_attributes()

        sf_nw = Int64(N_w >> Int32(7))
        sf_k = Int64(K >> Int32(7))
        g64 = Int64(G)
        bg64 = Int64(b_groups)

        w_iter = cute.recast_ptr(mW.iterator, dtype=cutlass.Float4E2M1FN) if cutlass.const_expr(self.fp4_weights) else mW.iterator
        a_tensor = cute.make_tensor(w_iter, cute.make_ordered_layout((N_w, K, G), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(mAct.iterator, cute.make_ordered_layout((b_rows, K, b_groups), order=(1, 0, 2)))
        c_dummy_layout = cute.make_ordered_layout((N_w, 64, 1), order=(1, 0, 2))
        c_tensor = cute.make_tensor(cute.recast_ptr(mOut0.iterator, dtype=cutlass.BFloat16), c_dummy_layout)

        b_sf_rows = Int32(sf_b_m) << Int32(7)
        sfa_tensor = cute.make_tensor(
            cute.recast_ptr(mSW_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((N_w, K, G), 32),
        )
        sfb_tensor = cute.make_tensor(
            cute.recast_ptr(mSAct_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((b_sf_rows, K, b_groups), 32),
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
        # Issue #13 Lever 3: Row-bounded TMA descriptors (8 / 16 / 32 / 64 token rows) aliasing sB
        tiled_mma_n8 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, (128, 8),
        )
        tiled_mma_n16 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, (128, 16),
        )
        tiled_mma_n32 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, (128, 32),
        )

        a_smem_one = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a_tensor, a_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.Uint8 if cutlass.const_expr(self.fp4_weights) else None),
        )
        b_smem_one = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            b_tensor, b_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        b8_one = cute.make_composed_layout(
            self.b_smem_layout_staged.inner, 0,
            cute.make_layout(((8, 32), 1, 4), stride=((128, 1), 0, 32)),
        )
        b16_one = cute.make_composed_layout(
            self.b_smem_layout_staged.inner, 0,
            cute.make_layout(((16, 32), 1, 4), stride=((128, 1), 0, 32)),
        )
        b32_one = cute.make_composed_layout(
            self.b_smem_layout_staged.inner, 0,
            cute.make_layout(((32, 32), 1, 4), stride=((128, 1), 0, 32)),
        )
        tma_atom_b8, tma_tensor_b8 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            b_tensor, b8_one, (128, 8, 128), tiled_mma_n8, self.cluster_layout_vmnk.shape,
        )
        tma_atom_b16, tma_tensor_b16 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            b_tensor, b16_one, (128, 16, 128), tiled_mma_n16, self.cluster_layout_vmnk.shape,
        )
        tma_atom_b32, tma_tensor_b32 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            b_tensor, b32_one, (128, 32, 128), tiled_mma_n32, self.cluster_layout_vmnk.shape,
        )
        sfa_smem_one = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            sfa_tensor, sfa_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        sfb_smem_one = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            sfb_tensor, sfb_smem_one, self.mma_tiler_sfb, tiled_mma_sfb, self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        a_bytes = cute.size_in_bytes(self.a_dtype, a_smem_one)
        b_bytes = cute.size_in_bytes(self.b_dtype, b_smem_one)
        sfa_bytes = cute.size_in_bytes(self.sf_dtype, sfa_smem_one)
        sfb_bytes = cute.size_in_bytes(self.sf_dtype, sfb_smem_one)
        self.base_tma_bytes = a_bytes + sfa_bytes + sfb_bytes
        self.num_tma_load_bytes = a_bytes + b_bytes + sfa_bytes + sfb_bytes
        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tq_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.Q_STAGES]
            tq_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.Q_STAGES]
            tmem_holding_buf: cutlass.Int32
            sTileQ: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.Q_STAGES * self.META_STRIDE], 16]
            sEpiMeta: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.num_acc_stage * self.META_STRIDE], 16]
            sAmax: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_smem_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        if pdl != Int32(0):
            self.kernel_slot(
                tiled_mma, tiled_mma_sfb, tiled_mma_n8, tiled_mma_n16, tiled_mma_n32,
                tma_atom_a, tma_tensor_a,
                tma_atom_b, tma_tensor_b,
                tma_atom_b8, tma_tensor_b8,
                tma_atom_b16, tma_tensor_b16,
                tma_atom_b32, tma_tensor_b32,
                tma_atom_sfa, tma_tensor_sfa,
                tma_atom_sfb, tma_tensor_sfb,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mOut0, mOut1, mMaskedM, mBlk0, mSlots, mSched, mTiles,
                N_w, K, G, b_rows, m_cap, max_active, tiles_cap,
                is_compact, list_mode, use_slots, use_sched, pdl,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(1, 1, 1),
                smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
                min_blocks_per_mp=1,
                stream=stream,
                use_pdl=True,
            )
        else:
            self.kernel_slot(
                tiled_mma, tiled_mma_sfb, tiled_mma_n8, tiled_mma_n16, tiled_mma_n32,
                tma_atom_a, tma_tensor_a,
                tma_atom_b, tma_tensor_b,
                tma_atom_b8, tma_tensor_b8,
                tma_atom_b16, tma_tensor_b16,
                tma_atom_b32, tma_tensor_b32,
                tma_atom_sfa, tma_tensor_sfa,
                tma_atom_sfb, tma_tensor_sfb,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mOut0, mOut1, mMaskedM, mBlk0, mSlots, mSched, mTiles,
                N_w, K, G, b_rows, m_cap, max_active, tiles_cap,
                is_compact, list_mode, use_slots, use_sched, pdl,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(1, 1, 1),
                smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
                min_blocks_per_mp=1,
                stream=stream,
                use_pdl=False,
            )

    @cute.kernel
    def kernel_slot(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tiled_mma_n8: cute.TiledMma,
        tiled_mma_n16: cute.TiledMma,
        tiled_mma_n32: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_b8: cute.CopyAtom,
        mB8_nkl: cute.Tensor,
        tma_atom_b16: cute.CopyAtom,
        mB16_nkl: cute.Tensor,
        tma_atom_b32: cute.CopyAtom,
        mB32_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        mC_dummy: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_tile: cute.Tile,
        mOut0: cute.Tensor,
        mOut1: cute.Tensor,
        mMaskedM: cute.Tensor,
        mBlk0: cute.Tensor,
        mSlots: cute.Tensor,
        mSched: cute.Tensor,
        mTiles: cute.Tensor,
        N_w: Int32,
        K: Int32,
        G: Int32,
        b_rows: Int32,
        m_cap: Int32,
        max_active: Int32,
        tiles_cap: Int32,
        is_compact: Int32,
        list_mode: Int32,
        use_slots: Int32,
        use_sched: Int32,
        pdl: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tidx, _, _ = cute.arch.thread_idx()
        lane = Int32(tidx) & Int32(31)

        # Overlap descriptor prefetch, SMEM mbar init & TMEM alloc with prior kernel!
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_b8)
            cpasync.prefetch_descriptor(tma_atom_b16)
            cpasync.prefetch_descriptor(tma_atom_b32)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        tq_full_ptr = storage.tq_full_mbar_ptr.data_ptr()
        tq_empty_ptr = storage.tq_empty_mbar_ptr.data_ptr()
        sTileQ = storage.sTileQ.get_tensor(cute.make_layout((self.Q_STAGES * self.META_STRIDE,)))
        sEpiMeta = storage.sEpiMeta.get_tensor(cute.make_layout((self.num_acc_stage * self.META_STRIDE,)))
        sAmax = storage.sAmax.get_tensor(cute.make_layout((128,)))

        ab_pipeline = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilog_warp_id)),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        if warp_idx == self.tma_warp_id:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.Q_STAGES):
                    cute.arch.mbarrier_init(tq_full_ptr + i, 1)
                    cute.arch.mbarrier_init(tq_empty_ptr + i, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sB_8 = storage.sB.get_tensor(
            cute.make_layout(((8, 32), 1, 4, self.num_ab_stage), stride=((128, 1), 0, 32, 8192)),
            swizzle=b_smem_layout_staged.inner,
        )
        sB_16 = storage.sB.get_tensor(
            cute.make_layout(((16, 32), 1, 4, self.num_ab_stage), stride=((128, 1), 0, 32, 8192)),
            swizzle=b_smem_layout_staged.inner,
        )
        sB_32 = storage.sB.get_tensor(
            cute.make_layout(((32, 32), 1, 4, self.num_ab_stage), stride=((128, 1), 0, 32, 8192)),
            swizzle=b_smem_layout_staged.inner,
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        gA = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gB8 = cute.local_tile(mB8_nkl, (8, 128), (None, None, None))
        gB16 = cute.local_tile(mB16_nkl, (16, 128), (None, None, None))
        gB32 = cute.local_tile(mB32_nkl, (32, 128), (None, None, None))
        gSFA = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFB = cute.local_tile(mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        gC_dummy = cute.local_tile(mC_dummy, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))

        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCgSFA = thr_mma.partition_A(gSFA)
        tCgSFB = thr_mma_sfb.partition_B(gSFB)
        tCgC_dummy = thr_mma.partition_C(gC_dummy)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)

        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3),
        )
        tBsB8, tBgB8 = cpasync.tma_partition(
            tma_atom_b8, 0, b_cta_layout, cute.group_modes(sB_8, 0, 3),
            cute.group_modes(tiled_mma_n8.get_slice(0).partition_B(gB8), 0, 3),
        )
        tBsB16, tBgB16 = cpasync.tma_partition(
            tma_atom_b16, 0, b_cta_layout, cute.group_modes(sB_16, 0, 3),
            cute.group_modes(tiled_mma_n16.get_slice(0).partition_B(gB16), 0, 3),
        )
        tBsB32, tBgB32 = cpasync.tma_partition(
            tma_atom_b32, 0, b_cta_layout, cute.group_modes(sB_32, 0, 3),
            cute.group_modes(tiled_mma_n32.get_slice(0).partition_B(gB32), 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA, tAgSFA = cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB, tBgSFB = cute.filter_zeros(tBsSFB), cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        k_tile_cnt = cute.arch.make_warp_uniform(K >> Int32(7))
        num_w_tiles = cute.arch.make_warp_uniform(N_w >> Int32(7))

        if pdl != Int32(0):
            griddepcontrol_wait()

        # =====================================================================
        # TMA Load + Work-Stealing Warp
        # =====================================================================
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            w_pol = _tma_l2_evict_first()
            x_pol = _tma_l2_evict_last()

            num_items = Int32(0)
            if list_mode != Int32(0):
                num_items = cute.arch.make_warp_uniform(mTiles[tiles_cap])
            else:
                num_items = cute.arch.make_warp_uniform(max_active)
            total_tiles = cute.arch.make_warp_uniform(num_items * num_w_tiles)

            q_idx = Int32(0)
            q_phase = Int32(1)
            q_pushed = Int32(0)

            next_static = Int32(bidx)
            keep_going = Boolean(1)
            while keep_going:
                draw = Int32(0)
                if use_sched != Int32(0):
                    if lane == Int32(0):
                        draw = _atom_add_relaxed_gpu_s32(mSched.iterator, Int32(1))
                    draw = cute.arch.make_warp_uniform(_shfl_idx_i32(draw, Int32(0)))
                else:
                    draw = cute.arch.make_warp_uniform(next_static)
                    next_static = next_static + Int32(gdimx)

                if draw >= total_tiles:
                    keep_going = Boolean(0)
                else:
                    item_idx = draw // num_w_tiles
                    w_m_tile = draw - item_idx * num_w_tiles

                    expert = Int32(-1)
                    tok_tile_q = Int32(0)
                    live_rows = Int32(0)
                    out_group = Int32(0)

                    if list_mode != Int32(0):
                        ent = cute.arch.make_warp_uniform(mTiles[item_idx])
                        if ent >= Int32(0):
                            tok_tile_q = ent & Int32(0x3FFF)
                            expert = (ent >> Int32(14)) & Int32(0x3FF)
                            live_rows = ((ent >> Int32(24)) & Int32(0x3F)) + Int32(1)
                            out_group = Int32(0)
                    else:
                        if use_slots != Int32(0):
                            expert = cute.arch.make_warp_uniform(mSlots[item_idx])
                        else:
                            expert = item_idx
                        if expert >= Int32(0) and expert < G:
                            cnt = cute.arch.make_warp_uniform(mMaskedM[expert])
                            if is_compact == Int32(0) and cnt > m_cap:
                                cnt = m_cap
                            if cnt > Int32(64):
                                cnt = Int32(64)
                            if cnt > Int32(0):
                                live_rows = cnt
                                if is_compact != Int32(0):
                                    tok_tile_q = cute.arch.make_warp_uniform(mBlk0[expert]) << Int32(1)
                                    out_group = Int32(0)
                                else:
                                    tok_tile_q = Int32(0)
                                    out_group = expert

                    if expert >= Int32(0) and live_rows > Int32(0):
                        # Push live tile metadata to MMA warp
                        if q_pushed >= Int32(self.Q_STAGES):
                            cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
                        if lane == Int32(0):
                            base_q = q_idx * Int32(self.META_STRIDE)
                            sTileQ[base_q + Int32(0)] = w_m_tile
                            sTileQ[base_q + Int32(1)] = expert
                            sTileQ[base_q + Int32(2)] = tok_tile_q
                            sTileQ[base_q + Int32(3)] = live_rows
                            sTileQ[base_q + Int32(4)] = out_group
                            cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)
                        q_pushed = q_pushed + Int32(1)
                        q_idx = q_idx + Int32(1)
                        if q_idx == Int32(self.Q_STAGES):
                            q_idx = Int32(0)
                            q_phase = q_phase ^ Int32(1)

                        # Issue row-bounded TMA loads across K (8/16/32/64 rows -> zero dead-row DRAM!)
                        sfb_n = tok_tile_q >> Int32(1)
                        b_l = Int32(0) if is_compact != Int32(0) else expert
                        tAgA_s = tAgA[(None, w_m_tile, None, expert)]
                        tAgSFA_s = tAgSFA[(None, w_m_tile, None, expert)]
                        tBgSFB_s = tBgSFB[(None, sfb_n, None, b_l)]

                        row_tier = Int32(3)
                        stage_tx = Int32(self.base_tma_bytes + 8192)
                        if live_rows <= Int32(8):
                            row_tier = Int32(0)
                            stage_tx = Int32(self.base_tma_bytes + 1024)
                        elif live_rows <= Int32(16):
                            row_tier = Int32(1)
                            stage_tx = Int32(self.base_tma_bytes + 2048)
                        elif live_rows <= Int32(32):
                            row_tier = Int32(2)
                            stage_tx = Int32(self.base_tma_bytes + 4096)

                        tBgB8_s = tBgB8[(None, tok_tile_q << Int32(3), None, b_l)]
                        tBgB16_s = tBgB16[(None, tok_tile_q << Int32(2), None, b_l)]
                        tBgB32_s = tBgB32[(None, tok_tile_q << Int32(1), None, b_l)]
                        tBgB_s = tBgB[(None, tok_tile_q, None, b_l)]

                        ab_producer_state.reset_count()
                        peek = Boolean(1)
                        if ab_producer_state.count < k_tile_cnt:
                            peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _kb in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek, expected_tx=stage_tx)
                            kb = ab_producer_state.count
                            st = ab_producer_state.index
                            bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                            cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                            if row_tier == Int32(0):
                                cute.copy(tma_atom_b8, tBgB8_s[(None, kb)], tBsB8[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            elif row_tier == Int32(1):
                                cute.copy(tma_atom_b16, tBgB16_s[(None, kb)], tBsB16[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            elif row_tier == Int32(2):
                                cute.copy(tma_atom_b32, tBgB32_s[(None, kb)], tBsB32[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            else:
                                cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                            cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            ab_producer_state.advance()
                            peek = Boolean(1)
                            if ab_producer_state.count < k_tile_cnt:
                                peek = ab_pipeline.producer_try_acquire(ab_producer_state)

            # Push exit sentinel (expert = -1) to MMA warp
            if q_pushed >= Int32(self.Q_STAGES):
                cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
            if lane == Int32(0):
                base_q = q_idx * Int32(self.META_STRIDE)
                sTileQ[base_q + Int32(1)] = Int32(-1)
                cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)

            # Reset work-stealing counter [0..1] to 0 on last finishing CTA (exact 0.3.0 contract)
            if use_sched != Int32(0):
                if lane == Int32(0):
                    done_prev = _atom_add_acq_rel_gpu_s32(mSched.iterator + Int32(1), Int32(1))
                    if done_prev == Int32(gdimx) - Int32(1):
                        _st_release_gpu_s32(mSched.iterator, Int32(0))
                        _st_release_gpu_s32(mSched.iterator + Int32(1), Int32(0))

            if pdl != Int32(0):
                griddepcontrol_launch_dependents()

            ab_pipeline.producer_tail(ab_producer_state)

        # =====================================================================
        # MMA Warp
        # =====================================================================
        if warp_idx == self.mma_warp_id:
            cute.arch.barrier(barrier_id=self.tmem_alloc_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.sf_dtype)
            tCtSFA = cute.make_tensor(
                sfa_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_smem_layout_staged, (None, None, None, 0))
                ),
            )
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols, dtype=self.sf_dtype
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            num_kphases = cute.size(tCrA, mode=[2])

            q_idx = Int32(0)
            q_phase = Int32(0)
            mma_running = Boolean(1)
            while mma_running:
                cute.arch.mbarrier_wait(tq_full_ptr + q_idx, q_phase)
                base_q = q_idx * Int32(self.META_STRIDE)
                w_m_tile = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(0)])
                expert = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(1)])
                tok_tile_q = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(2)])
                live_rows = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(3)])
                out_group = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(4)])
                cute.arch.sync_warp()
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive(tq_empty_ptr + q_idx)
                q_idx = q_idx + Int32(1)
                if q_idx == Int32(self.Q_STAGES):
                    q_idx = Int32(0)
                    q_phase = q_phase ^ Int32(1)

                acc_pipeline.producer_acquire(acc_producer_state)
                if lane == Int32(0):
                    base_e = acc_producer_state.index * Int32(self.META_STRIDE)
                    sEpiMeta[base_e + Int32(0)] = w_m_tile
                    sEpiMeta[base_e + Int32(1)] = expert
                    sEpiMeta[base_e + Int32(2)] = tok_tile_q
                    sEpiMeta[base_e + Int32(3)] = live_rows
                    sEpiMeta[base_e + Int32(4)] = out_group

                if expert < Int32(0):
                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    mma_running = Boolean(0)
                else:
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    # TileN=64 SFB shift: half=0 -> col 0, half=1 -> col 2
                    sfb_off = (tok_tile_q & Int32(1)) << Int32(1)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + sfb_off,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)

                    ab_consumer_state.reset_count()
                    peek = Boolean(1)
                    if ab_consumer_state.count < k_tile_cnt:
                        peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _kb in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        ab_pipeline.consumer_wait(ab_consumer_state, peek)
                        s2t_stage = (None, None, None, None, ab_consumer_state.index)
                        cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[s2t_stage], tCtSFA_s2t)
                        cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[s2t_stage], tCtSFB_s2t)
                        for kp in cutlass.range_constexpr(num_kphases):
                            kcoord = (None, None, kp, ab_consumer_state.index)
                            sf_coord = (None, None, kp)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_coord].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_mma[sf_coord].iterator)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kcoord], tCrB[kcoord], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_consumer_state)
                        ab_consumer_state.advance()
                        peek = Boolean(1)
                        if ab_consumer_state.count < k_tile_cnt:
                            peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()

            acc_pipeline.producer_tail(acc_producer_state)

        # =====================================================================
        # Epilogue Warps (4 warps = 128 threads, Ld32x32bOp(x32) NoSmem)
        # =====================================================================
        if warp_idx < self.mma_warp_id:
            epilog_threads = 32 * len(self.epilog_warp_id)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(self.num_tmem_alloc_cols, tmem_holding_buf, is_two_cta=False)
            cute.arch.barrier(barrier_id=self.tmem_alloc_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            epi_tidx = Int32(tidx)
            epi_warp = epi_tidx >> Int32(5)
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgC_dummy, epi_tile, False,
            )

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            inter = N_w >> Int32(1)
            num_kp_i = inter >> Int32(7)
            sf_group_words = Int64(((b_rows + Int32(127)) >> Int32(7)) * Int32(128)) * Int64(num_kp_i)
            is_gate = (epi_tidx & Int32(1)) == Int32(0)
            stores_sf = (epi_warp & Int32(1)) == Int32(0)
            partner_warp = epi_warp ^ Int32(1)

            epi_running = Boolean(1)
            while epi_running:
                acc_pipeline.consumer_wait(acc_consumer_state)
                base_e = acc_consumer_state.index * Int32(self.META_STRIDE)
                w_m_tile = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(0)])
                expert = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(1)])
                tok_tile_q = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(2)])
                live_rows = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(3)])
                out_group = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(4)])

                if expert < Int32(0):
                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    epi_running = Boolean(0)
                else:
                    tTR_tAcc = cute.group_modes(
                        tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)], 3, 5
                    )
                    w_row = w_m_tile * Int32(128) + epi_tidx
                    tok_row_base = (tok_tile_q << Int32(6)) if is_compact != Int32(0) else Int32(0)

                    if cutlass.const_expr(not self.fused_swiglu):
                        # Plain BF16 store: 2 chunks of 32 tokens, skipping chunk 1 if live_rows <= 32!
                        group_row_base = Int64(out_group) * Int64(b_rows) + Int64(tok_row_base)
                        for sub in cutlass.range_constexpr(2):
                            c0 = Int32(sub * 32)
                            if c0 < live_rows:
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                                lim = live_rows - c0
                                if lim > Int32(32):
                                    lim = Int32(32)
                                for blk8 in cutlass.range_constexpr(4):
                                    if Int32(blk8 * 8) < lim:
                                        for off in cutlass.range_constexpr(8):
                                            t = blk8 * 8 + off
                                            if Int32(t) < lim:
                                                dst_idx = (group_row_base + Int64(c0 + Int32(t))) * Int64(N_w) + Int64(w_row)
                                                mOut0[dst_idx] = _bf16_u16_from_f32(tTR_rAcc[t])
                    else:
                        # Exact 0.3.0 fused SwiGLU 3-pass store in 32-token chunks
                        j = w_row >> Int32(1)
                        jb = j & Int32(-32)
                        kp = jb >> Int32(7)
                        sf_byte = (jb >> Int32(5)) & Int32(3)
                        group_row_base = Int64(out_group) * Int64(b_rows) + Int64(tok_row_base)
                        sf_group_byte_base = Int64(out_group) * sf_group_words * Int64(4)

                        for sub in cutlass.range_constexpr(2):
                            c0 = Int32(sub * 32)
                            if c0 < live_rows:
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                                lim = live_rows - c0
                                if lim > Int32(32):
                                    lim = Int32(32)
                                # Pass 1: pair gate/up via shfl_xor(1), compute SiLU*up & warp amax
                                for blk8 in cutlass.range_constexpr(4):
                                    if Int32(blk8 * 8) < lim:
                                        for off in cutlass.range_constexpr(8):
                                            t = blk8 * 8 + off
                                            if Int32(t) < lim:
                                                mine = tTR_rAcc[t]
                                                other = _shfl_xor_f32(mine, Int32(1))
                                                g_v = mine if is_gate else other
                                                u_v = other if is_gate else mine
                                                v = mul_rn_f32(_silu_tanh_f32(g_v), u_v)
                                                tTR_rAcc[t] = v
                                                a = _redux_max_nonneg_f32(fabs_f32(v))
                                                if lane == Int32(0):
                                                    sAmax[epi_warp * Int32(32) + Int32(t)] = a
                                cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)

                                # Pass 2: 1 lane per token derives UE8M0 scale & writes 1 scale byte
                                ax = Float32(1.0)
                                if lane < lim:
                                    ax = fmax_f32(
                                        sAmax[epi_warp * Int32(32) + lane],
                                        sAmax[partner_warp * Int32(32) + lane],
                                    )
                                ax = fmax_f32(ax, Float32(0.0) if cutlass.const_expr(self.fp4_weights) else Float32(1e-10))
                                qs_lane, byte_u32, _ = e8m0_from_amax_ue8m0(ax, allow_min_scale=self.fp4_weights)
                                if stores_sf and lane < lim:
                                    row_local = tok_row_base + c0 + lane
                                    word = _sm100_atom_word_index(row_local, kp, num_kp_i)
                                    mOut1[sf_group_byte_base + word * Int64(4) + Int64(sf_byte)] = Uint8(Int32(byte_u32))

                                # Pass 3: quantize & store 1 FP8 byte per even lane per live token
                                for blk8 in cutlass.range_constexpr(4):
                                    if Int32(blk8 * 8) < lim:
                                        for off in cutlass.range_constexpr(8):
                                            t = blk8 * 8 + off
                                            if Int32(t) < lim:
                                                qs = _shfl_idx_f32(qs_lane, Int32(t))
                                                if is_gate:
                                                    dst_idx = (group_row_base + Int64(c0 + Int32(t))) * Int64(inter) + Int64(j)
                                                    mOut0[dst_idx] = _fp8_from_float(mul_rn_f32(tTR_rAcc[t], qs))
                                if cutlass.const_expr(sub == 0):
                                    if live_rows > Int32(32):
                                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)

                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

            if cutlass.const_expr(self.overlapping_accum):
                cute.arch.fence_view_async_tmem_load()
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            cute.arch.barrier(barrier_id=self.tmem_dealloc_sync_bar_id, number_of_threads=epilog_threads)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.dealloc_tmem(acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=False)


# =============================================================================
# 2. Sm100MoEFusedFc1Fc2Gemm: Single Persistent Swap-AB 128x64 Fused FC1 + FC2
#    Supports BOTH compact slot mode (m_cap <= 64) AND token-tile mode (m_cap > 64)
#    Exact 0.3.0 slot_sched & slot_tiles contract + L2 W2 prefetch while spinning!
# =============================================================================
class Sm100MoEFusedFc1Fc2Gemm(_Sm100BlockScaledGemmCommon):
    """Single persistent 128x64 Swap-AB kernel running compact FC1 (SwiGLU+MXFP8) -> FC2 (BF16)."""

    MMA_INST_BITS_K = 256
    MMA_INST_TILE_K = 4
    Q_STAGES = 2
    META_STRIDE = 8  # (w_m_tile, expert, tok_tile_q, live_rows, is_fc2, sched_word_idx, fc1_ready/rel_inc, need_fence)

    def __init__(self, enable_pdl: bool = True, fp4_weights: bool = False):
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.use_2cta_instrs = False
        self.cluster_shape_mn = (1, 1)
        self.mma_tiler = (128, 64, 1)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.occupancy = 1

        self.enable_pdl = bool(enable_pdl)
        self.fp4_weights = bool(fp4_weights)
        self._fso_set_epilogue(None)
        self._fso_set_weights_first(False, None)

        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.sched_warp_id = 6
        self.threads_per_cta = 32 * 7

        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3
        self.cta_sync_bar_id = 4

        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = 512

    def _setup_attributes(self):
        self.a_smem_dtype = cutlass.Uint8 if self.fp4_weights else self.a_dtype
        self.mma_inst_shape_mnk = (128, 64, self.MMA_INST_BITS_K // 8)
        self.mma_inst_shape_mnk_sfb = (128, 128, self.mma_inst_shape_mnk[2])

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
        self.mma_tiler = (128, 64, self.mma_inst_shape_mnk[2] * self.MMA_INST_TILE_K)
        self.mma_tiler_sfb = (128, 128, self.mma_inst_shape_mnk_sfb[2] * self.MMA_INST_TILE_K)
        self.cta_tile_shape_mnk = (128, 64, self.mma_tiler[2])
        self.cta_tile_shape_mnk_sfb = (128, 128, self.mma_tiler_sfb[2])

        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma_sfb.thr_id.shape,)
        )
        self.num_mcast_ctas_a = 1
        self.num_mcast_ctas_b = 1
        self.num_mcast_ctas_sfb = 1
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.is_sfb_mcast = False

        self.epi_tile = (128, 32)
        self.epi_tile_n = 32
        self.num_acc_stage = 4
        self.num_ab_stage = 8
        self.num_c_stage = 0
        self.overlapping_accum = False

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_smem_dtype, self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage,
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage,
        )

        self.num_sfa_tmem_cols = 4
        self.num_sfb_tmem_cols = 4
        self.num_sf_tmem_cols = 8
        self.num_accumulator_tmem_cols = 64 * self.num_acc_stage

    @cute.jit
    def aot_entry(
        self,
        mA1: cute.Tensor,          # 1-D fp8_e4m3fn ([R * H])
        mW13: cute.Tensor,         # 1-D fp8_e4m3fn ([G * 2*I * H])
        mSA1_u8: cute.Tensor,      # 1-D uint8 (Sm1xx atom for [R, H])
        mSW13_u8: cute.Tensor,     # 1-D uint8 (Sm1xx atom for [G, 2*I, H])
        mW2: cute.Tensor,          # 1-D fp8_e4m3fn ([G * H * I])
        mSW2_u8: cute.Tensor,      # 1-D uint8 (Sm1xx atom for [G, H, I])
        mDQ: cute.Tensor,          # 1-D fp8_e4m3fn ([R * I])
        mSD_u8: cute.Tensor,       # 1-D uint8 (Sm1xx atom for [R, I])
        mDN_u16: cute.Tensor,      # 1-D uint16 ([R * H])
        mBlk0: cute.Tensor,        # [G+1] int32
        mSched: cute.Tensor,       # [2 + 2*G (+ B)] int32
        mTiles: cute.Tensor,       # [tiles_cap + 1] int32 (or dummy [1] in slot mode)
        R: Int32,
        G: Int32,
        H: Int32,
        I: Int32,
        max_active: Int32,
        tiles_cap: Int32,
        list_mode: Int32,
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        self.a_dtype = cutlass.Float4E2M1FN if self.fp4_weights else mW13.element_type
        self.b_dtype = mA1.element_type
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.c_dtype = cutlass.BFloat16
        self.a_major_mode = tcgen05.OperandMajorMode.K
        self.b_major_mode = tcgen05.OperandMajorMode.K
        self.c_layout = utils.LayoutEnum.ROW_MAJOR
        self._setup_attributes()

        two_i = I << Int32(1)
        sf_r = Int64(R >> Int32(7))
        sf_h = Int64(H >> Int32(7))
        sf_2i = Int64(two_i >> Int32(7))
        sf_i = Int64(I >> Int32(7))
        g64 = Int64(G)

        w13_iter = cute.recast_ptr(mW13.iterator, dtype=cutlass.Float4E2M1FN) if cutlass.const_expr(self.fp4_weights) else mW13.iterator
        w13_t = cute.make_tensor(w13_iter, cute.make_ordered_layout((two_i, H, G), order=(1, 0, 2)))
        a1_t = cute.make_tensor(mA1.iterator, cute.make_ordered_layout((R, H, 1), order=(1, 0, 2)))
        sw13_t = cute.make_tensor(
            cute.recast_ptr(mSW13_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((two_i, H, G), 32),
        )
        sa1_t = cute.make_tensor(
            cute.recast_ptr(mSA1_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((R, H, 1), 32),
        )

        w2_iter = cute.recast_ptr(mW2.iterator, dtype=cutlass.Float4E2M1FN) if cutlass.const_expr(self.fp4_weights) else mW2.iterator
        w2_t = cute.make_tensor(w2_iter, cute.make_ordered_layout((H, I, G), order=(1, 0, 2)))
        dq_t = cute.make_tensor(mDQ.iterator, cute.make_ordered_layout((R, I, 1), order=(1, 0, 2)))
        sw2_t = cute.make_tensor(
            cute.recast_ptr(mSW2_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((H, I, G), 32),
        )
        sd_t = cute.make_tensor(
            cute.recast_ptr(mSD_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((R, I, 1), 32),
        )
        c_tensor = cute.make_tensor(
            cute.recast_ptr(mDN_u16.iterator, dtype=cutlass.BFloat16),
            cute.make_ordered_layout((H, 64, 1), order=(1, 0, 2)),
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
        tiled_mma_n8 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, (128, 8),
        )
        tiled_mma_n16 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, (128, 16),
        )
        tiled_mma_n32 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, (128, 32),
        )

        a_smem_one = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        b_smem_one = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        sfa_smem_one = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        sfb_smem_one = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
        b8_one = cute.make_composed_layout(
            self.b_smem_layout_staged.inner, 0,
            cute.make_layout(((8, 32), 1, 4), stride=((128, 1), 0, 32)),
        )
        b16_one = cute.make_composed_layout(
            self.b_smem_layout_staged.inner, 0,
            cute.make_layout(((16, 32), 1, 4), stride=((128, 1), 0, 32)),
        )
        b32_one = cute.make_composed_layout(
            self.b_smem_layout_staged.inner, 0,
            cute.make_layout(((32, 32), 1, 4), stride=((128, 1), 0, 32)),
        )

        tma_w13, tma_t_w13 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            w13_t, a_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.Uint8 if cutlass.const_expr(self.fp4_weights) else None),
        )
        tma_a1, tma_t_a1 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a1_t, b_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        tma_a1_8, tma_t_a1_8 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a1_t, b8_one, (128, 8, 128), tiled_mma_n8, self.cluster_layout_vmnk.shape,
        )
        tma_a1_16, tma_t_a1_16 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a1_t, b16_one, (128, 16, 128), tiled_mma_n16, self.cluster_layout_vmnk.shape,
        )
        tma_a1_32, tma_t_a1_32 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a1_t, b32_one, (128, 32, 128), tiled_mma_n32, self.cluster_layout_vmnk.shape,
        )
        tma_sw13, tma_t_sw13 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            sw13_t, sfa_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_sa1, tma_t_sa1 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            sa1_t, sfb_smem_one, self.mma_tiler_sfb, tiled_mma_sfb, self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        tma_w2, tma_t_w2 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            w2_t, a_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.Uint8 if cutlass.const_expr(self.fp4_weights) else None),
        )
        tma_dq, tma_t_dq = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            dq_t, b_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        tma_dq_8, tma_t_dq_8 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            dq_t, b8_one, (128, 8, 128), tiled_mma_n8, self.cluster_layout_vmnk.shape,
        )
        tma_dq_16, tma_t_dq_16 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            dq_t, b16_one, (128, 16, 128), tiled_mma_n16, self.cluster_layout_vmnk.shape,
        )
        tma_dq_32, tma_t_dq_32 = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            dq_t, b32_one, (128, 32, 128), tiled_mma_n32, self.cluster_layout_vmnk.shape,
        )
        tma_sw2, tma_t_sw2 = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            sw2_t, sfa_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_sd, tma_t_sd = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            sd_t, sfb_smem_one, self.mma_tiler_sfb, tiled_mma_sfb, self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        mDQ_u8 = cute.make_tensor(
            cute.recast_ptr(mDQ.iterator, dtype=Uint8),
            cute.make_layout((Int64(R) * Int64(I),)),
        )

        a_bytes = cute.size_in_bytes(self.a_dtype, a_smem_one)
        b_bytes = cute.size_in_bytes(self.b_dtype, b_smem_one)
        sfa_bytes = cute.size_in_bytes(self.sf_dtype, sfa_smem_one)
        sfb_bytes = cute.size_in_bytes(self.sf_dtype, sfb_smem_one)
        self.base_tma_bytes = a_bytes + sfa_bytes + sfb_bytes
        self.num_tma_load_bytes = a_bytes + b_bytes + sfa_bytes + sfb_bytes
        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tq_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.Q_STAGES]
            tq_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.Q_STAGES]
            sq_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.Q_STAGES]
            sq_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.Q_STAGES]
            tmem_holding_buf: cutlass.Int32
            sSchedQ: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.Q_STAGES * self.META_STRIDE], 16]
            sTileQ: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.Q_STAGES * self.META_STRIDE], 16]
            sEpiMeta: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.num_acc_stage * self.META_STRIDE], 16]
            sAmax: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]
            sEpi: cute.struct.Align[cute.struct.MemRange[Uint32, 32 * 68], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_smem_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        if pdl != Int32(0):
            self.kernel_fused(
                tiled_mma, tiled_mma_sfb, tiled_mma_n8, tiled_mma_n16, tiled_mma_n32,
                tma_w13, tma_t_w13, tma_a1, tma_t_a1, tma_a1_8, tma_t_a1_8, tma_a1_16, tma_t_a1_16, tma_a1_32, tma_t_a1_32,
                tma_sw13, tma_t_sw13, tma_sa1, tma_t_sa1,
                tma_w2, tma_t_w2, tma_dq, tma_t_dq, tma_dq_8, tma_t_dq_8, tma_dq_16, tma_t_dq_16, tma_dq_32, tma_t_dq_32,
                tma_sw2, tma_t_sw2, tma_sd, tma_t_sd,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mDQ_u8, mSD_u8, mDN_u16, mBlk0, mSched, mTiles,
                G, H, I, max_active, tiles_cap, list_mode, pdl,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(1, 1, 1),
                smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
                min_blocks_per_mp=1,
                stream=stream,
                use_pdl=True,
            )
        else:
            self.kernel_fused(
                tiled_mma, tiled_mma_sfb, tiled_mma_n8, tiled_mma_n16, tiled_mma_n32,
                tma_w13, tma_t_w13, tma_a1, tma_t_a1, tma_a1_8, tma_t_a1_8, tma_a1_16, tma_t_a1_16, tma_a1_32, tma_t_a1_32,
                tma_sw13, tma_t_sw13, tma_sa1, tma_t_sa1,
                tma_w2, tma_t_w2, tma_dq, tma_t_dq, tma_dq_8, tma_t_dq_8, tma_dq_16, tma_t_dq_16, tma_dq_32, tma_t_dq_32,
                tma_sw2, tma_t_sw2, tma_sd, tma_t_sd,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mDQ_u8, mSD_u8, mDN_u16, mBlk0, mSched, mTiles,
                G, H, I, max_active, tiles_cap, list_mode, pdl,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(1, 1, 1),
                smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
                min_blocks_per_mp=1,
                stream=stream,
                use_pdl=False,
            )

    @cute.kernel
    def kernel_fused(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tiled_mma_n8: cute.TiledMma,
        tiled_mma_n16: cute.TiledMma,
        tiled_mma_n32: cute.TiledMma,
        tma_w13: cute.CopyAtom, mW13_mkl: cute.Tensor,
        tma_a1: cute.CopyAtom, mA1_nkl: cute.Tensor,
        tma_a1_8: cute.CopyAtom, mA1_8_nkl: cute.Tensor,
        tma_a1_16: cute.CopyAtom, mA1_16_nkl: cute.Tensor,
        tma_a1_32: cute.CopyAtom, mA1_32_nkl: cute.Tensor,
        tma_sw13: cute.CopyAtom, mSW13_mkl: cute.Tensor,
        tma_sa1: cute.CopyAtom, mSA1_nkl: cute.Tensor,
        tma_w2: cute.CopyAtom, mW2_mkl: cute.Tensor,
        tma_dq: cute.CopyAtom, mDQ_nkl: cute.Tensor,
        tma_dq_8: cute.CopyAtom, mDQ_8_nkl: cute.Tensor,
        tma_dq_16: cute.CopyAtom, mDQ_16_nkl: cute.Tensor,
        tma_dq_32: cute.CopyAtom, mDQ_32_nkl: cute.Tensor,
        tma_sw2: cute.CopyAtom, mSW2_mkl: cute.Tensor,
        tma_sd: cute.CopyAtom, mSD_nkl: cute.Tensor,
        mC_dummy: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_tile: cute.Tile,
        mDQ_u8: cute.Tensor,
        mSD_u8: cute.Tensor,
        mDN_u16: cute.Tensor,
        mBlk0: cute.Tensor,
        mSched: cute.Tensor,
        mTiles: cute.Tensor,
        G: Int32,
        H: Int32,
        I: Int32,
        max_active: Int32,
        tiles_cap: Int32,
        list_mode: Int32,
        pdl: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tidx, _, _ = cute.arch.thread_idx()
        lane = Int32(tidx) & Int32(31)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        tq_full_ptr = storage.tq_full_mbar_ptr.data_ptr()
        tq_empty_ptr = storage.tq_empty_mbar_ptr.data_ptr()
        sq_full_ptr = storage.sq_full_mbar_ptr.data_ptr()
        sq_empty_ptr = storage.sq_empty_mbar_ptr.data_ptr()
        sSchedQ = storage.sSchedQ.get_tensor(cute.make_layout((self.Q_STAGES * self.META_STRIDE,)))
        sTileQ = storage.sTileQ.get_tensor(cute.make_layout((self.Q_STAGES * self.META_STRIDE,)))
        sEpiMeta = storage.sEpiMeta.get_tensor(cute.make_layout((self.num_acc_stage * self.META_STRIDE,)))
        sAmax = storage.sAmax.get_tensor(cute.make_layout((128,)))
        sEpi_u32 = storage.sEpi.get_tensor(cute.make_layout((32 * 68,)))
        sEpi_u16 = cute.make_tensor(
            cute.recast_ptr(storage.sEpi.data_ptr(), dtype=Uint16),
            cute.make_layout((32 * 136,)),
        )
        sEpi_u8 = cute.make_tensor(
            cute.recast_ptr(storage.sEpi.data_ptr(), dtype=Uint8),
            cute.make_layout((32 * 80,)),
        )

        ab_pipeline = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilog_warp_id)),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        if warp_idx == self.tma_warp_id:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.Q_STAGES):
                    cute.arch.mbarrier_init(tq_full_ptr + i, 1)
                    cute.arch.mbarrier_init(tq_empty_ptr + i, 1)
                    cute.arch.mbarrier_init(sq_full_ptr + i, 1)
                    cute.arch.mbarrier_init(sq_empty_ptr + i, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta)
        # Overlap TMA descriptor prefetch AFTER cta_sync_bar_id (zero stall on Warps 0..4, 6!)
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_w13)
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_a1_8)
            cpasync.prefetch_descriptor(tma_a1_16)
            cpasync.prefetch_descriptor(tma_a1_32)
            cpasync.prefetch_descriptor(tma_sw13)
            cpasync.prefetch_descriptor(tma_sa1)
            cpasync.prefetch_descriptor(tma_w2)
            cpasync.prefetch_descriptor(tma_dq)
            cpasync.prefetch_descriptor(tma_dq_8)
            cpasync.prefetch_descriptor(tma_dq_16)
            cpasync.prefetch_descriptor(tma_dq_32)
            cpasync.prefetch_descriptor(tma_sw2)
            cpasync.prefetch_descriptor(tma_sd)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sB_8 = storage.sB.get_tensor(
            cute.make_layout(((8, 32), 1, 4, self.num_ab_stage), stride=((128, 1), 0, 32, 8192)),
            swizzle=b_smem_layout_staged.inner,
        )
        sB_16 = storage.sB.get_tensor(
            cute.make_layout(((16, 32), 1, 4, self.num_ab_stage), stride=((128, 1), 0, 32, 8192)),
            swizzle=b_smem_layout_staged.inner,
        )
        sB_32 = storage.sB.get_tensor(
            cute.make_layout(((32, 32), 1, 4, self.num_ab_stage), stride=((128, 1), 0, 32, 8192)),
            swizzle=b_smem_layout_staged.inner,
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        thr_mma_n8 = tiled_mma_n8.get_slice(0)
        thr_mma_n16 = tiled_mma_n16.get_slice(0)
        thr_mma_n32 = tiled_mma_n32.get_slice(0)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)

        # FC1 TMA partitions (full 64-row + row-bounded 8/16/32-row)
        gW13 = cute.local_tile(mW13_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gA1 = cute.local_tile(mA1_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gA1_8 = cute.local_tile(mA1_8_nkl, (8, 128), (None, None, None))
        gA1_16 = cute.local_tile(mA1_16_nkl, (16, 128), (None, None, None))
        gA1_32 = cute.local_tile(mA1_32_nkl, (32, 128), (None, None, None))
        gSW13 = cute.local_tile(mSW13_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSA1 = cute.local_tile(mSA1_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        tAsW13, tAgW13 = cpasync.tma_partition(tma_w13, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(thr_mma.partition_A(gW13), 0, 3))
        tBsA1, tBgA1 = cpasync.tma_partition(tma_a1, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(thr_mma.partition_B(gA1), 0, 3))
        tBsA1_8, tBgA1_8 = cpasync.tma_partition(tma_a1_8, 0, b_cta_layout, cute.group_modes(sB_8, 0, 3), cute.group_modes(thr_mma_n8.partition_B(gA1_8), 0, 3))
        tBsA1_16, tBgA1_16 = cpasync.tma_partition(tma_a1_16, 0, b_cta_layout, cute.group_modes(sB_16, 0, 3), cute.group_modes(thr_mma_n16.partition_B(gA1_16), 0, 3))
        tBsA1_32, tBgA1_32 = cpasync.tma_partition(tma_a1_32, 0, b_cta_layout, cute.group_modes(sB_32, 0, 3), cute.group_modes(thr_mma_n32.partition_B(gA1_32), 0, 3))
        tAsSW13, tAgSW13 = cpasync.tma_partition(tma_sw13, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(thr_mma.partition_A(gSW13), 0, 3))
        tBsSA1, tBgSA1 = cpasync.tma_partition(tma_sa1, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(thr_mma_sfb.partition_B(gSA1), 0, 3))
        tAsSW13, tAgSW13 = cute.filter_zeros(tAsSW13), cute.filter_zeros(tAgSW13)
        tBsSA1, tBgSA1 = cute.filter_zeros(tBsSA1), cute.filter_zeros(tBgSA1)

        # FC2 TMA partitions (full 64-row + row-bounded 8/16/32-row)
        gW2 = cute.local_tile(mW2_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gDQ = cute.local_tile(mDQ_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gDQ_8 = cute.local_tile(mDQ_8_nkl, (8, 128), (None, None, None))
        gDQ_16 = cute.local_tile(mDQ_16_nkl, (16, 128), (None, None, None))
        gDQ_32 = cute.local_tile(mDQ_32_nkl, (32, 128), (None, None, None))
        gSW2 = cute.local_tile(mSW2_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSD = cute.local_tile(mSD_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        tAsW2, tAgW2 = cpasync.tma_partition(tma_w2, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(thr_mma.partition_A(gW2), 0, 3))
        tBsDQ, tBgDQ = cpasync.tma_partition(tma_dq, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(thr_mma.partition_B(gDQ), 0, 3))
        tBsDQ_8, tBgDQ_8 = cpasync.tma_partition(tma_dq_8, 0, b_cta_layout, cute.group_modes(sB_8, 0, 3), cute.group_modes(thr_mma_n8.partition_B(gDQ_8), 0, 3))
        tBsDQ_16, tBgDQ_16 = cpasync.tma_partition(tma_dq_16, 0, b_cta_layout, cute.group_modes(sB_16, 0, 3), cute.group_modes(thr_mma_n16.partition_B(gDQ_16), 0, 3))
        tBsDQ_32, tBgDQ_32 = cpasync.tma_partition(tma_dq_32, 0, b_cta_layout, cute.group_modes(sB_32, 0, 3), cute.group_modes(thr_mma_n32.partition_B(gDQ_32), 0, 3))
        tAsSW2, tAgSW2 = cpasync.tma_partition(tma_sw2, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(thr_mma.partition_A(gSW2), 0, 3))
        tBsSD, tBgSD = cpasync.tma_partition(tma_sd, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(thr_mma_sfb.partition_B(gSD), 0, 3))
        tAsSW2, tAgSW2 = cute.filter_zeros(tAsSW2), cute.filter_zeros(tAgSW2)
        tBsSD, tBgSD = cute.filter_zeros(tBsSD), cute.filter_zeros(tBgSD)

        gC_dummy = cute.local_tile(mC_dummy, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
        tCgC_dummy = thr_mma.partition_C(gC_dummy)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        t1 = cute.arch.make_warp_uniform((I << Int32(1)) >> Int32(7))
        t2 = cute.arch.make_warp_uniform(H >> Int32(7))
        k1 = cute.arch.make_warp_uniform(H >> Int32(7))
        k2 = cute.arch.make_warp_uniform(I >> Int32(7))

        # Wait for prior grid AFTER all 14 TMA partitions & tensor layouts are set up!
        if pdl != Int32(0):
            griddepcontrol_wait()

        # =====================================================================
        # Dedicated Scheduler Warp (Warp 6): 2-stage lookahead behind TMA!
        #   - FC1-first work queue, including the first draw. Never reserve work for a
        #     blockIdx: an FC2 waiter can otherwise occupy the last SM in a green stream
        #     while its FC1 producer is still waiting to be scheduled.
        #   - fso_wait_deferred_draw: holds Round-2 draw on unready Round-1 FC2 CTAs
        #     so finishing FC1 CTAs immediately claim remaining FC2 tiles
        #   - Zero mBlk0[expert] load in slot mode when blocks_total == live_entries
        #   - Register tile cache (mTiles[0..7] + prev_item) & L2 panel-0 prefetch
        # =====================================================================
        if warp_idx == self.sched_warp_id:
            # Overlap the first ticket with the independent routing loads below. A ticket
            # represents one tile or an aligned pair; only resident CTAs can claim one.
            first_ticket = Int32(0)
            if lane == Int32(0):
                first_ticket = _atom_add_relaxed_gpu_s32(mSched.iterator, Int32(1))
            live_entries = Int32(0)
            unit_blk = Int32(0)
            tile_lane0 = Int32(-1)
            tile_lane1 = Int32(-1)
            tile_lane2 = Int32(0)
            tile_lane3 = Int32(0)
            tile_lane4 = Int32(0)
            tile_lane5 = Int32(0)
            tile_lane6 = Int32(0)
            tile_lane7 = Int32(0)
            tiles_cached = Boolean(0)
            if list_mode != Int32(0):
                # Parallel 1-hop preload of mTiles[0..31] alongside mTiles[tiles_cap]!
                if lane < tiles_cap:
                    tile_lane0 = mTiles[lane]
                live_entries = cute.arch.make_warp_uniform(mTiles[tiles_cap])
                if live_entries <= Int32(32):
                    tiles_cached = Boolean(1)
            else:
                # Parallel 1-hop preload of packed slot facts[0..63] alongside mBlk0[G]!
                fact_cap = max_active if max_active < G else G
                if lane < fact_cap:
                    tile_lane0 = mSched[Int32(2) + G + lane]
                if lane + Int32(32) < fact_cap:
                    tile_lane1 = mSched[Int32(2) + G + lane + Int32(32)]
                cand_raw = cute.arch.make_warp_uniform(mBlk0[G])
                cand = cand_raw
                if cand > fact_cap:
                    cand = fact_cap
                if cand <= Int32(0):
                    live_entries = Int32(0)
                elif cand <= Int32(64):
                    live_entries = cute.arch.make_warp_uniform(
                        _popc_ballot_ne_neg1(tile_lane0) + _popc_ballot_ne_neg1(tile_lane1)
                    )
                    if cand_raw == live_entries:
                        unit_blk = Int32(1)
                    tiles_cached = Boolean(1)
                elif cute.arch.make_warp_uniform(mSched[Int32(2) + G + cand - Int32(1)]) != Int32(-1):
                    live_entries = cand
                    if cand_raw == cand:
                        unit_blk = Int32(1)
                else:
                    lo = Int32(0)
                    hi = cand - Int32(1)
                    while lo < hi:
                        mid = (lo + hi) >> Int32(1)
                        if cute.arch.make_warp_uniform(mSched[Int32(2) + G + mid]) != Int32(-1):
                            lo = mid + Int32(1)
                        else:
                            hi = mid
                    live_entries = lo

            d1 = cute.arch.make_warp_uniform(live_entries * t1)
            d_total = cute.arch.make_warp_uniform(d1 + live_entries * t2)
            use_pair = Int32(0)
            if (
                d_total >= Int32(14) * Int32(gdimx)
                and (t1 & Int32(1)) == Int32(0)
                and (t2 & Int32(1)) == Int32(0)
            ):
                use_pair = Int32(1)
            step = Int32(2) if use_pair != Int32(0) else Int32(1)
            # Both t1 and t2 are even for pairs, so no ticket crosses an FC1/FC2
            # boundary. The grid size only informs the small-tail load-balancing hint.
            ticket_limit = cute.arch.make_warp_uniform(d_total >> use_pair)
            wave_tiles = cute.arch.make_warp_uniform(Int32(gdimx) * step)
            rem_tiles = cute.arch.make_warp_uniform(d_total - wave_tiles)
            hold_cap = d1 if d1 < wave_tiles else wave_tiles

            sq_idx = Int32(0)
            sq_phase = Int32(1)
            sq_pushed = Int32(0)
            is_first_draw = Boolean(1)
            prev_item_idx = Int32(-1)
            prev_ent = Int32(0)

            keep_going = Boolean(1)
            while keep_going:
                draw = Int32(0)
                if is_first_draw:
                    draw = cute.arch.make_warp_uniform(_shfl_idx_i32(first_ticket, Int32(0))) * step
                    is_first_draw = Boolean(0)
                elif rem_tiles <= Int32(0):
                    draw = d_total
                else:
                    if lane == Int32(0):
                        if _ld_relaxed_gpu_s32(mSched.iterator) >= ticket_limit:
                            draw = d_total
                        else:
                            draw = _atom_add_relaxed_gpu_s32(mSched.iterator, Int32(1)) * step
                    draw = cute.arch.make_warp_uniform(_shfl_idx_i32(draw, Int32(0)))

                if draw >= d_total:
                    keep_going = Boolean(0)
                else:
                    is_fc2 = Int32(1) if draw >= d1 else Int32(0)
                    item_idx = Int32(0)
                    w_m_tile = Int32(0)
                    if is_fc2 == Int32(0):
                        item_idx, w_m_tile = _fast_divmod_pos(draw, t1)
                    else:
                        item_idx, w_m_tile = _fast_divmod_pos(draw - d1, t2)

                    expert = Int32(0)
                    tok_tile_q = Int32(0)
                    live_rows = Int32(0)
                    sched_word_idx = Int32(0)

                    if list_mode != Int32(0):
                        ent = Int32(0)
                        if item_idx == prev_item_idx:
                            ent = prev_ent
                        elif not tiles_cached or item_idx >= Int32(256):
                            ent = cute.arch.make_warp_uniform(mTiles[item_idx])
                        else:
                            sh_lane = item_idx & Int32(31)
                            bank = item_idx >> Int32(5)
                            reg_v = tile_lane0
                            if bank == Int32(1):
                                reg_v = tile_lane1
                            elif bank == Int32(2):
                                reg_v = tile_lane2
                            elif bank == Int32(3):
                                reg_v = tile_lane3
                            elif bank == Int32(4):
                                reg_v = tile_lane4
                            elif bank == Int32(5):
                                reg_v = tile_lane5
                            elif bank == Int32(6):
                                reg_v = tile_lane6
                            elif bank == Int32(7):
                                reg_v = tile_lane7
                            ent = cute.arch.make_warp_uniform(_shfl_idx_i32(reg_v, sh_lane))
                        prev_item_idx = item_idx
                        prev_ent = ent
                        tok_tile_q = ent & Int32(0x3FFF)
                        expert = (ent >> Int32(14)) & Int32(0x3FF)
                        live_rows = ((ent >> Int32(24)) & Int32(0x3F)) + Int32(1)
                        blk = tok_tile_q >> Int32(1)
                        sched_word_idx = Int32(2) + (G << Int32(1)) + blk
                    else:
                        fact = Int32(0)
                        if tiles_cached and item_idx < Int32(64):
                            sh_f = item_idx & Int32(31)
                            reg_f = tile_lane0 if item_idx < Int32(32) else tile_lane1
                            fact = cute.arch.make_warp_uniform(_shfl_idx_i32(reg_f, sh_f))
                        else:
                            fact = cute.arch.make_warp_uniform(mSched[Int32(2) + G + item_idx])
                        expert = fact & Int32(0xFFFF)
                        live_rows = (fact >> Int32(16)) & Int32(0xFFFF)
                        if fact == Int32(-1) or expert >= G:
                            expert = Int32(0)
                            live_rows = Int32(0)
                        elif live_rows > Int32(64):
                            live_rows = Int32(64)
                        blk = item_idx if unit_blk != Int32(0) else cute.arch.make_warp_uniform(mBlk0[expert])
                        tok_tile_q = blk << Int32(1)
                        sched_word_idx = Int32(2) + item_idx

                    fc1_ready = Int32(1)
                    if is_fc2 != Int32(0):
                        fc1_ready = Int32(0)
                        # On Round 1 (sq_pushed == 0), FC1 just launched so fc1_ready is 0 without stalling on mSched!
                        if sq_pushed > Int32(0):
                            if lane == Int32(0):
                                if list_mode != Int32(0):
                                    w_val0 = _ld_acquire_gpu_s32(mSched.iterator + sched_word_idx)
                                    target0 = ((w_val0 >> Int32(20)) & Int32(3)) * t1
                                    if (w_val0 & Int32(0xFFFFF)) >= target0:
                                        fc1_ready = Int32(1)
                                else:
                                    if _ld_acquire_gpu_s32(mSched.iterator + sched_word_idx) >= t1:
                                        fc1_ready = Int32(1)
                            fc1_ready = cute.arch.make_warp_uniform(_shfl_idx_i32(fc1_ready, Int32(0)))

                    # Push tile 0 of single or pair
                    rel0 = Int32(0) if (use_pair != Int32(0) or is_fc2 != Int32(0)) else Int32(1)
                    if sq_pushed >= Int32(self.Q_STAGES):
                        cute.arch.mbarrier_wait(sq_empty_ptr + sq_idx, sq_phase)
                    if lane == Int32(0):
                        base_s = sq_idx * Int32(self.META_STRIDE)
                        sSchedQ[base_s + Int32(0)] = w_m_tile
                        sSchedQ[base_s + Int32(1)] = expert
                        sSchedQ[base_s + Int32(2)] = tok_tile_q
                        sSchedQ[base_s + Int32(3)] = live_rows
                        sSchedQ[base_s + Int32(4)] = is_fc2
                        sSchedQ[base_s + Int32(5)] = sched_word_idx
                        sSchedQ[base_s + Int32(6)] = fc1_ready | (is_fc2 << Int32(1))
                        sSchedQ[base_s + Int32(7)] = rel0
                        cute.arch.mbarrier_arrive(sq_full_ptr + sq_idx)
                    sq_pushed = sq_pushed + Int32(1)
                    sq_idx = sq_idx + Int32(1)
                    if sq_idx == Int32(self.Q_STAGES):
                        sq_idx = Int32(0)
                        sq_phase = sq_phase ^ Int32(1)

                    # Cache remaining mTiles[32..255] into Warp 6 registers BEHIND Round-1 push when live_entries > 32!
                    if list_mode != Int32(0) and not tiles_cached:
                        if lane + Int32(32) < live_entries:
                            tile_lane1 = mTiles[lane + Int32(32)]
                        if rem_tiles > Int32(0):
                            if lane + Int32(64) < live_entries:
                                tile_lane2 = mTiles[lane + Int32(64)]
                            if lane + Int32(96) < live_entries:
                                tile_lane3 = mTiles[lane + Int32(96)]
                            if lane + Int32(128) < live_entries:
                                tile_lane4 = mTiles[lane + Int32(128)]
                            if lane + Int32(160) < live_entries:
                                tile_lane5 = mTiles[lane + Int32(160)]
                            if lane + Int32(192) < live_entries:
                                tile_lane6 = mTiles[lane + Int32(192)]
                            if lane + Int32(224) < live_entries:
                                tile_lane7 = mTiles[lane + Int32(224)]
                        tiles_cached = Boolean(1)

                    # L2 panel-0 weight prefetch for Round-2+ tiles while Warp 5 streams prior tile
                    if sq_pushed >= Int32(2):
                        if is_fc2 == Int32(0):
                            cute.prefetch(tma_w13, tAgW13[(None, w_m_tile, Int32(0), expert)])
                            cute.prefetch(tma_sw13, tAgSW13[(None, w_m_tile, Int32(0), expert)])
                        else:
                            cute.prefetch(tma_w2, tAgW2[(None, w_m_tile, Int32(0), expert)])
                            cute.prefetch(tma_sw2, tAgSW2[(None, w_m_tile, Int32(0), expert)])

                    if use_pair != Int32(0):
                        # Tile 1 of pair: adjacent panel, FC2 already ready+fenced by tile 0, FC1 releases +2!
                        rel1 = Int32(2) if is_fc2 == Int32(0) else Int32(0)
                        if sq_pushed >= Int32(self.Q_STAGES):
                            cute.arch.mbarrier_wait(sq_empty_ptr + sq_idx, sq_phase)
                        if lane == Int32(0):
                            base_s = sq_idx * Int32(self.META_STRIDE)
                            sSchedQ[base_s + Int32(0)] = w_m_tile + Int32(1)
                            sSchedQ[base_s + Int32(1)] = expert
                            sSchedQ[base_s + Int32(2)] = tok_tile_q
                            sSchedQ[base_s + Int32(3)] = live_rows
                            sSchedQ[base_s + Int32(4)] = is_fc2
                            sSchedQ[base_s + Int32(5)] = sched_word_idx
                            sSchedQ[base_s + Int32(6)] = Int32(1)  # ready=1, need_fence=0
                            sSchedQ[base_s + Int32(7)] = rel1
                            cute.arch.mbarrier_arrive(sq_full_ptr + sq_idx)
                        sq_pushed = sq_pushed + Int32(1)
                        sq_idx = sq_idx + Int32(1)
                        if sq_idx == Int32(self.Q_STAGES):
                            sq_idx = Int32(0)
                            sq_phase = sq_phase ^ Int32(1)
                    elif (
                        sq_pushed == Int32(1)
                        and rem_tiles > Int32(0)
                        and rem_tiles <= hold_cap
                        and is_fc2 != Int32(0)
                        and fc1_ready == Int32(0)
                    ):
                        # fso_wait_deferred_draw: hold Round-2 draw ONLY while unclaimed Round-2 tiles
                        # remain AND FC1 is unready (early break saves 1.0-2.5 us/layer on M=1 & *_L1!).
                        _wait_deferred_draw_or_exhausted(
                            mSched, sched_word_idx, t1, ticket_limit, list_mode, lane
                        )

            # Exit sentinel to TMA warp
            if sq_pushed >= Int32(self.Q_STAGES):
                cute.arch.mbarrier_wait(sq_empty_ptr + sq_idx, sq_phase)
            if lane == Int32(0):
                base_s = sq_idx * Int32(self.META_STRIDE)
                sSchedQ[base_s + Int32(1)] = Int32(-1)
                cute.arch.mbarrier_arrive(sq_full_ptr + sq_idx)

        # =====================================================================
        # TMA Load Warp (Warp 5): Pure TMA Feeder consuming sSchedQ -> sTileQ
        # =====================================================================
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            w_pol = _tma_l2_evict_first()
            x_pol = _tma_l2_evict_last()

            sq_idx = Int32(0)
            sq_phase = Int32(0)
            q_idx = Int32(0)
            q_phase = Int32(1)
            q_pushed = Int32(0)

            tma_running = Boolean(1)
            while tma_running:
                cute.arch.mbarrier_wait(sq_full_ptr + sq_idx, sq_phase)
                base_s = sq_idx * Int32(self.META_STRIDE)
                w_m_tile = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(0)])
                expert = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(1)])
                tok_tile_q = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(2)])
                live_rows = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(3)])
                is_fc2 = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(4)])
                sched_word_idx = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(5)])
                flags = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(6)])
                rel_inc = cute.arch.make_warp_uniform(sSchedQ[base_s + Int32(7)])
                cute.arch.sync_warp()
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive(sq_empty_ptr + sq_idx)
                sq_idx = sq_idx + Int32(1)
                if sq_idx == Int32(self.Q_STAGES):
                    sq_idx = Int32(0)
                    sq_phase = sq_phase ^ Int32(1)

                if expert < Int32(0):
                    tma_running = Boolean(0)
                else:
                    fc1_ready = flags & Int32(1)
                    need_fence = (flags >> Int32(1)) & Int32(1)
                    sfb_n = tok_tile_q >> Int32(1)
                    row_tier = Int32(3)
                    stage_tx = Int32(self.base_tma_bytes + 8192)
                    if live_rows <= Int32(8):
                        row_tier = Int32(0)
                        stage_tx = Int32(self.base_tma_bytes + 1024)
                    elif live_rows <= Int32(16):
                        row_tier = Int32(1)
                        stage_tx = Int32(self.base_tma_bytes + 2048)
                    elif live_rows <= Int32(32):
                        row_tier = Int32(2)
                        stage_tx = Int32(self.base_tma_bytes + 4096)

                    if is_fc2 == Int32(0):
                        if q_pushed >= Int32(self.Q_STAGES):
                            cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
                        if lane == Int32(0):
                            base_q = q_idx * Int32(self.META_STRIDE)
                            sTileQ[base_q + Int32(0)] = w_m_tile
                            sTileQ[base_q + Int32(1)] = expert
                            sTileQ[base_q + Int32(2)] = tok_tile_q
                            sTileQ[base_q + Int32(3)] = live_rows
                            sTileQ[base_q + Int32(4)] = Int32(0)
                            sTileQ[base_q + Int32(5)] = sched_word_idx
                            sTileQ[base_q + Int32(6)] = rel_inc
                            cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)
                        q_pushed = q_pushed + Int32(1)
                        q_idx = q_idx + Int32(1)
                        if q_idx == Int32(self.Q_STAGES):
                            q_idx = Int32(0)
                            q_phase = q_phase ^ Int32(1)

                        tAgW_s = tAgW13[(None, w_m_tile, None, expert)]
                        tBgA8_s = tBgA1_8[(None, tok_tile_q << Int32(3), None, Int32(0))]
                        tBgA16_s = tBgA1_16[(None, tok_tile_q << Int32(2), None, Int32(0))]
                        tBgA32_s = tBgA1_32[(None, tok_tile_q << Int32(1), None, Int32(0))]
                        tBgA_s = tBgA1[(None, tok_tile_q, None, Int32(0))]
                        tAgSW_s = tAgSW13[(None, w_m_tile, None, expert)]
                        tBgSA_s = tBgSA1[(None, sfb_n, None, Int32(0))]

                        ab_producer_state.reset_count()
                        peek = Boolean(1)
                        if ab_producer_state.count < k1:
                            peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                        for _kb in cutlass.range(0, k1, 1, unroll=1):
                            ab_pipeline.producer_acquire(ab_producer_state, peek, expected_tx=stage_tx)
                            kb = ab_producer_state.count
                            st = ab_producer_state.index
                            bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                            cute.copy(tma_w13, tAgW_s[(None, kb)], tAsW13[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                            if row_tier == Int32(0):
                                cute.copy(tma_a1_8, tBgA8_s[(None, kb)], tBsA1_8[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            elif row_tier == Int32(1):
                                cute.copy(tma_a1_16, tBgA16_s[(None, kb)], tBsA1_16[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            elif row_tier == Int32(2):
                                cute.copy(tma_a1_32, tBgA32_s[(None, kb)], tBsA1_32[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            else:
                                cute.copy(tma_a1, tBgA_s[(None, kb)], tBsA1[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            cute.copy(tma_sw13, tAgSW_s[(None, kb)], tAsSW13[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                            cute.copy(tma_sa1, tBgSA_s[(None, kb)], tBsSA1[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                            ab_producer_state.advance()
                            peek = Boolean(1)
                            if ab_producer_state.count < k1:
                                peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                    else:
                        tAgW_s = tAgW2[(None, w_m_tile, None, expert)]
                        tAgSW_s = tAgSW2[(None, w_m_tile, None, expert)]
                        tBgDQ8_s = tBgDQ_8[(None, tok_tile_q << Int32(3), None, Int32(0))]
                        tBgDQ16_s = tBgDQ_16[(None, tok_tile_q << Int32(2), None, Int32(0))]
                        tBgDQ32_s = tBgDQ_32[(None, tok_tile_q << Int32(1), None, Int32(0))]
                        tBgDQ_s = tBgDQ[(None, tok_tile_q, None, Int32(0))]
                        tBgSA_s = tBgSD[(None, sfb_n, None, Int32(0))]

                        if fc1_ready == Int32(0) and k2 <= Int32(self.num_ab_stage):
                            wf_state = ab_producer_state.clone()
                            wf_state.reset_count()
                            peek_wf = Boolean(1)
                            if wf_state.count < k2:
                                peek_wf = ab_pipeline.producer_try_acquire(wf_state)
                            for _kb in cutlass.range(0, k2, 1, unroll=1):
                                ab_pipeline.producer_acquire(wf_state, peek_wf, expected_tx=stage_tx)
                                kb = wf_state.count
                                st = wf_state.index
                                bar = ab_pipeline.producer_get_barrier(wf_state)
                                cute.copy(tma_w2, tAgW_s[(None, kb)], tAsW2[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                                cute.copy(tma_sw2, tAgSW_s[(None, kb)], tAsSW2[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                                wf_state.advance()
                                peek_wf = Boolean(1)
                                if wf_state.count < k2:
                                    peek_wf = ab_pipeline.producer_try_acquire(wf_state)

                            # Push sTileQ BEFORE _wait_fc1_done so MMA Warp 4 sets up TMEM/sEpiMeta during wait!
                            if q_pushed >= Int32(self.Q_STAGES):
                                cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
                            if lane == Int32(0):
                                base_q = q_idx * Int32(self.META_STRIDE)
                                sTileQ[base_q + Int32(0)] = w_m_tile
                                sTileQ[base_q + Int32(1)] = expert
                                sTileQ[base_q + Int32(2)] = tok_tile_q
                                sTileQ[base_q + Int32(3)] = live_rows
                                sTileQ[base_q + Int32(4)] = Int32(1)
                                sTileQ[base_q + Int32(5)] = sched_word_idx
                                sTileQ[base_q + Int32(6)] = Int32(0)
                                cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)
                            q_pushed = q_pushed + Int32(1)
                            q_idx = q_idx + Int32(1)
                            if q_idx == Int32(self.Q_STAGES):
                                q_idx = Int32(0)
                                q_phase = q_phase ^ Int32(1)

                            _wait_fc1_done(mSched, sched_word_idx, t1, list_mode, lane)
                            _fence_proxy_async_global()

                            ab_producer_state.reset_count()
                            for _kb in cutlass.range(0, k2, 1, unroll=1):
                                kb = ab_producer_state.count
                                st = ab_producer_state.index
                                bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                                if row_tier == Int32(0):
                                    cute.copy(tma_dq_8, tBgDQ8_s[(None, kb)], tBsDQ_8[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                elif row_tier == Int32(1):
                                    cute.copy(tma_dq_16, tBgDQ16_s[(None, kb)], tBsDQ_16[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                elif row_tier == Int32(2):
                                    cute.copy(tma_dq_32, tBgDQ32_s[(None, kb)], tBsDQ_32[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                else:
                                    cute.copy(tma_dq, tBgDQ_s[(None, kb)], tBsDQ[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                cute.copy(tma_sd, tBgSA_s[(None, kb)], tBsSD[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                ab_producer_state.advance()
                        else:
                            if fc1_ready == Int32(0):
                                cute.prefetch(tma_w2, tAgW_s[(None, Int32(0))])
                                cute.prefetch(tma_sw2, tAgSW_s[(None, Int32(0))])
                                _wait_fc1_done(mSched, sched_word_idx, t1, list_mode, lane)
                            if need_fence != Int32(0) or fc1_ready == Int32(0):
                                _fence_proxy_async_global()

                            if q_pushed >= Int32(self.Q_STAGES):
                                cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
                            if lane == Int32(0):
                                base_q = q_idx * Int32(self.META_STRIDE)
                                sTileQ[base_q + Int32(0)] = w_m_tile
                                sTileQ[base_q + Int32(1)] = expert
                                sTileQ[base_q + Int32(2)] = tok_tile_q
                                sTileQ[base_q + Int32(3)] = live_rows
                                sTileQ[base_q + Int32(4)] = Int32(1)
                                sTileQ[base_q + Int32(5)] = sched_word_idx
                                sTileQ[base_q + Int32(6)] = Int32(0)
                                cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)
                            q_pushed = q_pushed + Int32(1)
                            q_idx = q_idx + Int32(1)
                            if q_idx == Int32(self.Q_STAGES):
                                q_idx = Int32(0)
                                q_phase = q_phase ^ Int32(1)

                            ab_producer_state.reset_count()
                            peek = Boolean(1)
                            if ab_producer_state.count < k2:
                                peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                            for _kb in cutlass.range(0, k2, 1, unroll=1):
                                ab_pipeline.producer_acquire(ab_producer_state, peek, expected_tx=stage_tx)
                                kb = ab_producer_state.count
                                st = ab_producer_state.index
                                bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                                cute.copy(tma_w2, tAgW_s[(None, kb)], tAsW2[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                                if row_tier == Int32(0):
                                    cute.copy(tma_dq_8, tBgDQ8_s[(None, kb)], tBsDQ_8[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                elif row_tier == Int32(1):
                                    cute.copy(tma_dq_16, tBgDQ16_s[(None, kb)], tBsDQ_16[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                elif row_tier == Int32(2):
                                    cute.copy(tma_dq_32, tBgDQ32_s[(None, kb)], tBsDQ_32[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                else:
                                    cute.copy(tma_dq, tBgDQ_s[(None, kb)], tBsDQ[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                cute.copy(tma_sw2, tAgSW_s[(None, kb)], tAsSW2[(None, st)], tma_bar_ptr=bar, cache_policy=w_pol)
                                cute.copy(tma_sd, tBgSA_s[(None, kb)], tBsSD[(None, st)], tma_bar_ptr=bar, cache_policy=x_pol)
                                ab_producer_state.advance()
                                peek = Boolean(1)
                                if ab_producer_state.count < k2:
                                    peek = ab_pipeline.producer_try_acquire(ab_producer_state)

            # Exit sentinel to MMA warp
            if q_pushed >= Int32(self.Q_STAGES):
                cute.arch.mbarrier_wait(tq_empty_ptr + q_idx, q_phase)
            if lane == Int32(0):
                base_q = q_idx * Int32(self.META_STRIDE)
                sTileQ[base_q + Int32(1)] = Int32(-1)
                cute.arch.mbarrier_arrive(tq_full_ptr + q_idx)

            if pdl != Int32(0):
                griddepcontrol_launch_dependents()
            ab_pipeline.producer_tail(ab_producer_state)

            # All Warp 6s & Warp 5s and all FC1 epilogues have completed before all Warp 5s reach
            # this point; reset mSched in Warp 5 in parallel with the last FC2 MMA & Epilogue!
            done_prev = Int32(0)
            if lane == Int32(0):
                done_prev = _atom_add_acq_rel_gpu_s32(mSched.iterator + Int32(1), Int32(1))
            done_prev = cute.arch.make_warp_uniform(_shfl_idx_i32(done_prev, Int32(0)))
            if done_prev == Int32(gdimx) - Int32(1):
                if list_mode != Int32(0):
                    blk_base = Int32(2) + (G << Int32(1))
                    num_blks = cute.arch.make_warp_uniform(mBlk0[G])
                    b = lane
                    while b < num_blks:
                        w_idx = blk_base + b
                        w_old = mSched[w_idx]
                        mSched[w_idx] = (w_old >> Int32(20)) << Int32(20)
                        b = b + Int32(32)
                else:
                    n_rst = cute.arch.make_warp_uniform(mBlk0[G])
                    if n_rst > max_active:
                        n_rst = max_active
                    if n_rst > G:
                        n_rst = G
                    i = lane
                    while i < n_rst:
                        mSched[Int32(2) + i] = Int32(0)
                        i = i + Int32(32)
                if lane == Int32(0):
                    mSched[Int32(0)] = Int32(0)
                    mSched[Int32(1)] = Int32(0)

        # =====================================================================
        # MMA Warp (Warp 4)
        # =====================================================================
        if warp_idx == self.mma_warp_id:
            cute.arch.barrier(barrier_id=self.tmem_alloc_sync_bar_id, number_of_threads=self.threads_per_cta - 64)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.sf_dtype)
            tCtSFA = cute.make_tensor(
                sfa_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_smem_layout_staged, (None, None, None, 0))
                ),
            )
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols, dtype=self.sf_dtype
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            num_kphases = cute.size(tCrA, mode=[2])

            q_idx = Int32(0)
            q_phase = Int32(0)
            mma_running = Boolean(1)
            while mma_running:
                cute.arch.mbarrier_wait(tq_full_ptr + q_idx, q_phase)
                base_q = q_idx * Int32(self.META_STRIDE)
                w_m_tile = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(0)])
                expert = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(1)])
                tok_tile_q = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(2)])
                live_rows = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(3)])
                is_fc2 = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(4)])
                sched_word_idx = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(5)])
                rel_inc = cute.arch.make_warp_uniform(sTileQ[base_q + Int32(6)])
                cute.arch.sync_warp()
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive(tq_empty_ptr + q_idx)
                q_idx = q_idx + Int32(1)
                if q_idx == Int32(self.Q_STAGES):
                    q_idx = Int32(0)
                    q_phase = q_phase ^ Int32(1)

                acc_pipeline.producer_acquire(acc_producer_state)
                if lane == Int32(0):
                    base_e = acc_producer_state.index * Int32(self.META_STRIDE)
                    sEpiMeta[base_e + Int32(0)] = w_m_tile
                    sEpiMeta[base_e + Int32(1)] = expert
                    sEpiMeta[base_e + Int32(2)] = tok_tile_q
                    sEpiMeta[base_e + Int32(3)] = live_rows
                    sEpiMeta[base_e + Int32(4)] = is_fc2
                    sEpiMeta[base_e + Int32(5)] = sched_word_idx
                    sEpiMeta[base_e + Int32(6)] = rel_inc

                if expert < Int32(0):
                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    mma_running = Boolean(0)
                else:
                    k_cnt = k2 if is_fc2 != Int32(0) else k1
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    sfb_off = (tok_tile_q & Int32(1)) << Int32(1)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + sfb_off,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)

                    ab_consumer_state.reset_count()
                    peek = Boolean(1)
                    if ab_consumer_state.count < k_cnt:
                        peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _kb in cutlass.range(0, k_cnt, 1, unroll=1):
                        ab_pipeline.consumer_wait(ab_consumer_state, peek)
                        s2t_stage = (None, None, None, None, ab_consumer_state.index)
                        cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[s2t_stage], tCtSFA_s2t)
                        cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[s2t_stage], tCtSFB_s2t)
                        for kp in cutlass.range_constexpr(num_kphases):
                            kcoord = (None, None, kp, ab_consumer_state.index)
                            sf_coord = (None, None, kp)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_coord].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_mma[sf_coord].iterator)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kcoord], tCrB[kcoord], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_consumer_state)
                        ab_consumer_state.advance()
                        peek = Boolean(1)
                        if ab_consumer_state.count < k_cnt:
                            peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()

            acc_pipeline.producer_tail(acc_producer_state)

        # =====================================================================
        # Epilogue Warps (Warps 0..3 = 128 threads):
        #   - lim >= 16: sEpi SMEM-transpose -> 16B STG.128 (8x/32x fewer STG!)
        #   - lim <  16: direct pointer-increment store (zero extra bar.sync!)
        #   - FC1 release: fire-and-forget red.release.gpu on pair/tile end!
        # =====================================================================
        if warp_idx < self.mma_warp_id:
            epilog_threads = 32 * len(self.epilog_warp_id)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(self.num_tmem_alloc_cols, tmem_holding_buf, is_two_cta=False)
            cute.arch.barrier(barrier_id=self.tmem_alloc_sync_bar_id, number_of_threads=self.threads_per_cta - 64)
            # Cooperatively warm the first FC1 panels in L2. This is only a prefetch;
            # the CTA that consumes a panel is determined by the ticket queue.
            if list_mode != Int32(0) and tiles_cap > Int32(512) and warp_idx == self.epilog_warp_id[0]:
                first_slot, panel_pf = _fast_divmod_pos(Int32(bidx), t1)
                if first_slot < tiles_cap:
                    l_pf = cute.arch.make_warp_uniform(mTiles[tiles_cap])
                    ent_pf = cute.arch.make_warp_uniform(mTiles[first_slot])
                    if first_slot < l_pf and ent_pf != Int32(-1):
                        exp_pf = (ent_pf >> Int32(14)) & Int32(0x3FF)
                        if exp_pf < G and panel_pf < t1:
                            for kb_pf in cutlass.range(0, k1, 1, unroll=1):
                                cute.prefetch(tma_w13, tAgW13[(None, panel_pf, kb_pf, exp_pf)])
                                cute.prefetch(tma_sw13, tAgSW13[(None, panel_pf, kb_pf, exp_pf)])
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            epi_tidx = Int32(tidx)
            epi_warp = epi_tidx >> Int32(5)
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgC_dummy, epi_tile, False,
            )

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            num_kp_i = I >> Int32(7)
            h_i64 = Int64(H)
            i_i64 = Int64(I)
            h_u32 = Int64(H >> Int32(1))
            i_u32 = Int64(I >> Int32(2))
            mDN_u32_ptr = cute.recast_ptr(mDN_u16.iterator, dtype=Uint32)
            mDN_u32 = cute.make_tensor(mDN_u32_ptr, cute.make_layout((cute.size(mDN_u16) >> 1,)))
            mDQ_u32_ptr = cute.recast_ptr(mDQ_u8.iterator, dtype=Uint32)
            mDQ_u32 = cute.make_tensor(mDQ_u32_ptr, cute.make_layout((cute.size(mDQ_u8) >> 2,)))
            dn_ok16 = (Int64(mDN_u16.iterator.toint()) & Int64(15)) == Int64(0)
            dn_ok4 = (Int64(mDN_u16.iterator.toint()) & Int64(3)) == Int64(0)
            dq_ok4 = (Int64(mDQ_u8.iterator.toint()) & Int64(3)) == Int64(0)
            is_gate = (epi_tidx & Int32(1)) == Int32(0)
            j_local = epi_tidx >> Int32(1)
            stores_sf = (epi_warp & Int32(1)) == Int32(0)
            partner_warp = epi_warp ^ Int32(1)
            fc2_rg = epi_tidx >> Int32(4)
            fc2_cv4 = epi_tidx & Int32(15)
            fc1_rout = epi_tidx >> Int32(2)
            fc1_cv4 = epi_tidx & Int32(3)

            epi_running = Boolean(1)
            while epi_running:
                acc_pipeline.consumer_wait(acc_consumer_state)
                base_e = acc_consumer_state.index * Int32(self.META_STRIDE)
                w_m_tile = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(0)])
                expert = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(1)])
                tok_tile_q = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(2)])
                live_rows = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(3)])
                is_fc2 = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(4)])
                sched_word_idx = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(5)])
                rel_inc = cute.arch.make_warp_uniform(sEpiMeta[base_e + Int32(6)])

                if expert < Int32(0):
                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    epi_running = Boolean(0)
                else:
                    tTR_tAcc = cute.group_modes(
                        tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)], 3, 5
                    )
                    w_row = w_m_tile * Int32(128) + epi_tidx
                    tok_row_base = tok_tile_q << Int32(6)

                    if is_fc2 != Int32(0):
                        for sub in cutlass.range_constexpr(2):
                            c0 = Int32(sub * 32)
                            if c0 < live_rows:
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                                lim = live_rows - c0
                                if lim > Int32(32):
                                    lim = Int32(32)
                                if lim == Int32(1):
                                    if dn_ok16:
                                        v_p0 = _bf16x2_pack_f32(tTR_rAcc[0], _shfl_xor_f32(tTR_rAcc[0], Int32(1)))
                                        v_p1 = Uint32(_shfl_xor_i32(Int32(v_p0), Int32(2)))
                                        v_p2 = Uint32(_shfl_xor_i32(Int32(v_p0), Int32(4)))
                                        v_p3 = Uint32(_shfl_xor_i32(Int32(v_p0), Int32(6)))
                                        if (epi_tidx & Int32(7)) == Int32(0):
                                            _st_global_v4_u32(
                                                mDN_u32_ptr + Int64(tok_row_base + c0) * h_u32 + Int64(w_row >> Int32(1)),
                                                v_p0, v_p1, v_p2, v_p3,
                                            )
                                    elif dn_ok4:
                                        v_pair = _bf16x2_pack_f32(tTR_rAcc[0], _shfl_xor_f32(tTR_rAcc[0], Int32(1)))
                                        if is_gate:
                                            mDN_u32[Int64(tok_row_base + c0) * h_u32 + Int64(w_row >> Int32(1))] = v_pair
                                    else:
                                        mDN_u16[Int64(tok_row_base + c0) * h_i64 + Int64(w_row)] = _bf16_u16_from_f32(tTR_rAcc[0])
                                elif lim >= Int32(16) and dn_ok16:
                                    for blk8 in cutlass.range_constexpr(4):
                                        if Int32(blk8 * 8) < lim:
                                            for off in cutlass.range_constexpr(8):
                                                t = blk8 * 8 + off
                                                if Int32(t) < lim:
                                                    sEpi_u16[Int32(t * 136) + epi_tidx] = _bf16_u16_from_f32(tTR_rAcc[t])
                                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                                    col_u32 = Int64((w_m_tile << Int32(6)) + (fc2_cv4 << Int32(2)))
                                    for step4 in cutlass.range_constexpr(4):
                                        rr = Int32(step4 * 8) + fc2_rg
                                        if rr < lim:
                                            sb = rr * Int32(68) + (fc2_cv4 << Int32(2))
                                            g_off = Int64(tok_row_base + c0 + rr) * h_u32 + col_u32
                                            _st_global_v4_u32(
                                                mDN_u32_ptr + g_off,
                                                sEpi_u32[sb],
                                                sEpi_u32[sb + Int32(1)],
                                                sEpi_u32[sb + Int32(2)],
                                                sEpi_u32[sb + Int32(3)],
                                            )
                                    if cutlass.const_expr(sub == 0):
                                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                                else:
                                    dst_idx = Int64(tok_row_base + c0) * h_i64 + Int64(w_row)
                                    for blk8 in cutlass.range_constexpr(4):
                                        if Int32(blk8 * 8) < lim:
                                            for off in cutlass.range_constexpr(8):
                                                t = blk8 * 8 + off
                                                if Int32(t) < lim:
                                                    mDN_u16[dst_idx] = _bf16_u16_from_f32(tTR_rAcc[t])
                                                    dst_idx = dst_idx + h_i64
                        cute.arch.fence_view_async_tmem_load()
                        if live_rows >= Int32(16) and dn_ok16:
                            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()
                    else:
                        j = w_row >> Int32(1)
                        jb = j & Int32(-32)
                        kp = jb >> Int32(7)
                        sf_byte = (jb >> Int32(5)) & Int32(3)
                        for sub in cutlass.range_constexpr(2):
                            c0 = Int32(sub * 32)
                            if c0 < live_rows:
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                                lim = live_rows - c0
                                if lim > Int32(32):
                                    lim = Int32(32)
                                if lim == Int32(1):
                                    mine0 = tTR_rAcc[0]
                                    other0 = _shfl_xor_f32(mine0, Int32(1))
                                    g0 = mine0 if is_gate else other0
                                    u0 = other0 if is_gate else mine0
                                    v0 = mul_rn_f32(_silu_tanh_f32(g0), u0)
                                    a0 = _redux_max_nonneg_f32(fabs_f32(v0))
                                    if lane == Int32(0):
                                        sAmax[epi_warp * Int32(32)] = a0
                                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                                    ax0 = fmax_f32(sAmax[epi_warp * Int32(32)], sAmax[partner_warp * Int32(32)])
                                    ax0 = fmax_f32(ax0, Float32(0.0) if cutlass.const_expr(self.fp4_weights) else Float32(1e-10))
                                    qs0, byte0, _ = e8m0_from_amax_ue8m0(ax0, allow_min_scale=self.fp4_weights)
                                    if stores_sf and lane == Int32(0):
                                        word0 = _sm100_atom_word_index(tok_row_base + c0, kp, num_kp_i)
                                        mSD_u8[word0 * Int64(4) + Int64(sf_byte)] = Uint8(Int32(byte0))
                                    if dq_ok4:
                                        q_f0 = mul_rn_f32(v0, qs0)
                                        q_f1 = _shfl_xor_f32(q_f0, Int32(2))
                                        q_f2 = _shfl_xor_f32(q_f0, Int32(4))
                                        q_f3 = _shfl_xor_f32(q_f0, Int32(6))
                                        if (epi_tidx & Int32(7)) == Int32(0):
                                            mDQ_u32[Int64(tok_row_base + c0) * i_u32 + Int64(j >> Int32(2))] = fp8x4_from_floats(
                                                q_f0, q_f1, q_f2, q_f3
                                            )
                                    elif is_gate:
                                        mDQ_u8[Int64(tok_row_base + c0) * i_i64 + Int64(j)] = _fp8_from_float(mul_rn_f32(v0, qs0))
                                else:
                                    for blk8 in cutlass.range_constexpr(4):
                                        if Int32(blk8 * 8) < lim:
                                            for off in cutlass.range_constexpr(8):
                                                t = blk8 * 8 + off
                                                if Int32(t) < lim:
                                                    mine = tTR_rAcc[t]
                                                    other = _shfl_xor_f32(mine, Int32(1))
                                                    g_v = mine if is_gate else other
                                                    u_v = other if is_gate else mine
                                                    v = mul_rn_f32(_silu_tanh_f32(g_v), u_v)
                                                    tTR_rAcc[t] = v
                                                    a = _redux_max_nonneg_f32(fabs_f32(v))
                                                    if lane == Int32(0):
                                                        sAmax[epi_warp * Int32(32) + Int32(t)] = a
                                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)

                                    ax = Float32(1.0)
                                    if lane < lim:
                                        ax = fmax_f32(
                                            sAmax[epi_warp * Int32(32) + lane],
                                            sAmax[partner_warp * Int32(32) + lane],
                                        )
                                    ax = fmax_f32(ax, Float32(0.0) if cutlass.const_expr(self.fp4_weights) else Float32(1e-10))
                                    qs_lane, byte_u32, _ = e8m0_from_amax_ue8m0(ax, allow_min_scale=self.fp4_weights)
                                    if stores_sf and lane < lim:
                                        word = _sm100_atom_word_index(tok_row_base + c0 + lane, kp, num_kp_i)
                                        mSD_u8[word * Int64(4) + Int64(sf_byte)] = Uint8(Int32(byte_u32))

                                    if lim >= Int32(16):
                                        for blk8 in cutlass.range_constexpr(4):
                                            if Int32(blk8 * 8) < lim:
                                                for off in cutlass.range_constexpr(8):
                                                    t = blk8 * 8 + off
                                                    if Int32(t) < lim:
                                                        qs = _shfl_idx_f32(qs_lane, Int32(t))
                                                        if is_gate:
                                                            sEpi_u8[Int32(t * 80) + j_local] = _fp8_from_float(mul_rn_f32(tTR_rAcc[t], qs))
                                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                                        if fc1_rout < lim:
                                            sb = fc1_rout * Int32(20) + (fc1_cv4 << Int32(2))
                                            g_off = Int64(tok_row_base + c0 + fc1_rout) * i_u32 + Int64((w_m_tile << Int32(4)) + (fc1_cv4 << Int32(2)))
                                            _st_global_v4_u32(
                                                mDQ_u32_ptr + g_off,
                                                sEpi_u32[sb],
                                                sEpi_u32[sb + Int32(1)],
                                                sEpi_u32[sb + Int32(2)],
                                                sEpi_u32[sb + Int32(3)],
                                            )
                                    else:
                                        dst_idx = Int64(tok_row_base + c0) * i_i64 + Int64(j)
                                        for blk8 in cutlass.range_constexpr(4):
                                            if Int32(blk8 * 8) < lim:
                                                for off in cutlass.range_constexpr(8):
                                                    t = blk8 * 8 + off
                                                    if Int32(t) < lim:
                                                        qs = _shfl_idx_f32(qs_lane, Int32(t))
                                                        if is_gate:
                                                            mDQ_u8[dst_idx] = _fp8_from_float(mul_rn_f32(tTR_rAcc[t], qs))
                                                        dst_idx = dst_idx + i_i64

                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
                        if rel_inc > Int32(0) and epi_tidx == Int32(0):
                            _red_add_release_gpu_u32(mSched.iterator + sched_word_idx, rel_inc)
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()

            if cutlass.const_expr(self.overlapping_accum):
                cute.arch.fence_view_async_tmem_load()
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            cute.arch.barrier(barrier_id=self.tmem_dealloc_sync_bar_id, number_of_threads=epilog_threads)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.dealloc_tmem(acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=False)


# =============================================================================
# 3. Sm100MoEPrefillGemm: Non-Swapped 128x128 & 128x256, NoSmem Direct Store
#    High-MFU prefill & pointer-array replacement (zero pointer arrays!)
#    Handles BOTH compact AND masked layouts, plain BF16 & fused SwiGLU.
# =============================================================================
class Sm100MoEPrefillGemm(_Sm100BlockScaledGemmCommon):
    """Non-swapped 128x{128,256} persistent grouped MXFP8 GEMM (plain BF16 or fused SwiGLU).

    Orientation:
      A  = Act [R, K] (compact) or [G, m_cap, K] (masked)  (TileM = 128 token rows)
      B  = W   [G, N_w, K]                                 (TileN = 128 or 256 weight rows)
      SFA = SA, SFB = SW (Sm1xx 128x4 atom layout)
    """

    MMA_INST_BITS_K = 256
    MMA_INST_TILE_K = 4

    def __init__(self, tile_n: int = 128, fused_swiglu: bool = False, enable_pdl: bool = True, fp4_weights: bool = False):
        assert tile_n in (128, 192, 256)
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.use_2cta_instrs = False
        self.cluster_shape_mn = (1, 1)
        self.tile_n = int(tile_n)
        self.mma_tiler = (128, self.tile_n, 1)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.occupancy = 1

        self.fused_swiglu = bool(fused_swiglu)
        self.enable_pdl = bool(enable_pdl)
        self.fp4_weights = bool(fp4_weights)
        self._fso_set_epilogue(None)
        self._fso_set_weights_first(False, None)

        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * 6

        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3
        self.cta_sync_bar_id = 4

        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = 512

    def _setup_attributes(self):
        self.b_smem_dtype = cutlass.Uint8 if self.fp4_weights else self.b_dtype
        self.mma_inst_shape_mnk = (128, self.tile_n, self.MMA_INST_BITS_K // 8)
        self.mma_inst_shape_mnk_sfb = (128, cute.round_up(self.tile_n, 128), self.mma_inst_shape_mnk[2])

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )
        self.mma_tiler = (128, self.tile_n, self.mma_inst_shape_mnk[2] * self.MMA_INST_TILE_K)
        self.mma_tiler_sfb = (128, self.mma_inst_shape_mnk_sfb[1], self.mma_inst_shape_mnk_sfb[2] * self.MMA_INST_TILE_K)
        self.cta_tile_shape_mnk = (128, self.tile_n, self.mma_tiler[2])
        self.cta_tile_shape_mnk_sfb = (128, self.mma_inst_shape_mnk_sfb[1], self.mma_tiler_sfb[2])

        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma_sfb.thr_id.shape,)
        )
        self.num_mcast_ctas_a = 1
        self.num_mcast_ctas_b = 1
        self.num_mcast_ctas_sfb = 1
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.is_sfb_mcast = False

        self.epi_tile = (128, 32)
        self.epi_tile_n = 32
        if self.tile_n == 128:
            self.num_acc_stage = 3  # 3 * 128 + 8 = 392 <= 512 TMEM cols
            self.num_ab_stage = 6
        elif self.tile_n == 192:
            self.num_acc_stage = 2
            self.num_ab_stage = 5
        else:
            self.num_acc_stage = 1
            self.num_ab_stage = 4
        self.num_c_stage = 0
        self.overlapping_accum = self.num_acc_stage == 1

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_smem_dtype, self.num_ab_stage,
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage,
        )

        self.num_sfa_tmem_cols = 4
        self.num_sfb_tmem_cols = cute.round_up(self.tile_n, 128) // 32
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = (
            self.tile_n * self.num_acc_stage
            if not self.overlapping_accum
            else self.tile_n * 2 - self.num_sf_tmem_cols
        )

    @cute.jit
    def aot_entry(
        self,
        mAct: cute.Tensor,          # 1-D fp8_e4m3fn ([R*K] compact or [G*m_cap*K] masked)
        mW: cute.Tensor,            # 1-D fp8_e4m3fn ([G*N_w*K])
        mSAct_u8: cute.Tensor,      # 1-D uint8 (Sm1xx atom scales)
        mSW_u8: cute.Tensor,        # 1-D uint8 (Sm1xx atom scales)
        mOut0: cute.Tensor,         # 1-D uint32 (plain bf16x2 D, 16B aligned) or uint32 (swiglu fp8x4 DQ)
        mOut1: cute.Tensor,         # 1-D uint16 (dummy [1] for plain, or SD_u16 for swiglu)
        mMaskedM: cute.Tensor,      # [G] int32
        mBlk0: cute.Tensor,         # [G+1] int32 (or dummy [1] if masked)
        N_w: Int32,
        K: Int32,
        G: Int32,
        a_rows: Int32,              # R (compact) or m_cap (masked)
        a_groups: Int32,            # 1 (compact) or G (masked)
        sf_a_m: Int64,              # R//128 (compact) or ceil_div(m_cap,128) (masked)
        m_cap: Int32,               # row capacity (clamps masked_m in masked mode)
        is_compact: Int32,
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        self.a_dtype = mAct.element_type
        self.b_dtype = cutlass.Float4E2M1FN if self.fp4_weights else mW.element_type
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.c_dtype = cutlass.BFloat16
        self.a_major_mode = tcgen05.OperandMajorMode.K
        self.b_major_mode = tcgen05.OperandMajorMode.K
        self.c_layout = utils.LayoutEnum.ROW_MAJOR
        self._setup_attributes()

        sf_nw = Int64(N_w >> Int32(7))
        sf_k = Int64(K >> Int32(7))
        g64 = Int64(G)
        ag64 = Int64(a_groups)

        a_tensor = cute.make_tensor(mAct.iterator, cute.make_ordered_layout((a_rows, K, a_groups), order=(1, 0, 2)))
        w_iter = cute.recast_ptr(mW.iterator, dtype=cutlass.Float4E2M1FN) if cutlass.const_expr(self.fp4_weights) else mW.iterator
        b_tensor = cute.make_tensor(w_iter, cute.make_ordered_layout((N_w, K, G), order=(1, 0, 2)))
        c_tensor = cute.make_tensor(
            cute.recast_ptr(mOut0.iterator, dtype=cutlass.BFloat16),
            cute.make_ordered_layout((128, self.tile_n, 1), order=(1, 0, 2)),
        )
        a_sf_rows = Int32(sf_a_m) << Int32(7)
        sfa_tensor = cute.make_tensor(
            cute.recast_ptr(mSAct_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((a_sf_rows, K, a_groups), 32),
        )
        sfb_tensor = cute.make_tensor(
            cute.recast_ptr(mSW_u8.iterator, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.tile_atom_to_shape_SF((N_w, K, G), 32),
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_shape_mnk[:2],
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mnk_sfb[:2],
        )

        a_smem_one = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a_tensor, a_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        a16_one = cute.make_composed_layout(
            self.a_smem_layout_staged.inner, 0,
            cute.make_layout((16, 128), stride=(128, 1)),
        )
        a32_one = cute.make_composed_layout(
            self.a_smem_layout_staged.inner, 0,
            cute.make_layout((32, 128), stride=(128, 1)),
        )
        a64_one = cute.make_composed_layout(
            self.a_smem_layout_staged.inner, 0,
            cute.make_layout((64, 128), stride=(128, 1)),
        )
        tma_atom_a16, tma_tensor_a16 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a_tensor, a16_one, (16, 128), 1,
        )
        tma_atom_a32, tma_tensor_a32 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a_tensor, a32_one, (32, 128), 1,
        )
        tma_atom_a64, tma_tensor_a64 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            a_tensor, a64_one, (64, 128), 1,
        )
        b_smem_one = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            b_tensor, b_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.Uint8 if cutlass.const_expr(self.fp4_weights) else None),
        )
        sfa_smem_one = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            sfa_tensor, sfa_smem_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        sfb_smem_one = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            sfb_tensor, sfb_smem_one, self.mma_tiler_sfb, tiled_mma_sfb, self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        if cutlass.const_expr(self.tile_n == 192):
            x_st = tma_tensor_sfb.stride[0][1]
            y_sh = cute.ceil_div(tma_tensor_sfb.shape[0][1], 4)
            new_shape = (
                (tma_tensor_sfb.shape[0][0], ((2, 2), y_sh)),
                tma_tensor_sfb.shape[1],
                tma_tensor_sfb.shape[2],
            )
            new_stride = (
                (tma_tensor_sfb.stride[0][0], ((x_st, x_st), 3 * x_st)),
                tma_tensor_sfb.stride[1],
                tma_tensor_sfb.stride[2],
            )
            tma_tensor_sfb = cute.make_tensor(
                tma_tensor_sfb.iterator, cute.make_layout(new_shape, stride=new_stride)
            )

        a_bytes = cute.size_in_bytes(self.a_dtype, a_smem_one)
        b_bytes = cute.size_in_bytes(self.b_dtype, b_smem_one)
        sfa_bytes = cute.size_in_bytes(self.sf_dtype, sfa_smem_one)
        sfb_bytes = cute.size_in_bytes(self.sf_dtype, sfb_smem_one)
        self.base_tma_bytes = b_bytes + sfa_bytes + sfb_bytes
        self.num_tma_load_bytes = a_bytes + self.base_tma_bytes
        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            sBlk0: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 1025], 16]
            sCnt: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 1024], 16]
            sEpi: cute.struct.Align[cute.struct.MemRange[Uint32, 4 * 32 * 16], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_smem_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        if pdl != Int32(0):
            self.kernel_prefill(
                tiled_mma, tiled_mma_sfb,
                tma_atom_a, tma_tensor_a,
                tma_atom_a16, tma_tensor_a16,
                tma_atom_a32, tma_tensor_a32,
                tma_atom_a64, tma_tensor_a64,
                tma_atom_b, tma_tensor_b,
                tma_atom_sfa, tma_tensor_sfa,
                tma_atom_sfb, tma_tensor_sfb,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mOut0, mOut1, mMaskedM, mBlk0,
                N_w, K, G, a_rows, m_cap, is_compact, pdl,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(1, 1, 1),
                smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
                min_blocks_per_mp=1,
                stream=stream,
                use_pdl=True,
            )
        else:
            self.kernel_prefill(
                tiled_mma, tiled_mma_sfb,
                tma_atom_a, tma_tensor_a,
                tma_atom_a16, tma_tensor_a16,
                tma_atom_a32, tma_tensor_a32,
                tma_atom_a64, tma_tensor_a64,
                tma_atom_b, tma_tensor_b,
                tma_atom_sfa, tma_tensor_sfa,
                tma_atom_sfb, tma_tensor_sfb,
                c_tensor,
                self.cluster_layout_vmnk, self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged, self.b_smem_layout_staged,
                self.sfa_smem_layout_staged, self.sfb_smem_layout_staged,
                self.epi_tile,
                mOut0, mOut1, mMaskedM, mBlk0,
                N_w, K, G, a_rows, m_cap, is_compact, pdl,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(1, 1, 1),
                smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
                min_blocks_per_mp=1,
                stream=stream,
                use_pdl=False,
            )

    @cute.kernel
    def kernel_prefill(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_a16: cute.CopyAtom,
        mA16_mkl: cute.Tensor,
        tma_atom_a32: cute.CopyAtom,
        mA32_mkl: cute.Tensor,
        tma_atom_a64: cute.CopyAtom,
        mA64_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        mC_dummy: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_tile: cute.Tile,
        mOut0: cute.Tensor,
        mOut1: cute.Tensor,
        mMaskedM: cute.Tensor,
        mBlk0: cute.Tensor,
        N_w: Int32,
        K: Int32,
        G: Int32,
        a_rows: Int32,
        m_cap: Int32,
        is_compact: Int32,
        pdl: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tidx, _, _ = cute.arch.thread_idx()

        # Overlap descriptor prefetch & mbarrier init with prior kernel before PDL wait!
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_a16)
            cpasync.prefetch_descriptor(tma_atom_a32)
            cpasync.prefetch_descriptor(tma_atom_a64)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        tmem_holding_buf = storage.tmem_holding_buf.ptr
        sBlk0 = storage.sBlk0.get_tensor(cute.make_layout((1025,)))
        sCnt = storage.sCnt.get_tensor(cute.make_layout((1024,)))
        sEpi = storage.sEpi.get_tensor(cute.make_layout((4 * 32 * 16,)))

        ab_pipeline = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilog_warp_id)),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        cute.arch.mbarrier_init_fence()

        if pdl != Int32(0):
            griddepcontrol_wait()

        # Build / cache exclusive block-prefix sBlk0[0..G] and clamped sCnt[0..G-1] in SMEM
        # using parallel 32-lane coalesced warp loads + warp-shuffle scan (< 0.04 us vs 256 serial loads!).
        if is_compact != Int32(0):
            i = Int32(tidx)
            while i < G:
                sBlk0[i] = mBlk0[i]
                c_i = mMaskedM[i]
                if c_i < Int32(0):
                    c_i = Int32(0)
                sCnt[i] = c_i
                i = i + Int32(self.threads_per_cta)
            if Int32(tidx) == Int32(0):
                sBlk0[G] = mBlk0[G]
        else:
            if warp_idx == Int32(0):
                lane0 = Int32(tidx) & Int32(31)
                if lane0 == Int32(0):
                    sBlk0[Int32(0)] = Int32(0)
                run_b = Int32(0)
                g_base = Int32(0)
                while g_base < G:
                    g_idx = g_base + lane0
                    c = Int32(0)
                    if g_idx < G:
                        c = mMaskedM[g_idx]
                        if c > m_cap:
                            c = m_cap
                        if c < Int32(0):
                            c = Int32(0)
                        sCnt[g_idx] = c
                    nb = (c + Int32(127)) >> Int32(7)
                    incl = nb
                    for sh in cutlass.range_constexpr(5):
                        off = 1 << sh
                        v_up = _shfl_up_i32_moe(incl, Int32(off))
                        if lane0 >= Int32(off):
                            incl = incl + v_up
                    if g_idx < G:
                        sBlk0[g_idx + Int32(1)] = run_b + incl
                    run_b = run_b + _shfl_idx_i32(incl, Int32(31))
                    g_base = g_base + Int32(32)

        cute.arch.barrier(barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sA_16_all = storage.sA.get_tensor(
            cute.make_layout((16, 128, 2, self.num_ab_stage), stride=(128, 1, 8192, 16384)),
            swizzle=a_smem_layout_staged.inner,
        )
        sA_16 = cute.slice_(sA_16_all, (None, None, 0, None))
        sA_16_hi = cute.slice_(sA_16_all, (None, None, 1, None))
        sA_32_all = storage.sA.get_tensor(
            cute.make_layout((32, 128, 2, self.num_ab_stage), stride=(128, 1, 8192, 16384)),
            swizzle=a_smem_layout_staged.inner,
        )
        sA_32 = cute.slice_(sA_32_all, (None, None, 0, None))
        sA_32_hi = cute.slice_(sA_32_all, (None, None, 1, None))
        sA_64 = storage.sA.get_tensor(
            cute.make_layout((64, 128, self.num_ab_stage), stride=(128, 1, 16384)),
            swizzle=a_smem_layout_staged.inner,
        )
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        gA = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gA_16 = cute.local_tile(mA16_mkl, (16, 128), (None, None, None))
        gA_32 = cute.local_tile(mA32_mkl, (32, 128), (None, None, None))
        gA_64 = cute.local_tile(mA64_mkl, (64, 128), (None, None, None))
        gB = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gSFA = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFB = cute.local_tile(mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
        gC_dummy = cute.local_tile(mC_dummy, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))

        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCgSFA = thr_mma.partition_A(gSFA)
        tCgSFB = thr_mma_sfb.partition_B(gSFB)
        tCgC_dummy = thr_mma.partition_C(gC_dummy)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)

        tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))
        tAsA16, tAgA16 = cpasync.tma_partition(tma_atom_a16, 0, a_cta_layout, cute.group_modes(sA_16, 0, 2), cute.group_modes(gA_16, 0, 2))
        tAsA16_hi, _ = cpasync.tma_partition(tma_atom_a16, 0, a_cta_layout, cute.group_modes(sA_16_hi, 0, 2), cute.group_modes(gA_16, 0, 2))
        tAsA32, tAgA32 = cpasync.tma_partition(tma_atom_a32, 0, a_cta_layout, cute.group_modes(sA_32, 0, 2), cute.group_modes(gA_32, 0, 2))
        tAsA32_hi, _ = cpasync.tma_partition(tma_atom_a32, 0, a_cta_layout, cute.group_modes(sA_32_hi, 0, 2), cute.group_modes(gA_32, 0, 2))
        tAsA64, tAgA64 = cpasync.tma_partition(tma_atom_a64, 0, a_cta_layout, cute.group_modes(sA_64, 0, 2), cute.group_modes(gA_64, 0, 2))
        tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))
        tAsSFA, tAgSFA = cpasync.tma_partition(tma_atom_sfa, 0, a_cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3))
        tBsSFB, tBgSFB = cpasync.tma_partition(tma_atom_sfb, 0, sfb_cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3))
        tAsSFA, tAgSFA = cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cute.filter_zeros(tBsSFB), cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        if cutlass.const_expr(self.overlapping_accum):
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(
                    tCtAcc_fake.shape,
                    stride=(
                        tCtAcc_fake.stride[0],
                        tCtAcc_fake.stride[1],
                        tCtAcc_fake.stride[2],
                        (self.tile_n - self.num_sf_tmem_cols) * tCtAcc_fake.stride[0][1],
                    ),
                ),
            )
        else:
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        total_live_blocks = cute.arch.make_warp_uniform(sBlk0[G])
        num_n_tiles = cute.arch.make_warp_uniform(N_w // Int32(self.tile_n))
        total_tiles = cute.arch.make_warp_uniform(total_live_blocks * num_n_tiles)
        k_tile_cnt = cute.arch.make_warp_uniform(K >> Int32(7))
        my_cta = Int32(bidx)
        n_ctas = Int32(gdimx)

        # =====================================================================
        # TMA Load Warp
        # =====================================================================
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            a_pol = _tma_l2_evict_last()
            tile_id = my_cta
            while tile_id < total_tiles:
                blk = tile_id // num_n_tiles
                n_tile = tile_id - blk * num_n_tiles
                lo = Int32(0)
                if blk < G and sBlk0[blk] == blk and sBlk0[blk + Int32(1)] > blk:
                    lo = blk
                else:
                    hi = G
                    while lo + Int32(1) < hi:
                        mid = (lo + hi) >> Int32(1)
                        if sBlk0[mid] <= blk:
                            lo = mid
                        else:
                            hi = mid
                expert = cute.arch.make_warp_uniform(lo)
                local_m = blk - sBlk0[expert]
                exp_blks = sBlk0[expert + Int32(1)] - sBlk0[expert]
                cnt = cute.arch.make_warp_uniform(sCnt[expert])
                rem_rows = cnt - (local_m << Int32(7))
                row_tier = Int32(5)
                stage_tx = Int32(self.base_tma_bytes + 16384)
                if rem_rows <= Int32(16):
                    row_tier = Int32(0)
                    stage_tx = Int32(self.base_tma_bytes + 2048)
                elif rem_rows <= Int32(32):
                    row_tier = Int32(1)
                    stage_tx = Int32(self.base_tma_bytes + 4096)
                elif rem_rows <= Int32(64):
                    row_tier = Int32(2)
                    stage_tx = Int32(self.base_tma_bytes + 8192)
                elif rem_rows <= Int32(80):
                    row_tier = Int32(3)
                    stage_tx = Int32(self.base_tma_bytes + 10240)
                elif rem_rows <= Int32(96):
                    row_tier = Int32(4)
                    stage_tx = Int32(self.base_tma_bytes + 12288)
                b_pol = _tma_l2_evict_first() if (exp_blks <= Int32(1)) else _tma_l2_evict_normal()
                a_m_coord = blk if is_compact != Int32(0) else local_m
                a_l_coord = Int32(0) if is_compact != Int32(0) else expert

                tAgA_s = tAgA[(None, a_m_coord, None, a_l_coord)]
                tAgA16_s = tAgA16[(None, a_m_coord << Int32(3), None, a_l_coord)]
                tAgA16_hi_s = tAgA16[(None, (a_m_coord << Int32(3)) + Int32(4), None, a_l_coord)]
                tAgA32_s = tAgA32[(None, a_m_coord << Int32(2), None, a_l_coord)]
                tAgA32_hi_s = tAgA32[(None, (a_m_coord << Int32(2)) + Int32(2), None, a_l_coord)]
                tAgA64_s = tAgA64[(None, a_m_coord << Int32(1), None, a_l_coord)]
                tBgB_s = tBgB[(None, n_tile, None, expert)]
                tAgSFA_s = tAgSFA[(None, a_m_coord, None, a_l_coord)]
                tBgSFB_s = tBgSFB[(None, n_tile, None, expert)]

                ab_producer_state.reset_count()
                peek = Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                for _kb in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state, peek, expected_tx=stage_tx)
                    kb = ab_producer_state.count
                    st = ab_producer_state.index
                    bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    if row_tier == Int32(0):
                        cute.copy(tma_atom_a16, tAgA16_s[(None, kb)], tAsA16[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    elif row_tier == Int32(1):
                        cute.copy(tma_atom_a32, tAgA32_s[(None, kb)], tAsA32[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    elif row_tier == Int32(2):
                        cute.copy(tma_atom_a64, tAgA64_s[(None, kb)], tAsA64[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    elif row_tier == Int32(3):
                        cute.copy(tma_atom_a64, tAgA64_s[(None, kb)], tAsA64[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                        cute.copy(tma_atom_a16, tAgA16_hi_s[(None, kb)], tAsA16_hi[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    elif row_tier == Int32(4):
                        cute.copy(tma_atom_a64, tAgA64_s[(None, kb)], tAsA64[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                        cute.copy(tma_atom_a32, tAgA32_hi_s[(None, kb)], tAsA32_hi[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    else:
                        cute.copy(tma_atom_a, tAgA_s[(None, kb)], tAsA[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    cute.copy(tma_atom_b, tBgB_s[(None, kb)], tBsB[(None, st)], tma_bar_ptr=bar, cache_policy=b_pol)
                    cute.copy(tma_atom_sfa, tAgSFA_s[(None, kb)], tAsSFA[(None, st)], tma_bar_ptr=bar, cache_policy=a_pol)
                    cute.copy(tma_atom_sfb, tBgSFB_s[(None, kb)], tBsSFB[(None, st)], tma_bar_ptr=bar, cache_policy=b_pol)
                    ab_producer_state.advance()
                    peek = Boolean(1)
                    if ab_producer_state.count < k_tile_cnt:
                        peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                tile_id = tile_id + n_ctas

            if pdl != Int32(0):
                griddepcontrol_launch_dependents()
            ab_pipeline.producer_tail(ab_producer_state)

        # =====================================================================
        # MMA Warp
        # =====================================================================
        if warp_idx == self.mma_warp_id:
            cute.arch.barrier(barrier_id=self.tmem_alloc_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.sf_dtype)
            tCtSFA = cute.make_tensor(
                sfa_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_smem_layout_staged, (None, None, None, 0))
                ),
            )
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols, dtype=self.sf_dtype
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            num_kphases = cute.size(tCrA, mode=[2])

            tile_id = my_cta
            while tile_id < total_tiles:
                acc_stage_idx = (
                    (acc_producer_state.phase ^ Int32(1))
                    if cutlass.const_expr(self.overlapping_accum)
                    else acc_producer_state.index
                )
                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_idx)]
                tCtSFB_mma = tCtSFB
                if cutlass.const_expr(self.tile_n == 192):
                    blk_m = tile_id // num_n_tiles
                    n_tile_m = tile_id - blk_m * num_n_tiles
                    sfb_off = (n_tile_m & Int32(1)) << Int32(1)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + sfb_off,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                ab_consumer_state.reset_count()
                peek = Boolean(1)
                if ab_consumer_state.count < k_tile_cnt:
                    peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for _kb in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    ab_pipeline.consumer_wait(ab_consumer_state, peek)
                    s2t_stage = (None, None, None, None, ab_consumer_state.index)
                    cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[s2t_stage], tCtSFA_s2t)
                    cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[s2t_stage], tCtSFB_s2t)
                    for kp in cutlass.range_constexpr(num_kphases):
                        kcoord = (None, None, kp, ab_consumer_state.index)
                        sf_coord = (None, None, kp)
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_coord].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB_mma[sf_coord].iterator)
                        cute.gemm(tiled_mma, tCtAcc, tCrA[kcoord], tCrB[kcoord], tCtAcc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab_pipeline.consumer_release(ab_consumer_state)
                    ab_consumer_state.advance()
                    peek = Boolean(1)
                    if ab_consumer_state.count < k_tile_cnt:
                        peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_id = tile_id + n_ctas

            acc_pipeline.producer_tail(acc_producer_state)

        # =====================================================================
        # Epilogue Warps (4 warps = 128 threads, warp-local 0-bank-conflict 64B coalesced STG.128)
        # =====================================================================
        if warp_idx < self.mma_warp_id:
            epilog_threads = 32 * len(self.epilog_warp_id)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(self.num_tmem_alloc_cols, tmem_holding_buf, is_two_cta=False)
            cute.arch.barrier(barrier_id=self.tmem_alloc_sync_bar_id, number_of_threads=self.threads_per_cta - 32)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            epi_tidx = Int32(tidx)
            lane = epi_tidx & Int32(31)
            w_epi_base = warp_idx << Int32(9)      # 512 u32 = 32 rows x 16 u32 (2 KiB/warp, warp-private)
            w_lane_xor = (lane >> Int32(1)) & Int32(3)
            c_col = lane & Int32(3)                # 4 lanes -> 64B coalesced row store
            c_row0 = lane >> Int32(2)              # 8 rows/pass x 4 passes = 32 rows
            c_col2 = lane & Int32(1)               # 2 lanes -> 32B coalesced row store (tile_n=192 tail)
            c_row2 = lane >> Int32(1)              # 16 rows/pass x 2 passes = 32 rows

            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgC_dummy, epi_tile, False,
            )
            tTR_rSw = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            inter = N_w >> Int32(1)
            num_kp_i = inter >> Int32(7)
            sf_group_words = Int64(((a_rows + Int32(127)) >> Int32(7)) * Int32(128)) * Int64(num_kp_i)
            out_row_u32 = Int64(N_w >> Int32(1)) if cutlass.const_expr(not self.fused_swiglu) else Int64(inter >> Int32(2))
            num_subtiles = self.tile_n // 32  # 4 for 128, 6 for 192, 8 for 256
            num_sw_blocks = self.tile_n // 64  # 2 for 128, 3 for 192, 4 for 256
            mOut1_u32 = (
                cute.make_tensor(
                    cute.recast_ptr(mOut1.iterator, dtype=Uint32),
                    cute.make_layout((cute.size(mOut1) >> 1,)),
                )
                if cutlass.const_expr(self.fused_swiglu and self.tile_n == 256)
                else mOut1
            )

            tile_id = my_cta
            while tile_id < total_tiles:
                blk = tile_id // num_n_tiles
                n_tile = tile_id - blk * num_n_tiles
                lo = Int32(0)
                if blk < G and sBlk0[blk] == blk and sBlk0[blk + Int32(1)] > blk:
                    lo = blk
                else:
                    hi = G
                    while lo + Int32(1) < hi:
                        mid = (lo + hi) >> Int32(1)
                        if sBlk0[mid] <= blk:
                            lo = mid
                        else:
                            hi = mid
                expert = cute.arch.make_warp_uniform(lo)
                local_m = blk - sBlk0[expert]
                row_in_expert = (local_m << Int32(7)) + epi_tidx
                cnt = cute.arch.make_warp_uniform(sCnt[expert])
                is_live = row_in_expert < cnt
                warp_row_base_in_exp = (local_m << Int32(7)) + (warp_idx << Int32(5))
                warp_is_live = warp_row_base_in_exp < cnt
                warp_out_row_base = (
                    Int64((blk << Int32(7)) + (warp_idx << Int32(5)))
                    if is_compact != Int32(0)
                    else (Int64(expert) * Int64(a_rows) + Int64(warp_row_base_in_exp))
                )
                row_in_group = ((blk << Int32(7)) + epi_tidx) if is_compact != Int32(0) else row_in_expert
                sf_group_off = Int64(0) if is_compact != Int32(0) else (Int64(expert) * sf_group_words)

                reverse_subtile = Boolean(0)
                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_idx = acc_consumer_state.phase
                    reverse_subtile = acc_stage_idx == Int32(0)
                else:
                    acc_stage_idx = acc_consumer_state.index

                tTR_tAcc = cute.group_modes(
                    tTR_tAcc_base[(None, None, None, None, None, acc_stage_idx)], 3, 5
                )
                acc_pipeline.consumer_wait(acc_consumer_state)

                if cutlass.const_expr(not self.fused_swiglu):
                    # Plain BF16: 64B coalesced STG.128 (.wb keeps dn warm in L2 for moe_combine; .cs avoids L2 pollution on 1 GiB masked slab)
                    col_base_u32 = Int64((n_tile * Int32(self.tile_n)) >> Int32(1))
                    if warp_is_live:
                        for sub_i in cutlass.range(0, num_subtiles, 1, unroll=2):
                            sub = (Int32(num_subtiles - 1) - sub_i) if (cutlass.const_expr(self.overlapping_accum) and reverse_subtile) else sub_i
                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                            if cutlass.const_expr(self.overlapping_accum):
                                if sub_i == Int32(0):
                                    cute.arch.fence_view_async_tmem_load()
                                    with cute.arch.elect_one():
                                        acc_pipeline.consumer_release(acc_consumer_state)
                                    acc_consumer_state.advance()
                            s_row_off = w_epi_base + (lane << Int32(4))
                            for v4 in cutlass.range_constexpr(4):
                                i0 = v4 * 8
                                sw_q = (Int32(v4) ^ w_lane_xor) << Int32(2)
                                sEpi[s_row_off + sw_q + Int32(0)] = _bf16x2_pack_f32(tTR_rAcc[i0], tTR_rAcc[i0 + 1])
                                sEpi[s_row_off + sw_q + Int32(1)] = _bf16x2_pack_f32(tTR_rAcc[i0 + 2], tTR_rAcc[i0 + 3])
                                sEpi[s_row_off + sw_q + Int32(2)] = _bf16x2_pack_f32(tTR_rAcc[i0 + 4], tTR_rAcc[i0 + 5])
                                sEpi[s_row_off + sw_q + Int32(3)] = _bf16x2_pack_f32(tTR_rAcc[i0 + 6], tTR_rAcc[i0 + 7])
                            cute.arch.sync_warp()
                            sub_col_u32 = col_base_u32 + Int64(sub * Int32(16)) + Int64(c_col << Int32(2))
                            if is_compact != Int32(0):
                                for r_it in cutlass.range_constexpr(4):
                                    r_in_w = Int32(r_it * 8) + c_row0
                                    if warp_row_base_in_exp + r_in_w < cnt:
                                        r_xor = (r_in_w >> Int32(1)) & Int32(3)
                                        sq = w_epi_base + (r_in_w << Int32(4)) + ((c_col ^ r_xor) << Int32(2))
                                        dst_ptr = mOut0.iterator + (warp_out_row_base + Int64(r_in_w)) * out_row_u32 + sub_col_u32
                                        _st_global_v4_u32(dst_ptr, sEpi[sq], sEpi[sq + Int32(1)], sEpi[sq + Int32(2)], sEpi[sq + Int32(3)])
                            else:
                                for r_it in cutlass.range_constexpr(4):
                                    r_in_w = Int32(r_it * 8) + c_row0
                                    if warp_row_base_in_exp + r_in_w < cnt:
                                        r_xor = (r_in_w >> Int32(1)) & Int32(3)
                                        sq = w_epi_base + (r_in_w << Int32(4)) + ((c_col ^ r_xor) << Int32(2))
                                        dst_ptr = mOut0.iterator + (warp_out_row_base + Int64(r_in_w)) * out_row_u32 + sub_col_u32
                                        _st_global_cs_v4_u32(dst_ptr, sEpi[sq], sEpi[sq + Int32(1)], sEpi[sq + Int32(2)], sEpi[sq + Int32(3)])
                            cute.arch.sync_warp()
                    else:
                        if cutlass.const_expr(self.overlapping_accum):
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_consumer_state)
                            acc_consumer_state.advance()
                else:
                    # Fused SwiGLU: warp-local 0-bank-conflict 64B coalesced STG.128 (+ 32B tail for tile_n=192)
                    sw_col_base = n_tile * Int32(self.tile_n >> 1)
                    b0 = Uint32(0)
                    b1 = Uint32(0)
                    b2 = Uint32(0)
                    b3 = Uint32(0)
                    if warp_is_live:
                        for blk_i in cutlass.range_constexpr(num_sw_blocks):
                            blk32_rt = (
                                (Int32(num_sw_blocks - 1) - Int32(blk_i))
                                if (cutlass.const_expr(self.overlapping_accum) and reverse_subtile)
                                else Int32(blk_i)
                            )
                            amax = Float32(0.0) if cutlass.const_expr(self.fp4_weights) else Float32(1e-10)
                            for sub2 in cutlass.range_constexpr(2):
                                sub = blk32_rt * Int32(2) + Int32(sub2)
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                                for p in cutlass.range_constexpr(16):
                                    g_v = tTR_rAcc[2 * p]
                                    u_v = tTR_rAcc[2 * p + 1]
                                    sw_v = mul_rn_f32(_silu_tanh_f32(g_v), u_v)
                                    tTR_rSw[sub2 * 16 + p] = sw_v
                                    amax = fmax_f32(amax, fabs_f32(sw_v))
                            if cutlass.const_expr(self.overlapping_accum and blk_i == 0):
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_consumer_state)
                                acc_consumer_state.advance()
                            qscale, b_u32, _ = e8m0_from_amax_ue8m0(amax, allow_min_scale=self.fp4_weights)

                            half_pair = Int32(blk_i & 1)
                            s_row_off = w_epi_base + (lane << Int32(4))
                            for v4 in cutlass.range_constexpr(2):
                                b0i = v4 * 16
                                q_idx = (half_pair << Int32(1)) + Int32(v4)
                                sw_q = (q_idx ^ w_lane_xor) << Int32(2)
                                sEpi[s_row_off + sw_q + Int32(0)] = fp8x4_from_floats(
                                    mul_rn_f32(tTR_rSw[b0i], qscale), mul_rn_f32(tTR_rSw[b0i + 1], qscale),
                                    mul_rn_f32(tTR_rSw[b0i + 2], qscale), mul_rn_f32(tTR_rSw[b0i + 3], qscale),
                                )
                                sEpi[s_row_off + sw_q + Int32(1)] = fp8x4_from_floats(
                                    mul_rn_f32(tTR_rSw[b0i + 4], qscale), mul_rn_f32(tTR_rSw[b0i + 5], qscale),
                                    mul_rn_f32(tTR_rSw[b0i + 6], qscale), mul_rn_f32(tTR_rSw[b0i + 7], qscale),
                                )
                                sEpi[s_row_off + sw_q + Int32(2)] = fp8x4_from_floats(
                                    mul_rn_f32(tTR_rSw[b0i + 8], qscale), mul_rn_f32(tTR_rSw[b0i + 9], qscale),
                                    mul_rn_f32(tTR_rSw[b0i + 10], qscale), mul_rn_f32(tTR_rSw[b0i + 11], qscale),
                                )
                                sEpi[s_row_off + sw_q + Int32(3)] = fp8x4_from_floats(
                                    mul_rn_f32(tTR_rSw[b0i + 12], qscale), mul_rn_f32(tTR_rSw[b0i + 13], qscale),
                                    mul_rn_f32(tTR_rSw[b0i + 14], qscale), mul_rn_f32(tTR_rSw[b0i + 15], qscale),
                                )
                            if cutlass.const_expr((blk_i & 1) == 1):
                                cute.arch.sync_warp()
                                pair_base_blk32 = (
                                    blk32_rt
                                    if (cutlass.const_expr(self.overlapping_accum) and reverse_subtile)
                                    else (blk32_rt - Int32(1))
                                )
                                pair_col_u32 = Int64((sw_col_base + pair_base_blk32 * Int32(32)) >> Int32(2)) + Int64(c_col << Int32(2))
                                src_q = (c_col ^ Int32(2)) if (cutlass.const_expr(self.overlapping_accum) and reverse_subtile) else c_col
                                for r_it in cutlass.range_constexpr(4):
                                    r_in_w = Int32(r_it * 8) + c_row0
                                    if warp_row_base_in_exp + r_in_w < cnt:
                                        r_xor = (r_in_w >> Int32(1)) & Int32(3)
                                        sq = w_epi_base + (r_in_w << Int32(4)) + ((src_q ^ r_xor) << Int32(2))
                                        dst_ptr = mOut0.iterator + (warp_out_row_base + Int64(r_in_w)) * out_row_u32 + pair_col_u32
                                        _st_global_v4_u32(dst_ptr, sEpi[sq], sEpi[sq + Int32(1)], sEpi[sq + Int32(2)], sEpi[sq + Int32(3)])
                                cute.arch.sync_warp()
                            elif cutlass.const_expr(self.tile_n == 192 and blk_i == 2):
                                cute.arch.sync_warp()
                                tail_col_u32 = Int64((sw_col_base + Int32(64)) >> Int32(2)) + Int64(c_col2 << Int32(2))
                                for r_it in cutlass.range_constexpr(2):
                                    r_in_w = Int32(r_it * 16) + c_row2
                                    if warp_row_base_in_exp + r_in_w < cnt:
                                        r_xor = (r_in_w >> Int32(1)) & Int32(3)
                                        sq = w_epi_base + (r_in_w << Int32(4)) + ((c_col2 ^ r_xor) << Int32(2))
                                        dst_ptr = mOut0.iterator + (warp_out_row_base + Int64(r_in_w)) * out_row_u32 + tail_col_u32
                                        _st_global_v4_u32(dst_ptr, sEpi[sq], sEpi[sq + Int32(1)], sEpi[sq + Int32(2)], sEpi[sq + Int32(3)])
                                cute.arch.sync_warp()

                            if cutlass.const_expr(self.tile_n == 192):
                                if is_live:
                                    g_blk32 = n_tile * Int32(3) + Int32(blk_i)
                                    kp = g_blk32 >> Int32(2)
                                    sf_b = g_blk32 & Int32(3)
                                    word_idx = sf_group_off + _sm100_atom_word_index(row_in_group, kp, num_kp_i)
                                    mOut1[(word_idx << Int64(2)) + Int64(sf_b)] = Uint8(Int32(b_u32))
                            elif cutlass.const_expr(self.overlapping_accum):
                                if blk32_rt == Int32(0):
                                    b0 = b_u32
                                elif blk32_rt == Int32(1):
                                    b1 = b_u32
                                elif blk32_rt == Int32(2):
                                    b2 = b_u32
                                else:
                                    b3 = b_u32
                            else:
                                if cutlass.const_expr(blk_i == 0):
                                    b0 = b_u32
                                elif cutlass.const_expr(blk_i == 1):
                                    b1 = b_u32
                                elif cutlass.const_expr(blk_i == 2):
                                    b2 = b_u32
                                else:
                                    b3 = b_u32

                        # Write disjoint Uint16 halfwords (tile_n=128) or packed Uint32 word (tile_n=256) ONLY for live rows!
                        if cutlass.const_expr(self.tile_n != 192):
                            if is_live:
                                if cutlass.const_expr(self.tile_n == 128):
                                    kp = n_tile >> Int32(1)
                                    half_w = n_tile & Int32(1)
                                    word_idx = sf_group_off + _sm100_atom_word_index(row_in_group, kp, num_kp_i)
                                    mOut1[(word_idx << Int64(1)) + Int64(half_w)] = Uint16(Int32(b0 | (b1 << Uint32(8))))
                                else:
                                    kp = n_tile
                                    word_idx = sf_group_off + _sm100_atom_word_index(row_in_group, kp, num_kp_i)
                                    mOut1_u32[word_idx] = b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24))
                    else:
                        if cutlass.const_expr(self.overlapping_accum):
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_consumer_state)
                            acc_consumer_state.advance()

                if cutlass.const_expr(not self.overlapping_accum):
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                tile_id = tile_id + n_ctas

            if cutlass.const_expr(self.overlapping_accum):
                cute.arch.fence_view_async_tmem_load()
            cute.arch.barrier(barrier_id=self.tmem_dealloc_sync_bar_id, number_of_threads=epilog_threads)
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
                cute.arch.dealloc_tmem(acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=False)


# =============================================================================
# AOT Compilation Factories (unique closure names for Gate 6 integrity)
# =============================================================================
def make_sm100_moe_slot_aot(fused_swiglu: bool, unique_name: str, fp4_weights: bool = False):
    k = Sm100MoESlotGemm(fused_swiglu=fused_swiglu, enable_pdl=True, fp4_weights=fp4_weights)

    @cute.jit
    def _entry(
        mAct: cute.Tensor,
        mW: cute.Tensor,
        mSAct_u8: cute.Tensor,
        mSW_u8: cute.Tensor,
        mOut0: cute.Tensor,
        mOut1: cute.Tensor,
        mMaskedM: cute.Tensor,
        mBlk0: cute.Tensor,
        mSlots: cute.Tensor,
        mSched: cute.Tensor,
        mTiles: cute.Tensor,
        N_w: Int32,
        K: Int32,
        G: Int32,
        b_rows: Int32,
        b_groups: Int32,
        sf_b_m: Int64,
        m_cap: Int32,
        max_active: Int32,
        tiles_cap: Int32,
        is_compact: Int32,
        list_mode: Int32,
        use_slots: Int32,
        use_sched: Int32,
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        k.aot_entry(
            mAct, mW, mSAct_u8, mSW_u8, mOut0, mOut1,
            mMaskedM, mBlk0, mSlots, mSched, mTiles,
            N_w, K, G, b_rows, b_groups, sf_b_m, m_cap, max_active, tiles_cap,
            is_compact, list_mode, use_slots, use_sched, grid_x, pdl, stream,
        )

    _entry.__name__ = unique_name
    _entry.__qualname__ = unique_name
    return _entry


def make_sm100_moe_fused_fc1_fc2_aot(unique_name: str, fp4_weights: bool = False):
    k = Sm100MoEFusedFc1Fc2Gemm(enable_pdl=True, fp4_weights=fp4_weights)

    @cute.jit
    def _entry(
        mA1: cute.Tensor,
        mW13: cute.Tensor,
        mSA1_u8: cute.Tensor,
        mSW13_u8: cute.Tensor,
        mW2: cute.Tensor,
        mSW2_u8: cute.Tensor,
        mDQ: cute.Tensor,
        mSD_u8: cute.Tensor,
        mDN_u16: cute.Tensor,
        mBlk0: cute.Tensor,
        mSched: cute.Tensor,
        mTiles: cute.Tensor,
        R: Int32,
        G: Int32,
        H: Int32,
        I: Int32,
        max_active: Int32,
        tiles_cap: Int32,
        list_mode: Int32,
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        k.aot_entry(
            mA1, mW13, mSA1_u8, mSW13_u8, mW2, mSW2_u8, mDQ, mSD_u8, mDN_u16,
            mBlk0, mSched, mTiles, R, G, H, I, max_active, tiles_cap, list_mode, grid_x, pdl, stream,
        )

    _entry.__name__ = unique_name
    _entry.__qualname__ = unique_name
    return _entry


def make_sm100_moe_prefill_aot(tile_n: int, fused_swiglu: bool, unique_name: str, fp4_weights: bool = False):
    k = Sm100MoEPrefillGemm(tile_n=tile_n, fused_swiglu=fused_swiglu, enable_pdl=True, fp4_weights=fp4_weights)

    @cute.jit
    def _entry(
        mAct: cute.Tensor,
        mW: cute.Tensor,
        mSAct_u8: cute.Tensor,
        mSW_u8: cute.Tensor,
        mOut0: cute.Tensor,
        mOut1: cute.Tensor,
        mMaskedM: cute.Tensor,
        mBlk0: cute.Tensor,
        N_w: Int32,
        K: Int32,
        G: Int32,
        a_rows: Int32,
        a_groups: Int32,
        sf_a_m: Int64,
        m_cap: Int32,
        is_compact: Int32,
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        k.aot_entry(
            mAct, mW, mSAct_u8, mSW_u8, mOut0, mOut1, mMaskedM, mBlk0,
            N_w, K, G, a_rows, a_groups, sf_a_m, m_cap, is_compact, grid_x, pdl, stream,
        )

    _entry.__name__ = unique_name
    _entry.__qualname__ = unique_name
    return _entry


# Exported AOT entry symbols (unique names for Gate 6 cubin integrity)
sm100_moe_slot_plain = make_sm100_moe_slot_aot(False, "sm100_moe_slot_plain")
sm100_moe_slot_swiglu = make_sm100_moe_slot_aot(True, "sm100_moe_slot_swiglu")
sm100_moe_fused_fc1_fc2 = make_sm100_moe_fused_fc1_fc2_aot("sm100_moe_fused_fc1_fc2")
sm100_moe_prefill_128x128_plain = make_sm100_moe_prefill_aot(128, False, "sm100_moe_prefill_128x128_plain")
sm100_moe_prefill_128x128_swiglu = make_sm100_moe_prefill_aot(128, True, "sm100_moe_prefill_128x128_swiglu")
sm100_moe_prefill_128x192_plain = make_sm100_moe_prefill_aot(192, False, "sm100_moe_prefill_128x192_plain")
sm100_moe_prefill_128x192_swiglu = make_sm100_moe_prefill_aot(192, True, "sm100_moe_prefill_128x192_swiglu")
sm100_moe_prefill_128x256_plain = make_sm100_moe_prefill_aot(256, False, "sm100_moe_prefill_128x256_plain")
sm100_moe_prefill_128x256_swiglu = make_sm100_moe_prefill_aot(256, True, "sm100_moe_prefill_128x256_swiglu")

sm100_moe_slot_plain_fp4 = make_sm100_moe_slot_aot(False, "sm100_moe_slot_plain_fp4", fp4_weights=True)
sm100_moe_slot_swiglu_fp4 = make_sm100_moe_slot_aot(True, "sm100_moe_slot_swiglu_fp4", fp4_weights=True)
sm100_moe_fused_fc1_fc2_fp4 = make_sm100_moe_fused_fc1_fc2_aot("sm100_moe_fused_fc1_fc2_fp4", fp4_weights=True)
sm100_moe_prefill_128x128_plain_fp4 = make_sm100_moe_prefill_aot(128, False, "sm100_moe_prefill_128x128_plain_fp4", fp4_weights=True)
sm100_moe_prefill_128x128_swiglu_fp4 = make_sm100_moe_prefill_aot(128, True, "sm100_moe_prefill_128x128_swiglu_fp4", fp4_weights=True)
sm100_moe_prefill_128x192_plain_fp4 = make_sm100_moe_prefill_aot(192, False, "sm100_moe_prefill_128x192_plain_fp4", fp4_weights=True)
sm100_moe_prefill_128x192_swiglu_fp4 = make_sm100_moe_prefill_aot(192, True, "sm100_moe_prefill_128x192_swiglu_fp4", fp4_weights=True)
sm100_moe_prefill_128x256_plain_fp4 = make_sm100_moe_prefill_aot(256, False, "sm100_moe_prefill_128x256_plain_fp4", fp4_weights=True)
sm100_moe_prefill_128x256_swiglu_fp4 = make_sm100_moe_prefill_aot(256, True, "sm100_moe_prefill_128x256_swiglu_fp4", fp4_weights=True)


# =============================================================================
# 4. 256-Thread Compact Routing Builder for G <= 256 (eliminates 32-warp barrier tax!)
# =============================================================================
from kernels.common.sync import pdl_prologue_gated as _pdl_prologue_gated
from kernels.sm100.quant import _stg_v4_u32 as _stg_v4_u32_moe
from kernels.sm120.moe_glue import _emit_problem_shapes, _emit_ptr_arrays_set, _shfl_idx_u32_local

_COMPACT_T256_THREADS = 256


@cute.jit
def _fill_neg1_i32_vec_moe(
    dst: cute.Tensor,
    start: Int32,
    end: Int32,
    tidx: Int32,
    nthreads: Int32,
):
    """Fill dst[start:end] with -1 using disjoint aligned 16B STG.128 stores."""
    if start < end:
        base_addr = cutlass.Uint64(dst.iterator.toint())
        s_vec = (start + Int32(3)) & Int32(-4)
        e_vec = end & Int32(-4)
        if (base_addr & cutlass.Uint64(15)) == cutlass.Uint64(0) and s_vec < e_vec:
            ih = start + tidx
            if ih < s_vec:
                dst[ih] = Int32(-1)
            neg1_u = Uint32(0xFFFFFFFF)
            iv = s_vec + (tidx << Int32(2))
            stride_v = nthreads << Int32(2)
            while iv < e_vec:
                _stg_v4_u32_moe(dst.iterator + iv, neg1_u, neg1_u, neg1_u, neg1_u)
                iv = iv + stride_v
            it = e_vec + tidx
            if it < end:
                dst[it] = Int32(-1)
        else:
            i = start + tidx
            while i < end:
                dst[i] = Int32(-1)
                i = i + nthreads


@cute.jit
def _warp_incl_scan_i32_moe(val: Int32, lane: Int32) -> Int32:
    x = val
    for off in cutlass.range_constexpr(5):
        d = 1 << off
        y = _shfl_up_i32_moe(x, Int32(d))
        if lane >= Int32(d):
            x = x + y
    return x


@cute.jit
def _block_excl_scan3_256(
    v0: Int32,
    v1: Int32,
    v2: Int32,
    s_w0: cute.Tensor,
    s_w1: cute.Tensor,
    s_w2: cute.Tensor,
    lane: Int32,
    warp: Int32,
):
    """Fused 3-channel exclusive prefix scan across 256 threads (8 warps) in 1 single barrier!"""
    iv0 = _warp_incl_scan_i32_moe(v0, lane)
    iv1 = _warp_incl_scan_i32_moe(v1, lane)
    iv2 = _warp_incl_scan_i32_moe(v2, lane)
    if lane == Int32(31):
        s_w0[warp] = iv0
        s_w1[warp] = iv1
        s_w2[warp] = iv2
    cute.arch.barrier()
    wt0 = s_w0[lane] if lane < Int32(8) else Int32(0)
    wt1 = s_w1[lane] if lane < Int32(8) else Int32(0)
    wt2 = s_w2[lane] if lane < Int32(8) else Int32(0)
    wi0 = wt0
    wi1 = wt1
    wi2 = wt2
    for sh in cutlass.range_constexpr(3):
        d = 1 << sh
        y0 = _shfl_up_i32_moe(wi0, Int32(d))
        y1 = _shfl_up_i32_moe(wi1, Int32(d))
        y2 = _shfl_up_i32_moe(wi2, Int32(d))
        if lane >= Int32(d):
            wi0 = wi0 + y0
            wi1 = wi1 + y1
            wi2 = wi2 + y2
    we0 = _shfl_idx_i32(wi0 - wt0, warp)
    we1 = _shfl_idx_i32(wi1 - wt1, warp)
    we2 = _shfl_idx_i32(wi2 - wt2, warp)
    tot0 = _shfl_idx_i32(wi0, Int32(7))
    tot1 = _shfl_idx_i32(wi1, Int32(7))
    tot2 = _shfl_idx_i32(wi2, Int32(7))
    return we0 + iv0 - v0, tot0, we1 + iv1 - v1, tot1, we2 + iv2 - v2, tot2


@cute.kernel
def _moe_routing_compact_t256_sm100_kernel(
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
    num_pairs: Int32,
    topk: Int32,
    num_groups: Int32,
    tiles_cap: Int32,
    has_slots: Int32,
    has_row_map: Int32,
    has_weights: Int32,
    want_ptrs: Int32,
    with_tiles: Int32,
    num_ps: Int32,
    ps_n0: Int32,
    ps_k0: Int32,
    ps_n1: Int32,
    ps_k1: Int32,
    ps_n2: Int32,
    ps_k2: Int32,
    ps_n3: Int32,
    ps_k3: Int32,
    pb00: Int64,
    pb01: Int64,
    pb02: Int64,
    pb10: Int64,
    pb11: Int64,
    pb12: Int64,
    pb20: Int64,
    pb21: Int64,
    pb22: Int64,
    pb30: Int64,
    pb31: Int64,
    pb32: Int64,
    st00: Int64,
    st01: Int64,
    st02: Int64,
    st10: Int64,
    st11: Int64,
    st12: Int64,
    st20: Int64,
    st21: Int64,
    st22: Int64,
    st30: Int64,
    st31: Int64,
    st32: Int64,
    num_se: Int32,
    num_tokens: Int32,
    has_n_valid: Int32,
    pdl: Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(Int32, cute.make_layout((256,)), byte_alignment=16)
    s_blk0 = smem.allocate_tensor(Int32, cute.make_layout((256,)), byte_alignment=16)
    s_bits = smem.allocate_tensor(Uint32, cute.make_layout((8,)), byte_alignment=16)
    s_gt64 = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
    s_w0 = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
    s_w1 = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
    s_w2 = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
    if cutlass.const_expr(enable_se):
        s_hi = smem.allocate_tensor(Int32, cute.make_layout((1024,)), byte_alignment=16)

    # Zero SMEM before pdl_wait (overlaps prior kernel tail!)
    if tidx < num_groups:
        s_cnt[tidx] = Int32(0)
    if tidx < Int32(8):
        s_bits[tidx] = Uint32(0)
    if tidx == Int32(0):
        s_gt64[0] = Int32(0)

    _pdl_prologue_gated(pdl, tidx, Int32(1))

    lane = tidx & Int32(31)
    warp = tidx >> Int32(5)

    active_pairs = num_pairs
    n_se = Int32(0)
    if cutlass.const_expr(enable_se):
        n_live_tok = num_tokens
        if has_n_valid != Int32(0):
            nv = n_valid_ptr[0]
            if nv < Int32(0):
                nv = Int32(0)
            if nv < n_live_tok:
                n_live_tok = nv
            ap = n_live_tok * topk
            if ap < active_pairs:
                active_pairs = ap
        if num_se > Int32(0):
            n_se = n_live_tok

    ev0 = Int32(-1)
    ev1 = Int32(-1)
    ev2 = Int32(-1)
    ev3 = Int32(-1)
    i0 = tidx
    i1 = i0 + Int32(_COMPACT_T256_THREADS)
    i2 = i1 + Int32(_COMPACT_T256_THREADS)
    i3 = i2 + Int32(_COMPACT_T256_THREADS)
    if i0 < active_pairs:
        e = topk_ids[i0]
        if e >= Int32(0) and e < num_groups:
            ev0 = e
    if active_pairs > Int32(_COMPACT_T256_THREADS):
        if i1 < active_pairs:
            e = topk_ids[i1]
            if e >= Int32(0) and e < num_groups:
                ev1 = e
        if i2 < active_pairs:
            e = topk_ids[i2]
            if e >= Int32(0) and e < num_groups:
                ev2 = e
        if i3 < active_pairs:
            e = topk_ids[i3]
            if e >= Int32(0) and e < num_groups:
                ev3 = e
    cute.arch.barrier()

    rk0 = Int32(0)
    rk1 = Int32(0)
    rk2 = Int32(0)
    rk3 = Int32(0)
    if ev0 >= Int32(0):
        rk0 = cute.arch.atomic_add(s_cnt.iterator + ev0, Int32(1))
        if rk0 == Int32(0):
            cute.arch.atomic_or(s_bits.iterator + (ev0 >> Int32(5)), Uint32(1) << Uint32(ev0 & Int32(31)))
        elif rk0 == Int32(64):
            s_gt64[0] = Int32(1)
    if active_pairs > Int32(_COMPACT_T256_THREADS):
        if ev1 >= Int32(0):
            rk1 = cute.arch.atomic_add(s_cnt.iterator + ev1, Int32(1))
            if rk1 == Int32(0):
                cute.arch.atomic_or(s_bits.iterator + (ev1 >> Int32(5)), Uint32(1) << Uint32(ev1 & Int32(31)))
            elif rk1 == Int32(64):
                s_gt64[0] = Int32(1)
        if ev2 >= Int32(0):
            rk2 = cute.arch.atomic_add(s_cnt.iterator + ev2, Int32(1))
            if rk2 == Int32(0):
                cute.arch.atomic_or(s_bits.iterator + (ev2 >> Int32(5)), Uint32(1) << Uint32(ev2 & Int32(31)))
            elif rk2 == Int32(64):
                s_gt64[0] = Int32(1)
        if ev3 >= Int32(0):
            rk3 = cute.arch.atomic_add(s_cnt.iterator + ev3, Int32(1))
            if rk3 == Int32(0):
                cute.arch.atomic_or(s_bits.iterator + (ev3 >> Int32(5)), Uint32(1) << Uint32(ev3 & Int32(31)))
            elif rk3 == Int32(64):
                s_gt64[0] = Int32(1)
        if active_pairs > Int32(_COMPACT_T256_THREADS * 4):
            if cutlass.const_expr(enable_se):
                hi_end = active_pairs if active_pairs < Int32(_COMPACT_T256_THREADS * 8) else Int32(_COMPACT_T256_THREADS * 8)
                jh = Int32(_COMPACT_T256_THREADS * 4) + tidx
                while jh < hi_end:
                    eh = topk_ids[jh]
                    if eh >= Int32(0) and eh < num_groups:
                        rkh = cute.arch.atomic_add(s_cnt.iterator + eh, Int32(1))
                        if rkh == Int32(0):
                            cute.arch.atomic_or(s_bits.iterator + (eh >> Int32(5)), Uint32(1) << Uint32(eh & Int32(31)))
                        elif rkh == Int32(64):
                            s_gt64[0] = Int32(1)
                        s_hi[jh - Int32(_COMPACT_T256_THREADS * 4)] = (rkh << Int32(8)) | eh
                    else:
                        s_hi[jh - Int32(_COMPACT_T256_THREADS * 4)] = Int32(-1)
                    jh = jh + Int32(_COMPACT_T256_THREADS)
                if active_pairs > Int32(_COMPACT_T256_THREADS * 8):
                    s_gt64[0] = Int32(1)
                    i = Int32(_COMPACT_T256_THREADS * 8) + tidx
                    while i < active_pairs:
                        eid = topk_ids[i]
                        if eid >= Int32(0) and eid < num_groups:
                            rk = cute.arch.atomic_add(s_cnt.iterator + eid, Int32(1))
                            slot_of_flat[i] = rk
                        else:
                            slot_of_flat[i] = Int32(-1)
                        i = i + Int32(_COMPACT_T256_THREADS)
            else:
                s_gt64[0] = Int32(1)
                i = i3 + Int32(_COMPACT_T256_THREADS)
                while i < active_pairs:
                    eid = topk_ids[i]
                    if eid >= Int32(0) and eid < num_groups:
                        rk = cute.arch.atomic_add(s_cnt.iterator + eid, Int32(1))
                        slot_of_flat[i] = rk
                    else:
                        slot_of_flat[i] = Int32(-1)
                    i = i + Int32(_COMPACT_T256_THREADS)
    cute.arch.barrier()

    cnt = s_cnt[tidx] if tidx < num_groups else Int32(0)
    b0 = Int32(0)
    a0 = Int32(0)
    t0 = Int32(0)
    blocks_total = Int32(0)
    active_total = Int32(0)
    tiles_total = Int32(0)
    nb = Int32(1) if cnt > Int32(0) else Int32(0)
    nt_i = nb if with_tiles != Int32(0) else Int32(0)

    if s_gt64[0] == Int32(0):
        # 2-barrier register popc fast path when all active experts have cnt <= 64 (b0 == a0 == t0)!
        num_words = (num_groups + Int32(31)) >> Int32(5)
        word = s_bits[lane] if lane < num_words else Uint32(0)
        pc = Int32(cute.arch.popc(word))
        incl = pc
        for sh in cutlass.range_constexpr(3):
            off = 1 << sh
            v = _shfl_up_i32_moe(incl, Int32(off))
            if lane >= Int32(off):
                incl = incl + v
        excl = incl - pc
        active = _shfl_idx_i32(incl, num_words - Int32(1))
        blocks_total = active
        active_total = active
        tiles_total = active if with_tiles != Int32(0) else Int32(0)

        ew0 = (ev0 >> Int32(5)) if ev0 >= Int32(0) else Int32(0)
        w_e0 = _shfl_idx_u32_local(word, ew0)
        ex_e0 = _shfl_idx_i32(excl, ew0)
        if i0 < active_pairs:
            if ev0 < Int32(0):
                slot_of_flat[i0] = Int32(-1)
            else:
                bm0 = (Uint32(1) << Uint32(ev0 & Int32(31))) - Uint32(1)
                row0 = ((ex_e0 + Int32(cute.arch.popc(w_e0 & bm0))) << Int32(7)) + rk0
                slot_of_flat[i0] = row0
                if has_row_map != Int32(0):
                    row_map[row0] = i0 // topk
                if has_weights != Int32(0):
                    weight_of_slot[row0] = topk_w[i0]

        if active_pairs > Int32(_COMPACT_T256_THREADS):
            ew1 = (ev1 >> Int32(5)) if ev1 >= Int32(0) else Int32(0)
            w_e1 = _shfl_idx_u32_local(word, ew1)
            ex_e1 = _shfl_idx_i32(excl, ew1)
            if i1 < active_pairs:
                if ev1 < Int32(0):
                    slot_of_flat[i1] = Int32(-1)
                else:
                    bm1 = (Uint32(1) << Uint32(ev1 & Int32(31))) - Uint32(1)
                    row1 = ((ex_e1 + Int32(cute.arch.popc(w_e1 & bm1))) << Int32(7)) + rk1
                    slot_of_flat[i1] = row1
                    if has_row_map != Int32(0):
                        row_map[row1] = i1 // topk
                    if has_weights != Int32(0):
                        weight_of_slot[row1] = topk_w[i1]

            ew2 = (ev2 >> Int32(5)) if ev2 >= Int32(0) else Int32(0)
            w_e2 = _shfl_idx_u32_local(word, ew2)
            ex_e2 = _shfl_idx_i32(excl, ew2)
            if i2 < active_pairs:
                if ev2 < Int32(0):
                    slot_of_flat[i2] = Int32(-1)
                else:
                    bm2 = (Uint32(1) << Uint32(ev2 & Int32(31))) - Uint32(1)
                    row2 = ((ex_e2 + Int32(cute.arch.popc(w_e2 & bm2))) << Int32(7)) + rk2
                    slot_of_flat[i2] = row2
                    if has_row_map != Int32(0):
                        row_map[row2] = i2 // topk
                    if has_weights != Int32(0):
                        weight_of_slot[row2] = topk_w[i2]

            ew3 = (ev3 >> Int32(5)) if ev3 >= Int32(0) else Int32(0)
            w_e3 = _shfl_idx_u32_local(word, ew3)
            ex_e3 = _shfl_idx_i32(excl, ew3)
            if i3 < active_pairs:
                if ev3 < Int32(0):
                    slot_of_flat[i3] = Int32(-1)
                else:
                    bm3 = (Uint32(1) << Uint32(ev3 & Int32(31))) - Uint32(1)
                    row3 = ((ex_e3 + Int32(cute.arch.popc(w_e3 & bm3))) << Int32(7)) + rk3
                    slot_of_flat[i3] = row3
                    if has_row_map != Int32(0):
                        row_map[row3] = i3 // topk
                    if has_weights != Int32(0):
                        weight_of_slot[row3] = topk_w[i3]

            if cutlass.const_expr(enable_se):
                if active_pairs > Int32(_COMPACT_T256_THREADS * 4):
                    # Uniform loop count (<= 4 iters) so all 32 lanes stay convergent across shfl_idx!
                    n_hi_it = (active_pairs - Int32(_COMPACT_T256_THREADS * 4) + Int32(255)) >> Int32(8)
                    it_h = Int32(0)
                    while it_h < n_hi_it:
                        jh = Int32(_COMPACT_T256_THREADS * 4) + (it_h << Int32(8)) + tidx
                        pk = s_hi[(it_h << Int32(8)) + tidx] if jh < active_pairs else Int32(-1)
                        eh = (pk & Int32(0xFF)) if pk >= Int32(0) else Int32(-1)
                        rkh = (pk >> Int32(8)) if pk >= Int32(0) else Int32(0)
                        ewh = (eh >> Int32(5)) if eh >= Int32(0) else Int32(0)
                        w_eh = _shfl_idx_u32_local(word, ewh)
                        ex_eh = _shfl_idx_i32(excl, ewh)
                        if jh < active_pairs:
                            if eh < Int32(0):
                                slot_of_flat[jh] = Int32(-1)
                            else:
                                bmh = (Uint32(1) << Uint32(eh & Int32(31))) - Uint32(1)
                                rowh = ((ex_eh + Int32(cute.arch.popc(w_eh & bmh))) << Int32(7)) + rkh
                                slot_of_flat[jh] = rowh
                                if has_row_map != Int32(0):
                                    row_map[rowh] = jh // topk
                                if has_weights != Int32(0):
                                    weight_of_slot[rowh] = topk_w[jh]
                        it_h = it_h + Int32(1)

        word_g = _shfl_idx_u32_local(word, warp)
        excl_g = _shfl_idx_i32(excl, warp)
        bm_g = (Uint32(1) << Uint32(lane)) - Uint32(1)
        b0 = excl_g + Int32(cute.arch.popc(word_g & bm_g))
        a0 = b0
        t0 = b0
    else:
        nb = (cnt + Int32(127)) >> Int32(7)
        act = Int32(1) if cnt > Int32(0) else Int32(0)
        nt_i = ((cnt + Int32(63)) >> Int32(6)) if with_tiles != Int32(0) else Int32(0)

        b0, blocks_total, a0, active_total, t0, tiles_total = _block_excl_scan3_256(
            nb, act, nt_i, s_w0, s_w1, s_w2, lane, warp
        )
        if tidx < num_groups:
            s_blk0[tidx] = b0
        cute.arch.barrier()

        if i0 < active_pairs:
            if ev0 < Int32(0):
                slot_of_flat[i0] = Int32(-1)
            else:
                row0 = (s_blk0[ev0] << Int32(7)) + rk0
                slot_of_flat[i0] = row0
                if has_row_map != Int32(0):
                    row_map[row0] = i0 // topk
                if has_weights != Int32(0):
                    weight_of_slot[row0] = topk_w[i0]
        if i1 < active_pairs:
            if ev1 < Int32(0):
                slot_of_flat[i1] = Int32(-1)
            else:
                row1 = (s_blk0[ev1] << Int32(7)) + rk1
                slot_of_flat[i1] = row1
                if has_row_map != Int32(0):
                    row_map[row1] = i1 // topk
                if has_weights != Int32(0):
                    weight_of_slot[row1] = topk_w[i1]
        if i2 < active_pairs:
            if ev2 < Int32(0):
                slot_of_flat[i2] = Int32(-1)
            else:
                row2 = (s_blk0[ev2] << Int32(7)) + rk2
                slot_of_flat[i2] = row2
                if has_row_map != Int32(0):
                    row_map[row2] = i2 // topk
                if has_weights != Int32(0):
                    weight_of_slot[row2] = topk_w[i2]
        if i3 < active_pairs:
            if ev3 < Int32(0):
                slot_of_flat[i3] = Int32(-1)
            else:
                row3 = (s_blk0[ev3] << Int32(7)) + rk3
                slot_of_flat[i3] = row3
                if has_row_map != Int32(0):
                    row_map[row3] = i3 // topk
                if has_weights != Int32(0):
                    weight_of_slot[row3] = topk_w[i3]

        if active_pairs > Int32(_COMPACT_T256_THREADS * 4):
            if cutlass.const_expr(enable_se):
                hi_end = active_pairs if active_pairs < Int32(_COMPACT_T256_THREADS * 8) else Int32(_COMPACT_T256_THREADS * 8)
                jh = Int32(_COMPACT_T256_THREADS * 4) + tidx
                while jh < hi_end:
                    pk = s_hi[jh - Int32(_COMPACT_T256_THREADS * 4)]
                    if pk < Int32(0):
                        slot_of_flat[jh] = Int32(-1)
                    else:
                        eh = pk & Int32(0xFF)
                        rkh = pk >> Int32(8)
                        rowh = (s_blk0[eh] << Int32(7)) + rkh
                        slot_of_flat[jh] = rowh
                        if has_row_map != Int32(0):
                            row_map[rowh] = jh // topk
                        if has_weights != Int32(0):
                            weight_of_slot[rowh] = topk_w[jh]
                    jh = jh + Int32(_COMPACT_T256_THREADS)
                if active_pairs > Int32(_COMPACT_T256_THREADS * 8):
                    io = Int32(_COMPACT_T256_THREADS * 8) + tidx
                    while io < active_pairs:
                        rko = slot_of_flat[io]
                        if rko >= Int32(0):
                            eo = topk_ids[io]
                            rowo = (s_blk0[eo] << Int32(7)) + rko
                            slot_of_flat[io] = rowo
                            if has_row_map != Int32(0):
                                row_map[rowo] = io // topk
                            if has_weights != Int32(0):
                                weight_of_slot[rowo] = topk_w[io]
                        io = io + Int32(_COMPACT_T256_THREADS)
            else:
                io = i3 + Int32(_COMPACT_T256_THREADS)
                while io < active_pairs:
                    rko = slot_of_flat[io]
                    if rko >= Int32(0):
                        eo = topk_ids[io]
                        rowo = (s_blk0[eo] << Int32(7)) + rko
                        slot_of_flat[io] = rowo
                        if has_row_map != Int32(0):
                            row_map[rowo] = io // topk
                        if has_weights != Int32(0):
                            weight_of_slot[rowo] = topk_w[io]
                    io = io + Int32(_COMPACT_T256_THREADS)

    if cutlass.const_expr(enable_se):
        if active_pairs < num_pairs:
            _fill_neg1_i32_vec_moe(slot_of_flat, active_pairs, num_pairs, tidx, Int32(_COMPACT_T256_THREADS))

    G_eff = (num_groups + num_se) if cutlass.const_expr(enable_se) else num_groups
    nb_se = Int32(0)
    nt_se = Int32(0)
    active_all = active_total
    blocks_all = blocks_total
    tiles_all = tiles_total
    if cutlass.const_expr(enable_se):
        nb_se = (n_se + Int32(127)) >> Int32(7)
        nt_se = ((n_se + Int32(63)) >> Int32(6)) if with_tiles != Int32(0) else Int32(0)
        act_se = num_se if n_se > Int32(0) else Int32(0)
        active_all = active_total + act_se
        blocks_all = blocks_total + num_se * nb_se
        tiles_all = tiles_total + num_se * nt_se

    # Single shared per-expert metadata emission (zero duplicated ptr_arrays register pressure!)
    if tidx < num_groups:
        masked_m[tidx] = cnt
        blk0[tidx] = b0
        if cutlass.const_expr(not enable_se):
            if num_ps > Int32(0):
                _emit_problem_shapes(
                    problem_shapes, tidx, num_groups, cnt, num_ps,
                    ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
                )
            if want_ptrs != Int32(0):
                b0_i64 = Int64(b0)
                if num_ps > Int32(0):
                    _emit_ptr_arrays_set(ptr_arrays, Int32(0), tidx, num_groups, b0_i64, pb00, st00, pb01, st01, pb02, st02)
                if num_ps > Int32(1):
                    _emit_ptr_arrays_set(ptr_arrays, Int32(1), tidx, num_groups, b0_i64, pb10, st10, pb11, st11, pb12, st12)
                if num_ps > Int32(2):
                    _emit_ptr_arrays_set(ptr_arrays, Int32(2), tidx, num_groups, b0_i64, pb20, st20, pb21, st21, pb22, st22)
                if num_ps > Int32(3):
                    _emit_ptr_arrays_set(ptr_arrays, Int32(3), tidx, num_groups, b0_i64, pb30, st30, pb31, st31, pb32, st32)
        if has_slots != Int32(0):
            slot_sched[Int32(2) + tidx] = Int32(0)
            if cnt > Int32(0):
                c_clamp = cnt if cnt < Int32(0xFFFF) else Int32(0xFFFF)
                slot_to_expert[a0] = tidx
                slot_sched[Int32(2) + G_eff + a0] = tidx | (c_clamp << Int32(16))
            if tidx >= active_all:
                slot_to_expert[tidx] = Int32(-1)
                slot_sched[Int32(2) + G_eff + tidx] = Int32(-1)
        if with_tiles != Int32(0) and cnt > Int32(0):
            if nt_i == Int32(1):
                if t0 < tiles_cap:
                    slot_tiles[t0] = (b0 << Int32(1)) | (tidx << Int32(14)) | ((cnt - Int32(1)) << Int32(24))
                if has_slots != Int32(0):
                    slot_sched[Int32(2) + (G_eff << Int32(1)) + b0] = Int32(1) << Int32(20)
            else:
                k = Int32(0)
                while k < nt_i:
                    ti = t0 + k
                    left = cnt - k * Int32(64)
                    rr = left if left < Int32(64) else Int32(64)
                    if ti < tiles_cap:
                        packed_tile = (
                            ((b0 << Int32(1)) + k)
                            | (tidx << Int32(14))
                            | ((rr - Int32(1)) << Int32(24))
                        )
                        slot_tiles[ti] = packed_tile
                    k = k + Int32(1)
                if has_slots != Int32(0):
                    blk_base = Int32(2) + (G_eff << Int32(1))
                    bl = Int32(0)
                    while bl < nb:
                        rem_b = cnt - (bl << Int32(7))
                        h = Int32(2) if rem_b > Int32(64) else Int32(1)
                        slot_sched[blk_base + b0 + bl] = h << Int32(20)
                        bl = bl + Int32(1)

    if cutlass.const_expr(enable_se):
        if num_se > Int32(0):
            s = tidx
            while s < num_se:
                g = num_groups + s
                b0_s = blocks_total + s * nb_se
                masked_m[g] = n_se
                blk0[g] = b0_s
                if has_slots != Int32(0):
                    slot_sched[Int32(2) + g] = Int32(0)
                    if n_se > Int32(0):
                        c_se = n_se if n_se < Int32(0xFFFF) else Int32(0xFFFF)
                        slot_to_expert[active_total + s] = g
                        slot_sched[Int32(2) + G_eff + active_total + s] = g | (c_se << Int32(16))
                    if g >= active_all:
                        slot_to_expert[g] = Int32(-1)
                        slot_sched[Int32(2) + G_eff + g] = Int32(-1)
                s = s + Int32(_COMPACT_T256_THREADS)
            if with_tiles != Int32(0) and n_se > Int32(0):
                se_tiles_total = num_se * nt_se
                idx_t = tidx
                while idx_t < se_tiles_total:
                    s_t = Int32(0)
                    k_t = idx_t
                    if num_se != Int32(1):
                        s_t = idx_t // nt_se
                        k_t = idx_t - s_t * nt_se
                    ti = tiles_total + idx_t
                    b0_st = blocks_total + s_t * nb_se
                    left_t = n_se - (k_t << Int32(6))
                    rr_t = left_t if left_t < Int32(64) else Int32(64)
                    if ti < tiles_cap:
                        slot_tiles[ti] = (
                            ((b0_st << Int32(1)) + k_t)
                            | ((num_groups + s_t) << Int32(14))
                            | ((rr_t - Int32(1)) << Int32(24))
                        )
                    idx_t = idx_t + Int32(_COMPACT_T256_THREADS)
                if has_slots != Int32(0):
                    blk_base_se = Int32(2) + (G_eff << Int32(1))
                    se_blks_total = num_se * nb_se
                    idx_b = tidx
                    while idx_b < se_blks_total:
                        s_b = Int32(0)
                        bl_b = idx_b
                        if num_se != Int32(1):
                            s_b = idx_b // nb_se
                            bl_b = idx_b - s_b * nb_se
                        b0_sb = blocks_total + s_b * nb_se
                        rem_bs = n_se - (bl_b << Int32(7))
                        h_s = Int32(2) if rem_bs > Int32(64) else Int32(1)
                        slot_sched[blk_base_se + b0_sb + bl_b] = h_s << Int32(20)
                        idx_b = idx_b + Int32(_COMPACT_T256_THREADS)

    if with_tiles != Int32(0):
        tf = tiles_all + tidx
        while tf < tiles_cap:
            slot_tiles[tf] = Int32(-1)
            tf = tf + Int32(_COMPACT_T256_THREADS)
        if tidx == Int32(0):
            tt = tiles_cap if tiles_all > tiles_cap else tiles_all
            slot_tiles[tiles_cap] = tt

    if tidx == Int32(0):
        blk0[G_eff] = blocks_all
        if has_slots != Int32(0):
            slot_sched[0] = Int32(0)
            slot_sched[1] = Int32(0)


@cute.jit
def moe_build_routing_compact_t256_sm100(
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
    num_pairs: Int32,
    topk: Int32,
    num_groups: Int32,
    tiles_cap: Int32,
    has_slots: Int32,
    has_row_map: Int32,
    has_weights: Int32,
    want_ptrs: Int32,
    with_tiles: Int32,
    num_ps: Int32,
    ps_n0: Int32,
    ps_k0: Int32,
    ps_n1: Int32,
    ps_k1: Int32,
    ps_n2: Int32,
    ps_k2: Int32,
    ps_n3: Int32,
    ps_k3: Int32,
    pb00: Int64,
    pb01: Int64,
    pb02: Int64,
    pb10: Int64,
    pb11: Int64,
    pb12: Int64,
    pb20: Int64,
    pb21: Int64,
    pb22: Int64,
    pb30: Int64,
    pb31: Int64,
    pb32: Int64,
    st00: Int64,
    st01: Int64,
    st02: Int64,
    st10: Int64,
    st11: Int64,
    st12: Int64,
    st20: Int64,
    st21: Int64,
    st22: Int64,
    st30: Int64,
    st31: Int64,
    st32: Int64,
    pdl: Int32,
    stream: _cuda_drv.CUstream,
):
    if pdl != Int32(0):
        _moe_routing_compact_t256_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles, None,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            Int32(0), Int32(0), Int32(0), pdl, False,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_T256_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_t256_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles, None,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            Int32(0), Int32(0), Int32(0), pdl, False,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_T256_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def moe_build_routing_compact_t256_se_sm100(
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
    num_pairs: Int32,
    topk: Int32,
    num_groups: Int32,
    tiles_cap: Int32,
    has_slots: Int32,
    has_row_map: Int32,
    has_weights: Int32,
    with_tiles: Int32,
    num_se: Int32,
    num_tokens: Int32,
    has_n_valid: Int32,
    pdl: Int32,
    stream: _cuda_drv.CUstream,
):
    z32 = Int32(0)
    z64 = Int64(0)
    if pdl != Int32(0):
        _moe_routing_compact_t256_sm100_kernel(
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
            block=[_COMPACT_T256_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_t256_sm100_kernel(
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
            block=[_COMPACT_T256_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def _moe_routing_compact_small_pdl_sm100_kernel(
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
    num_pairs: Int32,
    topk: Int32,
    num_groups: Int32,
    has_slots: Int32,
    has_row_map: Int32,
    has_weights: Int32,
    num_ps: Int32,
    ps_n0: Int32,
    ps_k0: Int32,
    ps_n1: Int32,
    ps_k1: Int32,
    ps_n2: Int32,
    ps_k2: Int32,
    ps_n3: Int32,
    ps_k3: Int32,
    num_se: Int32,
    num_tokens: Int32,
    has_n_valid: Int32,
    pdl: Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(Int32, cute.make_layout((256,)), byte_alignment=16)
    s_bits = smem.allocate_tensor(Uint32, cute.make_layout((8,)), byte_alignment=16)

    if tidx < num_groups:
        s_cnt[tidx] = Int32(0)
    if tidx < Int32(8):
        s_bits[tidx] = Uint32(0)

    _pdl_prologue_gated(pdl, tidx, Int32(1))

    lane = tidx & Int32(31)
    warp = tidx >> Int32(5)

    active_pairs = num_pairs
    n_se = Int32(0)
    if cutlass.const_expr(enable_se):
        n_live_tok = num_tokens
        if has_n_valid != Int32(0):
            nv = n_valid_ptr[0]
            if nv < Int32(0):
                nv = Int32(0)
            if nv < n_live_tok:
                n_live_tok = nv
            ap = n_live_tok * topk
            if ap < active_pairs:
                active_pairs = ap
        if num_se > Int32(0):
            n_se = n_live_tok

    e = Int32(-1)
    if tidx < active_pairs:
        eid = topk_ids[tidx]
        if eid >= Int32(0) and eid < num_groups:
            e = eid
    cute.arch.barrier()

    rank = Int32(0)
    if e >= Int32(0):
        rank = cute.arch.atomic_add(s_cnt.iterator + e, Int32(1))
        bit_mask = Uint32(1) << Uint32(e & Int32(31))
        cute.arch.atomic_or(s_bits.iterator + (e >> Int32(5)), bit_mask)
    cute.arch.barrier()

    num_words = (num_groups + Int32(31)) >> Int32(5)
    word = s_bits[lane] if lane < num_words else Uint32(0)
    pc = Int32(cute.arch.popc(word))
    incl = pc
    for sh in cutlass.range_constexpr(3):
        off = 1 << sh
        v = _shfl_up_i32_moe(incl, Int32(off))
        if lane >= Int32(off):
            incl = incl + v
    excl = incl - pc
    active = _shfl_idx_i32(incl, num_words - Int32(1))

    ew = (e >> Int32(5)) if e >= Int32(0) else Int32(0)
    word_e = _shfl_idx_u32_local(word, ew)
    excl_e = _shfl_idx_i32(excl, ew)

    if tidx < num_pairs:
        if e < Int32(0):
            slot_of_flat[tidx] = Int32(-1)
        else:
            below_mask_e = (Uint32(1) << Uint32(e & Int32(31))) - Uint32(1)
            b0_e = excl_e + Int32(cute.arch.popc(word_e & below_mask_e))
            row = (b0_e << Int32(7)) + rank
            slot_of_flat[tidx] = row
            if has_row_map != Int32(0):
                row_map[row] = tidx // topk
            if has_weights != Int32(0):
                weight_of_slot[row] = topk_w[tidx]

    G_eff = (num_groups + num_se) if cutlass.const_expr(enable_se) else num_groups
    nb_se = Int32(0)
    active_all = active
    blocks_all = active
    if cutlass.const_expr(enable_se):
        nb_se = (n_se + Int32(127)) >> Int32(7)
        act_se = num_se if n_se > Int32(0) else Int32(0)
        active_all = active + act_se
        blocks_all = active + num_se * nb_se

    word_g = _shfl_idx_u32_local(word, warp)
    excl_g = _shfl_idx_i32(excl, warp)
    if tidx < num_groups:
        below_mask_g = (Uint32(1) << Uint32(lane)) - Uint32(1)
        b0_g = excl_g + Int32(cute.arch.popc(word_g & below_mask_g))
        cnt = s_cnt[tidx]
        masked_m[tidx] = cnt
        blk0[tidx] = b0_g
        if cutlass.const_expr(not enable_se):
            if num_ps > Int32(0):
                _emit_problem_shapes(
                    problem_shapes, tidx, num_groups, cnt, num_ps,
                    ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
                )
        if has_slots != Int32(0):
            slot_sched[Int32(2) + tidx] = Int32(0)
            if cnt > Int32(0):
                c_clamp = cnt if cnt < Int32(0xFFFF) else Int32(0xFFFF)
                slot_to_expert[b0_g] = tidx
                slot_sched[Int32(2) + G_eff + b0_g] = tidx | (c_clamp << Int32(16))
            if tidx >= active_all:
                slot_to_expert[tidx] = Int32(-1)
                slot_sched[Int32(2) + G_eff + tidx] = Int32(-1)

    if cutlass.const_expr(enable_se):
        if num_se > Int32(0):
            s = tidx
            while s < num_se:
                g = num_groups + s
                b0_s = active + s * nb_se
                masked_m[g] = n_se
                blk0[g] = b0_s
                if has_slots != Int32(0):
                    slot_sched[Int32(2) + g] = Int32(0)
                    if n_se > Int32(0):
                        c_se = n_se if n_se < Int32(0xFFFF) else Int32(0xFFFF)
                        slot_to_expert[active + s] = g
                        slot_sched[Int32(2) + G_eff + active + s] = g | (c_se << Int32(16))
                    if g >= active_all:
                        slot_to_expert[g] = Int32(-1)
                        slot_sched[Int32(2) + G_eff + g] = Int32(-1)
                s = s + Int32(_COMPACT_T256_THREADS)

    if tidx == Int32(0):
        blk0[G_eff] = blocks_all
        if has_slots != Int32(0):
            slot_sched[0] = Int32(0)
            slot_sched[1] = Int32(0)


@cute.jit
def moe_build_routing_compact_small_pdl_sm100(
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
    num_pairs: Int32,
    topk: Int32,
    num_groups: Int32,
    has_slots: Int32,
    has_row_map: Int32,
    has_weights: Int32,
    num_ps: Int32,
    ps_n0: Int32,
    ps_k0: Int32,
    ps_n1: Int32,
    ps_k1: Int32,
    ps_n2: Int32,
    ps_k2: Int32,
    ps_n3: Int32,
    ps_k3: Int32,
    pdl: Int32,
    stream: _cuda_drv.CUstream,
):
    if pdl != Int32(0):
        _moe_routing_compact_small_pdl_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, row_map, weight_of_slot, None, num_pairs, topk, num_groups,
            has_slots, has_row_map, has_weights, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            Int32(0), Int32(0), Int32(0), pdl, False,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_T256_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_small_pdl_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, row_map, weight_of_slot, None, num_pairs, topk, num_groups,
            has_slots, has_row_map, has_weights, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            Int32(0), Int32(0), Int32(0), pdl, False,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_T256_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def moe_build_routing_compact_small_pdl_se_sm100(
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
    num_pairs: Int32,
    topk: Int32,
    num_groups: Int32,
    has_slots: Int32,
    has_row_map: Int32,
    has_weights: Int32,
    num_se: Int32,
    num_tokens: Int32,
    has_n_valid: Int32,
    pdl: Int32,
    stream: _cuda_drv.CUstream,
):
    z32 = Int32(0)
    if pdl != Int32(0):
        _moe_routing_compact_small_pdl_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            None, row_map, weight_of_slot, n_valid_ptr, num_pairs, topk, num_groups,
            has_slots, has_row_map, has_weights, z32,
            z32, z32, z32, z32, z32, z32, z32, z32,
            num_se, num_tokens, has_n_valid, pdl, True,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_T256_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_small_pdl_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            None, row_map, weight_of_slot, n_valid_ptr, num_pairs, topk, num_groups,
            has_slots, has_row_map, has_weights, z32,
            z32, z32, z32, z32, z32, z32, z32, z32,
            num_se, num_tokens, has_n_valid, pdl, True,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_T256_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
