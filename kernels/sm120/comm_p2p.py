"""SM120 (RTX 5090 / sm_120a) CuTe-DSL AOT PCIe Gen 5 P2P Communication Kernels.

Push-only, zero-peer-atomic, deterministic 2-rank CUDA-IPC collective kernel family:
  1. p2p_selftest_sm120            - Bounded-timeout 2-phase BAR1 byte-pattern self-test
  2. p2p_allreduce_sm120           - Standalone P2P All-Reduce / Reduce-Scatter (bf16 [M, H])
  3. p2p_allreduce_rmsnorm_sm120   - Fused P2P AR/RS + Residual Add + RMSNorm
  4. moe_combine_p2p_sm120         - Fused MoE Combine + P2P All-Reduce / Reduce-Scatter
  5. moe_combine_p2p_rmsnorm_sm120 - Fused MoE Combine + P2P AR/RS + Residual Add + RMSNorm

Micro-architecture (RTX 5090 PCIe Gen 5 PHB physical limits):
  - Decode Fast Path (active_rows <= MAX_CTAS, H <= 2048):
      1 row per CTA, 256 threads (8 warps), 1 vector (8 bf16 = 16 B) per thread.
      Local row stays 100% in registers across push -> bar.sync -> T0 st.release.sys ->
      T0 ld.acquire.sys poll -> L2-coherent ld.global.cg -> fixed-rank-order FP32 sum.
      In reduce_scatter mode, our own row's combine overlaps the PCIe flight time!
  - Prefill Warp-Specialized Producer/Consumer Streaming Path (active_rows > MAX_CTAS):
      Within each 256-thread CTA, Warps 0..3 (128 Producer threads) continuously push
      contiguous per-CTA slices of chunk `c` via 128-bit streaming posted writes
      (st.global.cs.v4.u32) + bar.sync 1,128 + T0 st.release.sys, while Warps 4..7
      (128 Consumer threads) SIMULTANEOUSLY poll `prev_ep` + bar.sync 2,128 + reduce
      (and optional RMSNorm) chunk `c - 1` from the 96 MiB L2 cache!
      This completely hides local reduce & RMSNorm behind PCIe Gen 5 TX, approaching
      the 55.6 GB/s hardware bidirectional DMA ceiling.
  - Race-free 4-slot ring + private per-CTA staging slices + per-CTA device epoch:
      Every CTA `b` owns the disjoint staging row interval
      `[b * slot_rows_per_cta, (b + 1) * slot_rows_per_cta)` across ALL batch sizes M
      and reduce modes. With 1-chunk lookahead pipelining synchronized by bar.sync 0
      between chunks, |ep_r0 - ep_r1| <= 2 so at most 3 slots are ever live; NUM_SLOTS=4
      is mathematically race-free across unlimited back-to-back CUDA Graph replays.
  - Zero peer atomics, deterministic fixed rank order (rank 0 + rank 1), bit-identical
    across ranks and across eager/graph replays.
  - Never add `from __future__ import annotations` in this file (CuTe-DSL 4.6.2 rule).
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import ldg128_nc, stg128_u32
from kernels.common.mma_sm120 import f32x2_to_bf16x2, fma_rn_f32
from kernels.common.quant_math import (
    add_rn_f32x2,
    div_rn_f32,
    fma_rn_f32x2,
    mul_rn_f32x2,
    shfl_bfly_f32,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import pdl_launch_dependents_fence, pdl_wait_fence, sync_warp

_BLOCK_THREADS = 256
_HALF_THREADS = 128
_NUM_WARPS = 8
_HALF_WARPS = 4
_SELFTEST_MAGIC = 0x5F503250  # "_P2P"
_SELFTEST_ACK_BASE = 0xA0000000


# =============================================================================
# Local PTX Primitives (Posted Stores, Named Barriers, System-Scope Sync)
# =============================================================================

@dsl_user_op
def _bar_sync_named(bar_id: int, thread_count: int, *, loc=None, ip=None):
    """Named CTA partial barrier (`bar.sync id, count`) for warp-specialized producer/consumer."""
    llvm.inline_asm(
        None,
        [],
        f"bar.sync {int(bar_id)}, {int(thread_count)};",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_v4_u32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    v2: cutlass.Uint32,
    v3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v3).ir_value(loc=loc, ip=ip),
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
def _ld_global_cg_v4_u32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def _ld_global_cg_u32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.u32 $0, [$1];",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _st_global_cs_u32(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_u32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.u32 $0, [$1];",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _st_global_u32(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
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
def _fence_acq_rel_sys(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.sys;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_relaxed_sys_u32(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.sys.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_release_sys_u32(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.release.sys.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_sys_u32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.acquire.sys.global.u32 $0, [$1];",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _u32_ge_wrap(v: cutlass.Uint32, target: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(v).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(target).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .u32 diff;\n"
        "  .reg .pred p;\n"
        "  sub.u32 diff, $1, $2;\n"
        "  setp.ge.s32 p, diff, 0;\n"
        "  selp.s32 $0, 1, 0, p;\n"
        "}",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _globaltimer_u64(*, loc=None, ip=None) -> cutlass.Uint64:
    res = llvm.inline_asm(
        T.i64(),
        [],
        "mov.u64 $0, %globaltimer;",
        "=l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint64(res)


@dsl_user_op
def _trap_device(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sqrt_rn_f32(x: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
        "sqrt.rn.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


# =============================================================================
# Composable Device Building Blocks (Sync, Combine, Rank-Ordered Reduce, RMSNorm)
# =============================================================================

@cute.jit
def _poll_flag_single_thread(
    local_flag_addr: cutlass.Uint64,
    target_ep: cutlass.Uint32,
    max_spin: cutlass.Uint64,
):
    spin = cutlass.Uint64(0)
    done = cutlass.Int32(0)
    while done == cutlass.Int32(0):
        v = _ld_acquire_sys_u32(local_flag_addr)
        if _u32_ge_wrap(v, target_ep) != cutlass.Int32(0):
            done = cutlass.Int32(1)
        else:
            if max_spin != cutlass.Uint64(0):
                spin = spin + cutlass.Uint64(1)
                if spin >= max_spin:
                    _trap_device()


@cute.jit
def _p2p_signal_peer_full(
    peer_flag_addr: cutlass.Uint64,
    ep: cutlass.Uint32,
    tidx: cutlass.Int32,
    sync_mode: cutlass.Int32,
):
    """Order posted PCIe writes across all 256 threads and signal peer flag."""
    _ = sync_mode
    # Standard PTX 8.5 cumulativity: bar.sync (acq_rel.cta) -> T0 st.release.sys
    cute.arch.barrier()
    if tidx == cutlass.Int32(0):
        _st_release_sys_u32(peer_flag_addr, ep)


@cute.jit
def _p2p_signal_peer_producers(
    peer_flag_addr: cutlass.Uint64,
    ep: cutlass.Uint32,
    tidx: cutlass.Int32,
    sync_mode: cutlass.Int32,
):
    """Order posted PCIe writes across the 128 Producer threads (Warps 0..3) and signal peer."""
    _ = sync_mode
    _bar_sync_named(1, _HALF_THREADS)
    if tidx == cutlass.Int32(0):
        _st_release_sys_u32(peer_flag_addr, ep)


@cute.jit
def _combine_row_vec(
    dn_base: cutlass.Uint64,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    bias_base: cutlass.Uint64,
    bias_scale: cute.Tensor,
    row_idx: cutlass.Int32,
    col_byte_off: cutlass.Uint64,
    row_bytes: cutlass.Uint64,
    topk: cutlass.Int32,
    has_pre_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    UNROLL_TOPK: cutlass.Constexpr[int] = 0,
):
    """Bit-exact moe_combine FP32 weighted sum over topk + optional pre-reduce bias."""
    a0 = cutlass.Float32(0.0)
    a1 = cutlass.Float32(0.0)
    a2 = cutlass.Float32(0.0)
    a3 = cutlass.Float32(0.0)
    a4 = cutlass.Float32(0.0)
    a5 = cutlass.Float32(0.0)
    a6 = cutlass.Float32(0.0)
    a7 = cutlass.Float32(0.0)

    pair_base = cutlass.Int64(row_idx) * cutlass.Int64(topk)
    if cutlass.const_expr(UNROLL_TOPK == 1):
        for j in cutlass.range(topk, unroll=1):
            slot = slot_of_flat[pair_base + cutlass.Int64(j)]
            if slot >= cutlass.Int32(0):
                w = topk_w[pair_base + cutlass.Int64(j)]
                u0, u1, u2, u3 = ldg128_nc(dn_base + cutlass.Uint64(slot) * row_bytes + col_byte_off)
                f0, f1 = unpack_bf16x2_to_f32_pair(u0)
                a0, a1 = fma_rn_f32x2(w, w, f0, f1, a0, a1)
                f2, f3 = unpack_bf16x2_to_f32_pair(u1)
                a2, a3 = fma_rn_f32x2(w, w, f2, f3, a2, a3)
                f4, f5 = unpack_bf16x2_to_f32_pair(u2)
                a4, a5 = fma_rn_f32x2(w, w, f4, f5, a4, a5)
                f6, f7 = unpack_bf16x2_to_f32_pair(u3)
                a6, a7 = fma_rn_f32x2(w, w, f6, f7, a6, a7)
    else:
        j = cutlass.Int32(0)
        while j < topk:
            slot = slot_of_flat[pair_base + cutlass.Int64(j)]
            if slot >= cutlass.Int32(0):
                w = topk_w[pair_base + cutlass.Int64(j)]
                u0, u1, u2, u3 = ldg128_nc(dn_base + cutlass.Uint64(slot) * row_bytes + col_byte_off)
                f0, f1 = unpack_bf16x2_to_f32_pair(u0)
                a0, a1 = fma_rn_f32x2(w, w, f0, f1, a0, a1)
                f2, f3 = unpack_bf16x2_to_f32_pair(u1)
                a2, a3 = fma_rn_f32x2(w, w, f2, f3, a2, a3)
                f4, f5 = unpack_bf16x2_to_f32_pair(u2)
                a4, a5 = fma_rn_f32x2(w, w, f4, f5, a4, a5)
                f6, f7 = unpack_bf16x2_to_f32_pair(u3)
                a6, a7 = fma_rn_f32x2(w, w, f6, f7, a6, a7)
            j = j + cutlass.Int32(1)

    if has_pre_bias != cutlass.Int32(0):
        bs = cutlass.Float32(1.0)
        if has_bias_scale != cutlass.Int32(0):
            bs = bias_scale[cutlass.Int64(row_idx)]
        bu0, bu1, bu2, bu3 = ldg128_nc(bias_base + cutlass.Uint64(row_idx) * row_bytes + col_byte_off)
        bf0, bf1 = unpack_bf16x2_to_f32_pair(bu0)
        a0, a1 = fma_rn_f32x2(bs, bs, bf0, bf1, a0, a1)
        bf2, bf3 = unpack_bf16x2_to_f32_pair(bu1)
        a2, a3 = fma_rn_f32x2(bs, bs, bf2, bf3, a2, a3)
        bf4, bf5 = unpack_bf16x2_to_f32_pair(bu2)
        a4, a5 = fma_rn_f32x2(bs, bs, bf4, bf5, a4, a5)
        bf6, bf7 = unpack_bf16x2_to_f32_pair(bu3)
        a6, a7 = fma_rn_f32x2(bs, bs, bf6, bf7, a6, a7)

    return (
        f32x2_to_bf16x2(a0, a1),
        f32x2_to_bf16x2(a2, a3),
        f32x2_to_bf16x2(a4, a5),
        f32x2_to_bf16x2(a6, a7),
    )


@cute.jit
def _rank_sum_pair_bf16x2(p: cutlass.Uint32, q: cutlass.Uint32, rank: cutlass.Int32) -> cutlass.Uint32:
    mf0, mf1 = unpack_bf16x2_to_f32_pair(p)
    pf0, pf1 = unpack_bf16x2_to_f32_pair(q)
    s0 = cutlass.Float32(0.0)
    s1 = cutlass.Float32(0.0)
    if rank == cutlass.Int32(0):
        s0, s1 = add_rn_f32x2(mf0, mf1, pf0, pf1)
    else:
        s0, s1 = add_rn_f32x2(pf0, pf1, mf0, mf1)
    return f32x2_to_bf16x2(s0, s1)


@cute.jit
def _rank_ordered_reduce_bf16x8(
    p0: cutlass.Uint32,
    p1: cutlass.Uint32,
    p2: cutlass.Uint32,
    p3: cutlass.Uint32,
    q0: cutlass.Uint32,
    q1: cutlass.Uint32,
    q2: cutlass.Uint32,
    q3: cutlass.Uint32,
    rank: cutlass.Int32,
):
    return (
        _rank_sum_pair_bf16x2(p0, q0, rank),
        _rank_sum_pair_bf16x2(p1, q1, rank),
        _rank_sum_pair_bf16x2(p2, q2, rank),
        _rank_sum_pair_bf16x2(p3, q3, rank),
    )


@cute.jit
def _apply_post_bias_bf16x8(
    o0: cutlass.Uint32,
    o1: cutlass.Uint32,
    o2: cutlass.Uint32,
    o3: cutlass.Uint32,
    bias_base: cutlass.Uint64,
    bias_scale: cute.Tensor,
    out_row: cutlass.Int32,
    col_byte_off: cutlass.Uint64,
    row_bytes: cutlass.Uint64,
    has_post_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
):
    r0 = o0
    r1 = o1
    r2 = o2
    r3 = o3
    if has_post_bias != cutlass.Int32(0):
        bs = cutlass.Float32(1.0)
        if has_bias_scale != cutlass.Int32(0):
            bs = bias_scale[cutlass.Int64(out_row)]
        bu0, bu1, bu2, bu3 = ldg128_nc(bias_base + cutlass.Uint64(out_row) * row_bytes + col_byte_off)
        f0, f1 = unpack_bf16x2_to_f32_pair(o0)
        bf0, bf1 = unpack_bf16x2_to_f32_pair(bu0)
        f0, f1 = fma_rn_f32x2(bs, bs, bf0, bf1, f0, f1)
        r0 = f32x2_to_bf16x2(f0, f1)

        f2, f3 = unpack_bf16x2_to_f32_pair(o1)
        bf2, bf3 = unpack_bf16x2_to_f32_pair(bu1)
        f2, f3 = fma_rn_f32x2(bs, bs, bf2, bf3, f2, f3)
        r1 = f32x2_to_bf16x2(f2, f3)

        f4, f5 = unpack_bf16x2_to_f32_pair(o2)
        bf4, bf5 = unpack_bf16x2_to_f32_pair(bu2)
        f4, f5 = fma_rn_f32x2(bs, bs, bf4, bf5, f4, f5)
        r2 = f32x2_to_bf16x2(f4, f5)

        f6, f7 = unpack_bf16x2_to_f32_pair(o3)
        bf6, bf7 = unpack_bf16x2_to_f32_pair(bu3)
        f6, f7 = fma_rn_f32x2(bs, bs, bf6, bf7, f6, f7)
        r3 = f32x2_to_bf16x2(f6, f7)
    return r0, r1, r2, r3


@cute.jit
def _norm_pair_bf16x2(
    r0: cutlass.Float32,
    r1: cutlass.Float32,
    wu: cutlass.Uint32,
    inv_rms: cutlass.Float32,
    offset: cutlass.Float32,
) -> cutlass.Uint32:
    w0, w1 = unpack_bf16x2_to_f32_pair(wu)
    w0, w1 = add_rn_f32x2(w0, w1, offset, offset)
    n0, n1 = mul_rn_f32x2(r0, r1, inv_rms, inv_rms)
    n0, n1 = mul_rn_f32x2(n0, n1, w0, w1)
    return f32x2_to_bf16x2(n0, n1)


@cute.jit
def _warp_sum_f32(val: cutlass.Float32) -> cutlass.Float32:
    sync_warp()
    v = val + shfl_bfly_f32(val, cutlass.Int32(16))
    v = v + shfl_bfly_f32(v, cutlass.Int32(8))
    v = v + shfl_bfly_f32(v, cutlass.Int32(4))
    v = v + shfl_bfly_f32(v, cutlass.Int32(2))
    v = v + shfl_bfly_f32(v, cutlass.Int32(1))
    return v


@cute.jit
def _cta_inv_rms_8warps(
    thread_sq: cutlass.Float32,
    s_warp: cute.Tensor,
    s_inv_rms: cute.Tensor,
    tidx: cutlass.Int32,
    H: cutlass.Int32,
    norm_eps: cutlass.Float32,
) -> cutlass.Float32:
    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    v = _warp_sum_f32(thread_sq)
    if lane == cutlass.Int32(0):
        s_warp[warp] = v
    cute.arch.barrier()
    if tidx == cutlass.Int32(0):
        tot = s_warp[0] + s_warp[1]
        tot = tot + s_warp[2]
        tot = tot + s_warp[3]
        tot = tot + s_warp[4]
        tot = tot + s_warp[5]
        tot = tot + s_warp[6]
        tot = tot + s_warp[7]
        mean_sq = div_rn_f32(tot, cutlass.Float32(H))
        s_inv_rms[0] = div_rn_f32(cutlass.Float32(1.0), _sqrt_rn_f32(mean_sq + norm_eps))
    cute.arch.barrier()
    return s_inv_rms[0]


@cute.jit
def _consumer_inv_rms_4warps(
    thread_sq: cutlass.Float32,
    s_warp: cute.Tensor,
    s_inv_rms: cute.Tensor,
    ctid: cutlass.Int32,
    H: cutlass.Int32,
    norm_eps: cutlass.Float32,
) -> cutlass.Float32:
    """4-warp (128-thread Consumer group) deterministic RMS reduction using bar.sync 2, 128."""
    warp = ctid >> cutlass.Int32(5)
    lane = ctid & cutlass.Int32(31)
    v = _warp_sum_f32(thread_sq)
    if lane == cutlass.Int32(0):
        s_warp[warp] = v
    _bar_sync_named(2, _HALF_THREADS)
    if ctid == cutlass.Int32(0):
        tot = s_warp[0] + s_warp[1]
        tot = tot + s_warp[2]
        tot = tot + s_warp[3]
        mean_sq = div_rn_f32(tot, cutlass.Float32(H))
        s_inv_rms[0] = div_rn_f32(cutlass.Float32(1.0), _sqrt_rn_f32(mean_sq + norm_eps))
    _bar_sync_named(2, _HALF_THREADS)
    return s_inv_rms[0]


@cute.jit
def _rmsnorm_store_single_pass(
    o0: cutlass.Uint32,
    o1: cutlass.Uint32,
    o2: cutlass.Uint32,
    o3: cutlass.Uint32,
    res_in_i64: cute.Tensor,
    norm_w_i64: cute.Tensor,
    norm_out_i64: cute.Tensor,
    res_out_i64: cute.Tensor,
    s_warp: cute.Tensor,
    s_inv_rms: cute.Tensor,
    out_row: cutlass.Int32,
    tidx: cutlass.Int32,
    h_vec: cutlass.Int32,
    H: cutlass.Int32,
    row_bytes: cutlass.Uint64,
    norm_eps: cutlass.Float32,
    norm_weight_offset: cutlass.Float32,
):
    """Single-pass (H <= 2048, 256 threads) fused residual add + RMSNorm kept 100% in registers."""
    r0 = cutlass.Float32(0.0)
    r1 = cutlass.Float32(0.0)
    r2 = cutlass.Float32(0.0)
    r3 = cutlass.Float32(0.0)
    r4 = cutlass.Float32(0.0)
    r5 = cutlass.Float32(0.0)
    r6 = cutlass.Float32(0.0)
    r7 = cutlass.Float32(0.0)
    sq = cutlass.Float32(0.0)
    row_off = cutlass.Uint64(out_row) * row_bytes
    col_off = cutlass.Uint64(tidx) << cutlass.Uint64(4)
    if tidx < h_vec:
        res_in_base = cutlass.Uint64(res_in_i64.iterator.toint())
        res_out_base = cutlass.Uint64(res_out_i64.iterator.toint())
        ru0, ru1, ru2, ru3 = ldg128_nc(res_in_base + row_off + col_off)

        x0, x1 = unpack_bf16x2_to_f32_pair(o0)
        ri0, ri1 = unpack_bf16x2_to_f32_pair(ru0)
        r0, r1 = add_rn_f32x2(x0, x1, ri0, ri1)
        ro0 = f32x2_to_bf16x2(r0, r1)
        sq = fma_rn_f32(r0, r0, sq)
        sq = fma_rn_f32(r1, r1, sq)

        x2, x3 = unpack_bf16x2_to_f32_pair(o1)
        ri2, ri3 = unpack_bf16x2_to_f32_pair(ru1)
        r2, r3 = add_rn_f32x2(x2, x3, ri2, ri3)
        ro1 = f32x2_to_bf16x2(r2, r3)
        sq = fma_rn_f32(r2, r2, sq)
        sq = fma_rn_f32(r3, r3, sq)

        x4, x5 = unpack_bf16x2_to_f32_pair(o2)
        ri4, ri5 = unpack_bf16x2_to_f32_pair(ru2)
        r4, r5 = add_rn_f32x2(x4, x5, ri4, ri5)
        ro2 = f32x2_to_bf16x2(r4, r5)
        sq = fma_rn_f32(r4, r4, sq)
        sq = fma_rn_f32(r5, r5, sq)

        x6, x7 = unpack_bf16x2_to_f32_pair(o3)
        ri6, ri7 = unpack_bf16x2_to_f32_pair(ru3)
        r6, r7 = add_rn_f32x2(x6, x7, ri6, ri7)
        ro3 = f32x2_to_bf16x2(r6, r7)
        sq = fma_rn_f32(r6, r6, sq)
        sq = fma_rn_f32(r7, r7, sq)

        stg128_u32(res_out_base + row_off + col_off, ro0, ro1, ro2, ro3)

    inv_rms = _cta_inv_rms_8warps(sq, s_warp, s_inv_rms, tidx, H, norm_eps)

    if tidx < h_vec:
        norm_w_base = cutlass.Uint64(norm_w_i64.iterator.toint())
        norm_out_base = cutlass.Uint64(norm_out_i64.iterator.toint())
        wu0, wu1, wu2, wu3 = ldg128_nc(norm_w_base + col_off)
        no0 = _norm_pair_bf16x2(r0, r1, wu0, inv_rms, norm_weight_offset)
        no1 = _norm_pair_bf16x2(r2, r3, wu1, inv_rms, norm_weight_offset)
        no2 = _norm_pair_bf16x2(r4, r5, wu2, inv_rms, norm_weight_offset)
        no3 = _norm_pair_bf16x2(r6, r7, wu3, inv_rms, norm_weight_offset)
        stg128_u32(norm_out_base + row_off + col_off, no0, no1, no2, no3)


@cute.jit
def _rmsnorm_row_consumer_4w(
    local_src_base: cutlass.Uint64,
    local_src_row: cutlass.Int32,
    recv_row_addr: cutlass.Uint64,
    bias_base: cutlass.Uint64,
    bias_scale: cute.Tensor,
    res_in_i64: cute.Tensor,
    norm_w_i64: cute.Tensor,
    norm_out_i64: cute.Tensor,
    res_out_i64: cute.Tensor,
    s_warp: cute.Tensor,
    s_inv_rms: cute.Tensor,
    out_row: cutlass.Int32,
    ctid: cutlass.Int32,
    h_vec: cutlass.Int32,
    H: cutlass.Int32,
    row_bytes: cutlass.Uint64,
    rank: cutlass.Int32,
    use_cg_src: cutlass.Int32,
    has_post_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    norm_eps: cutlass.Float32,
    norm_weight_offset: cutlass.Float32,
):
    """4-warp (128-thread Consumer group) general reduce + residual add + RMSNorm for one row."""
    out_row_off = cutlass.Uint64(out_row) * row_bytes
    src_row_off = cutlass.Uint64(local_src_row) * row_bytes
    res_in_base = cutlass.Uint64(res_in_i64.iterator.toint())
    res_out_base = cutlass.Uint64(res_out_i64.iterator.toint())

    sq = cutlass.Float32(0.0)
    c = ctid
    while c < h_vec:
        col_off = cutlass.Uint64(c) << cutlass.Uint64(4)
        p0 = cutlass.Uint32(0)
        p1 = cutlass.Uint32(0)
        p2 = cutlass.Uint32(0)
        p3 = cutlass.Uint32(0)
        if use_cg_src != cutlass.Int32(0):
            p0, p1, p2, p3 = _ld_global_cg_v4_u32(local_src_base + src_row_off + col_off)
        else:
            p0, p1, p2, p3 = ldg128_nc(local_src_base + src_row_off + col_off)
        q0, q1, q2, q3 = _ld_global_cg_v4_u32(recv_row_addr + col_off)
        o0, o1, o2, o3 = _rank_ordered_reduce_bf16x8(p0, p1, p2, p3, q0, q1, q2, q3, rank)
        o0, o1, o2, o3 = _apply_post_bias_bf16x8(
            o0, o1, o2, o3, bias_base, bias_scale, out_row, col_off, row_bytes, has_post_bias, has_bias_scale,
        )
        ru0, ru1, ru2, ru3 = ldg128_nc(res_in_base + out_row_off + col_off)

        x0, x1 = unpack_bf16x2_to_f32_pair(o0)
        ri0, ri1 = unpack_bf16x2_to_f32_pair(ru0)
        r0, r1 = add_rn_f32x2(x0, x1, ri0, ri1)
        ro0 = f32x2_to_bf16x2(r0, r1)
        sq = fma_rn_f32(r0, r0, sq)
        sq = fma_rn_f32(r1, r1, sq)

        x2, x3 = unpack_bf16x2_to_f32_pair(o1)
        ri2, ri3 = unpack_bf16x2_to_f32_pair(ru1)
        r2, r3 = add_rn_f32x2(x2, x3, ri2, ri3)
        ro1 = f32x2_to_bf16x2(r2, r3)
        sq = fma_rn_f32(r2, r2, sq)
        sq = fma_rn_f32(r3, r3, sq)

        x4, x5 = unpack_bf16x2_to_f32_pair(o2)
        ri4, ri5 = unpack_bf16x2_to_f32_pair(ru2)
        r4, r5 = add_rn_f32x2(x4, x5, ri4, ri5)
        ro2 = f32x2_to_bf16x2(r4, r5)
        sq = fma_rn_f32(r4, r4, sq)
        sq = fma_rn_f32(r5, r5, sq)

        x6, x7 = unpack_bf16x2_to_f32_pair(o3)
        ri6, ri7 = unpack_bf16x2_to_f32_pair(ru3)
        r6, r7 = add_rn_f32x2(x6, x7, ri6, ri7)
        ro3 = f32x2_to_bf16x2(r6, r7)
        sq = fma_rn_f32(r6, r6, sq)
        sq = fma_rn_f32(r7, r7, sq)

        stg128_u32(res_out_base + out_row_off + col_off, ro0, ro1, ro2, ro3)
        c = c + cutlass.Int32(_HALF_THREADS)

    inv_rms = _consumer_inv_rms_4warps(sq, s_warp, s_inv_rms, ctid, H, norm_eps)

    norm_w_base = cutlass.Uint64(norm_w_i64.iterator.toint())
    norm_out_base = cutlass.Uint64(norm_out_i64.iterator.toint())
    c2 = ctid
    while c2 < h_vec:
        col_off = cutlass.Uint64(c2) << cutlass.Uint64(4)
        ru0, ru1, ru2, ru3 = _ld_global_cg_v4_u32(res_out_base + out_row_off + col_off)
        wu0, wu1, wu2, wu3 = ldg128_nc(norm_w_base + col_off)
        r0, r1 = unpack_bf16x2_to_f32_pair(ru0)
        no0 = _norm_pair_bf16x2(r0, r1, wu0, inv_rms, norm_weight_offset)
        r2, r3 = unpack_bf16x2_to_f32_pair(ru1)
        no1 = _norm_pair_bf16x2(r2, r3, wu1, inv_rms, norm_weight_offset)
        r4, r5 = unpack_bf16x2_to_f32_pair(ru2)
        no2 = _norm_pair_bf16x2(r4, r5, wu2, inv_rms, norm_weight_offset)
        r6, r7 = unpack_bf16x2_to_f32_pair(ru3)
        no3 = _norm_pair_bf16x2(r6, r7, wu3, inv_rms, norm_weight_offset)
        stg128_u32(norm_out_base + out_row_off + col_off, no0, no1, no2, no3)
        c2 = c2 + cutlass.Int32(_HALF_THREADS)


# =============================================================================
# 1. Bounded-Timeout Two-Phase BAR1 P2P Data Self-Test
# =============================================================================

@cute.jit
def _selftest_pattern(rank: cutlass.Uint32, idx: cutlass.Uint32) -> cutlass.Uint32:
    r_mix = (rank + cutlass.Uint32(1)) * cutlass.Uint32(0x9E3779B9)
    i_mix = idx * cutlass.Uint32(0x85EBCA6B)
    return r_mix ^ i_mix ^ cutlass.Uint32(0xA55A5AA5)


@cute.kernel
def _p2p_selftest_sm120_kernel(
    status_out: cute.Tensor,
    local_selftest_i64: cutlass.Int64,
    peer_selftest_i64: cutlass.Int64,
    rank: cutlass.Int32,
    timeout_ns_i64: cutlass.Int64,
):
    tidx, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    s_err = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)

    if tidx < cutlass.Int32(4):
        s_err[tidx] = cutlass.Int32(0)
    cute.arch.barrier()

    local_base = cutlass.Uint64(local_selftest_i64)
    peer_base = cutlass.Uint64(peer_selftest_i64)
    local_flag = local_base + cutlass.Uint64(1024)
    peer_flag = peer_base + cutlass.Uint64(1024)
    local_ack = local_base + cutlass.Uint64(1152)
    peer_ack = peer_base + cutlass.Uint64(1152)
    timeout_ns = cutlass.Uint64(timeout_ns_i64)

    my_rank_u = cutlass.Uint32(rank)
    peer_rank_u = cutlass.Uint32(cutlass.Int32(1) - rank)

    my_word = _selftest_pattern(my_rank_u, cutlass.Uint32(tidx))
    _st_global_cs_u32(peer_base + (cutlass.Uint64(tidx) << cutlass.Uint64(2)), my_word)
    cute.arch.barrier()
    if tidx == cutlass.Int32(0):
        _st_release_sys_u32(peer_flag, cutlass.Uint32(_SELFTEST_MAGIC))

    if tidx == cutlass.Int32(0):
        t0 = _globaltimer_u64()
        done = cutlass.Int32(0)
        while done == cutlass.Int32(0):
            v = _ld_acquire_sys_u32(local_flag)
            if v == cutlass.Uint32(_SELFTEST_MAGIC):
                done = cutlass.Int32(1)
            else:
                elapsed = _globaltimer_u64() - t0
                if elapsed >= timeout_ns:
                    s_err[0] = cutlass.Int32(1)
                    done = cutlass.Int32(1)
    cute.arch.barrier()

    if s_err[0] == cutlass.Int32(0):
        obs = _ld_global_cg_u32(local_base + (cutlass.Uint64(tidx) << cutlass.Uint64(2)))
        exp = _selftest_pattern(peer_rank_u, cutlass.Uint32(tidx))
        if obs != exp:
            old = cute.arch.atomic_add(s_err.iterator, cutlass.Int32(1))
            if old == cutlass.Int32(0):
                s_err[1] = tidx
                s_err[2] = cutlass.Int32(exp)
                s_err[3] = cutlass.Int32(obs)
    cute.arch.barrier()

    if tidx == cutlass.Int32(0):
        local_code = cutlass.Int32(0)
        if s_err[0] == cutlass.Int32(1):
            local_code = cutlass.Int32(1)
        else:
            if s_err[0] > cutlass.Int32(0):
                local_code = cutlass.Int32(2)

        ack_val = cutlass.Uint32(_SELFTEST_ACK_BASE) | cutlass.Uint32(local_code)
        _st_release_sys_u32(peer_ack, ack_val)

        final_code = local_code
        if local_code == cutlass.Int32(0):
            t1 = _globaltimer_u64()
            done2 = cutlass.Int32(0)
            while done2 == cutlass.Int32(0):
                av = _ld_acquire_sys_u32(local_ack)
                if (av & cutlass.Uint32(0xFFFF0000)) == cutlass.Uint32(_SELFTEST_ACK_BASE):
                    peer_code = av & cutlass.Uint32(0xFFFF)
                    if peer_code != cutlass.Uint32(0):
                        final_code = cutlass.Int32(3)
                    done2 = cutlass.Int32(1)
                else:
                    elapsed2 = _globaltimer_u64() - t1
                    if elapsed2 >= timeout_ns:
                        final_code = cutlass.Int32(4)
                        done2 = cutlass.Int32(1)

        status_out[0] = final_code
        status_out[1] = s_err[1]
        status_out[2] = s_err[2]
        status_out[3] = s_err[3]


@cute.jit
def p2p_selftest_sm120(
    status_out: cute.Tensor,
    local_selftest_i64: cutlass.Int64,
    peer_selftest_i64: cutlass.Int64,
    rank: cutlass.Int32,
    timeout_ns_i64: cutlass.Int64,
    stream: cuda.CUstream,
):
    _p2p_selftest_sm120_kernel(
        status_out, local_selftest_i64, peer_selftest_i64, rank, timeout_ns_i64,
    ).launch(
        grid=[1, 1, 1],
        block=[_BLOCK_THREADS, 1, 1],
        stream=stream,
    )


# =============================================================================
# 2 & 3. Unified Standalone P2P All-Reduce / Reduce-Scatter (+ Optional RMSNorm)
# =============================================================================

@cute.kernel
def _p2p_allreduce_core_kernel(
    x_i64: cute.Tensor,
    out_i64: cute.Tensor,
    res_in_i64: cute.Tensor,
    norm_w_i64: cute.Tensor,
    res_out_i64: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    norm_eps: cutlass.Float32,
    norm_weight_offset: cutlass.Float32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    HAS_RMSNORM: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    if pdl != cutlass.Int32(0):
        pdl_wait_fence()
    if pdl == cutlass.Int32(2):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()

    smem = cutlass.utils.SmemAllocator()
    s_warp = smem.allocate_tensor(cutlass.Float32, cute.make_layout((_NUM_WARPS,)), byte_alignment=16)
    s_inv_rms = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)), byte_alignment=16)

    active_rows = M
    my_row_base = cutlass.Int32(0)
    peer_row_base = cutlass.Int32(0)
    if reduce_mode != cutlass.Int32(0):
        active_rows = M >> cutlass.Int32(1)
        my_row_base = rank * active_rows
        peer_row_base = (cutlass.Int32(1) - rank) * active_rows

    h_vec = H >> cutlass.Int32(3)
    row_bytes = cutlass.Uint64(H) << cutlass.Uint64(1)
    stage_row_bytes = cutlass.Uint64(slot_hidden) << cutlass.Uint64(1)
    slot_bytes = cutlass.Uint64(stage_rows) * stage_row_bytes
    cta_stage_off = cutlass.Uint64(bidx * slot_rows_per_cta) * stage_row_bytes

    x_base = cutlass.Uint64(x_i64.iterator.toint())
    out_base = cutlass.Uint64(out_i64.iterator.toint())
    flag_off = cutlass.Uint64(bidx) * cutlass.Uint64(flag_stride)
    local_flag_addr = cutlass.Uint64(local_flags_i64) + flag_off
    peer_flag_addr = cutlass.Uint64(peer_flags_i64) + flag_off
    epoch_addr = cutlass.Uint64(local_epochs_i64) + (cutlass.Uint64(bidx) << cutlass.Uint64(2))
    max_spin = cutlass.Uint64(max_spin_i64)
    slot_mask_u = cutlass.Uint32(slot_mask)

    ep = _ld_global_u32(epoch_addr)

    fast_path = cutlass.Int32(0)
    if active_rows <= gdim:
        if h_vec <= cutlass.Int32(_BLOCK_THREADS):
            if active_rows <= stage_rows:
                fast_path = cutlass.Int32(1)

    if fast_path != cutlass.Int32(0):
        ep = ep + cutlass.Uint32(1)
        slot_off = cutlass.Uint64(ep & slot_mask_u) * slot_bytes
        r = bidx
        col_off = cutlass.Uint64(tidx) << cutlass.Uint64(4)
        stage_row_off = cta_stage_off
        out_row_off = cutlass.Uint64(r) * row_bytes

        p0 = cutlass.Uint32(0)
        p1 = cutlass.Uint32(0)
        p2 = cutlass.Uint32(0)
        p3 = cutlass.Uint32(0)
        if tidx < h_vec:
            src_r = peer_row_base + r
            p0, p1, p2, p3 = ldg128_nc(x_base + cutlass.Uint64(src_r) * row_bytes + col_off)
            _st_global_cs_v4_u32(cutlass.Uint64(peer_buf_i64) + slot_off + stage_row_off + col_off, p0, p1, p2, p3)

        _p2p_signal_peer_full(peer_flag_addr, ep, tidx, sync_mode)

        if reduce_mode != cutlass.Int32(0):
            if tidx < h_vec:
                my_r = my_row_base + r
                p0, p1, p2, p3 = ldg128_nc(x_base + cutlass.Uint64(my_r) * row_bytes + col_off)

        if tidx == cutlass.Int32(0):
            _poll_flag_single_thread(local_flag_addr, ep, max_spin)
            _st_global_u32(epoch_addr, ep)
            if pdl == cutlass.Int32(1):
                pdl_launch_dependents_fence()
        cute.arch.barrier()

        o0 = cutlass.Uint32(0)
        o1 = cutlass.Uint32(0)
        o2 = cutlass.Uint32(0)
        o3 = cutlass.Uint32(0)
        if tidx < h_vec:
            q0, q1, q2, q3 = _ld_global_cg_v4_u32(cutlass.Uint64(local_buf_i64) + slot_off + stage_row_off + col_off)
            o0, o1, o2, o3 = _rank_ordered_reduce_bf16x8(p0, p1, p2, p3, q0, q1, q2, q3, rank)

        if cutlass.const_expr(HAS_RMSNORM == 0):
            if tidx < h_vec:
                stg128_u32(out_base + out_row_off + col_off, o0, o1, o2, o3)
        else:
            _rmsnorm_store_single_pass(
                o0, o1, o2, o3,
                res_in_i64, norm_w_i64, out_i64, res_out_i64,
                s_warp, s_inv_rms, r, tidx, h_vec, H, row_bytes, norm_eps, norm_weight_offset,
            )
    else:
        # ---------------------------------------------------------------------
        # Warp-Specialized Producer (Warps 0..3) / Consumer (Warps 4..7) Stream
        # Contiguous per-CTA row slices (zero integer divisions -> STACK=0)!
        # ---------------------------------------------------------------------
        cta_row_base = bidx * slot_rows_per_cta
        prev_start = cutlass.Int32(0)
        prev_rows = cutlass.Int32(0)
        prev_ep = ep
        cur_start = cutlass.Int32(0)
        has_prev = cutlass.Int32(0)

        keep_going = cutlass.Int32(1)
        while keep_going != cutlass.Int32(0):
            has_cur = cutlass.Int32(0)
            cur_rows = cutlass.Int32(0)
            if cur_start < active_rows:
                has_cur = cutlass.Int32(1)
                cur_rows = active_rows - cur_start
                if cur_rows > stage_rows:
                    cur_rows = stage_rows
                ep = ep + cutlass.Uint32(1)
            cur_ep = ep

            if tidx < cutlass.Int32(_HALF_THREADS):
                # PRODUCER WARPS 0..3: push chunk continuously over PCIe Gen 5
                if has_cur != cutlass.Int32(0):
                    n_r = cur_rows - cta_row_base
                    if n_r < cutlass.Int32(0):
                        n_r = cutlass.Int32(0)
                    if n_r > slot_rows_per_cta:
                        n_r = slot_rows_per_cta
                    cur_peer_slot = (
                        cutlass.Uint64(peer_buf_i64)
                        + cutlass.Uint64(
                            (cur_ep & slot_mask_u) * cutlass.Uint32(stage_rows) + cutlass.Uint32(cta_row_base)
                        )
                        * (cutlass.Uint64(slot_hidden) << cutlass.Uint64(1))
                    )
                    k = cutlass.Int32(0)
                    while k < n_r:
                        src_r = peer_row_base + cur_start + cta_row_base + k
                        src_row_addr = x_base + cutlass.Uint64(src_r) * row_bytes
                        dst_row_addr = cur_peer_slot + cutlass.Uint64(k) * row_bytes
                        c = tidx
                        while c < h_vec:
                            col_off = cutlass.Uint64(c) << cutlass.Uint64(4)
                            p0, p1, p2, p3 = ldg128_nc(src_row_addr + col_off)
                            _st_global_cs_v4_u32(dst_row_addr + col_off, p0, p1, p2, p3)
                            c = c + cutlass.Int32(_HALF_THREADS)
                        k = k + cutlass.Int32(1)
                    _p2p_signal_peer_producers(peer_flag_addr, cur_ep, tidx, sync_mode)
            else:
                # CONSUMER WARPS 4..7: simultaneously wait & reduce previous chunk
                ctid = tidx - cutlass.Int32(_HALF_THREADS)
                if has_prev != cutlass.Int32(0):
                    if ctid == cutlass.Int32(0):
                        _poll_flag_single_thread(local_flag_addr, prev_ep, max_spin)
                        if has_cur == cutlass.Int32(0):
                            _st_global_u32(epoch_addr, ep)
                            if pdl == cutlass.Int32(1):
                                pdl_launch_dependents_fence()
                    _bar_sync_named(2, _HALF_THREADS)

                    n_pr = prev_rows - cta_row_base
                    if n_pr < cutlass.Int32(0):
                        n_pr = cutlass.Int32(0)
                    if n_pr > slot_rows_per_cta:
                        n_pr = slot_rows_per_cta
                    prev_local_slot = (
                        cutlass.Uint64(local_buf_i64)
                        + cutlass.Uint64(
                            (prev_ep & slot_mask_u) * cutlass.Uint32(stage_rows) + cutlass.Uint32(cta_row_base)
                        )
                        * (cutlass.Uint64(slot_hidden) << cutlass.Uint64(1))
                    )
                    k2 = cutlass.Int32(0)
                    while k2 < n_pr:
                        out_r = prev_start + cta_row_base + k2
                        my_r = my_row_base + out_r
                        recv_row_addr = prev_local_slot + cutlass.Uint64(k2) * row_bytes
                        if cutlass.const_expr(HAS_RMSNORM == 0):
                            src_row_addr = x_base + cutlass.Uint64(my_r) * row_bytes
                            out_row_addr = out_base + cutlass.Uint64(out_r) * row_bytes
                            c2 = ctid
                            while c2 < h_vec:
                                col_off = cutlass.Uint64(c2) << cutlass.Uint64(4)
                                p0, p1, p2, p3 = ldg128_nc(src_row_addr + col_off)
                                q0, q1, q2, q3 = _ld_global_cg_v4_u32(recv_row_addr + col_off)
                                o0, o1, o2, o3 = _rank_ordered_reduce_bf16x8(p0, p1, p2, p3, q0, q1, q2, q3, rank)
                                stg128_u32(out_row_addr + col_off, o0, o1, o2, o3)
                                c2 = c2 + cutlass.Int32(_HALF_THREADS)
                        else:
                            _rmsnorm_row_consumer_4w(
                                x_base, my_r, recv_row_addr,
                                x_base, s_warp,
                                res_in_i64, norm_w_i64, out_i64, res_out_i64,
                                s_warp, s_inv_rms, out_r, ctid, h_vec, H, row_bytes,
                                rank, cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0),
                                norm_eps, norm_weight_offset,
                            )
                        k2 = k2 + cutlass.Int32(1)

            if has_cur != cutlass.Int32(0):
                cute.arch.barrier()
                prev_start = cur_start
                prev_rows = cur_rows
                prev_ep = cur_ep
                has_prev = cutlass.Int32(1)
                cur_start = cur_start + stage_rows
            else:
                keep_going = cutlass.Int32(0)


@cute.jit
def p2p_allreduce_sm120(
    x_i64: cute.Tensor,
    out_i64: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _p2p_allreduce_core_kernel(
            x_i64, out_i64, out_i64, out_i64, out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, H, slot_hidden, stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            cutlass.Float32(1e-6), cutlass.Float32(0.0),
            pdl, sync_mode, max_spin_i64,
            0,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _p2p_allreduce_core_kernel(
            x_i64, out_i64, out_i64, out_i64, out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, H, slot_hidden, stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            cutlass.Float32(1e-6), cutlass.Float32(0.0),
            pdl, sync_mode, max_spin_i64,
            0,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def p2p_allreduce_rmsnorm_sm120(
    x_i64: cute.Tensor,
    res_in_i64: cute.Tensor,
    norm_w_i64: cute.Tensor,
    norm_out_i64: cute.Tensor,
    res_out_i64: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    norm_eps: cutlass.Float32,
    norm_weight_offset: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _p2p_allreduce_core_kernel(
            x_i64, norm_out_i64, res_in_i64, norm_w_i64, res_out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, H, slot_hidden, stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            norm_eps, norm_weight_offset,
            pdl, sync_mode, max_spin_i64,
            1,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _p2p_allreduce_core_kernel(
            x_i64, norm_out_i64, res_in_i64, norm_w_i64, res_out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, H, slot_hidden, stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            norm_eps, norm_weight_offset,
            pdl, sync_mode, max_spin_i64,
            1,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 4 & 5. Unified Fused MoE Combine + P2P All-Reduce / Reduce-Scatter (+ RMSNorm)
# =============================================================================

@cute.kernel
def _moe_combine_p2p_core_kernel(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    res_in_i64: cute.Tensor,
    norm_w_i64: cute.Tensor,
    res_out_i64: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    bias_after_reduce: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    norm_eps: cutlass.Float32,
    norm_weight_offset: cutlass.Float32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    HAS_RMSNORM: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    if pdl != cutlass.Int32(0):
        pdl_wait_fence()
    if pdl == cutlass.Int32(2):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()

    smem = cutlass.utils.SmemAllocator()
    s_warp = smem.allocate_tensor(cutlass.Float32, cute.make_layout((_NUM_WARPS,)), byte_alignment=16)
    s_inv_rms = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)), byte_alignment=16)

    active_rows = M
    my_row_base = cutlass.Int32(0)
    peer_row_base = cutlass.Int32(0)
    if reduce_mode != cutlass.Int32(0):
        active_rows = M >> cutlass.Int32(1)
        my_row_base = rank * active_rows
        peer_row_base = (cutlass.Int32(1) - rank) * active_rows

    has_pre_bias = cutlass.Int32(0)
    has_post_bias = cutlass.Int32(0)
    if has_bias != cutlass.Int32(0):
        if bias_after_reduce == cutlass.Int32(0):
            has_pre_bias = cutlass.Int32(1)
        else:
            has_post_bias = cutlass.Int32(1)

    h_vec = H >> cutlass.Int32(3)
    row_bytes = cutlass.Uint64(H) << cutlass.Uint64(1)
    slot_mask_u = cutlass.Uint32(slot_mask)

    ep = _ld_global_u32(cutlass.Uint64(local_epochs_i64) + (cutlass.Uint64(bidx) << cutlass.Uint64(2)))

    fast_path = cutlass.Int32(0)
    if active_rows <= gdim:
        if h_vec <= cutlass.Int32(_BLOCK_THREADS):
            if active_rows <= stage_rows:
                fast_path = cutlass.Int32(1)

    if fast_path != cutlass.Int32(0):
        ep = ep + cutlass.Uint32(1)
        r = bidx
        col_off = cutlass.Uint64(tidx) << cutlass.Uint64(4)
        stage_off = (
            cutlass.Uint64((ep & slot_mask_u) * cutlass.Uint32(stage_rows) + cutlass.Uint32(bidx * slot_rows_per_cta))
            * (cutlass.Uint64(slot_hidden) << cutlass.Uint64(1))
        )
        out_row_off = cutlass.Uint64(r) * row_bytes

        p0 = cutlass.Uint32(0)
        p1 = cutlass.Uint32(0)
        p2 = cutlass.Uint32(0)
        p3 = cutlass.Uint32(0)
        if tidx < h_vec:
            src_r = peer_row_base + r
            p0, p1, p2, p3 = _combine_row_vec(
                cutlass.Uint64(dn_i64.iterator.toint()), slot_of_flat, topk_w,
                cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                src_r, col_off, row_bytes, topk, has_pre_bias, has_bias_scale, 0,
            )
            _st_global_cs_v4_u32(cutlass.Uint64(peer_buf_i64) + stage_off + col_off, p0, p1, p2, p3)

        _p2p_signal_peer_full(
            cutlass.Uint64(peer_flags_i64) + cutlass.Uint64(bidx) * cutlass.Uint64(flag_stride),
            ep, tidx, sync_mode,
        )

        # In reduce_scatter mode, overlap our own row's combine with PCIe wire flight time!
        if reduce_mode != cutlass.Int32(0):
            if tidx < h_vec:
                my_r = my_row_base + r
                p0, p1, p2, p3 = _combine_row_vec(
                    cutlass.Uint64(dn_i64.iterator.toint()), slot_of_flat, topk_w,
                    cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                    my_r, col_off, row_bytes, topk, has_pre_bias, has_bias_scale, 0,
                )

        if tidx == cutlass.Int32(0):
            _poll_flag_single_thread(
                cutlass.Uint64(local_flags_i64) + cutlass.Uint64(bidx) * cutlass.Uint64(flag_stride),
                ep, cutlass.Uint64(max_spin_i64),
            )
            _st_global_u32(cutlass.Uint64(local_epochs_i64) + (cutlass.Uint64(bidx) << cutlass.Uint64(2)), ep)
            if pdl == cutlass.Int32(1):
                pdl_launch_dependents_fence()
        cute.arch.barrier()

        o0 = cutlass.Uint32(0)
        o1 = cutlass.Uint32(0)
        o2 = cutlass.Uint32(0)
        o3 = cutlass.Uint32(0)
        if tidx < h_vec:
            q0, q1, q2, q3 = _ld_global_cg_v4_u32(cutlass.Uint64(local_buf_i64) + stage_off + col_off)
            o0, o1, o2, o3 = _rank_ordered_reduce_bf16x8(p0, p1, p2, p3, q0, q1, q2, q3, rank)
            o0, o1, o2, o3 = _apply_post_bias_bf16x8(
                o0, o1, o2, o3, cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                r, col_off, row_bytes, has_post_bias, has_bias_scale,
            )

        if cutlass.const_expr(HAS_RMSNORM == 0):
            if tidx < h_vec:
                stg128_u32(cutlass.Uint64(out_i64.iterator.toint()) + out_row_off + col_off, o0, o1, o2, o3)
        else:
            _rmsnorm_store_single_pass(
                o0, o1, o2, o3,
                res_in_i64, norm_w_i64, out_i64, res_out_i64,
                s_warp, s_inv_rms, r, tidx, h_vec, H, row_bytes, norm_eps, norm_weight_offset,
            )
    else:
        # ---------------------------------------------------------------------
        # Warp-Specialized Producer (Warps 0..3) / Consumer (Warps 4..7) Stream
        # Contiguous per-CTA row slices (zero integer divisions -> STACK=0)!
        # ---------------------------------------------------------------------
        save_local = cutlass.Int32(0)
        if reduce_mode == cutlass.Int32(0):
            save_local = cutlass.Int32(1)

        cta_row_base = bidx * slot_rows_per_cta
        prev_start = cutlass.Int32(0)
        prev_rows = cutlass.Int32(0)
        prev_ep = ep
        cur_start = cutlass.Int32(0)
        has_prev = cutlass.Int32(0)

        keep_going = cutlass.Int32(1)
        while keep_going != cutlass.Int32(0):
            has_cur = cutlass.Int32(0)
            cur_rows = cutlass.Int32(0)
            if cur_start < active_rows:
                has_cur = cutlass.Int32(1)
                cur_rows = active_rows - cur_start
                if cur_rows > stage_rows:
                    cur_rows = stage_rows
                ep = ep + cutlass.Uint32(1)
            cur_ep = ep

            if tidx < cutlass.Int32(_HALF_THREADS):
                if has_cur != cutlass.Int32(0):
                    n_r = cur_rows - cta_row_base
                    if n_r < cutlass.Int32(0):
                        n_r = cutlass.Int32(0)
                    if n_r > slot_rows_per_cta:
                        n_r = slot_rows_per_cta
                    cur_peer_slot = (
                        cutlass.Uint64(peer_buf_i64)
                        + cutlass.Uint64(
                            (cur_ep & slot_mask_u) * cutlass.Uint32(stage_rows) + cutlass.Uint32(cta_row_base)
                        )
                        * (cutlass.Uint64(slot_hidden) << cutlass.Uint64(1))
                    )
                    k = cutlass.Int32(0)
                    while k < n_r:
                        out_r = cur_start + cta_row_base + k
                        src_r = peer_row_base + out_r
                        dst_peer_row = cur_peer_slot + cutlass.Uint64(k) * row_bytes
                        dst_save_row = cutlass.Uint64(out_i64.iterator.toint()) + cutlass.Uint64(out_r) * row_bytes
                        c = tidx
                        while c < h_vec:
                            col_off = cutlass.Uint64(c) << cutlass.Uint64(4)
                            p0, p1, p2, p3 = _combine_row_vec(
                                cutlass.Uint64(dn_i64.iterator.toint()), slot_of_flat, topk_w,
                                cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                                src_r, col_off, row_bytes, topk, has_pre_bias, has_bias_scale, 1,
                            )
                            _st_global_cs_v4_u32(dst_peer_row + col_off, p0, p1, p2, p3)
                            if save_local != cutlass.Int32(0):
                                stg128_u32(dst_save_row + col_off, p0, p1, p2, p3)
                            c = c + cutlass.Int32(_HALF_THREADS)
                        k = k + cutlass.Int32(1)
                    _p2p_signal_peer_producers(
                        cutlass.Uint64(peer_flags_i64) + cutlass.Uint64(bidx) * cutlass.Uint64(flag_stride),
                        cur_ep, tidx, sync_mode,
                    )
            else:
                ctid = tidx - cutlass.Int32(_HALF_THREADS)
                if has_prev != cutlass.Int32(0):
                    if ctid == cutlass.Int32(0):
                        _poll_flag_single_thread(
                            cutlass.Uint64(local_flags_i64) + cutlass.Uint64(bidx) * cutlass.Uint64(flag_stride),
                            prev_ep, cutlass.Uint64(max_spin_i64),
                        )
                        if has_cur == cutlass.Int32(0):
                            _st_global_u32(
                                cutlass.Uint64(local_epochs_i64) + (cutlass.Uint64(bidx) << cutlass.Uint64(2)), ep,
                            )
                            if pdl == cutlass.Int32(1):
                                pdl_launch_dependents_fence()
                    _bar_sync_named(2, _HALF_THREADS)

                    n_pr = prev_rows - cta_row_base
                    if n_pr < cutlass.Int32(0):
                        n_pr = cutlass.Int32(0)
                    if n_pr > slot_rows_per_cta:
                        n_pr = slot_rows_per_cta
                    prev_local_slot = (
                        cutlass.Uint64(local_buf_i64)
                        + cutlass.Uint64(
                            (prev_ep & slot_mask_u) * cutlass.Uint32(stage_rows) + cutlass.Uint32(cta_row_base)
                        )
                        * (cutlass.Uint64(slot_hidden) << cutlass.Uint64(1))
                    )
                    k2 = cutlass.Int32(0)
                    while k2 < n_pr:
                        out_r = prev_start + cta_row_base + k2
                        my_r = my_row_base + out_r
                        recv_row_addr = prev_local_slot + cutlass.Uint64(k2) * row_bytes
                        out_row_addr = cutlass.Uint64(out_i64.iterator.toint()) + cutlass.Uint64(out_r) * row_bytes
                        if reduce_mode != cutlass.Int32(0):
                            c_rs = ctid
                            while c_rs < h_vec:
                                col_off = cutlass.Uint64(c_rs) << cutlass.Uint64(4)
                                p0, p1, p2, p3 = _combine_row_vec(
                                    cutlass.Uint64(dn_i64.iterator.toint()), slot_of_flat, topk_w,
                                    cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                                    my_r, col_off, row_bytes, topk, has_pre_bias, has_bias_scale, 1,
                                )
                                stg128_u32(out_row_addr + col_off, p0, p1, p2, p3)
                                c_rs = c_rs + cutlass.Int32(_HALF_THREADS)
                        if cutlass.const_expr(HAS_RMSNORM == 0):
                            c2 = ctid
                            while c2 < h_vec:
                                col_off = cutlass.Uint64(c2) << cutlass.Uint64(4)
                                p0, p1, p2, p3 = _ld_global_cg_v4_u32(out_row_addr + col_off)
                                q0, q1, q2, q3 = _ld_global_cg_v4_u32(recv_row_addr + col_off)
                                o0, o1, o2, o3 = _rank_ordered_reduce_bf16x8(p0, p1, p2, p3, q0, q1, q2, q3, rank)
                                o0, o1, o2, o3 = _apply_post_bias_bf16x8(
                                    o0, o1, o2, o3, cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                                    out_r, col_off, row_bytes, has_post_bias, has_bias_scale,
                                )
                                stg128_u32(out_row_addr + col_off, o0, o1, o2, o3)
                                c2 = c2 + cutlass.Int32(_HALF_THREADS)
                        else:
                            if reduce_mode != cutlass.Int32(0):
                                _bar_sync_named(2, _HALF_THREADS)
                            _rmsnorm_row_consumer_4w(
                                cutlass.Uint64(out_i64.iterator.toint()), out_r, recv_row_addr,
                                cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                                res_in_i64, norm_w_i64, out_i64, res_out_i64,
                                s_warp, s_inv_rms, out_r, ctid, h_vec, H, row_bytes,
                                rank, cutlass.Int32(1), has_post_bias, has_bias_scale,
                                norm_eps, norm_weight_offset,
                            )
                        k2 = k2 + cutlass.Int32(1)

            if has_cur != cutlass.Int32(0):
                cute.arch.barrier()
                prev_start = cur_start
                prev_rows = cur_rows
                prev_ep = cur_ep
                has_prev = cutlass.Int32(1)
                cur_start = cur_start + stage_rows
            else:
                keep_going = cutlass.Int32(0)


@cute.jit
def moe_combine_p2p_sm120(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    bias_after_reduce: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_combine_p2p_core_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            out_i64, out_i64, out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, topk, H, slot_hidden, has_bias, has_bias_scale, bias_after_reduce,
            stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            cutlass.Float32(1e-6), cutlass.Float32(0.0),
            pdl, sync_mode, max_spin_i64,
            0,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_combine_p2p_core_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            out_i64, out_i64, out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, topk, H, slot_hidden, has_bias, has_bias_scale, bias_after_reduce,
            stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            cutlass.Float32(1e-6), cutlass.Float32(0.0),
            pdl, sync_mode, max_spin_i64,
            0,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def moe_combine_p2p_rmsnorm_sm120(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    res_in_i64: cute.Tensor,
    norm_w_i64: cute.Tensor,
    norm_out_i64: cute.Tensor,
    res_out_i64: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    bias_after_reduce: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    norm_eps: cutlass.Float32,
    norm_weight_offset: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_combine_p2p_core_kernel(
            dn_i64, slot_of_flat, topk_w, norm_out_i64, bias_i64, bias_scale,
            res_in_i64, norm_w_i64, res_out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, topk, H, slot_hidden, has_bias, has_bias_scale, bias_after_reduce,
            stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            norm_eps, norm_weight_offset,
            pdl, sync_mode, max_spin_i64,
            1,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_combine_p2p_core_kernel(
            dn_i64, slot_of_flat, topk_w, norm_out_i64, bias_i64, bias_scale,
            res_in_i64, norm_w_i64, res_out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, topk, H, slot_hidden, has_bias, has_bias_scale, bias_after_reduce,
            stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            norm_eps, norm_weight_offset,
            pdl, sync_mode, max_spin_i64,
            1,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
