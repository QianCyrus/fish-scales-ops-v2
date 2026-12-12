"""SM120 (RTX 5090 / sm_120a) CuTe-DSL MoE routing, router top-k, sorted, and combine kernels (Phase 4).

All kernels are AOT-compiled to .o/.cubin with --enable-tvm-ffi and
use_tvm_ffi_env_stream=True (caller's active/captured CUDA stream).
Zero runtime compilation; exact 0.3.0 semantics; zero persistent scratch memory.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import ldg128_nc, stg128_u32
from kernels.common.mma_sm120 import ex2_approx_f32, f32x2_to_bf16x2, fma_rn_f32
from kernels.common.quant_math import (
    div_rn_f32,
    fma_rn_f32x2,
    fmax_f32,
    mul_rn_f32,
    reduce_max_32lanes,
    shfl_bfly_f32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
    unpack_u64_to_u32_pair,
)
from kernels.common.sync import pdl_prologue_gated, sync_warp

_MAX_GROUPS = 1024
_LOG2E_HI = 1.4426950216293335  # float32(log2(e)), exact 0x3fb8aa3b
_LOG2E_LO = 1.9259629911266175e-8  # float32(log2(e) - _LOG2E_HI)


# =============================================================================
# Local PTX helpers (strictly inside moe_glue.py)
# =============================================================================

@dsl_user_op
def _ldg128_cs(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """Streaming 128-bit global load (ld.global.cs.v4.u32): hits L2 if warm, evict-first after read."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def _stg128_cs(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    v2: cutlass.Uint32,
    v3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Streaming 128-bit global store (st.global.cs.v4.u32): evict-first so out writes do not thrash dn in L2."""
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
def _f16_u16_to_f32(val: cutlass.Uint16, *, loc=None, ip=None) -> cutlass.Float32:
    """Convert IEEE fp16 (stored as uint16) to fp32."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint16(val).ir_value(loc=loc, ip=ip)],
        "cvt.f32.f16 $0, $1;",
        "=f,h",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _shfl_bfly_i32(val: cutlass.Int32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _shfl_up_i32(val: cutlass.Int32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _shfl_idx_i32(val: cutlass.Int32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _shfl_idx_f32(val: cutlass.Float32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=f,f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _shfl_idx_u32_local(val: cutlass.Uint32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _f32_to_ord_i32(val: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Int32:
    """Map IEEE-754 fp32 to a strictly order-preserving signed int32 key > INT32_MIN.

    Total order: INT32_MIN (sentinel) < -inf < finite < -0.0 == +0.0 < +finite < +inf < canonical qNaN.
    Guarantees every valid logit (including -inf and NaN) beats the INT32_MIN sentinel (never OOB 0x7FFFFFFF),
    and any NaN sorts first so it is never silently dropped from top-k / softmax.
    """
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 u, abs_u, sgn, mask;\n"
        "  .reg .pred p_nan, p_nz;\n"
        "  mov.b32 u, $1;\n"
        "  and.b32 abs_u, u, 0x7fffffff;\n"
        "  setp.gt.u32 p_nan, abs_u, 0x7f800000;\n"
        "  setp.eq.u32 p_nz, u, 0x80000000;\n"
        "  selp.b32 u, 0, u, p_nz;\n"
        "  selp.b32 u, 0x7fc00000, u, p_nan;\n"
        "  shr.s32 sgn, u, 31;\n"
        "  and.b32 mask, sgn, 0x7fffffff;\n"
        "  xor.b32 $0, u, mask;\n"
        "}",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _ord_i32_to_f32(key: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Float32:
    """Exact inverse of _f32_to_ord_i32 (recovers bit-exact fp32, with -0.0 normalized to +0.0)."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Int32(key).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 sgn, mask, u;\n"
        "  shr.s32 sgn, $1, 31;\n"
        "  and.b32 mask, sgn, 0x7fffffff;\n"
        "  xor.b32 u, $1, mask;\n"
        "  mov.b32 $0, u;\n"
        "}",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _i32_bits_as_f32(val: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _f32_bits_as_i32(val: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _pack_u32_pair_to_i64(lo: cutlass.Uint32, hi: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Int64:
    res = llvm.inline_asm(
        T.i64(),
        [
            cutlass.Uint32(lo).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(hi).ir_value(loc=loc, ip=ip),
        ],
        "mov.b64 $0, {$1, $2};",
        "=l,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int64(res)


@dsl_user_op
def _bfind_u32_glue(val: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
        "bfind.u32 $0, $1;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _cluster_ctarank(*, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [],
        "mov.u32 $0, %cluster_ctarank;",
        "=r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _cluster_arrive(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "barrier.cluster.arrive.release.aligned;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cluster_wait(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "barrier.cluster.wait.acquire.aligned;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mapa_shared_cluster_u32(
    smem_addr: cutlass.Uint32,
    rank: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(rank).ir_value(loc=loc, ip=ip),
        ],
        "mapa.shared::cluster.u32 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _lds_cluster_i32(cluster_smem_addr: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(cluster_smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared::cluster.s32 $0, [$1];",
        "=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.jit
def _exp_f32(x: cutlass.Float32) -> cutlass.Float32:
    t = fma_rn_f32(x, cutlass.Float32(_LOG2E_HI), mul_rn_f32(x, cutlass.Float32(_LOG2E_LO)))
    return ex2_approx_f32(t)


@cute.jit
def _reduce_sum_32lanes(val: cutlass.Float32) -> cutlass.Float32:
    sync_warp()
    v = val + shfl_bfly_f32(val, cutlass.Int32(16))
    v = v + shfl_bfly_f32(v, cutlass.Int32(8))
    v = v + shfl_bfly_f32(v, cutlass.Int32(4))
    v = v + shfl_bfly_f32(v, cutlass.Int32(2))
    v = v + shfl_bfly_f32(v, cutlass.Int32(1))
    return v


@cute.jit
def _warp_inclusive_scan_i32(val: cutlass.Int32, lane: cutlass.Int32) -> cutlass.Int32:
    sync_warp()
    x = val
    for off in cutlass.range_constexpr(5):
        d = 1 << off
        y = _shfl_up_i32(x, cutlass.Int32(d))
        if lane >= cutlass.Int32(d):
            x = x + y
        sync_warp()
    return x


@cute.jit
def _emit_problem_shapes(
    problem_shapes: cute.Tensor,
    g: cutlass.Int32,
    num_groups: cutlass.Int32,
    rows: cutlass.Int32,
    num_ps: cutlass.Int32,
    ps_n0: cutlass.Int32,
    ps_k0: cutlass.Int32,
    ps_n1: cutlass.Int32,
    ps_k1: cutlass.Int32,
    ps_n2: cutlass.Int32,
    ps_k2: cutlass.Int32,
    ps_n3: cutlass.Int32,
    ps_k3: cutlass.Int32,
):
    if num_ps > cutlass.Int32(0):
        base0 = cutlass.Int64(g) * cutlass.Int64(3)
        problem_shapes[base0] = rows
        problem_shapes[base0 + cutlass.Int64(1)] = ps_n0
        problem_shapes[base0 + cutlass.Int64(2)] = ps_k0
    if num_ps > cutlass.Int32(1):
        base1 = (cutlass.Int64(num_groups) + cutlass.Int64(g)) * cutlass.Int64(3)
        problem_shapes[base1] = rows
        problem_shapes[base1 + cutlass.Int64(1)] = ps_n1
        problem_shapes[base1 + cutlass.Int64(2)] = ps_k1
    if num_ps > cutlass.Int32(2):
        base2 = (cutlass.Int64(2) * cutlass.Int64(num_groups) + cutlass.Int64(g)) * cutlass.Int64(3)
        problem_shapes[base2] = rows
        problem_shapes[base2 + cutlass.Int64(1)] = ps_n2
        problem_shapes[base2 + cutlass.Int64(2)] = ps_k2
    if num_ps > cutlass.Int32(3):
        base3 = (cutlass.Int64(3) * cutlass.Int64(num_groups) + cutlass.Int64(g)) * cutlass.Int64(3)
        problem_shapes[base3] = rows
        problem_shapes[base3 + cutlass.Int64(1)] = ps_n3
        problem_shapes[base3 + cutlass.Int64(2)] = ps_k3


@cute.jit
def _emit_slot_list_warp0(
    slot_to_expert: cute.Tensor,
    s_counts: cute.Tensor,
    num_groups: cutlass.Int32,
    tidx: cutlass.Int32,
):
    """Single-warp active-expert compaction (identical to 0.3.0 fso_emit_slot_list)."""
    if tidx < cutlass.Int32(32):
        lane = tidx
        base = cutlass.Int32(0)
        g0 = cutlass.Int32(0)
        while g0 < num_groups:
            g = g0 + lane
            active = cutlass.Int32(0)
            if g < num_groups:
                if s_counts[g] > cutlass.Int32(0):
                    active = cutlass.Int32(1)
            incl = _warp_inclusive_scan_i32(active, lane)
            if active != cutlass.Int32(0):
                slot_to_expert[base + incl - cutlass.Int32(1)] = g
            sync_warp()
            chunk_tot = _shfl_idx_i32(incl, cutlass.Int32(31))
            base = base + chunk_tot
            g0 = g0 + cutlass.Int32(32)


# =============================================================================
# 1. moe_topk_from_logits (bf16/fp16 u16 + fp32, E <= 1024, topk <= 8)
# =============================================================================

_ROUTER_THREADS = 128  # 4 warps = 4 tokens per CTA
_ROUTER_WARPS = 4


@cute.jit
def _router_token_select_and_write(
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
        sync_warp()
        rmax = reduce_max_32lanes(row_max_in)
        acc = cutlass.Float32(0.0)
        e = lane
        while e < E:
            acc = acc + _exp_f32(s_v[w_off + e] - rmax)
            e = e + cutlass.Int32(32)
        full_denom = _reduce_sum_32lanes(acc)

    # Convert SMEM logits in-place to strictly ordered int32 keys (> INT32_MIN) so -inf and NaN
    # never stall at sentinel 0x7FFFFFFF and NaN sorts first rather than being silently dropped.
    e_k = lane
    while e_k < E:
        s_v[w_off + e_k] = _i32_bits_as_f32(_f32_to_ord_i32(s_v[w_off + e_k]))
        e_k = e_k + cutlass.Int32(32)
    cute.arch.sync_warp()

    sent = cutlass.Int32(-2147483648)
    sent_f32 = _i32_bits_as_f32(sent)
    j = cutlass.Int32(0)
    while j < topk:
        bk = sent
        be = cutlass.Int32(0x7FFFFFFF)
        e = lane
        while e < E:
            kv = _f32_bits_as_i32(s_v[w_off + e])
            if kv > bk:
                bk = kv
                be = e
            e = e + cutlass.Int32(32)
        sync_warp()

        for s_off in cutlass.range_constexpr(5):
            d = 16 >> s_off
            ok = _shfl_bfly_i32(bk, cutlass.Int32(d))
            oe = _shfl_bfly_i32(be, cutlass.Int32(d))
            if ok > bk:
                bk = ok
                be = oe
            else:
                if ok == bk:
                    if oe < be:
                        be = oe
            sync_warp()

        if lane == cutlass.Int32(0):
            s_best_v[b_off + j] = _ord_i32_to_f32(bk)
            s_best_e[b_off + j] = be
            if be < E:
                s_v[w_off + be] = sent_f32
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
                else:
                    eid = cutlass.Int32(-1)
            topk_ids[out_base + cutlass.Int64(j3)] = eid
            topk_w[out_base + cutlass.Int64(j3)] = mul_rn_f32(s_best_v[b_off + j3], inv)
            j3 = j3 + cutlass.Int32(1)
    sync_warp()


@cute.kernel
def _moe_topk_from_logits_u16_kernel(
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
    # Do not release dependents early: topk writes topk_ids/topk_w read by downstream pre-wait prologues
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
            _router_token_select_and_write(
                s_v, s_best_v, s_best_e, expert_map, topk_ids, topk_w,
                token, warp, lane, E, topk, renormalize, has_expert_map, row_max,
            )
        token = token + token_stride


@cute.jit
def moe_topk_from_logits_u16_sm120(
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
        _moe_topk_from_logits_u16_kernel(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_topk_from_logits_u16_kernel(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def _moe_topk_from_logits_f32_kernel(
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
    # Do not release dependents early: topk writes topk_ids/topk_w read by downstream pre-wait prologues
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
            _router_token_select_and_write(
                s_v, s_best_v, s_best_e, expert_map, topk_ids, topk_w,
                token, warp, lane, E, topk, renormalize, has_expert_map, row_max,
            )
        token = token + token_stride


@cute.jit
def moe_topk_from_logits_f32_sm120(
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
        _moe_topk_from_logits_f32_kernel(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_topk_from_logits_f32_kernel(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def _topk_reg256_body(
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
    is_f32: bool,
):
    """Zero-SMEM, vectorized register-resident router top-k body for E <= 256 (sm_120a)."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    # Do not release dependents early: topk writes topk_ids/topk_w read by downstream prologues.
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
            E == cutlass.Int32(256)
            and (g_base & cutlass.Uint64(15)) == cutlass.Uint64(0)
            and (ld_elems & cutlass.Int64(3)) == cutlass.Int64(0)
        ):
            vec_ok = cutlass.Int32(1)
    else:
        if (
            E == cutlass.Int32(256)
            and (g_base & cutlass.Uint64(15)) == cutlass.Uint64(0)
            and (ld_elems & cutlass.Int64(7)) == cutlass.Int64(0)
        ):
            vec_ok = cutlass.Int32(1)

    base_e = lane
    step_e = cutlass.Int32(32)
    if vec_ok != cutlass.Int32(0):
        base_e = lane << cutlass.Int32(3)
        step_e = cutlass.Int32(1)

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
                    row_addr = g_base + cutlass.Uint64(
                        (cutlass.Int64(token) * ld_elems) << cutlass.Int64(2)
                    ) + cutlass.Uint64(lane << cutlass.Int32(5))
                    u0, u1, u2, u3 = ldg128_nc(row_addr)
                    u4, u5, u6, u7 = ldg128_nc(row_addr + cutlass.Uint64(16))
                    v0 = u32_as_float(u0)
                    v1 = u32_as_float(u1)
                    v2 = u32_as_float(u2)
                    v3 = u32_as_float(u3)
                    v4 = u32_as_float(u4)
                    v5 = u32_as_float(u5)
                    v6 = u32_as_float(u6)
                    v7 = u32_as_float(u7)
                else:
                    row_addr = g_base + cutlass.Uint64(
                        (cutlass.Int64(token) * ld_elems) << cutlass.Int64(1)
                    ) + cutlass.Uint64(lane << cutlass.Int32(4))
                    w0, w1, w2, w3 = ldg128_nc(row_addr)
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
                if cutlass.const_expr(is_f32):
                    if lane < E:
                        v0 = logits[token, lane]
                    if lane + cutlass.Int32(32) < E:
                        v1 = logits[token, lane + cutlass.Int32(32)]
                    if lane + cutlass.Int32(64) < E:
                        v2 = logits[token, lane + cutlass.Int32(64)]
                    if lane + cutlass.Int32(96) < E:
                        v3 = logits[token, lane + cutlass.Int32(96)]
                    if E > cutlass.Int32(128):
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
                        if E > cutlass.Int32(128):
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
                        if E > cutlass.Int32(128):
                            if lane + cutlass.Int32(128) < E:
                                v4 = _f16_u16_to_f32(logits[token, lane + cutlass.Int32(128)])
                            if lane + cutlass.Int32(160) < E:
                                v5 = _f16_u16_to_f32(logits[token, lane + cutlass.Int32(160)])
                            if lane + cutlass.Int32(192) < E:
                                v6 = _f16_u16_to_f32(logits[token, lane + cutlass.Int32(192)])
                            if lane + cutlass.Int32(224) < E:
                                v7 = _f16_u16_to_f32(logits[token, lane + cutlass.Int32(224)])

            e0 = base_e
            e1 = base_e + step_e
            e2 = base_e + (step_e << cutlass.Int32(1))
            e3 = e2 + step_e
            e4 = base_e + (step_e << cutlass.Int32(2))
            e5 = e4 + step_e
            e6 = e4 + (step_e << cutlass.Int32(1))
            e7 = e6 + step_e

            full_denom = cutlass.Float32(0.0)
            if renormalize == cutlass.Int32(0):
                sync_warp()
                rmax = fmax_f32(fmax_f32(fmax_f32(v0, v1), fmax_f32(v2, v3)), fmax_f32(fmax_f32(v4, v5), fmax_f32(v6, v7)))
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
                if e4 < E:
                    acc = acc + _exp_f32(v4 - rmax)
                if e5 < E:
                    acc = acc + _exp_f32(v5 - rmax)
                if e6 < E:
                    acc = acc + _exp_f32(v6 - rmax)
                if e7 < E:
                    acc = acc + _exp_f32(v7 - rmax)
                full_denom = _reduce_sum_32lanes(acc)

            sent = cutlass.Int32(-2147483648)
            k0 = sent
            k1 = sent
            k2 = sent
            k3 = sent
            k4 = sent
            k5 = sent
            k6 = sent
            k7 = sent
            if e0 < E:
                k0 = _f32_to_ord_i32(v0)
            if e1 < E:
                k1 = _f32_to_ord_i32(v1)
            if e2 < E:
                k2 = _f32_to_ord_i32(v2)
            if e3 < E:
                k3 = _f32_to_ord_i32(v3)
            if e4 < E:
                k4 = _f32_to_ord_i32(v4)
            if e5 < E:
                k5 = _f32_to_ord_i32(v5)
            if e6 < E:
                k6 = _f32_to_ord_i32(v6)
            if e7 < E:
                k7 = _f32_to_ord_i32(v7)

            my_bv = neg_inf
            my_be = cutlass.Int32(0x7FFFFFFF)
            j = cutlass.Int32(0)
            while j < topk:
                bk = sent
                be = cutlass.Int32(0x7FFFFFFF)
                if k0 > bk:
                    bk = k0
                    be = e0
                if k1 > bk:
                    bk = k1
                    be = e1
                if k2 > bk:
                    bk = k2
                    be = e2
                if k3 > bk:
                    bk = k3
                    be = e3
                if k4 > bk:
                    bk = k4
                    be = e4
                if k5 > bk:
                    bk = k5
                    be = e5
                if k6 > bk:
                    bk = k6
                    be = e6
                if k7 > bk:
                    bk = k7
                    be = e7
                sync_warp()

                for s_off in cutlass.range_constexpr(5):
                    d = 16 >> s_off
                    ok = _shfl_bfly_i32(bk, cutlass.Int32(d))
                    oe = _shfl_bfly_i32(be, cutlass.Int32(d))
                    if ok > bk:
                        bk = ok
                        be = oe
                    else:
                        if ok == bk:
                            if oe < be:
                                be = oe
                    sync_warp()

                if be == e0:
                    k0 = sent
                if be == e1:
                    k1 = sent
                if be == e2:
                    k2 = sent
                if be == e3:
                    k3 = sent
                if be == e4:
                    k4 = sent
                if be == e5:
                    k5 = sent
                if be == e6:
                    k6 = sent
                if be == e7:
                    k7 = sent

                if lane == j:
                    my_bv = _ord_i32_to_f32(bk)
                    my_be = be
                sync_warp()
                j = j + cutlass.Int32(1)

            shift = _shfl_idx_f32(my_bv, cutlass.Int32(0))
            my_ex = cutlass.Float32(0.0)
            if lane < topk:
                my_ex = _exp_f32(my_bv - shift)
            sync_warp()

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
                    if eid >= cutlass.Int32(0) and eid < E:
                        eid = expert_map[eid]
                    else:
                        eid = cutlass.Int32(-1)
                out_base = cutlass.Int64(token) * cutlass.Int64(topk)
                topk_ids[out_base + cutlass.Int64(lane)] = eid
                topk_w[out_base + cutlass.Int64(lane)] = mul_rn_f32(my_ex, inv)
        sync_warp()
        token = token + token_stride


@cute.kernel
def _moe_topk_from_logits_u16_reg256_kernel(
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
    _topk_reg256_body(
        logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
        M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        False,
    )


@cute.kernel
def _moe_topk_from_logits_f32_reg256_kernel(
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
    _topk_reg256_body(
        logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
        M, E, topk, renormalize, cutlass.Int32(0), has_n_valid, has_expert_map, has_shared_gate, pdl,
        True,
    )


@cute.jit
def moe_topk_from_logits_u16_reg256_sm120(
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
        _moe_topk_from_logits_u16_reg256_kernel(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_topk_from_logits_u16_reg256_kernel(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def moe_topk_from_logits_f32_reg256_sm120(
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
        _moe_topk_from_logits_f32_reg256_kernel(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_topk_from_logits_f32_reg256_kernel(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 2. moe_build_routing (single-CTA and multi-CTA masked routing builders)
# =============================================================================

_ROUTING_THREADS = 512
_ROUTING_MULTI_THREADS = 256


@cute.kernel
def moe_build_routing_sm120_kernel(
    topk_ids: cute.Tensor,
    masked_m: cute.Tensor,
    row_map: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    problem_shapes: cute.Tensor,
    topk_w: cute.Tensor,
    weight_of_slot: cute.Tensor,
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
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
):
    tidx, _, _ = cute.arch.thread_idx()
    # Do not release dependents early: routing writes masked_m/blk0/slot_of_flat read pre-wait by GEMM/combine
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)

    g = tidx
    while g < num_groups:
        s_cnt[g] = cutlass.Int32(0)
        if has_slots != cutlass.Int32(0):
            slot_to_expert[g] = cutlass.Int32(-1)
        g = g + cutlass.Int32(_ROUTING_THREADS)
    if tidx == cutlass.Int32(0):
        s_cnt[_MAX_GROUPS] = cutlass.Int32(0)
    cute.arch.barrier()

    i = tidx
    while i < num_pairs:
        eid = topk_ids[i]
        valid = cutlass.Int32(0)
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                valid = cutlass.Int32(1)
        if valid != cutlass.Int32(0):
            r = cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
            if r < m_cap:
                slot = eid * m_cap + r
                row_map[slot] = i // topk
                slot_of_flat[i] = slot
                if has_weights != cutlass.Int32(0):
                    weight_of_slot[slot] = topk_w[i]
            else:
                slot_of_flat[i] = cutlass.Int32(-1)
        else:
            slot_of_flat[i] = cutlass.Int32(-1)
        i = i + cutlass.Int32(_ROUTING_THREADS)
    cute.arch.barrier()

    g2 = tidx
    while g2 < num_groups:
        c = s_cnt[g2]
        rows_clamped = c
        if rows_clamped < cutlass.Int32(0):
            rows_clamped = cutlass.Int32(0)
        if rows_clamped > m_cap:
            rows_clamped = m_cap
        masked_m[g2] = rows_clamped
        if num_ps > cutlass.Int32(0):
            _emit_problem_shapes(
                problem_shapes, g2, num_groups, rows_clamped, num_ps,
                ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            )
        g2 = g2 + cutlass.Int32(_ROUTING_THREADS)

    if has_slots != cutlass.Int32(0):
        _emit_slot_list_warp0(slot_to_expert, s_cnt, num_groups, tidx)


@cute.jit
def moe_build_routing_sm120(
    topk_ids: cute.Tensor,
    masked_m: cute.Tensor,
    row_map: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    problem_shapes: cute.Tensor,
    topk_w: cute.Tensor,
    weight_of_slot: cute.Tensor,
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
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
    if pdl != cutlass.Int32(0):
        moe_build_routing_sm120_kernel(
            topk_ids, masked_m, row_map, slot_of_flat, slot_to_expert, problem_shapes,
            topk_w, weight_of_slot, num_pairs, topk, num_groups, m_cap,
            has_slots, has_weights, num_ps, ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[_ROUTING_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_build_routing_sm120_kernel(
            topk_ids, masked_m, row_map, slot_of_flat, slot_to_expert, problem_shapes,
            topk_w, weight_of_slot, num_pairs, topk, num_groups, m_cap,
            has_slots, has_weights, num_ps, ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[_ROUTING_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def moe_build_routing_multi_sm120_kernel(
    topk_ids: cute.Tensor,
    masked_m: cute.Tensor,
    row_map: cute.Tensor,
    slot_of_flat: cute.Tensor,
    g_scratch: cute.Tensor,
    slot_to_expert: cute.Tensor,
    problem_shapes: cute.Tensor,
    topk_w: cute.Tensor,
    weight_of_slot: cute.Tensor,
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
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
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    s_base = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    s_fill = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    s_last = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=16)

    g = tidx
    while g < num_groups:
        s_cnt[g] = cutlass.Int32(0)
        s_fill[g] = cutlass.Int32(0)
        g = g + cutlass.Int32(_ROUTING_MULTI_THREADS)
    if tidx == cutlass.Int32(0):
        s_cnt[_MAX_GROUPS] = cutlass.Int32(0)
        s_base[_MAX_GROUPS] = cutlass.Int32(0)
        s_fill[_MAX_GROUPS] = cutlass.Int32(0)
    cute.arch.barrier()

    stride = gdim * cutlass.Int32(_ROUTING_MULTI_THREADS)
    start = bidx * cutlass.Int32(_ROUTING_MULTI_THREADS) + tidx

    # Phase 1: CTA-local histogram
    i = start
    while i < num_pairs:
        eid = topk_ids[i]
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
        i = i + stride
    cute.arch.barrier()

    # Phase 2: reserve contiguous global blocks per expert
    g2 = tidx
    while g2 < num_groups:
        c = s_cnt[g2]
        if c > cutlass.Int32(0):
            s_base[g2] = cute.arch.atomic_add(g_scratch.iterator + g2, c, sem="relaxed", scope="gpu")
        else:
            s_base[g2] = cutlass.Int32(0)
        g2 = g2 + cutlass.Int32(_ROUTING_MULTI_THREADS)
    cute.arch.barrier()

    # Phase 3: scatter into reserved blocks
    i2 = start
    while i2 < num_pairs:
        eid = topk_ids[i2]
        valid = cutlass.Int32(0)
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                valid = cutlass.Int32(1)
        if valid != cutlass.Int32(0):
            r = cute.arch.atomic_add(s_fill.iterator + eid, cutlass.Int32(1))
            local_row = s_base[eid] + r
            if local_row < m_cap:
                slot = eid * m_cap + local_row
                row_map[slot] = i2 // topk
                slot_of_flat[i2] = slot
                if has_weights != cutlass.Int32(0):
                    weight_of_slot[slot] = topk_w[i2]
            else:
                slot_of_flat[i2] = cutlass.Int32(-1)
        else:
            slot_of_flat[i2] = cutlass.Int32(-1)
        i2 = i2 + stride

    cute.arch.fence_acq_rel_gpu()
    cute.arch.barrier()
    if tidx == cutlass.Int32(0):
        arrived = cute.arch.atomic_add(g_scratch.iterator + num_groups, cutlass.Int32(1), sem="acq_rel", scope="gpu")
        if arrived == gdim - cutlass.Int32(1):
            s_last[0] = cutlass.Int32(1)
        else:
            s_last[0] = cutlass.Int32(0)
    cute.arch.barrier()

    # Phase 4: last arriving CTA publishes masked_m, problem_shapes, slot_to_expert, and re-zeroes scratch
    if s_last[0] != cutlass.Int32(0):
        cute.arch.fence_acq_rel_gpu()
        g3 = tidx
        while g3 < num_groups:
            total = g_scratch[g3]
            rows_clamped = total
            if rows_clamped < cutlass.Int32(0):
                rows_clamped = cutlass.Int32(0)
            if rows_clamped > m_cap:
                rows_clamped = m_cap
            masked_m[g3] = rows_clamped
            if num_ps > cutlass.Int32(0):
                _emit_problem_shapes(
                    problem_shapes, g3, num_groups, rows_clamped, num_ps,
                    ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
                )
            s_base[g3] = rows_clamped
            g_scratch[g3] = cutlass.Int32(0)
            if has_slots != cutlass.Int32(0):
                slot_to_expert[g3] = cutlass.Int32(-1)
            g3 = g3 + cutlass.Int32(_ROUTING_MULTI_THREADS)
        cute.arch.barrier()
        if tidx == cutlass.Int32(0):
            g_scratch[num_groups] = cutlass.Int32(0)
        if has_slots != cutlass.Int32(0):
            _emit_slot_list_warp0(slot_to_expert, s_base, num_groups, tidx)


@cute.jit
def moe_build_routing_multi_sm120(
    topk_ids: cute.Tensor,
    masked_m: cute.Tensor,
    row_map: cute.Tensor,
    slot_of_flat: cute.Tensor,
    g_scratch: cute.Tensor,
    slot_to_expert: cute.Tensor,
    problem_shapes: cute.Tensor,
    topk_w: cute.Tensor,
    weight_of_slot: cute.Tensor,
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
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
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        moe_build_routing_multi_sm120_kernel(
            topk_ids, masked_m, row_map, slot_of_flat, g_scratch, slot_to_expert, problem_shapes,
            topk_w, weight_of_slot, num_pairs, topk, num_groups, m_cap,
            has_slots, has_weights, num_ps, ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTING_MULTI_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_build_routing_multi_sm120_kernel(
            topk_ids, masked_m, row_map, slot_of_flat, g_scratch, slot_to_expert, problem_shapes,
            topk_w, weight_of_slot, num_pairs, topk, num_groups, m_cap,
            has_slots, has_weights, num_ps, ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_ROUTING_MULTI_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 3. moe_build_routing_compact (small decode bitmap + general 1024-thread CTA)
# =============================================================================

_COMPACT_SMALL_THREADS = 256
_COMPACT_CTA_THREADS = 1024
_COMPACT_CLUSTER_CTAS = 8
_COMPACT_CLUSTER_STRIDE = _COMPACT_CLUSTER_CTAS * _COMPACT_CTA_THREADS  # 8192


@cute.jit
def _tok_from_pair(
    idx: cutlass.Int32,
    topk: cutlass.Int32,
    topk_pow2: cutlass.Int32,
    topk_shift: cutlass.Uint32,
) -> cutlass.Int32:
    tok = cutlass.Int32(0)
    if topk_pow2 != cutlass.Int32(0):
        tok = cutlass.Int32(cutlass.Uint32(idx) >> topk_shift)
    else:
        tok = idx // topk
    return tok


@cute.jit
def _block_excl_scan2_1024(
    v0: cutlass.Int32,
    v1: cutlass.Int32,
    s_w0: cute.Tensor,
    s_w1: cute.Tensor,
    lane: cutlass.Int32,
    warp: cutlass.Int32,
):
    """Fused two-channel warp-shuffle exclusive scan for 1024 threads (single barrier)."""
    iv0 = _warp_inclusive_scan_i32(v0, lane)
    iv1 = _warp_inclusive_scan_i32(v1, lane)
    if lane == cutlass.Int32(31):
        s_w0[warp] = iv0
        s_w1[warp] = iv1
    cute.arch.barrier()
    wt0 = s_w0[lane]
    wt1 = s_w1[lane]
    wi0 = _warp_inclusive_scan_i32(wt0, lane)
    wi1 = _warp_inclusive_scan_i32(wt1, lane)
    we0 = _shfl_idx_i32(wi0 - wt0, warp)
    we1 = _shfl_idx_i32(wi1 - wt1, warp)
    tot0 = _shfl_idx_i32(wi0, cutlass.Int32(31))
    tot1 = _shfl_idx_i32(wi1, cutlass.Int32(31))
    return we0 + iv0 - v0, tot0, we1 + iv1 - v1, tot1


@cute.kernel
def moe_routing_compact_small_kernel(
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
):
    """Decode compact builder (P <= 128, G <= 256, no ptr_arrays/tiles): bitmap + popc, 2 barriers."""
    tidx, _, _ = cute.arch.thread_idx()

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
    s_bits = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((8,)), byte_alignment=16)

    # Zero SMEM before pdl_wait_fence (local SMEM only; overlaps parent kernel tail)
    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)
    if tidx < cutlass.Int32(8):
        s_bits[tidx] = cutlass.Uint32(0)

    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)

    e = cutlass.Int32(-1)
    if tidx < num_pairs:
        eid = topk_ids[tidx]
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                e = eid
    cute.arch.barrier()

    rank = cutlass.Int32(0)
    if e >= cutlass.Int32(0):
        rank = cute.arch.atomic_add(s_cnt.iterator + e, cutlass.Int32(1))
        bit_mask = cutlass.Uint32(1) << cutlass.Uint32(e & cutlass.Int32(31))
        cute.arch.atomic_or(s_bits.iterator + (e >> cutlass.Int32(5)), bit_mask)
    cute.arch.barrier()

    num_words = (num_groups + cutlass.Int32(31)) >> cutlass.Int32(5)
    word = cutlass.Uint32(0)
    if lane < num_words:
        word = s_bits[lane]
    sync_warp()
    pc = cutlass.Int32(cute.arch.popc(word))
    incl = pc
    for sh in cutlass.range_constexpr(3):
        off = 1 << sh
        v = _shfl_up_i32(incl, cutlass.Int32(off))
        if lane >= cutlass.Int32(off):
            incl = incl + v
        sync_warp()
    excl = incl - pc
    active = _shfl_idx_i32(incl, num_words - cutlass.Int32(1))

    ew = cutlass.Int32(0)
    if e >= cutlass.Int32(0):
        ew = e >> cutlass.Int32(5)
    sync_warp()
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
                topk_u = cutlass.Uint32(topk)
                topk_pow2 = cutlass.Int32(0)
                if (topk_u & (topk_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
                    topk_pow2 = cutlass.Int32(1)
                row_map[row] = _tok_from_pair(tidx, topk, topk_pow2, _bfind_u32_glue(topk_u))
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row] = topk_w[tidx]

    sync_warp()
    word_g = _shfl_idx_u32_local(word, warp)
    excl_g = _shfl_idx_i32(excl, warp)
    if tidx < num_groups:
        below_mask_g = (cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1)
        b0_g = excl_g + cutlass.Int32(cute.arch.popc(word_g & below_mask_g))
        cnt = s_cnt[tidx]
        masked_m[tidx] = cnt
        blk0[tidx] = b0_g
        if num_ps > cutlass.Int32(0):
            _emit_problem_shapes(
                problem_shapes, tidx, num_groups, cnt, num_ps,
                ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            )
        if has_slots != cutlass.Int32(0):
            if cnt > cutlass.Int32(0):
                slot_to_expert[b0_g] = tidx
            if tidx >= active:
                slot_to_expert[tidx] = cutlass.Int32(-1)

    if tidx == cutlass.Int32(0):
        blk0[num_groups] = active
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)


@cute.jit
def moe_build_routing_compact_small_sm120(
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
    if pdl != cutlass.Int32(0):
        moe_routing_compact_small_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, row_map, weight_of_slot, num_pairs, topk, num_groups,
            has_slots, has_row_map, has_weights, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_SMALL_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_routing_compact_small_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, row_map, weight_of_slot, num_pairs, topk, num_groups,
            has_slots, has_row_map, has_weights, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_SMALL_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def _block_excl_scan_1024(
    val: cutlass.Int32,
    s_wsum: cute.Tensor,
    lane: cutlass.Int32,
    warp: cutlass.Int32,
):
    """Two-level warp shuffle exclusive scan for 1024 threads (32 warps). Returns (excl, total)."""
    iv = _warp_inclusive_scan_i32(val, lane)
    if lane == cutlass.Int32(31):
        s_wsum[warp] = iv
    cute.arch.barrier()
    wt = s_wsum[lane]
    w_incl = _warp_inclusive_scan_i32(wt, lane)
    w_excl = _shfl_idx_i32(w_incl - wt, warp)
    total = _shfl_idx_i32(w_incl, cutlass.Int32(31))
    return w_excl + iv - val, total


@cute.jit
def _emit_ptr_arrays_set(
    ptr_arrays: cute.Tensor,
    set_idx: cutlass.Int32,
    g: cutlass.Int32,
    num_groups: cutlass.Int32,
    b0_i64: cutlass.Int64,
    base0: cutlass.Int64,
    step0: cutlass.Int64,
    base1: cutlass.Int64,
    step1: cutlass.Int64,
    base2: cutlass.Int64,
    step2: cutlass.Int64,
):
    g_i64 = cutlass.Int64(num_groups)
    off = cutlass.Int64(set_idx) * cutlass.Int64(3) * g_i64 + cutlass.Int64(g)
    ptr_arrays[off] = base0 + b0_i64 * step0
    ptr_arrays[off + g_i64] = base1 + b0_i64 * step1
    ptr_arrays[off + cutlass.Int64(2) * g_i64] = base2 + b0_i64 * step2


@cute.jit
def _block_excl_scan2_256(
    v0: cutlass.Int32,
    v1: cutlass.Int32,
    s_w0: cute.Tensor,
    s_w1: cute.Tensor,
    lane: cutlass.Int32,
    warp: cutlass.Int32,
):
    """Fused two-channel warp-shuffle exclusive scan for 256 threads (8 warps, 3-step scan)."""
    iv0 = _warp_inclusive_scan_i32(v0, lane)
    iv1 = _warp_inclusive_scan_i32(v1, lane)
    if lane == cutlass.Int32(31):
        s_w0[warp] = iv0
        s_w1[warp] = iv1
    cute.arch.barrier()
    wt0 = cutlass.Int32(0)
    wt1 = cutlass.Int32(0)
    if lane < cutlass.Int32(8):
        wt0 = s_w0[lane]
        wt1 = s_w1[lane]
    sync_warp()
    wi0 = wt0
    wi1 = wt1
    for sh in cutlass.range_constexpr(3):
        off = 1 << sh
        u0 = _shfl_up_i32(wi0, cutlass.Int32(off))
        u1 = _shfl_up_i32(wi1, cutlass.Int32(off))
        if lane >= cutlass.Int32(off):
            wi0 = wi0 + u0
            wi1 = wi1 + u1
        sync_warp()
    we0 = _shfl_idx_i32(wi0 - wt0, warp)
    we1 = _shfl_idx_i32(wi1 - wt1, warp)
    tot0 = _shfl_idx_i32(wi0, cutlass.Int32(7))
    tot1 = _shfl_idx_i32(wi1, cutlass.Int32(7))
    return we0 + iv0 - v0, tot0, we1 + iv1 - v1, tot1


@cute.jit
def _block_excl_scan_256(
    val: cutlass.Int32,
    s_wsum: cute.Tensor,
    lane: cutlass.Int32,
    warp: cutlass.Int32,
):
    """Single-channel warp-shuffle exclusive scan for 256 threads (8 warps)."""
    iv = _warp_inclusive_scan_i32(val, lane)
    if lane == cutlass.Int32(31):
        s_wsum[warp] = iv
    cute.arch.barrier()
    wt = cutlass.Int32(0)
    if lane < cutlass.Int32(8):
        wt = s_wsum[lane]
    sync_warp()
    wi = wt
    for sh in cutlass.range_constexpr(3):
        off = 1 << sh
        u = _shfl_up_i32(wi, cutlass.Int32(off))
        if lane >= cutlass.Int32(off):
            wi = wi + u
        sync_warp()
    we = _shfl_idx_i32(wi - wt, warp)
    tot = _shfl_idx_i32(wi, cutlass.Int32(7))
    return we + iv - val, tot


@cute.kernel
def moe_routing_compact_cta256_kernel(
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
):
    """Low-latency 256-thread compact builder (G <= 256, 4 reg pairs -> zero spill <= 1024)."""
    tidx, _, _ = cute.arch.thread_idx()

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
    s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
    s_wsum_b = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
    s_wsum_a = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
    s_wsum_t = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)

    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)
    topk_u = cutlass.Uint32(topk)
    topk_pow2 = cutlass.Int32(0)
    if (topk_u & (topk_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
        topk_pow2 = cutlass.Int32(1)
    topk_shift = _bfind_u32_glue(topk_u)

    ev = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    rk = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    for k in cutlass.range_constexpr(4):
        idx_k = tidx + cutlass.Int32(k * 256)
        e_k = cutlass.Int32(-1)
        if idx_k < num_pairs:
            eid = topk_ids[idx_k]
            if eid >= cutlass.Int32(0):
                if eid < num_groups:
                    e_k = eid
        ev[k] = e_k
        rk[k] = cutlass.Int32(0)
    cute.arch.barrier()

    for k in cutlass.range_constexpr(4):
        e_k = ev[k]
        if e_k >= cutlass.Int32(0):
            rk[k] = cute.arch.atomic_add(s_cnt.iterator + e_k, cutlass.Int32(1))

    i = tidx + cutlass.Int32(1024)
    while i < num_pairs:
        eid = topk_ids[i]
        valid = cutlass.Int32(0)
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                valid = cutlass.Int32(1)
        if valid != cutlass.Int32(0):
            r_sp = cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
            slot_of_flat[i] = r_sp
        else:
            slot_of_flat[i] = cutlass.Int32(-1)
        i = i + cutlass.Int32(256)
    cute.arch.barrier()

    cnt = cutlass.Int32(0)
    if tidx < num_groups:
        cnt = s_cnt[tidx]
    nb = (cnt + cutlass.Int32(127)) >> cutlass.Int32(7)
    act = cutlass.Int32(0)
    if cnt > cutlass.Int32(0):
        act = cutlass.Int32(1)

    b0, blocks_total, a0, active_total = _block_excl_scan2_256(nb, act, s_wsum_b, s_wsum_a, lane, warp)

    t0 = cutlass.Int32(0)
    tiles_total = cutlass.Int32(0)
    if with_tiles != cutlass.Int32(0):
        nt_i = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
        t0, tiles_total = _block_excl_scan_256(nt_i, s_wsum_t, lane, warp)

    if tidx < num_groups:
        s_blk0[tidx] = b0
        masked_m[tidx] = cnt
        blk0[tidx] = b0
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
            if cnt > cutlass.Int32(0):
                slot_to_expert[a0] = tidx
            if tidx >= active_total:
                slot_to_expert[tidx] = cutlass.Int32(-1)
        if with_tiles != cutlass.Int32(0):
            nt = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
            kt = cutlass.Int32(0)
            while kt < nt:
                ti = t0 + kt
                left = cnt - kt * cutlass.Int32(64)
                rr = cutlass.Int32(64)
                if left < cutlass.Int32(64):
                    rr = left
                if ti < tiles_cap:
                    packed_tile = (
                        ((b0 << cutlass.Int32(1)) + kt)
                        | (tidx << cutlass.Int32(14))
                        | ((rr - cutlass.Int32(1)) << cutlass.Int32(24))
                    )
                    slot_tiles[ti] = packed_tile
                kt = kt + cutlass.Int32(1)

    if with_tiles != cutlass.Int32(0):
        tf = tiles_total + tidx
        while tf < tiles_cap:
            slot_tiles[tf] = cutlass.Int32(-1)
            tf = tf + cutlass.Int32(256)
        if tidx == cutlass.Int32(0):
            tt = tiles_total
            if tt > tiles_cap:
                tt = tiles_cap
            slot_tiles[tiles_cap] = tt

    if tidx == cutlass.Int32(0):
        blk0[num_groups] = blocks_total
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)
    cute.arch.barrier()

    for k in cutlass.range_constexpr(4):
        idx_k = tidx + cutlass.Int32(k * 256)
        if idx_k < num_pairs:
            e_k = ev[k]
            if e_k < cutlass.Int32(0):
                slot_of_flat[idx_k] = cutlass.Int32(-1)
            else:
                row_k = (s_blk0[e_k] << cutlass.Int32(7)) + rk[k]
                slot_of_flat[idx_k] = row_k
                if has_row_map != cutlass.Int32(0):
                    row_map[row_k] = _tok_from_pair(idx_k, topk, topk_pow2, topk_shift)
                if has_weights != cutlass.Int32(0):
                    weight_of_slot[row_k] = topk_w[idx_k]

    i2 = tidx + cutlass.Int32(1024)
    while i2 < num_pairs:
        rk2 = slot_of_flat[i2]
        if rk2 >= cutlass.Int32(0):
            e2 = topk_ids[i2]
            row2 = (s_blk0[e2] << cutlass.Int32(7)) + rk2
            slot_of_flat[i2] = row2
            if has_row_map != cutlass.Int32(0):
                row_map[row2] = _tok_from_pair(i2, topk, topk_pow2, topk_shift)
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row2] = topk_w[i2]
        i2 = i2 + cutlass.Int32(256)


@cute.jit
def moe_build_routing_compact_cta256_sm120(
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
    if pdl != cutlass.Int32(0):
        moe_routing_compact_cta256_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[256, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_routing_compact_cta256_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[256, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def moe_routing_compact_cta_kernel(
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
):
    """General 1024-thread compact routing builder: 8 reg pairs (zero spill <= 8192), all G <= 1024."""
    tidx, _, _ = cute.arch.thread_idx()

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_wsum_b = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_a = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_t = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)

    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)
    topk_u = cutlass.Uint32(topk)
    topk_pow2 = cutlass.Int32(0)
    if (topk_u & (topk_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
        topk_pow2 = cutlass.Int32(1)
    topk_shift = _bfind_u32_glue(topk_u)

    # Prefetch 8 pairs per thread in registers (covers P <= 8192 with ZERO global spill/reload)
    ev = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
    rk = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
    for k in cutlass.range_constexpr(8):
        idx_k = tidx + cutlass.Int32(k * _COMPACT_CTA_THREADS)
        e_k = cutlass.Int32(-1)
        if idx_k < num_pairs:
            eid = topk_ids[idx_k]
            if eid >= cutlass.Int32(0):
                if eid < num_groups:
                    e_k = eid
        ev[k] = e_k
        rk[k] = cutlass.Int32(0)
    cute.arch.barrier()

    for k in cutlass.range_constexpr(8):
        e_k = ev[k]
        if e_k >= cutlass.Int32(0):
            rk[k] = cute.arch.atomic_add(s_cnt.iterator + e_k, cutlass.Int32(1))

    # Remaining pairs beyond 8192: park local rank in slot_of_flat temporarily (zero global scratch)
    i = tidx + cutlass.Int32(8 * _COMPACT_CTA_THREADS)
    while i < num_pairs:
        eid = topk_ids[i]
        valid = cutlass.Int32(0)
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                valid = cutlass.Int32(1)
        if valid != cutlass.Int32(0):
            r_sp = cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
            slot_of_flat[i] = r_sp
        else:
            slot_of_flat[i] = cutlass.Int32(-1)
        i = i + cutlass.Int32(_COMPACT_CTA_THREADS)
    cute.arch.barrier()

    cnt = cutlass.Int32(0)
    if tidx < num_groups:
        cnt = s_cnt[tidx]

    nb = (cnt + cutlass.Int32(127)) >> cutlass.Int32(7)
    act = cutlass.Int32(0)
    if cnt > cutlass.Int32(0):
        act = cutlass.Int32(1)

    b0, blocks_total, a0, active_total = _block_excl_scan2_1024(nb, act, s_wsum_b, s_wsum_a, lane, warp)

    t0 = cutlass.Int32(0)
    tiles_total = cutlass.Int32(0)
    if with_tiles != cutlass.Int32(0):
        nt_i = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
        t0, tiles_total = _block_excl_scan_1024(nt_i, s_wsum_t, lane, warp)

    if tidx < num_groups:
        s_blk0[tidx] = b0
        masked_m[tidx] = cnt
        blk0[tidx] = b0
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
            if cnt > cutlass.Int32(0):
                slot_to_expert[a0] = tidx
            if tidx >= active_total:
                slot_to_expert[tidx] = cutlass.Int32(-1)
        if with_tiles != cutlass.Int32(0):
            nt = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
            k = cutlass.Int32(0)
            while k < nt:
                ti = t0 + k
                left = cnt - k * cutlass.Int32(64)
                rr = cutlass.Int32(64)
                if left < cutlass.Int32(64):
                    rr = left
                if ti < tiles_cap:
                    packed_tile = (
                        ((b0 << cutlass.Int32(1)) + k)
                        | (tidx << cutlass.Int32(14))
                        | ((rr - cutlass.Int32(1)) << cutlass.Int32(24))
                    )
                    slot_tiles[ti] = packed_tile
                k = k + cutlass.Int32(1)

    if with_tiles != cutlass.Int32(0):
        tf = tiles_total + tidx
        while tf < tiles_cap:
            slot_tiles[tf] = cutlass.Int32(-1)
            tf = tf + cutlass.Int32(_COMPACT_CTA_THREADS)
        if tidx == cutlass.Int32(0):
            tt = tiles_total
            if tt > tiles_cap:
                tt = tiles_cap
            slot_tiles[tiles_cap] = tt

    if tidx == cutlass.Int32(0):
        blk0[num_groups] = blocks_total
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)
    cute.arch.barrier()

    # Place 8 register-cached pairs
    for k in cutlass.range_constexpr(8):
        idx_k = tidx + cutlass.Int32(k * _COMPACT_CTA_THREADS)
        if idx_k < num_pairs:
            e_k = ev[k]
            if e_k < cutlass.Int32(0):
                slot_of_flat[idx_k] = cutlass.Int32(-1)
            else:
                row_k = (s_blk0[e_k] << cutlass.Int32(7)) + rk[k]
                slot_of_flat[idx_k] = row_k
                if has_row_map != cutlass.Int32(0):
                    row_map[row_k] = _tok_from_pair(idx_k, topk, topk_pow2, topk_shift)
                if has_weights != cutlass.Int32(0):
                    weight_of_slot[row_k] = topk_w[idx_k]

    # Place remaining spilled pairs
    i2 = tidx + cutlass.Int32(8 * _COMPACT_CTA_THREADS)
    while i2 < num_pairs:
        rk2 = slot_of_flat[i2]
        if rk2 >= cutlass.Int32(0):
            e2 = topk_ids[i2]
            row2 = (s_blk0[e2] << cutlass.Int32(7)) + rk2
            slot_of_flat[i2] = row2
            if has_row_map != cutlass.Int32(0):
                row_map[row2] = _tok_from_pair(i2, topk, topk_pow2, topk_shift)
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row2] = topk_w[i2]
        i2 = i2 + cutlass.Int32(_COMPACT_CTA_THREADS)


@cute.jit
def moe_build_routing_compact_sm120(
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
    if pdl != cutlass.Int32(0):
        moe_routing_compact_cta_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_routing_compact_cta_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def moe_routing_compact_cluster_kernel(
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
):
    """8-CTA Thread-Block Cluster DSMEM compact routing builder (8 reg pairs/thr -> 65536 zero-spill, 0 scratch)."""
    tidx, _, _ = cute.arch.thread_idx()
    crank = _cluster_ctarank()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_base = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_wsum_b = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_a = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_t = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)
    topk_u = cutlass.Uint32(topk)
    topk_pow2 = cutlass.Int32(0)
    if (topk_u & (topk_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
        topk_pow2 = cutlass.Int32(1)
    topk_shift = _bfind_u32_glue(topk_u)

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)

    i0 = (crank << cutlass.Int32(10)) + tidx
    ev = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
    rk = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
    for k in cutlass.range_constexpr(8):
        idx_k = i0 + cutlass.Int32(k * _COMPACT_CLUSTER_STRIDE)
        e_k = cutlass.Int32(-1)
        if idx_k < num_pairs:
            eid = topk_ids[idx_k]
            if eid >= cutlass.Int32(0):
                if eid < num_groups:
                    e_k = eid
        ev[k] = e_k
        rk[k] = cutlass.Int32(0)
    cute.arch.barrier()

    for k in cutlass.range_constexpr(8):
        e_k = ev[k]
        if e_k >= cutlass.Int32(0):
            rk[k] = cute.arch.atomic_add(s_cnt.iterator + e_k, cutlass.Int32(1))

    # Overflow pairs beyond 65536 (rare): park local rank in slot_of_flat
    i = i0 + cutlass.Int32(8 * _COMPACT_CLUSTER_STRIDE)
    while i < num_pairs:
        eid = topk_ids[i]
        valid = cutlass.Int32(0)
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                valid = cutlass.Int32(1)
        if valid != cutlass.Int32(0):
            r_sp = cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
            slot_of_flat[i] = r_sp
        else:
            slot_of_flat[i] = cutlass.Int32(-1)
        i = i + cutlass.Int32(_COMPACT_CLUSTER_STRIDE)

    # Cluster-wide sync so every CTA's s_cnt[0..G-1] is complete & visible via DSMEM
    _cluster_arrive()
    _cluster_wait()

    cnt = cutlass.Int32(0)
    my_base = cutlass.Int32(0)
    if tidx < num_groups:
        s_cnt_addr = cutlass.Uint32(s_cnt.iterator.toint()) + cutlass.Uint32(tidx << cutlass.Int32(2))
        for c in cutlass.range_constexpr(8):
            vc = _lds_cluster_i32(_mapa_shared_cluster_u32(s_cnt_addr, cutlass.Uint32(c)))
            if cutlass.Int32(c) < crank:
                my_base = my_base + vc
            cnt = cnt + vc

    # All peer DSMEM reads done; matching _cluster_wait sits at kernel exit so no CTA frees SMEM early
    _cluster_arrive()

    nb = (cnt + cutlass.Int32(127)) >> cutlass.Int32(7)
    act = cutlass.Int32(0)
    if cnt > cutlass.Int32(0):
        act = cutlass.Int32(1)

    b0, blocks_total, a0, active_total = _block_excl_scan2_1024(nb, act, s_wsum_b, s_wsum_a, lane, warp)

    t0 = cutlass.Int32(0)
    tiles_total = cutlass.Int32(0)
    if with_tiles != cutlass.Int32(0):
        nt_i = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
        t0, tiles_total = _block_excl_scan_1024(nt_i, s_wsum_t, lane, warp)

    if tidx < num_groups:
        s_base[tidx] = (b0 << cutlass.Int32(7)) + my_base
        if (tidx & cutlass.Int32(7)) == crank:
            masked_m[tidx] = cnt
            blk0[tidx] = b0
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
                if cnt > cutlass.Int32(0):
                    slot_to_expert[a0] = tidx
                if tidx >= active_total:
                    slot_to_expert[tidx] = cutlass.Int32(-1)
            if with_tiles != cutlass.Int32(0):
                nt = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
                kt = cutlass.Int32(0)
                while kt < nt:
                    ti = t0 + kt
                    left = cnt - kt * cutlass.Int32(64)
                    rr = cutlass.Int32(64)
                    if left < cutlass.Int32(64):
                        rr = left
                    if ti < tiles_cap:
                        packed_tile = (
                            ((b0 << cutlass.Int32(1)) + kt)
                            | (tidx << cutlass.Int32(14))
                            | ((rr - cutlass.Int32(1)) << cutlass.Int32(24))
                        )
                        slot_tiles[ti] = packed_tile
                    kt = kt + cutlass.Int32(1)

    if with_tiles != cutlass.Int32(0):
        tf = tiles_total + i0
        while tf < tiles_cap:
            slot_tiles[tf] = cutlass.Int32(-1)
            tf = tf + cutlass.Int32(_COMPACT_CLUSTER_STRIDE)
        if crank == cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                tt = tiles_total
                if tt > tiles_cap:
                    tt = tiles_cap
                slot_tiles[tiles_cap] = tt

    if crank == cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            blk0[num_groups] = blocks_total
            if has_slots != cutlass.Int32(0):
                slot_sched[0] = cutlass.Int32(0)
                slot_sched[1] = cutlass.Int32(0)
    cute.arch.barrier()

    # 8x-parallel register-cached scatter
    for k in cutlass.range_constexpr(8):
        idx_k = i0 + cutlass.Int32(k * _COMPACT_CLUSTER_STRIDE)
        if idx_k < num_pairs:
            e_k = ev[k]
            if e_k < cutlass.Int32(0):
                slot_of_flat[idx_k] = cutlass.Int32(-1)
            else:
                row_k = s_base[e_k] + rk[k]
                slot_of_flat[idx_k] = row_k
                if has_row_map != cutlass.Int32(0):
                    row_map[row_k] = _tok_from_pair(idx_k, topk, topk_pow2, topk_shift)
                if has_weights != cutlass.Int32(0):
                    weight_of_slot[row_k] = topk_w[idx_k]

    # Overflow pairs beyond 65536
    i2 = i0 + cutlass.Int32(8 * _COMPACT_CLUSTER_STRIDE)
    while i2 < num_pairs:
        rk2 = slot_of_flat[i2]
        if rk2 >= cutlass.Int32(0):
            e2 = topk_ids[i2]
            row2 = s_base[e2] + rk2
            slot_of_flat[i2] = row2
            if has_row_map != cutlass.Int32(0):
                row_map[row2] = _tok_from_pair(i2, topk, topk_pow2, topk_shift)
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row2] = topk_w[i2]
        i2 = i2 + cutlass.Int32(_COMPACT_CLUSTER_STRIDE)

    _cluster_wait()


@cute.jit
def moe_build_routing_compact_cluster_sm120(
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
    if pdl != cutlass.Int32(0):
        moe_routing_compact_cluster_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            pdl,
        ).launch(
            grid=[_COMPACT_CLUSTER_CTAS, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[_COMPACT_CLUSTER_CTAS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_routing_compact_cluster_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            pdl,
        ).launch(
            grid=[_COMPACT_CLUSTER_CTAS, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[_COMPACT_CLUSTER_CTAS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 4. moe_build_sorted (contiguous sorted routing builder)
# =============================================================================

@cute.kernel
def moe_build_sorted_sm120_kernel(
    topk_ids: cute.Tensor,
    sorted_expert_ids: cute.Tensor,
    flat_to_sorted: cute.Tensor,
    num_padded_dev: cute.Tensor,
    num_pairs: cutlass.Int32,
    num_groups: cutlass.Int32,
    block_m: cutlass.Int32,
    p_max: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    # Do not release dependents early: routing writes masked_m/blk0/slot_of_flat read pre-wait by GEMM/combine
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    s_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    s_fill = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    s_p_actual = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=16)

    g = tidx
    while g < num_groups:
        s_cnt[g] = cutlass.Int32(0)
        g = g + cutlass.Int32(_ROUTING_THREADS)
    if tidx == cutlass.Int32(0):
        s_cnt[_MAX_GROUPS] = cutlass.Int32(0)
        s_off[_MAX_GROUPS] = cutlass.Int32(0)
        s_fill[_MAX_GROUPS] = cutlass.Int32(0)
    cute.arch.barrier()

    i = tidx
    while i < num_pairs:
        eid = topk_ids[i]
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
        i = i + cutlass.Int32(_ROUTING_THREADS)
    cute.arch.barrier()

    bm_mask = block_m - cutlass.Int32(1)
    if tidx < cutlass.Int32(32):
        lane = tidx
        base = cutlass.Int32(0)
        chunk = cutlass.Int32(0)
        while chunk < num_groups:
            e = chunk + lane
            c = cutlass.Int32(0)
            if e < num_groups:
                c = s_cnt[e]
            padded = cutlass.Int32(0)
            if c > cutlass.Int32(0):
                padded = (c + bm_mask) & (~bm_mask)
            incl = _warp_inclusive_scan_i32(padded, lane)
            if e < num_groups:
                s_off[e] = incl - padded + base
                s_fill[e] = cutlass.Int32(0)
            sync_warp()
            base = base + _shfl_idx_i32(incl, cutlass.Int32(31))
            chunk = chunk + cutlass.Int32(32)
        if lane == cutlass.Int32(0):
            s_p_actual[0] = base
            num_padded_dev[0] = base
    cute.arch.barrier()

    p_actual = s_p_actual[0]
    r_idx = tidx
    while r_idx < p_max:
        r0 = (r_idx // block_m) * block_m
        eid_out = cutlass.Int32(-1)
        if r0 < p_actual:
            lo = cutlass.Int32(0)
            hi = num_groups - cutlass.Int32(1)
            while lo < hi:
                mid = (lo + hi + cutlass.Int32(1)) >> cutlass.Int32(1)
                if s_off[mid] <= r0:
                    lo = mid
                else:
                    hi = mid - cutlass.Int32(1)
            eid_out = lo
        sorted_expert_ids[r_idx] = eid_out
        r_idx = r_idx + cutlass.Int32(_ROUTING_THREADS)

    i2 = tidx
    while i2 < num_pairs:
        eid = topk_ids[i2]
        valid = cutlass.Int32(0)
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                valid = cutlass.Int32(1)
        if valid != cutlass.Int32(0):
            r = cute.arch.atomic_add(s_fill.iterator + eid, cutlass.Int32(1))
            flat_to_sorted[i2] = s_off[eid] + r
        else:
            flat_to_sorted[i2] = cutlass.Int32(-1)
        i2 = i2 + cutlass.Int32(_ROUTING_THREADS)


@cute.jit
def moe_build_sorted_sm120(
    topk_ids: cute.Tensor,
    sorted_expert_ids: cute.Tensor,
    flat_to_sorted: cute.Tensor,
    num_padded_dev: cute.Tensor,
    num_pairs: cutlass.Int32,
    num_groups: cutlass.Int32,
    block_m: cutlass.Int32,
    p_max: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        moe_build_sorted_sm120_kernel(
            topk_ids, sorted_expert_ids, flat_to_sorted, num_padded_dev,
            num_pairs, num_groups, block_m, p_max, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[_ROUTING_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_build_sorted_sm120_kernel(
            topk_ids, sorted_expert_ids, flat_to_sorted, num_padded_dev,
            num_pairs, num_groups, block_m, p_max, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[_ROUTING_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 5. moe_combine (weighted sum + optional bias/bias_scale, 8 bf16/thread, fp32 acc)
#    - Pre-PDL-wait routing prefetch (slot_of_flat/topk_w are grandparent-or-older)
#    - 8-way parallel streaming LDG.128.CS + STG.128.CS (preserves hot dn in L2!)
#    - moe_combine_small_sm120 (128 thr, flat, <=64 regs, PDL co-resident with decode FC2)
#    - moe_combine_sm120       (256 thr, strided/flat for M > 128 prefill)
# =============================================================================

_COMBINE_SMALL_THREADS = 128
_COMBINE_LARGE_THREADS = 256


@cute.jit
def _combine_accum_u32x4(
    w: cutlass.Float32,
    u0: cutlass.Uint32,
    u1: cutlass.Uint32,
    u2: cutlass.Uint32,
    u3: cutlass.Uint32,
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    a2: cutlass.Float32,
    a3: cutlass.Float32,
    a4: cutlass.Float32,
    a5: cutlass.Float32,
    a6: cutlass.Float32,
    a7: cutlass.Float32,
):
    f0, f1 = unpack_bf16x2_to_f32_pair(u0)
    f2, f3 = unpack_bf16x2_to_f32_pair(u1)
    f4, f5 = unpack_bf16x2_to_f32_pair(u2)
    f6, f7 = unpack_bf16x2_to_f32_pair(u3)
    a0, a1 = fma_rn_f32x2(w, w, f0, f1, a0, a1)
    a2, a3 = fma_rn_f32x2(w, w, f2, f3, a2, a3)
    a4, a5 = fma_rn_f32x2(w, w, f4, f5, a4, a5)
    a6, a7 = fma_rn_f32x2(w, w, f6, f7, a6, a7)
    return a0, a1, a2, a3, a4, a5, a6, a7


@cute.jit
def _combine_prefetch_routing8(
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    t: cutlass.Int32,
    topk: cutlass.Int32,
    slots: cute.Tensor,
    ws: cute.Tensor,
):
    pair_base = cutlass.Int64(t) * cutlass.Int64(topk)
    for k in cutlass.range_constexpr(8):
        sk = cutlass.Int32(-1)
        wk = cutlass.Float32(0.0)
        if cutlass.Int32(k) < topk:
            sk = slot_of_flat[pair_base + cutlass.Int64(k)]
            wk = topk_w[pair_base + cutlass.Int64(k)]
        slots[k] = sk
        ws[k] = wk


@cute.jit
def _combine_exec_item(
    dn_base: cutlass.Uint64,
    out_base: cutlass.Uint64,
    bias_base: cutlass.Uint64,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    bias_scale: cute.Tensor,
    slots: cute.Tensor,
    ws: cute.Tensor,
    t: cutlass.Int32,
    hv: cutlass.Int32,
    topk: cutlass.Int32,
    h_bytes: cutlass.Int64,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
):
    col_bytes = cutlass.Int64(hv) << cutlass.Int64(4)
    a0 = cutlass.Float32(0.0)
    a1 = cutlass.Float32(0.0)
    a2 = cutlass.Float32(0.0)
    a3 = cutlass.Float32(0.0)
    a4 = cutlass.Float32(0.0)
    a5 = cutlass.Float32(0.0)
    a6 = cutlass.Float32(0.0)
    a7 = cutlass.Float32(0.0)

    if topk <= cutlass.Int32(8):
        u = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(4, 1)), cutlass.Uint32)
        valid_mask = cutlass.Uint32(0)
        for k in cutlass.range_constexpr(8):
            sk = slots[k]
            u[k, 0] = cutlass.Uint32(0)
            u[k, 1] = cutlass.Uint32(0)
            u[k, 2] = cutlass.Uint32(0)
            u[k, 3] = cutlass.Uint32(0)
            if sk >= cutlass.Int32(0):
                valid_mask = valid_mask | cutlass.Uint32(1 << k)
                r0, r1, r2, r3 = _ldg128_cs(dn_base + cutlass.Uint64(cutlass.Int64(sk) * h_bytes + col_bytes))
                u[k, 0] = r0
                u[k, 1] = r1
                u[k, 2] = r2
                u[k, 3] = r3
        for k in cutlass.range_constexpr(8):
            if (valid_mask & cutlass.Uint32(1 << k)) != cutlass.Uint32(0):
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_u32x4(
                    ws[k], u[k, 0], u[k, 1], u[k, 2], u[k, 3],
                    a0, a1, a2, a3, a4, a5, a6, a7,
                )
    else:
        pair_base = cutlass.Int64(t) * cutlass.Int64(topk)
        j = cutlass.Int32(0)
        while j < topk:
            slot = slot_of_flat[pair_base + cutlass.Int64(j)]
            if slot >= cutlass.Int32(0):
                w = topk_w[pair_base + cutlass.Int64(j)]
                u0, u1, u2, u3 = _ldg128_cs(dn_base + cutlass.Uint64(cutlass.Int64(slot) * h_bytes + col_bytes))
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_u32x4(
                    w, u0, u1, u2, u3, a0, a1, a2, a3, a4, a5, a6, a7,
                )
            j = j + cutlass.Int32(1)

    if has_bias != cutlass.Int32(0):
        bs = cutlass.Float32(1.0)
        if has_bias_scale != cutlass.Int32(0):
            bs = bias_scale[t]
        bu0, bu1, bu2, bu3 = ldg128_nc(bias_base + cutlass.Uint64(cutlass.Int64(t) * h_bytes + col_bytes))
        a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_u32x4(
            bs, bu0, bu1, bu2, bu3, a0, a1, a2, a3, a4, a5, a6, a7,
        )

    p0 = f32x2_to_bf16x2(a0, a1)
    p1 = f32x2_to_bf16x2(a2, a3)
    p2 = f32x2_to_bf16x2(a4, a5)
    p3 = f32x2_to_bf16x2(a6, a7)
    _stg128_cs(out_base + cutlass.Uint64(cutlass.Int64(t) * h_bytes + col_bytes), p0, p1, p2, p3)


@cute.jit
def _moe_combine_body(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    pdl: cutlass.Int32,
    THREADS: cutlass.Constexpr[int],
    STRIDED: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    num_hvec = H >> cutlass.Int32(3)  # 8 bf16 = 16 bytes per item
    hv_u = cutlass.Uint32(num_hvec)
    hv_mask = cutlass.Uint64(hv_u - cutlass.Uint32(1))
    hv_pow2 = cutlass.Int32(0)
    if (hv_u & (hv_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
        hv_pow2 = cutlass.Int32(1)
    hv_shift = cutlass.Uint64(_bfind_u32_glue(hv_u))

    total = cutlass.Int64(M) * cutlass.Int64(num_hvec)
    idx = cutlass.Int64(bidx) * cutlass.Int64(THREADS) + cutlass.Int64(tidx)

    # Wait on PDL upstream producer BEFORE reading any routing/expert buffers, then let the dependent launch
    # start (bb8a72c behaviour). Safe before out_i64 is written: a dependent kernel launched with the PDL
    # attribute reads out_i64 only after its own griddepcontrol.wait, which waits for this whole grid to
    # complete and flush; launch_dependents only lets it be scheduled earlier.
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    t0 = cutlass.Int32(0)
    hv0 = cutlass.Int32(0)
    slots = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
    ws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
    if idx < total:
        if hv_pow2 != cutlass.Int32(0):
            idx_u = cutlass.Uint64(idx)
            t0 = cutlass.Int32(idx_u >> hv_shift)
            hv0 = cutlass.Int32(idx_u & hv_mask)
        else:
            t0 = cutlass.Int32(idx // cutlass.Int64(num_hvec))
            hv0 = cutlass.Int32(idx - cutlass.Int64(t0) * cutlass.Int64(num_hvec))
        if topk <= cutlass.Int32(8):
            _combine_prefetch_routing8(slot_of_flat, topk_w, t0, topk, slots, ws)

    dn_base = cutlass.Uint64(dn_i64.iterator.toint())
    out_base = cutlass.Uint64(out_i64.iterator.toint())
    bias_base = cutlass.Uint64(bias_i64.iterator.toint())
    h_bytes = cutlass.Int64(H) << cutlass.Int64(1)

    if idx < total:
        _combine_exec_item(
            dn_base, out_base, bias_base, slot_of_flat, topk_w, bias_scale,
            slots, ws, t0, hv0, topk, h_bytes, has_bias, has_bias_scale,
        )

    if cutlass.const_expr(STRIDED != 0):
        stride = cutlass.Int64(gdim) * cutlass.Int64(THREADS)
        idx = idx + stride
        while idx < total:
            t = cutlass.Int32(0)
            hv = cutlass.Int32(0)
            if hv_pow2 != cutlass.Int32(0):
                idx_u = cutlass.Uint64(idx)
                t = cutlass.Int32(idx_u >> hv_shift)
                hv = cutlass.Int32(idx_u & hv_mask)
            else:
                t = cutlass.Int32(idx // cutlass.Int64(num_hvec))
                hv = cutlass.Int32(idx - cutlass.Int64(t) * cutlass.Int64(num_hvec))
            if topk <= cutlass.Int32(8):
                _combine_prefetch_routing8(slot_of_flat, topk_w, t, topk, slots, ws)
            _combine_exec_item(
                dn_base, out_base, bias_base, slot_of_flat, topk_w, bias_scale,
                slots, ws, t, hv, topk, h_bytes, has_bias, has_bias_scale,
            )
            idx = idx + stride


@cute.kernel
def moe_combine_small_sm120_kernel(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_combine_body(
        dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
        M, topk, H, has_bias, has_bias_scale, pdl,
        _COMBINE_SMALL_THREADS, 0,
    )


@cute.jit
def moe_combine_small_sm120(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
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
        moe_combine_small_sm120_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            M, topk, H, has_bias, has_bias_scale, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SMALL_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_combine_small_sm120_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            M, topk, H, has_bias, has_bias_scale, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SMALL_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def moe_combine_sm120_kernel(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_combine_body(
        dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
        M, topk, H, has_bias, has_bias_scale, pdl,
        _COMBINE_LARGE_THREADS, 0,
    )


@cute.jit
def moe_combine_sm120(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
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
        moe_combine_sm120_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            M, topk, H, has_bias, has_bias_scale, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_LARGE_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_combine_sm120_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            M, topk, H, has_bias, has_bias_scale, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_LARGE_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
