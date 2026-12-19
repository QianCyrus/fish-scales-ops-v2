"""SM120 MoE glue PTX primitives and router top-k (SMEM & reg256)."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import ldg128_nc
from kernels.common.mma_sm120 import ex2_approx_f32, fma_rn_f32
from kernels.common.quant_math import (
    div_rn_f32,
    fmax_f32,
    mul_rn_f32,
    reduce_max_32lanes,
    shfl_bfly_f32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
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
