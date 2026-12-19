"""Hopper (sm_90a) MoE router top-k selection kernels (SMEM + warp-register fast paths).

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.sm90.common import (
    bf16_u16_to_f32,
    div_rn_f32,
    ex2_approx_f32,
    f16_u16_to_f32,
    fma_rn_f32,
    fmax_f32,
    mul_rn_f32,
    pdl_prologue,
    reduce_max_32lanes,
    shfl_bfly_f32,
    shfl_bfly_i32,
    shfl_idx_i32,
    shfl_up_i32,
    u32_as_float,
)

_MAX_GROUPS = 1024
_LOG2E_HI = 1.4426950216293335  # float32(log2(e)), exact 0x3fb8aa3b
_LOG2E_LO = 1.9259629911266175e-8  # float32(log2(e) - _LOG2E_HI)


@cute.jit
def _exp_f32(x: cutlass.Float32) -> cutlass.Float32:
    t = fma_rn_f32(x, cutlass.Float32(_LOG2E_HI), mul_rn_f32(x, cutlass.Float32(_LOG2E_LO)))
    return ex2_approx_f32(t)


@cute.jit
def _reduce_sum_32lanes(val: cutlass.Float32) -> cutlass.Float32:
    v = val + shfl_bfly_f32(val, cutlass.Int32(16))
    v = v + shfl_bfly_f32(v, cutlass.Int32(8))
    v = v + shfl_bfly_f32(v, cutlass.Int32(4))
    v = v + shfl_bfly_f32(v, cutlass.Int32(2))
    v = v + shfl_bfly_f32(v, cutlass.Int32(1))
    return v


@cute.jit
def _warp_inclusive_scan_i32(val: cutlass.Int32, lane: cutlass.Int32) -> cutlass.Int32:
    x = val
    for off in cutlass.range_constexpr(5):
        d = 1 << off
        y = shfl_up_i32(x, cutlass.Int32(d))
        if lane >= cutlass.Int32(d):
            x = x + y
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
            chunk_tot = shfl_idx_i32(incl, cutlass.Int32(31))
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
            oe = shfl_bfly_i32(be, cutlass.Int32(d))
            if ov > bv:
                bv = ov
                be = oe
            else:
                if ov == bv:
                    if oe < be:
                        be = oe

        if lane == cutlass.Int32(0):
            s_best_v[b_off + j] = bv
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
                eid = expert_map[eid] if eid < E else expert_map[E]
            topk_ids[out_base + cutlass.Int64(j3)] = eid
            topk_w[out_base + cutlass.Int64(j3)] = mul_rn_f32(s_best_v[b_off + j3], inv)
            j3 = j3 + cutlass.Int32(1)


@cute.kernel
def _moe_topk_from_logits_u16_sm90_kernel(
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))  # bb8a72c order: wait, then trigger dependents at once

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
                lg = f16_u16_to_f32(raw_g) if is_fp16 != cutlass.Int32(0) else bf16_u16_to_f32(raw_g)
                shared_gate[token] = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) + _exp_f32(-lg))

        masked = cutlass.Int32(0)
        if has_n_valid != cutlass.Int32(0):
            if token >= n_valid[0]:
                masked = cutlass.Int32(1)

        if masked != cutlass.Int32(0):
            if lane == cutlass.Int32(0):
                sid = expert_map[E] if has_expert_map != cutlass.Int32(0) else E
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
                fv = f16_u16_to_f32(raw) if is_fp16 != cutlass.Int32(0) else bf16_u16_to_f32(raw)
                s_v[w_off + e] = fv
                row_max = fmax_f32(row_max, fv)
                e = e + cutlass.Int32(32)
            _router_token_select_and_write(
                s_v,
                s_best_v,
                s_best_e,
                expert_map,
                topk_ids,
                topk_w,
                token,
                warp,
                lane,
                E,
                topk,
                renormalize,
                has_expert_map,
                row_max,
            )
        token = token + token_stride


@cute.jit
def moe_topk_from_logits_u16_sm90(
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
        _moe_topk_from_logits_u16_sm90_kernel(
            logits_u16,
            n_valid,
            expert_map,
            topk_ids,
            topk_w,
            shared_gate,
            M,
            E,
            topk,
            renormalize,
            is_fp16,
            has_n_valid,
            has_expert_map,
            has_shared_gate,
            pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_from_logits_u16_sm90_kernel(
            logits_u16,
            n_valid,
            expert_map,
            topk_ids,
            topk_w,
            shared_gate,
            M,
            E,
            topk,
            renormalize,
            is_fp16,
            has_n_valid,
            has_expert_map,
            has_shared_gate,
            pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.kernel
def _moe_topk_from_logits_f32_sm90_kernel(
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))  # bb8a72c order: wait, then trigger dependents at once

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
            if token >= n_valid[0]:
                masked = cutlass.Int32(1)

        if masked != cutlass.Int32(0):
            if lane == cutlass.Int32(0):
                sid = expert_map[E] if has_expert_map != cutlass.Int32(0) else E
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
                s_v,
                s_best_v,
                s_best_e,
                expert_map,
                topk_ids,
                topk_w,
                token,
                warp,
                lane,
                E,
                topk,
                renormalize,
                has_expert_map,
                row_max,
            )
        token = token + token_stride


@cute.jit
def moe_topk_from_logits_f32_sm90(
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
        _moe_topk_from_logits_f32_sm90_kernel(
            logits_f32,
            n_valid,
            expert_map,
            topk_ids,
            topk_w,
            shared_gate,
            M,
            E,
            topk,
            renormalize,
            has_n_valid,
            has_expert_map,
            has_shared_gate,
            pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_from_logits_f32_sm90_kernel(
            logits_f32,
            n_valid,
            expert_map,
            topk_ids,
            topk_w,
            shared_gate,
            M,
            E,
            topk,
            renormalize,
            has_n_valid,
            has_expert_map,
            has_shared_gate,
            pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def _router_lane0_finalize(
    s_bv: cute.Tensor,
    s_be: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    token: cutlass.Int32,
    b_off: cutlass.Int32,
    E: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    full_denom: cutlass.Float32,
):
    shift = s_bv[b_off]
    denom = cutlass.Float32(0.0)
    j2 = cutlass.Int32(0)
    while j2 < topk:
        ex = _exp_f32(s_bv[b_off + j2] - shift)
        s_bv[b_off + j2] = ex
        denom = denom + ex
        j2 = j2 + cutlass.Int32(1)
    if renormalize == cutlass.Int32(0):
        denom = full_denom
    inv = div_rn_f32(cutlass.Float32(1.0), denom)
    out_base = cutlass.Int64(token) * cutlass.Int64(topk)
    j3 = cutlass.Int32(0)
    while j3 < topk:
        eid = s_be[b_off + j3]
        if has_expert_map != cutlass.Int32(0):
            eid = expert_map[eid] if eid < E else expert_map[E]
        topk_ids[out_base + cutlass.Int64(j3)] = eid
        topk_w[out_base + cutlass.Int64(j3)] = mul_rn_f32(s_bv[b_off + j3], inv)
        j3 = j3 + cutlass.Int32(1)


def _make_topk_reg_sm90(k_slots: int, is_f32: bool):
    assert k_slots in (4, 8)
    _eight = k_slots == 8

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
        pdl_prologue(pdl, tidx, cutlass.Int32(1))  # bb8a72c order: wait, then trigger dependents at once

        smem = cutlass.utils.SmemAllocator()
        s_bv = smem.allocate_tensor(cutlass.Float32, cute.make_layout((_ROUTER_WARPS * 8,)), byte_alignment=16)
        s_be = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_ROUTER_WARPS * 8,)), byte_alignment=16)

        warp = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        token = (bidx << cutlass.Int32(2)) + warp
        neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))

        while token < M:
            if has_shared_gate != cutlass.Int32(0):
                if lane == cutlass.Int32(0):
                    if cutlass.const_expr(is_f32):
                        lg = logits[token, E]
                    else:
                        raw_g = logits[token, E]
                        lg = f16_u16_to_f32(raw_g) if is_fp16 != cutlass.Int32(0) else bf16_u16_to_f32(raw_g)
                    shared_gate[token] = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) + _exp_f32(-lg))

            masked = cutlass.Int32(0)
            if has_n_valid != cutlass.Int32(0):
                if token >= n_valid[0]:
                    masked = cutlass.Int32(1)

            if masked != cutlass.Int32(0):
                if lane == cutlass.Int32(0):
                    sid = expert_map[E] if has_expert_map != cutlass.Int32(0) else E
                    out_base = cutlass.Int64(token) * cutlass.Int64(topk)
                    jm = cutlass.Int32(0)
                    while jm < topk:
                        topk_ids[out_base + cutlass.Int64(jm)] = sid
                        topk_w[out_base + cutlass.Int64(jm)] = cutlass.Float32(0.0)
                        jm = jm + cutlass.Int32(1)
            else:
                v0 = neg_inf
                v1 = neg_inf
                v2 = neg_inf
                v3 = neg_inf
                v4 = neg_inf
                v5 = neg_inf
                v6 = neg_inf
                v7 = neg_inf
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
                            v0 = bf16_u16_to_f32(logits[token, lane])
                        if lane + cutlass.Int32(32) < E:
                            v1 = bf16_u16_to_f32(logits[token, lane + cutlass.Int32(32)])
                        if lane + cutlass.Int32(64) < E:
                            v2 = bf16_u16_to_f32(logits[token, lane + cutlass.Int32(64)])
                        if lane + cutlass.Int32(96) < E:
                            v3 = bf16_u16_to_f32(logits[token, lane + cutlass.Int32(96)])
                        if cutlass.const_expr(_eight):
                            if lane + cutlass.Int32(128) < E:
                                v4 = bf16_u16_to_f32(logits[token, lane + cutlass.Int32(128)])
                            if lane + cutlass.Int32(160) < E:
                                v5 = bf16_u16_to_f32(logits[token, lane + cutlass.Int32(160)])
                            if lane + cutlass.Int32(192) < E:
                                v6 = bf16_u16_to_f32(logits[token, lane + cutlass.Int32(192)])
                            if lane + cutlass.Int32(224) < E:
                                v7 = bf16_u16_to_f32(logits[token, lane + cutlass.Int32(224)])
                    else:
                        if lane < E:
                            v0 = f16_u16_to_f32(logits[token, lane])
                        if lane + cutlass.Int32(32) < E:
                            v1 = f16_u16_to_f32(logits[token, lane + cutlass.Int32(32)])
                        if lane + cutlass.Int32(64) < E:
                            v2 = f16_u16_to_f32(logits[token, lane + cutlass.Int32(64)])
                        if lane + cutlass.Int32(96) < E:
                            v3 = f16_u16_to_f32(logits[token, lane + cutlass.Int32(96)])
                        if cutlass.const_expr(_eight):
                            if lane + cutlass.Int32(128) < E:
                                v4 = f16_u16_to_f32(logits[token, lane + cutlass.Int32(128)])
                            if lane + cutlass.Int32(160) < E:
                                v5 = f16_u16_to_f32(logits[token, lane + cutlass.Int32(160)])
                            if lane + cutlass.Int32(192) < E:
                                v6 = f16_u16_to_f32(logits[token, lane + cutlass.Int32(192)])
                            if lane + cutlass.Int32(224) < E:
                                v7 = f16_u16_to_f32(logits[token, lane + cutlass.Int32(224)])

                full_denom = cutlass.Float32(0.0)
                if renormalize == cutlass.Int32(0):
                    rmax = fmax_f32(fmax_f32(v0, v1), fmax_f32(v2, v3))
                    if cutlass.const_expr(_eight):
                        rmax = fmax_f32(rmax, fmax_f32(fmax_f32(v4, v5), fmax_f32(v6, v7)))
                    rmax = reduce_max_32lanes(rmax)
                    acc = cutlass.Float32(0.0)
                    if lane < E:
                        acc = acc + _exp_f32(v0 - rmax)
                    if lane + cutlass.Int32(32) < E:
                        acc = acc + _exp_f32(v1 - rmax)
                    if lane + cutlass.Int32(64) < E:
                        acc = acc + _exp_f32(v2 - rmax)
                    if lane + cutlass.Int32(96) < E:
                        acc = acc + _exp_f32(v3 - rmax)
                    if cutlass.const_expr(_eight):
                        if lane + cutlass.Int32(128) < E:
                            acc = acc + _exp_f32(v4 - rmax)
                        if lane + cutlass.Int32(160) < E:
                            acc = acc + _exp_f32(v5 - rmax)
                        if lane + cutlass.Int32(192) < E:
                            acc = acc + _exp_f32(v6 - rmax)
                        if lane + cutlass.Int32(224) < E:
                            acc = acc + _exp_f32(v7 - rmax)
                    full_denom = _reduce_sum_32lanes(acc)

                j = cutlass.Int32(0)
                while j < topk:
                    bv = neg_inf
                    be = cutlass.Int32(0x7FFFFFFF)
                    if v0 > bv:
                        bv = v0
                        be = lane
                    if v1 > bv:
                        bv = v1
                        be = lane + cutlass.Int32(32)
                    if v2 > bv:
                        bv = v2
                        be = lane + cutlass.Int32(64)
                    if v3 > bv:
                        bv = v3
                        be = lane + cutlass.Int32(96)
                    if cutlass.const_expr(_eight):
                        if v4 > bv:
                            bv = v4
                            be = lane + cutlass.Int32(128)
                        if v5 > bv:
                            bv = v5
                            be = lane + cutlass.Int32(160)
                        if v6 > bv:
                            bv = v6
                            be = lane + cutlass.Int32(192)
                        if v7 > bv:
                            bv = v7
                            be = lane + cutlass.Int32(224)

                    for s_off in cutlass.range_constexpr(5):
                        d = 16 >> s_off
                        ov = shfl_bfly_f32(bv, cutlass.Int32(d))
                        oe = shfl_bfly_i32(be, cutlass.Int32(d))
                        if ov > bv:
                            bv = ov
                            be = oe
                        else:
                            if ov == bv:
                                if oe < be:
                                    be = oe

                    if be == lane:
                        v0 = neg_inf
                    if be == lane + cutlass.Int32(32):
                        v1 = neg_inf
                    if be == lane + cutlass.Int32(64):
                        v2 = neg_inf
                    if be == lane + cutlass.Int32(96):
                        v3 = neg_inf
                    if cutlass.const_expr(_eight):
                        if be == lane + cutlass.Int32(128):
                            v4 = neg_inf
                        if be == lane + cutlass.Int32(160):
                            v5 = neg_inf
                        if be == lane + cutlass.Int32(192):
                            v6 = neg_inf
                        if be == lane + cutlass.Int32(224):
                            v7 = neg_inf

                    if lane == cutlass.Int32(0):
                        tw0, _, _ = cute.arch.thread_idx()
                        b_off0 = (tw0 >> cutlass.Int32(5)) << cutlass.Int32(3)
                        s_bv[b_off0 + j] = bv
                        s_be[b_off0 + j] = be
                    j = j + cutlass.Int32(1)

                if lane == cutlass.Int32(0):
                    tw1, _, _ = cute.arch.thread_idx()
                    b_off1 = (tw1 >> cutlass.Int32(5)) << cutlass.Int32(3)
                    _router_lane0_finalize(
                        s_bv, s_be, expert_map, topk_ids, topk_w,
                        token, b_off1, E, topk, renormalize, has_expert_map, full_denom,
                    )
            gdim_step, _, _ = cute.arch.grid_dim()
            token = token + (gdim_step << cutlass.Int32(2))

    return _kernel


_moe_topk_u16_reg128_k = _make_topk_reg_sm90(4, False)
_moe_topk_f32_reg128_k = _make_topk_reg_sm90(4, True)
_moe_topk_u16_reg256_k = _make_topk_reg_sm90(8, False)
_moe_topk_f32_reg256_k = _make_topk_reg_sm90(8, True)


@cute.jit
def moe_topk_from_logits_u16_reg128_sm90(
    logits_u16: cute.Tensor, n_valid: cute.Tensor, expert_map: cute.Tensor,
    topk_ids: cute.Tensor, topk_w: cute.Tensor, shared_gate: cute.Tensor,
    M: cutlass.Int32, E: cutlass.Int32, topk: cutlass.Int32, renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32, has_n_valid: cutlass.Int32, has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32, stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_u16_reg128_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_u16_reg128_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_from_logits_f32_reg128_sm90(
    logits_f32: cute.Tensor, n_valid: cute.Tensor, expert_map: cute.Tensor,
    topk_ids: cute.Tensor, topk_w: cute.Tensor, shared_gate: cute.Tensor,
    M: cutlass.Int32, E: cutlass.Int32, topk: cutlass.Int32, renormalize: cutlass.Int32,
    has_n_valid: cutlass.Int32, has_expert_map: cutlass.Int32, has_shared_gate: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32, stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_f32_reg128_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, cutlass.Int32(0), has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_f32_reg128_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, cutlass.Int32(0), has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_from_logits_u16_reg256_sm90(
    logits_u16: cute.Tensor, n_valid: cute.Tensor, expert_map: cute.Tensor,
    topk_ids: cute.Tensor, topk_w: cute.Tensor, shared_gate: cute.Tensor,
    M: cutlass.Int32, E: cutlass.Int32, topk: cutlass.Int32, renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32, has_n_valid: cutlass.Int32, has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32, stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_u16_reg256_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_u16_reg256_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_from_logits_f32_reg256_sm90(
    logits_f32: cute.Tensor, n_valid: cute.Tensor, expert_map: cute.Tensor,
    topk_ids: cute.Tensor, topk_w: cute.Tensor, shared_gate: cute.Tensor,
    M: cutlass.Int32, E: cutlass.Int32, topk: cutlass.Int32, renormalize: cutlass.Int32,
    has_n_valid: cutlass.Int32, has_expert_map: cutlass.Int32, has_shared_gate: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32, stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_f32_reg256_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, cutlass.Int32(0), has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_f32_reg256_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            M, E, topk, renormalize, cutlass.Int32(0), has_n_valid, has_expert_map, has_shared_gate, pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTER_THREADS, 1, 1], stream=stream, use_pdl=False)


# =============================================================================
