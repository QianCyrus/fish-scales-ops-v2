"""NVIDIA H200 (sm_90a) CuTe-DSL MoE glue kernels (Stage H1).

Completely isolated under `kernels/sm90/` with zero imports from `kernels/sm120/`
or `kernels/common/`. Compiled offline via `build/aot_build.py --arch sm_90a`
with `--enable-tvm-ffi` and `use_tvm_ffi_env_stream=True`.

Kernels:
  1. moe_topk_from_logits_{u16,f32}_sm90  (bf16/fp16/fp32, E<=1024, topk<=8,
     renormalize, shared_gate, padded sentinel, expert_map; KDA INT_MAX sentinel fix)
  2. moe_build_routing_sm90               (single-CTA masked routing builder)
  3. moe_build_routing_multi_sm90         (multi-CTA masked routing builder; KDA GPU fence fix)
  4. moe_build_sorted_sm90                (single-CTA sorted routing builder, R<=2048)
  5. moe_build_sorted_private_sm90        (per-warp privatized SMEM sorted builder, R>2048)
  6. moe_combine_sm90                     (128-bit LDG/STG, two-phase topk<=8 prefetch + PDL)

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
    f32x2_to_bf16x2,
    fast_divmod_u32,
    fma_rn_f32,
    fmax_f32,
    ldg128_nc_v4_u32,
    mul_rn_f32,
    pdl_epilogue,
    pdl_launch_dependents_fence,
    pdl_prologue,
    pdl_wait_fence,
    reduce_max_32lanes,
    shfl_bfly_f32,
    shfl_bfly_i32,
    shfl_idx_i32,
    shfl_up_i32,
    stg128_v4_u32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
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
# 2. moe_build_routing & moe_build_routing_multi (masked layout)
# =============================================================================

_ROUTING_THREADS = 512
_ROUTING_MULTI_THREADS = 256


@cute.kernel
def _moe_build_routing_sm90_kernel(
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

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
        valid = cutlass.Int32(1) if (eid >= cutlass.Int32(0) and eid < num_groups) else cutlass.Int32(0)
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
                problem_shapes,
                g2,
                num_groups,
                rows_clamped,
                num_ps,
                ps_n0,
                ps_k0,
                ps_n1,
                ps_k1,
                ps_n2,
                ps_k2,
                ps_n3,
                ps_k3,
            )
        g2 = g2 + cutlass.Int32(_ROUTING_THREADS)

    if has_slots != cutlass.Int32(0):
        _emit_slot_list_warp0(slot_to_expert, s_cnt, num_groups, tidx)


@cute.jit
def moe_build_routing_sm90(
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
        _moe_build_routing_sm90_kernel(
            topk_ids,
            masked_m,
            row_map,
            slot_of_flat,
            slot_to_expert,
            problem_shapes,
            topk_w,
            weight_of_slot,
            num_pairs,
            topk,
            num_groups,
            m_cap,
            has_slots,
            has_weights,
            num_ps,
            ps_n0,
            ps_k0,
            ps_n1,
            ps_k1,
            ps_n2,
            ps_k2,
            ps_n3,
            ps_k3,
            pdl,
        ).launch(grid=[1, 1, 1], block=[_ROUTING_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_build_routing_sm90_kernel(
            topk_ids,
            masked_m,
            row_map,
            slot_of_flat,
            slot_to_expert,
            problem_shapes,
            topk_w,
            weight_of_slot,
            num_pairs,
            topk,
            num_groups,
            m_cap,
            has_slots,
            has_weights,
            num_ps,
            ps_n0,
            ps_k0,
            ps_n1,
            ps_k1,
            ps_n2,
            ps_k2,
            ps_n3,
            ps_k3,
            pdl,
        ).launch(grid=[1, 1, 1], block=[_ROUTING_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.kernel
def _moe_build_routing_multi_sm90_kernel(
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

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
        if eid >= cutlass.Int32(0) and eid < num_groups:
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
        valid = cutlass.Int32(1) if (eid >= cutlass.Int32(0) and eid < num_groups) else cutlass.Int32(0)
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
        s_last[0] = cutlass.Int32(1) if arrived == gdim - cutlass.Int32(1) else cutlass.Int32(0)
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
                    problem_shapes,
                    g3,
                    num_groups,
                    rows_clamped,
                    num_ps,
                    ps_n0,
                    ps_k0,
                    ps_n1,
                    ps_k1,
                    ps_n2,
                    ps_k2,
                    ps_n3,
                    ps_k3,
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
def moe_build_routing_multi_sm90(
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
        _moe_build_routing_multi_sm90_kernel(
            topk_ids,
            masked_m,
            row_map,
            slot_of_flat,
            g_scratch,
            slot_to_expert,
            problem_shapes,
            topk_w,
            weight_of_slot,
            num_pairs,
            topk,
            num_groups,
            m_cap,
            has_slots,
            has_weights,
            num_ps,
            ps_n0,
            ps_k0,
            ps_n1,
            ps_k1,
            ps_n2,
            ps_k2,
            ps_n3,
            ps_k3,
            pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTING_MULTI_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_build_routing_multi_sm90_kernel(
            topk_ids,
            masked_m,
            row_map,
            slot_of_flat,
            g_scratch,
            slot_to_expert,
            problem_shapes,
            topk_w,
            weight_of_slot,
            num_pairs,
            topk,
            num_groups,
            m_cap,
            has_slots,
            has_weights,
            num_ps,
            ps_n0,
            ps_k0,
            ps_n1,
            ps_k1,
            ps_n2,
            ps_k2,
            ps_n3,
            ps_k3,
            pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_ROUTING_MULTI_THREADS, 1, 1], stream=stream, use_pdl=False)


# =============================================================================
# 3. moe_build_sorted (contiguous sorted routing — small shared + prefill private)
#    Exact 0.3.0 semantics: labels block-START rows only, masks ids outside [0, E).
# =============================================================================

@cute.kernel
def _moe_build_sorted_sm90_kernel(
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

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
        if eid >= cutlass.Int32(0) and eid < num_groups:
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
            c = s_cnt[e] if e < num_groups else cutlass.Int32(0)
            padded = ((c + bm_mask) & (~bm_mask)) if c > cutlass.Int32(0) else cutlass.Int32(0)
            incl = _warp_inclusive_scan_i32(padded, lane)
            if e < num_groups:
                s_off[e] = incl - padded + base
                s_fill[e] = cutlass.Int32(0)
            base = base + shfl_idx_i32(incl, cutlass.Int32(31))
            chunk = chunk + cutlass.Int32(32)
        if lane == cutlass.Int32(0):
            s_p_actual[0] = base
            num_padded_dev[0] = base
    cute.arch.barrier()

    p_actual = s_p_actual[0]
    num_blocks = p_max // block_m
    b = tidx
    while b < num_blocks:
        r0 = b * block_m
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
        sorted_expert_ids[r0] = eid_out
        b = b + cutlass.Int32(_ROUTING_THREADS)

    i2 = tidx
    while i2 < num_pairs:
        eid = topk_ids[i2]
        if eid >= cutlass.Int32(0) and eid < num_groups:
            r = cute.arch.atomic_add(s_fill.iterator + eid, cutlass.Int32(1))
            flat_to_sorted[i2] = s_off[eid] + r
        else:
            flat_to_sorted[i2] = cutlass.Int32(-1)
        i2 = i2 + cutlass.Int32(_ROUTING_THREADS)


@cute.jit
def moe_build_sorted_sm90(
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
        _moe_build_sorted_sm90_kernel(
            topk_ids, sorted_expert_ids, flat_to_sorted, num_padded_dev, num_pairs, num_groups, block_m, p_max, pdl
        ).launch(grid=[1, 1, 1], block=[_ROUTING_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_build_sorted_sm90_kernel(
            topk_ids, sorted_expert_ids, flat_to_sorted, num_padded_dev, num_pairs, num_groups, block_m, p_max, pdl
        ).launch(grid=[1, 1, 1], block=[_ROUTING_THREADS, 1, 1], stream=stream, use_pdl=False)


# Prefill privatized-histogram sorted builder (R > 2048): eliminates warp-to-warp
# shared-memory atomic contention on large prefill batches (up to R=65536+, E<=1024).
# Uses 1024 threads (32 warps) and 4-step register batching (ev0..ev3 kept live across
# Phase 1 -> Phase 4b). Static SMEM = 11520 int32s (45 KiB < 48 KiB default limit).
_SORTED_PRIV_THREADS = 1024  # 32 warps
_SORTED_PRIV_SMEM_I32 = 11520


@cute.kernel
def _moe_build_sorted_private_sm90_kernel(
    topk_ids: cute.Tensor,
    sorted_expert_ids: cute.Tensor,
    flat_to_sorted: cute.Tensor,
    num_padded_dev: cute.Tensor,
    num_pairs: cutlass.Int32,
    num_groups: cutlass.Int32,
    block_m: cutlass.Int32,
    num_blocks: cutlass.Int32,
    num_pair_warps: cutlass.Int32,
    chunk: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    pdl_prologue(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_SORTED_PRIV_SMEM_I32,)), byte_alignment=16)
    s_p_actual = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=16)

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    row_len = num_groups + cutlass.Int32(1)
    hist_total = num_pair_warps * row_len
    off_base = hist_total

    # Phase 0: zero per-warp histograms
    idx = tidx
    while idx < hist_total:
        s_buf[idx] = cutlass.Int32(0)
        idx = idx + cutlass.Int32(_SORTED_PRIV_THREADS)
    cute.arch.barrier()

    # Phase 1: per-warp histogram with 4-step batching (first 4 steps cached in regs for Phase 4b)
    i_begin = warp * chunk
    i_end = i_begin
    if warp < num_pair_warps:
        cand_end = i_begin + chunk
        i_end = num_pairs if cand_end > num_pairs else cand_end
    h_base = warp * row_len

    ev0 = cutlass.Int32(-1)
    ev1 = cutlass.Int32(-1)
    ev2 = cutlass.Int32(-1)
    ev3 = cutlass.Int32(-1)
    p0 = i_begin + lane
    p1 = p0 + cutlass.Int32(32)
    p2 = p0 + cutlass.Int32(64)
    p3 = p0 + cutlass.Int32(96)
    if p0 < i_end:
        t0 = topk_ids[p0]
        ev0 = t0 if (t0 >= cutlass.Int32(0) and t0 < num_groups) else num_groups
    if p1 < i_end:
        t1 = topk_ids[p1]
        ev1 = t1 if (t1 >= cutlass.Int32(0) and t1 < num_groups) else num_groups
    if p2 < i_end:
        t2 = topk_ids[p2]
        ev2 = t2 if (t2 >= cutlass.Int32(0) and t2 < num_groups) else num_groups
    if p3 < i_end:
        t3 = topk_ids[p3]
        ev3 = t3 if (t3 >= cutlass.Int32(0) and t3 < num_groups) else num_groups
    if ev0 >= cutlass.Int32(0):
        cute.arch.atomic_add(s_buf.iterator + h_base + ev0, cutlass.Int32(1))
    if ev1 >= cutlass.Int32(0):
        cute.arch.atomic_add(s_buf.iterator + h_base + ev1, cutlass.Int32(1))
    if ev2 >= cutlass.Int32(0):
        cute.arch.atomic_add(s_buf.iterator + h_base + ev2, cutlass.Int32(1))
    if ev3 >= cutlass.Int32(0):
        cute.arch.atomic_add(s_buf.iterator + h_base + ev3, cutlass.Int32(1))

    base_i = i_begin + cutlass.Int32(128)
    while base_i < i_end:
        q0 = base_i + lane
        q1 = q0 + cutlass.Int32(32)
        q2 = q0 + cutlass.Int32(64)
        q3 = q0 + cutlass.Int32(96)
        b0 = cutlass.Int32(-1)
        b1 = cutlass.Int32(-1)
        b2 = cutlass.Int32(-1)
        b3 = cutlass.Int32(-1)
        if q0 < i_end:
            u0 = topk_ids[q0]
            b0 = u0 if (u0 >= cutlass.Int32(0) and u0 < num_groups) else num_groups
        if q1 < i_end:
            u1 = topk_ids[q1]
            b1 = u1 if (u1 >= cutlass.Int32(0) and u1 < num_groups) else num_groups
        if q2 < i_end:
            u2 = topk_ids[q2]
            b2 = u2 if (u2 >= cutlass.Int32(0) and u2 < num_groups) else num_groups
        if q3 < i_end:
            u3 = topk_ids[q3]
            b3 = u3 if (u3 >= cutlass.Int32(0) and u3 < num_groups) else num_groups
        if b0 >= cutlass.Int32(0):
            cute.arch.atomic_add(s_buf.iterator + h_base + b0, cutlass.Int32(1))
        if b1 >= cutlass.Int32(0):
            cute.arch.atomic_add(s_buf.iterator + h_base + b1, cutlass.Int32(1))
        if b2 >= cutlass.Int32(0):
            cute.arch.atomic_add(s_buf.iterator + h_base + b2, cutlass.Int32(1))
        if b3 >= cutlass.Int32(0):
            cute.arch.atomic_add(s_buf.iterator + h_base + b3, cutlass.Int32(1))
        base_i = base_i + cutlass.Int32(128)
    cute.arch.barrier()

    # Phase 2: per-expert exclusive prefix across pair warps' rows (in place) + total
    e = tidx
    while e < num_groups:
        running = cutlass.Int32(0)
        w = cutlass.Int32(0)
        while w < num_pair_warps:
            pos = w * row_len + e
            c = s_buf[pos]
            s_buf[pos] = running
            running = running + c
            w = w + cutlass.Int32(1)
        s_buf[off_base + e] = running
        e = e + cutlass.Int32(_SORTED_PRIV_THREADS)
    cute.arch.barrier()

    # Phase 3: warp-0 exclusive prefix of padded counts over experts
    bm_mask = block_m - cutlass.Int32(1)
    if warp == cutlass.Int32(0):
        base = cutlass.Int32(0)
        chunk0 = cutlass.Int32(0)
        while chunk0 < num_groups:
            eg = chunk0 + lane
            c = s_buf[off_base + eg] if eg < num_groups else cutlass.Int32(0)
            padded = ((c + bm_mask) & (~bm_mask)) if c > cutlass.Int32(0) else cutlass.Int32(0)
            incl = _warp_inclusive_scan_i32(padded, lane)
            if eg < num_groups:
                s_buf[off_base + eg] = incl - padded + base
            base = base + shfl_idx_i32(incl, cutlass.Int32(31))
            chunk0 = chunk0 + cutlass.Int32(32)
        if lane == cutlass.Int32(0):
            s_p_actual[0] = base
            num_padded_dev[0] = base
    cute.arch.barrier()

    # Phase 4a: label block-START rows only via binary search
    p_actual = s_p_actual[0]
    b = tidx
    while b < num_blocks:
        r0 = b * block_m
        eid_out = cutlass.Int32(-1)
        if r0 < p_actual:
            lo = cutlass.Int32(0)
            hi = num_groups - cutlass.Int32(1)
            while lo < hi:
                mid = (lo + hi + cutlass.Int32(1)) >> cutlass.Int32(1)
                if s_buf[off_base + mid] <= r0:
                    lo = mid
                else:
                    hi = mid - cutlass.Int32(1)
            eid_out = lo
        sorted_expert_ids[r0] = eid_out
        b = b + cutlass.Int32(_SORTED_PRIV_THREADS)

    # Phase 4b: scatter first 4 steps from cached registers ev0..ev3 (zero re-load!)
    if ev0 >= cutlass.Int32(0):
        if ev0 < num_groups:
            flat_to_sorted[p0] = s_buf[off_base + ev0] + cute.arch.atomic_add(s_buf.iterator + h_base + ev0, cutlass.Int32(1))
        else:
            flat_to_sorted[p0] = cutlass.Int32(-1)
    if ev1 >= cutlass.Int32(0):
        if ev1 < num_groups:
            flat_to_sorted[p1] = s_buf[off_base + ev1] + cute.arch.atomic_add(s_buf.iterator + h_base + ev1, cutlass.Int32(1))
        else:
            flat_to_sorted[p1] = cutlass.Int32(-1)
    if ev2 >= cutlass.Int32(0):
        if ev2 < num_groups:
            flat_to_sorted[p2] = s_buf[off_base + ev2] + cute.arch.atomic_add(s_buf.iterator + h_base + ev2, cutlass.Int32(1))
        else:
            flat_to_sorted[p2] = cutlass.Int32(-1)
    if ev3 >= cutlass.Int32(0):
        if ev3 < num_groups:
            flat_to_sorted[p3] = s_buf[off_base + ev3] + cute.arch.atomic_add(s_buf.iterator + h_base + ev3, cutlass.Int32(1))
        else:
            flat_to_sorted[p3] = cutlass.Int32(-1)

    base_i2 = i_begin + cutlass.Int32(128)
    while base_i2 < i_end:
        q0 = base_i2 + lane
        q1 = q0 + cutlass.Int32(32)
        q2 = q0 + cutlass.Int32(64)
        q3 = q0 + cutlass.Int32(96)
        b0 = cutlass.Int32(-1)
        b1 = cutlass.Int32(-1)
        b2 = cutlass.Int32(-1)
        b3 = cutlass.Int32(-1)
        if q0 < i_end:
            u0 = topk_ids[q0]
            b0 = u0 if (u0 >= cutlass.Int32(0) and u0 < num_groups) else num_groups
        if q1 < i_end:
            u1 = topk_ids[q1]
            b1 = u1 if (u1 >= cutlass.Int32(0) and u1 < num_groups) else num_groups
        if q2 < i_end:
            u2 = topk_ids[q2]
            b2 = u2 if (u2 >= cutlass.Int32(0) and u2 < num_groups) else num_groups
        if q3 < i_end:
            u3 = topk_ids[q3]
            b3 = u3 if (u3 >= cutlass.Int32(0) and u3 < num_groups) else num_groups
        if b0 >= cutlass.Int32(0):
            if b0 < num_groups:
                flat_to_sorted[q0] = s_buf[off_base + b0] + cute.arch.atomic_add(s_buf.iterator + h_base + b0, cutlass.Int32(1))
            else:
                flat_to_sorted[q0] = cutlass.Int32(-1)
        if b1 >= cutlass.Int32(0):
            if b1 < num_groups:
                flat_to_sorted[q1] = s_buf[off_base + b1] + cute.arch.atomic_add(s_buf.iterator + h_base + b1, cutlass.Int32(1))
            else:
                flat_to_sorted[q1] = cutlass.Int32(-1)
        if b2 >= cutlass.Int32(0):
            if b2 < num_groups:
                flat_to_sorted[q2] = s_buf[off_base + b2] + cute.arch.atomic_add(s_buf.iterator + h_base + b2, cutlass.Int32(1))
            else:
                flat_to_sorted[q2] = cutlass.Int32(-1)
        if b3 >= cutlass.Int32(0):
            if b3 < num_groups:
                flat_to_sorted[q3] = s_buf[off_base + b3] + cute.arch.atomic_add(s_buf.iterator + h_base + b3, cutlass.Int32(1))
            else:
                flat_to_sorted[q3] = cutlass.Int32(-1)
        base_i2 = base_i2 + cutlass.Int32(128)
    pdl_epilogue(pdl, tidx)


@cute.jit
def moe_build_sorted_private_sm90(
    topk_ids: cute.Tensor,
    sorted_expert_ids: cute.Tensor,
    flat_to_sorted: cute.Tensor,
    num_padded_dev: cute.Tensor,
    num_pairs: cutlass.Int32,
    num_groups: cutlass.Int32,
    block_m: cutlass.Int32,
    num_blocks: cutlass.Int32,
    num_pair_warps: cutlass.Int32,
    chunk: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_build_sorted_private_sm90_kernel(
            topk_ids,
            sorted_expert_ids,
            flat_to_sorted,
            num_padded_dev,
            num_pairs,
            num_groups,
            block_m,
            num_blocks,
            num_pair_warps,
            chunk,
            pdl,
        ).launch(grid=[1, 1, 1], block=[_SORTED_PRIV_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_build_sorted_private_sm90_kernel(
            topk_ids,
            sorted_expert_ids,
            flat_to_sorted,
            num_padded_dev,
            num_pairs,
            num_groups,
            block_m,
            num_blocks,
            num_pair_warps,
            chunk,
            pdl,
        ).launch(grid=[1, 1, 1], block=[_SORTED_PRIV_THREADS, 1, 1], stream=stream, use_pdl=False)


# =============================================================================
# 4. moe_combine (weighted sum + optional bias/bias_scale, 128-bit LDG/STG, PDL)
#    128-thread CTA (matching 0.3.0), fast-divmod (with 64-bit fallback >= 2^31),
#    strictly post-PDL routing + dn reads, two 4-wide LDG.128 bursts.
# =============================================================================

_COMBINE_THREADS = 128


@cute.jit
def _combine_accum_v4(
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    a2: cutlass.Float32,
    a3: cutlass.Float32,
    a4: cutlass.Float32,
    a5: cutlass.Float32,
    a6: cutlass.Float32,
    a7: cutlass.Float32,
    w: cutlass.Float32,
    u0: cutlass.Uint32,
    u1: cutlass.Uint32,
    u2: cutlass.Uint32,
    u3: cutlass.Uint32,
):
    f0, f1 = unpack_bf16x2_to_f32_pair(u0)
    f2, f3 = unpack_bf16x2_to_f32_pair(u1)
    f4, f5 = unpack_bf16x2_to_f32_pair(u2)
    f6, f7 = unpack_bf16x2_to_f32_pair(u3)
    return (
        fma_rn_f32(w, f0, a0),
        fma_rn_f32(w, f1, a1),
        fma_rn_f32(w, f2, a2),
        fma_rn_f32(w, f3, a3),
        fma_rn_f32(w, f4, a4),
        fma_rn_f32(w, f5, a5),
        fma_rn_f32(w, f6, a6),
        fma_rn_f32(w, f7, a7),
    )


@cute.kernel
def _moe_combine_sm90_kernel(
    dn_u32: cute.Tensor,        # [rows * H // 2] uint32 (16B aligned)
    slot_of_flat: cute.Tensor,  # [M * topk] int32
    topk_w: cute.Tensor,        # [M * topk] float32
    out_u32: cute.Tensor,       # [M * H // 2] uint32 (16B aligned)
    bias_u32: cute.Tensor,      # [M * H // 2] uint32 (16B aligned, dummy when has_bias=0)
    bias_scale: cute.Tensor,    # [M] float32 (dummy when has_bias_scale=0)
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    hv_mul: cutlass.Int32,
    hv_slo: cutlass.Int32,
    hv_shi: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    # Order every routing & dn read strictly behind preceding stream kernels.
    # Fire early PREEXIT only for M <= 512 (latency-bound); at M > 512 combine saturates HBM
    # for 10-75 us so firing early causes SM/L2/HBM contention with downstream GEMMs / next layer.
    pdl_prologue(pdl, tidx, cutlass.Int32(0))
    if pdl != cutlass.Int32(0) and tidx == cutlass.Int32(0) and M <= cutlass.Int32(512):
        cute.arch.griddepcontrol_launch_dependents()

    num_hvec = H >> cutlass.Int32(3)  # 8 bf16 = 4 uint32 = 16 bytes
    num_hvec_i64 = cutlass.Int64(num_hvec)
    h_u32 = cutlass.Int64(H >> cutlass.Int32(1))
    total = cutlass.Int64(M) * num_hvec_i64
    stride = cutlass.Int64(gdim) * cutlass.Int64(_COMBINE_THREADS)
    idx = cutlass.Int64(bidx) * cutlass.Int64(_COMBINE_THREADS) + cutlass.Int64(tidx)
    fast = topk <= cutlass.Int32(8)
    use_u32_div = total <= cutlass.Int64(0x7FFFFFFF)

    while idx < total:
        t = cutlass.Int32(0)
        hv = cutlass.Int32(0)
        if use_u32_div:
            t, hv = fast_divmod_u32(cutlass.Int32(idx), num_hvec, hv_mul, hv_slo, hv_shi)
        else:
            t64 = idx // num_hvec_i64
            t = cutlass.Int32(t64)
            hv = cutlass.Int32(idx - t64 * num_hvec_i64)
        col_u32 = cutlass.Int64(hv) << cutlass.Int64(2)

        a0 = cutlass.Float32(0.0)
        a1 = cutlass.Float32(0.0)
        a2 = cutlass.Float32(0.0)
        a3 = cutlass.Float32(0.0)
        a4 = cutlass.Float32(0.0)
        a5 = cutlass.Float32(0.0)
        a6 = cutlass.Float32(0.0)
        a7 = cutlass.Float32(0.0)

        if fast:
            pb = cutlass.Int64(t) * cutlass.Int64(topk)
            s0 = slot_of_flat[pb + cutlass.Int64(0)] if cutlass.Int32(0) < topk else cutlass.Int32(-1)
            w0 = topk_w[pb + cutlass.Int64(0)] if cutlass.Int32(0) < topk else cutlass.Float32(0.0)
            s1 = slot_of_flat[pb + cutlass.Int64(1)] if cutlass.Int32(1) < topk else cutlass.Int32(-1)
            w1 = topk_w[pb + cutlass.Int64(1)] if cutlass.Int32(1) < topk else cutlass.Float32(0.0)
            s2 = slot_of_flat[pb + cutlass.Int64(2)] if cutlass.Int32(2) < topk else cutlass.Int32(-1)
            w2 = topk_w[pb + cutlass.Int64(2)] if cutlass.Int32(2) < topk else cutlass.Float32(0.0)
            s3 = slot_of_flat[pb + cutlass.Int64(3)] if cutlass.Int32(3) < topk else cutlass.Int32(-1)
            w3 = topk_w[pb + cutlass.Int64(3)] if cutlass.Int32(3) < topk else cutlass.Float32(0.0)
            s4 = slot_of_flat[pb + cutlass.Int64(4)] if cutlass.Int32(4) < topk else cutlass.Int32(-1)
            w4 = topk_w[pb + cutlass.Int64(4)] if cutlass.Int32(4) < topk else cutlass.Float32(0.0)
            s5 = slot_of_flat[pb + cutlass.Int64(5)] if cutlass.Int32(5) < topk else cutlass.Int32(-1)
            w5 = topk_w[pb + cutlass.Int64(5)] if cutlass.Int32(5) < topk else cutlass.Float32(0.0)
            s6 = slot_of_flat[pb + cutlass.Int64(6)] if cutlass.Int32(6) < topk else cutlass.Int32(-1)
            w6 = topk_w[pb + cutlass.Int64(6)] if cutlass.Int32(6) < topk else cutlass.Float32(0.0)
            s7 = slot_of_flat[pb + cutlass.Int64(7)] if cutlass.Int32(7) < topk else cutlass.Int32(-1)
            w7 = topk_w[pb + cutlass.Int64(7)] if cutlass.Int32(7) < topk else cutlass.Float32(0.0)

            # Burst 1: slots 0..3 overlapped LDG.128 -> FMA reduction (keeps regs <= 64 -> 8 CTAs/SM)
            r00 = cutlass.Uint32(0)
            r01 = cutlass.Uint32(0)
            r02 = cutlass.Uint32(0)
            r03 = cutlass.Uint32(0)
            r10 = cutlass.Uint32(0)
            r11 = cutlass.Uint32(0)
            r12 = cutlass.Uint32(0)
            r13 = cutlass.Uint32(0)
            r20 = cutlass.Uint32(0)
            r21 = cutlass.Uint32(0)
            r22 = cutlass.Uint32(0)
            r23 = cutlass.Uint32(0)
            r30 = cutlass.Uint32(0)
            r31 = cutlass.Uint32(0)
            r32 = cutlass.Uint32(0)
            r33 = cutlass.Uint32(0)

            if s0 >= cutlass.Int32(0):
                r00, r01, r02, r03 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s0) * h_u32 + col_u32)
            if s1 >= cutlass.Int32(0):
                r10, r11, r12, r13 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s1) * h_u32 + col_u32)
            if s2 >= cutlass.Int32(0):
                r20, r21, r22, r23 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s2) * h_u32 + col_u32)
            if s3 >= cutlass.Int32(0):
                r30, r31, r32, r33 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s3) * h_u32 + col_u32)

            if s0 >= cutlass.Int32(0):
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w0, r00, r01, r02, r03)
            if s1 >= cutlass.Int32(0):
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w1, r10, r11, r12, r13)
            if s2 >= cutlass.Int32(0):
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w2, r20, r21, r22, r23)
            if s3 >= cutlass.Int32(0):
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w3, r30, r31, r32, r33)

            # Burst 2: slots 4..7 overlapped LDG.128 -> FMA reduction (only when topk > 4)
            if topk > cutlass.Int32(4):
                if s4 >= cutlass.Int32(0):
                    r00, r01, r02, r03 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s4) * h_u32 + col_u32)
                if s5 >= cutlass.Int32(0):
                    r10, r11, r12, r13 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s5) * h_u32 + col_u32)
                if s6 >= cutlass.Int32(0):
                    r20, r21, r22, r23 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s6) * h_u32 + col_u32)
                if s7 >= cutlass.Int32(0):
                    r30, r31, r32, r33 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s7) * h_u32 + col_u32)

                if s4 >= cutlass.Int32(0):
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w4, r00, r01, r02, r03)
                if s5 >= cutlass.Int32(0):
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w5, r10, r11, r12, r13)
                if s6 >= cutlass.Int32(0):
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w6, r20, r21, r22, r23)
                if s7 >= cutlass.Int32(0):
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w7, r30, r31, r32, r33)
        else:
            pair_base = cutlass.Int64(t) * cutlass.Int64(topk)
            j = cutlass.Int32(0)
            while j < topk:
                slot = slot_of_flat[pair_base + cutlass.Int64(j)]
                if slot >= cutlass.Int32(0):
                    w = topk_w[pair_base + cutlass.Int64(j)]
                    u0, u1, u2, u3 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(slot) * h_u32 + col_u32)
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w, u0, u1, u2, u3)
                j = j + cutlass.Int32(1)

        if has_bias != cutlass.Int32(0):
            bs = bias_scale[t] if has_bias_scale != cutlass.Int32(0) else cutlass.Float32(1.0)
            bu0, bu1, bu2, bu3 = ldg128_nc_v4_u32(bias_u32.iterator + cutlass.Int64(t) * h_u32 + col_u32)
            a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, bs, bu0, bu1, bu2, bu3)

        p0 = f32x2_to_bf16x2(a0, a1)
        p1 = f32x2_to_bf16x2(a2, a3)
        p2 = f32x2_to_bf16x2(a4, a5)
        p3 = f32x2_to_bf16x2(a6, a7)
        stg128_v4_u32(out_u32.iterator + cutlass.Int64(t) * h_u32 + col_u32, p0, p1, p2, p3)
        idx = idx + stride


@cute.jit
def moe_combine_sm90(
    dn_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_u32: cute.Tensor,
    bias_u32: cute.Tensor,
    bias_scale: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    hv_mul: cutlass.Int32,
    hv_slo: cutlass.Int32,
    hv_shi: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_combine_sm90_kernel(
            dn_u32,
            slot_of_flat,
            topk_w,
            out_u32,
            bias_u32,
            bias_scale,
            M,
            topk,
            H,
            hv_mul,
            hv_slo,
            hv_shi,
            has_bias,
            has_bias_scale,
            pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_COMBINE_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_combine_sm90_kernel(
            dn_u32,
            slot_of_flat,
            topk_w,
            out_u32,
            bias_u32,
            bias_scale,
            M,
            topk,
            H,
            hv_mul,
            hv_slo,
            hv_shi,
            has_bias,
            has_bias_scale,
            pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_COMBINE_THREADS, 1, 1], stream=stream, use_pdl=False)
