"""SM100 MoE router top-k from logits (SMEM & warp-register fast paths)."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.common.quant_math import (
    div_rn_f32,
    fmax_f32,
    mul_rn_f32,
    reduce_max_32lanes,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import pdl_prologue_gated
from kernels.sm100.quant import _ldg_v2_u32_addr, _ldg_v4_u32_addr
from kernels.sm120.moe_glue import (
    _MAX_GROUPS,
    _ROUTER_THREADS,
    _ROUTER_WARPS,
    _exp_f32,
    _f16_u16_to_f32,
    _reduce_sum_32lanes,
    _shfl_bfly_i32,
    _shfl_idx_f32,
    shfl_bfly_f32,
)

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
