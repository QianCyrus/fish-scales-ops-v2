"""Hopper (sm_90a) MoE masked & contiguous-sorted routing table builders.

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.sm90.common import pdl_epilogue, pdl_prologue, shfl_idx_i32
from .moe_topk import (
    _MAX_GROUPS,
    _emit_problem_shapes,
    _emit_slot_list_warp0,
    _warp_inclusive_scan_i32,
)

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
