"""SM120 single-CTA and multi-CTA masked MoE routing builders."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.common.sync import pdl_prologue_gated
from .moe_glue_topk import (
    _MAX_GROUPS,
    _emit_problem_shapes,
    _emit_slot_list_warp0,
)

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
