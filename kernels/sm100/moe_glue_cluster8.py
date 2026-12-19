"""SM100 8-CTA DSMEM cluster compact MoE routing builder."""
from typing import Optional
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from kernels.common.sync import pdl_prologue_gated
from kernels.sm120.moe_glue import (
    _COMPACT_CTA_THREADS,
    _MAX_GROUPS,
    _block_excl_scan_1024,
    _emit_problem_shapes,
    _emit_ptr_arrays_set,
)
from .moe_glue_compact import _fill_neg1_i32_vec_glue

# 3. 8-CTA DSMEM Cluster Compact Routing Builder
# =============================================================================

@dsl_user_op
def _ld_shared_cluster_i32(
    smem_ptr: cute.Pointer,
    peer_rank: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int32:
    """Read an int32 from a peer CTA's shared memory in the same SM100 cluster (DSMEM)."""
    smem_u32 = smem_ptr.toint(loc=loc, ip=ip).ir_value()
    res = llvm.inline_asm(
        T.i32(),
        [smem_u32, cutlass.Int32(peer_rank).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 raddr;\n"
        "  mapa.shared::cluster.u32 raddr, $1, $2;\n"
        "  ld.shared::cluster.u32 $0, [raddr];\n"
        "}",
        "=r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.kernel
def _moe_routing_compact_cluster8_sm100_kernel(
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
    num_se: cutlass.Int32,
    num_tokens: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    pdl: cutlass.Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    """8-CTA DSMEM cluster compact routing builder (zero extra global memory, exact SM100 contract)."""
    tidx, _, _ = cute.arch.thread_idx()
    rank, _, _ = cute.arch.block_idx()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_wsum_b = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_a = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_t = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)

    active_pairs = num_pairs
    n_se = cutlass.Int32(0)
    if cutlass.const_expr(enable_se):
        n_live_tok = num_tokens
        if has_n_valid != cutlass.Int32(0):
            nv = n_valid_ptr[0]
            if nv < cutlass.Int32(0):
                nv = cutlass.Int32(0)
            if nv < n_live_tok:
                n_live_tok = nv
            ap = n_live_tok * topk
            if ap < active_pairs:
                active_pairs = ap
        if num_se > cutlass.Int32(0):
            n_se = n_live_tok

    chunk = (active_pairs + cutlass.Int32(7)) >> cutlass.Int32(3)
    start = rank * chunk
    end = start + chunk
    if end > active_pairs:
        end = active_pairs

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)

    ev0 = cutlass.Int32(-1)
    ev1 = cutlass.Int32(-1)
    ev2 = cutlass.Int32(-1)
    ev3 = cutlass.Int32(-1)
    i0 = start + tidx
    i1 = i0 + cutlass.Int32(_COMPACT_CTA_THREADS)
    i2 = i1 + cutlass.Int32(_COMPACT_CTA_THREADS)
    i3 = i2 + cutlass.Int32(_COMPACT_CTA_THREADS)
    if i0 < end:
        e = topk_ids[i0]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev0 = e
    if i1 < end:
        e = topk_ids[i1]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev1 = e
    if i2 < end:
        e = topk_ids[i2]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev2 = e
    if i3 < end:
        e = topk_ids[i3]
        if e >= cutlass.Int32(0) and e < num_groups:
            ev3 = e
    cute.arch.barrier()

    rk0 = cutlass.Int32(0)
    rk1 = cutlass.Int32(0)
    rk2 = cutlass.Int32(0)
    rk3 = cutlass.Int32(0)
    if ev0 >= cutlass.Int32(0):
        rk0 = cute.arch.atomic_add(s_cnt.iterator + ev0, cutlass.Int32(1))
    if ev1 >= cutlass.Int32(0):
        rk1 = cute.arch.atomic_add(s_cnt.iterator + ev1, cutlass.Int32(1))
    if ev2 >= cutlass.Int32(0):
        rk2 = cute.arch.atomic_add(s_cnt.iterator + ev2, cutlass.Int32(1))
    if ev3 >= cutlass.Int32(0):
        rk3 = cute.arch.atomic_add(s_cnt.iterator + ev3, cutlass.Int32(1))

    i = i3 + cutlass.Int32(_COMPACT_CTA_THREADS)
    while i < end:
        eid = topk_ids[i]
        if eid >= cutlass.Int32(0) and eid < num_groups:
            rk = cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
            slot_of_flat[i] = rk
        else:
            slot_of_flat[i] = cutlass.Int32(-1)
        i = i + cutlass.Int32(_COMPACT_CTA_THREADS)
    cute.arch.barrier()
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()

    cnt = cutlass.Int32(0)
    my_off = cutlass.Int32(0)
    if tidx < num_groups:
        c0 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(0))
        c1 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(1))
        c2 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(2))
        c3 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(3))
        c4 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(4))
        c5 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(5))
        c6 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(6))
        c7 = _ld_shared_cluster_i32(s_cnt.iterator + tidx, cutlass.Int32(7))
        cnt = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7
        if rank > cutlass.Int32(0):
            my_off = my_off + c0
        if rank > cutlass.Int32(1):
            my_off = my_off + c1
        if rank > cutlass.Int32(2):
            my_off = my_off + c2
        if rank > cutlass.Int32(3):
            my_off = my_off + c3
        if rank > cutlass.Int32(4):
            my_off = my_off + c4
        if rank > cutlass.Int32(5):
            my_off = my_off + c5
        if rank > cutlass.Int32(6):
            my_off = my_off + c6
        s_off[tidx] = my_off
    cute.arch.cluster_arrive()

    nb = ((cnt + cutlass.Int32(127)) >> cutlass.Int32(7)) if tidx < num_groups else cutlass.Int32(0)
    b0, blocks_total = _block_excl_scan_1024(nb, s_wsum_b, lane, warp)
    if tidx < num_groups:
        s_blk0[tidx] = b0

    if rank == cutlass.Int32(0):
        act = cutlass.Int32(1) if (tidx < num_groups and cnt > cutlass.Int32(0)) else cutlass.Int32(0)
        a0, active_total = _block_excl_scan_1024(act, s_wsum_a, lane, warp)
        t0 = cutlass.Int32(0)
        tiles_total = cutlass.Int32(0)
        if with_tiles != cutlass.Int32(0):
            nt_i = ((cnt + cutlass.Int32(63)) >> cutlass.Int32(6)) if tidx < num_groups else cutlass.Int32(0)
            t0, tiles_total = _block_excl_scan_1024(nt_i, s_wsum_t, lane, warp)

        G_eff = (num_groups + num_se) if cutlass.const_expr(enable_se) else num_groups
        nb_se = cutlass.Int32(0)
        nt_se = cutlass.Int32(0)
        active_all = active_total
        blocks_all = blocks_total
        tiles_all = tiles_total
        if cutlass.const_expr(enable_se):
            nb_se = (n_se + cutlass.Int32(127)) >> cutlass.Int32(7)
            nt_se = ((n_se + cutlass.Int32(63)) >> cutlass.Int32(6)) if with_tiles != cutlass.Int32(0) else cutlass.Int32(0)
            act_se = num_se if n_se > cutlass.Int32(0) else cutlass.Int32(0)
            active_all = active_total + act_se
            blocks_all = blocks_total + num_se * nb_se
            tiles_all = tiles_total + num_se * nt_se

        if tidx < num_groups:
            masked_m[tidx] = cnt
            blk0[tidx] = b0
            if cutlass.const_expr(not enable_se):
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
                slot_sched[cutlass.Int32(2) + tidx] = cutlass.Int32(0)
                if cnt > cutlass.Int32(0):
                    c_clamp = cnt if cnt < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                    slot_to_expert[a0] = tidx
                    slot_sched[cutlass.Int32(2) + G_eff + a0] = tidx | (c_clamp << cutlass.Int32(16))
                if tidx >= active_all:
                    slot_to_expert[tidx] = cutlass.Int32(-1)
                    slot_sched[cutlass.Int32(2) + G_eff + tidx] = cutlass.Int32(-1)
            if with_tiles != cutlass.Int32(0):
                nt = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
                k = cutlass.Int32(0)
                while k < nt:
                    ti = t0 + k
                    left = cnt - k * cutlass.Int32(64)
                    rr = left if left < cutlass.Int32(64) else cutlass.Int32(64)
                    if ti < tiles_cap:
                        packed_tile = (
                            ((b0 << cutlass.Int32(1)) + k)
                            | (tidx << cutlass.Int32(14))
                            | ((rr - cutlass.Int32(1)) << cutlass.Int32(24))
                        )
                        slot_tiles[ti] = packed_tile
                    k = k + cutlass.Int32(1)
                if has_slots != cutlass.Int32(0):
                    blk_base = cutlass.Int32(2) + (G_eff << cutlass.Int32(1))
                    bl = cutlass.Int32(0)
                    while bl < nb:
                        rem_b = cnt - (bl << cutlass.Int32(7))
                        h = cutlass.Int32(2) if rem_b > cutlass.Int32(64) else cutlass.Int32(1)
                        slot_sched[blk_base + b0 + bl] = h << cutlass.Int32(20)
                        bl = bl + cutlass.Int32(1)

        if cutlass.const_expr(enable_se):
            if num_se > cutlass.Int32(0):
                s = tidx
                while s < num_se:
                    g = num_groups + s
                    b0_s = blocks_total + s * nb_se
                    masked_m[g] = n_se
                    blk0[g] = b0_s
                    if has_slots != cutlass.Int32(0):
                        slot_sched[cutlass.Int32(2) + g] = cutlass.Int32(0)
                        if n_se > cutlass.Int32(0):
                            c_se = n_se if n_se < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                            slot_to_expert[active_total + s] = g
                            slot_sched[cutlass.Int32(2) + G_eff + active_total + s] = g | (c_se << cutlass.Int32(16))
                        if g >= active_all:
                            slot_to_expert[g] = cutlass.Int32(-1)
                            slot_sched[cutlass.Int32(2) + G_eff + g] = cutlass.Int32(-1)
                    s = s + cutlass.Int32(_COMPACT_CTA_THREADS)
                if with_tiles != cutlass.Int32(0) and n_se > cutlass.Int32(0):
                    se_tiles_total = num_se * nt_se
                    idx_t = tidx
                    while idx_t < se_tiles_total:
                        s_t = cutlass.Int32(0)
                        k_t = idx_t
                        if num_se != cutlass.Int32(1):
                            s_t = idx_t // nt_se
                            k_t = idx_t - s_t * nt_se
                        ti = tiles_total + idx_t
                        b0_st = blocks_total + s_t * nb_se
                        left_t = n_se - (k_t << cutlass.Int32(6))
                        rr_t = left_t if left_t < cutlass.Int32(64) else cutlass.Int32(64)
                        if ti < tiles_cap:
                            slot_tiles[ti] = (
                                ((b0_st << cutlass.Int32(1)) + k_t)
                                | ((num_groups + s_t) << cutlass.Int32(14))
                                | ((rr_t - cutlass.Int32(1)) << cutlass.Int32(24))
                            )
                        idx_t = idx_t + cutlass.Int32(_COMPACT_CTA_THREADS)
                    if has_slots != cutlass.Int32(0):
                        blk_base_se = cutlass.Int32(2) + (G_eff << cutlass.Int32(1))
                        se_blks_total = num_se * nb_se
                        idx_b = tidx
                        while idx_b < se_blks_total:
                            s_b = cutlass.Int32(0)
                            bl_b = idx_b
                            if num_se != cutlass.Int32(1):
                                s_b = idx_b // nb_se
                                bl_b = idx_b - s_b * nb_se
                            b0_sb = blocks_total + s_b * nb_se
                            rem_bs = n_se - (bl_b << cutlass.Int32(7))
                            h_s = cutlass.Int32(2) if rem_bs > cutlass.Int32(64) else cutlass.Int32(1)
                            slot_sched[blk_base_se + b0_sb + bl_b] = h_s << cutlass.Int32(20)
                            idx_b = idx_b + cutlass.Int32(_COMPACT_CTA_THREADS)

        if with_tiles != cutlass.Int32(0):
            tf = tiles_all + tidx
            while tf < tiles_cap:
                slot_tiles[tf] = cutlass.Int32(-1)
                tf = tf + cutlass.Int32(_COMPACT_CTA_THREADS)
            if tidx == cutlass.Int32(0):
                tt = tiles_cap if tiles_all > tiles_cap else tiles_all
                slot_tiles[tiles_cap] = tt

        if tidx == cutlass.Int32(0):
            blk0[G_eff] = blocks_all
            if has_slots != cutlass.Int32(0):
                slot_sched[0] = cutlass.Int32(0)
                slot_sched[1] = cutlass.Int32(0)
    cute.arch.barrier()

    if i0 < end:
        if ev0 < cutlass.Int32(0):
            slot_of_flat[i0] = cutlass.Int32(-1)
        else:
            row0 = (s_blk0[ev0] << cutlass.Int32(7)) + s_off[ev0] + rk0
            slot_of_flat[i0] = row0
            if has_row_map != cutlass.Int32(0):
                row_map[row0] = i0 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row0] = topk_w[i0]
    if i1 < end:
        if ev1 < cutlass.Int32(0):
            slot_of_flat[i1] = cutlass.Int32(-1)
        else:
            row1 = (s_blk0[ev1] << cutlass.Int32(7)) + s_off[ev1] + rk1
            slot_of_flat[i1] = row1
            if has_row_map != cutlass.Int32(0):
                row_map[row1] = i1 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row1] = topk_w[i1]
    if i2 < end:
        if ev2 < cutlass.Int32(0):
            slot_of_flat[i2] = cutlass.Int32(-1)
        else:
            row2 = (s_blk0[ev2] << cutlass.Int32(7)) + s_off[ev2] + rk2
            slot_of_flat[i2] = row2
            if has_row_map != cutlass.Int32(0):
                row_map[row2] = i2 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row2] = topk_w[i2]
    if i3 < end:
        if ev3 < cutlass.Int32(0):
            slot_of_flat[i3] = cutlass.Int32(-1)
        else:
            row3 = (s_blk0[ev3] << cutlass.Int32(7)) + s_off[ev3] + rk3
            slot_of_flat[i3] = row3
            if has_row_map != cutlass.Int32(0):
                row_map[row3] = i3 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row3] = topk_w[i3]

    io = i3 + cutlass.Int32(_COMPACT_CTA_THREADS)
    while io < end:
        rko = slot_of_flat[io]
        if rko >= cutlass.Int32(0):
            eo = topk_ids[io]
            rowo = (s_blk0[eo] << cutlass.Int32(7)) + s_off[eo] + rko
            slot_of_flat[io] = rowo
            if has_row_map != cutlass.Int32(0):
                row_map[rowo] = io // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[rowo] = topk_w[io]
        io = io + cutlass.Int32(_COMPACT_CTA_THREADS)

    if cutlass.const_expr(enable_se):
        if active_pairs < num_pairs:
            p_cnt = num_pairs - active_pairs
            p_chunk = (p_cnt + cutlass.Int32(7)) >> cutlass.Int32(3)
            p_start = active_pairs + rank * p_chunk
            p_end = p_start + p_chunk
            if p_end > num_pairs:
                p_end = num_pairs
            _fill_neg1_i32_vec_glue(slot_of_flat, p_start, p_end, tidx, cutlass.Int32(_COMPACT_CTA_THREADS))
    cute.arch.cluster_wait()


@cute.jit
def moe_build_routing_compact_cluster8_sm100(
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
    z32 = cutlass.Int32(0)
    if pdl != cutlass.Int32(0):
        _moe_routing_compact_cluster8_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles, None,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            z32, z32, z32, pdl, False,
        ).launch(
            grid=[8, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[8, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_cluster8_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles, None,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            z32, z32, z32, pdl, False,
        ).launch(
            grid=[8, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[8, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def moe_build_routing_compact_cluster8_se_sm100(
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
    num_pairs: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
    has_row_map: cutlass.Int32,
    has_weights: cutlass.Int32,
    with_tiles: cutlass.Int32,
    num_se: cutlass.Int32,
    num_tokens: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    z64 = cutlass.Int64(0)
    if pdl != cutlass.Int32(0):
        _moe_routing_compact_cluster8_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            None, None, row_map, weight_of_slot, slot_tiles, n_valid_ptr,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, z32, with_tiles, z32,
            z32, z32, z32, z32, z32, z32, z32, z32,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            num_se, num_tokens, has_n_valid, pdl, True,
        ).launch(
            grid=[8, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[8, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_routing_compact_cluster8_sm100_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            None, None, row_map, weight_of_slot, slot_tiles, n_valid_ptr,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, z32, with_tiles, z32,
            z32, z32, z32, z32, z32, z32, z32, z32,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, z64,
            num_se, num_tokens, has_n_valid, pdl, True,
        ).launch(
            grid=[8, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[8, 1, 1],
            stream=stream,
            use_pdl=False,
        )
