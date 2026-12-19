"""SM100 256-thread and small-PDL compact MoE routing builders."""
from __future__ import annotations
from typing import Optional
import cuda.bindings.driver as _cuda_drv
import cutlass
import cutlass.cute as cute
from cutlass import (
    Int32,
    Int64,
    Uint32,
)
from .moe_ptx import _shfl_idx_i32, _shfl_up_i32_moe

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
