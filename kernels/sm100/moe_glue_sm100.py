"""SM100/SM103 CuTe-DSL compact MoE routing kernels (Stage B1).

Extends the shared CuTe-DSL compact routing builder with the exact SM100/SM103
`slot_sched` contract required by 0.3.0 tests (`test_mxfp8_compact_sm100.py`) and
the fused FC1 + FC2 persistent MoE kernel:
  - slot_sched[0..1]: work-stealing counters (zero)
  - slot_sched[2 .. 2 + G): zeroed per-slot FC1 completion counters
  - slot_sched[2 + G .. 2 + 2*G): packed per-slot facts `expert | (rows << 16)` (-1 past active)
  - slot_sched[2 + 2*G .. 2 + 2*G + num_blocks) (when with_tiles=1): `h << 20` for live
    128-row block b, where h in {1, 2} is the number of live 64-row halves in block b.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from kernels.common.quant_math import div_rn_f32, fmax_f32, mul_rn_f32, reduce_max_32lanes, u32_as_float
from kernels.common.sync import pdl_prologue
from kernels.sm120.moe_glue import (
    _COMPACT_CTA_THREADS,
    _COMPACT_SMALL_THREADS,
    _MAX_GROUPS,
    _ROUTER_THREADS,
    _ROUTER_WARPS,
    _block_excl_scan_1024,
    _emit_problem_shapes,
    _emit_ptr_arrays_set,
    _exp_f32,
    _f16_u16_to_f32,
    _reduce_sum_32lanes,
    _shfl_bfly_i32,
    _shfl_idx_i32,
    _shfl_idx_u32_local,
    _shfl_up_i32,
    shfl_bfly_f32,
)


@cute.kernel
def _moe_routing_compact_small_sm100_kernel(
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
    tidx, _, _ = cute.arch.thread_idx()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
    s_bits = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((8,)), byte_alignment=16)

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)
    if tidx < cutlass.Int32(8):
        s_bits[tidx] = cutlass.Uint32(0)

    e = cutlass.Int32(-1)
    if tidx < num_pairs:
        eid = topk_ids[tidx]
        if eid >= cutlass.Int32(0) and eid < num_groups:
            e = eid
    cute.arch.barrier()

    rank = cutlass.Int32(0)
    if e >= cutlass.Int32(0):
        rank = cute.arch.atomic_add(s_cnt.iterator + e, cutlass.Int32(1))
        bit_mask = cutlass.Uint32(1) << cutlass.Uint32(e & cutlass.Int32(31))
        cute.arch.atomic_or(s_bits.iterator + (e >> cutlass.Int32(5)), bit_mask)
    cute.arch.barrier()

    num_words = (num_groups + cutlass.Int32(31)) >> cutlass.Int32(5)
    word = s_bits[lane] if lane < num_words else cutlass.Uint32(0)
    pc = cutlass.Int32(cute.arch.popc(word))
    incl = pc
    for sh in cutlass.range_constexpr(3):
        off = 1 << sh
        v = _shfl_up_i32(incl, cutlass.Int32(off))
        if lane >= cutlass.Int32(off):
            incl = incl + v
    excl = incl - pc
    active = _shfl_idx_i32(incl, num_words - cutlass.Int32(1))

    ew = (e >> cutlass.Int32(5)) if e >= cutlass.Int32(0) else cutlass.Int32(0)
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
                row_map[row] = tidx // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row] = topk_w[tidx]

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
            slot_sched[cutlass.Int32(2) + tidx] = cutlass.Int32(0)
            if cnt > cutlass.Int32(0):
                c_clamp = cnt if cnt < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                slot_to_expert[b0_g] = tidx
                slot_sched[cutlass.Int32(2) + num_groups + b0_g] = tidx | (c_clamp << cutlass.Int32(16))
            if tidx >= active:
                slot_to_expert[tidx] = cutlass.Int32(-1)
                slot_sched[cutlass.Int32(2) + num_groups + tidx] = cutlass.Int32(-1)

    if tidx == cutlass.Int32(0):
        blk0[num_groups] = active
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)


@cute.jit
def moe_build_routing_compact_small_sm100(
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
    _moe_routing_compact_small_sm100_kernel(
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


@cute.kernel
def _moe_routing_compact_cta_sm100_kernel(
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
    tidx, _, _ = cute.arch.thread_idx()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_wsum_b = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_a = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_t = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)

    ev0 = cutlass.Int32(-1)
    if tidx < num_pairs:
        eid0 = topk_ids[tidx]
        if eid0 >= cutlass.Int32(0) and eid0 < num_groups:
            ev0 = eid0
    cute.arch.barrier()

    rk0 = cutlass.Int32(0)
    if ev0 >= cutlass.Int32(0):
        rk0 = cute.arch.atomic_add(s_cnt.iterator + ev0, cutlass.Int32(1))

    i = tidx + cutlass.Int32(_COMPACT_CTA_THREADS)
    while i < num_pairs:
        eid = topk_ids[i]
        if eid >= cutlass.Int32(0) and eid < num_groups:
            rk = cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
            slot_of_flat[i] = rk
        else:
            slot_of_flat[i] = cutlass.Int32(-1)
        i = i + cutlass.Int32(_COMPACT_CTA_THREADS)
    cute.arch.barrier()

    cnt = s_cnt[tidx] if tidx < num_groups else cutlass.Int32(0)
    nb = (cnt + cutlass.Int32(127)) >> cutlass.Int32(7)
    act = cutlass.Int32(1) if cnt > cutlass.Int32(0) else cutlass.Int32(0)

    b0, blocks_total = _block_excl_scan_1024(nb, s_wsum_b, lane, warp)
    a0, active_total = _block_excl_scan_1024(act, s_wsum_a, lane, warp)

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
            slot_sched[cutlass.Int32(2) + tidx] = cutlass.Int32(0)
            if cnt > cutlass.Int32(0):
                c_clamp = cnt if cnt < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                slot_to_expert[a0] = tidx
                slot_sched[cutlass.Int32(2) + num_groups + a0] = tidx | (c_clamp << cutlass.Int32(16))
            if tidx >= active_total:
                slot_to_expert[tidx] = cutlass.Int32(-1)
                slot_sched[cutlass.Int32(2) + num_groups + tidx] = cutlass.Int32(-1)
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
            # SM100 fused FC1+FC2 token-tile mode block counters: h << 20 (h in {1, 2})
            if has_slots != cutlass.Int32(0):
                blk_base = cutlass.Int32(2) + (num_groups << cutlass.Int32(1))
                bl = cutlass.Int32(0)
                while bl < nb:
                    rem_b = cnt - (bl << cutlass.Int32(7))
                    h = cutlass.Int32(2) if rem_b > cutlass.Int32(64) else cutlass.Int32(1)
                    slot_sched[blk_base + b0 + bl] = h << cutlass.Int32(20)
                    bl = bl + cutlass.Int32(1)

    if with_tiles != cutlass.Int32(0):
        tf = tiles_total + tidx
        while tf < tiles_cap:
            slot_tiles[tf] = cutlass.Int32(-1)
            tf = tf + cutlass.Int32(_COMPACT_CTA_THREADS)
        if tidx == cutlass.Int32(0):
            tt = tiles_cap if tiles_total > tiles_cap else tiles_total
            slot_tiles[tiles_cap] = tt

    if tidx == cutlass.Int32(0):
        blk0[num_groups] = blocks_total
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)
    cute.arch.barrier()

    if tidx < num_pairs:
        if ev0 < cutlass.Int32(0):
            slot_of_flat[tidx] = cutlass.Int32(-1)
        else:
            row0 = (s_blk0[ev0] << cutlass.Int32(7)) + rk0
            slot_of_flat[tidx] = row0
            if has_row_map != cutlass.Int32(0):
                row_map[row0] = tidx // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row0] = topk_w[tidx]

    i2 = tidx + cutlass.Int32(_COMPACT_CTA_THREADS)
    while i2 < num_pairs:
        rk2 = slot_of_flat[i2]
        if rk2 >= cutlass.Int32(0):
            e2 = topk_ids[i2]
            row2 = (s_blk0[e2] << cutlass.Int32(7)) + rk2
            slot_of_flat[i2] = row2
            if has_row_map != cutlass.Int32(0):
                row_map[row2] = i2 // topk
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row2] = topk_w[i2]
        i2 = i2 + cutlass.Int32(_COMPACT_CTA_THREADS)


@cute.jit
def moe_build_routing_compact_sm100(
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
    _moe_routing_compact_cta_sm100_kernel(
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


# =============================================================================
# SM100 Router Top-K from Logits (preserves INT32_MAX sentinel on all-NaN/-Inf)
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
            # so broken tokens are safely dropped instead of routed topk times to expert 0.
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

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
    _moe_topk_from_logits_u16_sm100_kernel(
        logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
        M, E, topk, renormalize, is_fp16, has_n_valid, has_expert_map, has_shared_gate, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_ROUTER_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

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
    _moe_topk_from_logits_f32_sm100_kernel(
        logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
        M, E, topk, renormalize, has_n_valid, has_expert_map, has_shared_gate, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_ROUTER_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )
