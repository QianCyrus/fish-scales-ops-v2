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
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from kernels.common.mma_sm120 import f32x2_to_bf16x2, fma_rn_f32
from kernels.common.quant_math import (
    div_rn_f32,
    fmax_f32,
    mul_rn_f32,
    reduce_max_32lanes,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import pdl_prologue
from kernels.sm100.quant import _ldg_v4_u32, _stg_v4_u32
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
    """8-CTA DSMEM cluster compact routing builder (zero extra global memory, exact SM100 contract)."""
    tidx, _, _ = cute.arch.thread_idx()
    rank, _, _ = cute.arch.block_idx()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_wsum_b = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_a = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_t = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)

    chunk = (num_pairs + cutlass.Int32(7)) >> cutlass.Int32(3)
    start = rank * chunk
    end = start + chunk
    if end > num_pairs:
        end = num_pairs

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

    # Phase 1: 8-CTA parallel histogram + register-cached local ranks (covers up to 32768 pairs with 0 temp HBM!)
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

    # Phase 2: Overlapped 8-peer DSMEM reduction (issue all 8 loads before summing; non-blocking arrive overlapped with Phase 3+4!)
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

    # Phase 3: block prefix scan (all CTAs compute s_blk0; CTA 0 writes metadata)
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

        if tidx < num_groups:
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

    # Phase 4: 8-CTA parallel scatter from register-cached (ev0..3, rk0..3) + overflow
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
    # Complete Phase-2 cluster sync before CTA exits so peers' DSMEM reads of s_cnt stay valid!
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
    _moe_routing_compact_cluster8_sm100_kernel(
        topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
        problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles,
        num_pairs, topk, num_groups, tiles_cap,
        has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
        ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
        pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
        st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
        pdl,
    ).launch(
        grid=[8, 1, 1],
        block=[_COMPACT_CTA_THREADS, 1, 1],
        cluster=[8, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# SM100 Vectorized 128-bit MoE Combine (LDG.128 + STG.128, block=64)
# =============================================================================
_COMBINE_SM100_THREADS = 64


@cute.jit
def _combine_accum_slot(
    dn_u32: cute.Tensor,
    slot: cutlass.Int32,
    w: cutlass.Float32,
    h_u32: cutlass.Int64,
    col_u32: cutlass.Int64,
    a0: cutlass.Float32, a1: cutlass.Float32, a2: cutlass.Float32, a3: cutlass.Float32,
    a4: cutlass.Float32, a5: cutlass.Float32, a6: cutlass.Float32, a7: cutlass.Float32,
):
    if slot >= cutlass.Int32(0):
        row_off = cutlass.Int64(slot) * h_u32 + col_u32
        u0, u1, u2, u3 = _ldg_v4_u32(dn_u32.iterator + row_off)
        f0, f1 = unpack_bf16x2_to_f32_pair(u0)
        f2, f3 = unpack_bf16x2_to_f32_pair(u1)
        f4, f5 = unpack_bf16x2_to_f32_pair(u2)
        f6, f7 = unpack_bf16x2_to_f32_pair(u3)
        a0 = fma_rn_f32(w, f0, a0)
        a1 = fma_rn_f32(w, f1, a1)
        a2 = fma_rn_f32(w, f2, a2)
        a3 = fma_rn_f32(w, f3, a3)
        a4 = fma_rn_f32(w, f4, a4)
        a5 = fma_rn_f32(w, f5, a5)
        a6 = fma_rn_f32(w, f6, a6)
        a7 = fma_rn_f32(w, f7, a7)
    return a0, a1, a2, a3, a4, a5, a6, a7


@cute.kernel
def _moe_combine_sm100_kernel(
    dn_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_u32: cute.Tensor,
    bias_u32: cute.Tensor,
    bias_scale: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    num_hvec = H >> cutlass.Int32(3)   # 8 bf16 = 4 uint32 per item
    h_u32 = cutlass.Int64(H >> cutlass.Int32(1))
    tiles_per_tok = (num_hvec + cutlass.Int32(63)) >> cutlass.Int32(6)
    total_tiles = cutlass.Int64(M) * cutlass.Int64(tiles_per_tok)
    tile_idx = cutlass.Int64(bidx)
    stride = cutlass.Int64(gdim)

    while tile_idx < total_tiles:
        t = cutlass.Int32(0)
        tc = cutlass.Int32(0)
        if tiles_per_tok == cutlass.Int32(4):
            t = cutlass.Int32(tile_idx >> cutlass.Int64(2))
            tc = cutlass.Int32(tile_idx & cutlass.Int64(3))
        elif tiles_per_tok == cutlass.Int32(2):
            t = cutlass.Int32(tile_idx >> cutlass.Int64(1))
            tc = cutlass.Int32(tile_idx & cutlass.Int64(1))
        elif tiles_per_tok == cutlass.Int32(1):
            t = cutlass.Int32(tile_idx)
            tc = cutlass.Int32(0)
        elif tiles_per_tok == cutlass.Int32(8):
            t = cutlass.Int32(tile_idx >> cutlass.Int64(3))
            tc = cutlass.Int32(tile_idx & cutlass.Int64(7))
        else:
            t = cutlass.Int32(tile_idx // cutlass.Int64(tiles_per_tok))
            tc = cutlass.Int32(tile_idx - cutlass.Int64(t) * cutlass.Int64(tiles_per_tok))

        hv = (tc << cutlass.Int32(6)) + tidx
        if hv < num_hvec:
            col_u32 = cutlass.Int64(hv) << cutlass.Int64(2)
            pair_base = cutlass.Int64(t) * cutlass.Int64(topk)
            a0 = cutlass.Float32(0.0)
            a1 = cutlass.Float32(0.0)
            a2 = cutlass.Float32(0.0)
            a3 = cutlass.Float32(0.0)
            a4 = cutlass.Float32(0.0)
            a5 = cutlass.Float32(0.0)
            a6 = cutlass.Float32(0.0)
            a7 = cutlass.Float32(0.0)

            if topk == cutlass.Int32(8):
                # Direct L1-broadcast loads (zero SMEM, zero bar.sync!), prefetched into registers
                s0 = slot_of_flat[pair_base + cutlass.Int64(0)]
                s1 = slot_of_flat[pair_base + cutlass.Int64(1)]
                s2 = slot_of_flat[pair_base + cutlass.Int64(2)]
                s3 = slot_of_flat[pair_base + cutlass.Int64(3)]
                s4 = slot_of_flat[pair_base + cutlass.Int64(4)]
                s5 = slot_of_flat[pair_base + cutlass.Int64(5)]
                s6 = slot_of_flat[pair_base + cutlass.Int64(6)]
                s7 = slot_of_flat[pair_base + cutlass.Int64(7)]
                w0 = topk_w[pair_base + cutlass.Int64(0)]
                w1 = topk_w[pair_base + cutlass.Int64(1)]
                w2 = topk_w[pair_base + cutlass.Int64(2)]
                w3 = topk_w[pair_base + cutlass.Int64(3)]
                w4 = topk_w[pair_base + cutlass.Int64(4)]
                w5 = topk_w[pair_base + cutlass.Int64(5)]
                w6 = topk_w[pair_base + cutlass.Int64(6)]
                w7 = topk_w[pair_base + cutlass.Int64(7)]
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(dn_u32, s0, w0, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7)
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(dn_u32, s1, w1, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7)
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(dn_u32, s2, w2, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7)
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(dn_u32, s3, w3, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7)
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(dn_u32, s4, w4, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7)
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(dn_u32, s5, w5, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7)
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(dn_u32, s6, w6, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7)
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(dn_u32, s7, w7, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7)
            else:
                j = cutlass.Int32(0)
                while j < topk:
                    slot = slot_of_flat[pair_base + cutlass.Int64(j)]
                    w = topk_w[pair_base + cutlass.Int64(j)]
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(dn_u32, slot, w, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7)
                    j = j + cutlass.Int32(1)

            if has_bias != cutlass.Int32(0):
                bs = cutlass.Float32(1.0)
                if has_bias_scale != cutlass.Int32(0):
                    bs = bias_scale[t]
                b_off = cutlass.Int64(t) * h_u32 + col_u32
                bu0, bu1, bu2, bu3 = _ldg_v4_u32(bias_u32.iterator + b_off)
                bf0, bf1 = unpack_bf16x2_to_f32_pair(bu0)
                bf2, bf3 = unpack_bf16x2_to_f32_pair(bu1)
                bf4, bf5 = unpack_bf16x2_to_f32_pair(bu2)
                bf6, bf7 = unpack_bf16x2_to_f32_pair(bu3)
                a0 = fma_rn_f32(bs, bf0, a0)
                a1 = fma_rn_f32(bs, bf1, a1)
                a2 = fma_rn_f32(bs, bf2, a2)
                a3 = fma_rn_f32(bs, bf3, a3)
                a4 = fma_rn_f32(bs, bf4, a4)
                a5 = fma_rn_f32(bs, bf5, a5)
                a6 = fma_rn_f32(bs, bf6, a6)
                a7 = fma_rn_f32(bs, bf7, a7)

            p0 = f32x2_to_bf16x2(a0, a1)
            p1 = f32x2_to_bf16x2(a2, a3)
            p2 = f32x2_to_bf16x2(a4, a5)
            p3 = f32x2_to_bf16x2(a6, a7)
            out_off = cutlass.Int64(t) * h_u32 + col_u32
            _stg_v4_u32(out_u32.iterator + out_off, p0, p1, p2, p3)
        tile_idx = tile_idx + stride


@cute.jit
def moe_combine_sm100(
    dn_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_u32: cute.Tensor,
    bias_u32: cute.Tensor,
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
    _moe_combine_sm100_kernel(
        dn_u32, slot_of_flat, topk_w, out_u32, bias_u32, bias_scale,
        M, topk, H, has_bias, has_bias_scale, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_COMBINE_SM100_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# SM100 Token-Tile List Builder (for compact slot calls with slot_tiles=None)
# =============================================================================
@cute.kernel
def _moe_build_slot_tiles_sm100_kernel(
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_tiles: cute.Tensor,
    num_groups: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    # Parallel fill with -1 sentinel across [0, tiles_cap)
    idx = tidx
    while idx < tiles_cap:
        slot_tiles[idx] = cutlass.Int32(-1)
        idx = idx + cutlass.Int32(128)
    cute.arch.barrier()

    if tidx == cutlass.Int32(0):
        t = cutlass.Int32(0)
        g = cutlass.Int32(0)
        while g < num_groups:
            cnt = masked_m[g]
            if cnt > cutlass.Int32(0):
                b0 = blk0[g]
                nt = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
                k = cutlass.Int32(0)
                while k < nt:
                    rem = cnt - (k << cutlass.Int32(6))
                    rows = cutlass.Int32(64) if rem > cutlass.Int32(64) else rem
                    ent = ((b0 << cutlass.Int32(1)) + k) | (g << cutlass.Int32(14)) | ((rows - cutlass.Int32(1)) << cutlass.Int32(24))
                    if t < tiles_cap:
                        slot_tiles[t] = ent
                    t = t + cutlass.Int32(1)
                    k = k + cutlass.Int32(1)
            g = g + cutlass.Int32(1)
        slot_tiles[tiles_cap] = tiles_cap if t > tiles_cap else t


@cute.jit
def moe_build_slot_tiles_sm100(
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_tiles: cute.Tensor,
    num_groups: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _moe_build_slot_tiles_sm100_kernel(
        masked_m, blk0, slot_tiles, num_groups, tiles_cap, pdl,
    ).launch(
        grid=[1, 1, 1],
        block=[128, 1, 1],
        stream=stream,
        use_pdl=True,
    )

