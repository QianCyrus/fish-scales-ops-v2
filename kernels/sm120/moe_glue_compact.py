"""SM120 compact MoE routing builders (small, cta256, cta1024, cluster)."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.common.sync import pdl_prologue_gated, sync_warp
from .moe_glue_topk import (
    _MAX_GROUPS,
    _bfind_u32_glue,
    _cluster_arrive,
    _cluster_ctarank,
    _cluster_wait,
    _emit_problem_shapes,
    _lds_cluster_i32,
    _mapa_shared_cluster_u32,
    _shfl_idx_i32,
    _shfl_idx_u32_local,
    _shfl_up_i32,
    _warp_inclusive_scan_i32,
)

# 3. moe_build_routing_compact (small decode bitmap + general 1024-thread CTA)
# =============================================================================

_COMPACT_SMALL_THREADS = 256
_COMPACT_CTA_THREADS = 1024
_COMPACT_CLUSTER_CTAS = 8
_COMPACT_CLUSTER_STRIDE = _COMPACT_CLUSTER_CTAS * _COMPACT_CTA_THREADS  # 8192


@cute.jit
def _tok_from_pair(
    idx: cutlass.Int32,
    topk: cutlass.Int32,
    topk_pow2: cutlass.Int32,
    topk_shift: cutlass.Uint32,
) -> cutlass.Int32:
    tok = cutlass.Int32(0)
    if topk_pow2 != cutlass.Int32(0):
        tok = cutlass.Int32(cutlass.Uint32(idx) >> topk_shift)
    else:
        tok = idx // topk
    return tok


@cute.jit
def _block_excl_scan2_1024(
    v0: cutlass.Int32,
    v1: cutlass.Int32,
    s_w0: cute.Tensor,
    s_w1: cute.Tensor,
    lane: cutlass.Int32,
    warp: cutlass.Int32,
):
    """Fused two-channel warp-shuffle exclusive scan for 1024 threads (single barrier)."""
    iv0 = _warp_inclusive_scan_i32(v0, lane)
    iv1 = _warp_inclusive_scan_i32(v1, lane)
    if lane == cutlass.Int32(31):
        s_w0[warp] = iv0
        s_w1[warp] = iv1
    cute.arch.barrier()
    wt0 = s_w0[lane]
    wt1 = s_w1[lane]
    wi0 = _warp_inclusive_scan_i32(wt0, lane)
    wi1 = _warp_inclusive_scan_i32(wt1, lane)
    we0 = _shfl_idx_i32(wi0 - wt0, warp)
    we1 = _shfl_idx_i32(wi1 - wt1, warp)
    tot0 = _shfl_idx_i32(wi0, cutlass.Int32(31))
    tot1 = _shfl_idx_i32(wi1, cutlass.Int32(31))
    return we0 + iv0 - v0, tot0, we1 + iv1 - v1, tot1


@cute.kernel
def moe_routing_compact_small_kernel(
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
    """Decode compact builder (P <= 128, G <= 256, no ptr_arrays/tiles): bitmap + popc, 2 barriers."""
    tidx, _, _ = cute.arch.thread_idx()

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
    s_bits = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((8,)), byte_alignment=16)

    # Zero SMEM before pdl_wait_fence (local SMEM only; overlaps parent kernel tail)
    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)
    if tidx < cutlass.Int32(8):
        s_bits[tidx] = cutlass.Uint32(0)

    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)

    e = cutlass.Int32(-1)
    if tidx < num_pairs:
        eid = topk_ids[tidx]
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                e = eid
    cute.arch.barrier()

    rank = cutlass.Int32(0)
    if e >= cutlass.Int32(0):
        rank = cute.arch.atomic_add(s_cnt.iterator + e, cutlass.Int32(1))
        bit_mask = cutlass.Uint32(1) << cutlass.Uint32(e & cutlass.Int32(31))
        cute.arch.atomic_or(s_bits.iterator + (e >> cutlass.Int32(5)), bit_mask)
    cute.arch.barrier()

    num_words = (num_groups + cutlass.Int32(31)) >> cutlass.Int32(5)
    word = cutlass.Uint32(0)
    if lane < num_words:
        word = s_bits[lane]
    sync_warp()
    pc = cutlass.Int32(cute.arch.popc(word))
    incl = pc
    for sh in cutlass.range_constexpr(3):
        off = 1 << sh
        v = _shfl_up_i32(incl, cutlass.Int32(off))
        if lane >= cutlass.Int32(off):
            incl = incl + v
        sync_warp()
    excl = incl - pc
    active = _shfl_idx_i32(incl, num_words - cutlass.Int32(1))

    ew = cutlass.Int32(0)
    if e >= cutlass.Int32(0):
        ew = e >> cutlass.Int32(5)
    sync_warp()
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
                topk_u = cutlass.Uint32(topk)
                topk_pow2 = cutlass.Int32(0)
                if (topk_u & (topk_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
                    topk_pow2 = cutlass.Int32(1)
                row_map[row] = _tok_from_pair(tidx, topk, topk_pow2, _bfind_u32_glue(topk_u))
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row] = topk_w[tidx]

    sync_warp()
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
            if cnt > cutlass.Int32(0):
                slot_to_expert[b0_g] = tidx
            if tidx >= active:
                slot_to_expert[tidx] = cutlass.Int32(-1)

    if tidx == cutlass.Int32(0):
        blk0[num_groups] = active
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)


@cute.jit
def moe_build_routing_compact_small_sm120(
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
    if pdl != cutlass.Int32(0):
        moe_routing_compact_small_kernel(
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
    else:
        moe_routing_compact_small_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, row_map, weight_of_slot, num_pairs, topk, num_groups,
            has_slots, has_row_map, has_weights, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[_COMPACT_SMALL_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def _block_excl_scan_1024(
    val: cutlass.Int32,
    s_wsum: cute.Tensor,
    lane: cutlass.Int32,
    warp: cutlass.Int32,
):
    """Two-level warp shuffle exclusive scan for 1024 threads (32 warps). Returns (excl, total)."""
    iv = _warp_inclusive_scan_i32(val, lane)
    if lane == cutlass.Int32(31):
        s_wsum[warp] = iv
    cute.arch.barrier()
    wt = s_wsum[lane]
    w_incl = _warp_inclusive_scan_i32(wt, lane)
    w_excl = _shfl_idx_i32(w_incl - wt, warp)
    total = _shfl_idx_i32(w_incl, cutlass.Int32(31))
    return w_excl + iv - val, total


@cute.jit
def _emit_ptr_arrays_set(
    ptr_arrays: cute.Tensor,
    set_idx: cutlass.Int32,
    g: cutlass.Int32,
    num_groups: cutlass.Int32,
    b0_i64: cutlass.Int64,
    base0: cutlass.Int64,
    step0: cutlass.Int64,
    base1: cutlass.Int64,
    step1: cutlass.Int64,
    base2: cutlass.Int64,
    step2: cutlass.Int64,
):
    g_i64 = cutlass.Int64(num_groups)
    off = cutlass.Int64(set_idx) * cutlass.Int64(3) * g_i64 + cutlass.Int64(g)
    ptr_arrays[off] = base0 + b0_i64 * step0
    ptr_arrays[off + g_i64] = base1 + b0_i64 * step1
    ptr_arrays[off + cutlass.Int64(2) * g_i64] = base2 + b0_i64 * step2


@cute.jit
def _block_excl_scan2_256(
    v0: cutlass.Int32,
    v1: cutlass.Int32,
    s_w0: cute.Tensor,
    s_w1: cute.Tensor,
    lane: cutlass.Int32,
    warp: cutlass.Int32,
):
    """Fused two-channel warp-shuffle exclusive scan for 256 threads (8 warps, 3-step scan)."""
    iv0 = _warp_inclusive_scan_i32(v0, lane)
    iv1 = _warp_inclusive_scan_i32(v1, lane)
    if lane == cutlass.Int32(31):
        s_w0[warp] = iv0
        s_w1[warp] = iv1
    cute.arch.barrier()
    wt0 = cutlass.Int32(0)
    wt1 = cutlass.Int32(0)
    if lane < cutlass.Int32(8):
        wt0 = s_w0[lane]
        wt1 = s_w1[lane]
    sync_warp()
    wi0 = wt0
    wi1 = wt1
    for sh in cutlass.range_constexpr(3):
        off = 1 << sh
        u0 = _shfl_up_i32(wi0, cutlass.Int32(off))
        u1 = _shfl_up_i32(wi1, cutlass.Int32(off))
        if lane >= cutlass.Int32(off):
            wi0 = wi0 + u0
            wi1 = wi1 + u1
        sync_warp()
    we0 = _shfl_idx_i32(wi0 - wt0, warp)
    we1 = _shfl_idx_i32(wi1 - wt1, warp)
    tot0 = _shfl_idx_i32(wi0, cutlass.Int32(7))
    tot1 = _shfl_idx_i32(wi1, cutlass.Int32(7))
    return we0 + iv0 - v0, tot0, we1 + iv1 - v1, tot1


@cute.jit
def _block_excl_scan_256(
    val: cutlass.Int32,
    s_wsum: cute.Tensor,
    lane: cutlass.Int32,
    warp: cutlass.Int32,
):
    """Single-channel warp-shuffle exclusive scan for 256 threads (8 warps)."""
    iv = _warp_inclusive_scan_i32(val, lane)
    if lane == cutlass.Int32(31):
        s_wsum[warp] = iv
    cute.arch.barrier()
    wt = cutlass.Int32(0)
    if lane < cutlass.Int32(8):
        wt = s_wsum[lane]
    sync_warp()
    wi = wt
    for sh in cutlass.range_constexpr(3):
        off = 1 << sh
        u = _shfl_up_i32(wi, cutlass.Int32(off))
        if lane >= cutlass.Int32(off):
            wi = wi + u
        sync_warp()
    we = _shfl_idx_i32(wi - wt, warp)
    tot = _shfl_idx_i32(wi, cutlass.Int32(7))
    return we + iv - val, tot


@cute.kernel
def moe_routing_compact_cta256_kernel(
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
    """Low-latency 256-thread compact builder (G <= 256, 4 reg pairs -> zero spill <= 1024)."""
    tidx, _, _ = cute.arch.thread_idx()

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
    s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
    s_wsum_b = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
    s_wsum_a = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
    s_wsum_t = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)

    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)
    topk_u = cutlass.Uint32(topk)
    topk_pow2 = cutlass.Int32(0)
    if (topk_u & (topk_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
        topk_pow2 = cutlass.Int32(1)
    topk_shift = _bfind_u32_glue(topk_u)

    ev = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    rk = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    for k in cutlass.range_constexpr(4):
        idx_k = tidx + cutlass.Int32(k * 256)
        e_k = cutlass.Int32(-1)
        if idx_k < num_pairs:
            eid = topk_ids[idx_k]
            if eid >= cutlass.Int32(0):
                if eid < num_groups:
                    e_k = eid
        ev[k] = e_k
        rk[k] = cutlass.Int32(0)
    cute.arch.barrier()

    for k in cutlass.range_constexpr(4):
        e_k = ev[k]
        if e_k >= cutlass.Int32(0):
            rk[k] = cute.arch.atomic_add(s_cnt.iterator + e_k, cutlass.Int32(1))

    i = tidx + cutlass.Int32(1024)
    while i < num_pairs:
        eid = topk_ids[i]
        valid = cutlass.Int32(0)
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                valid = cutlass.Int32(1)
        if valid != cutlass.Int32(0):
            r_sp = cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
            slot_of_flat[i] = r_sp
        else:
            slot_of_flat[i] = cutlass.Int32(-1)
        i = i + cutlass.Int32(256)
    cute.arch.barrier()

    cnt = cutlass.Int32(0)
    if tidx < num_groups:
        cnt = s_cnt[tidx]
    nb = (cnt + cutlass.Int32(127)) >> cutlass.Int32(7)
    act = cutlass.Int32(0)
    if cnt > cutlass.Int32(0):
        act = cutlass.Int32(1)

    b0, blocks_total, a0, active_total = _block_excl_scan2_256(nb, act, s_wsum_b, s_wsum_a, lane, warp)

    t0 = cutlass.Int32(0)
    tiles_total = cutlass.Int32(0)
    if with_tiles != cutlass.Int32(0):
        nt_i = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
        t0, tiles_total = _block_excl_scan_256(nt_i, s_wsum_t, lane, warp)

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
            if cnt > cutlass.Int32(0):
                slot_to_expert[a0] = tidx
            if tidx >= active_total:
                slot_to_expert[tidx] = cutlass.Int32(-1)
        if with_tiles != cutlass.Int32(0):
            nt = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
            kt = cutlass.Int32(0)
            while kt < nt:
                ti = t0 + kt
                left = cnt - kt * cutlass.Int32(64)
                rr = cutlass.Int32(64)
                if left < cutlass.Int32(64):
                    rr = left
                if ti < tiles_cap:
                    packed_tile = (
                        ((b0 << cutlass.Int32(1)) + kt)
                        | (tidx << cutlass.Int32(14))
                        | ((rr - cutlass.Int32(1)) << cutlass.Int32(24))
                    )
                    slot_tiles[ti] = packed_tile
                kt = kt + cutlass.Int32(1)

    if with_tiles != cutlass.Int32(0):
        tf = tiles_total + tidx
        while tf < tiles_cap:
            slot_tiles[tf] = cutlass.Int32(-1)
            tf = tf + cutlass.Int32(256)
        if tidx == cutlass.Int32(0):
            tt = tiles_total
            if tt > tiles_cap:
                tt = tiles_cap
            slot_tiles[tiles_cap] = tt

    if tidx == cutlass.Int32(0):
        blk0[num_groups] = blocks_total
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)
    cute.arch.barrier()

    for k in cutlass.range_constexpr(4):
        idx_k = tidx + cutlass.Int32(k * 256)
        if idx_k < num_pairs:
            e_k = ev[k]
            if e_k < cutlass.Int32(0):
                slot_of_flat[idx_k] = cutlass.Int32(-1)
            else:
                row_k = (s_blk0[e_k] << cutlass.Int32(7)) + rk[k]
                slot_of_flat[idx_k] = row_k
                if has_row_map != cutlass.Int32(0):
                    row_map[row_k] = _tok_from_pair(idx_k, topk, topk_pow2, topk_shift)
                if has_weights != cutlass.Int32(0):
                    weight_of_slot[row_k] = topk_w[idx_k]

    i2 = tidx + cutlass.Int32(1024)
    while i2 < num_pairs:
        rk2 = slot_of_flat[i2]
        if rk2 >= cutlass.Int32(0):
            e2 = topk_ids[i2]
            row2 = (s_blk0[e2] << cutlass.Int32(7)) + rk2
            slot_of_flat[i2] = row2
            if has_row_map != cutlass.Int32(0):
                row_map[row2] = _tok_from_pair(i2, topk, topk_pow2, topk_shift)
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row2] = topk_w[i2]
        i2 = i2 + cutlass.Int32(256)


@cute.jit
def moe_build_routing_compact_cta256_sm120(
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
    if pdl != cutlass.Int32(0):
        moe_routing_compact_cta256_kernel(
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
            block=[256, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_routing_compact_cta256_kernel(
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
            block=[256, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def moe_routing_compact_cta_kernel(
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
    """General 1024-thread compact routing builder: 8 reg pairs (zero spill <= 8192), all G <= 1024."""
    tidx, _, _ = cute.arch.thread_idx()

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_wsum_b = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_a = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_t = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)

    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)
    topk_u = cutlass.Uint32(topk)
    topk_pow2 = cutlass.Int32(0)
    if (topk_u & (topk_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
        topk_pow2 = cutlass.Int32(1)
    topk_shift = _bfind_u32_glue(topk_u)

    # Prefetch 8 pairs per thread in registers (covers P <= 8192 with ZERO global spill/reload)
    ev = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
    rk = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
    for k in cutlass.range_constexpr(8):
        idx_k = tidx + cutlass.Int32(k * _COMPACT_CTA_THREADS)
        e_k = cutlass.Int32(-1)
        if idx_k < num_pairs:
            eid = topk_ids[idx_k]
            if eid >= cutlass.Int32(0):
                if eid < num_groups:
                    e_k = eid
        ev[k] = e_k
        rk[k] = cutlass.Int32(0)
    cute.arch.barrier()

    for k in cutlass.range_constexpr(8):
        e_k = ev[k]
        if e_k >= cutlass.Int32(0):
            rk[k] = cute.arch.atomic_add(s_cnt.iterator + e_k, cutlass.Int32(1))

    # Remaining pairs beyond 8192: park local rank in slot_of_flat temporarily (zero global scratch)
    i = tidx + cutlass.Int32(8 * _COMPACT_CTA_THREADS)
    while i < num_pairs:
        eid = topk_ids[i]
        valid = cutlass.Int32(0)
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                valid = cutlass.Int32(1)
        if valid != cutlass.Int32(0):
            r_sp = cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
            slot_of_flat[i] = r_sp
        else:
            slot_of_flat[i] = cutlass.Int32(-1)
        i = i + cutlass.Int32(_COMPACT_CTA_THREADS)
    cute.arch.barrier()

    cnt = cutlass.Int32(0)
    if tidx < num_groups:
        cnt = s_cnt[tidx]

    nb = (cnt + cutlass.Int32(127)) >> cutlass.Int32(7)
    act = cutlass.Int32(0)
    if cnt > cutlass.Int32(0):
        act = cutlass.Int32(1)

    b0, blocks_total, a0, active_total = _block_excl_scan2_1024(nb, act, s_wsum_b, s_wsum_a, lane, warp)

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
            if cnt > cutlass.Int32(0):
                slot_to_expert[a0] = tidx
            if tidx >= active_total:
                slot_to_expert[tidx] = cutlass.Int32(-1)
        if with_tiles != cutlass.Int32(0):
            nt = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
            k = cutlass.Int32(0)
            while k < nt:
                ti = t0 + k
                left = cnt - k * cutlass.Int32(64)
                rr = cutlass.Int32(64)
                if left < cutlass.Int32(64):
                    rr = left
                if ti < tiles_cap:
                    packed_tile = (
                        ((b0 << cutlass.Int32(1)) + k)
                        | (tidx << cutlass.Int32(14))
                        | ((rr - cutlass.Int32(1)) << cutlass.Int32(24))
                    )
                    slot_tiles[ti] = packed_tile
                k = k + cutlass.Int32(1)

    if with_tiles != cutlass.Int32(0):
        tf = tiles_total + tidx
        while tf < tiles_cap:
            slot_tiles[tf] = cutlass.Int32(-1)
            tf = tf + cutlass.Int32(_COMPACT_CTA_THREADS)
        if tidx == cutlass.Int32(0):
            tt = tiles_total
            if tt > tiles_cap:
                tt = tiles_cap
            slot_tiles[tiles_cap] = tt

    if tidx == cutlass.Int32(0):
        blk0[num_groups] = blocks_total
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)
    cute.arch.barrier()

    # Place 8 register-cached pairs
    for k in cutlass.range_constexpr(8):
        idx_k = tidx + cutlass.Int32(k * _COMPACT_CTA_THREADS)
        if idx_k < num_pairs:
            e_k = ev[k]
            if e_k < cutlass.Int32(0):
                slot_of_flat[idx_k] = cutlass.Int32(-1)
            else:
                row_k = (s_blk0[e_k] << cutlass.Int32(7)) + rk[k]
                slot_of_flat[idx_k] = row_k
                if has_row_map != cutlass.Int32(0):
                    row_map[row_k] = _tok_from_pair(idx_k, topk, topk_pow2, topk_shift)
                if has_weights != cutlass.Int32(0):
                    weight_of_slot[row_k] = topk_w[idx_k]

    # Place remaining spilled pairs
    i2 = tidx + cutlass.Int32(8 * _COMPACT_CTA_THREADS)
    while i2 < num_pairs:
        rk2 = slot_of_flat[i2]
        if rk2 >= cutlass.Int32(0):
            e2 = topk_ids[i2]
            row2 = (s_blk0[e2] << cutlass.Int32(7)) + rk2
            slot_of_flat[i2] = row2
            if has_row_map != cutlass.Int32(0):
                row_map[row2] = _tok_from_pair(i2, topk, topk_pow2, topk_shift)
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row2] = topk_w[i2]
        i2 = i2 + cutlass.Int32(_COMPACT_CTA_THREADS)


@cute.jit
def moe_build_routing_compact_sm120(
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
    if pdl != cutlass.Int32(0):
        moe_routing_compact_cta_kernel(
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
    else:
        moe_routing_compact_cta_kernel(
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
            use_pdl=False,
        )


@cute.kernel
def moe_routing_compact_cluster_kernel(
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
    """8-CTA Thread-Block Cluster DSMEM compact routing builder (8 reg pairs/thr -> 65536 zero-spill, 0 scratch)."""
    tidx, _, _ = cute.arch.thread_idx()
    crank = _cluster_ctarank()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_base = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_wsum_b = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_a = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)
    s_wsum_t = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)

    lane = tidx & cutlass.Int32(31)
    warp = tidx >> cutlass.Int32(5)
    topk_u = cutlass.Uint32(topk)
    topk_pow2 = cutlass.Int32(0)
    if (topk_u & (topk_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
        topk_pow2 = cutlass.Int32(1)
    topk_shift = _bfind_u32_glue(topk_u)

    if tidx < num_groups:
        s_cnt[tidx] = cutlass.Int32(0)

    i0 = (crank << cutlass.Int32(10)) + tidx
    ev = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
    rk = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
    for k in cutlass.range_constexpr(8):
        idx_k = i0 + cutlass.Int32(k * _COMPACT_CLUSTER_STRIDE)
        e_k = cutlass.Int32(-1)
        if idx_k < num_pairs:
            eid = topk_ids[idx_k]
            if eid >= cutlass.Int32(0):
                if eid < num_groups:
                    e_k = eid
        ev[k] = e_k
        rk[k] = cutlass.Int32(0)
    cute.arch.barrier()

    for k in cutlass.range_constexpr(8):
        e_k = ev[k]
        if e_k >= cutlass.Int32(0):
            rk[k] = cute.arch.atomic_add(s_cnt.iterator + e_k, cutlass.Int32(1))

    # Overflow pairs beyond 65536 (rare): park local rank in slot_of_flat
    i = i0 + cutlass.Int32(8 * _COMPACT_CLUSTER_STRIDE)
    while i < num_pairs:
        eid = topk_ids[i]
        valid = cutlass.Int32(0)
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                valid = cutlass.Int32(1)
        if valid != cutlass.Int32(0):
            r_sp = cute.arch.atomic_add(s_cnt.iterator + eid, cutlass.Int32(1))
            slot_of_flat[i] = r_sp
        else:
            slot_of_flat[i] = cutlass.Int32(-1)
        i = i + cutlass.Int32(_COMPACT_CLUSTER_STRIDE)

    # Cluster-wide sync so every CTA's s_cnt[0..G-1] is complete & visible via DSMEM
    _cluster_arrive()
    _cluster_wait()

    cnt = cutlass.Int32(0)
    my_base = cutlass.Int32(0)
    if tidx < num_groups:
        s_cnt_addr = cutlass.Uint32(s_cnt.iterator.toint()) + cutlass.Uint32(tidx << cutlass.Int32(2))
        for c in cutlass.range_constexpr(8):
            vc = _lds_cluster_i32(_mapa_shared_cluster_u32(s_cnt_addr, cutlass.Uint32(c)))
            if cutlass.Int32(c) < crank:
                my_base = my_base + vc
            cnt = cnt + vc

    # All peer DSMEM reads done; matching _cluster_wait sits at kernel exit so no CTA frees SMEM early
    _cluster_arrive()

    nb = (cnt + cutlass.Int32(127)) >> cutlass.Int32(7)
    act = cutlass.Int32(0)
    if cnt > cutlass.Int32(0):
        act = cutlass.Int32(1)

    b0, blocks_total, a0, active_total = _block_excl_scan2_1024(nb, act, s_wsum_b, s_wsum_a, lane, warp)

    t0 = cutlass.Int32(0)
    tiles_total = cutlass.Int32(0)
    if with_tiles != cutlass.Int32(0):
        nt_i = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
        t0, tiles_total = _block_excl_scan_1024(nt_i, s_wsum_t, lane, warp)

    if tidx < num_groups:
        s_base[tidx] = (b0 << cutlass.Int32(7)) + my_base
        if (tidx & cutlass.Int32(7)) == crank:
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
                if cnt > cutlass.Int32(0):
                    slot_to_expert[a0] = tidx
                if tidx >= active_total:
                    slot_to_expert[tidx] = cutlass.Int32(-1)
            if with_tiles != cutlass.Int32(0):
                nt = (cnt + cutlass.Int32(63)) >> cutlass.Int32(6)
                kt = cutlass.Int32(0)
                while kt < nt:
                    ti = t0 + kt
                    left = cnt - kt * cutlass.Int32(64)
                    rr = cutlass.Int32(64)
                    if left < cutlass.Int32(64):
                        rr = left
                    if ti < tiles_cap:
                        packed_tile = (
                            ((b0 << cutlass.Int32(1)) + kt)
                            | (tidx << cutlass.Int32(14))
                            | ((rr - cutlass.Int32(1)) << cutlass.Int32(24))
                        )
                        slot_tiles[ti] = packed_tile
                    kt = kt + cutlass.Int32(1)

    if with_tiles != cutlass.Int32(0):
        tf = tiles_total + i0
        while tf < tiles_cap:
            slot_tiles[tf] = cutlass.Int32(-1)
            tf = tf + cutlass.Int32(_COMPACT_CLUSTER_STRIDE)
        if crank == cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                tt = tiles_total
                if tt > tiles_cap:
                    tt = tiles_cap
                slot_tiles[tiles_cap] = tt

    if crank == cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            blk0[num_groups] = blocks_total
            if has_slots != cutlass.Int32(0):
                slot_sched[0] = cutlass.Int32(0)
                slot_sched[1] = cutlass.Int32(0)
    cute.arch.barrier()

    # 8x-parallel register-cached scatter
    for k in cutlass.range_constexpr(8):
        idx_k = i0 + cutlass.Int32(k * _COMPACT_CLUSTER_STRIDE)
        if idx_k < num_pairs:
            e_k = ev[k]
            if e_k < cutlass.Int32(0):
                slot_of_flat[idx_k] = cutlass.Int32(-1)
            else:
                row_k = s_base[e_k] + rk[k]
                slot_of_flat[idx_k] = row_k
                if has_row_map != cutlass.Int32(0):
                    row_map[row_k] = _tok_from_pair(idx_k, topk, topk_pow2, topk_shift)
                if has_weights != cutlass.Int32(0):
                    weight_of_slot[row_k] = topk_w[idx_k]

    # Overflow pairs beyond 65536
    i2 = i0 + cutlass.Int32(8 * _COMPACT_CLUSTER_STRIDE)
    while i2 < num_pairs:
        rk2 = slot_of_flat[i2]
        if rk2 >= cutlass.Int32(0):
            e2 = topk_ids[i2]
            row2 = s_base[e2] + rk2
            slot_of_flat[i2] = row2
            if has_row_map != cutlass.Int32(0):
                row_map[row2] = _tok_from_pair(i2, topk, topk_pow2, topk_shift)
            if has_weights != cutlass.Int32(0):
                weight_of_slot[row2] = topk_w[i2]
        i2 = i2 + cutlass.Int32(_COMPACT_CLUSTER_STRIDE)

    _cluster_wait()


@cute.jit
def moe_build_routing_compact_cluster_sm120(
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
    if pdl != cutlass.Int32(0):
        moe_routing_compact_cluster_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            pdl,
        ).launch(
            grid=[_COMPACT_CLUSTER_CTAS, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[_COMPACT_CLUSTER_CTAS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_routing_compact_cluster_kernel(
            topk_ids, topk_w, masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched,
            problem_shapes, ptr_arrays, row_map, weight_of_slot, slot_tiles,
            num_pairs, topk, num_groups, tiles_cap,
            has_slots, has_row_map, has_weights, want_ptrs, with_tiles, num_ps,
            ps_n0, ps_k0, ps_n1, ps_k1, ps_n2, ps_k2, ps_n3, ps_k3,
            pb00, pb01, pb02, pb10, pb11, pb12, pb20, pb21, pb22, pb30, pb31, pb32,
            st00, st01, st02, st10, st11, st12, st20, st21, st22, st30, st31, st32,
            pdl,
        ).launch(
            grid=[_COMPACT_CLUSTER_CTAS, 1, 1],
            block=[_COMPACT_CTA_THREADS, 1, 1],
            cluster=[_COMPACT_CLUSTER_CTAS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
