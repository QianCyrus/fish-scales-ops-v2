"""SM120 contiguous sorted MoE routing and weighted-sum combine."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.common.epilogue import ldg128_nc
from kernels.common.mma_sm120 import f32x2_to_bf16x2
from kernels.common.quant_math import fma_rn_f32x2, unpack_bf16x2_to_f32_pair
from kernels.common.sync import pdl_prologue_gated, sync_warp
from .moe_glue_topk import (
    _MAX_GROUPS,
    _bfind_u32_glue,
    _ldg128_cs,
    _shfl_idx_i32,
    _stg128_cs,
    _warp_inclusive_scan_i32,
)
from .moe_glue_masked import _ROUTING_THREADS

# 4. moe_build_sorted (contiguous sorted routing builder)
# =============================================================================

@cute.kernel
def moe_build_sorted_sm120_kernel(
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
    # Do not release dependents early: routing writes masked_m/blk0/slot_of_flat read pre-wait by GEMM/combine
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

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
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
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
            c = cutlass.Int32(0)
            if e < num_groups:
                c = s_cnt[e]
            padded = cutlass.Int32(0)
            if c > cutlass.Int32(0):
                padded = (c + bm_mask) & (~bm_mask)
            incl = _warp_inclusive_scan_i32(padded, lane)
            if e < num_groups:
                s_off[e] = incl - padded + base
                s_fill[e] = cutlass.Int32(0)
            sync_warp()
            base = base + _shfl_idx_i32(incl, cutlass.Int32(31))
            chunk = chunk + cutlass.Int32(32)
        if lane == cutlass.Int32(0):
            s_p_actual[0] = base
            num_padded_dev[0] = base
    cute.arch.barrier()

    p_actual = s_p_actual[0]
    r_idx = tidx
    while r_idx < p_max:
        r0 = (r_idx // block_m) * block_m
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
        sorted_expert_ids[r_idx] = eid_out
        r_idx = r_idx + cutlass.Int32(_ROUTING_THREADS)

    i2 = tidx
    while i2 < num_pairs:
        eid = topk_ids[i2]
        valid = cutlass.Int32(0)
        if eid >= cutlass.Int32(0):
            if eid < num_groups:
                valid = cutlass.Int32(1)
        if valid != cutlass.Int32(0):
            r = cute.arch.atomic_add(s_fill.iterator + eid, cutlass.Int32(1))
            flat_to_sorted[i2] = s_off[eid] + r
        else:
            flat_to_sorted[i2] = cutlass.Int32(-1)
        i2 = i2 + cutlass.Int32(_ROUTING_THREADS)


@cute.jit
def moe_build_sorted_sm120(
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
        moe_build_sorted_sm120_kernel(
            topk_ids, sorted_expert_ids, flat_to_sorted, num_padded_dev,
            num_pairs, num_groups, block_m, p_max, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[_ROUTING_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_build_sorted_sm120_kernel(
            topk_ids, sorted_expert_ids, flat_to_sorted, num_padded_dev,
            num_pairs, num_groups, block_m, p_max, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[_ROUTING_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 5. moe_combine (weighted sum + optional bias/bias_scale, 8 bf16/thread, fp32 acc)
#    - Pre-PDL-wait routing prefetch (slot_of_flat/topk_w are grandparent-or-older)
#    - 8-way parallel streaming LDG.128.CS + STG.128.CS (preserves hot dn in L2!)
#    - moe_combine_small_sm120 (128 thr, flat, <=64 regs, PDL co-resident with decode FC2)
#    - moe_combine_sm120       (256 thr, strided/flat for M > 128 prefill)
# =============================================================================

_COMBINE_SMALL_THREADS = 128
_COMBINE_LARGE_THREADS = 256


@cute.jit
def _combine_accum_u32x4(
    w: cutlass.Float32,
    u0: cutlass.Uint32,
    u1: cutlass.Uint32,
    u2: cutlass.Uint32,
    u3: cutlass.Uint32,
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    a2: cutlass.Float32,
    a3: cutlass.Float32,
    a4: cutlass.Float32,
    a5: cutlass.Float32,
    a6: cutlass.Float32,
    a7: cutlass.Float32,
):
    f0, f1 = unpack_bf16x2_to_f32_pair(u0)
    f2, f3 = unpack_bf16x2_to_f32_pair(u1)
    f4, f5 = unpack_bf16x2_to_f32_pair(u2)
    f6, f7 = unpack_bf16x2_to_f32_pair(u3)
    a0, a1 = fma_rn_f32x2(w, w, f0, f1, a0, a1)
    a2, a3 = fma_rn_f32x2(w, w, f2, f3, a2, a3)
    a4, a5 = fma_rn_f32x2(w, w, f4, f5, a4, a5)
    a6, a7 = fma_rn_f32x2(w, w, f6, f7, a6, a7)
    return a0, a1, a2, a3, a4, a5, a6, a7


@cute.jit
def _combine_prefetch_routing8(
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    t: cutlass.Int32,
    topk: cutlass.Int32,
    slots: cute.Tensor,
    ws: cute.Tensor,
):
    pair_base = cutlass.Int64(t) * cutlass.Int64(topk)
    for k in cutlass.range_constexpr(8):
        sk = cutlass.Int32(-1)
        wk = cutlass.Float32(0.0)
        if cutlass.Int32(k) < topk:
            sk = slot_of_flat[pair_base + cutlass.Int64(k)]
            wk = topk_w[pair_base + cutlass.Int64(k)]
        slots[k] = sk
        ws[k] = wk


@cute.jit
def _combine_exec_item(
    dn_base: cutlass.Uint64,
    out_base: cutlass.Uint64,
    bias_base: cutlass.Uint64,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    bias_scale: cute.Tensor,
    slots: cute.Tensor,
    ws: cute.Tensor,
    t: cutlass.Int32,
    hv: cutlass.Int32,
    topk: cutlass.Int32,
    h_bytes: cutlass.Int64,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
):
    col_bytes = cutlass.Int64(hv) << cutlass.Int64(4)
    a0 = cutlass.Float32(0.0)
    a1 = cutlass.Float32(0.0)
    a2 = cutlass.Float32(0.0)
    a3 = cutlass.Float32(0.0)
    a4 = cutlass.Float32(0.0)
    a5 = cutlass.Float32(0.0)
    a6 = cutlass.Float32(0.0)
    a7 = cutlass.Float32(0.0)

    if topk <= cutlass.Int32(8):
        u = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(4, 1)), cutlass.Uint32)
        valid_mask = cutlass.Uint32(0)
        for k in cutlass.range_constexpr(8):
            sk = slots[k]
            u[k, 0] = cutlass.Uint32(0)
            u[k, 1] = cutlass.Uint32(0)
            u[k, 2] = cutlass.Uint32(0)
            u[k, 3] = cutlass.Uint32(0)
            if sk >= cutlass.Int32(0):
                valid_mask = valid_mask | cutlass.Uint32(1 << k)
                r0, r1, r2, r3 = _ldg128_cs(dn_base + cutlass.Uint64(cutlass.Int64(sk) * h_bytes + col_bytes))
                u[k, 0] = r0
                u[k, 1] = r1
                u[k, 2] = r2
                u[k, 3] = r3
        for k in cutlass.range_constexpr(8):
            if (valid_mask & cutlass.Uint32(1 << k)) != cutlass.Uint32(0):
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_u32x4(
                    ws[k], u[k, 0], u[k, 1], u[k, 2], u[k, 3],
                    a0, a1, a2, a3, a4, a5, a6, a7,
                )
    else:
        pair_base = cutlass.Int64(t) * cutlass.Int64(topk)
        j = cutlass.Int32(0)
        while j < topk:
            slot = slot_of_flat[pair_base + cutlass.Int64(j)]
            if slot >= cutlass.Int32(0):
                w = topk_w[pair_base + cutlass.Int64(j)]
                u0, u1, u2, u3 = _ldg128_cs(dn_base + cutlass.Uint64(cutlass.Int64(slot) * h_bytes + col_bytes))
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_u32x4(
                    w, u0, u1, u2, u3, a0, a1, a2, a3, a4, a5, a6, a7,
                )
            j = j + cutlass.Int32(1)

    if has_bias != cutlass.Int32(0):
        bs = cutlass.Float32(1.0)
        if has_bias_scale != cutlass.Int32(0):
            bs = bias_scale[t]
        bu0, bu1, bu2, bu3 = ldg128_nc(bias_base + cutlass.Uint64(cutlass.Int64(t) * h_bytes + col_bytes))
        a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_u32x4(
            bs, bu0, bu1, bu2, bu3, a0, a1, a2, a3, a4, a5, a6, a7,
        )

    p0 = f32x2_to_bf16x2(a0, a1)
    p1 = f32x2_to_bf16x2(a2, a3)
    p2 = f32x2_to_bf16x2(a4, a5)
    p3 = f32x2_to_bf16x2(a6, a7)
    _stg128_cs(out_base + cutlass.Uint64(cutlass.Int64(t) * h_bytes + col_bytes), p0, p1, p2, p3)


@cute.jit
def _moe_combine_body(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    pdl: cutlass.Int32,
    THREADS: cutlass.Constexpr[int],
    STRIDED: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    num_hvec = H >> cutlass.Int32(3)  # 8 bf16 = 16 bytes per item
    hv_u = cutlass.Uint32(num_hvec)
    hv_mask = cutlass.Uint64(hv_u - cutlass.Uint32(1))
    hv_pow2 = cutlass.Int32(0)
    if (hv_u & (hv_u - cutlass.Uint32(1))) == cutlass.Uint32(0):
        hv_pow2 = cutlass.Int32(1)
    hv_shift = cutlass.Uint64(_bfind_u32_glue(hv_u))

    total = cutlass.Int64(M) * cutlass.Int64(num_hvec)
    idx = cutlass.Int64(bidx) * cutlass.Int64(THREADS) + cutlass.Int64(tidx)

    # Wait on PDL upstream producer BEFORE reading any routing/expert buffers, then let the dependent launch
    # start (bb8a72c behaviour). Safe before out_i64 is written: a dependent kernel launched with the PDL
    # attribute reads out_i64 only after its own griddepcontrol.wait, which waits for this whole grid to
    # complete and flush; launch_dependents only lets it be scheduled earlier.
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    t0 = cutlass.Int32(0)
    hv0 = cutlass.Int32(0)
    slots = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
    ws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
    if idx < total:
        if hv_pow2 != cutlass.Int32(0):
            idx_u = cutlass.Uint64(idx)
            t0 = cutlass.Int32(idx_u >> hv_shift)
            hv0 = cutlass.Int32(idx_u & hv_mask)
        else:
            t0 = cutlass.Int32(idx // cutlass.Int64(num_hvec))
            hv0 = cutlass.Int32(idx - cutlass.Int64(t0) * cutlass.Int64(num_hvec))
        if topk <= cutlass.Int32(8):
            _combine_prefetch_routing8(slot_of_flat, topk_w, t0, topk, slots, ws)

    dn_base = cutlass.Uint64(dn_i64.iterator.toint())
    out_base = cutlass.Uint64(out_i64.iterator.toint())
    bias_base = cutlass.Uint64(bias_i64.iterator.toint())
    h_bytes = cutlass.Int64(H) << cutlass.Int64(1)

    if idx < total:
        _combine_exec_item(
            dn_base, out_base, bias_base, slot_of_flat, topk_w, bias_scale,
            slots, ws, t0, hv0, topk, h_bytes, has_bias, has_bias_scale,
        )

    if cutlass.const_expr(STRIDED != 0):
        stride = cutlass.Int64(gdim) * cutlass.Int64(THREADS)
        idx = idx + stride
        while idx < total:
            t = cutlass.Int32(0)
            hv = cutlass.Int32(0)
            if hv_pow2 != cutlass.Int32(0):
                idx_u = cutlass.Uint64(idx)
                t = cutlass.Int32(idx_u >> hv_shift)
                hv = cutlass.Int32(idx_u & hv_mask)
            else:
                t = cutlass.Int32(idx // cutlass.Int64(num_hvec))
                hv = cutlass.Int32(idx - cutlass.Int64(t) * cutlass.Int64(num_hvec))
            if topk <= cutlass.Int32(8):
                _combine_prefetch_routing8(slot_of_flat, topk_w, t, topk, slots, ws)
            _combine_exec_item(
                dn_base, out_base, bias_base, slot_of_flat, topk_w, bias_scale,
                slots, ws, t, hv, topk, h_bytes, has_bias, has_bias_scale,
            )
            idx = idx + stride


@cute.kernel
def moe_combine_small_sm120_kernel(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_combine_body(
        dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
        M, topk, H, has_bias, has_bias_scale, pdl,
        _COMBINE_SMALL_THREADS, 0,
    )


@cute.jit
def moe_combine_small_sm120(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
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
    if pdl != cutlass.Int32(0):
        moe_combine_small_sm120_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            M, topk, H, has_bias, has_bias_scale, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SMALL_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_combine_small_sm120_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            M, topk, H, has_bias, has_bias_scale, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SMALL_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.kernel
def moe_combine_sm120_kernel(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_combine_body(
        dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
        M, topk, H, has_bias, has_bias_scale, pdl,
        _COMBINE_LARGE_THREADS, 0,
    )


@cute.jit
def moe_combine_sm120(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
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
    if pdl != cutlass.Int32(0):
        moe_combine_sm120_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            M, topk, H, has_bias, has_bias_scale, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_LARGE_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        moe_combine_sm120_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            M, topk, H, has_bias, has_bias_scale, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_LARGE_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
