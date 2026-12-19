"""SM100 fused router top-k + compact routing (1-CTA & 8-CTA DSMEM)."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.common.quant_math import (
    div_rn_f32,
    fmax_f32,
    mul_rn_f32,
    reduce_max_32lanes,
    u32_as_float,
)
from kernels.common.sync import pdl_launch_dependents_fence, pdl_prologue_gated
from kernels.sm100.quant import _ldg_v2_u32_addr, _ldg_v4_u32_addr
from kernels.sm120.moe_glue import (
    _exp_f32,
    _f16_u16_to_f32,
    _reduce_sum_32lanes,
    _shfl_bfly_i32,
    _shfl_idx_f32,
    _shfl_idx_i32,
    _shfl_idx_u32_local,
    _shfl_up_i32,
    shfl_bfly_f32,
)
from .moe_glue_compact import (
    _block_excl_scan1_256_glue,
    _block_excl_scan3_256_glue,
    _fill_neg1_i32_vec_glue,
    _fill_zero_f32_vec_glue,
)
from .moe_glue_cluster8 import _ld_shared_cluster_i32

# 6. Fused SM100 Router Top-K + Compact Routing (1-CTA & 8-CTA DSMEM Cluster)
#    Eliminates 1 launch + topk_ids HBM roundtrip for E <= 256, E_local <= 256.
#    Supports routed-only (num_se=0) & S7 fused SE (num_se>0), bf16/fp16/fp32,
#    expert_map, shared_gate, padded-token skip (n_valid), and PDL pre-wait.
# =============================================================================
_FUSED_TOPK_THREADS = 256
_FUSED_TOPK_WARPS = 8
_FUSED_CTA_PAIR_CAP = 4096
_FUSED_C8_PAIR_CAP = 2048


@cute.jit
def _u16_to_sort_key(raw_u16: cutlass.Uint32, idx: cutlass.Int32, nan_thresh: cutlass.Uint32, neg_inf_u16: cutlass.Uint32) -> cutlass.Uint32:
    """Biject non-NaN, > -inf BF16/FP16 u16 + expert idx [0..255] into a monotonic u32 max key.

    Higher float value -> higher key; exact ties (including -0.0 vs +0.0) -> lower idx wins.
    NaN and -inf map to 0 (never beat any finite/+inf value).
    """
    abs_u = raw_u16 & cutlass.Uint32(0x7FFF)
    key = cutlass.Uint32(0)
    if abs_u <= nan_thresh and raw_u16 != neg_inf_u16:
        u = cutlass.Uint32(0) if raw_u16 == cutlass.Uint32(0x8000) else raw_u16
        s = (u ^ cutlass.Uint32(0x8000)) if (u & cutlass.Uint32(0x8000)) == cutlass.Uint32(0) else ((~u) & cutlass.Uint32(0xFFFF))
        key = (s << cutlass.Uint32(16)) | cutlass.Uint32(cutlass.Int32(255) - idx)
    return key


@cute.jit
def _u32_max(a: cutlass.Uint32, b: cutlass.Uint32) -> cutlass.Uint32:
    return a if a > b else b


@cute.jit
def _fused_warp_topk_e256(
    logits: cute.Tensor,
    expert_map: cute.Tensor,
    shared_gate: cute.Tensor,
    g_base: cutlass.Uint64,
    ld_elems: cutlass.Int64,
    tok: cutlass.Int32,
    lane: cutlass.Int32,
    E: cutlass.Int32,
    num_groups: cutlass.Int32,
    topk: cutlass.Int32,
    renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    is_f32: cutlass.Constexpr[bool],
):
    """Warp-resident top-k selection for 1 token (E <= 256), bit-faithful to moe_topk_from_logits.

    For BF16/FP16 (is_f32=False), packs (sortable_u16 << 16) | (255 - idx) into a single u32 key:
      - Halves warp-butterfly SHFL instructions (5 vs 10 per top-k iteration)
      - Eliminates tie-break branches via u32 max (VIMNMX)
      - Uses exact-bijection 31-lane LDG.128 + lane-31 boundary load even for odd ld_elems (e.g. E+1=257)
      - Uses 4-step SHFL.BFLY tree reduction for softmax denominator
    """
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))

    if has_shared_gate != cutlass.Int32(0):
        if lane == cutlass.Int32(0):
            lg = cutlass.Float32(0.0)
            if cutlass.const_expr(is_f32):
                lg = logits[tok, E]
            else:
                raw_g = logits[tok, E]
                if is_fp16 != cutlass.Int32(0):
                    lg = _f16_u16_to_f32(raw_g)
                else:
                    lg = u32_as_float(cutlass.Uint32(raw_g) << cutlass.Uint32(16))
            shared_gate[tok] = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) + _exp_f32(-lg))

    my_bv = neg_inf
    my_be = cutlass.Int32(0x7FFFFFFF)
    full_denom = cutlass.Float32(0.0)

    if cutlass.const_expr(is_f32):
        v0 = neg_inf
        v1 = neg_inf
        v2 = neg_inf
        v3 = neg_inf
        v4 = neg_inf
        v5 = neg_inf
        v6 = neg_inf
        v7 = neg_inf
        base_e = lane
        step_e = cutlass.Int32(32)
        row_addr = g_base + cutlass.Uint64((cutlass.Int64(tok) * ld_elems) << cutlass.Int64(2))
        if E == cutlass.Int32(256) and (row_addr & cutlass.Uint64(15)) == cutlass.Uint64(0):
            base_e = lane << cutlass.Int32(3)
            step_e = cutlass.Int32(1)
            a_lane = row_addr + cutlass.Uint64(lane << cutlass.Int32(5))
            u0, u1, u2, u3 = _ldg_v4_u32_addr(a_lane)
            u4, u5, u6, u7 = _ldg_v4_u32_addr(a_lane + cutlass.Uint64(16))
            v0 = u32_as_float(u0)
            v1 = u32_as_float(u1)
            v2 = u32_as_float(u2)
            v3 = u32_as_float(u3)
            v4 = u32_as_float(u4)
            v5 = u32_as_float(u5)
            v6 = u32_as_float(u6)
            v7 = u32_as_float(u7)
        elif E == cutlass.Int32(128) and (row_addr & cutlass.Uint64(15)) == cutlass.Uint64(0):
            base_e = lane << cutlass.Int32(2)
            step_e = cutlass.Int32(1)
            a_lane = row_addr + cutlass.Uint64(lane << cutlass.Int32(4))
            u0, u1, u2, u3 = _ldg_v4_u32_addr(a_lane)
            v0 = u32_as_float(u0)
            v1 = u32_as_float(u1)
            v2 = u32_as_float(u2)
            v3 = u32_as_float(u3)
        else:
            if lane < E:
                v0 = logits[tok, lane]
            if lane + cutlass.Int32(32) < E:
                v1 = logits[tok, lane + cutlass.Int32(32)]
            if lane + cutlass.Int32(64) < E:
                v2 = logits[tok, lane + cutlass.Int32(64)]
            if lane + cutlass.Int32(96) < E:
                v3 = logits[tok, lane + cutlass.Int32(96)]
            if E > cutlass.Int32(128):
                if lane + cutlass.Int32(128) < E:
                    v4 = logits[tok, lane + cutlass.Int32(128)]
                if lane + cutlass.Int32(160) < E:
                    v5 = logits[tok, lane + cutlass.Int32(160)]
                if lane + cutlass.Int32(192) < E:
                    v6 = logits[tok, lane + cutlass.Int32(192)]
                if lane + cutlass.Int32(224) < E:
                    v7 = logits[tok, lane + cutlass.Int32(224)]

        e0 = base_e
        e1 = e0 + step_e
        e2 = e1 + step_e
        e3 = e2 + step_e
        e4 = e3 + step_e
        e5 = e4 + step_e
        e6 = e5 + step_e
        e7 = e6 + step_e

        if renormalize == cutlass.Int32(0):
            rmax = fmax_f32(fmax_f32(v0, v1), fmax_f32(v2, v3))
            if E > cutlass.Int32(128):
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
            if E > cutlass.Int32(128):
                if e4 < E:
                    acc = acc + _exp_f32(v4 - rmax)
                if e5 < E:
                    acc = acc + _exp_f32(v5 - rmax)
                if e6 < E:
                    acc = acc + _exp_f32(v6 - rmax)
                if e7 < E:
                    acc = acc + _exp_f32(v7 - rmax)
            full_denom = _reduce_sum_32lanes(acc)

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
            if E > cutlass.Int32(128):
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
            if E > cutlass.Int32(128):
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
    else:
        # Packed u32 sortable key path for BF16 & FP16
        nan_thresh = cutlass.Uint32(0x7C00) if is_fp16 != cutlass.Int32(0) else cutlass.Uint32(0x7F80)
        neg_inf_u16 = nan_thresh | cutlass.Uint32(0x8000)

        k0 = cutlass.Uint32(0)
        k1 = cutlass.Uint32(0)
        k2 = cutlass.Uint32(0)
        k3 = cutlass.Uint32(0)
        k4 = cutlass.Uint32(0)
        k5 = cutlass.Uint32(0)
        k6 = cutlass.Uint32(0)
        k7 = cutlass.Uint32(0)

        row_addr = g_base + cutlass.Uint64((cutlass.Int64(tok) * ld_elems) << cutlass.Int64(1))
        if E == cutlass.Int32(256) and (row_addr & cutlass.Uint64(15)) == cutlass.Uint64(0):
            be0 = lane << cutlass.Int32(3)
            w0, w1, w2, w3 = _ldg_v4_u32_addr(row_addr + cutlass.Uint64(lane << cutlass.Int32(4)))
            k0 = _u16_to_sort_key(w0 & cutlass.Uint32(0xFFFF), be0, nan_thresh, neg_inf_u16)
            k1 = _u16_to_sort_key(w0 >> cutlass.Uint32(16), be0 + cutlass.Int32(1), nan_thresh, neg_inf_u16)
            k2 = _u16_to_sort_key(w1 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(2), nan_thresh, neg_inf_u16)
            k3 = _u16_to_sort_key(w1 >> cutlass.Uint32(16), be0 + cutlass.Int32(3), nan_thresh, neg_inf_u16)
            k4 = _u16_to_sort_key(w2 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(4), nan_thresh, neg_inf_u16)
            k5 = _u16_to_sort_key(w2 >> cutlass.Uint32(16), be0 + cutlass.Int32(5), nan_thresh, neg_inf_u16)
            k6 = _u16_to_sort_key(w3 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(6), nan_thresh, neg_inf_u16)
            k7 = _u16_to_sort_key(w3 >> cutlass.Uint32(16), be0 + cutlass.Int32(7), nan_thresh, neg_inf_u16)
        elif E == cutlass.Int32(256) and (row_addr & cutlass.Uint64(1)) == cutlass.Uint64(0):
            # Exact-bijection 31-lane aligned LDG.128 + lane-31 8-elem boundary load (handles ld_elems=257!)
            byte_off = cutlass.Int32(row_addr & cutlass.Uint64(15))
            head_bytes = cutlass.Int32(16) - byte_off
            head_elems = head_bytes >> cutlass.Int32(1)
            if lane < cutlass.Int32(31):
                be0 = head_elems + (lane << cutlass.Int32(3))
                aligned_addr = row_addr + cutlass.Uint64(head_bytes) + cutlass.Uint64(lane << cutlass.Int32(4))
                w0, w1, w2, w3 = _ldg_v4_u32_addr(aligned_addr)
                k0 = _u16_to_sort_key(w0 & cutlass.Uint32(0xFFFF), be0, nan_thresh, neg_inf_u16)
                k1 = _u16_to_sort_key(w0 >> cutlass.Uint32(16), be0 + cutlass.Int32(1), nan_thresh, neg_inf_u16)
                k2 = _u16_to_sort_key(w1 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(2), nan_thresh, neg_inf_u16)
                k3 = _u16_to_sort_key(w1 >> cutlass.Uint32(16), be0 + cutlass.Int32(3), nan_thresh, neg_inf_u16)
                k4 = _u16_to_sort_key(w2 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(4), nan_thresh, neg_inf_u16)
                k5 = _u16_to_sort_key(w2 >> cutlass.Uint32(16), be0 + cutlass.Int32(5), nan_thresh, neg_inf_u16)
                k6 = _u16_to_sort_key(w3 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(6), nan_thresh, neg_inf_u16)
                k7 = _u16_to_sort_key(w3 >> cutlass.Uint32(16), be0 + cutlass.Int32(7), nan_thresh, neg_inf_u16)
            else:
                idx0 = cutlass.Int32(0) if cutlass.Int32(0) < head_elems else cutlass.Int32(248)
                idx1 = cutlass.Int32(1) if cutlass.Int32(1) < head_elems else cutlass.Int32(249)
                idx2 = cutlass.Int32(2) if cutlass.Int32(2) < head_elems else cutlass.Int32(250)
                idx3 = cutlass.Int32(3) if cutlass.Int32(3) < head_elems else cutlass.Int32(251)
                idx4 = cutlass.Int32(4) if cutlass.Int32(4) < head_elems else cutlass.Int32(252)
                idx5 = cutlass.Int32(5) if cutlass.Int32(5) < head_elems else cutlass.Int32(253)
                idx6 = cutlass.Int32(6) if cutlass.Int32(6) < head_elems else cutlass.Int32(254)
                idx7 = cutlass.Int32(7) if cutlass.Int32(7) < head_elems else cutlass.Int32(255)
                k0 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx0]), idx0, nan_thresh, neg_inf_u16)
                k1 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx1]), idx1, nan_thresh, neg_inf_u16)
                k2 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx2]), idx2, nan_thresh, neg_inf_u16)
                k3 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx3]), idx3, nan_thresh, neg_inf_u16)
                k4 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx4]), idx4, nan_thresh, neg_inf_u16)
                k5 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx5]), idx5, nan_thresh, neg_inf_u16)
                k6 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx6]), idx6, nan_thresh, neg_inf_u16)
                k7 = _u16_to_sort_key(cutlass.Uint32(logits[tok, idx7]), idx7, nan_thresh, neg_inf_u16)
        elif E == cutlass.Int32(128) and (row_addr & cutlass.Uint64(7)) == cutlass.Uint64(0):
            be0 = lane << cutlass.Int32(2)
            w0, w1 = _ldg_v2_u32_addr(row_addr + cutlass.Uint64(lane << cutlass.Int32(3)))
            k0 = _u16_to_sort_key(w0 & cutlass.Uint32(0xFFFF), be0, nan_thresh, neg_inf_u16)
            k1 = _u16_to_sort_key(w0 >> cutlass.Uint32(16), be0 + cutlass.Int32(1), nan_thresh, neg_inf_u16)
            k2 = _u16_to_sort_key(w1 & cutlass.Uint32(0xFFFF), be0 + cutlass.Int32(2), nan_thresh, neg_inf_u16)
            k3 = _u16_to_sort_key(w1 >> cutlass.Uint32(16), be0 + cutlass.Int32(3), nan_thresh, neg_inf_u16)
        else:
            if lane < E:
                k0 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane]), lane, nan_thresh, neg_inf_u16)
            if lane + cutlass.Int32(32) < E:
                k1 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(32)]), lane + cutlass.Int32(32), nan_thresh, neg_inf_u16)
            if lane + cutlass.Int32(64) < E:
                k2 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(64)]), lane + cutlass.Int32(64), nan_thresh, neg_inf_u16)
            if lane + cutlass.Int32(96) < E:
                k3 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(96)]), lane + cutlass.Int32(96), nan_thresh, neg_inf_u16)
            if E > cutlass.Int32(128):
                if lane + cutlass.Int32(128) < E:
                    k4 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(128)]), lane + cutlass.Int32(128), nan_thresh, neg_inf_u16)
                if lane + cutlass.Int32(160) < E:
                    k5 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(160)]), lane + cutlass.Int32(160), nan_thresh, neg_inf_u16)
                if lane + cutlass.Int32(192) < E:
                    k6 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(192)]), lane + cutlass.Int32(192), nan_thresh, neg_inf_u16)
                if lane + cutlass.Int32(224) < E:
                    k7 = _u16_to_sort_key(cutlass.Uint32(logits[tok, lane + cutlass.Int32(224)]), lane + cutlass.Int32(224), nan_thresh, neg_inf_u16)

        if renormalize == cutlass.Int32(0):
            # Cold path: compute full softmax denominator over all E logits
            km = _u32_max(_u32_max(k0, k1), _u32_max(k2, k3))
            if E > cutlass.Int32(128):
                km = _u32_max(km, _u32_max(_u32_max(k4, k5), _u32_max(k6, k7)))
            for s_off in cutlass.range_constexpr(5):
                d = 16 >> s_off
                ok = cutlass.Uint32(_shfl_bfly_i32(cutlass.Int32(km), cutlass.Int32(d)))
                km = _u32_max(km, ok)
            rmax = neg_inf
            if km != cutlass.Uint32(0):
                sm = km >> cutlass.Uint32(16)
                rm_u16 = (sm ^ cutlass.Uint32(0x8000)) if (sm & cutlass.Uint32(0x8000)) != cutlass.Uint32(0) else ((~sm) & cutlass.Uint32(0xFFFF))
                if is_fp16 != cutlass.Int32(0):
                    rmax = _f16_u16_to_f32(cutlass.Uint16(rm_u16))
                else:
                    rmax = u32_as_float(rm_u16 << cutlass.Uint32(16))
            acc = cutlass.Float32(0.0)
            c_idx = lane
            while c_idx < E:
                raw_c = logits[tok, c_idx]
                vc = _f16_u16_to_f32(raw_c) if is_fp16 != cutlass.Int32(0) else u32_as_float(cutlass.Uint32(raw_c) << cutlass.Uint32(16))
                acc = acc + _exp_f32(vc - rmax)
                c_idx = c_idx + cutlass.Int32(32)
            full_denom = _reduce_sum_32lanes(acc)

        my_bk = cutlass.Uint32(0)
        j = cutlass.Int32(0)
        while j < topk:
            bk = _u32_max(_u32_max(k0, k1), _u32_max(k2, k3))
            if E > cutlass.Int32(128):
                bk = _u32_max(bk, _u32_max(_u32_max(k4, k5), _u32_max(k6, k7)))
            for s_off in cutlass.range_constexpr(5):
                d = 16 >> s_off
                ok = cutlass.Uint32(_shfl_bfly_i32(cutlass.Int32(bk), cutlass.Int32(d)))
                bk = _u32_max(bk, ok)

            if k0 == bk:
                k0 = cutlass.Uint32(0)
            if k1 == bk:
                k1 = cutlass.Uint32(0)
            if k2 == bk:
                k2 = cutlass.Uint32(0)
            if k3 == bk:
                k3 = cutlass.Uint32(0)
            if E > cutlass.Int32(128):
                if k4 == bk:
                    k4 = cutlass.Uint32(0)
                if k5 == bk:
                    k5 = cutlass.Uint32(0)
                if k6 == bk:
                    k6 = cutlass.Uint32(0)
                if k7 == bk:
                    k7 = cutlass.Uint32(0)

            if lane == j:
                my_bk = bk
            j = j + cutlass.Int32(1)

        if lane < topk and my_bk != cutlass.Uint32(0):
            my_be = cutlass.Int32(255) - cutlass.Int32(my_bk & cutlass.Uint32(0xFF))
            sb = my_bk >> cutlass.Uint32(16)
            raw_win = (sb ^ cutlass.Uint32(0x8000)) if (sb & cutlass.Uint32(0x8000)) != cutlass.Uint32(0) else ((~sb) & cutlass.Uint32(0xFFFF))
            if is_fp16 != cutlass.Int32(0):
                my_bv = _f16_u16_to_f32(cutlass.Uint16(raw_win))
            else:
                my_bv = u32_as_float(raw_win << cutlass.Uint32(16))

    shift = _shfl_idx_f32(my_bv, cutlass.Int32(0))
    my_ex = cutlass.Float32(0.0)
    if lane < topk:
        my_ex = _exp_f32(my_bv - shift)

    denom = full_denom
    if renormalize != cutlass.Int32(0):
        # 4-step parallel SHFL.BFLY tree sum over lanes 0..15 (topk <= 16; lanes >= topk hold 0.0)
        denom = my_ex
        denom = denom + shfl_bfly_f32(denom, cutlass.Int32(1))
        denom = denom + shfl_bfly_f32(denom, cutlass.Int32(2))
        denom = denom + shfl_bfly_f32(denom, cutlass.Int32(4))
        denom = denom + shfl_bfly_f32(denom, cutlass.Int32(8))
    inv = div_rn_f32(cutlass.Float32(1.0), denom)
    my_w = mul_rn_f32(my_ex, inv)

    mapped_e = my_be
    if lane < topk and has_expert_map != cutlass.Int32(0) and my_be < E:
        mapped_e = expert_map[my_be]
    local_e = mapped_e if (lane < topk and mapped_e >= cutlass.Int32(0) and mapped_e < num_groups) else cutlass.Int32(-1)
    return local_e, mapped_e, my_w

@cute.jit
def _emit_fused_routing_meta_256(
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    slot_tiles: cute.Tensor,
    tidx: cutlass.Int32,
    cnt: cutlass.Int32,
    b0: cutlass.Int32,
    a0: cutlass.Int32,
    t0: cutlass.Int32,
    nb: cutlass.Int32,
    nt_i: cutlass.Int32,
    active_total: cutlass.Int32,
    blocks_total: cutlass.Int32,
    tiles_total: cutlass.Int32,
    num_groups: cutlass.Int32,
    num_se: cutlass.Int32,
    n_se: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    has_slots: cutlass.Int32,
    with_tiles: cutlass.Int32,
):
    """Emit SM100 compact routing metadata + optional virtual shared experts E..E+S-1."""
    G_eff = num_groups + num_se
    nb_se = ((n_se + cutlass.Int32(127)) >> cutlass.Int32(7)) if num_se > cutlass.Int32(0) else cutlass.Int32(0)
    nt_se = (
        ((n_se + cutlass.Int32(63)) >> cutlass.Int32(6))
        if (num_se > cutlass.Int32(0) and with_tiles != cutlass.Int32(0))
        else cutlass.Int32(0)
    )
    act_se = num_se if (num_se > cutlass.Int32(0) and n_se > cutlass.Int32(0)) else cutlass.Int32(0)
    active_all = active_total + act_se
    blocks_all = blocks_total + num_se * nb_se
    tiles_all = tiles_total + num_se * nt_se

    if tidx < num_groups:
        masked_m[tidx] = cnt
        blk0[tidx] = b0
        if has_slots != cutlass.Int32(0):
            slot_sched[cutlass.Int32(2) + tidx] = cutlass.Int32(0)
            if cnt > cutlass.Int32(0):
                c_clamp = cnt if cnt < cutlass.Int32(0xFFFF) else cutlass.Int32(0xFFFF)
                slot_to_expert[a0] = tidx
                slot_sched[cutlass.Int32(2) + G_eff + a0] = tidx | (c_clamp << cutlass.Int32(16))
            if tidx >= active_all:
                slot_to_expert[tidx] = cutlass.Int32(-1)
                slot_sched[cutlass.Int32(2) + G_eff + tidx] = cutlass.Int32(-1)
        if with_tiles != cutlass.Int32(0) and cnt > cutlass.Int32(0):
            if nt_i == cutlass.Int32(1):
                if t0 < tiles_cap:
                    slot_tiles[t0] = (b0 << cutlass.Int32(1)) | (tidx << cutlass.Int32(14)) | ((cnt - cutlass.Int32(1)) << cutlass.Int32(24))
                if has_slots != cutlass.Int32(0):
                    slot_sched[cutlass.Int32(2) + (G_eff << cutlass.Int32(1)) + b0] = cutlass.Int32(1) << cutlass.Int32(20)
            else:
                k = cutlass.Int32(0)
                while k < nt_i:
                    ti = t0 + k
                    left = cnt - (k << cutlass.Int32(6))
                    rr = left if left < cutlass.Int32(64) else cutlass.Int32(64)
                    if ti < tiles_cap:
                        slot_tiles[ti] = (
                            ((b0 << cutlass.Int32(1)) + k)
                            | (tidx << cutlass.Int32(14))
                            | ((rr - cutlass.Int32(1)) << cutlass.Int32(24))
                        )
                    k = k + cutlass.Int32(1)
                if has_slots != cutlass.Int32(0):
                    blk_base = cutlass.Int32(2) + (G_eff << cutlass.Int32(1))
                    bl = cutlass.Int32(0)
                    while bl < nb:
                        rem_b = cnt - (bl << cutlass.Int32(7))
                        h = cutlass.Int32(2) if rem_b > cutlass.Int32(64) else cutlass.Int32(1)
                        slot_sched[blk_base + b0 + bl] = h << cutlass.Int32(20)
                        bl = bl + cutlass.Int32(1)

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
            s = s + cutlass.Int32(_FUSED_TOPK_THREADS)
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
                idx_t = idx_t + cutlass.Int32(_FUSED_TOPK_THREADS)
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
                    idx_b = idx_b + cutlass.Int32(_FUSED_TOPK_THREADS)

    if with_tiles != cutlass.Int32(0):
        tf = tiles_all + tidx
        while tf < tiles_cap:
            slot_tiles[tf] = cutlass.Int32(-1)
            tf = tf + cutlass.Int32(_FUSED_TOPK_THREADS)
        if tidx == cutlass.Int32(0):
            tt = tiles_cap if tiles_all > tiles_cap else tiles_all
            slot_tiles[tiles_cap] = tt

    if tidx == cutlass.Int32(0):
        blk0[G_eff] = blocks_all
        if has_slots != cutlass.Int32(0):
            slot_sched[0] = cutlass.Int32(0)
            slot_sched[1] = cutlass.Int32(0)


def _make_topk_routing_cta_sm100(is_f32: bool):
    @cute.kernel
    def _kernel(
        logits: cute.Tensor,
        n_valid: cute.Tensor,
        expert_map: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        shared_gate: cute.Tensor,
        masked_m: cute.Tensor,
        blk0: cute.Tensor,
        slot_of_flat: cute.Tensor,
        slot_to_expert: cute.Tensor,
        slot_sched: cute.Tensor,
        slot_tiles: cute.Tensor,
        M: cutlass.Int32,
        E: cutlass.Int32,
        num_groups: cutlass.Int32,
        topk: cutlass.Int32,
        tiles_cap: cutlass.Int32,
        renormalize: cutlass.Int32,
        is_fp16: cutlass.Int32,
        has_n_valid: cutlass.Int32,
        has_expert_map: cutlass.Int32,
        has_shared_gate: cutlass.Int32,
        has_slots: cutlass.Int32,
        with_tiles: cutlass.Int32,
        write_topk_ids: cutlass.Int32,
        num_se: cutlass.Int32,
        pdl: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
        s_bits = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((8,)), byte_alignment=16)
        s_gt64 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=16)
        s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
        s_w0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_w1 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_w2 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_pair = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_FUSED_CTA_PAIR_CAP,)), byte_alignment=16)

        # Pre-PDL SMEM zeroing (overlaps prior router GEMM tail!)
        if tidx < num_groups:
            s_cnt[tidx] = cutlass.Int32(0)
        if tidx < cutlass.Int32(8):
            s_bits[tidx] = cutlass.Uint32(0)
        if tidx == cutlass.Int32(0):
            s_gt64[0] = cutlass.Int32(0)

        pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))
        cute.arch.barrier()

        lane = tidx & cutlass.Int32(31)
        warp = tidx >> cutlass.Int32(5)

        n_live_tok = M
        if has_n_valid != cutlass.Int32(0):
            nv = n_valid[0]
            if nv < cutlass.Int32(0):
                nv = cutlass.Int32(0)
            if nv < n_live_tok:
                n_live_tok = nv
        num_pairs = M * topk
        active_pairs = n_live_tok * topk
        n_se = n_live_tok if num_se > cutlass.Int32(0) else cutlass.Int32(0)

        g_base = cutlass.Uint64(logits.iterator.toint())
        ld_elems = cutlass.Int64(logits.stride[0])

        my_pk0 = cutlass.Int32(-1)

        tok = warp
        while tok < n_live_tok:
            local_e, mapped_e, my_w = _fused_warp_topk_e256(
                logits, expert_map, shared_gate, g_base, ld_elems,
                tok, lane, E, num_groups, topk, renormalize, is_fp16,
                has_expert_map, has_shared_gate, is_f32,
            )
            if lane < topk:
                p_idx = tok * topk + lane
                topk_w[p_idx] = my_w
                if write_topk_ids != cutlass.Int32(0):
                    topk_ids[p_idx] = mapped_e
                rk = cutlass.Int32(0)
                if local_e >= cutlass.Int32(0):
                    rk = cute.arch.atomic_add(s_cnt.iterator + local_e, cutlass.Int32(1))
                    if rk == cutlass.Int32(0):
                        cute.arch.atomic_or(
                            s_bits.iterator + (local_e >> cutlass.Int32(5)),
                            cutlass.Uint32(1) << cutlass.Uint32(local_e & cutlass.Int32(31)),
                        )
                    elif rk == cutlass.Int32(64):
                        s_gt64[0] = cutlass.Int32(1)
                if tok < cutlass.Int32(_FUSED_TOPK_WARPS):
                    my_pk0 = ((rk << cutlass.Int32(8)) | local_e) if local_e >= cutlass.Int32(0) else cutlass.Int32(-1)
                else:
                    s_idx = (tok - cutlass.Int32(_FUSED_TOPK_WARPS)) * topk + lane
                    if s_idx < cutlass.Int32(_FUSED_CTA_PAIR_CAP):
                        if local_e >= cutlass.Int32(0):
                            s_pair[s_idx] = (rk << cutlass.Int32(8)) | local_e
                        else:
                            s_pair[s_idx] = cutlass.Int32(-1)
            tok = tok + cutlass.Int32(_FUSED_TOPK_WARPS)
        cute.arch.barrier()
        if pdl != cutlass.Int32(0) and tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()

        cnt = s_cnt[tidx] if tidx < num_groups else cutlass.Int32(0)
        b0 = cutlass.Int32(0)
        a0 = cutlass.Int32(0)
        t0 = cutlass.Int32(0)
        nb = cutlass.Int32(0)
        nt_i = cutlass.Int32(0)
        blocks_total = cutlass.Int32(0)
        active_total = cutlass.Int32(0)
        tiles_total = cutlass.Int32(0)

        if s_gt64[0] == cutlass.Int32(0):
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
            active_total = _shfl_idx_i32(incl, num_words - cutlass.Int32(1))
            blocks_total = active_total
            tiles_total = active_total if with_tiles != cutlass.Int32(0) else cutlass.Int32(0)

            # Register-resident scatter for tokens [0 .. min(8, n_live_tok))
            my_e0 = (my_pk0 & cutlass.Int32(0xFF)) if my_pk0 >= cutlass.Int32(0) else cutlass.Int32(-1)
            my_rk0 = (my_pk0 >> cutlass.Int32(8)) if my_pk0 >= cutlass.Int32(0) else cutlass.Int32(0)
            ew0 = (my_e0 >> cutlass.Int32(5)) if my_e0 >= cutlass.Int32(0) else cutlass.Int32(0)
            w_e0 = _shfl_idx_u32_local(word, ew0)
            ex_e0 = _shfl_idx_i32(excl, ew0)
            if warp < n_live_tok and lane < topk:
                p0 = warp * topk + lane
                if my_e0 < cutlass.Int32(0):
                    slot_of_flat[p0] = cutlass.Int32(-1)
                else:
                    bm0 = (cutlass.Uint32(1) << cutlass.Uint32(my_e0 & cutlass.Int32(31))) - cutlass.Uint32(1)
                    slot_of_flat[p0] = ((ex_e0 + cutlass.Int32(cute.arch.popc(w_e0 & bm0))) << cutlass.Int32(7)) + my_rk0

            # SMEM-cached scatter for tokens [8 .. n_live_tok)
            if n_live_tok > cutlass.Int32(_FUSED_TOPK_WARPS):
                n_extra = (n_live_tok - cutlass.Int32(_FUSED_TOPK_WARPS)) * topk
                base_p = cutlass.Int32(_FUSED_TOPK_WARPS) * topk
                n_it = (n_extra + cutlass.Int32(255)) >> cutlass.Int32(8)
                it = cutlass.Int32(0)
                while it < n_it:
                    si = (it << cutlass.Int32(8)) + tidx
                    pk = s_pair[si] if si < n_extra else cutlass.Int32(-1)
                    eh = (pk & cutlass.Int32(0xFF)) if pk >= cutlass.Int32(0) else cutlass.Int32(-1)
                    rkh = (pk >> cutlass.Int32(8)) if pk >= cutlass.Int32(0) else cutlass.Int32(0)
                    ewh = (eh >> cutlass.Int32(5)) if eh >= cutlass.Int32(0) else cutlass.Int32(0)
                    w_eh = _shfl_idx_u32_local(word, ewh)
                    ex_eh = _shfl_idx_i32(excl, ewh)
                    if si < n_extra:
                        if eh < cutlass.Int32(0):
                            slot_of_flat[base_p + si] = cutlass.Int32(-1)
                        else:
                            bmh = (cutlass.Uint32(1) << cutlass.Uint32(eh & cutlass.Int32(31))) - cutlass.Uint32(1)
                            slot_of_flat[base_p + si] = ((ex_eh + cutlass.Int32(cute.arch.popc(w_eh & bmh))) << cutlass.Int32(7)) + rkh
                    it = it + cutlass.Int32(1)

            word_g = _shfl_idx_u32_local(word, warp)
            excl_g = _shfl_idx_i32(excl, warp)
            bm_g = (cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1)
            b0 = excl_g + cutlass.Int32(cute.arch.popc(word_g & bm_g))
            nb = cutlass.Int32(1) if cnt > cutlass.Int32(0) else cutlass.Int32(0)
            nt_i = nb if with_tiles != cutlass.Int32(0) else cutlass.Int32(0)
            a0 = b0
            t0 = b0
        else:
            nb = (cnt + cutlass.Int32(127)) >> cutlass.Int32(7)
            act = cutlass.Int32(1) if cnt > cutlass.Int32(0) else cutlass.Int32(0)
            nt_i = ((cnt + cutlass.Int32(63)) >> cutlass.Int32(6)) if with_tiles != cutlass.Int32(0) else cutlass.Int32(0)
            b0, blocks_total, a0, active_total, t0, tiles_total = _block_excl_scan3_256_glue(
                nb, act, nt_i, s_w0, s_w1, s_w2, lane, warp,
            )
            if tidx < num_groups:
                s_blk0[tidx] = b0
            cute.arch.barrier()

            if warp < n_live_tok and lane < topk:
                p0 = warp * topk + lane
                if my_pk0 < cutlass.Int32(0):
                    slot_of_flat[p0] = cutlass.Int32(-1)
                else:
                    slot_of_flat[p0] = (s_blk0[my_pk0 & cutlass.Int32(0xFF)] << cutlass.Int32(7)) + (my_pk0 >> cutlass.Int32(8))

            if n_live_tok > cutlass.Int32(_FUSED_TOPK_WARPS):
                n_extra = (n_live_tok - cutlass.Int32(_FUSED_TOPK_WARPS)) * topk
                base_p = cutlass.Int32(_FUSED_TOPK_WARPS) * topk
                si = tidx
                while si < n_extra:
                    pk = s_pair[si]
                    if pk < cutlass.Int32(0):
                        slot_of_flat[base_p + si] = cutlass.Int32(-1)
                    else:
                        eh = pk & cutlass.Int32(0xFF)
                        rkh = pk >> cutlass.Int32(8)
                        slot_of_flat[base_p + si] = (s_blk0[eh] << cutlass.Int32(7)) + rkh
                    si = si + cutlass.Int32(_FUSED_TOPK_THREADS)

        # Padded tail fills (disjoint vectorized STG.128, initcheck clean!)
        if active_pairs < num_pairs:
            _fill_neg1_i32_vec_glue(slot_of_flat, active_pairs, num_pairs, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))
            _fill_zero_f32_vec_glue(topk_w, active_pairs, num_pairs, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))
            if write_topk_ids != cutlass.Int32(0):
                sid = expert_map[E] if has_expert_map != cutlass.Int32(0) else E
                ip = active_pairs + tidx
                while ip < num_pairs:
                    topk_ids[ip] = sid
                    ip = ip + cutlass.Int32(_FUSED_TOPK_THREADS)
        if has_shared_gate != cutlass.Int32(0) and n_live_tok < M:
            _fill_zero_f32_vec_glue(shared_gate, n_live_tok, M, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))

        _emit_fused_routing_meta_256(
            masked_m, blk0, slot_to_expert, slot_sched, slot_tiles,
            tidx, cnt, b0, a0, t0, nb, nt_i,
            active_total, blocks_total, tiles_total,
            num_groups, num_se, n_se, tiles_cap, has_slots, with_tiles,
        )

    return _kernel


def _make_topk_routing_cluster8_sm100(is_f32: bool):
    @cute.kernel
    def _kernel(
        logits: cute.Tensor,
        n_valid: cute.Tensor,
        expert_map: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        shared_gate: cute.Tensor,
        masked_m: cute.Tensor,
        blk0: cute.Tensor,
        slot_of_flat: cute.Tensor,
        slot_to_expert: cute.Tensor,
        slot_sched: cute.Tensor,
        slot_tiles: cute.Tensor,
        M: cutlass.Int32,
        E: cutlass.Int32,
        num_groups: cutlass.Int32,
        topk: cutlass.Int32,
        tiles_cap: cutlass.Int32,
        renormalize: cutlass.Int32,
        is_fp16: cutlass.Int32,
        has_n_valid: cutlass.Int32,
        has_expert_map: cutlass.Int32,
        has_shared_gate: cutlass.Int32,
        has_slots: cutlass.Int32,
        with_tiles: cutlass.Int32,
        write_topk_ids: cutlass.Int32,
        num_se: cutlass.Int32,
        pdl: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        rank, _, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
        s_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
        s_blk0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
        s_w0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_w1 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_w2 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
        s_pair = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_FUSED_C8_PAIR_CAP,)), byte_alignment=16)

        # Pre-PDL SMEM zeroing
        if tidx < num_groups:
            s_cnt[tidx] = cutlass.Int32(0)

        pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))
        cute.arch.barrier()

        lane = tidx & cutlass.Int32(31)
        warp = tidx >> cutlass.Int32(5)

        n_live_tok = M
        if has_n_valid != cutlass.Int32(0):
            nv = n_valid[0]
            if nv < cutlass.Int32(0):
                nv = cutlass.Int32(0)
            if nv < n_live_tok:
                n_live_tok = nv
        num_pairs = M * topk
        active_pairs = n_live_tok * topk
        n_se = n_live_tok if num_se > cutlass.Int32(0) else cutlass.Int32(0)

        tok_chunk = (n_live_tok + cutlass.Int32(7)) >> cutlass.Int32(3)
        tok_start = rank * tok_chunk
        tok_end = tok_start + tok_chunk
        if tok_end > n_live_tok:
            tok_end = n_live_tok

        g_base = cutlass.Uint64(logits.iterator.toint())
        ld_elems = cutlass.Int64(logits.stride[0])

        tok = tok_start + warp
        while tok < tok_end:
            local_e, mapped_e, my_w = _fused_warp_topk_e256(
                logits, expert_map, shared_gate, g_base, ld_elems,
                tok, lane, E, num_groups, topk, renormalize, is_fp16,
                has_expert_map, has_shared_gate, is_f32,
            )
            if lane < topk:
                p_global = tok * topk + lane
                p_local = (tok - tok_start) * topk + lane
                topk_w[p_global] = my_w
                if write_topk_ids != cutlass.Int32(0):
                    topk_ids[p_global] = mapped_e
                if local_e >= cutlass.Int32(0):
                    rk = cute.arch.atomic_add(s_cnt.iterator + local_e, cutlass.Int32(1))
                    if p_local < cutlass.Int32(_FUSED_C8_PAIR_CAP):
                        s_pair[p_local] = (rk << cutlass.Int32(8)) | local_e
                else:
                    if p_local < cutlass.Int32(_FUSED_C8_PAIR_CAP):
                        s_pair[p_local] = cutlass.Int32(-1)
            tok = tok + cutlass.Int32(_FUSED_TOPK_WARPS)

        cute.arch.barrier()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if pdl != cutlass.Int32(0) and rank == cutlass.Int32(0) and tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()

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
        if rank == cutlass.Int32(0):
            act = cutlass.Int32(1) if (tidx < num_groups and cnt > cutlass.Int32(0)) else cutlass.Int32(0)
            nt_i = ((cnt + cutlass.Int32(63)) >> cutlass.Int32(6)) if (tidx < num_groups and with_tiles != cutlass.Int32(0)) else cutlass.Int32(0)
            b0, blocks_total, a0, active_total, t0, tiles_total = _block_excl_scan3_256_glue(
                nb, act, nt_i, s_w0, s_w1, s_w2, lane, warp,
            )
            if tidx < num_groups:
                s_blk0[tidx] = b0
            _emit_fused_routing_meta_256(
                masked_m, blk0, slot_to_expert, slot_sched, slot_tiles,
                tidx, cnt, b0, a0, t0, nb, nt_i,
                active_total, blocks_total, tiles_total,
                num_groups, num_se, n_se, tiles_cap, has_slots, with_tiles,
            )
        else:
            b0, _ = _block_excl_scan1_256_glue(nb, s_w0, lane, warp)
            if tidx < num_groups:
                s_blk0[tidx] = b0
        cute.arch.barrier()

        if tok_start < tok_end:
            n_local_pairs = (tok_end - tok_start) * topk
            base_g = tok_start * topk
            pl = tidx
            while pl < n_local_pairs:
                pk = s_pair[pl]
                if pk < cutlass.Int32(0):
                    slot_of_flat[base_g + pl] = cutlass.Int32(-1)
                else:
                    eh = pk & cutlass.Int32(0xFF)
                    rkh = pk >> cutlass.Int32(8)
                    slot_of_flat[base_g + pl] = (s_blk0[eh] << cutlass.Int32(7)) + s_off[eh] + rkh
                pl = pl + cutlass.Int32(_FUSED_TOPK_THREADS)

        if active_pairs < num_pairs:
            p_cnt = num_pairs - active_pairs
            p_chunk = (p_cnt + cutlass.Int32(7)) >> cutlass.Int32(3)
            p_start = active_pairs + rank * p_chunk
            p_end = p_start + p_chunk
            if p_end > num_pairs:
                p_end = num_pairs
            _fill_neg1_i32_vec_glue(slot_of_flat, p_start, p_end, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))
            _fill_zero_f32_vec_glue(topk_w, p_start, p_end, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))
            if write_topk_ids != cutlass.Int32(0):
                sid = expert_map[E] if has_expert_map != cutlass.Int32(0) else E
                ip = p_start + tidx
                while ip < p_end:
                    topk_ids[ip] = sid
                    ip = ip + cutlass.Int32(_FUSED_TOPK_THREADS)

        if has_shared_gate != cutlass.Int32(0) and n_live_tok < M:
            g_cnt = M - n_live_tok
            g_chunk = (g_cnt + cutlass.Int32(7)) >> cutlass.Int32(3)
            g_start = n_live_tok + rank * g_chunk
            g_end = g_start + g_chunk
            if g_end > M:
                g_end = M
            _fill_zero_f32_vec_glue(shared_gate, g_start, g_end, tidx, cutlass.Int32(_FUSED_TOPK_THREADS))

        cute.arch.cluster_wait()

    return _kernel


_moe_topk_routing_cta_u16_sm100_k = _make_topk_routing_cta_sm100(False)
_moe_topk_routing_cta_f32_sm100_k = _make_topk_routing_cta_sm100(True)
_moe_topk_routing_cluster8_u16_sm100_k = _make_topk_routing_cluster8_sm100(False)
_moe_topk_routing_cluster8_f32_sm100_k = _make_topk_routing_cluster8_sm100(True)


@cute.jit
def moe_topk_routing_compact_cta_u16_sm100(
    logits_u16: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    slot_tiles: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    num_groups: cutlass.Int32,
    topk: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    has_slots: cutlass.Int32,
    with_tiles: cutlass.Int32,
    write_topk_ids: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_routing_cta_u16_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, is_fp16,
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[1, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_routing_cta_u16_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, is_fp16,
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[1, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_routing_compact_cta_f32_sm100(
    logits_f32: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    slot_tiles: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    num_groups: cutlass.Int32,
    topk: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    renormalize: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    has_slots: cutlass.Int32,
    with_tiles: cutlass.Int32,
    write_topk_ids: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_routing_cta_f32_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, cutlass.Int32(0),
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[1, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_routing_cta_f32_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, cutlass.Int32(0),
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[1, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_routing_compact_cluster8_u16_sm100(
    logits_u16: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    slot_tiles: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    num_groups: cutlass.Int32,
    topk: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    renormalize: cutlass.Int32,
    is_fp16: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    has_slots: cutlass.Int32,
    with_tiles: cutlass.Int32,
    write_topk_ids: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_routing_cluster8_u16_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, is_fp16,
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[8, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], cluster=[8, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_routing_cluster8_u16_sm100_k(
            logits_u16, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, is_fp16,
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[8, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], cluster=[8, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def moe_topk_routing_compact_cluster8_f32_sm100(
    logits_f32: cute.Tensor,
    n_valid: cute.Tensor,
    expert_map: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_w: cute.Tensor,
    shared_gate: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    slot_of_flat: cute.Tensor,
    slot_to_expert: cute.Tensor,
    slot_sched: cute.Tensor,
    slot_tiles: cute.Tensor,
    M: cutlass.Int32,
    E: cutlass.Int32,
    num_groups: cutlass.Int32,
    topk: cutlass.Int32,
    tiles_cap: cutlass.Int32,
    renormalize: cutlass.Int32,
    has_n_valid: cutlass.Int32,
    has_expert_map: cutlass.Int32,
    has_shared_gate: cutlass.Int32,
    has_slots: cutlass.Int32,
    with_tiles: cutlass.Int32,
    write_topk_ids: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_topk_routing_cluster8_f32_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, cutlass.Int32(0),
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[8, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], cluster=[8, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_topk_routing_cluster8_f32_sm100_k(
            logits_f32, n_valid, expert_map, topk_ids, topk_w, shared_gate,
            masked_m, blk0, slot_of_flat, slot_to_expert, slot_sched, slot_tiles,
            M, E, num_groups, topk, tiles_cap, renormalize, cutlass.Int32(0),
            has_n_valid, has_expert_map, has_shared_gate, has_slots, with_tiles,
            write_topk_ids, num_se, pdl,
        ).launch(grid=[8, 1, 1], block=[_FUSED_TOPK_THREADS, 1, 1], cluster=[8, 1, 1], stream=stream, use_pdl=False)
