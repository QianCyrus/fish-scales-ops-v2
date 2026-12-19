"""SM100 MoE grouped gather-quantize and SwiGLU-requantize (1x32 atom)."""
from typing import Optional
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.common.quant_math import (
    abs_max_bf16x4_f32,
    byte_perm,
    e8m0_from_amax,
    e8m0_from_amax_ue8m0,
    fmax_f32,
    pack_4bytes_from_lanes,
    reduce_max_8lanes,
    silu2_mul_bf16x2,
    u32_as_float,
    unpack_u64_to_u32_pair,
)
from kernels.common.sync import pdl_prologue_gated
from .quant_ptx import (
    _FLOOR_F32_BITS,
    _THREADS,
    _WARPS,
    _fp8x4_from_bf16x4_scaled,
    _ldg_v4_u32,
    _quantize16_packed_bf16_fast_ue8m0,
    _stg_v4_u32,
    sm100_atom_word_index,
)

# 10. quantize_1x32_grouped_gather_sm100 (MoE masked + compact, SM100 atom slab)
# =============================================================================

@cute.kernel
def _quantize_1x32_grouped_gather_sm100_kernel(
    x_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    mBlk0: Optional[cute.Tensor],
    mMaskedM: Optional[cute.Tensor],
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    se_expert0: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    if cutlass.const_expr(enable_se):
        se_b0 = mBlk0[se_expert0]
        se_n_live = mMaskedM[se_expert0]
        se_nb = (se_n_live + cutlass.Int32(127)) >> cutlass.Int32(7)

    lane = tidx & cutlass.Int32(31)
    num_kp = K >> cutlass.Int32(7)
    k_groups_u = cutlass.Uint32(num_kp // iters)
    k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
    m_cap_pad128 = ((m_cap + cutlass.Int32(127)) >> cutlass.Int32(7)) << cutlass.Int32(7)
    slab_words = cutlass.Int64(m_cap_pad128) * cutlass.Int64(num_kp)
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    if scatter_mode != cutlass.Int32(0):
        total_u = cutlass.Uint32(num_tokens) * k_groups_u
        while w_u < total_u:
            src_u = w_u // k_groups_u
            kg = cutlass.Int32(w_u - src_u * k_groups_u)
            src = cutlass.Int32(src_u)
            pair_base = cutlass.Int64(src) * cutlass.Int64(topk)
            all_neg = cutlass.Int32(-1)
            t_chk = cutlass.Int32(0)
            while t_chk < topk:
                all_neg = all_neg & slot_of_flat[pair_base + cutlass.Int64(t_chk)]
                t_chk = t_chk + cutlass.Int32(1)

            if cutlass.const_expr(enable_se):
                has_se_tok = src < se_n_live
                should_run = (all_neg >= cutlass.Int32(0)) or has_se_tok
            else:
                should_run = all_neg >= cutlass.Int32(0)

            if should_run:
                kp_base = kg * iters
                src_row = cutlass.Int64(src) * k_i64
                it = cutlass.Int32(0)
                while it < iters:
                    kp = kp_base + it
                    col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                    lo32, hi32 = unpack_u64_to_u32_pair(x_i64[src_row + col_i64])
                    my_ax = abs_max_bf16x4_f32(lo32, hi32)
                    amax = fmax_f32(reduce_max_8lanes(my_ax), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    fp_word = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                    packed_w = pack_4bytes_from_lanes(byte_v)

                    t = cutlass.Int32(0)
                    while t < topk:
                        slot = slot_of_flat[pair_base + cutlass.Int64(t)]
                        if slot >= cutlass.Int32(0):
                            out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = fp_word
                            if lane == cutlass.Int32(0):
                                if cutlass.const_expr(enable_se):
                                    out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_w
                                else:
                                    g = slot // m_cap
                                    m_in = slot - g * m_cap
                                    sf_idx = cutlass.Int64(g) * slab_words + sm100_atom_word_index(m_in, kp, num_kp)
                                    out_sf[sf_idx] = packed_w
                        t = t + cutlass.Int32(1)
                    if cutlass.const_expr(enable_se):
                        if has_se_tok:
                            s_idx = cutlass.Int32(0)
                            while s_idx < num_se:
                                s_se = ((se_b0 + s_idx * se_nb) << cutlass.Int32(7)) + src
                                out_i32[cutlass.Int64(s_se) * k_i64 + col_i64] = fp_word
                                if lane == cutlass.Int32(0):
                                    out_sf[sm100_atom_word_index(s_se, kp, num_kp)] = packed_w
                                s_idx = s_idx + cutlass.Int32(1)
                    it = it + cutlass.Int32(1)
            w_u = w_u + n_warps_u
    else:
        total_u = cutlass.Uint32(n_pairs) * k_groups_u
        topk_u = cutlass.Uint32(topk)
        while w_u < total_u:
            pair_u = w_u // k_groups_u
            kg = cutlass.Int32(w_u - pair_u * k_groups_u)
            slot = slot_of_flat[cutlass.Int64(pair_u)]
            if cutlass.const_expr(enable_se):
                src_u = pair_u // topk_u
                src = cutlass.Int32(src_u)
                do_se = (pair_u == src_u * topk_u) and (src < se_n_live)
                if (slot >= cutlass.Int32(0)) or do_se:
                    kp_base = kg * iters
                    src_row = cutlass.Int64(src) * k_i64
                    it = cutlass.Int32(0)
                    while it < iters:
                        kp = kp_base + it
                        col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                        lo32, hi32 = unpack_u64_to_u32_pair(x_i64[src_row + col_i64])
                        my_ax = abs_max_bf16x4_f32(lo32, hi32)
                        amax = fmax_f32(reduce_max_8lanes(my_ax), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                        qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                        fp_word = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                        packed_w = pack_4bytes_from_lanes(byte_v)
                        if slot >= cutlass.Int32(0):
                            out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = fp_word
                            if lane == cutlass.Int32(0):
                                out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_w
                        if do_se:
                            s_idx = cutlass.Int32(0)
                            while s_idx < num_se:
                                s_se = ((se_b0 + s_idx * se_nb) << cutlass.Int32(7)) + src
                                out_i32[cutlass.Int64(s_se) * k_i64 + col_i64] = fp_word
                                if lane == cutlass.Int32(0):
                                    out_sf[sm100_atom_word_index(s_se, kp, num_kp)] = packed_w
                                s_idx = s_idx + cutlass.Int32(1)
                        it = it + cutlass.Int32(1)
            else:
                if slot >= cutlass.Int32(0):
                    src = cutlass.Int32(pair_u // topk_u)
                    g = slot // m_cap
                    m_in = slot - g * m_cap
                    kp_base = kg * iters
                    src_row = cutlass.Int64(src) * k_i64
                    dst_row = cutlass.Int64(slot) * k_i64
                    g_sf_base = cutlass.Int64(g) * slab_words

                    it = cutlass.Int32(0)
                    while it < iters:
                        kp = kp_base + it
                        col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                        lo32, hi32 = unpack_u64_to_u32_pair(x_i64[src_row + col_i64])
                        my_ax = abs_max_bf16x4_f32(lo32, hi32)
                        amax = fmax_f32(reduce_max_8lanes(my_ax), u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                        qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                        out_i32[dst_row + col_i64] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                        packed_w = pack_4bytes_from_lanes(byte_v)
                        if lane == cutlass.Int32(0):
                            out_sf[g_sf_base + sm100_atom_word_index(m_in, kp, num_kp)] = packed_w
                        it = it + cutlass.Int32(1)
            w_u = w_u + n_warps_u


@cute.jit
def _scatter_slot_wide_store(
    slot: cutlass.Int32,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    o0: cutlass.Uint32,
    o1: cutlass.Uint32,
    o2: cutlass.Uint32,
    o3: cutlass.Uint32,
    packed_sf: cutlass.Int32,
    k_out_u32: cutlass.Int64,
    col_out_u32: cutlass.Int64,
    kp: cutlass.Int32,
    num_kp: cutlass.Int32,
    j: cutlass.Int32,
    is_single_group: cutlass.Constexpr[bool],
    m_cap: cutlass.Int32,
    slab_words: cutlass.Int64,
):
    if slot >= cutlass.Int32(0):
        _stg_v4_u32(out_u32.iterator + cutlass.Int64(slot) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
        if j == cutlass.Int32(0):
            if cutlass.const_expr(is_single_group):
                out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_sf
            else:
                g = slot // m_cap
                m_in = slot - g * m_cap
                out_sf[cutlass.Int64(g) * slab_words + sm100_atom_word_index(m_in, kp, num_kp)] = packed_sf


@cute.jit
def _store_se_slots_wide(
    src: cutlass.Int32,
    se_b0: cutlass.Int32,
    se_nb: cutlass.Int32,
    se_base: cutlass.Int32,
    num_se: cutlass.Int32,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    o0: cutlass.Uint32,
    o1: cutlass.Uint32,
    o2: cutlass.Uint32,
    o3: cutlass.Uint32,
    packed_sf: cutlass.Int32,
    k_out_u32: cutlass.Int64,
    col_out_u32: cutlass.Int64,
    kp: cutlass.Int32,
    num_kp: cutlass.Int32,
    j: cutlass.Int32,
):
    if num_se == cutlass.Int32(1):
        s_se = se_base + src
        _stg_v4_u32(out_u32.iterator + cutlass.Int64(s_se) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
        if j == cutlass.Int32(0):
            out_sf[sm100_atom_word_index(s_se, kp, num_kp)] = packed_sf
    else:
        s_idx = cutlass.Int32(0)
        while s_idx < num_se:
            s_se = ((se_b0 + s_idx * se_nb) << cutlass.Int32(7)) + src
            _stg_v4_u32(out_u32.iterator + cutlass.Int64(s_se) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
            if j == cutlass.Int32(0):
                out_sf[sm100_atom_word_index(s_se, kp, num_kp)] = packed_sf
            s_idx = s_idx + cutlass.Int32(1)


@cute.kernel
def _quantize_1x32_grouped_gather_wide_sm100_kernel(
    x_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    mBlk0: Optional[cute.Tensor],
    mMaskedM: Optional[cute.Tensor],
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    se_expert0: cutlass.Int32,
    num_se: cutlass.Int32,
    pdl: cutlass.Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    """Wide 16B LDG.NC.128 + STG.128 grouped MXFP8 gather-quantizer (UE8M0 fast path, SM100 atom)."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    if cutlass.const_expr(enable_se):
        se_b0 = mBlk0[se_expert0]
        se_n_live = mMaskedM[se_expert0]
        se_nb = (se_n_live + cutlass.Int32(127)) >> cutlass.Int32(7)
        se_base = se_b0 << cutlass.Int32(7)

    num_kp = K >> cutlass.Int32(7)
    if num_kp > cutlass.Int32(0):
        j = tidx & cutlass.Int32(7)
        j_in = cutlass.Int64(j << cutlass.Int32(3))
        group_mask = cutlass.Uint32(0xFF) << cutlass.Uint32(tidx & cutlass.Int32(24))
        k_in_u32 = cutlass.Int64(K >> cutlass.Int32(1))
        k_out_u32 = cutlass.Int64(K >> cutlass.Int32(2))
        if cutlass.const_expr(enable_se):
            slab_words = cutlass.Int64(0)
        else:
            m_cap_pad128 = ((m_cap + cutlass.Int32(127)) >> cutlass.Int32(7)) << cutlass.Int32(7)
            slab_words = cutlass.Int64(m_cap_pad128) * cutlass.Int64(num_kp)
        num_kp_u = cutlass.Uint32(num_kp)
        # 128 threads / CTA = 16 groups of 8 threads
        word_stride_u = cutlass.Uint32(gdim) << cutlass.Uint32(4)
        word_u = (cutlass.Uint32(bidx) << cutlass.Uint32(4)) + cutlass.Uint32(tidx >> cutlass.Int32(3))

        if scatter_mode != cutlass.Int32(0):
            total_u = cutlass.Uint32(num_tokens) * num_kp_u
            if topk == cutlass.Int32(8):
                if cutlass.const_expr(enable_se):
                    # Hot compact topk=8 + SE fast path (always single-group compact slab)
                    while word_u < total_u:
                        src_u = word_u // num_kp_u
                        kp = cutlass.Int32(word_u - src_u * num_kp_u)
                        pb = cutlass.Int64(src_u) << cutlass.Int64(3)
                        s0 = slot_of_flat[pb + cutlass.Int64(0)]
                        s1 = slot_of_flat[pb + cutlass.Int64(1)]
                        s2 = slot_of_flat[pb + cutlass.Int64(2)]
                        s3 = slot_of_flat[pb + cutlass.Int64(3)]
                        s4 = slot_of_flat[pb + cutlass.Int64(4)]
                        s5 = slot_of_flat[pb + cutlass.Int64(5)]
                        s6 = slot_of_flat[pb + cutlass.Int64(6)]
                        s7 = slot_of_flat[pb + cutlass.Int64(7)]
                        src = cutlass.Int32(src_u)
                        has_se_tok = src < se_n_live
                        if ((s0 & s1 & s2 & s3 & s4 & s5 & s6 & s7) >= cutlass.Int32(0)) or has_se_tok:
                            in_u32_off = (cutlass.Int64(word_u) << cutlass.Int64(6)) + j_in
                            a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                            b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                            o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                                a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                            )
                            col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                            _scatter_slot_wide_store(s0, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s1, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s2, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s3, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s4, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s5, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s6, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            _scatter_slot_wide_store(s7, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            if has_se_tok:
                                _store_se_slots_wide(
                                    src, se_b0, se_nb, se_base, num_se,
                                    out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                    k_out_u32, col_out_u32, kp, num_kp, j,
                                )
                        word_u = word_u + word_stride_u
                else:
                    if num_groups == cutlass.Int32(1):
                        # Hot compact topk=8 fast path: load s0..s7 FIRST and skip padded all--1 tokens!
                        while word_u < total_u:
                            src_u = word_u // num_kp_u
                            kp = cutlass.Int32(word_u - src_u * num_kp_u)
                            pb = cutlass.Int64(src_u) << cutlass.Int64(3)
                            s0 = slot_of_flat[pb + cutlass.Int64(0)]
                            s1 = slot_of_flat[pb + cutlass.Int64(1)]
                            s2 = slot_of_flat[pb + cutlass.Int64(2)]
                            s3 = slot_of_flat[pb + cutlass.Int64(3)]
                            s4 = slot_of_flat[pb + cutlass.Int64(4)]
                            s5 = slot_of_flat[pb + cutlass.Int64(5)]
                            s6 = slot_of_flat[pb + cutlass.Int64(6)]
                            s7 = slot_of_flat[pb + cutlass.Int64(7)]
                            if (s0 & s1 & s2 & s3 & s4 & s5 & s6 & s7) >= cutlass.Int32(0):
                                in_u32_off = (cutlass.Int64(word_u) << cutlass.Int64(6)) + j_in
                                a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                                b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                                o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                                    a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                                )
                                col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                                _scatter_slot_wide_store(s0, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s1, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s2, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s3, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s4, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s5, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s6, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                                _scatter_slot_wide_store(s7, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words)
                            word_u = word_u + word_stride_u
                    else:
                        # Hot masked topk=8 fast path: load s0..s7 FIRST and skip padded all--1 tokens!
                        while word_u < total_u:
                            src_u = word_u // num_kp_u
                            kp = cutlass.Int32(word_u - src_u * num_kp_u)
                            pb = cutlass.Int64(src_u) << cutlass.Int64(3)
                            s0 = slot_of_flat[pb + cutlass.Int64(0)]
                            s1 = slot_of_flat[pb + cutlass.Int64(1)]
                            s2 = slot_of_flat[pb + cutlass.Int64(2)]
                            s3 = slot_of_flat[pb + cutlass.Int64(3)]
                            s4 = slot_of_flat[pb + cutlass.Int64(4)]
                            s5 = slot_of_flat[pb + cutlass.Int64(5)]
                            s6 = slot_of_flat[pb + cutlass.Int64(6)]
                            s7 = slot_of_flat[pb + cutlass.Int64(7)]
                            if (s0 & s1 & s2 & s3 & s4 & s5 & s6 & s7) >= cutlass.Int32(0):
                                in_u32_off = (cutlass.Int64(word_u) << cutlass.Int64(6)) + j_in
                                a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                                b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                                o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                                    a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                                )
                                col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                                _scatter_slot_wide_store(s0, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s1, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s2, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s3, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s4, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s5, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s6, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                                _scatter_slot_wide_store(s7, out_u32, out_sf, o0, o1, o2, o3, packed_sf, k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words)
                            word_u = word_u + word_stride_u
            else:
                while word_u < total_u:
                    src_u = word_u // num_kp_u
                    kp = cutlass.Int32(word_u - src_u * num_kp_u)
                    pb = cutlass.Int64(src_u) * cutlass.Int64(topk)
                    all_neg = cutlass.Int32(-1)
                    tc = cutlass.Int32(0)
                    while tc < topk:
                        all_neg = all_neg & slot_of_flat[pb + cutlass.Int64(tc)]
                        tc = tc + cutlass.Int32(1)
                    if cutlass.const_expr(enable_se):
                        src = cutlass.Int32(src_u)
                        has_se_tok = src < se_n_live
                        should_run = (all_neg >= cutlass.Int32(0)) or has_se_tok
                    else:
                        should_run = all_neg >= cutlass.Int32(0)
                    if should_run:
                        in_u32_off = (cutlass.Int64(word_u) << cutlass.Int64(6)) + j_in
                        a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                        b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                        o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                            a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                        )
                        col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                        t = cutlass.Int32(0)
                        if cutlass.const_expr(enable_se):
                            while t < topk:
                                _scatter_slot_wide_store(
                                    slot_of_flat[pb + cutlass.Int64(t)], out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                    k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words,
                                )
                                t = t + cutlass.Int32(1)
                            if has_se_tok:
                                _store_se_slots_wide(
                                    src, se_b0, se_nb, se_base, num_se,
                                    out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                    k_out_u32, col_out_u32, kp, num_kp, j,
                                )
                        else:
                            if num_groups == cutlass.Int32(1):
                                while t < topk:
                                    _scatter_slot_wide_store(
                                        slot_of_flat[pb + cutlass.Int64(t)], out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                        k_out_u32, col_out_u32, kp, num_kp, j, True, m_cap, slab_words,
                                    )
                                    t = t + cutlass.Int32(1)
                            else:
                                while t < topk:
                                    _scatter_slot_wide_store(
                                        slot_of_flat[pb + cutlass.Int64(t)], out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                        k_out_u32, col_out_u32, kp, num_kp, j, False, m_cap, slab_words,
                                    )
                                    t = t + cutlass.Int32(1)
                    word_u = word_u + word_stride_u
        else:
            total_u = cutlass.Uint32(n_pairs) * num_kp_u
            topk_u = cutlass.Uint32(topk)
            if cutlass.const_expr(enable_se):
                while word_u < total_u:
                    pair_u = word_u // num_kp_u
                    kp = cutlass.Int32(word_u - pair_u * num_kp_u)
                    slot = slot_of_flat[cutlass.Int64(pair_u)]
                    src_u = pair_u // topk_u
                    src = cutlass.Int32(src_u)
                    do_se = (pair_u == src_u * topk_u) and (src < se_n_live)
                    if (slot >= cutlass.Int32(0)) or do_se:
                        in_u32_off = cutlass.Int64(src) * k_in_u32 + cutlass.Int64(kp << cutlass.Int32(6)) + j_in
                        a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                        b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                        o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                            a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                        )
                        col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                        if slot >= cutlass.Int32(0):
                            _stg_v4_u32(out_u32.iterator + cutlass.Int64(slot) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
                            if j == cutlass.Int32(0):
                                out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_sf
                        if do_se:
                            _store_se_slots_wide(
                                src, se_b0, se_nb, se_base, num_se,
                                out_u32, out_sf, o0, o1, o2, o3, packed_sf,
                                k_out_u32, col_out_u32, kp, num_kp, j,
                            )
                    word_u = word_u + word_stride_u
            else:
                if num_groups == cutlass.Int32(1):
                    while word_u < total_u:
                        pair_u = word_u // num_kp_u
                        kp = cutlass.Int32(word_u - pair_u * num_kp_u)
                        slot = slot_of_flat[cutlass.Int64(pair_u)]
                        if slot >= cutlass.Int32(0):
                            src = cutlass.Int32(pair_u // topk_u)
                            in_u32_off = cutlass.Int64(src) * k_in_u32 + cutlass.Int64(kp << cutlass.Int32(6)) + j_in
                            a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                            b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                            o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                                a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                            )
                            col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                            _stg_v4_u32(out_u32.iterator + cutlass.Int64(slot) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
                            if j == cutlass.Int32(0):
                                out_sf[sm100_atom_word_index(slot, kp, num_kp)] = packed_sf
                        word_u = word_u + word_stride_u
                else:
                    while word_u < total_u:
                        pair_u = word_u // num_kp_u
                        kp = cutlass.Int32(word_u - pair_u * num_kp_u)
                        slot = slot_of_flat[cutlass.Int64(pair_u)]
                        if slot >= cutlass.Int32(0):
                            src = cutlass.Int32(pair_u // topk_u)
                            in_u32_off = cutlass.Int64(src) * k_in_u32 + cutlass.Int64(kp << cutlass.Int32(6)) + j_in
                            a0, a1, a2, a3 = _ldg_v4_u32(x_u32.iterator + in_u32_off)
                            b0, b1, b2, b3 = _ldg_v4_u32(x_u32.iterator + in_u32_off + cutlass.Int64(4))
                            o0, o1, o2, o3, packed_sf = _quantize16_packed_bf16_fast_ue8m0(
                                a0, a1, a2, a3, b0, b1, b2, b3, group_mask,
                            )
                            col_out_u32 = cutlass.Int64((kp << cutlass.Int32(5)) + (j << cutlass.Int32(2)))
                            _stg_v4_u32(out_u32.iterator + cutlass.Int64(slot) * k_out_u32 + col_out_u32, o0, o1, o2, o3)
                            if j == cutlass.Int32(0):
                                g = slot // m_cap
                                m_in = slot - g * m_cap
                                out_sf[cutlass.Int64(g) * slab_words + sm100_atom_word_index(m_in, kp, num_kp)] = packed_sf
                        word_u = word_u + word_stride_u


@cute.jit
def quantize_1x32_grouped_gather_wide_sm100(
    x_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    if pdl != cutlass.Int32(0):
        _quantize_1x32_grouped_gather_wide_sm100_kernel(
            x_u32, slot_of_flat, out_u32, out_sf, None, None,
            n_pairs, num_tokens, topk, num_groups, m_cap, K, scatter_mode,
            z32, z32, pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_grouped_gather_wide_sm100_kernel(
            x_u32, slot_of_flat, out_u32, out_sf, None, None,
            n_pairs, num_tokens, topk, num_groups, m_cap, K, scatter_mode,
            z32, z32, pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def quantize_1x32_grouped_gather_wide_se_sm100(
    x_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_u32: cute.Tensor,
    out_sf: cute.Tensor,
    mBlk0: cute.Tensor,
    mMaskedM: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    K: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    se_expert0: cutlass.Int32,
    num_se: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    if pdl != cutlass.Int32(0):
        _quantize_1x32_grouped_gather_wide_sm100_kernel(
            x_u32, slot_of_flat, out_u32, out_sf, mBlk0, mMaskedM,
            n_pairs, num_tokens, topk, cutlass.Int32(1), z32, K, scatter_mode,
            se_expert0, num_se, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_grouped_gather_wide_sm100_kernel(
            x_u32, slot_of_flat, out_u32, out_sf, mBlk0, mMaskedM,
            n_pairs, num_tokens, topk, cutlass.Int32(1), z32, K, scatter_mode,
            se_expert0, num_se, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def quantize_1x32_grouped_gather_sm100(
    x_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    z32 = cutlass.Int32(0)
    if pdl != cutlass.Int32(0):
        _quantize_1x32_grouped_gather_sm100_kernel(
            x_i64, slot_of_flat, out_i32, out_sf, None, None,
            n_pairs, num_tokens, topk, m_cap, K, use_ue8m0, iters, scatter_mode,
            z32, z32, pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_grouped_gather_sm100_kernel(
            x_i64, slot_of_flat, out_i32, out_sf, None, None,
            n_pairs, num_tokens, topk, m_cap, K, use_ue8m0, iters, scatter_mode,
            z32, z32, pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def quantize_1x32_grouped_gather_se_sm100(
    x_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    mBlk0: cute.Tensor,
    mMaskedM: cute.Tensor,
    n_pairs: cutlass.Int32,
    num_tokens: cutlass.Int32,
    topk: cutlass.Int32,
    m_cap: cutlass.Int32,
    K: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    iters: cutlass.Int32,
    scatter_mode: cutlass.Int32,
    se_expert0: cutlass.Int32,
    num_se: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _quantize_1x32_grouped_gather_sm100_kernel(
            x_i64, slot_of_flat, out_i32, out_sf, mBlk0, mMaskedM,
            n_pairs, num_tokens, topk, m_cap, K, use_ue8m0, iters, scatter_mode,
            se_expert0, num_se, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_grouped_gather_sm100_kernel(
            x_i64, slot_of_flat, out_i32, out_sf, mBlk0, mMaskedM,
            n_pairs, num_tokens, topk, m_cap, K, use_ue8m0, iters, scatter_mode,
            se_expert0, num_se, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 11. silu_chunk_mul_quantize_1x32_grouped_sm100 (masked + compact, SM100 atom)
# =============================================================================

@cute.kernel
def _silu_chunk_mul_quantize_1x32_grouped_sm100_kernel(
    gu_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    m_cap: cutlass.Int32,
    inter: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    pairwise: cutlass.Int32,
    iters: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = inter >> cutlass.Int32(7)
    k_groups_u = cutlass.Uint32(num_kp // iters)
    inter_i64 = cutlass.Int64(inter >> cutlass.Int32(2))
    gu_stride_i64 = inter_i64 << cutlass.Int64(1)
    m_cap_pad128 = ((m_cap + cutlass.Int32(127)) >> cutlass.Int32(7)) << cutlass.Int32(7)
    slab_words = cutlass.Int64(m_cap_pad128) * cutlass.Int64(num_kp)
    total_u = cutlass.Uint32(n_pairs) * k_groups_u
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    while w_u < total_u:
        pair_u = w_u // k_groups_u
        kg = cutlass.Int32(w_u - pair_u * k_groups_u)
        slot = slot_of_flat[cutlass.Int64(pair_u)]
        if slot >= cutlass.Int32(0):
            g = slot // m_cap
            m_in = slot - g * m_cap
            kp_base = kg * iters
            gu_row = cutlass.Int64(slot) * gu_stride_i64
            out_row = cutlass.Int64(slot) * inter_i64
            g_sf_base = cutlass.Int64(g) * slab_words

            it = cutlass.Int32(0)
            while it < iters:
                kp = kp_base + it
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                g_lo = cutlass.Uint32(0)
                g_hi = cutlass.Uint32(0)
                u_lo = cutlass.Uint32(0)
                u_hi = cutlass.Uint32(0)
                if pairwise != cutlass.Int32(0):
                    p_idx = gu_row + (col_i64 << cutlass.Int64(1))
                    wx, wy = unpack_u64_to_u32_pair(gu_i64[p_idx])
                    wz, ww = unpack_u64_to_u32_pair(gu_i64[p_idx + cutlass.Int64(1)])
                    g_lo = byte_perm(wx, wy, cutlass.Uint32(0x5410))
                    u_lo = byte_perm(wx, wy, cutlass.Uint32(0x7632))
                    g_hi = byte_perm(wz, ww, cutlass.Uint32(0x5410))
                    u_hi = byte_perm(wz, ww, cutlass.Uint32(0x7632))
                else:
                    g_lo, g_hi = unpack_u64_to_u32_pair(gu_i64[gu_row + col_i64])
                    u_lo, u_hi = unpack_u64_to_u32_pair(gu_i64[gu_row + inter_i64 + col_i64])

                h_lo = silu2_mul_bf16x2(g_lo, u_lo)
                h_hi = silu2_mul_bf16x2(g_hi, u_hi)
                my_ax = abs_max_bf16x4_f32(h_lo, h_hi)
                ax = reduce_max_8lanes(my_ax)
                qs = cutlass.Float32(0.0)
                byte_v = cutlass.Uint32(0)
                if use_ue8m0 == cutlass.Int32(2):
                    # Match the MXFP4 fused FC1 epilogue down to UE8M0 byte zero.
                    qs, byte_v, _ = e8m0_from_amax_ue8m0(ax, allow_min_scale=True)
                else:
                    # Modes 0 and 1 retain the standard activation contract.
                    amax = fmax_f32(ax, u32_as_float(cutlass.Uint32(_FLOOR_F32_BITS)))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                out_i32[out_row + col_i64] = cutlass.Int32(_fp8x4_from_bf16x4_scaled(h_lo, h_hi, qs))
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    out_sf[g_sf_base + sm100_atom_word_index(m_in, kp, num_kp)] = packed_w
                it = it + cutlass.Int32(1)
        w_u = w_u + n_warps_u


@cute.jit
def silu_chunk_mul_quantize_1x32_grouped_sm100(
    gu_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    out_i32: cute.Tensor,
    out_sf: cute.Tensor,
    n_pairs: cutlass.Int32,
    m_cap: cutlass.Int32,
    inter: cutlass.Int32,
    use_ue8m0: cutlass.Int32,
    pairwise: cutlass.Int32,
    iters: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _silu_chunk_mul_quantize_1x32_grouped_sm100_kernel(
            gu_i64, slot_of_flat, out_i32, out_sf,
            n_pairs, m_cap, inter, use_ue8m0, pairwise, iters, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _silu_chunk_mul_quantize_1x32_grouped_sm100_kernel(
            gu_i64, slot_of_flat, out_i32, out_sf,
            n_pairs, m_cap, inter, use_ue8m0, pairwise, iters, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
