"""SM120 MoE grouped gather-quantize and SwiGLU-requantize (1x32)."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import (
    gather_scale_word_16lanes,
    ldg128_nc,
    stg64_u32,
)
from kernels.common.quant_math import (
    abs_max_bf16x4_f32,
    byte_perm,
    e8m0_from_amax,
    e8m0_from_amax_ue8m0,
    fmax_f32,
    pack_4bytes_from_lanes,
    reduce_max_8lanes,
    silu2_mul_bf16x2,
)
from kernels.common.sync import pdl_prologue_gated, sync_warp
from .quant_mxfp8_1x32 import (
    _THREADS,
    _WARPS,
    _abs_max_bf16x8_f32,
    _bfind_u32,
    _divmod_u32,
    _fp8x4_from_bf16x4_scaled,
    _fp8x8_from_bf16x8_scaled,
    _ldg64_nc,
    _reduce_max_4lanes,
)

# 9. quantize_1x32_grouped_gather (MoE masked + compact, hybrid pair/scatter)
# =============================================================================

@dsl_user_op
def _shfl_idx_i32_gg(val: cutlass.Int32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _ballot_sync_gg(pred: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(pred).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, $1, 0;\n"
        "  vote.sync.ballot.b32 $0, p, 0xffffffff;\n"
        "}",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _ctz_u32_gg(val: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Int32:
    """Index of lowest set bit in non-zero uint32 via brev + clz."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 r;\n"
        "  brev.b32 r, $1;\n"
        "  clz.b32 $0, r;\n"
        "}",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.jit
def _sf_idx_gg(
    slot: cutlass.Int32,
    m_cap: cutlass.Int32,
    m_cap_u: cutlass.Uint32,
    num_kp: cutlass.Int32,
    kp_val: cutlass.Int32,
) -> cutlass.Int64:
    slot_u = cutlass.Uint32(slot)
    sf_idx = cutlass.Int64(0)
    if slot_u < m_cap_u:
        sf_idx = cutlass.Int64(kp_val) * cutlass.Int64(m_cap) + cutlass.Int64(slot)
    else:
        g_u = slot_u // m_cap_u
        m_in = cutlass.Int32(slot_u - g_u * m_cap_u)
        sf_idx = (
            cutlass.Int64(cutlass.Int32(g_u) * num_kp + kp_val) * cutlass.Int64(m_cap)
            + cutlass.Int64(m_in)
        )
    return sf_idx


@cute.kernel
def _quantize_1x32_grouped_gather_kernel(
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
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    # Early trigger right after the wait (bb8a72c / prototype pFM2). With D2' the MoE layer's grouped FC1 runs on
    # pdl == 2, and this trigger is what lets it run its routing scan / expert-weight prefetch while this kernel
    # finishes. (Without pdl == 2 this trigger made qwen3-30a3 ep2 layer M=1 3 % slower, so e763f94 had removed it.)
    # D2' invariant (T5, REVERT_NOTES.md): this kernel sits between the routing kernel and the grouped GEMMs, which
    # read masked_m / blk0 before their wait; it must release its dependents only after its own griddepcontrol.wait
    # (checked in SASS: no PREEXIT / EXIT before the wait).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = K >> cutlass.Int32(7)
    x_base = cutlass.Uint64(x_i64.iterator.toint())
    out_base = cutlass.Uint64(out_i32.iterator.toint())
    align_bad = (x_base & cutlass.Uint64(15)) | (out_base & cutlass.Uint64(7))
    vec16 = cutlass.Int32(0)
    if iters == cutlass.Int32(2):
        if align_bad == cutlass.Uint64(0):
            vec16 = cutlass.Int32(1)

    m_cap_u = cutlass.Uint32(m_cap)
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    if scatter_mode != cutlass.Int32(0):
        if vec16 != cutlass.Int32(0):
            kg_dim_u = cutlass.Uint32(num_kp >> cutlass.Int32(1))
            kg_mask = kg_dim_u - cutlass.Uint32(1)
            kg_pow2 = cutlass.Int32(0)
            if (kg_dim_u & kg_mask) == cutlass.Uint32(0):
                kg_pow2 = cutlass.Int32(1)
            kg_shift = _bfind_u32(kg_dim_u)
            total_u = cutlass.Uint32(num_tokens) * kg_dim_u
            while w_u < total_u:
                src_u, kg_u = _divmod_u32(w_u, kg_dim_u, kg_pow2, kg_shift, kg_mask)
                kg = cutlass.Int32(kg_u)
                src = cutlass.Int32(src_u)
                pair_base = src * topk
                kp_lane = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                col_elem = cutlass.Int64((kg << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))

                if topk <= cutlass.Int32(32):
                    # Coalesced warp load of all topk slots + ballot early-exit for padded/remote tokens
                    my_slot = cutlass.Int32(-1)
                    if lane < topk:
                        my_slot = slot_of_flat[pair_base + lane]
                    valid_pred = cutlass.Int32(0)
                    if my_slot >= cutlass.Int32(0):
                        valid_pred = cutlass.Int32(1)
                    sync_warp()
                    rem_mask = _ballot_sync_gg(valid_pred)
                    if rem_mask != cutlass.Uint32(0):
                        x_elem = cutlass.Int64(src) * cutlass.Int64(K) + col_elem
                        w0, w1, w2, w3 = ldg128_nc(x_base + cutlass.Uint64(x_elem << cutlass.Int64(1)))
                        my_ax = _abs_max_bf16x8_f32(w0, w1, w2, w3)
                        amax = fmax_f32(_reduce_max_4lanes(my_ax), cutlass.Float32(1e-10))
                        qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                        c0, c1 = _fp8x8_from_bf16x8_scaled(w0, w1, w2, w3, qs)
                        packed_w = gather_scale_word_16lanes(byte_v)
                        while rem_mask != cutlass.Uint32(0):
                            t_bit = _ctz_u32_gg(rem_mask)
                            rem_mask = rem_mask & (rem_mask - cutlass.Uint32(1))
                            slot = _shfl_idx_i32_gg(my_slot, t_bit)
                            dst_elem = cutlass.Int64(slot) * cutlass.Int64(K) + col_elem
                            stg64_u32(out_base + cutlass.Uint64(dst_elem), c0, c1)
                            if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                                out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp_lane)] = cutlass.Int32(packed_w)
                            sync_warp()
                else:
                    x_elem = cutlass.Int64(src) * cutlass.Int64(K) + col_elem
                    w0, w1, w2, w3 = ldg128_nc(x_base + cutlass.Uint64(x_elem << cutlass.Int64(1)))
                    my_ax = _abs_max_bf16x8_f32(w0, w1, w2, w3)
                    amax = fmax_f32(_reduce_max_4lanes(my_ax), cutlass.Float32(1e-10))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    c0, c1 = _fp8x8_from_bf16x8_scaled(w0, w1, w2, w3, qs)
                    packed_w = gather_scale_word_16lanes(byte_v)
                    t = cutlass.Int32(0)
                    while t < topk:
                        slot = slot_of_flat[pair_base + t]
                        if slot >= cutlass.Int32(0):
                            dst_elem = cutlass.Int64(slot) * cutlass.Int64(K) + col_elem
                            stg64_u32(out_base + cutlass.Uint64(dst_elem), c0, c1)
                            if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                                out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp_lane)] = cutlass.Int32(packed_w)
                            sync_warp()
                        t = t + cutlass.Int32(1)
                sync_warp()
                w_u = w_u + n_warps_u
        else:
            kp_dim_u = cutlass.Uint32(num_kp)
            total_u = cutlass.Uint32(num_tokens) * kp_dim_u
            k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
            while w_u < total_u:
                src_u = w_u // kp_dim_u
                kp = cutlass.Int32(w_u - src_u * kp_dim_u)
                src = cutlass.Int32(src_u)
                pair_base = src * topk
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)

                if topk <= cutlass.Int32(32):
                    my_slot = cutlass.Int32(-1)
                    if lane < topk:
                        my_slot = slot_of_flat[pair_base + lane]
                    valid_pred = cutlass.Int32(0)
                    if my_slot >= cutlass.Int32(0):
                        valid_pred = cutlass.Int32(1)
                    sync_warp()
                    rem_mask = _ballot_sync_gg(valid_pred)
                    if rem_mask != cutlass.Uint32(0):
                        src_idx = cutlass.Int64(src) * k_i64 + col_i64
                        lo32, hi32 = _ldg64_nc(x_base + cutlass.Uint64(src_idx << cutlass.Int64(3)))
                        my_ax = abs_max_bf16x4_f32(lo32, hi32)
                        amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                        qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                        fp_word = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                        packed_w = pack_4bytes_from_lanes(byte_v)
                        while rem_mask != cutlass.Uint32(0):
                            t_bit = _ctz_u32_gg(rem_mask)
                            rem_mask = rem_mask & (rem_mask - cutlass.Uint32(1))
                            slot = _shfl_idx_i32_gg(my_slot, t_bit)
                            out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = fp_word
                            if lane == cutlass.Int32(0):
                                out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp)] = packed_w
                            sync_warp()
                else:
                    src_idx = cutlass.Int64(src) * k_i64 + col_i64
                    lo32, hi32 = _ldg64_nc(x_base + cutlass.Uint64(src_idx << cutlass.Int64(3)))
                    my_ax = abs_max_bf16x4_f32(lo32, hi32)
                    amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    fp_word = cutlass.Int32(_fp8x4_from_bf16x4_scaled(lo32, hi32, qs))
                    packed_w = pack_4bytes_from_lanes(byte_v)
                    t = cutlass.Int32(0)
                    while t < topk:
                        slot = slot_of_flat[pair_base + t]
                        if slot >= cutlass.Int32(0):
                            out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = fp_word
                            if lane == cutlass.Int32(0):
                                out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp)] = packed_w
                            sync_warp()
                        t = t + cutlass.Int32(1)
                sync_warp()
                w_u = w_u + n_warps_u
    else:
        topk_u = cutlass.Uint32(topk)
        topk_mask = topk_u - cutlass.Uint32(1)
        topk_pow2 = cutlass.Int32(0)
        if (topk_u & topk_mask) == cutlass.Uint32(0):
            topk_pow2 = cutlass.Int32(1)
        topk_shift = _bfind_u32(topk_u)

        if vec16 != cutlass.Int32(0):
            kg_dim_u = cutlass.Uint32(num_kp >> cutlass.Int32(1))
            kg_mask = kg_dim_u - cutlass.Uint32(1)
            kg_pow2 = cutlass.Int32(0)
            if (kg_dim_u & kg_mask) == cutlass.Uint32(0):
                kg_pow2 = cutlass.Int32(1)
            kg_shift = _bfind_u32(kg_dim_u)
            total_u = cutlass.Uint32(n_pairs) * kg_dim_u
            while w_u < total_u:
                pair_u, kg_u = _divmod_u32(w_u, kg_dim_u, kg_pow2, kg_shift, kg_mask)
                kg = cutlass.Int32(kg_u)
                slot = slot_of_flat[cutlass.Int32(pair_u)]
                if slot >= cutlass.Int32(0):
                    src = cutlass.Int32(0)
                    if topk_pow2 != cutlass.Int32(0):
                        src = cutlass.Int32(pair_u >> topk_shift)
                    else:
                        src = cutlass.Int32(pair_u // topk_u)
                    col_elem = cutlass.Int64((kg << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))
                    x_elem = cutlass.Int64(src) * cutlass.Int64(K) + col_elem
                    dst_elem = cutlass.Int64(slot) * cutlass.Int64(K) + col_elem
                    w0, w1, w2, w3 = ldg128_nc(x_base + cutlass.Uint64(x_elem << cutlass.Int64(1)))
                    my_ax = _abs_max_bf16x8_f32(w0, w1, w2, w3)
                    amax = fmax_f32(_reduce_max_4lanes(my_ax), cutlass.Float32(1e-10))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    c0, c1 = _fp8x8_from_bf16x8_scaled(w0, w1, w2, w3, qs)
                    stg64_u32(out_base + cutlass.Uint64(dst_elem), c0, c1)
                    packed_w = gather_scale_word_16lanes(byte_v)
                    if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                        kp_lane = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                        out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp_lane)] = cutlass.Int32(packed_w)
                sync_warp()
                w_u = w_u + n_warps_u
        else:
            kp_dim_u = cutlass.Uint32(num_kp)
            total_u = cutlass.Uint32(n_pairs) * kp_dim_u
            k_i64 = cutlass.Int64(K >> cutlass.Int32(2))
            while w_u < total_u:
                pair_u = w_u // kp_dim_u
                kp = cutlass.Int32(w_u - pair_u * kp_dim_u)
                slot = slot_of_flat[cutlass.Int32(pair_u)]
                if slot >= cutlass.Int32(0):
                    src = cutlass.Int32(0)
                    if topk_pow2 != cutlass.Int32(0):
                        src = cutlass.Int32(pair_u >> topk_shift)
                    else:
                        src = cutlass.Int32(pair_u // topk_u)
                    col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)
                    src_idx = cutlass.Int64(src) * k_i64 + col_i64
                    lo32, hi32 = _ldg64_nc(x_base + cutlass.Uint64(src_idx << cutlass.Int64(3)))
                    my_ax = abs_max_bf16x4_f32(lo32, hi32)
                    amax = fmax_f32(reduce_max_8lanes(my_ax), cutlass.Float32(1e-10))
                    qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
                    fp_word = _fp8x4_from_bf16x4_scaled(lo32, hi32, qs)
                    out_i32[cutlass.Int64(slot) * k_i64 + col_i64] = cutlass.Int32(fp_word)
                    packed_w = pack_4bytes_from_lanes(byte_v)
                    if lane == cutlass.Int32(0):
                        out_sf[_sf_idx_gg(slot, m_cap, m_cap_u, num_kp, kp)] = packed_w
                sync_warp()
                w_u = w_u + n_warps_u


@cute.jit
def quantize_1x32_grouped_gather_sm120(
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
    if pdl != cutlass.Int32(0):
        _quantize_1x32_grouped_gather_kernel(
            x_i64,
            slot_of_flat,
            out_i32,
            out_sf,
            n_pairs,
            num_tokens,
            topk,
            m_cap,
            K,
            use_ue8m0,
            iters,
            scatter_mode,
            pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _quantize_1x32_grouped_gather_kernel(
            x_i64,
            slot_of_flat,
            out_i32,
            out_sf,
            n_pairs,
            num_tokens,
            topk,
            m_cap,
            K,
            use_ue8m0,
            iters,
            scatter_mode,
            pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 10. silu_chunk_mul_quantize_1x32_grouped (MoE masked + compact, pairwise=0/1)
# =============================================================================

@cute.jit
def _e8m0_silu_grouped(ax: cutlass.Float32, use_ue8m0: cutlass.Int32):
    """Derive (quant_scale, e8m0_byte) for grouped SwiGLU quant.

    use_ue8m0 == 2: subnormal-safe no-floor UE8M0 (SM120 MXFP4A8 MoE unfused path)
    use_ue8m0 == 1: frozen 0.3.0 Activation Contract v1 UE8M0 (1e-10 floor)
    use_ue8m0 == 0: fp32 reciprocal scale (1e-10 floor)
    """
    qs = cutlass.Float32(0.0)
    byte_v = cutlass.Uint32(0)
    if use_ue8m0 == cutlass.Int32(2):
        qs, byte_v, _ = e8m0_from_amax_ue8m0(ax, allow_min_scale=True)
    else:
        amax = fmax_f32(ax, cutlass.Float32(1e-10))
        qs, byte_v, _ = e8m0_from_amax(amax, use_ue8m0)
    return qs, byte_v


@cute.kernel
def _silu_chunk_mul_quantize_1x32_grouped_kernel(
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
    # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
    # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
    # reads W / SW before its wait (REVERT_NOTES.md section 3).
    # D2' (T5, REVERT_NOTES.md): in fso's MoE layer this kernel sits between the routing kernel and the grouped
    # GEMMs, which read masked_m / blk0 before their wait. It must keep releasing its dependents only after its own
    # griddepcontrol.wait (checked in SASS: no PREEXIT / EXIT before the wait).
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    num_kp = inter >> cutlass.Int32(7)
    gu_base = cutlass.Uint64(gu_i64.iterator.toint())
    out_base = cutlass.Uint64(out_i32.iterator.toint())
    align_bad = (gu_base & cutlass.Uint64(15)) | (out_base & cutlass.Uint64(7))
    vec16 = cutlass.Int32(0)
    if iters == cutlass.Int32(2):
        if align_bad == cutlass.Uint64(0):
            vec16 = cutlass.Int32(1)

    m_cap_u = cutlass.Uint32(m_cap)
    n_warps_u = cutlass.Uint32(gdim * cutlass.Int32(_WARPS))
    w_u = cutlass.Uint32(bidx * cutlass.Int32(_WARPS) + (tidx >> cutlass.Int32(5)))

    if vec16 != cutlass.Int32(0):
        kg_dim_u = cutlass.Uint32(num_kp >> cutlass.Int32(1))
        kg_mask = kg_dim_u - cutlass.Uint32(1)
        kg_pow2 = cutlass.Int32(0)
        if (kg_dim_u & kg_mask) == cutlass.Uint32(0):
            kg_pow2 = cutlass.Int32(1)
        kg_shift = _bfind_u32(kg_dim_u)
        total_u = cutlass.Uint32(n_pairs) * kg_dim_u
        if pairwise != cutlass.Int32(0):
            while w_u < total_u:
                pair_u, kg_u = _divmod_u32(w_u, kg_dim_u, kg_pow2, kg_shift, kg_mask)
                kg = cutlass.Int32(kg_u)
                slot = slot_of_flat[cutlass.Int32(pair_u)]
                if slot >= cutlass.Int32(0):
                    col_elem = cutlass.Int64((kg << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))
                    row_inter = cutlass.Int64(slot) * cutlass.Int64(inter)
                    p_addr = gu_base + cutlass.Uint64((row_inter + col_elem) << cutlass.Int64(2))
                    a0, a1, a2, a3 = ldg128_nc(p_addr)
                    b0, b1, b2, b3 = ldg128_nc(p_addr + cutlass.Uint64(16))
                    h01 = silu2_mul_bf16x2(
                        byte_perm(a0, a1, cutlass.Uint32(0x5410)),
                        byte_perm(a0, a1, cutlass.Uint32(0x7632)),
                    )
                    h23 = silu2_mul_bf16x2(
                        byte_perm(a2, a3, cutlass.Uint32(0x5410)),
                        byte_perm(a2, a3, cutlass.Uint32(0x7632)),
                    )
                    h45 = silu2_mul_bf16x2(
                        byte_perm(b0, b1, cutlass.Uint32(0x5410)),
                        byte_perm(b0, b1, cutlass.Uint32(0x7632)),
                    )
                    h67 = silu2_mul_bf16x2(
                        byte_perm(b2, b3, cutlass.Uint32(0x5410)),
                        byte_perm(b2, b3, cutlass.Uint32(0x7632)),
                    )
                    my_ax = _abs_max_bf16x8_f32(h01, h23, h45, h67)
                    qs, byte_v = _e8m0_silu_grouped(_reduce_max_4lanes(my_ax), use_ue8m0)
                    c0, c1 = _fp8x8_from_bf16x8_scaled(h01, h23, h45, h67, qs)
                    stg64_u32(out_base + cutlass.Uint64(row_inter + col_elem), c0, c1)
                    packed_w = gather_scale_word_16lanes(byte_v)
                    if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                        g_u = cutlass.Uint32(slot) // m_cap_u
                        m_in = cutlass.Int32(cutlass.Uint32(slot) - g_u * m_cap_u)
                        kp_lane = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                        sf_idx = (
                            cutlass.Int64(cutlass.Int32(g_u) * num_kp + kp_lane) * cutlass.Int64(m_cap)
                            + cutlass.Int64(m_in)
                        )
                        out_sf[sf_idx] = cutlass.Int32(packed_w)
                sync_warp()
                w_u = w_u + n_warps_u
        else:
            while w_u < total_u:
                pair_u, kg_u = _divmod_u32(w_u, kg_dim_u, kg_pow2, kg_shift, kg_mask)
                kg = cutlass.Int32(kg_u)
                slot = slot_of_flat[cutlass.Int32(pair_u)]
                if slot >= cutlass.Int32(0):
                    col_elem = cutlass.Int64((kg << cutlass.Int32(8)) + (lane << cutlass.Int32(3)))
                    row_inter = cutlass.Int64(slot) * cutlass.Int64(inter)
                    g_addr = gu_base + cutlass.Uint64(((row_inter << cutlass.Int64(1)) + col_elem) << cutlass.Int64(1))
                    u_addr = g_addr + cutlass.Uint64(cutlass.Int64(inter) << cutlass.Int64(1))
                    g0, g1, g2, g3 = ldg128_nc(g_addr)
                    u0, u1, u2, u3 = ldg128_nc(u_addr)
                    h01 = silu2_mul_bf16x2(g0, u0)
                    h23 = silu2_mul_bf16x2(g1, u1)
                    h45 = silu2_mul_bf16x2(g2, u2)
                    h67 = silu2_mul_bf16x2(g3, u3)
                    my_ax = _abs_max_bf16x8_f32(h01, h23, h45, h67)
                    qs, byte_v = _e8m0_silu_grouped(_reduce_max_4lanes(my_ax), use_ue8m0)
                    c0, c1 = _fp8x8_from_bf16x8_scaled(h01, h23, h45, h67, qs)
                    stg64_u32(out_base + cutlass.Uint64(row_inter + col_elem), c0, c1)
                    packed_w = gather_scale_word_16lanes(byte_v)
                    if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
                        g_u = cutlass.Uint32(slot) // m_cap_u
                        m_in = cutlass.Int32(cutlass.Uint32(slot) - g_u * m_cap_u)
                        kp_lane = (kg << cutlass.Int32(1)) + (lane >> cutlass.Int32(4))
                        sf_idx = (
                            cutlass.Int64(cutlass.Int32(g_u) * num_kp + kp_lane) * cutlass.Int64(m_cap)
                            + cutlass.Int64(m_in)
                        )
                        out_sf[sf_idx] = cutlass.Int32(packed_w)
                sync_warp()
                w_u = w_u + n_warps_u
    else:
        kp_dim_u = cutlass.Uint32(num_kp)
        total_u = cutlass.Uint32(n_pairs) * kp_dim_u
        inter_i64 = cutlass.Int64(inter >> cutlass.Int32(2))
        while w_u < total_u:
            pair_u = w_u // kp_dim_u
            kp = cutlass.Int32(w_u - pair_u * kp_dim_u)
            slot = slot_of_flat[cutlass.Int32(pair_u)]
            if slot >= cutlass.Int32(0):
                out_row = cutlass.Int64(slot) * inter_i64
                gu_row = out_row << cutlass.Int64(1)
                col_i64 = cutlass.Int64((kp << cutlass.Int32(5)) + lane)

                g_lo = cutlass.Uint32(0)
                g_hi = cutlass.Uint32(0)
                u_lo = cutlass.Uint32(0)
                u_hi = cutlass.Uint32(0)
                if pairwise != cutlass.Int32(0):
                    p_idx = gu_row + (col_i64 << cutlass.Int64(1))
                    wx, wy, wz, ww = ldg128_nc(gu_base + cutlass.Uint64(p_idx << cutlass.Int64(3)))
                    g_lo = byte_perm(wx, wy, cutlass.Uint32(0x5410))
                    u_lo = byte_perm(wx, wy, cutlass.Uint32(0x7632))
                    g_hi = byte_perm(wz, ww, cutlass.Uint32(0x5410))
                    u_hi = byte_perm(wz, ww, cutlass.Uint32(0x7632))
                else:
                    g_lo, g_hi = _ldg64_nc(gu_base + cutlass.Uint64((gu_row + col_i64) << cutlass.Int64(3)))
                    u_lo, u_hi = _ldg64_nc(
                        gu_base + cutlass.Uint64((gu_row + inter_i64 + col_i64) << cutlass.Int64(3))
                    )

                h01 = silu2_mul_bf16x2(g_lo, u_lo)
                h23 = silu2_mul_bf16x2(g_hi, u_hi)
                my_ax = abs_max_bf16x4_f32(h01, h23)
                qs, byte_v = _e8m0_silu_grouped(reduce_max_8lanes(my_ax), use_ue8m0)
                fp_word = _fp8x4_from_bf16x4_scaled(h01, h23, qs)
                out_i32[out_row + col_i64] = cutlass.Int32(fp_word)
                packed_w = pack_4bytes_from_lanes(byte_v)
                if lane == cutlass.Int32(0):
                    g_u = cutlass.Uint32(slot) // m_cap_u
                    m_in = cutlass.Int32(cutlass.Uint32(slot) - g_u * m_cap_u)
                    sf_idx = (
                        cutlass.Int64(cutlass.Int32(g_u) * num_kp + kp) * cutlass.Int64(m_cap)
                        + cutlass.Int64(m_in)
                    )
                    out_sf[sf_idx] = packed_w
            sync_warp()
            w_u = w_u + n_warps_u


@cute.jit
def silu_chunk_mul_quantize_1x32_grouped_sm120(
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
        _silu_chunk_mul_quantize_1x32_grouped_kernel(
            gu_i64,
            slot_of_flat,
            out_i32,
            out_sf,
            n_pairs,
            m_cap,
            inter,
            use_ue8m0,
            pairwise,
            iters,
            pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _silu_chunk_mul_quantize_1x32_grouped_kernel(
            gu_i64,
            slot_of_flat,
            out_i32,
            out_sf,
            n_pairs,
            m_cap,
            inter,
            use_ue8m0,
            pairwise,
            iters,
            pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
