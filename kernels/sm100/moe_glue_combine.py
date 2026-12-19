"""SM100 128-bit vectorized MoE combine and slot-tile list builder."""
from typing import Optional
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.common.mma_sm120 import f32x2_to_bf16x2
from kernels.common.sync import pdl_prologue_gated
from kernels.sm100.quant import _ldg_v4_u32, _stg_v4_u32
from kernels.sm120.moe_glue import _shfl_idx_f32
from .moe_glue_compact import (
    _accum_bf16x8_f32x2,
    _ballot_ge0_8,
    _ldg4_v4_u32_rows,
    _ldg_nc_f32,
    _ldg_nc_i32,
    _max_zero_i32,
)

# 4. SM100 Vectorized 128-bit MoE Combine (256 threads, pre-PDL prefetch, 8x LDG.128)
# =============================================================================
_COMBINE_SM100_THREADS = 256


@cute.jit
def _decode_combine_tile(tile_idx: cutlass.Int64, tiles_per_tok: cutlass.Int32):
    t = cutlass.Int32(0)
    tc = cutlass.Int32(0)
    if tiles_per_tok == cutlass.Int32(1):
        t = cutlass.Int32(tile_idx)
        tc = cutlass.Int32(0)
    elif tiles_per_tok == cutlass.Int32(2):
        t = cutlass.Int32(tile_idx >> cutlass.Int64(1))
        tc = cutlass.Int32(tile_idx & cutlass.Int64(1))
    elif tiles_per_tok == cutlass.Int32(4):
        t = cutlass.Int32(tile_idx >> cutlass.Int64(2))
        tc = cutlass.Int32(tile_idx & cutlass.Int64(3))
    elif tiles_per_tok == cutlass.Int32(8):
        t = cutlass.Int32(tile_idx >> cutlass.Int64(3))
        tc = cutlass.Int32(tile_idx & cutlass.Int64(7))
    else:
        t_u = cutlass.Uint32(tile_idx) // cutlass.Uint32(tiles_per_tok)
        tc = cutlass.Int32(cutlass.Uint32(tile_idx) - t_u * cutlass.Uint32(tiles_per_tok))
        t = cutlass.Int32(t_u)
    return t, tc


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
        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(
            u0, u1, u2, u3, w, a0, a1, a2, a3, a4, a5, a6, a7,
        )
    return a0, a1, a2, a3, a4, a5, a6, a7


@cute.kernel
def _moe_combine_sm100_kernel(
    dn_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_u32: cute.Tensor,
    bias_u32: cute.Tensor,
    bias_scale: cute.Tensor,
    mBlk0: Optional[cute.Tensor],
    mMaskedM: Optional[cute.Tensor],
    se_gate: Optional[cute.Tensor],
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    se_flags: cutlass.Int32,
    pdl: cutlass.Int32,
    enable_se: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    lane = tidx & cutlass.Int32(31)
    num_hvec = H >> cutlass.Int32(3)   # 8 bf16 = 4 uint32 per thread (256 threads = 2048 bf16/CTA)
    h_u32 = cutlass.Int64(H >> cutlass.Int32(1))
    row_bytes = cutlass.Uint32(H << cutlass.Int32(1))
    dn_base_addr = cutlass.Uint64(dn_u32.iterator.toint())
    tiles_per_tok = (num_hvec + cutlass.Int32(255)) >> cutlass.Int32(8)
    total_tiles = cutlass.Int64(M) * cutlass.Int64(tiles_per_tok)
    tile_idx = cutlass.Int64(bidx)
    stride = cutlass.Int64(gdim)

    # Phase 1: Warp-cooperative pre-PDL routing prefetch (runs concurrently with FC2 GEMM epilogue!)
    # All 32 lanes in a warp share the CTA-uniform token t_cur, so lanes 0..7 prefetch s0..s7 & w0..w7
    # into 2 warp-distributed registers (my_s, my_w) + 1 ballot mask (vmask), keeping REG <= 64!
    my_s = cutlass.Int32(0)
    my_w = cutlass.Float32(0.0)
    vmask = cutlass.Uint32(0)
    t_cur = cutlass.Int32(0)
    tc_cur = cutlass.Int32(0)
    if tile_idx < total_tiles:
        t_cur, tc_cur = _decode_combine_tile(tile_idx, tiles_per_tok)
        if topk == cutlass.Int32(8):
            my_rs = cutlass.Int32(-1)
            if lane < cutlass.Int32(8):
                pb_pre = (cutlass.Int64(t_cur) << cutlass.Int64(3)) + cutlass.Int64(lane)
                my_rs = _ldg_nc_i32(slot_of_flat.iterator + pb_pre)
                my_w = _ldg_nc_f32(topk_w.iterator + pb_pre)
            vmask = _ballot_ge0_8(my_rs)
            my_s = _max_zero_i32(my_rs)

    pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

    num_se = cutlass.Int32(0)
    has_se_gate = cutlass.Int32(0)
    se_n_live = cutlass.Int32(0)
    se_b0 = cutlass.Int32(0)
    se_nb = cutlass.Int32(0)
    if cutlass.const_expr(enable_se):
        se_expert0 = se_flags & cutlass.Int32(0x3FF)
        num_se = (se_flags >> cutlass.Int32(10)) & cutlass.Int32(0x3FF)
        has_se_gate = (se_flags >> cutlass.Int32(20)) & cutlass.Int32(1)
        if num_se > cutlass.Int32(0):
            se_n_live = _ldg_nc_i32(mMaskedM.iterator + cutlass.Int64(se_expert0))
            se_b0 = _ldg_nc_i32(mBlk0.iterator + cutlass.Int64(se_expert0))
            se_nb = (se_n_live + cutlass.Int32(127)) >> cutlass.Int32(7)

    first_iter = cutlass.Int32(1)
    while tile_idx < total_tiles:
        if first_iter == cutlass.Int32(0):
            t_cur, tc_cur = _decode_combine_tile(tile_idx, tiles_per_tok)
            if topk == cutlass.Int32(8):
                my_rs = cutlass.Int32(-1)
                my_w = cutlass.Float32(0.0)
                if lane < cutlass.Int32(8):
                    pb = (cutlass.Int64(t_cur) << cutlass.Int64(3)) + cutlass.Int64(lane)
                    my_rs = _ldg_nc_i32(slot_of_flat.iterator + pb)
                    my_w = _ldg_nc_f32(topk_w.iterator + pb)
                vmask = _ballot_ge0_8(my_rs)
                my_s = _max_zero_i32(my_rs)

        hv = (tc_cur << cutlass.Int32(8)) + tidx
        col_u32 = cutlass.Int64(hv) << cutlass.Int64(2)

        if topk == cutlass.Int32(8):
            a0 = cutlass.Float32(0.0)
            a1 = cutlass.Float32(0.0)
            a2 = cutlass.Float32(0.0)
            a3 = cutlass.Float32(0.0)
            a4 = cutlass.Float32(0.0)
            a5 = cutlass.Float32(0.0)
            a6 = cutlass.Float32(0.0)
            a7 = cutlass.Float32(0.0)

            if vmask != cutlass.Uint32(0):
                # Phase 2A + 3A: Issue 4 back-to-back non-clobbering LDG.NC.128 loads (slots 0..3)
                # keeping REG <= 56 (5 CTAs/SM = 40 warps/SM), then reduce slots 0..3
                hv_clamped = hv if hv < num_hvec else (num_hvec - cutlass.Int32(1))
                col_bytes = cutlass.Uint32(hv_clamped << cutlass.Int32(4))
                zmask = cutlass.Uint32(H & cutlass.Int32(7))
                if (vmask & cutlass.Uint32(0x0F)) != cutlass.Uint32(0):
                    (
                        u00, u01, u02, u03,
                        u10, u11, u12, u13,
                        u20, u21, u22, u23,
                        u30, u31, u32, u33,
                    ) = _ldg4_v4_u32_rows(dn_base_addr, col_bytes, my_s, row_bytes, zmask, 0)
                    w0 = _shfl_idx_f32(my_w, cutlass.Int32(0))
                    if (vmask & cutlass.Uint32(1)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u00, u01, u02, u03, w0, a0, a1, a2, a3, a4, a5, a6, a7)
                    w1 = _shfl_idx_f32(my_w, cutlass.Int32(1))
                    if (vmask & cutlass.Uint32(2)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u10, u11, u12, u13, w1, a0, a1, a2, a3, a4, a5, a6, a7)
                    w2 = _shfl_idx_f32(my_w, cutlass.Int32(2))
                    if (vmask & cutlass.Uint32(4)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u20, u21, u22, u23, w2, a0, a1, a2, a3, a4, a5, a6, a7)
                    w3 = _shfl_idx_f32(my_w, cutlass.Int32(3))
                    if (vmask & cutlass.Uint32(8)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u30, u31, u32, u33, w3, a0, a1, a2, a3, a4, a5, a6, a7)

                # Phase 2B + 3B: Issue 4 back-to-back non-clobbering LDG.NC.128 loads (slots 4..7)
                if (vmask & cutlass.Uint32(0xF0)) != cutlass.Uint32(0):
                    (
                        u40, u41, u42, u43,
                        u50, u51, u52, u53,
                        u60, u61, u62, u63,
                        u70, u71, u72, u73,
                    ) = _ldg4_v4_u32_rows(dn_base_addr, col_bytes, my_s, row_bytes, zmask, 4)
                    w4 = _shfl_idx_f32(my_w, cutlass.Int32(4))
                    if (vmask & cutlass.Uint32(16)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u40, u41, u42, u43, w4, a0, a1, a2, a3, a4, a5, a6, a7)
                    w5 = _shfl_idx_f32(my_w, cutlass.Int32(5))
                    if (vmask & cutlass.Uint32(32)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u50, u51, u52, u53, w5, a0, a1, a2, a3, a4, a5, a6, a7)
                    w6 = _shfl_idx_f32(my_w, cutlass.Int32(6))
                    if (vmask & cutlass.Uint32(64)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u60, u61, u62, u63, w6, a0, a1, a2, a3, a4, a5, a6, a7)
                    w7 = _shfl_idx_f32(my_w, cutlass.Int32(7))
                    if (vmask & cutlass.Uint32(128)) != cutlass.Uint32(0):
                        a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(u70, u71, u72, u73, w7, a0, a1, a2, a3, a4, a5, a6, a7)

            if hv < num_hvec:
                if cutlass.const_expr(enable_se):
                    if num_se > cutlass.Int32(0) and t_cur < se_n_live:
                        sg = cutlass.Float32(1.0)
                        if has_se_gate != cutlass.Int32(0):
                            sg = _ldg_nc_f32(se_gate.iterator + cutlass.Int64(t_cur))
                        if num_se == cutlass.Int32(1):
                            se_row0 = (se_b0 << cutlass.Int32(7)) + t_cur
                            a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(
                                dn_u32, se_row0, sg, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7,
                            )
                        else:
                            s_idx = cutlass.Int32(0)
                            while s_idx < num_se:
                                se_row = ((se_b0 + s_idx * se_nb) << cutlass.Int32(7)) + t_cur
                                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(
                                    dn_u32, se_row, sg, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7,
                                )
                                s_idx = s_idx + cutlass.Int32(1)
                if has_bias != cutlass.Int32(0):
                    bs = cutlass.Float32(1.0)
                    if has_bias_scale != cutlass.Int32(0):
                        bs = bias_scale[t_cur]
                    b_off = cutlass.Int64(t_cur) * h_u32 + col_u32
                    bu0, bu1, bu2, bu3 = _ldg_v4_u32(bias_u32.iterator + b_off)
                    a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(
                        bu0, bu1, bu2, bu3, bs, a0, a1, a2, a3, a4, a5, a6, a7,
                    )
                p0 = f32x2_to_bf16x2(a0, a1)
                p1 = f32x2_to_bf16x2(a2, a3)
                p2 = f32x2_to_bf16x2(a4, a5)
                p3 = f32x2_to_bf16x2(a6, a7)
                out_off = cutlass.Int64(t_cur) * h_u32 + col_u32
                _stg_v4_u32(out_u32.iterator + out_off, p0, p1, p2, p3)
        else:
            if hv < num_hvec:
                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)
                a2 = cutlass.Float32(0.0)
                a3 = cutlass.Float32(0.0)
                a4 = cutlass.Float32(0.0)
                a5 = cutlass.Float32(0.0)
                a6 = cutlass.Float32(0.0)
                a7 = cutlass.Float32(0.0)
                pair_base = cutlass.Int64(t_cur) * cutlass.Int64(topk)
                j = cutlass.Int32(0)
                while j < topk:
                    slot = slot_of_flat[pair_base + cutlass.Int64(j)]
                    w = topk_w[pair_base + cutlass.Int64(j)]
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(
                        dn_u32, slot, w, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7,
                    )
                    j = j + cutlass.Int32(1)
                if cutlass.const_expr(enable_se):
                    if num_se > cutlass.Int32(0) and t_cur < se_n_live:
                        sg = cutlass.Float32(1.0)
                        if has_se_gate != cutlass.Int32(0):
                            sg = _ldg_nc_f32(se_gate.iterator + cutlass.Int64(t_cur))
                        s_idx = cutlass.Int32(0)
                        while s_idx < num_se:
                            se_row = ((se_b0 + s_idx * se_nb) << cutlass.Int32(7)) + t_cur
                            a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_slot(
                                dn_u32, se_row, sg, h_u32, col_u32, a0, a1, a2, a3, a4, a5, a6, a7,
                            )
                            s_idx = s_idx + cutlass.Int32(1)
                if has_bias != cutlass.Int32(0):
                    bs = cutlass.Float32(1.0)
                    if has_bias_scale != cutlass.Int32(0):
                        bs = bias_scale[t_cur]
                    b_off = cutlass.Int64(t_cur) * h_u32 + col_u32
                    bu0, bu1, bu2, bu3 = _ldg_v4_u32(bias_u32.iterator + b_off)
                    a0, a1, a2, a3, a4, a5, a6, a7 = _accum_bf16x8_f32x2(
                        bu0, bu1, bu2, bu3, bs, a0, a1, a2, a3, a4, a5, a6, a7,
                    )
                p0 = f32x2_to_bf16x2(a0, a1)
                p1 = f32x2_to_bf16x2(a2, a3)
                p2 = f32x2_to_bf16x2(a4, a5)
                p3 = f32x2_to_bf16x2(a6, a7)
                out_off = cutlass.Int64(t_cur) * h_u32 + col_u32
                _stg_v4_u32(out_u32.iterator + out_off, p0, p1, p2, p3)

        first_iter = cutlass.Int32(0)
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
    if pdl != cutlass.Int32(0):
        _moe_combine_sm100_kernel(
            dn_u32, slot_of_flat, topk_w, out_u32, bias_u32, bias_scale,
            None, None, None,
            M, topk, H, has_bias, has_bias_scale, cutlass.Int32(0), pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SM100_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_combine_sm100_kernel(
            dn_u32, slot_of_flat, topk_w, out_u32, bias_u32, bias_scale,
            None, None, None,
            M, topk, H, has_bias, has_bias_scale, cutlass.Int32(0), pdl, False,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SM100_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def moe_combine_se_sm100(
    dn_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_u32: cute.Tensor,
    bias_u32: cute.Tensor,
    bias_scale: cute.Tensor,
    mBlk0: cute.Tensor,
    mMaskedM: cute.Tensor,
    se_gate: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    se_flags: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_combine_sm100_kernel(
            dn_u32, slot_of_flat, topk_w, out_u32, bias_u32, bias_scale,
            mBlk0, mMaskedM, se_gate,
            M, topk, H, has_bias, has_bias_scale, se_flags, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SM100_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_combine_sm100_kernel(
            dn_u32, slot_of_flat, topk_w, out_u32, bias_u32, bias_scale,
            mBlk0, mMaskedM, se_gate,
            M, topk, H, has_bias, has_bias_scale, se_flags, pdl, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_COMBINE_SM100_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 5. SM100 Token-Tile List Builder (for compact slot calls with slot_tiles=None)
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
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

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
    if pdl != cutlass.Int32(0):
        _moe_build_slot_tiles_sm100_kernel(
            masked_m, blk0, slot_tiles, num_groups, tiles_cap, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_build_slot_tiles_sm100_kernel(
            masked_m, blk0, slot_tiles, num_groups, tiles_cap, pdl,
        ).launch(
            grid=[1, 1, 1],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=False,
        )
