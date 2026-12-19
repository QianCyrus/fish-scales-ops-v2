"""Hopper (sm_90a) MoE expert weighted-sum combine kernel.

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.sm90.common import (
    f32x2_to_bf16x2,
    fast_divmod_u32,
    fma_rn_f32,
    ldg128_nc_v4_u32,
    pdl_prologue,
    stg128_v4_u32,
    unpack_bf16x2_to_f32_pair,
)

# 4. moe_combine (weighted sum + optional bias/bias_scale, 128-bit LDG/STG, PDL)
#    128-thread CTA (matching 0.3.0), fast-divmod (with 64-bit fallback >= 2^31),
#    strictly post-PDL routing + dn reads, two 4-wide LDG.128 bursts.
# =============================================================================

_COMBINE_THREADS = 128


@cute.jit
def _combine_accum_v4(
    a0: cutlass.Float32,
    a1: cutlass.Float32,
    a2: cutlass.Float32,
    a3: cutlass.Float32,
    a4: cutlass.Float32,
    a5: cutlass.Float32,
    a6: cutlass.Float32,
    a7: cutlass.Float32,
    w: cutlass.Float32,
    u0: cutlass.Uint32,
    u1: cutlass.Uint32,
    u2: cutlass.Uint32,
    u3: cutlass.Uint32,
):
    f0, f1 = unpack_bf16x2_to_f32_pair(u0)
    f2, f3 = unpack_bf16x2_to_f32_pair(u1)
    f4, f5 = unpack_bf16x2_to_f32_pair(u2)
    f6, f7 = unpack_bf16x2_to_f32_pair(u3)
    return (
        fma_rn_f32(w, f0, a0),
        fma_rn_f32(w, f1, a1),
        fma_rn_f32(w, f2, a2),
        fma_rn_f32(w, f3, a3),
        fma_rn_f32(w, f4, a4),
        fma_rn_f32(w, f5, a5),
        fma_rn_f32(w, f6, a6),
        fma_rn_f32(w, f7, a7),
    )


@cute.kernel
def _moe_combine_sm90_kernel(
    dn_u32: cute.Tensor,        # [rows * H // 2] uint32 (16B aligned)
    slot_of_flat: cute.Tensor,  # [M * topk] int32
    topk_w: cute.Tensor,        # [M * topk] float32
    out_u32: cute.Tensor,       # [M * H // 2] uint32 (16B aligned)
    bias_u32: cute.Tensor,      # [M * H // 2] uint32 (16B aligned, dummy when has_bias=0)
    bias_scale: cute.Tensor,    # [M] float32 (dummy when has_bias_scale=0)
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    hv_mul: cutlass.Int32,
    hv_slo: cutlass.Int32,
    hv_shi: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    # Order every routing & dn read strictly behind preceding stream kernels.
    # Fire early PREEXIT only for M <= 512 (latency-bound); at M > 512 combine saturates HBM
    # for 10-75 us so firing early causes SM/L2/HBM contention with downstream GEMMs / next layer.
    pdl_prologue(pdl, tidx, cutlass.Int32(0))
    if pdl != cutlass.Int32(0) and tidx == cutlass.Int32(0) and M <= cutlass.Int32(512):
        cute.arch.griddepcontrol_launch_dependents()

    num_hvec = H >> cutlass.Int32(3)  # 8 bf16 = 4 uint32 = 16 bytes
    num_hvec_i64 = cutlass.Int64(num_hvec)
    h_u32 = cutlass.Int64(H >> cutlass.Int32(1))
    total = cutlass.Int64(M) * num_hvec_i64
    stride = cutlass.Int64(gdim) * cutlass.Int64(_COMBINE_THREADS)
    idx = cutlass.Int64(bidx) * cutlass.Int64(_COMBINE_THREADS) + cutlass.Int64(tidx)
    fast = topk <= cutlass.Int32(8)
    use_u32_div = total <= cutlass.Int64(0x7FFFFFFF)

    while idx < total:
        t = cutlass.Int32(0)
        hv = cutlass.Int32(0)
        if use_u32_div:
            t, hv = fast_divmod_u32(cutlass.Int32(idx), num_hvec, hv_mul, hv_slo, hv_shi)
        else:
            t64 = idx // num_hvec_i64
            t = cutlass.Int32(t64)
            hv = cutlass.Int32(idx - t64 * num_hvec_i64)
        col_u32 = cutlass.Int64(hv) << cutlass.Int64(2)

        a0 = cutlass.Float32(0.0)
        a1 = cutlass.Float32(0.0)
        a2 = cutlass.Float32(0.0)
        a3 = cutlass.Float32(0.0)
        a4 = cutlass.Float32(0.0)
        a5 = cutlass.Float32(0.0)
        a6 = cutlass.Float32(0.0)
        a7 = cutlass.Float32(0.0)

        if fast:
            pb = cutlass.Int64(t) * cutlass.Int64(topk)
            s0 = slot_of_flat[pb + cutlass.Int64(0)] if cutlass.Int32(0) < topk else cutlass.Int32(-1)
            w0 = topk_w[pb + cutlass.Int64(0)] if cutlass.Int32(0) < topk else cutlass.Float32(0.0)
            s1 = slot_of_flat[pb + cutlass.Int64(1)] if cutlass.Int32(1) < topk else cutlass.Int32(-1)
            w1 = topk_w[pb + cutlass.Int64(1)] if cutlass.Int32(1) < topk else cutlass.Float32(0.0)
            s2 = slot_of_flat[pb + cutlass.Int64(2)] if cutlass.Int32(2) < topk else cutlass.Int32(-1)
            w2 = topk_w[pb + cutlass.Int64(2)] if cutlass.Int32(2) < topk else cutlass.Float32(0.0)
            s3 = slot_of_flat[pb + cutlass.Int64(3)] if cutlass.Int32(3) < topk else cutlass.Int32(-1)
            w3 = topk_w[pb + cutlass.Int64(3)] if cutlass.Int32(3) < topk else cutlass.Float32(0.0)
            s4 = slot_of_flat[pb + cutlass.Int64(4)] if cutlass.Int32(4) < topk else cutlass.Int32(-1)
            w4 = topk_w[pb + cutlass.Int64(4)] if cutlass.Int32(4) < topk else cutlass.Float32(0.0)
            s5 = slot_of_flat[pb + cutlass.Int64(5)] if cutlass.Int32(5) < topk else cutlass.Int32(-1)
            w5 = topk_w[pb + cutlass.Int64(5)] if cutlass.Int32(5) < topk else cutlass.Float32(0.0)
            s6 = slot_of_flat[pb + cutlass.Int64(6)] if cutlass.Int32(6) < topk else cutlass.Int32(-1)
            w6 = topk_w[pb + cutlass.Int64(6)] if cutlass.Int32(6) < topk else cutlass.Float32(0.0)
            s7 = slot_of_flat[pb + cutlass.Int64(7)] if cutlass.Int32(7) < topk else cutlass.Int32(-1)
            w7 = topk_w[pb + cutlass.Int64(7)] if cutlass.Int32(7) < topk else cutlass.Float32(0.0)

            # Burst 1: slots 0..3 overlapped LDG.128 -> FMA reduction (keeps regs <= 64 -> 8 CTAs/SM)
            r00 = cutlass.Uint32(0)
            r01 = cutlass.Uint32(0)
            r02 = cutlass.Uint32(0)
            r03 = cutlass.Uint32(0)
            r10 = cutlass.Uint32(0)
            r11 = cutlass.Uint32(0)
            r12 = cutlass.Uint32(0)
            r13 = cutlass.Uint32(0)
            r20 = cutlass.Uint32(0)
            r21 = cutlass.Uint32(0)
            r22 = cutlass.Uint32(0)
            r23 = cutlass.Uint32(0)
            r30 = cutlass.Uint32(0)
            r31 = cutlass.Uint32(0)
            r32 = cutlass.Uint32(0)
            r33 = cutlass.Uint32(0)

            if s0 >= cutlass.Int32(0):
                r00, r01, r02, r03 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s0) * h_u32 + col_u32)
            if s1 >= cutlass.Int32(0):
                r10, r11, r12, r13 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s1) * h_u32 + col_u32)
            if s2 >= cutlass.Int32(0):
                r20, r21, r22, r23 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s2) * h_u32 + col_u32)
            if s3 >= cutlass.Int32(0):
                r30, r31, r32, r33 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s3) * h_u32 + col_u32)

            if s0 >= cutlass.Int32(0):
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w0, r00, r01, r02, r03)
            if s1 >= cutlass.Int32(0):
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w1, r10, r11, r12, r13)
            if s2 >= cutlass.Int32(0):
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w2, r20, r21, r22, r23)
            if s3 >= cutlass.Int32(0):
                a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w3, r30, r31, r32, r33)

            # Burst 2: slots 4..7 overlapped LDG.128 -> FMA reduction (only when topk > 4)
            if topk > cutlass.Int32(4):
                if s4 >= cutlass.Int32(0):
                    r00, r01, r02, r03 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s4) * h_u32 + col_u32)
                if s5 >= cutlass.Int32(0):
                    r10, r11, r12, r13 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s5) * h_u32 + col_u32)
                if s6 >= cutlass.Int32(0):
                    r20, r21, r22, r23 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s6) * h_u32 + col_u32)
                if s7 >= cutlass.Int32(0):
                    r30, r31, r32, r33 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(s7) * h_u32 + col_u32)

                if s4 >= cutlass.Int32(0):
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w4, r00, r01, r02, r03)
                if s5 >= cutlass.Int32(0):
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w5, r10, r11, r12, r13)
                if s6 >= cutlass.Int32(0):
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w6, r20, r21, r22, r23)
                if s7 >= cutlass.Int32(0):
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w7, r30, r31, r32, r33)
        else:
            pair_base = cutlass.Int64(t) * cutlass.Int64(topk)
            j = cutlass.Int32(0)
            while j < topk:
                slot = slot_of_flat[pair_base + cutlass.Int64(j)]
                if slot >= cutlass.Int32(0):
                    w = topk_w[pair_base + cutlass.Int64(j)]
                    u0, u1, u2, u3 = ldg128_nc_v4_u32(dn_u32.iterator + cutlass.Int64(slot) * h_u32 + col_u32)
                    a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, w, u0, u1, u2, u3)
                j = j + cutlass.Int32(1)

        if has_bias != cutlass.Int32(0):
            bs = bias_scale[t] if has_bias_scale != cutlass.Int32(0) else cutlass.Float32(1.0)
            bu0, bu1, bu2, bu3 = ldg128_nc_v4_u32(bias_u32.iterator + cutlass.Int64(t) * h_u32 + col_u32)
            a0, a1, a2, a3, a4, a5, a6, a7 = _combine_accum_v4(a0, a1, a2, a3, a4, a5, a6, a7, bs, bu0, bu1, bu2, bu3)

        p0 = f32x2_to_bf16x2(a0, a1)
        p1 = f32x2_to_bf16x2(a2, a3)
        p2 = f32x2_to_bf16x2(a4, a5)
        p3 = f32x2_to_bf16x2(a6, a7)
        stg128_v4_u32(out_u32.iterator + cutlass.Int64(t) * h_u32 + col_u32, p0, p1, p2, p3)
        idx = idx + stride


@cute.jit
def moe_combine_sm90(
    dn_u32: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_u32: cute.Tensor,
    bias_u32: cute.Tensor,
    bias_scale: cute.Tensor,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    hv_mul: cutlass.Int32,
    hv_slo: cutlass.Int32,
    hv_shi: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_combine_sm90_kernel(
            dn_u32,
            slot_of_flat,
            topk_w,
            out_u32,
            bias_u32,
            bias_scale,
            M,
            topk,
            H,
            hv_mul,
            hv_slo,
            hv_shi,
            has_bias,
            has_bias_scale,
            pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_COMBINE_THREADS, 1, 1], stream=stream, use_pdl=True)
    else:
        _moe_combine_sm90_kernel(
            dn_u32,
            slot_of_flat,
            topk_w,
            out_u32,
            bias_u32,
            bias_scale,
            M,
            topk,
            H,
            hv_mul,
            hv_slo,
            hv_shi,
            has_bias,
            has_bias_scale,
            pdl,
        ).launch(grid=[grid_x, 1, 1], block=[_COMBINE_THREADS, 1, 1], stream=stream, use_pdl=False)
