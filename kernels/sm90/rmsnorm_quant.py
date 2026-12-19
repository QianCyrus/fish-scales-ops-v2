"""NVIDIA H200 (sm_90a) CuTe-DSL producer-fused RMSNorm + 1x128 FP8 activation quantizer.

Single-responsibility Hopper quantizer module under `kernels/sm90/` (~360 lines, zero cross-arch
imports). Compiled offline via `build/aot_build.py --arch sm_90a`.

Design highlights:
  - 80-register (`REG=80/96, STACK=0, LOCAL=0`, 32 B logical SMEM, default L1/SMEM carveout so back-to-back
    WGMMA GEMMs never pay an L1/SMEM carveout reconfiguration flush) 1-pass Cold-L2 `LDG.128` row
    prefetch for `K <= 12288`, plus multi-pass streaming fallback for arbitrary `K > 12288`.
  - IEEE FP32 variance reduction with `MUFU.RSQ` + guarded Newton-Raphson refinement (`+Inf` safe),
    BF16 rounding, `activation_contract v1` `bf16(1e-10)` floor (`0x2EDC0000`), and zeroed
    `[M, align4(M))` padded scale rows.
  - Wave-aware PDL (`pdl=0` off, `pdl=1` single-wave early `launch_dependents` when `m_pad <= sm_count`,
    `pdl=2` multi-wave late `pdl_epilogue_rethread` when `m_pad > sm_count` to prevent GEMM SM preemption).

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.utils import SmemAllocator

from kernels.sm90.common import (
    add_rn_f32,
    div_rn_f32,
    f32x2_to_bf16x2,
    fabs_f32,
    fma_rn_f32,
    fmax_f32,
    fp8x4_from_floats,
    keep_live_i64,
    ldg128_nc_v4_u32,
    lds_f32,
    mul_rn_f32,
    pdl_epilogue_rethread,
    pdl_prologue,
    prefetch_l1,
    reduce_max_8lanes_masked,
    shfl_bfly_f32,
    smem_ptr_to_u32,
    stg128_v4_u32,
    sts_f32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)

_THREADS = 256
_WARPS = 8
_GROUPS_PER_STEP = _THREADS // 8  # 32 groups of 128 elements = 4096 elements/step
_FAST_MAX_GROUPS = _GROUPS_PER_STEP * 3  # 96 groups = K <= 12288 in-register fast path
_FLOOR_BF16_BITS = 0x2EDC0000     # float32(bf16(1e-10f)) — activation contract v1


@cute.jit
def _acc_sq_u32x4(
    acc: cutlass.Float32,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
) -> cutlass.Float32:
    f0, f1 = unpack_bf16x2_to_f32_pair(w0)
    acc = fma_rn_f32(f0, f0, acc)
    acc = fma_rn_f32(f1, f1, acc)
    f2, f3 = unpack_bf16x2_to_f32_pair(w1)
    acc = fma_rn_f32(f2, f2, acc)
    acc = fma_rn_f32(f3, f3, acc)
    f4, f5 = unpack_bf16x2_to_f32_pair(w2)
    acc = fma_rn_f32(f4, f4, acc)
    acc = fma_rn_f32(f5, f5, acc)
    f6, f7 = unpack_bf16x2_to_f32_pair(w3)
    acc = fma_rn_f32(f6, f6, acc)
    acc = fma_rn_f32(f7, f7, acc)
    return acc


@cute.jit
def _norm_bf16x2_mx(
    xu: cutlass.Uint32,
    wu: cutlass.Uint32,
    rstd: cutlass.Float32,
):
    x0, x1 = unpack_bf16x2_to_f32_pair(xu)
    w0, w1 = unpack_bf16x2_to_f32_pair(wu)
    bf2 = f32x2_to_bf16x2(mul_rn_f32(mul_rn_f32(x0, rstd), w0), mul_rn_f32(mul_rn_f32(x1, rstd), w1))
    a0, a1 = unpack_bf16x2_to_f32_pair(bf2)
    return bf2, fmax_f32(fabs_f32(a0), fabs_f32(a1))


@cute.jit
def _fp8x4_from_bf16x2_pair(
    bf_lo: cutlass.Uint32,
    bf_hi: cutlass.Uint32,
    qs: cutlass.Float32,
) -> cutlass.Uint32:
    a0, a1 = unpack_bf16x2_to_f32_pair(bf_lo)
    a2, a3 = unpack_bf16x2_to_f32_pair(bf_hi)
    return fp8x4_from_floats(mul_rn_f32(a0, qs), mul_rn_f32(a1, qs), mul_rn_f32(a2, qs), mul_rn_f32(a3, qs))


@cute.jit
def _quant_store_group_nwptr(
    u0: cutlass.Uint32,
    u1: cutlass.Uint32,
    u2: cutlass.Uint32,
    u3: cutlass.Uint32,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    v2: cutlass.Uint32,
    v3: cutlass.Uint32,
    nw_ptr: cute.Pointer,
    rstd: cutlass.Float32,
    sub_mask: cutlass.Uint32,
    amax_floor: cutlass.Float32,
    sub: cutlass.Int32,
    out_ptr: cute.Pointer,
    scales_f32: cute.Tensor,
    s_idx: cutlass.Int64,
):
    w0, w1, w2, w3 = ldg128_nc_v4_u32(nw_ptr)
    p0, m0 = _norm_bf16x2_mx(u0, w0, rstd)
    p1, m1 = _norm_bf16x2_mx(u1, w1, rstd)
    mx = fmax_f32(m0, m1)
    p2, m2 = _norm_bf16x2_mx(u2, w2, rstd)
    mx = fmax_f32(mx, m2)
    p3, m3 = _norm_bf16x2_mx(u3, w3, rstd)
    mx = fmax_f32(mx, m3)

    z0, z1, z2, z3 = ldg128_nc_v4_u32(nw_ptr + cutlass.Int64(8))
    q0, n0 = _norm_bf16x2_mx(v0, z0, rstd)
    mx = fmax_f32(mx, n0)
    q1, n1 = _norm_bf16x2_mx(v1, z1, rstd)
    mx = fmax_f32(mx, n1)
    q2, n2 = _norm_bf16x2_mx(v2, z2, rstd)
    mx = fmax_f32(mx, n2)
    q3, n3 = _norm_bf16x2_mx(v3, z3, rstd)
    mx = fmax_f32(mx, n3)

    amax = fmax_f32(reduce_max_8lanes_masked(mx, sub_mask), amax_floor)
    qs = div_rn_f32(cutlass.Float32(448.0), amax)

    o0 = _fp8x4_from_bf16x2_pair(p0, p1, qs)
    o1 = _fp8x4_from_bf16x2_pair(p2, p3, qs)
    o2 = _fp8x4_from_bf16x2_pair(q0, q1, qs)
    o3 = _fp8x4_from_bf16x2_pair(q2, q3, qs)
    stg128_v4_u32(out_ptr, o0, o1, o2, o3)
    if sub == cutlass.Int32(0):
        scales_f32[s_idx] = div_rn_f32(cutlass.Float32(1.0), qs)


@cute.struct
class _RmsNormRedShared:
    s_red: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, _WARPS], 32]


@cute.kernel
def _rmsnorm_quantize_1x128_sm90_kernel(
    x_bf16: cute.Tensor,      # [M, K] bfloat16 (16B aligned)
    nw_bf16: cute.Tensor,     # [K] bfloat16 (16B aligned)
    out_fp8: cute.Tensor,     # [M, K] float8_e4m3fn (16B aligned)
    scales_f32: cute.Tensor,  # [(K // 128) * m_pad] float32 (K-major physical buffer)
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    inv_k: cutlass.Float32,
    eps: cutlass.Float32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdimx, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1) if pdl == cutlass.Int32(1) else cutlass.Int32(0))

    smem = SmemAllocator()
    storage = smem.allocate(_RmsNormRedShared)
    s_red_base = smem_ptr_to_u32(storage.s_red.data_ptr())

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    sub_mask = cutlass.Uint32(0xFF) << cutlass.Uint32(lane & cutlass.Int32(24))
    amax_floor = u32_as_float(cutlass.Uint32(_FLOOR_BF16_BITS))
    k_groups = K >> cutlass.Int32(7)
    fast_reg = (k_groups <= cutlass.Int32(_FAST_MAX_GROUPS)) and (M > cutlass.Int32(0))

    row = bidx
    while row < m_pad:
        if row >= M:
            if (tidx & cutlass.Int32(7)) == cutlass.Int32(0):
                kb_z = tidx >> cutlass.Int32(3)
                while kb_z < k_groups:
                    z_idx = keep_live_i64(cutlass.Int64(kb_z) * cutlass.Int64(m_pad) + cutlass.Int64(row))
                    scales_f32[z_idx] = cutlass.Float32(0.0)
                    kb_z = kb_z + cutlass.Int32(_GROUPS_PER_STEP)
        elif fast_reg:
            if row != bidx:
                cute.arch.sync_threads()
            row_base = cutlass.Int64(row) * cutlass.Int64(K)

            xu0_0 = cutlass.Uint32(0); xu0_1 = cutlass.Uint32(0); xu0_2 = cutlass.Uint32(0); xu0_3 = cutlass.Uint32(0)
            xv0_0 = cutlass.Uint32(0); xv0_1 = cutlass.Uint32(0); xv0_2 = cutlass.Uint32(0); xv0_3 = cutlass.Uint32(0)
            xu1_0 = cutlass.Uint32(0); xu1_1 = cutlass.Uint32(0); xu1_2 = cutlass.Uint32(0); xu1_3 = cutlass.Uint32(0)
            xv1_0 = cutlass.Uint32(0); xv1_1 = cutlass.Uint32(0); xv1_2 = cutlass.Uint32(0); xv1_3 = cutlass.Uint32(0)
            xu2_0 = cutlass.Uint32(0); xu2_1 = cutlass.Uint32(0); xu2_2 = cutlass.Uint32(0); xu2_3 = cutlass.Uint32(0)
            xv2_0 = cutlass.Uint32(0); xv2_1 = cutlass.Uint32(0); xv2_2 = cutlass.Uint32(0); xv2_3 = cutlass.Uint32(0)

            grp0 = tidx >> cutlass.Int32(3)
            e0_ld = cutlass.Int64(tidx << cutlass.Int32(4))
            pf_nw = (tidx & cutlass.Int32(3)) == cutlass.Int32(0)
            nw_base = cutlass.Int64(nw_bf16.iterator.toint()) + (e0_ld << cutlass.Int64(1))
            x_ptr0 = x_bf16.iterator + row_base + e0_ld
            if grp0 < k_groups:
                if pf_nw:
                    prefetch_l1(nw_base)
                xu0_0, xu0_1, xu0_2, xu0_3 = ldg128_nc_v4_u32(x_ptr0)
                xv0_0, xv0_1, xv0_2, xv0_3 = ldg128_nc_v4_u32(x_ptr0 + cutlass.Int64(8))
            if (grp0 + cutlass.Int32(32)) < k_groups:
                if pf_nw:
                    prefetch_l1(nw_base + cutlass.Int64(8192))
                xu1_0, xu1_1, xu1_2, xu1_3 = ldg128_nc_v4_u32(x_ptr0 + cutlass.Int64(4096))
                xv1_0, xv1_1, xv1_2, xv1_3 = ldg128_nc_v4_u32(x_ptr0 + cutlass.Int64(4104))
            if (grp0 + cutlass.Int32(64)) < k_groups:
                if pf_nw:
                    prefetch_l1(nw_base + cutlass.Int64(16384))
                xu2_0, xu2_1, xu2_2, xu2_3 = ldg128_nc_v4_u32(x_ptr0 + cutlass.Int64(8192))
                xv2_0, xv2_1, xv2_2, xv2_3 = ldg128_nc_v4_u32(x_ptr0 + cutlass.Int64(8200))

            sum_sq = cutlass.Float32(0.0)
            if grp0 < k_groups:
                sum_sq = _acc_sq_u32x4(sum_sq, xu0_0, xu0_1, xu0_2, xu0_3)
                sum_sq = _acc_sq_u32x4(sum_sq, xv0_0, xv0_1, xv0_2, xv0_3)
            if (grp0 + cutlass.Int32(32)) < k_groups:
                sum_sq = _acc_sq_u32x4(sum_sq, xu1_0, xu1_1, xu1_2, xu1_3)
                sum_sq = _acc_sq_u32x4(sum_sq, xv1_0, xv1_1, xv1_2, xv1_3)
            if (grp0 + cutlass.Int32(64)) < k_groups:
                sum_sq = _acc_sq_u32x4(sum_sq, xu2_0, xu2_1, xu2_2, xu2_3)
                sum_sq = _acc_sq_u32x4(sum_sq, xv2_0, xv2_1, xv2_2, xv2_3)

            sum_sq = add_rn_f32(sum_sq, shfl_bfly_f32(sum_sq, cutlass.Int32(16)))
            sum_sq = add_rn_f32(sum_sq, shfl_bfly_f32(sum_sq, cutlass.Int32(8)))
            sum_sq = add_rn_f32(sum_sq, shfl_bfly_f32(sum_sq, cutlass.Int32(4)))
            sum_sq = add_rn_f32(sum_sq, shfl_bfly_f32(sum_sq, cutlass.Int32(2)))
            sum_sq = add_rn_f32(sum_sq, shfl_bfly_f32(sum_sq, cutlass.Int32(1)))
            if lane == cutlass.Int32(0):
                sts_f32(s_red_base + cutlass.Uint32(warp << cutlass.Int32(2)), sum_sq)
            cute.arch.sync_threads()

            total_sq = lds_f32(s_red_base + cutlass.Uint32((lane & cutlass.Int32(7)) << cutlass.Int32(2)))
            total_sq = add_rn_f32(total_sq, shfl_bfly_f32(total_sq, cutlass.Int32(4)))
            total_sq = add_rn_f32(total_sq, shfl_bfly_f32(total_sq, cutlass.Int32(2)))
            total_sq = add_rn_f32(total_sq, shfl_bfly_f32(total_sq, cutlass.Int32(1)))
            mean_sq = fma_rn_f32(total_sq, inv_k, eps)
            r0 = cute.math.rsqrt(mean_sq, fastmath=True)
            half_m = mul_rn_f32(mean_sq, cutlass.Float32(-0.5))
            rstd = (
                cutlass.Float32(0.0)
                if r0 == cutlass.Float32(0.0)
                else mul_rn_f32(r0, fma_rn_f32(half_m, mul_rn_f32(r0, r0), cutlass.Float32(1.5)))
            )

            e0_st = cutlass.Int64(tidx << cutlass.Int32(4))
            sub_st = tidx & cutlass.Int32(7)
            grp_st = tidx >> cutlass.Int32(3)
            nw_ptr0 = nw_bf16.iterator + e0_st
            out_ptr0 = out_fp8.iterator + cutlass.Int64(row) * cutlass.Int64(K) + e0_st
            m_pad64 = cutlass.Int64(m_pad)
            if grp_st < k_groups:
                s0 = keep_live_i64(cutlass.Int64(grp_st) * m_pad64 + cutlass.Int64(row))
                _quant_store_group_nwptr(
                    xu0_0, xu0_1, xu0_2, xu0_3, xv0_0, xv0_1, xv0_2, xv0_3,
                    nw_ptr0,
                    rstd, sub_mask, amax_floor, sub_st,
                    out_ptr0,
                    scales_f32, s0,
                )
            if (grp_st + cutlass.Int32(32)) < k_groups:
                s1 = keep_live_i64(cutlass.Int64(grp_st + cutlass.Int32(32)) * m_pad64 + cutlass.Int64(row))
                _quant_store_group_nwptr(
                    xu1_0, xu1_1, xu1_2, xu1_3, xv1_0, xv1_1, xv1_2, xv1_3,
                    nw_ptr0 + cutlass.Int64(4096),
                    rstd, sub_mask, amax_floor, sub_st,
                    out_ptr0 + cutlass.Int64(4096),
                    scales_f32, s1,
                )
            if (grp_st + cutlass.Int32(64)) < k_groups:
                s2 = keep_live_i64(cutlass.Int64(grp_st + cutlass.Int32(64)) * m_pad64 + cutlass.Int64(row))
                _quant_store_group_nwptr(
                    xu2_0, xu2_1, xu2_2, xu2_3, xv2_0, xv2_1, xv2_2, xv2_3,
                    nw_ptr0 + cutlass.Int64(8192),
                    rstd, sub_mask, amax_floor, sub_st,
                    out_ptr0 + cutlass.Int64(8192),
                    scales_f32, s2,
                )
        else:
            if row != bidx:
                cute.arch.sync_threads()
            row_base = cutlass.Int64(row) * cutlass.Int64(K)
            sum_sq = cutlass.Float32(0.0)
            sub_elem = (tidx & cutlass.Int32(7)) << cutlass.Int32(4)
            kb = tidx >> cutlass.Int32(3)
            while kb < k_groups:
                el = row_base + cutlass.Int64((kb << cutlass.Int32(7)) + sub_elem)
                u0, u1, u2, u3 = ldg128_nc_v4_u32(x_bf16.iterator + el)
                v0, v1, v2, v3 = ldg128_nc_v4_u32(x_bf16.iterator + el + cutlass.Int64(8))
                sum_sq = _acc_sq_u32x4(sum_sq, u0, u1, u2, u3)
                sum_sq = _acc_sq_u32x4(sum_sq, v0, v1, v2, v3)
                kb = kb + cutlass.Int32(_GROUPS_PER_STEP)

            sum_sq = add_rn_f32(sum_sq, shfl_bfly_f32(sum_sq, cutlass.Int32(16)))
            sum_sq = add_rn_f32(sum_sq, shfl_bfly_f32(sum_sq, cutlass.Int32(8)))
            sum_sq = add_rn_f32(sum_sq, shfl_bfly_f32(sum_sq, cutlass.Int32(4)))
            sum_sq = add_rn_f32(sum_sq, shfl_bfly_f32(sum_sq, cutlass.Int32(2)))
            sum_sq = add_rn_f32(sum_sq, shfl_bfly_f32(sum_sq, cutlass.Int32(1)))
            if lane == cutlass.Int32(0):
                sts_f32(s_red_base + cutlass.Uint32(warp << cutlass.Int32(2)), sum_sq)
            cute.arch.sync_threads()

            total_sq = lds_f32(s_red_base + cutlass.Uint32((lane & cutlass.Int32(7)) << cutlass.Int32(2)))
            total_sq = add_rn_f32(total_sq, shfl_bfly_f32(total_sq, cutlass.Int32(4)))
            total_sq = add_rn_f32(total_sq, shfl_bfly_f32(total_sq, cutlass.Int32(2)))
            total_sq = add_rn_f32(total_sq, shfl_bfly_f32(total_sq, cutlass.Int32(1)))
            mean_sq = fma_rn_f32(total_sq, inv_k, eps)
            r0 = cute.math.rsqrt(mean_sq, fastmath=True)
            half_m = mul_rn_f32(mean_sq, cutlass.Float32(-0.5))
            rstd = (
                cutlass.Float32(0.0)
                if r0 == cutlass.Float32(0.0)
                else mul_rn_f32(r0, fma_rn_f32(half_m, mul_rn_f32(r0, r0), cutlass.Float32(1.5)))
            )

            sub_l = tidx & cutlass.Int32(7)
            sub_el = sub_l << cutlass.Int32(4)
            kb = tidx >> cutlass.Int32(3)
            while kb < k_groups:
                e_off = cutlass.Int64((kb << cutlass.Int32(7)) + sub_el)
                el = row_base + e_off
                u0, u1, u2, u3 = ldg128_nc_v4_u32(x_bf16.iterator + el)
                v0, v1, v2, v3 = ldg128_nc_v4_u32(x_bf16.iterator + el + cutlass.Int64(8))
                s_idx = keep_live_i64(cutlass.Int64(kb) * cutlass.Int64(m_pad) + cutlass.Int64(row))
                _quant_store_group_nwptr(
                    u0, u1, u2, u3, v0, v1, v2, v3,
                    nw_bf16.iterator + e_off,
                    rstd, sub_mask, amax_floor, sub_l,
                    out_fp8.iterator + el,
                    scales_f32, s_idx,
                )
                kb = kb + cutlass.Int32(_GROUPS_PER_STEP)
        row = row + gdimx
    if pdl == cutlass.Int32(2):
        pdl_epilogue_rethread(cutlass.Int32(1))


@cute.jit
def rmsnorm_quantize_1x128_sm90(
    x_bf16: cute.Tensor,
    nw_bf16: cute.Tensor,
    out_fp8: cute.Tensor,
    scales_f32: cute.Tensor,
    M: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    inv_k: cutlass.Float32,
    eps: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    smem_bytes = _RmsNormRedShared.size_in_bytes()
    if pdl != cutlass.Int32(0):
        _rmsnorm_quantize_1x128_sm90_kernel(
            x_bf16, nw_bf16, out_fp8, scales_f32, M, K, m_pad, inv_k, eps, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], smem=smem_bytes, stream=stream, use_pdl=True)
    else:
        _rmsnorm_quantize_1x128_sm90_kernel(
            x_bf16, nw_bf16, out_fp8, scales_f32, M, K, m_pad, inv_k, eps, pdl
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], smem=smem_bytes, stream=stream, use_pdl=False)
