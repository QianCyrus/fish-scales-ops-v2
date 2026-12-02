"""SM120 (RTX 5090 / sm_120a) block-FP8 (1x128 x 128x128) and BF16 dense GEMM kernels.

Provides:
- dense_bsfp8_sm120: single-launch block-FP8 1x128 x 128x128 GEMM -> BF16 [M, N],
  using native SM120 mma_m16n8k32_mxf8_f32 with each 1x128 UE8M0 scale byte broadcast
  across all four 32-element sub-blocks of each 128-element K-block (supports arbitrary
  K % 128 == 0, including K % 512 != 0, and arbitrary N >= 1)
- dense_bsfp8_splitk_sm120: K-split block-FP8 GEMM -> FP32 partials [split_k, M, N]
  (reduced by dense_splitk_reduce_bf16_sm120)
- dense_bf16_sm120: BF16 dense GEMM x @ w^T -> BF16 [M, N] using native
  mma_m16n8k16_bf16_f32 (fast 16B cp.async 2-stage path when aligned & K%32==0,
  bit-identical general scalar-stage path for arbitrary K and 2B/4B-aligned views)

Architecture:
- CTA tile BM=64, BN=128, BK=64B (64 FP8 or 32 BF16) with 2-stage cp.async.cg pipeline
- 256 threads (8 warps arranged 2x4 -> 32x32 per warp -> 32 fp32 accumulators/thread)
- 2 CTAs/SM occupancy (min_blocks_per_mp=2 -> 16 warps/SM, <=128 regs/thread, STACK=0, LOCAL=0)

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from kernels.common.epilogue import (
    cp_async16,
    ldg32_nc,
    ldmatrix_x4,
    lds128,
    lds32,
    min_i32,
    stg128_u32,
    stg64_f32,
    sts16,
    sts32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import (
    f32x2_to_bf16x2,
    mma_m16n8k16_bf16_f32,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.sync import pdl_prologue

_THREADS = 256
# 2 stages * (64*64 A + 128*64 B = 12288 B) = 24576 B; + 1024 B scales (sSA at 24576, sSB at 25088)
_SMEM_BYTES_BSFP8 = 25600
_SMEM_BYTES_BF16 = 24576


# =============================================================================
# Shared Block-FP8 (1x128 x 128x128) Helpers
# =============================================================================

@cute.jit
def _bsfp8_compute_stage(
    stage_base: cutlass.Uint32,
    smem_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sSA_off: cutlass.Uint32,
    sSB_off: cutlass.Uint32,
    acc: cute.Tensor,
):
    sfa0 = lds32(smem_base + sSA_off)
    sfa1 = lds32(smem_base + sSA_off + cutlass.Uint32(64))

    # First k32 half (bytes 0..31 of BK=64) - byte 0 of shifted sfa/sfb
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    for np in cutlass.range_constexpr(2):
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(np * 1024))
        sfb0 = lds32(smem_base + sSB_off + cutlass.Uint32(np * 64))
        sfb1 = lds32(smem_base + sSB_off + cutlass.Uint32(np * 64 + 32))
        ni0 = 2 * np
        ni1 = 2 * np + 1
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[0, ni0, 0], acc[0, ni0, 1], acc[0, ni0, 2], acc[0, ni0, 3],
            a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, 0, 0,
        )
        acc[0, ni0, 0] = r0
        acc[0, ni0, 1] = r1
        acc[0, ni0, 2] = r2
        acc[0, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[0, ni1, 0], acc[0, ni1, 1], acc[0, ni1, 2], acc[0, ni1, 3],
            a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, 0, 0,
        )
        acc[0, ni1, 0] = r0
        acc[0, ni1, 1] = r1
        acc[0, ni1, 2] = r2
        acc[0, ni1, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, ni0, 0], acc[1, ni0, 1], acc[1, ni0, 2], acc[1, ni0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, 0, 0,
        )
        acc[1, ni0, 0] = r0
        acc[1, ni0, 1] = r1
        acc[1, ni0, 2] = r2
        acc[1, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, ni1, 0], acc[1, ni1, 1], acc[1, ni1, 2], acc[1, ni1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, 0, 0,
        )
        acc[1, ni1, 0] = r0
        acc[1, ni1, 1] = r1
        acc[1, ni1, 2] = r2
        acc[1, ni1, 3] = r3

    # Second k32 half (bytes 32..63 of BK=64) - same 1x128 scale byte in byte 0
    ldA_off1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB_off1 = ldB_off0 ^ cutlass.Uint32(32)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off1)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off1 + cutlass.Uint32(1024))
    for np in cutlass.range_constexpr(2):
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off1 + cutlass.Uint32(np * 1024))
        sfb0 = lds32(smem_base + sSB_off + cutlass.Uint32(np * 64))
        sfb1 = lds32(smem_base + sSB_off + cutlass.Uint32(np * 64 + 32))
        ni0 = 2 * np
        ni1 = 2 * np + 1
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[0, ni0, 0], acc[0, ni0, 1], acc[0, ni0, 2], acc[0, ni0, 3],
            a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, 0, 0,
        )
        acc[0, ni0, 0] = r0
        acc[0, ni0, 1] = r1
        acc[0, ni0, 2] = r2
        acc[0, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[0, ni1, 0], acc[0, ni1, 1], acc[0, ni1, 2], acc[0, ni1, 3],
            a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, 0, 0,
        )
        acc[0, ni1, 0] = r0
        acc[0, ni1, 1] = r1
        acc[0, ni1, 2] = r2
        acc[0, ni1, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, ni0, 0], acc[1, ni0, 1], acc[1, ni0, 2], acc[1, ni0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, 0, 0,
        )
        acc[1, ni0, 0] = r0
        acc[1, ni0, 1] = r1
        acc[1, ni0, 2] = r2
        acc[1, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, ni1, 0], acc[1, ni1, 1], acc[1, ni1, 2], acc[1, ni1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, 0, 0,
        )
        acc[1, ni1, 0] = r0
        acc[1, ni1, 1] = r1
        acc[1, ni1, 2] = r2
        acc[1, ni1, 3] = r3


@cute.jit
def _bsfp8_mma_mainloop(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    smem_base: cutlass.Uint32,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    kb_start: cutlass.Int32,
    kb_end: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)   # 0..1
    warp_n = warp_id & cutlass.Int32(3)    # 0..3

    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sSA_off = cutlass.Uint32(24576 + (la_row << cutlass.Int32(2)))
    sSB_off = cutlass.Uint32(25088 + (lb_row << cutlass.Int32(2)))

    # Warp-uniform 1-thread-per-scale SMEM staging
    sS_addr = smem_base + cutlass.Uint32(24576) + cutlass.Uint32(tidx << cutlass.Int32(2))
    has_scale = (tidx >> cutlass.Int32(6)) != cutlass.Int32(1)
    gS_base = cutlass.Uint64(0)
    gS_stride = cutlass.Int64(0)
    if tidx < cutlass.Int32(64):
        r_sc = min_i32(m0 + tidx, M - cutlass.Int32(1))
        gS_base = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(r_sc) << cutlass.Int64(2))
        gS_stride = cutlass.Int64(sx_stride) << cutlass.Int64(2)
    elif tidx >= cutlass.Int32(128):
        r_sc = min_i32(n0 + (tidx - cutlass.Int32(128)), N - cutlass.Int32(1))
        gS_base = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(r_sc) << cutlass.Int64(2))
        gS_stride = cutlass.Int64(sw_stride) << cutlass.Int64(2)

    t_row = tidx >> cutlass.Int32(2)
    t_chunk = tidx & cutlass.Int32(3)
    sw_c = t_chunk ^ ((t_row >> cutlass.Int32(1)) & cutlass.Int32(3))
    sA_off = cutlass.Uint32((t_row << cutlass.Int32(6)) + (sw_c << cutlass.Int32(4)))

    ga_r = m0 + t_row
    gb_r0 = n0 + t_row
    gb_r1 = gb_r0 + cutlass.Int32(64)
    vmask = cutlass.Int32(0)
    if ga_r < M:
        vmask = vmask | cutlass.Int32(1)
    if gb_r0 < N:
        vmask = vmask | cutlass.Int32(2)
    if gb_r1 < N:
        vmask = vmask | cutlass.Int32(4)

    ga_c = min_i32(ga_r, M - cutlass.Int32(1))
    n_last = N - cutlass.Int32(1)
    gb_c0 = min_i32(gb_r0, n_last)
    gb_c1 = min_i32(gb_r1, n_last)

    gA_base = cutlass.Uint64(A_u8.iterator.toint())
    gB_base = cutlass.Uint64(B_u8.iterator.toint())
    k0_bytes = cutlass.Int64(kb_start) * cutlass.Int64(128) + cutlass.Int64(t_chunk << cutlass.Int32(4))
    gA_p = gA_base + cutlass.Uint64(cutlass.Int64(ga_c) * cutlass.Int64(K) + k0_bytes)
    gB_p0 = gB_base + cutlass.Uint64(cutlass.Int64(gb_c0) * cutlass.Int64(K) + k0_bytes)
    gB_p1 = gB_base + cutlass.Uint64(cutlass.Int64(gb_c1) * cutlass.Int64(K) + k0_bytes)

    a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
    a_sw = (a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    a_c0 = (lane >> cutlass.Int32(4)) ^ a_sw
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_sw = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ b_sw
    ldB_off0 = cutlass.Uint32(4096 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    step64 = cutlass.Uint64(64)

    if kb_start < kb_end:
        cp_async16(smem_base + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
        cp_async16(smem_base + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
        cp_async16(smem_base + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
        cute.arch.cp_async_commit_group()
        gA_p = gA_p + step64
        gB_p0 = gB_p0 + step64
        gB_p1 = gB_p1 + step64
        if has_scale:
            kp0 = kb_start >> cutlass.Int32(2)
            sh0 = cutlass.Uint32((kb_start & cutlass.Int32(3)) << cutlass.Int32(3))
            sts32(sS_addr, ldg32_nc(gS_base + cutlass.Uint64(cutlass.Int64(kp0) * gS_stride)) >> sh0)

    kb = kb_start
    while kb < kb_end:
        st1 = smem_base + cutlass.Uint32(12288)
        cp_async16(st1 + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
        cp_async16(st1 + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
        cp_async16(st1 + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
        cute.arch.cp_async_commit_group()
        gA_p = gA_p + step64
        gB_p0 = gB_p0 + step64
        gB_p1 = gB_p1 + step64

        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()
        _bsfp8_compute_stage(smem_base, smem_base, ldA_off0, ldB_off0, sSA_off, sSB_off, acc)
        cute.arch.barrier()

        kb_next = kb + cutlass.Int32(1)
        if kb_next < kb_end:
            cp_async16(smem_base + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
            cp_async16(smem_base + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
            cp_async16(smem_base + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)

        cute.arch.barrier()
        _bsfp8_compute_stage(st1, smem_base, ldA_off0, ldB_off0, sSA_off, sSB_off, acc)

        if kb_next < kb_end:
            cute.arch.barrier()
            if has_scale:
                kpn = kb_next >> cutlass.Int32(2)
                shn = cutlass.Uint32((kb_next & cutlass.Int32(3)) << cutlass.Int32(3))
                sts32(sS_addr, ldg32_nc(gS_base + cutlass.Uint64(cutlass.Int64(kpn) * gS_stride)) >> shn)
        kb = kb_next

    return acc


@cute.jit
def _store_identity_bf16_via_smem(
    acc: cute.Tensor,
    D_u16: cute.Tensor,
    smem_base: cutlass.Uint32,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
):
    """Coalesced 64x128 BF16 store via aliased 16 KiB SMEM."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)
    group = lane >> cutlass.Int32(2)
    tid = lane & cutlass.Int32(3)
    cute.arch.barrier()

    for mi in cutlass.range_constexpr(2):
        rA_loc = (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
        for ni in cutlass.range_constexpr(4):
            pA = f32x2_to_bf16x2(acc[mi, ni, 0], acc[mi, ni, 1])
            pB = f32x2_to_bf16x2(acc[mi, ni, 2], acc[mi, ni, 3])
            c16_sw = ((warp_n << cutlass.Int32(2)) + cutlass.Int32(ni)) ^ group
            offA = cutlass.Uint32((rA_loc << cutlass.Int32(8)) + (c16_sw << cutlass.Int32(4)) + (tid << cutlass.Int32(2)))
            sts32(smem_base + offA, pA)
            sts32(smem_base + offA + cutlass.Uint32(2048), pB)
    cute.arch.barrier()

    r_base = tidx >> cutlass.Int32(4)
    q = tidx & cutlass.Int32(15)
    q_sw = q ^ (r_base & cutlass.Int32(7))
    col = n0 + (q << cutlass.Int32(3))

    if (N & cutlass.Int32(7)) == cutlass.Int32(0):
        gD_base = cutlass.Uint64(D_u16.iterator.toint())
        p = cutlass.Int32(0)
        while p < cutlass.Int32(4):
            r_loc = r_base + (p << cutlass.Int32(4))
            m = m0 + r_loc
            if m < M and col < N:
                w0, w1, w2, w3 = lds128(smem_base + cutlass.Uint32((r_loc << cutlass.Int32(8)) + (q_sw << cutlass.Int32(4))))
                dst_addr = gD_base + cutlass.Uint64((cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(col)) << cutlass.Int64(1))
                stg128_u32(dst_addr, w0, w1, w2, w3)
            p = p + cutlass.Int32(1)
    else:
        p = cutlass.Int32(0)
        while p < cutlass.Int32(4):
            r_loc = r_base + (p << cutlass.Int32(4))
            m = m0 + r_loc
            if m < M and col < N:
                w0, w1, w2, w3 = lds128(smem_base + cutlass.Uint32((r_loc << cutlass.Int32(8)) + (q_sw << cutlass.Int32(4))))
                row_off = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(col)
                D_u16[row_off] = cutlass.Uint16(w0 & cutlass.Uint32(0xFFFF))
                if col + cutlass.Int32(1) < N:
                    D_u16[row_off + cutlass.Int64(1)] = cutlass.Uint16(w0 >> cutlass.Uint32(16))
                if col + cutlass.Int32(2) < N:
                    D_u16[row_off + cutlass.Int64(2)] = cutlass.Uint16(w1 & cutlass.Uint32(0xFFFF))
                if col + cutlass.Int32(3) < N:
                    D_u16[row_off + cutlass.Int64(3)] = cutlass.Uint16(w1 >> cutlass.Uint32(16))
                if col + cutlass.Int32(4) < N:
                    D_u16[row_off + cutlass.Int64(4)] = cutlass.Uint16(w2 & cutlass.Uint32(0xFFFF))
                if col + cutlass.Int32(5) < N:
                    D_u16[row_off + cutlass.Int64(5)] = cutlass.Uint16(w2 >> cutlass.Uint32(16))
                if col + cutlass.Int32(6) < N:
                    D_u16[row_off + cutlass.Int64(6)] = cutlass.Uint16(w3 & cutlass.Uint32(0xFFFF))
                if col + cutlass.Int32(7) < N:
                    D_u16[row_off + cutlass.Int64(7)] = cutlass.Uint16(w3 >> cutlass.Uint32(16))
            p = p + cutlass.Int32(1)


# =============================================================================
# 1. dense_bsfp8_sm120 (single-launch block-FP8 1x128 x 128x128 -> BF16)
# =============================================================================

@cute.kernel
def _dense_bsfp8_kernel(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_SMEM_BYTES_BSFP8,)), byte_alignment=16)
    smem_base = cutlass.Uint32(s_buf.iterator.toint())

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = (N + cutlass.Int32(127)) >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)
    total_kb = K >> cutlass.Int32(7)

    acc = _bsfp8_mma_mainloop(
        A_u8, B_u8, SA_i32, SB_i32, smem_base,
        m0, n0, M, N, K, sx_stride, sw_stride,
        cutlass.Int32(0), total_kb,
    )

    _store_identity_bf16_via_smem(acc, D_u16, smem_base, m0, n0, M, N)


@cute.jit
def dense_bsfp8_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _dense_bsfp8_kernel(
        A_u8, B_u8, SA_i32, SB_i32, D_u16,
        M, N, K, sx_stride, sw_stride, swizzle_log2, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 2. dense_bsfp8_splitk_sm120 (K-split block-FP8 -> FP32 partials [split_k, M, N])
# =============================================================================

@cute.kernel
def _dense_bsfp8_splitk_kernel(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_f32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_SMEM_BYTES_BSFP8,)), byte_alignment=16)
    smem_base = cutlass.Uint32(s_buf.iterator.toint())

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = (N + cutlass.Int32(127)) >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)

    total_kb = K >> cutlass.Int32(7)
    kb_start = (bidy * total_kb) // split_k
    kb_end = ((bidy + cutlass.Int32(1)) * total_kb) // split_k

    acc = _bsfp8_mma_mainloop(
        A_u8, B_u8, SA_i32, SB_i32, smem_base,
        m0, n0, M, N, K, sx_stride, sw_stride,
        kb_start, kb_end,
    )

    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)
    group = lane >> cutlass.Int32(2)
    tid = lane & cutlass.Int32(3)
    slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
    gP_base = cutlass.Uint64(partials_f32.iterator.toint())
    n_even = (N & cutlass.Int32(1)) == cutlass.Int32(0)
    for mi in cutlass.range_constexpr(2):
        rA = m0 + (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
        rB = rA + cutlass.Int32(8)
        for ni in cutlass.range_constexpr(4):
            c0 = n0 + (warp_n << cutlass.Int32(5)) + cutlass.Int32(ni * 8) + (tid << cutlass.Int32(1))
            if c0 < N:
                if rA < M:
                    idxA = slice_base + cutlass.Int64(rA) * cutlass.Int64(N) + cutlass.Int64(c0)
                    if n_even:
                        stg64_f32(gP_base + cutlass.Uint64(idxA << cutlass.Int64(2)), acc[mi, ni, 0], acc[mi, ni, 1])
                    else:
                        partials_f32[idxA] = acc[mi, ni, 0]
                        if c0 + cutlass.Int32(1) < N:
                            partials_f32[idxA + cutlass.Int64(1)] = acc[mi, ni, 1]
                if rB < M:
                    idxB = slice_base + cutlass.Int64(rB) * cutlass.Int64(N) + cutlass.Int64(c0)
                    if n_even:
                        stg64_f32(gP_base + cutlass.Uint64(idxB << cutlass.Int64(2)), acc[mi, ni, 2], acc[mi, ni, 3])
                    else:
                        partials_f32[idxB] = acc[mi, ni, 2]
                        if c0 + cutlass.Int32(1) < N:
                            partials_f32[idxB + cutlass.Int64(1)] = acc[mi, ni, 3]


@cute.jit
def dense_bsfp8_splitk_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_f32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _dense_bsfp8_splitk_kernel(
        A_u8, B_u8, SA_i32, SB_i32, partials_f32,
        M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl,
    ).launch(
        grid=[grid_x, split_k, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 3. dense_bf16_sm120 (BF16 dense GEMM using mma_m16n8k16_bf16_f32)
# =============================================================================

@cute.jit
def _bf16_compute_stage(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    acc: cute.Tensor,
):
    # First k16 half (bytes 0..31 = 16 bf16 cols)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    for np in cutlass.range_constexpr(2):
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(np * 1024))
        ni0 = 2 * np
        ni1 = 2 * np + 1
        r0, r1, r2, r3 = mma_m16n8k16_bf16_f32(
            acc[0, ni0, 0], acc[0, ni0, 1], acc[0, ni0, 2], acc[0, ni0, 3],
            a0_0, a0_1, a0_2, a0_3, b0_0, b0_1,
        )
        acc[0, ni0, 0] = r0
        acc[0, ni0, 1] = r1
        acc[0, ni0, 2] = r2
        acc[0, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k16_bf16_f32(
            acc[0, ni1, 0], acc[0, ni1, 1], acc[0, ni1, 2], acc[0, ni1, 3],
            a0_0, a0_1, a0_2, a0_3, b1_0, b1_1,
        )
        acc[0, ni1, 0] = r0
        acc[0, ni1, 1] = r1
        acc[0, ni1, 2] = r2
        acc[0, ni1, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k16_bf16_f32(
            acc[1, ni0, 0], acc[1, ni0, 1], acc[1, ni0, 2], acc[1, ni0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1,
        )
        acc[1, ni0, 0] = r0
        acc[1, ni0, 1] = r1
        acc[1, ni0, 2] = r2
        acc[1, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k16_bf16_f32(
            acc[1, ni1, 0], acc[1, ni1, 1], acc[1, ni1, 2], acc[1, ni1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1,
        )
        acc[1, ni1, 0] = r0
        acc[1, ni1, 1] = r1
        acc[1, ni1, 2] = r2
        acc[1, ni1, 3] = r3

    # Second k16 half (bytes 32..63 = 16 bf16 cols)
    ldA_off1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB_off1 = ldB_off0 ^ cutlass.Uint32(32)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off1)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off1 + cutlass.Uint32(1024))
    for np in cutlass.range_constexpr(2):
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off1 + cutlass.Uint32(np * 1024))
        ni0 = 2 * np
        ni1 = 2 * np + 1
        r0, r1, r2, r3 = mma_m16n8k16_bf16_f32(
            acc[0, ni0, 0], acc[0, ni0, 1], acc[0, ni0, 2], acc[0, ni0, 3],
            a0_0, a0_1, a0_2, a0_3, b0_0, b0_1,
        )
        acc[0, ni0, 0] = r0
        acc[0, ni0, 1] = r1
        acc[0, ni0, 2] = r2
        acc[0, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k16_bf16_f32(
            acc[0, ni1, 0], acc[0, ni1, 1], acc[0, ni1, 2], acc[0, ni1, 3],
            a0_0, a0_1, a0_2, a0_3, b1_0, b1_1,
        )
        acc[0, ni1, 0] = r0
        acc[0, ni1, 1] = r1
        acc[0, ni1, 2] = r2
        acc[0, ni1, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k16_bf16_f32(
            acc[1, ni0, 0], acc[1, ni0, 1], acc[1, ni0, 2], acc[1, ni0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1,
        )
        acc[1, ni0, 0] = r0
        acc[1, ni0, 1] = r1
        acc[1, ni0, 2] = r2
        acc[1, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k16_bf16_f32(
            acc[1, ni1, 0], acc[1, ni1, 1], acc[1, ni1, 2], acc[1, ni1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1,
        )
        acc[1, ni1, 0] = r0
        acc[1, ni1, 1] = r1
        acc[1, ni1, 2] = r2
        acc[1, ni1, 3] = r3


@cute.kernel
def _dense_bf16_kernel(
    A_u16: cute.Tensor,
    B_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    aligned16: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_SMEM_BYTES_BF16,)), byte_alignment=16)
    smem_base = cutlass.Uint32(s_buf.iterator.toint())

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = (N + cutlass.Int32(127)) >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)

    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4)), cutlass.Float32)
    acc.fill(0.0)

    a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
    a_sw = (a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    a_c0 = (lane >> cutlass.Int32(4)) ^ a_sw
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_sw = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ b_sw
    ldB_off0 = cutlass.Uint32(4096 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    k_tiles = (K + cutlass.Int32(31)) >> cutlass.Int32(5)

    if aligned16 != cutlass.Int32(0):
        # Fast 2-stage cp.async.cg 16B pipeline (K % 32 == 0, A and B 16B aligned)
        t_row = tidx >> cutlass.Int32(2)
        t_chunk = tidx & cutlass.Int32(3)
        sw_c = t_chunk ^ ((t_row >> cutlass.Int32(1)) & cutlass.Int32(3))
        sA_off = cutlass.Uint32((t_row << cutlass.Int32(6)) + (sw_c << cutlass.Int32(4)))

        ga_r = m0 + t_row
        gb_r0 = n0 + t_row
        gb_r1 = gb_r0 + cutlass.Int32(64)
        vmask = cutlass.Int32(0)
        if ga_r < M:
            vmask = vmask | cutlass.Int32(1)
        if gb_r0 < N:
            vmask = vmask | cutlass.Int32(2)
        if gb_r1 < N:
            vmask = vmask | cutlass.Int32(4)

        ga_c = min_i32(ga_r, M - cutlass.Int32(1))
        n_last = N - cutlass.Int32(1)
        gb_c0 = min_i32(gb_r0, n_last)
        gb_c1 = min_i32(gb_r1, n_last)

        gA_base = cutlass.Uint64(A_u16.iterator.toint())
        gB_base = cutlass.Uint64(B_u16.iterator.toint())
        k_stride_bytes = cutlass.Int64(K) << cutlass.Int64(1)
        c_bytes = cutlass.Int64(t_chunk << cutlass.Int32(4))
        gA_p = gA_base + cutlass.Uint64(cutlass.Int64(ga_c) * k_stride_bytes + c_bytes)
        gB_p0 = gB_base + cutlass.Uint64(cutlass.Int64(gb_c0) * k_stride_bytes + c_bytes)
        gB_p1 = gB_base + cutlass.Uint64(cutlass.Int64(gb_c1) * k_stride_bytes + c_bytes)
        step64 = cutlass.Uint64(64)

        if k_tiles > cutlass.Int32(0):
            cp_async16(smem_base + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
            cp_async16(smem_base + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
            cp_async16(smem_base + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

        kt = cutlass.Int32(0)
        while kt < k_tiles:
            cur_st = smem_base
            nxt_st = smem_base + cutlass.Uint32(12288)
            if (kt & cutlass.Int32(1)) != cutlass.Int32(0):
                cur_st = smem_base + cutlass.Uint32(12288)
                nxt_st = smem_base

            kt_next = kt + cutlass.Int32(1)
            if kt_next < k_tiles:
                cp_async16(nxt_st + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
                cp_async16(nxt_st + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
                cp_async16(nxt_st + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
                cute.arch.cp_async_commit_group()
                gA_p = gA_p + step64
                gB_p0 = gB_p0 + step64
                gB_p1 = gB_p1 + step64
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)

            cute.arch.barrier()
            _bf16_compute_stage(cur_st, ldA_off0, ldB_off0, acc)
            if kt_next < k_tiles:
                cute.arch.barrier()
            kt = kt_next
    else:
        # General scalar-staged path (supports arbitrary K and 2B/4B-aligned views, bit-identical MMA order)
        col_u16 = tidx & cutlass.Int32(31)
        row_base = tidx >> cutlass.Int32(5)  # 0..7
        c16 = col_u16 >> cutlass.Int32(3)    # 0..3
        in_c = col_u16 & cutlass.Int32(7)    # 0..7
        kt = cutlass.Int32(0)
        while kt < k_tiles:
            k_col = (kt << cutlass.Int32(5)) + col_u16
            p = cutlass.Int32(0)
            while p < cutlass.Int32(8):
                r_loc = row_base + (p << cutlass.Int32(3))
                sw_c = c16 ^ ((r_loc >> cutlass.Int32(1)) & cutlass.Int32(3))
                s_off = cutlass.Uint32((r_loc << cutlass.Int32(6)) + (sw_c << cutlass.Int32(4)) + (in_c << cutlass.Int32(1)))

                ga_r = m0 + r_loc
                va = cutlass.Uint16(0)
                if ga_r < M and k_col < K:
                    va = A_u16[cutlass.Int64(ga_r) * cutlass.Int64(K) + cutlass.Int64(k_col)]
                sts16(smem_base + s_off, va)

                gb_r0 = n0 + r_loc
                vb0 = cutlass.Uint16(0)
                if gb_r0 < N and k_col < K:
                    vb0 = B_u16[cutlass.Int64(gb_r0) * cutlass.Int64(K) + cutlass.Int64(k_col)]
                sts16(smem_base + cutlass.Uint32(4096) + s_off, vb0)

                gb_r1 = gb_r0 + cutlass.Int32(64)
                vb1 = cutlass.Uint16(0)
                if gb_r1 < N and k_col < K:
                    vb1 = B_u16[cutlass.Int64(gb_r1) * cutlass.Int64(K) + cutlass.Int64(k_col)]
                sts16(smem_base + cutlass.Uint32(8192) + s_off, vb1)
                p = p + cutlass.Int32(1)

            cute.arch.barrier()
            _bf16_compute_stage(smem_base, ldA_off0, ldB_off0, acc)
            cute.arch.barrier()
            kt = kt + cutlass.Int32(1)

    _store_identity_bf16_via_smem(acc, D_u16, smem_base, m0, n0, M, N)


@cute.jit
def dense_bf16_sm120(
    A_u16: cute.Tensor,
    B_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    aligned16: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _dense_bf16_kernel(
        A_u16, B_u16, D_u16, M, N, K, aligned16, swizzle_log2, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )
