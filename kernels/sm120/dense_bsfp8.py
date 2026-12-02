"""SM120 (RTX 5090 / sm_120a) block-FP8 (1x128 x 128x128) and BF16 dense GEMM kernels.

Provides:
- dense_bsfp8_sm120: single-launch block-FP8 1x128 x 128x128 GEMM -> BF16 [M, N],
  using native SM120 mma_m16n8k32_mxf8_f32 with each 1x128 UE8M0 scale byte broadcast
  across all four 32-element sub-blocks of each 128-element K-block (supports arbitrary
  K % 128 == 0, including K % 512 != 0, and arbitrary N >= 1)
- dense_bsfp8_splitk_sm120: K-split block-FP8 GEMM -> FP32 partials [split_k, M, N]
  (reduced by dense_splitk_reduce_bf16_sm120)
- dense_bf16_sm120: BF16 dense GEMM x @ w^T -> BF16 [M, N] using native
  mma_m16n8k16_bf16_f32 (fast 3-stage 16B cp.async.cg path when 16B-aligned & K%8==0,
  bit-identical general scalar-stage path for arbitrary K and 2B/4B-aligned views)

Architecture (Round 2 SM120 optimization):
- CTA tile BM=64, BN=128, BK=64B (64 FP8 or 32 BF16), 256 threads (8 warps arranged 2x4)
- 3-stage cp.async.cg ring buffer (36,864 B AB) with register-rotated stage pointers
  and 1 barrier per BK stage (+ 2 async cp.async.ca scale slots = 38,912 B for BSFP8)
- Row-major FP32 accumulator layout stride=(16, 4, 1) (zero register-unpack/repack MOV storm)
- Overlapped ldmatrix.x4 feeding back-to-back QMMA / HMMA instructions
- Direct 2-wide f32x2_to_bf16x2 coalesced st.global.u32 epilogue (zero SMEM round-trip,
  zero epilogue barriers, arbitrary M/N tail bounds including odd N)
- cluster=[1, 1, 1] (GPC spreading on RTX 5090), 2 CTAs/SM occupancy (<=128 regs, STACK=0, LOCAL=0)

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    cp_async4_ca,
    cp_async16,
    ldmatrix_x4,
    lds32,
    min_i32,
    stg64_f32,
    sts16,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import (
    f32x2_to_bf16x2,
    mma_m16n8k16_bf16_f32,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.sync import pdl_prologue

_THREADS = 256
# 3 stages * (64*64 A + 128*64 B = 12288 B) = 36864 B; + 2 async scale slots * 1024 B = 2048 B -> 38912 B
# 2 CTAs/SM = 76 KiB <= 99 KiB (BSFP8), 72 KiB <= 99 KiB (BF16)
_SMEM_BYTES_BSFP8 = 38912
_SF_BASE_BSFP8 = 36864
_SMEM_BYTES_BF16 = 36864


@dsl_user_op
def _stg32_u32(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
    """Coalesced 32-bit (u32) global store (2 packed bf16)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# =============================================================================
# Shared Block-FP8 (1x128 x 128x128) Helpers
# =============================================================================

@cute.jit
def _bsfp8_mma_row2(
    acc: cute.Tensor,
    mi: int,
    ni_start: int,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    b1_1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, ni_start, 0], acc[mi, ni_start, 1], acc[mi, ni_start, 2], acc[mi, ni_start, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, 0, 0,
    )
    acc[mi, ni_start, 0] = r0
    acc[mi, ni_start, 1] = r1
    acc[mi, ni_start, 2] = r2
    acc[mi, ni_start, 3] = r3

    ni1 = ni_start + 1
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, ni1, 0], acc[mi, ni1, 1], acc[mi, ni1, 2], acc[mi, ni1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, 0, 0,
    )
    acc[mi, ni1, 0] = r0
    acc[mi, ni1, 1] = r1
    acc[mi, ni1, 2] = r2
    acc[mi, ni1, 3] = r3


@cute.jit
def _bsfp8_compute_stage_64x128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    acc: cute.Tensor,
):
    """Compute one BK=64 stage (16 QMMA.SF.16832/warp) with overlapped ldmatrix.x4."""
    ldA_off1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB_off1 = ldB_off0 ^ cutlass.Uint32(32)

    # First k32 half (bytes 0..31 of BK=64)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(1024))

    _bsfp8_mma_row2(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, sfa0, sfb0, sfb1)
    _bsfp8_mma_row2(acc, 0, 2, a0_0, a0_1, a0_2, a0_3, b2_0, b2_1, b3_0, b3_1, sfa0, sfb2, sfb3)
    # a0 is dead -> overlap k32=1 a0 prefetch with mi=1 QMMAs
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off1)

    _bsfp8_mma_row2(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, sfa1, sfb0, sfb1)
    # b0..b1 are dead -> overlap k32=1 b0..b1 prefetch with mi=1 ni=2..3 QMMAs
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off1)

    _bsfp8_mma_row2(acc, 1, 2, a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, b3_0, b3_1, sfa1, sfb2, sfb3)
    # Prefetch remaining k32=1 fragments (b2..b3 and a1)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off1 + cutlass.Uint32(1024))
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off1 + cutlass.Uint32(1024))

    # Second k32 half (bytes 32..63 of BK=64) - back-to-back QMMAs
    _bsfp8_mma_row2(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, sfa0, sfb0, sfb1)
    _bsfp8_mma_row2(acc, 0, 2, a0_0, a0_1, a0_2, a0_3, b2_0, b2_1, b3_0, b3_1, sfa0, sfb2, sfb3)
    _bsfp8_mma_row2(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, sfa1, sfb0, sfb1)
    _bsfp8_mma_row2(acc, 1, 2, a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, b3_0, b3_1, sfa1, sfb2, sfb3)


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
    """BM=64, BN=128, BK=64 3-stage cp.async.cg + 2-slot async cp.async.ca scales (1 barrier/stage)."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)   # 0..1 (32 rows/warp)
    warp_n = warp_id & cutlass.Int32(3)    # 0..3 (32 cols/warp)

    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sSA_base = smem_base + cutlass.Uint32(_SF_BASE_BSFP8 + (la_row << cutlass.Int32(2)))
    sSB_base = smem_base + cutlass.Uint32(_SF_BASE_BSFP8 + 512 + (lb_row << cutlass.Int32(2)))

    # Warp-uniform async scale staging:
    # warps 0..1 (tidx 0..63) -> sSA[0..63]; warps 2..3 idle; warps 4..7 (tidx 128..255) -> sSB[0..127]
    sS_base = smem_base + cutlass.Uint32(_SF_BASE_BSFP8 + (tidx << cutlass.Int32(2)))
    has_scale = (tidx >> cutlass.Int32(6)) != cutlass.Int32(1)
    kp0 = kb_start >> cutlass.Int32(2)
    gS_p = cutlass.Uint64(0)
    gS_step = cutlass.Uint64(0)
    if tidx < cutlass.Int32(64):
        r_sc = min_i32(m0 + tidx, M - cutlass.Int32(1))
        gS_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp0) * cutlass.Int64(sx_stride) + cutlass.Int64(r_sc)) << cutlass.Int64(2)
        )
        gS_step = cutlass.Uint64(cutlass.Int64(sx_stride) << cutlass.Int64(2))
    elif tidx >= cutlass.Int32(128):
        r_sc = min_i32(n0 + (tidx - cutlass.Int32(128)), N - cutlass.Int32(1))
        gS_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp0) * cutlass.Int64(sw_stride) + cutlass.Int64(r_sc)) << cutlass.Int64(2)
        )
        gS_step = cutlass.Uint64(cutlass.Int64(sw_stride) << cutlass.Int64(2))

    # A tile: 64x64 = 4096 B; B tile: 128x64 = 8192 B -> 12288 B/stage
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
    src4 = cutlass.Int32(4)

    # 3-stage ring pointer rotation (zero modulo/compare inside loop)
    ab_e = smem_base
    ab_o = smem_base + cutlass.Uint32(12288)
    ab_f = smem_base + cutlass.Uint32(24576)
    sf_cur = cutlass.Uint32(0)

    # Prologue: issue kb_start even half (ab_e + sf[0]) and odd half (ab_o)
    if kb_start < kb_end:
        cp_async16(ab_e + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
        cp_async16(ab_e + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
        cp_async16(ab_e + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
        if has_scale:
            cp_async4_ca(sS_base, gS_p, src4)
        cute.arch.cp_async_commit_group()
        gA_p = gA_p + step64
        gB_p0 = gB_p0 + step64
        gB_p1 = gB_p1 + step64

        cp_async16(ab_o + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
        cp_async16(ab_o + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
        cp_async16(ab_o + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
        cute.arch.cp_async_commit_group()
        gA_p = gA_p + step64
        gB_p0 = gB_p0 + step64
        gB_p1 = gB_p1 + step64

    kb = kb_start
    while kb < kb_end:
        rem_kb = kb_end - kb
        sf_nxt = sf_cur ^ cutlass.Uint32(1024)

        # Even half: wait_group(1) (odd half is always in flight), 1 barrier,
        # immediately prefetch kb+1 even half + sf_nxt, load kb scales ONCE, compute ab_e
        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()

        if rem_kb >= cutlass.Int32(2):
            cp_async16(ab_f + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
            cp_async16(ab_f + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
            cp_async16(ab_f + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
            if has_scale:
                if (kb & cutlass.Int32(3)) == cutlass.Int32(3):
                    gS_p = gS_p + gS_step
                cp_async4_ca(sS_base + sf_nxt, gS_p, src4)
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

        sh = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
        sf_a = sSA_base + sf_cur
        sf_b = sSB_base + sf_cur
        sfa0 = lds32(sf_a) >> sh
        sfa1 = lds32(sf_a + cutlass.Uint32(64)) >> sh
        sfb0 = lds32(sf_b) >> sh
        sfb1 = lds32(sf_b + cutlass.Uint32(32)) >> sh
        sfb2 = lds32(sf_b + cutlass.Uint32(64)) >> sh
        sfb3 = lds32(sf_b + cutlass.Uint32(96)) >> sh

        _bsfp8_compute_stage_64x128(
            ab_e, ldA_off0, ldB_off0,
            sfa0, sfa1, sfb0, sfb1, sfb2, sfb3,
            acc,
        )

        # Odd half: wait, 1 barrier (ab_e is now free), prefetch kb+1 odd half into ab_e, compute ab_o
        if rem_kb >= cutlass.Int32(2):
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        if rem_kb >= cutlass.Int32(2):
            cp_async16(ab_e + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
            cp_async16(ab_e + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
            cp_async16(ab_e + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

        _bsfp8_compute_stage_64x128(
            ab_o, ldA_off0, ldB_off0,
            sfa0, sfa1, sfb0, sfb1, sfb2, sfb3,
            acc,
        )

        # Rotate 3-stage ring by +2 mod 3: (ab_e, ab_o, ab_f) <- (ab_f, ab_e, ab_o)
        tmp_ab = ab_e
        ab_e = ab_f
        ab_f = ab_o
        ab_o = tmp_ab
        sf_cur = sf_nxt
        kb = kb + cutlass.Int32(1)

    return acc


@cute.jit
def _store_identity_bf16_direct(
    acc: cute.Tensor,
    D_u16: cute.Tensor,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
):
    """Direct 2-wide f32x2_to_bf16x2 -> st.global.u32 store (zero SMEM round-trip, zero barriers).

    Fast 32-bit coalesced path when N is even and D_u16 is 4B-aligned; exact scalar fallback for odd N.
    """
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)
    group = lane >> cutlass.Int32(2)
    tid = lane & cutlass.Int32(3)

    gD_base = cutlass.Uint64(D_u16.iterator.toint())
    c_base = n0 + (warp_n << cutlass.Int32(5)) + (tid << cutlass.Int32(1))
    n_i64 = cutlass.Int64(N)
    bad32 = cutlass.Uint64(N & cutlass.Int32(1)) | (gD_base & cutlass.Uint64(3))

    if bad32 == cutlass.Uint64(0):
        for mi in cutlass.range_constexpr(2):
            rA = m0 + (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            if rA < M:
                rowA = gD_base + cutlass.Uint64((cutlass.Int64(rA) * n_i64 + cutlass.Int64(c_base)) << cutlass.Int64(1))
                for ni in cutlass.range_constexpr(4):
                    if c_base + cutlass.Int32(ni * 8) < N:
                        _stg32_u32(
                            rowA + cutlass.Uint64(ni * 16),
                            f32x2_to_bf16x2(acc[mi, ni, 0], acc[mi, ni, 1]),
                        )
            if rB < M:
                rowB = gD_base + cutlass.Uint64((cutlass.Int64(rB) * n_i64 + cutlass.Int64(c_base)) << cutlass.Int64(1))
                for ni in cutlass.range_constexpr(4):
                    if c_base + cutlass.Int32(ni * 8) < N:
                        _stg32_u32(
                            rowB + cutlass.Uint64(ni * 16),
                            f32x2_to_bf16x2(acc[mi, ni, 2], acc[mi, ni, 3]),
                        )
    else:
        for mi in cutlass.range_constexpr(2):
            rA = m0 + (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            if rA < M:
                rowA_idx = cutlass.Int64(rA) * n_i64 + cutlass.Int64(c_base)
                for ni in cutlass.range_constexpr(4):
                    c0 = c_base + cutlass.Int32(ni * 8)
                    if c0 < N:
                        pA = f32x2_to_bf16x2(acc[mi, ni, 0], acc[mi, ni, 1])
                        idxA = rowA_idx + cutlass.Int64(ni * 8)
                        D_u16[idxA] = cutlass.Uint16(pA & cutlass.Uint32(0xFFFF))
                        if c0 + cutlass.Int32(1) < N:
                            D_u16[idxA + cutlass.Int64(1)] = cutlass.Uint16(pA >> cutlass.Uint32(16))
            if rB < M:
                rowB_idx = cutlass.Int64(rB) * n_i64 + cutlass.Int64(c_base)
                for ni in cutlass.range_constexpr(4):
                    c0 = c_base + cutlass.Int32(ni * 8)
                    if c0 < N:
                        pB = f32x2_to_bf16x2(acc[mi, ni, 2], acc[mi, ni, 3])
                        idxB = rowB_idx + cutlass.Int64(ni * 8)
                        D_u16[idxB] = cutlass.Uint16(pB & cutlass.Uint32(0xFFFF))
                        if c0 + cutlass.Int32(1) < N:
                            D_u16[idxB + cutlass.Int64(1)] = cutlass.Uint16(pB >> cutlass.Uint32(16))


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

    _store_identity_bf16_direct(acc, D_u16, m0, n0, M, N)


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
        cluster=[1, 1, 1],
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

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)
    group = lane >> cutlass.Int32(2)
    tid = lane & cutlass.Int32(3)

    n_i64 = cutlass.Int64(N)
    slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * n_i64
    gP_base = cutlass.Uint64(partials_f32.iterator.toint())
    c_base = n0 + (warp_n << cutlass.Int32(5)) + (tid << cutlass.Int32(1))
    bad64 = cutlass.Uint64(N & cutlass.Int32(1)) | (gP_base & cutlass.Uint64(7))

    if bad64 == cutlass.Uint64(0):
        for mi in cutlass.range_constexpr(2):
            rA = m0 + (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            if rA < M:
                rowA = gP_base + cutlass.Uint64((slice_base + cutlass.Int64(rA) * n_i64 + cutlass.Int64(c_base)) << cutlass.Int64(2))
                for ni in cutlass.range_constexpr(4):
                    if c_base + cutlass.Int32(ni * 8) < N:
                        stg64_f32(rowA + cutlass.Uint64(ni * 32), acc[mi, ni, 0], acc[mi, ni, 1])
            if rB < M:
                rowB = gP_base + cutlass.Uint64((slice_base + cutlass.Int64(rB) * n_i64 + cutlass.Int64(c_base)) << cutlass.Int64(2))
                for ni in cutlass.range_constexpr(4):
                    if c_base + cutlass.Int32(ni * 8) < N:
                        stg64_f32(rowB + cutlass.Uint64(ni * 32), acc[mi, ni, 2], acc[mi, ni, 3])
    else:
        for mi in cutlass.range_constexpr(2):
            rA = m0 + (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            if rA < M:
                rowA_idx = slice_base + cutlass.Int64(rA) * n_i64 + cutlass.Int64(c_base)
                for ni in cutlass.range_constexpr(4):
                    c0 = c_base + cutlass.Int32(ni * 8)
                    if c0 < N:
                        idxA = rowA_idx + cutlass.Int64(ni * 8)
                        partials_f32[idxA] = acc[mi, ni, 0]
                        if c0 + cutlass.Int32(1) < N:
                            partials_f32[idxA + cutlass.Int64(1)] = acc[mi, ni, 1]
            if rB < M:
                rowB_idx = slice_base + cutlass.Int64(rB) * n_i64 + cutlass.Int64(c_base)
                for ni in cutlass.range_constexpr(4):
                    c0 = c_base + cutlass.Int32(ni * 8)
                    if c0 < N:
                        idxB = rowB_idx + cutlass.Int64(ni * 8)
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
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 3. dense_bf16_sm120 (BF16 dense GEMM using mma_m16n8k16_bf16_f32)
# =============================================================================

@cute.jit
def _bf16_mma_row2(
    acc: cute.Tensor,
    mi: int,
    ni_start: int,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    b1_1: cutlass.Uint32,
):
    r0, r1, r2, r3 = mma_m16n8k16_bf16_f32(
        acc[mi, ni_start, 0], acc[mi, ni_start, 1], acc[mi, ni_start, 2], acc[mi, ni_start, 3],
        a0, a1, a2, a3, b0_0, b0_1,
    )
    acc[mi, ni_start, 0] = r0
    acc[mi, ni_start, 1] = r1
    acc[mi, ni_start, 2] = r2
    acc[mi, ni_start, 3] = r3

    ni1 = ni_start + 1
    r0, r1, r2, r3 = mma_m16n8k16_bf16_f32(
        acc[mi, ni1, 0], acc[mi, ni1, 1], acc[mi, ni1, 2], acc[mi, ni1, 3],
        a0, a1, a2, a3, b1_0, b1_1,
    )
    acc[mi, ni1, 0] = r0
    acc[mi, ni1, 1] = r1
    acc[mi, ni1, 2] = r2
    acc[mi, ni1, 3] = r3


@cute.jit
def _bf16_compute_stage_64x128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    acc: cute.Tensor,
):
    """Compute one BK=32 bf16 stage (16 HMMA.16816/warp) with overlapped ldmatrix.x4."""
    ldA_off1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB_off1 = ldB_off0 ^ cutlass.Uint32(32)

    # First k16 half (bytes 0..31 = 16 bf16 cols)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(1024))

    _bf16_mma_row2(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1)
    _bf16_mma_row2(acc, 0, 2, a0_0, a0_1, a0_2, a0_3, b2_0, b2_1, b3_0, b3_1)
    # a0 is dead -> overlap k16=1 a0 prefetch with mi=1 HMMAs
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off1)

    _bf16_mma_row2(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1)
    # b0..b1 are dead -> overlap k16=1 b0..b1 prefetch with mi=1 ni=2..3 HMMAs
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off1)

    _bf16_mma_row2(acc, 1, 2, a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, b3_0, b3_1)
    # Prefetch remaining k16=1 fragments (b2..b3 and a1)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off1 + cutlass.Uint32(1024))
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off1 + cutlass.Uint32(1024))

    # Second k16 half (bytes 32..63 = 16 bf16 cols) - back-to-back HMMAs
    _bf16_mma_row2(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1)
    _bf16_mma_row2(acc, 0, 2, a0_0, a0_1, a0_2, a0_3, b2_0, b2_1, b3_0, b3_1)
    _bf16_mma_row2(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1)
    _bf16_mma_row2(acc, 1, 2, a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, b3_0, b3_1)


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

    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
    a_sw = (a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    a_c0 = (lane >> cutlass.Int32(4)) ^ a_sw
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_sw = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ b_sw
    ldB_off0 = cutlass.Uint32(4096 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    gA_base = cutlass.Uint64(A_u16.iterator.toint())
    gB_base = cutlass.Uint64(B_u16.iterator.toint())

    use_vec16 = aligned16
    if use_vec16 == cutlass.Int32(0):
        if (K & cutlass.Int32(7)) == cutlass.Int32(0):
            if ((gA_base | gB_base) & cutlass.Uint64(15)) == cutlass.Uint64(0):
                use_vec16 = cutlass.Int32(1)

    if use_vec16 != cutlass.Int32(0):
        # Fast 3-stage cp.async.cg 16B pipeline (1 barrier/stage, K%8==0 & 16B aligned)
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

        k_stride_bytes = cutlass.Int64(K) << cutlass.Int64(1)
        c_bytes = cutlass.Int64(t_chunk << cutlass.Int32(4))
        gA_p = gA_base + cutlass.Uint64(cutlass.Int64(ga_c) * k_stride_bytes + c_bytes)
        gB_p0 = gB_base + cutlass.Uint64(cutlass.Int64(gb_c0) * k_stride_bytes + c_bytes)
        gB_p1 = gB_base + cutlass.Uint64(cutlass.Int64(gb_c1) * k_stride_bytes + c_bytes)
        step64 = cutlass.Uint64(64)

        k_full = K >> cutlass.Int32(5)
        s_cur = smem_base
        s_nxt = smem_base + cutlass.Uint32(12288)
        s_free = smem_base + cutlass.Uint32(24576)

        if k_full >= cutlass.Int32(1):
            cp_async16(s_cur + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
            cp_async16(s_cur + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
            cp_async16(s_cur + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

        if k_full >= cutlass.Int32(2):
            cp_async16(s_nxt + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
            cp_async16(s_nxt + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
            cp_async16(s_nxt + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

        kt = cutlass.Int32(0)
        while kt < k_full:
            rem = k_full - kt
            if rem >= cutlass.Int32(2):
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()

            if rem >= cutlass.Int32(3):
                cp_async16(s_free + sA_off, gA_p, (vmask & cutlass.Int32(1)) << cutlass.Int32(4))
                cp_async16(s_free + sA_off + cutlass.Uint32(4096), gB_p0, (vmask & cutlass.Int32(2)) << cutlass.Int32(3))
                cp_async16(s_free + sA_off + cutlass.Uint32(8192), gB_p1, (vmask & cutlass.Int32(4)) << cutlass.Int32(2))
                cute.arch.cp_async_commit_group()
                gA_p = gA_p + step64
                gB_p0 = gB_p0 + step64
                gB_p1 = gB_p1 + step64

            _bf16_compute_stage_64x128(s_cur, ldA_off0, ldB_off0, acc)

            tmp_s = s_cur
            s_cur = s_nxt
            s_nxt = s_free
            s_free = tmp_s
            kt = kt + cutlass.Int32(1)

        # Predicated 16B tail stage when K % 8 == 0 and K % 32 != 0 (e.g. K=784)
        if (K & cutlass.Int32(31)) != cutlass.Int32(0):
            if k_full > cutlass.Int32(0):
                cute.arch.barrier()
            k_in = (k_full << cutlass.Int32(5)) + (t_chunk << cutlass.Int32(3))
            ta_src = cutlass.Int32(0)
            tb0_src = cutlass.Int32(0)
            tb1_src = cutlass.Int32(0)
            ta_p = gA_base
            tb0_p = gB_base
            tb1_p = gB_base
            if k_in < K:
                ta_src = (vmask & cutlass.Int32(1)) << cutlass.Int32(4)
                tb0_src = (vmask & cutlass.Int32(2)) << cutlass.Int32(3)
                tb1_src = (vmask & cutlass.Int32(4)) << cutlass.Int32(2)
                ta_p = gA_p
                tb0_p = gB_p0
                tb1_p = gB_p1
            cp_async16(smem_base + sA_off, ta_p, ta_src)
            cp_async16(smem_base + sA_off + cutlass.Uint32(4096), tb0_p, tb0_src)
            cp_async16(smem_base + sA_off + cutlass.Uint32(8192), tb1_p, tb1_src)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            _bf16_compute_stage_64x128(smem_base, ldA_off0, ldB_off0, acc)
    else:
        # General scalar-staged path (arbitrary K such as K=778 and 2B/4B-aligned views, bit-identical MMA order)
        k_tiles = (K + cutlass.Int32(31)) >> cutlass.Int32(5)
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
            _bf16_compute_stage_64x128(smem_base, ldA_off0, ldB_off0, acc)
            cute.arch.barrier()
            kt = kt + cutlass.Int32(1)

    _store_identity_bf16_direct(acc, D_u16, m0, n0, M, N)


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
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )
