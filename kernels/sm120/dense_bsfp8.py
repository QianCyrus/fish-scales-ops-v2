"""SM120 (RTX 5090 / sm_120a) block-FP8 (1x128 x 128x128) and BF16 dense GEMM kernels.

Provides:
- dense_bsfp8_128x128_sm120: Persistent Hybrid Stream-K 2-stage WS 2D TMA 128x128x128 + 1D TMA scales -> BF16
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
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    cp_async4_ca,
    cp_async16,
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    ldmatrix_x4,
    lds32,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_arrive_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    named_barrier_sync,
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
from kernels.common.quant_math import add_rn_f32x2
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue_gated

_THREADS = 256
_THREADS_WS9 = 288
_THREADS_WS5 = 160
_THREADS_WS3 = 96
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
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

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
    if pdl != cutlass.Int32(0):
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
    else:
        _dense_bsfp8_kernel(
            A_u8, B_u8, SA_i32, SB_i32, D_u16,
            M, N, K, sx_stride, sw_stride, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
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
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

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
    if pdl != cutlass.Int32(0):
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
    else:
        _dense_bsfp8_splitk_kernel(
            A_u8, B_u8, SA_i32, SB_i32, partials_f32,
            M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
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
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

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
    if pdl != cutlass.Int32(0):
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
    else:
        _dense_bf16_kernel(
            A_u16, B_u16, D_u16, M, N, K, aligned16, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 4. dense_bsfp8_128x128_sm120: Persistent Hybrid Stream-K WS-TMA 128x128x128
# =============================================================================

@dsl_user_op
def _bsfp8_transpose_4x4_bf16x2_u32(
    p0: cutlass.Uint32,
    p1: cutlass.Uint32,
    p2: cutlass.Uint32,
    p3: cutlass.Uint32,
    tid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Zero-SMEM 4-lane 4x4 transpose of packed bf16x2 words for coalesced STG.128."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [
            cutlass.Uint32(p0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(p1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(p2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(p3).ir_value(loc=loc, ip=ip),
            cutlass.Int32(tid).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  bar.warp.sync 0xffffffff;\n"
        "  .reg .u32 sA, sB, rA, rB, a0, a1, b0, b1, t0, t1, u0, u1, m1, m2;\n"
        "  .reg .pred p_odd, p_hi;\n"
        "  and.b32 m1, $8, 1;\n"
        "  and.b32 m2, $8, 2;\n"
        "  setp.ne.u32 p_odd, m1, 0;\n"
        "  setp.ne.u32 p_hi,  m2, 0;\n"
        "  selp.b32 sA, $4, $5, p_odd;\n"
        "  selp.b32 sB, $6, $7, p_odd;\n"
        "  shfl.sync.bfly.b32 rA, sA, 1, 31, 0xffffffff;\n"
        "  shfl.sync.bfly.b32 rB, sB, 1, 31, 0xffffffff;\n"
        "  selp.b32 a0, rA, $4, p_odd;\n"
        "  selp.b32 a1, $5, rA, p_odd;\n"
        "  selp.b32 b0, rB, $6, p_odd;\n"
        "  selp.b32 b1, $7, rB, p_odd;\n"
        "  selp.b32 t0, a0, b0, p_hi;\n"
        "  selp.b32 t1, a1, b1, p_hi;\n"
        "  shfl.sync.bfly.b32 u0, t0, 2, 31, 0xffffffff;\n"
        "  shfl.sync.bfly.b32 u1, t1, 2, 31, 0xffffffff;\n"
        "  selp.b32 $0, u0, a0, p_hi;\n"
        "  selp.b32 $1, u1, a1, p_hi;\n"
        "  selp.b32 $2, b0, u0, p_hi;\n"
        "  selp.b32 $3, b1, u1, p_hi;\n"
        "}",
        "=r,=r,=r,=r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bsfp8_st_release_gpu_u32(gmem_addr: cutlass.Uint64, val: cutlass.Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bsfp8_ld_acquire_gpu_u32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.acquire.gpu.global.u32 $0, [$1];",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _bsfp8_stg128_f32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bsfp8_ldg128_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@cute.jit
def _bsfp8_mma_row4_128(
    acc: cute.Tensor,
    mi: int,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    b1_1: cutlass.Uint32,
    b2_0: cutlass.Uint32,
    b2_1: cutlass.Uint32,
    b3_0: cutlass.Uint32,
    b3_1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 0, 0], acc[mi, 0, 1], acc[mi, 0, 2], acc[mi, 0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, 0, 0,
    )
    acc[mi, 0, 0] = r0
    acc[mi, 0, 1] = r1
    acc[mi, 0, 2] = r2
    acc[mi, 0, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 1, 0], acc[mi, 1, 1], acc[mi, 1, 2], acc[mi, 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, 0, 0,
    )
    acc[mi, 1, 0] = r0
    acc[mi, 1, 1] = r1
    acc[mi, 1, 2] = r2
    acc[mi, 1, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 2, 0], acc[mi, 2, 1], acc[mi, 2, 2], acc[mi, 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, 0, 0,
    )
    acc[mi, 2, 0] = r0
    acc[mi, 2, 1] = r1
    acc[mi, 2, 2] = r2
    acc[mi, 2, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 3, 0], acc[mi, 3, 1], acc[mi, 3, 2], acc[mi, 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, 0, 0,
    )
    acc[mi, 3, 0] = r0
    acc[mi, 3, 1] = r1
    acc[mi, 3, 2] = r2
    acc[mi, 3, 3] = r3


@cute.jit
def _bsfp8_compute_stage_128x128_bk128_contig(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfa2: cutlass.Uint32,
    sfa3: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """64 QMMA.SF.16832/warp over Swizzle<3,4,3> 128x128x128 stage (1x128 x 128x128 byte_sel=0 broadcast)."""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        if cutlass.const_expr(k32 == 0):
            ldA_k = ldA_off0
        else:
            ldA_k = ldA_off0 ^ cutlass.Uint32(k32 * 32)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa0, sfb0, sfb1, sfb2, sfb3)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(4096))

        _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa1, sfb0, sfb1, sfb2, sfb3)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(6144))

        _bsfp8_mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa2, sfb0, sfb1, sfb2, sfb3)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 0, 0], acc[3, 0, 1], acc[3, 0, 2], acc[3, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa3, sfb0, 0, 0,
        )
        acc[3, 0, 0] = r0
        acc[3, 0, 1] = r1
        acc[3, 0, 2] = r2
        acc[3, 0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 1, 0], acc[3, 1, 1], acc[3, 1, 2], acc[3, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa3, sfb1, 0, 0,
        )
        acc[3, 1, 0] = r0
        acc[3, 1, 1] = r1
        acc[3, 1, 2] = r2
        acc[3, 1, 3] = r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 2, 0], acc[3, 2, 1], acc[3, 2, 2], acc[3, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa3, sfb2, 0, 0,
        )
        acc[3, 2, 0] = r0
        acc[3, 2, 1] = r1
        acc[3, 2, 2] = r2
        acc[3, 2, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 3, 0], acc[3, 3, 1], acc[3, 3, 2], acc[3, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa3, sfb3, 0, 0,
        )
        acc[3, 3, 0] = r0
        acc[3, 3, 1] = r1
        acc[3, 3, 2] = r2
        acc[3, 3, 3] = r3

        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa0, sfb0, sfb1, sfb2, sfb3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa1, sfb0, sfb1, sfb2, sfb3)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(6144))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _bsfp8_mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa2, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa3, sfb0, sfb1, sfb2, sfb3)


@cute.jit
def _bsfp8_sk_store_partials(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    gF_base: cutlass.Uint64,
    bidx: cutlass.Int32,
    tidx: cutlass.Int32,
):
    slot_bytes = cutlass.Int64(65536)
    base = gP_base + cutlass.Uint64(cutlass.Int64(bidx) * slot_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
    for mi in cutlass.range_constexpr(4):
        for ni in cutlass.range_constexpr(4):
            off = cutlass.Uint64((mi * 4 + ni) * 4096)
            _bsfp8_stg128_f32(base + off, acc[mi, ni, 0], acc[mi, ni, 1], acc[mi, ni, 2], acc[mi, ni, 3])
    named_barrier_sync(1, 256)
    if tidx == cutlass.Int32(0):
        _bsfp8_st_release_gpu_u32(gF_base + cutlass.Uint64(cutlass.Int64(bidx) << cutlass.Int64(2)), cutlass.Uint32(1))


@cute.jit
def _bsfp8_sk_reduce_peers(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    gF_base: cutlass.Uint64,
    grid_x: cutlass.Int32,
    rank: cutlass.Int32,
    iter_end: cutlass.Int32,
    tile_iter_end: cutlass.Int32,
    base_iters: cutlass.Int32,
    extra: cutlass.Int32,
    tidx: cutlass.Int32,
):
    slot_bytes = cutlass.Int64(65536)
    peer_iter = iter_end
    peer_rank = rank + cutlass.Int32(1)
    while peer_iter < tile_iter_end:
        peer_bidx = (grid_x - cutlass.Int32(1)) - peer_rank
        if tidx == cutlass.Int32(0):
            f_addr = gF_base + cutlass.Uint64(cutlass.Int64(peer_bidx) << cutlass.Int64(2))
            ready = cutlass.Uint32(0)
            while ready == cutlass.Uint32(0):
                ready = _bsfp8_ld_acquire_gpu_u32(f_addr)
        named_barrier_sync(1, 256)
        base = gP_base + cutlass.Uint64(cutlass.Int64(peer_bidx) * slot_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
        for mi in cutlass.range_constexpr(4):
            for ni in cutlass.range_constexpr(4):
                p0, p1, p2, p3 = _bsfp8_ldg128_f32(base + cutlass.Uint64((mi * 4 + ni) * 4096))
                acc[mi, ni, 0], acc[mi, ni, 1] = add_rn_f32x2(acc[mi, ni, 0], acc[mi, ni, 1], p0, p1)
                acc[mi, ni, 2], acc[mi, ni, 3] = add_rn_f32x2(acc[mi, ni, 2], acc[mi, ni, 3], p2, p3)
        named_barrier_sync(1, 256)
        if tidx == cutlass.Int32(0):
            _bsfp8_st_release_gpu_u32(gF_base + cutlass.Uint64(cutlass.Int64(peer_bidx) << cutlass.Int64(2)), cutlass.Uint32(0))
        peer_len = base_iters
        if peer_rank < extra:
            peer_len = base_iters + cutlass.Int32(1)
        peer_iter = peer_iter + peer_len
        peer_rank = peer_rank + cutlass.Int32(1)


@cute.jit
def _bsfp8_epilogue_reg_bf16_128x128(
    acc: cute.Tensor,
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier BF16 identity epilogue for 4 mi x 4 ni (64 rows x 32 cols/warp)."""
    lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
    n64 = cutlass.Int64(N)
    for mi in cutlass.range_constexpr(4):
        rA = m_base + cutlass.Int32(mi * 16) + group
        rB = rA + cutlass.Int32(8)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
            f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
            f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
            f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
            tid,
        )
        if rA < M:
            offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
            f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
            f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
            f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
            tid,
        )
        if rB < M:
            offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _bsfp8_store_splitk_partials_bf16_32cols_mi(
    acc: cute.Tensor,
    MI: int,
    gP_base: cutlass.Uint64,
    slice_base: cutlass.Int64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM coalesced STG.128 BF16 split-K partial store (8 BF16 = 16B/thread, 64B/quad!)."""
    lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
    n64 = cutlass.Int64(N)
    for mi in cutlass.range_constexpr(MI):
        if m_base + cutlass.Int32(mi * 16) < M:
            rA = m_base + cutlass.Int32(mi * 16) + group
            rB = rA + cutlass.Int32(8)
            o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
                f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
                f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
                tid,
            )
            if rA < M:
                offA = (slice_base + cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gP_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
            o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
                f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
                f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
                tid,
            )
            if rB < M:
                offB = (slice_base + cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                stg128_u32(gP_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _bsfp8_p1_prod_slice(
    tma_a, mA_tma, tma_b, mB_tma,
    sA0, sB0, sA1, sB1,
    gSA_base: cutlass.Uint64, gSB_base: cutlass.Uint64,
    sf_base: cutlass.Uint32,
    mbar_f0_ptr, mbar_f1_ptr,
    mbar_f0: cutlass.Uint32, mbar_f1: cutlass.Uint32,
    mbar_e0: cutlass.Uint32, mbar_e1: cutlass.Uint32,
    tm: cutlass.Int32, tn: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    kb_lo: cutlass.Int32, kb_hi: cutlass.Int32,
    stage: cutlass.Int32, empty_parity: cutlass.Int32,
):
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(7)
    gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
    gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
    tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
    tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
    tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
    tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

    sa_rows = min_i32(cutlass.Int32(128), sx_stride - m0)
    sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
    tx_bytes = cutlass.Uint32(33280) + sa_bytes

    kb = kb_lo
    while kb < kb_hi:
        kp_sc = cutlass.Int64(kb >> cutlass.Int32(2))
        gSA_p = gSA_base + cutlass.Uint64((kp_sc * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
        gSB_p = gSB_base + cutlass.Uint64((kp_sc * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
        if stage == cutlass.Int32(0):
            mbarrier_wait_u32(mbar_e0, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_f0, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=mbar_f0_ptr)
            cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=mbar_f0_ptr)
            cp_async_bulk_1d(sf_base, gSA_p, sa_bytes, mbar_f0)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p, cutlass.Uint32(512), mbar_f0)
        else:
            mbarrier_wait_u32(mbar_e1, empty_parity)
            mbarrier_arrive_expect_tx_u32(mbar_f1, tx_bytes)
            cute.copy(tma_a, tAgA[(None, kb)], tAsA1, tma_bar_ptr=mbar_f1_ptr)
            cute.copy(tma_b, tBgB[(None, kb)], tBsB1, tma_bar_ptr=mbar_f1_ptr)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(1024), gSA_p, sa_bytes, mbar_f1)
            cp_async_bulk_1d(sf_base + cutlass.Uint32(1536), gSB_p, cutlass.Uint32(512), mbar_f1)
        stage = stage ^ cutlass.Int32(1)
        if stage == cutlass.Int32(0):
            empty_parity = empty_parity ^ cutlass.Int32(1)
        kb = kb + cutlass.Int32(1)
    return stage, empty_parity


@cute.kernel
def _dense_bsfp8_128x128_kernel(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    s_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(65536)
    mbar_f0_ptr = s_mbar.iterator
    mbar_f1_ptr = s_mbar.iterator + 1
    mbar_f0 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f1 = mbar_f0 + cutlass.Uint32(8)
    mbar_e0 = mbar_f0 + cutlass.Uint32(16)
    mbar_e1 = mbar_f0 + cutlass.Uint32(24)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(7)
    total_kb = K >> cutlass.Int32(7)
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    rank = (gdim - cutlass.Int32(1)) - bidx
    sk_iters = sk_tiles * total_kb
    base_iters = sk_iters // gdim
    extra = sk_iters - base_iters * gdim
    iter_start = cutlass.Int32(0)
    iter_end = cutlass.Int32(0)
    if sk_tiles > cutlass.Int32(0):
        if rank < extra:
            iter_start = rank * (base_iters + cutlass.Int32(1))
            iter_end = iter_start + base_iters + cutlass.Int32(1)
        else:
            iter_start = extra * (base_iters + cutlass.Int32(1)) + (rank - extra) * base_iters
            iter_end = iter_start + base_iters

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            stage = cutlass.Int32(0)
            empty_parity = cutlass.Int32(1)
            tile_id = bidx
            cur = iter_start
            while (tile_id < dp_tiles) or (cur < iter_end):
                work_tile = tile_id
                kb_lo = cutlass.Int32(0)
                kb_hi = total_kb
                if tile_id < dp_tiles:
                    tile_id = tile_id + gdim
                else:
                    sk_idx = cur // total_kb
                    kb_lo = cur - sk_idx * total_kb
                    kb_hi = kb_lo + (iter_end - cur)
                    if kb_hi > total_kb:
                        kb_hi = total_kb
                    work_tile = dp_tiles + sk_idx
                    cur = cur + (kb_hi - kb_lo)
                tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
                stage, empty_parity = _bsfp8_p1_prod_slice(
                    tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1,
                    gSA_base, gSB_base, sf_base,
                    mbar_f0_ptr, mbar_f1_ptr, mbar_f0, mbar_f1, mbar_e0, mbar_e1,
                    tm, tn, sx_stride, sw_stride, kb_lo, kb_hi, stage, empty_parity,
                )
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)
        m_w_base = warp_m << cutlass.Int32(6)
        n_w_base = warp_n << cutlass.Int32(5)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(16384 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        gD_base = cutlass.Uint64(D_u16.iterator.toint())
        gP_base = cutlass.Uint64(partials_f32.iterator.toint())
        gF_base = cutlass.Uint64(flags_i32.iterator.toint())
        acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)

        stage = cutlass.Int32(0)
        full_parity = cutlass.Int32(0)
        tile_id = bidx
        cur = iter_start
        while (tile_id < dp_tiles) or (cur < iter_end):
            is_dp = cutlass.Int32(1)
            sk_idx = cutlass.Int32(0)
            work_tile = tile_id
            kb_lo = cutlass.Int32(0)
            kb_hi = total_kb
            if tile_id < dp_tiles:
                tile_id = tile_id + gdim
            else:
                is_dp = cutlass.Int32(0)
                sk_idx = cur // total_kb
                kb_lo = cur - sk_idx * total_kb
                kb_hi = kb_lo + (iter_end - cur)
                if kb_hi > total_kb:
                    kb_hi = total_kb
                work_tile = dp_tiles + sk_idx
                cur = cur + (kb_hi - kb_lo)

            tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
            acc.fill(0.0)
            kb = kb_lo
            while kb < kb_hi:
                st_b = smem_base + cutlass.Uint32(stage << cutlass.Int32(15))
                sf_s = sf_base + cutlass.Uint32(stage << cutlass.Int32(10))
                mf = mbar_f0 + cutlass.Uint32(stage << cutlass.Int32(3))
                me = mbar_e0 + cutlass.Uint32(stage << cutlass.Int32(3))
                mbarrier_wait_u32(mf, full_parity)
                sh = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
                sfa_p = sf_s + sf_a_off
                sfb_p = sf_s + sf_b_off
                sfa0 = lds32(sfa_p) >> sh
                sfa1 = lds32(sfa_p + cutlass.Uint32(64)) >> sh
                sfa2 = lds32(sfa_p + cutlass.Uint32(128)) >> sh
                sfa3 = lds32(sfa_p + cutlass.Uint32(192)) >> sh
                sfb0 = lds32(sfb_p) >> sh
                sfb1 = lds32(sfb_p + cutlass.Uint32(32)) >> sh
                sfb2 = lds32(sfb_p + cutlass.Uint32(64)) >> sh
                sfb3 = lds32(sfb_p + cutlass.Uint32(96)) >> sh
                _bsfp8_compute_stage_128x128_bk128_contig(
                    st_b, ldA_off0, ldB_off0,
                    sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
                    me, acc,
                )
                stage = stage ^ cutlass.Int32(1)
                if stage == cutlass.Int32(0):
                    full_parity = full_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(1)

            if (is_dp == cutlass.Int32(0)) and (kb_lo > cutlass.Int32(0)):
                _bsfp8_sk_store_partials(acc, gP_base, gF_base, bidx, tidx)
            else:
                if (is_dp == cutlass.Int32(0)) and (kb_hi < total_kb):
                    _bsfp8_sk_reduce_peers(
                        acc, gP_base, gF_base, gdim, rank, iter_end,
                        (sk_idx + cutlass.Int32(1)) * total_kb, base_iters, extra, tidx,
                    )
                _bsfp8_epilogue_reg_bf16_128x128(
                    acc, gD_base,
                    (tm << cutlass.Int32(7)) + m_w_base, (tn << cutlass.Int32(7)) + n_w_base,
                    M, N, group, tid,
                )


@cute.jit
def dense_bsfp8_128x128_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    D_u16: cute.Tensor,
    partials_f32: cute.Tensor,
    flags_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    sx_stride: cutlass.Int32,
    sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32,
    sk_tiles: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)),
    )
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, D_u16, partials_f32, flags_i32,
            M, N, K, sx_stride, sw_stride, swizzle_log2, dp_tiles, sk_tiles, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, D_u16, partials_f32, flags_i32,
            M, N, K, sx_stride, sw_stride, swizzle_log2, dp_tiles, sk_tiles, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 5. dense_bsfp8_splitk_128x64_sm120 & dense_bsfp8_160x128_sm120 (Round 6 WS-TMA)
# =============================================================================

@cute.jit
def _bsfp8_compute_stage_128x64_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """32 QMMA.SF.16832/warp over Swizzle<3,4,3> 128x64x128 stage (1x128 x 128x128 byte_sel=0 broadcast)."""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa0, sfb0, sfb1, sfb2, sfb3)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, 0, 0,
        )
        acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, 0, 0,
        )
        acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3] = r0, r1, r2, r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 2, 0], acc[1, 2, 1], acc[1, 2, 2], acc[1, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa1, sfb2, 0, 0,
        )
        acc[1, 2, 0], acc[1, 2, 1], acc[1, 2, 2], acc[1, 2, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, 3, 0], acc[1, 3, 1], acc[1, 3, 2], acc[1, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa1, sfb3, 0, 0,
        )
        acc[1, 3, 0], acc[1, 3, 1], acc[1, 3, 2], acc[1, 3, 3] = r0, r1, r2, r3

        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

    _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa0, sfb0, sfb1, sfb2, sfb3)

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa1, sfb0, sfb1, sfb2, sfb3)


@cute.kernel
def _dense_bsfp8_splitk_128x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1536,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(49152)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(6)

    total_kb = K >> cutlass.Int32(7)
    kb_start = (bidy * total_kb) // split_k
    kb_end = ((bidy + cutlass.Int32(1)) * total_kb) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(128), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(24832) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())

            empty_parity = cutlass.Int32(1)
            kb = kb_start
            kb_even_end = kb_end - cutlass.Int32(1)
            while kb < kb_even_end:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p0, cutlass.Uint32(256), mbar_full_0)

                kb1 = kb + cutlass.Int32(1)
                kp1 = cutlass.Int64(kb1 >> cutlass.Int32(2))
                gSA_p1 = gSA_base + cutlass.Uint64((kp1 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p1 = gSB_base + cutlass.Uint64((kp1 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_1, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb1)], tAsA1, tma_bar_ptr=s_mbar_f1.iterator)
                cute.copy(tma_b, tBgB[(None, kb1)], tBsB1, tma_bar_ptr=s_mbar_f1.iterator)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(768), gSA_p1, sa_bytes, mbar_full_1)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(1280), gSB_p1, cutlass.Uint32(256), mbar_full_1)

                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(2)

            if kb < kb_end:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p0, cutlass.Uint32(256), mbar_full_0)
    else:
        warp_m = warp_id >> cutlass.Int32(1)
        warp_n = warp_id & cutlass.Int32(1)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
        acc.fill(0.0)

        la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = (warp_n << cutlass.Int32(5)) + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

        a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(16384 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        st0 = smem_base
        st1 = smem_base + cutlass.Uint32(24576)
        sf0_a = sf_base + sf_a_off
        sf0_b = sf_base + sf_b_off
        sf1_a = sf_base + cutlass.Uint32(768) + sf_a_off
        sf1_b = sf_base + cutlass.Uint32(768) + sf_b_off

        full_parity = cutlass.Int32(0)
        kb = kb_start
        kb_even_end = kb_end - cutlass.Int32(1)
        while kb < kb_even_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_128x64_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

            kb1 = kb + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_full_1, full_parity)
            sh1 = cutlass.Uint32((kb1 & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf1_a) >> sh1
            sfa1 = lds32(sf1_a + cutlass.Uint32(64)) >> sh1
            sfb0 = lds32(sf1_b) >> sh1
            sfb1 = lds32(sf1_b + cutlass.Uint32(32)) >> sh1
            sfb2 = lds32(sf1_b + cutlass.Uint32(64)) >> sh1
            sfb3 = lds32(sf1_b + cutlass.Uint32(96)) >> sh1
            _bsfp8_compute_stage_128x64_bk128(st1, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc)

            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(2)

        if kb < kb_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_128x64_bk128(st0, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc)

        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _bsfp8_store_splitk_partials_bf16_32cols_mi(
            acc, 2, gP_base, slice_base,
            m0 + (warp_m << cutlass.Int32(5)),
            n0 + (warp_n << cutlass.Int32(5)),
            M, N, group, tid,
        )


@cute.jit
def dense_bsfp8_splitk_128x64_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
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
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_splitk_128x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_splitk_128x64_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.jit
def _bsfp8_compute_stage_160x128_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfa2: cutlass.Uint32,
    sfa3: cutlass.Uint32,
    sfa4: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """80 QMMA.SF.16832/warp over Swizzle<3,4,3> 160x128x128 stage (1x128 x 128x128 byte_sel=0 broadcast)."""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        if cutlass.const_expr(k32 == 0):
            ldA_k = ldA_off0
        else:
            ldA_k = ldA_off0 ^ cutlass.Uint32(k32 * 32)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa0, sfb0, sfb1, sfb2, sfb3)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(4096))

        _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa1, sfb0, sfb1, sfb2, sfb3)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(6144))

        _bsfp8_mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa2, sfb0, sfb1, sfb2, sfb3)
        a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(8192))

        _bsfp8_mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa3, sfb0, sfb1, sfb2, sfb3)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 0, 0], acc[4, 0, 1], acc[4, 0, 2], acc[4, 0, 3],
            a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, sfa4, sfb0, 0, 0,
        )
        acc[4, 0, 0], acc[4, 0, 1], acc[4, 0, 2], acc[4, 0, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 1, 0], acc[4, 1, 1], acc[4, 1, 2], acc[4, 1, 3],
            a2_0, a2_1, a2_2, a2_3, b1_0, b1_1, sfa4, sfb1, 0, 0,
        )
        acc[4, 1, 0], acc[4, 1, 1], acc[4, 1, 2], acc[4, 1, 3] = r0, r1, r2, r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 2, 0], acc[4, 2, 1], acc[4, 2, 2], acc[4, 2, 3],
            a2_0, a2_1, a2_2, a2_3, b2_0, b2_1, sfa4, sfb2, 0, 0,
        )
        acc[4, 2, 0], acc[4, 2, 1], acc[4, 2, 2], acc[4, 2, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[4, 3, 0], acc[4, 3, 1], acc[4, 3, 2], acc[4, 3, 3],
            a2_0, a2_1, a2_2, a2_3, b3_0, b3_1, sfa4, sfb3, 0, 0,
        )
        acc[4, 3, 0], acc[4, 3, 1], acc[4, 3, 2], acc[4, 3, 3] = r0, r1, r2, r3
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa0, sfb0, sfb1, sfb2, sfb3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa1, sfb0, sfb1, sfb2, sfb3)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(6144))

    _bsfp8_mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa2, sfb0, sfb1, sfb2, sfb3)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(8192))

    # Issue #11 MANDATORY: generic->async proxy fence immediately after final ldmatrix_x4!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _bsfp8_mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa3, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_128(acc, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa4, sfb0, sfb1, sfb2, sfb3)


@cute.jit
def _bsfp8_epilogue_reg_bf16_160x128(
    acc: cute.Tensor,
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier BF16 identity epilogue for 5 mi x 4 ni (80 rows x 32 cols/warp)."""
    if m_base < M:
        lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
        n64 = cutlass.Int64(N)
        for mi in cutlass.range_constexpr(5):
            if m_base + cutlass.Int32(mi * 16) < M:
                rA = m_base + cutlass.Int32(mi * 16) + group
                rB = rA + cutlass.Int32(8)
                o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
                    f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                    f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                    f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
                    f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
                    tid,
                )
                if rA < M:
                    offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                    stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
                o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
                    f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                    f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                    f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
                    f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
                    tid,
                )
                if rB < M:
                    offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                    stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.kernel
def _dense_bsfp8_160x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((160, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2304,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(73728)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(159)) // cutlass.Int32(160)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(160)
    n0 = tn << cutlass.Int32(7)
    total_kb = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (160, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(160), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(37376) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())

            empty_parity = cutlass.Int32(1)
            kb = cutlass.Int32(0)
            kb_even_end = total_kb - cutlass.Int32(1)
            while kb < kb_even_end:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(640), gSB_p0, cutlass.Uint32(512), mbar_full_0)

                kb1 = kb + cutlass.Int32(1)
                kp1 = cutlass.Int64(kb1 >> cutlass.Int32(2))
                gSA_p1 = gSA_base + cutlass.Uint64((kp1 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p1 = gSB_base + cutlass.Uint64((kp1 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_1, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb1)], tAsA1, tma_bar_ptr=s_mbar_f1.iterator)
                cute.copy(tma_b, tBgB[(None, kb1)], tBsB1, tma_bar_ptr=s_mbar_f1.iterator)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(1152), gSA_p1, sa_bytes, mbar_full_1)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(1792), gSB_p1, cutlass.Uint32(512), mbar_full_1)

                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(2)

            if kb < total_kb:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(640), gSB_p0, cutlass.Uint32(512), mbar_full_0)
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        m_w_base = warp_m * cutlass.Int32(80)
        n_w_base = warp_n << cutlass.Int32(5)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        acc = cute.make_rmem_tensor(cute.make_layout((5, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
        acc.fill(0.0)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(640 + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(20480 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        st0 = smem_base
        st1 = smem_base + cutlass.Uint32(36864)
        sf0_a = sf_base + sf_a_off
        sf0_b = sf_base + sf_b_off
        sf1_a = sf_base + cutlass.Uint32(1152) + sf_a_off
        sf1_b = sf_base + cutlass.Uint32(1152) + sf_b_off

        full_parity = cutlass.Int32(0)
        kb = cutlass.Int32(0)
        kb_even_end = total_kb - cutlass.Int32(1)
        while kb < kb_even_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfa2 = lds32(sf0_a + cutlass.Uint32(128)) >> sh0
            sfa3 = lds32(sf0_a + cutlass.Uint32(192)) >> sh0
            sfa4 = lds32(sf0_a + cutlass.Uint32(256)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_160x128_bk128(
                st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
            )

            kb1 = kb + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_full_1, full_parity)
            sh1 = cutlass.Uint32((kb1 & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf1_a) >> sh1
            sfa1 = lds32(sf1_a + cutlass.Uint32(64)) >> sh1
            sfa2 = lds32(sf1_a + cutlass.Uint32(128)) >> sh1
            sfa3 = lds32(sf1_a + cutlass.Uint32(192)) >> sh1
            sfa4 = lds32(sf1_a + cutlass.Uint32(256)) >> sh1
            sfb0 = lds32(sf1_b) >> sh1
            sfb1 = lds32(sf1_b + cutlass.Uint32(32)) >> sh1
            sfb2 = lds32(sf1_b + cutlass.Uint32(64)) >> sh1
            sfb3 = lds32(sf1_b + cutlass.Uint32(96)) >> sh1
            _bsfp8_compute_stage_160x128_bk128(
                st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc,
            )

            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(2)

        if kb < total_kb:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfa2 = lds32(sf0_a + cutlass.Uint32(128)) >> sh0
            sfa3 = lds32(sf0_a + cutlass.Uint32(192)) >> sh0
            sfa4 = lds32(sf0_a + cutlass.Uint32(256)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_160x128_bk128(
                st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfa4, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
            )

        _bsfp8_epilogue_reg_bf16_160x128(
            acc, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + m_w_base, n0 + n_w_base, M, N, group, tid,
        )


@cute.jit
def dense_bsfp8_160x128_sm120(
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
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((160, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (160, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, D_u16,
            M, N, K, sx_stride, sw_stride, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_160x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, D_u16,
            M, N, K, sx_stride, sw_stride, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_splitk_128x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    s_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, s_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=128)
    s_mbar_f0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=128)
    s_mbar_f1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e0 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
    s_mbar_e1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(65536)
    mbar_full_0 = cutlass.Uint32(s_mbar_f0.iterator.toint())
    mbar_full_1 = cutlass.Uint32(s_mbar_f1.iterator.toint())
    mbar_empty_0 = cutlass.Uint32(s_mbar_e0.iterator.toint())
    mbar_empty_1 = cutlass.Uint32(s_mbar_e1.iterator.toint())

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full_0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full_1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty_0, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty_1, cutlass.Int32(256))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(7)

    total_kb = K >> cutlass.Int32(7)
    kb_start = (bidy * total_kb) // split_k
    kb_end = ((bidy + cutlass.Int32(1)) * total_kb) // split_k

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(8):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (128, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (128, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(128), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(33280) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())

            empty_parity = cutlass.Int32(1)
            kb = kb_start
            kb_even_end = kb_end - cutlass.Int32(1)
            while kb < kb_even_end:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p0, cutlass.Uint32(512), mbar_full_0)

                kb1 = kb + cutlass.Int32(1)
                kp1 = cutlass.Int64(kb1 >> cutlass.Int32(2))
                gSA_p1 = gSA_base + cutlass.Uint64((kp1 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p1 = gSB_base + cutlass.Uint64((kp1 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_1, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_1, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb1)], tAsA1, tma_bar_ptr=s_mbar_f1.iterator)
                cute.copy(tma_b, tBgB[(None, kb1)], tBsB1, tma_bar_ptr=s_mbar_f1.iterator)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(1024), gSA_p1, sa_bytes, mbar_full_1)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(1536), gSB_p1, cutlass.Uint32(512), mbar_full_1)

                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(2)

            if kb < kb_end:
                kp0 = cutlass.Int64(kb >> cutlass.Int32(2))
                gSA_p0 = gSA_base + cutlass.Uint64((kp0 * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
                gSB_p0 = gSB_base + cutlass.Uint64((kp0 * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
                mbarrier_wait_u32(mbar_empty_0, empty_parity)
                mbarrier_arrive_expect_tx_u32(mbar_full_0, tx_bytes)
                cute.copy(tma_a, tAgA[(None, kb)], tAsA0, tma_bar_ptr=s_mbar_f0.iterator)
                cute.copy(tma_b, tBgB[(None, kb)], tBsB0, tma_bar_ptr=s_mbar_f0.iterator)
                cp_async_bulk_1d(sf_base, gSA_p0, sa_bytes, mbar_full_0)
                cp_async_bulk_1d(sf_base + cutlass.Uint32(512), gSB_p0, cutlass.Uint32(512), mbar_full_0)
    else:
        warp_m = warp_id >> cutlass.Int32(2)
        warp_n = warp_id & cutlass.Int32(3)
        m_w_base = warp_m << cutlass.Int32(6)
        n_w_base = warp_n << cutlass.Int32(5)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
        acc.fill(0.0)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a_off = cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b_off = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(16384 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        st0 = smem_base
        st1 = smem_base + cutlass.Uint32(32768)
        sf0_a = sf_base + sf_a_off
        sf0_b = sf_base + sf_b_off
        sf1_a = sf_base + cutlass.Uint32(1024) + sf_a_off
        sf1_b = sf_base + cutlass.Uint32(1024) + sf_b_off

        full_parity = cutlass.Int32(0)
        kb = kb_start
        kb_even_end = kb_end - cutlass.Int32(1)
        while kb < kb_even_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfa2 = lds32(sf0_a + cutlass.Uint32(128)) >> sh0
            sfa3 = lds32(sf0_a + cutlass.Uint32(192)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_128x128_bk128_contig(
                st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
            )

            kb1 = kb + cutlass.Int32(1)
            mbarrier_wait_u32(mbar_full_1, full_parity)
            sh1 = cutlass.Uint32((kb1 & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf1_a) >> sh1
            sfa1 = lds32(sf1_a + cutlass.Uint32(64)) >> sh1
            sfa2 = lds32(sf1_a + cutlass.Uint32(128)) >> sh1
            sfa3 = lds32(sf1_a + cutlass.Uint32(192)) >> sh1
            sfb0 = lds32(sf1_b) >> sh1
            sfb1 = lds32(sf1_b + cutlass.Uint32(32)) >> sh1
            sfb2 = lds32(sf1_b + cutlass.Uint32(64)) >> sh1
            sfb3 = lds32(sf1_b + cutlass.Uint32(96)) >> sh1
            _bsfp8_compute_stage_128x128_bk128_contig(
                st1, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_1, acc,
            )

            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(2)

        if kb < kb_end:
            mbarrier_wait_u32(mbar_full_0, full_parity)
            sh0 = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
            sfa0 = lds32(sf0_a) >> sh0
            sfa1 = lds32(sf0_a + cutlass.Uint32(64)) >> sh0
            sfa2 = lds32(sf0_a + cutlass.Uint32(128)) >> sh0
            sfa3 = lds32(sf0_a + cutlass.Uint32(192)) >> sh0
            sfb0 = lds32(sf0_b) >> sh0
            sfb1 = lds32(sf0_b + cutlass.Uint32(32)) >> sh0
            sfb2 = lds32(sf0_b + cutlass.Uint32(64)) >> sh0
            sfb3 = lds32(sf0_b + cutlass.Uint32(96)) >> sh0
            _bsfp8_compute_stage_128x128_bk128_contig(
                st0, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3, mbar_empty_0, acc,
            )

        slice_base = cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N)
        gP_base = cutlass.Uint64(partials_u16.iterator.toint())
        _bsfp8_store_splitk_partials_bf16_32cols_mi(
            acc, 4, gP_base, slice_base, m0 + m_w_base, n0 + n_w_base, M, N, group, tid,
        )


@cute.jit
def dense_bsfp8_splitk_128x128_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_u16: cute.Tensor,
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
    s_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_splitk_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_splitk_128x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma,
            SA_i32, SB_i32, partials_u16,
            M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl,
        ).launch(
            grid=[grid_x, split_k, 1],
            block=[_THREADS_WS9, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 6. Wave-Matched Small/Mid-M & 256x128 WS-TMA BSFP8 Kernels (Pure CuTe-DSL AOT)
# =============================================================================

@cute.jit
def _bsfp8_mma_row4_1d(
    acc: cute.Tensor,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    b1_1: cutlass.Uint32,
    b2_0: cutlass.Uint32,
    b2_1: cutlass.Uint32,
    b3_0: cutlass.Uint32,
    b3_1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, 0, 0,
    )
    acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, 0, 0,
    )
    acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[2, 0], acc[2, 1], acc[2, 2], acc[2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, 0, 0,
    )
    acc[2, 0], acc[2, 1], acc[2, 2], acc[2, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[3, 0], acc[3, 1], acc[3, 2], acc[3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, 0, 0,
    )
    acc[3, 0], acc[3, 1], acc[3, 2], acc[3, 3] = r0, r1, r2, r3


@cute.jit
def _bsfp8_mma_row4_nbase(
    acc: cute.Tensor,
    mi: cutlass.Constexpr[int],
    n_base: cutlass.Constexpr[int],
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    b1_1: cutlass.Uint32,
    b2_0: cutlass.Uint32,
    b2_1: cutlass.Uint32,
    b3_0: cutlass.Uint32,
    b3_1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base, 0], acc[mi, n_base, 1], acc[mi, n_base, 2], acc[mi, n_base, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, 0, 0,
    )
    acc[mi, n_base, 0], acc[mi, n_base, 1], acc[mi, n_base, 2], acc[mi, n_base, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1], acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, 0, 0,
    )
    acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1], acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1], acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, 0, 0,
    )
    acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1], acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3] = r0, r1, r2, r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1], acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, 0, 0,
    )
    acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1], acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3] = r0, r1, r2, r3


@cute.jit
def _bsfp8_compute_stage_16x64_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """16 QMMA.SF.16832/warp over Swizzle<3,4,3> BK=128 stage (MI=1); early mbar_empty!"""
    a0, a1, a2, a3 = ldmatrix_x4(stage_base + ldA_off0)
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        _bsfp8_mma_row4_1d(
            acc, a0, a1, a2, a3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa0, sfb0, sfb1, sfb2, sfb3,
        )
        a0, a1, a2, a3 = ldmatrix_x4(stage_base + ldA_nxt)
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _bsfp8_mma_row4_1d(
        acc, a0, a1, a2, a3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa0, sfb0, sfb1, sfb2, sfb3,
    )


@cute.jit
def _bsfp8_compute_stage_96x128_bk128(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa0: cutlass.Uint32,
    sfa1: cutlass.Uint32,
    sfa2: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    sfb2: cutlass.Uint32,
    sfb3: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    """48 QMMA.SF.16832/warp over Swizzle<3,4,3> 96x128x128 stage (MI=3); early mbar_empty!"""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))

    for k32 in cutlass.range_constexpr(3):
        if cutlass.const_expr(k32 == 0):
            ldA_k = ldA_off0
        else:
            ldA_k = ldA_off0 ^ cutlass.Uint32(k32 * 32)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 32)

        _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa0, sfb0, sfb1, sfb2, sfb3)
        a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_k + cutlass.Uint32(4096))

        _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                            sfa1, sfb0, sfb1, sfb2, sfb3)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_nxt)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_nxt + cutlass.Uint32(2048))

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 0, 0], acc[2, 0, 1], acc[2, 0, 2], acc[2, 0, 3],
            a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, sfa2, sfb0, 0, 0,
        )
        acc[2, 0, 0], acc[2, 0, 1], acc[2, 0, 2], acc[2, 0, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 1, 0], acc[2, 1, 1], acc[2, 1, 2], acc[2, 1, 3],
            a2_0, a2_1, a2_2, a2_3, b1_0, b1_1, sfa2, sfb1, 0, 0,
        )
        acc[2, 1, 0], acc[2, 1, 1], acc[2, 1, 2], acc[2, 1, 3] = r0, r1, r2, r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 2, 0], acc[2, 2, 1], acc[2, 2, 2], acc[2, 2, 3],
            a2_0, a2_1, a2_2, a2_3, b2_0, b2_1, sfa2, sfb2, 0, 0,
        )
        acc[2, 2, 0], acc[2, 2, 1], acc[2, 2, 2], acc[2, 2, 3] = r0, r1, r2, r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[2, 3, 0], acc[2, 3, 1], acc[2, 3, 2], acc[2, 3, 3],
            a2_0, a2_1, a2_2, a2_3, b3_0, b3_1, sfa2, sfb3, 0, 0,
        )
        acc[2, 3, 0], acc[2, 3, 1], acc[2, 3, 2], acc[2, 3, 3] = r0, r1, r2, r3
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_nxt + cutlass.Uint32(2048))

    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _bsfp8_mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa0, sfb0, sfb1, sfb2, sfb3)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_3 + cutlass.Uint32(4096))

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _bsfp8_mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa1, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_128(acc, 2, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                        sfa2, sfb0, sfb1, sfb2, sfb3)


@cute.jit
def _bsfp8_epilogue_reg_bf16_mi(
    acc: cute.Tensor,
    MI: cutlass.Constexpr[int],
    n_base: cutlass.Constexpr[int],
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    if m_base < M:
        lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
        n64 = cutlass.Int64(N)
        for mi in cutlass.range_constexpr(MI):
            if m_base + cutlass.Int32(mi * 16) < M:
                rA = m_base + cutlass.Int32(mi * 16) + group
                rB = rA + cutlass.Int32(8)
                o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
                    f32x2_to_bf16x2(acc[mi, n_base, 0], acc[mi, n_base, 1]),
                    f32x2_to_bf16x2(acc[mi, n_base + 1, 0], acc[mi, n_base + 1, 1]),
                    f32x2_to_bf16x2(acc[mi, n_base + 2, 0], acc[mi, n_base + 2, 1]),
                    f32x2_to_bf16x2(acc[mi, n_base + 3, 0], acc[mi, n_base + 3, 1]),
                    tid,
                )
                if rA < M:
                    offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                    stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
                o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
                    f32x2_to_bf16x2(acc[mi, n_base, 2], acc[mi, n_base, 3]),
                    f32x2_to_bf16x2(acc[mi, n_base + 1, 2], acc[mi, n_base + 1, 3]),
                    f32x2_to_bf16x2(acc[mi, n_base + 2, 2], acc[mi, n_base + 2, 3]),
                    f32x2_to_bf16x2(acc[mi, n_base + 3, 2], acc[mi, n_base + 3, 3]),
                    tid,
                )
                if rB < M:
                    offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
                    stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _bsfp8_epilogue_reg_bf16_1d(
    acc: cute.Tensor,
    gD_base: cutlass.Uint64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    if m_base < M:
        lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
        n64 = cutlass.Int64(N)
        rA = m_base + group
        rB = rA + cutlass.Int32(8)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[0, 0], acc[0, 1]),
            f32x2_to_bf16x2(acc[1, 0], acc[1, 1]),
            f32x2_to_bf16x2(acc[2, 0], acc[2, 1]),
            f32x2_to_bf16x2(acc[3, 0], acc[3, 1]),
            tid,
        )
        if rA < M:
            offA = (cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[0, 2], acc[0, 3]),
            f32x2_to_bf16x2(acc[1, 2], acc[1, 3]),
            f32x2_to_bf16x2(acc[2, 2], acc[2, 3]),
            f32x2_to_bf16x2(acc[3, 2], acc[3, 3]),
            tid,
        )
        if rB < M:
            offB = (cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gD_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _bsfp8_store_splitk_partials_bf16_1d(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    slice_base: cutlass.Int64,
    m_base: cutlass.Int32,
    col_w: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    if m_base < M:
        lane_byte = cutlass.Uint64(tid << cutlass.Int32(4))
        n64 = cutlass.Int64(N)
        rA = m_base + group
        rB = rA + cutlass.Int32(8)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[0, 0], acc[0, 1]),
            f32x2_to_bf16x2(acc[1, 0], acc[1, 1]),
            f32x2_to_bf16x2(acc[2, 0], acc[2, 1]),
            f32x2_to_bf16x2(acc[3, 0], acc[3, 1]),
            tid,
        )
        if rA < M:
            offA = (slice_base + cutlass.Int64(rA) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gP_base + cutlass.Uint64(offA) + lane_byte, o0, o1, o2, o3)
        o0, o1, o2, o3 = _bsfp8_transpose_4x4_bf16x2_u32(
            f32x2_to_bf16x2(acc[0, 2], acc[0, 3]),
            f32x2_to_bf16x2(acc[1, 2], acc[1, 3]),
            f32x2_to_bf16x2(acc[2, 2], acc[2, 3]),
            f32x2_to_bf16x2(acc[3, 2], acc[3, 3]),
            tid,
        )
        if rB < M:
            offB = (slice_base + cutlass.Int64(rB) * n64 + cutlass.Int64(col_w)) << cutlass.Int64(1)
            stg128_u32(gP_base + cutlass.Uint64(offB) + lane_byte, o0, o1, o2, o3)


@cute.jit
def _bsfp8_prod_step(
    tma_a, tAgA, tAsA,
    tma_b, tBgB, tBsB,
    sf_a: cutlass.Uint32, sf_b: cutlass.Uint32,
    gSA_base: cutlass.Uint64, gSB_base: cutlass.Uint64,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    sa_bytes: cutlass.Uint32, sb_bytes: cutlass.Constexpr[int],
    tx_bytes: cutlass.Uint32,
    mbar_full_ptr, mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32, empty_parity: cutlass.Int32,
    kb: cutlass.Int32,
):
    kp_sc = cutlass.Int64(kb >> cutlass.Int32(2))
    gSA_p = gSA_base + cutlass.Uint64((kp_sc * cutlass.Int64(sx_stride) + cutlass.Int64(m0)) << cutlass.Int64(2))
    gSB_p = gSB_base + cutlass.Uint64((kp_sc * cutlass.Int64(sw_stride) + cutlass.Int64(n0)) << cutlass.Int64(2))
    mbarrier_wait_u32(mbar_empty, empty_parity)
    mbarrier_arrive_expect_tx_u32(mbar_full, tx_bytes)
    cute.copy(tma_a, tAgA[(None, kb)], tAsA, tma_bar_ptr=mbar_full_ptr)
    cute.copy(tma_b, tBgB[(None, kb)], tBsB, tma_bar_ptr=mbar_full_ptr)
    cp_async_bulk_1d(sf_a, gSA_p, sa_bytes, mbar_full)
    cp_async_bulk_1d(sf_b, gSB_p, cutlass.Uint32(sb_bytes), mbar_full)


@cute.jit
def _bsfp8_cons_mi1_step(
    st_base: cutlass.Uint32,
    sf_a: cutlass.Uint32,
    sf_b: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    full_parity: cutlass.Int32,
    kb: cutlass.Int32,
    acc: cute.Tensor,
):
    mbarrier_wait_u32(mbar_full, full_parity)
    sh = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
    sfa0 = lds32(sf_a) >> sh
    sfb0 = lds32(sf_b) >> sh
    sfb1 = lds32(sf_b + cutlass.Uint32(32)) >> sh
    sfb2 = lds32(sf_b + cutlass.Uint32(64)) >> sh
    sfb3 = lds32(sf_b + cutlass.Uint32(96)) >> sh
    _bsfp8_compute_stage_16x64_bk128(st_base, ldA_off0, ldB_off0, sfa0, sfb0, sfb1, sfb2, sfb3, mbar_empty, acc)


@cute.jit
def _bsfp8_cons_mi2_step(
    st_base: cutlass.Uint32,
    sf_a: cutlass.Uint32,
    sf_b: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    full_parity: cutlass.Int32,
    kb: cutlass.Int32,
    acc: cute.Tensor,
):
    mbarrier_wait_u32(mbar_full, full_parity)
    sh = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
    sfa0 = lds32(sf_a) >> sh
    sfa1 = lds32(sf_a + cutlass.Uint32(64)) >> sh
    sfb0 = lds32(sf_b) >> sh
    sfb1 = lds32(sf_b + cutlass.Uint32(32)) >> sh
    sfb2 = lds32(sf_b + cutlass.Uint32(64)) >> sh
    sfb3 = lds32(sf_b + cutlass.Uint32(96)) >> sh
    _bsfp8_compute_stage_128x64_bk128(st_base, ldA_off0, ldB_off0, sfa0, sfa1, sfb0, sfb1, sfb2, sfb3, mbar_empty, acc)


@cute.jit
def _bsfp8_cons_mi3_step(
    st_base: cutlass.Uint32,
    sf_a: cutlass.Uint32,
    sf_b: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    mbar_full: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    full_parity: cutlass.Int32,
    kb: cutlass.Int32,
    acc: cute.Tensor,
):
    mbarrier_wait_u32(mbar_full, full_parity)
    sh = cutlass.Uint32((kb & cutlass.Int32(3)) << cutlass.Int32(3))
    sfa0 = lds32(sf_a) >> sh
    sfa1 = lds32(sf_a + cutlass.Uint32(64)) >> sh
    sfa2 = lds32(sf_a + cutlass.Uint32(128)) >> sh
    sfb0 = lds32(sf_b) >> sh
    sfb1 = lds32(sf_b + cutlass.Uint32(32)) >> sh
    sfb2 = lds32(sf_b + cutlass.Uint32(64)) >> sh
    sfb3 = lds32(sf_b + cutlass.Uint32(96)) >> sh
    _bsfp8_compute_stage_96x128_bk128(st_base, ldA_off0, ldB_off0, sfa0, sfa1, sfa2, sfb0, sfb1, sfb2, sfb3, mbar_empty, acc)


@cute.jit
def _bsfp8_run_2stage_body(
    tma_a, mA_tma, tma_b, mB_tma,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    WM_SHIFT: cutlass.Constexpr[int], WN_SHIFT: cutlass.Constexpr[int],
    MI: cutlass.Constexpr[int],
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    kb_start: cutlass.Int32, kb_end: cutlass.Int32,
    tidx: cutlass.Int32, pdl: cutlass.Int32,
):
    """Shared 2-stage Swizzle<3,4,3> BK=128 WS-TMA producer/consumer body for (96x128, 128x64, 64x64)."""
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BM, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BN, 128), stride=(128, 1)))
    ab_stage_bytes = (BM + BN) * 128
    sa_cap = ((BM * 4 + 127) // 128) * 128
    sb_bytes = BN * 4
    sf_step = ((sa_cap + sb_bytes + 127) // 128) * 128
    wn_mask = (1 << WN_SHIFT) - 1
    n_math_warps = (1 << WM_SHIFT) * (1 << WN_SHIFT)

    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2 * sf_step,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(2 * ab_stage_bytes)
    mb_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f0, mbar_f1 = mb_base, mb_base + cutlass.Uint32(8)
    mbar_e0, mbar_e1 = mb_base + cutlass.Uint32(16), mb_base + cutlass.Uint32(24)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(n_math_warps * 32))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(n_math_warps * 32))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    acc = cute.make_rmem_tensor(cute.make_layout((MI, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)

    if warp_id == cutlass.Int32(n_math_warps):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (BM, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (BN, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(BM), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(ab_stage_bytes + sb_bytes) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            it = s_mbar.iterator

            empty_parity = cutlass.Int32(1)
            kb = kb_start
            while kb + cutlass.Int32(1) < kb_end:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
                _bsfp8_prod_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(sf_step), sf_base + cutlass.Uint32(sf_step + sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it + 1, mbar_f1, mbar_e1, empty_parity, kb + cutlass.Int32(1))
                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(2)
            if kb < kb_end:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
    else:
        warp_m = warp_id >> cutlass.Int32(WN_SHIFT)
        warp_n = warp_id & cutlass.Int32(wn_mask)
        m_w_base = warp_m * cutlass.Int32(16 * MI)
        n_w_base = warp_n << cutlass.Int32(5)
        group = lane >> cutlass.Int32(2)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a = sf_base + cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b = sf_base + cutlass.Uint32(sa_cap + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32((BM * 128) + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        full_parity = cutlass.Int32(0)
        kb = kb_start
        while kb + cutlass.Int32(1) < kb_end:
            if cutlass.const_expr(MI == 3):
                _bsfp8_cons_mi3_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
                _bsfp8_cons_mi3_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb + cutlass.Int32(1), acc)
            else:
                _bsfp8_cons_mi2_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
                _bsfp8_cons_mi2_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb + cutlass.Int32(1), acc)
            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(2)
        if kb < kb_end:
            if cutlass.const_expr(MI == 3):
                _bsfp8_cons_mi3_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
            else:
                _bsfp8_cons_mi2_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
    return acc


@cute.jit
def _bsfp8_run_3stage_body(
    tma_a, mA_tma, tma_b, mB_tma,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    WARPS_M: cutlass.Constexpr[int], WN_SHIFT: cutlass.Constexpr[int],
    MI: cutlass.Constexpr[int],
    tm: cutlass.Int32, tn: cutlass.Int32,
    m0: cutlass.Int32, n0: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    kb_start: cutlass.Int32, kb_end: cutlass.Int32,
    tidx: cutlass.Int32, pdl: cutlass.Int32,
    acc: cute.Tensor,
):
    """Shared 3-stage Swizzle<3,4,3> BK=128 WS-TMA producer/consumer body for (64x128, 32x128, 16x128, 32x64)."""
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BM, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((BN, 128), stride=(128, 1)))
    ab_stage_bytes = (BM + BN) * 128
    sa_cap = ((BM * 4 + 127) // 128) * 128
    sb_bytes = BN * 4
    sf_step = ((sa_cap + sb_bytes + 127) // 128) * 128
    wn_mask = (1 << WN_SHIFT) - 1
    n_math_warps = WARPS_M * (1 << WN_SHIFT)

    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((3 * sf_step,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((6,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(3 * ab_stage_bytes)
    mb_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f0, mbar_f1, mbar_f2 = mb_base, mb_base + cutlass.Uint32(8), mb_base + cutlass.Uint32(16)
    mbar_e0, mbar_e1, mbar_e2 = mb_base + cutlass.Uint32(24), mb_base + cutlass.Uint32(32), mb_base + cutlass.Uint32(40)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(n_math_warps * 32))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(n_math_warps * 32))
        mbarrier_init_u32(mbar_e2, cutlass.Int32(n_math_warps * 32))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(n_math_warps):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (BM, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (BN, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(BM), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(ab_stage_bytes + sb_bytes) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            it = s_mbar.iterator

            empty_parity = cutlass.Int32(1)
            kb = kb_start
            while kb + cutlass.Int32(2) < kb_end:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
                _bsfp8_prod_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(sf_step), sf_base + cutlass.Uint32(sf_step + sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it + 1, mbar_f1, mbar_e1, empty_parity, kb + cutlass.Int32(1))
                _bsfp8_prod_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(2 * sf_step), sf_base + cutlass.Uint32(2 * sf_step + sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it + 2, mbar_f2, mbar_e2, empty_parity, kb + cutlass.Int32(2))
                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(3)
            if kb < kb_end:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
                kb = kb + cutlass.Int32(1)
            if kb < kb_end:
                _bsfp8_prod_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(sf_step), sf_base + cutlass.Uint32(sf_step + sa_cap), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, sb_bytes, tx_bytes, it + 1, mbar_f1, mbar_e1, empty_parity, kb)
    else:
        warp_m = cutlass.Int32(0)
        if cutlass.const_expr(WARPS_M > 1):
            warp_m = warp_id >> cutlass.Int32(WN_SHIFT)
        warp_n = warp_id & cutlass.Int32(wn_mask)
        m_w_base = warp_m * cutlass.Int32(16 * MI)
        n_w_base = warp_n << cutlass.Int32(5)
        group = lane >> cutlass.Int32(2)

        la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = n_w_base + group
        sf_a = sf_base + cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b = sf_base + cutlass.Uint32(sa_cap + (lb_row << cutlass.Int32(2)))

        a_row0 = m_w_base + (lane & cutlass.Int32(15))
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32((BM * 128) + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        full_parity = cutlass.Int32(0)
        kb = kb_start
        while kb + cutlass.Int32(2) < kb_end:
            if cutlass.const_expr(MI == 2):
                _bsfp8_cons_mi2_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
                _bsfp8_cons_mi2_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb + cutlass.Int32(1), acc)
                _bsfp8_cons_mi2_step(smem_base + cutlass.Uint32(2 * ab_stage_bytes), sf_a + cutlass.Uint32(2 * sf_step), sf_b + cutlass.Uint32(2 * sf_step), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, kb + cutlass.Int32(2), acc)
            else:
                _bsfp8_cons_mi1_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
                _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb + cutlass.Int32(1), acc)
                _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(2 * ab_stage_bytes), sf_a + cutlass.Uint32(2 * sf_step), sf_b + cutlass.Uint32(2 * sf_step), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, kb + cutlass.Int32(2), acc)
            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(3)
        if kb < kb_end:
            if cutlass.const_expr(MI == 2):
                _bsfp8_cons_mi2_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
            else:
                _bsfp8_cons_mi1_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
            kb = kb + cutlass.Int32(1)
        if kb < kb_end:
            if cutlass.const_expr(MI == 2):
                _bsfp8_cons_mi2_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb, acc)
            else:
                _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(ab_stage_bytes), sf_a + cutlass.Uint32(sf_step), sf_b + cutlass.Uint32(sf_step), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb, acc)


# --- 6a. 96x128 (2-stage WS-TMA DP & BF16p Split-K) ---

@cute.kernel
def _dense_bsfp8_96x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(95)) // cutlass.Int32(96)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(96)
    n0 = tn << cutlass.Int32(7)
    acc = _bsfp8_run_2stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        96, 128, 1, 2, 3, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(8):
        _bsfp8_epilogue_reg_bf16_mi(
            acc, 3, 0, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(48),
            n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_96x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (96, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_96x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_96x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_splitk_96x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(95)) // cutlass.Int32(96)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm * cutlass.Int32(96)
    n0 = tn << cutlass.Int32(7)
    total_kb = K >> cutlass.Int32(7)
    kb_start = (bidy * total_kb) // split_k
    kb_end = ((bidy + cutlass.Int32(1)) * total_kb) // split_k
    acc = _bsfp8_run_2stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        96, 128, 1, 2, 3, tm, tn, m0, n0, sx_stride, sw_stride,
        kb_start, kb_end, tidx, pdl,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(8):
        _bsfp8_store_splitk_partials_bf16_32cols_mi(
            acc, 3, cutlass.Uint64(partials_u16.iterator.toint()),
            cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N),
            m0 + (warp_id >> cutlass.Int32(2)) * cutlass.Int32(48),
            n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_splitk_96x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((96, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (96, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_splitk_96x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_splitk_96x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


# --- 6b. 128x64 (2-stage WS-TMA DP) & 64x64 (2-stage WS-TMA DP & BF16p Split-K, 2 CTAs/SM) ---

@cute.kernel
def _dense_bsfp8_128x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(6)
    acc = _bsfp8_run_2stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        128, 64, 2, 1, 2, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(8):
        _bsfp8_epilogue_reg_bf16_mi(
            acc, 2, 0, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_128x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_128x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_128x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_64x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(6)
    acc = _bsfp8_run_2stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        64, 64, 1, 1, 2, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(4):
        _bsfp8_epilogue_reg_bf16_mi(
            acc, 2, 0, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_64x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_64x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_64x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_splitk_64x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(6)
    total_kb = K >> cutlass.Int32(7)
    kb_start = (bidy * total_kb) // split_k
    kb_end = ((bidy + cutlass.Int32(1)) * total_kb) // split_k
    acc = _bsfp8_run_2stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        64, 64, 1, 1, 2, tm, tn, m0, n0, sx_stride, sw_stride,
        kb_start, kb_end, tidx, pdl,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(4):
        _bsfp8_store_splitk_partials_bf16_32cols_mi(
            acc, 2, cutlass.Uint64(partials_u16.iterator.toint()),
            cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(5)),
            n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_splitk_64x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_layout, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, s_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_splitk_64x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_splitk_64x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )


# --- 6c. 64x128, 32x128, 16x128, 32x64 (3-stage WS-TMA DP & 32x64 BF16p Split-K) ---

@cute.kernel
def _dense_bsfp8_64x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)
    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4), stride=(16, 4, 1)), cutlass.Float32)
    acc.fill(0.0)
    _bsfp8_run_3stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        64, 128, 2, 2, 2, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl, acc,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(8):
        _bsfp8_epilogue_reg_bf16_mi(
            acc, 2, 0, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(5)),
            n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_64x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (64, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_64x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_64x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_32x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(7)
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)
    _bsfp8_run_3stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        32, 128, 2, 2, 1, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl, acc,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(8):
        _bsfp8_epilogue_reg_bf16_1d(
            acc, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(2)) << cutlass.Int32(4)),
            n0 + ((warp_id & cutlass.Int32(3)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_32x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_32x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_32x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS9, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_16x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(7)
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)
    _bsfp8_run_3stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        16, 128, 1, 2, 1, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl, acc,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(4):
        _bsfp8_epilogue_reg_bf16_1d(
            acc, cutlass.Uint64(D_u16.iterator.toint()),
            m0, n0 + (warp_id << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_16x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_16x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_16x128_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_32x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)
    _bsfp8_run_3stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        32, 64, 2, 1, 1, tm, tn, m0, n0, sx_stride, sw_stride,
        cutlass.Int32(0), K >> cutlass.Int32(7), tidx, pdl, acc,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(4):
        _bsfp8_epilogue_reg_bf16_1d(
            acc, cutlass.Uint64(D_u16.iterator.toint()),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_32x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_32x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_32x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_bsfp8_splitk_32x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    tiles_m = (M + cutlass.Int32(31)) >> cutlass.Int32(5)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(5)
    n0 = tn << cutlass.Int32(6)
    total_kb = K >> cutlass.Int32(7)
    kb_start = (bidy * total_kb) // split_k
    kb_end = ((bidy + cutlass.Int32(1)) * total_kb) // split_k
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    acc.fill(0.0)
    _bsfp8_run_3stage_body(
        tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32,
        32, 64, 2, 1, 1, tm, tn, m0, n0, sx_stride, sw_stride,
        kb_start, kb_end, tidx, pdl, acc,
    )
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    if warp_id < cutlass.Int32(4):
        _bsfp8_store_splitk_partials_bf16_1d(
            acc, cutlass.Uint64(partials_u16.iterator.toint()),
            cutlass.Int64(bidy) * cutlass.Int64(M) * cutlass.Int64(N),
            m0 + ((warp_id >> cutlass.Int32(1)) << cutlass.Int32(4)),
            n0 + ((warp_id & cutlass.Int32(1)) << cutlass.Int32(5)),
            M, N, lane >> cutlass.Int32(2), lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_splitk_32x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, partials_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    split_k: cutlass.Int32, swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (32, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_splitk_32x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_splitk_32x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, partials_u16, M, N, K, sx_stride, sw_stride, split_k, swizzle_log2, pdl).launch(
            grid=[grid_x, split_k, 1], block=[_THREADS_WS5, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )


# --- 6d. 16x64 (4-stage WS-TMA DP, 42.5 KiB, 96 thr 1x2+1, 2 CTAs/SM) ---

@cute.kernel
def _dense_bsfp8_16x64_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA3 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB3 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1536,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((8,)), byte_alignment=128)

    sf_base = cutlass.Uint32(s_sf.iterator.toint())
    smem_base = sf_base - cutlass.Uint32(40960)
    mb_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_f0, mbar_f1 = mb_base, mb_base + cutlass.Uint32(8)
    mbar_f2, mbar_f3 = mb_base + cutlass.Uint32(16), mb_base + cutlass.Uint32(24)
    mbar_e0, mbar_e1 = mb_base + cutlass.Uint32(32), mb_base + cutlass.Uint32(40)
    mbar_e2, mbar_e3 = mb_base + cutlass.Uint32(48), mb_base + cutlass.Uint32(56)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_f0, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f1, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f2, cutlass.Int32(1))
        mbarrier_init_u32(mbar_f3, cutlass.Int32(1))
        mbarrier_init_u32(mbar_e0, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e1, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e2, cutlass.Int32(64))
        mbarrier_init_u32(mbar_e3, cutlass.Int32(64))
        fence_mbarrier_init_release()
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    tiles_m = (M + cutlass.Int32(15)) >> cutlass.Int32(4)
    tiles_n = N >> cutlass.Int32(6)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(4)
    n0 = tn << cutlass.Int32(6)
    total_kb = K >> cutlass.Int32(7)

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(2):
        if lane == cutlass.Int32(0):
            gA_tile = cute.local_tile(mA_tma, (16, 128), (tm, None))
            gB_tile = cute.local_tile(mB_tma, (64, 128), (tn, None))
            tAsA0, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA1, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA2, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tAsA3, _ = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA3, 0, 2), cute.group_modes(gA_tile, 0, 2))
            tBsB0, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB1, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB2, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
            tBsB3, _ = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB3, 0, 2), cute.group_modes(gB_tile, 0, 2))

            sa_rows = min_i32(cutlass.Int32(16), sx_stride - m0)
            sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
            tx_bytes = cutlass.Uint32(10496) + sa_bytes
            gSA_base = cutlass.Uint64(SA_i32.iterator.toint())
            gSB_base = cutlass.Uint64(SB_i32.iterator.toint())
            it = s_mbar.iterator

            empty_parity = cutlass.Int32(1)
            kb = cutlass.Int32(0)
            while kb + cutlass.Int32(3) < total_kb:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
                _bsfp8_prod_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it + 1, mbar_f1, mbar_e1, empty_parity, kb + cutlass.Int32(1))
                _bsfp8_prod_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it + 2, mbar_f2, mbar_e2, empty_parity, kb + cutlass.Int32(2))
                _bsfp8_prod_step(tma_a, tAgA, tAsA3, tma_b, tBgB, tBsB3, sf_base + cutlass.Uint32(1152), sf_base + cutlass.Uint32(1280), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it + 3, mbar_f3, mbar_e3, empty_parity, kb + cutlass.Int32(3))
                empty_parity = empty_parity ^ cutlass.Int32(1)
                kb = kb + cutlass.Int32(4)
            if kb < total_kb:
                _bsfp8_prod_step(tma_a, tAgA, tAsA0, tma_b, tBgB, tBsB0, sf_base, sf_base + cutlass.Uint32(128), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it, mbar_f0, mbar_e0, empty_parity, kb)
                kb = kb + cutlass.Int32(1)
            if kb < total_kb:
                _bsfp8_prod_step(tma_a, tAgA, tAsA1, tma_b, tBgB, tBsB1, sf_base + cutlass.Uint32(384), sf_base + cutlass.Uint32(512), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it + 1, mbar_f1, mbar_e1, empty_parity, kb)
                kb = kb + cutlass.Int32(1)
            if kb < total_kb:
                _bsfp8_prod_step(tma_a, tAgA, tAsA2, tma_b, tBgB, tBsB2, sf_base + cutlass.Uint32(768), sf_base + cutlass.Uint32(896), gSA_base, gSB_base, sx_stride, sw_stride, m0, n0, sa_bytes, 256, tx_bytes, it + 2, mbar_f2, mbar_e2, empty_parity, kb)
    else:
        acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
        acc.fill(0.0)
        group = lane >> cutlass.Int32(2)
        la_row = group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = (warp_id << cutlass.Int32(5)) + group
        sf_a = sf_base + cutlass.Uint32(la_row << cutlass.Int32(2))
        sf_b = sf_base + cutlass.Uint32(128 + (lb_row << cutlass.Int32(2)))

        a_row0 = lane & cutlass.Int32(15)
        a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = (warp_id << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
        ldB_off0 = cutlass.Uint32(2048 + (b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

        full_parity = cutlass.Int32(0)
        kb = cutlass.Int32(0)
        while kb + cutlass.Int32(3) < total_kb:
            _bsfp8_cons_mi1_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
            _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(10240), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb + cutlass.Int32(1), acc)
            _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(20480), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, kb + cutlass.Int32(2), acc)
            _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(30720), sf_a + cutlass.Uint32(1152), sf_b + cutlass.Uint32(1152), ldA_off0, ldB_off0, mbar_f3, mbar_e3, full_parity, kb + cutlass.Int32(3), acc)
            full_parity = full_parity ^ cutlass.Int32(1)
            kb = kb + cutlass.Int32(4)
        if kb < total_kb:
            _bsfp8_cons_mi1_step(smem_base, sf_a, sf_b, ldA_off0, ldB_off0, mbar_f0, mbar_e0, full_parity, kb, acc)
            kb = kb + cutlass.Int32(1)
        if kb < total_kb:
            _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(10240), sf_a + cutlass.Uint32(384), sf_b + cutlass.Uint32(384), ldA_off0, ldB_off0, mbar_f1, mbar_e1, full_parity, kb, acc)
            kb = kb + cutlass.Int32(1)
        if kb < total_kb:
            _bsfp8_cons_mi1_step(smem_base + cutlass.Uint32(20480), sf_a + cutlass.Uint32(768), sf_b + cutlass.Uint32(768), ldA_off0, ldB_off0, mbar_f2, mbar_e2, full_parity, kb, acc)

        _bsfp8_epilogue_reg_bf16_1d(
            acc, cutlass.Uint64(D_u16.iterator.toint()),
            m0, n0 + (warp_id << cutlass.Int32(5)),
            M, N, group, lane & cutlass.Int32(3),
        )


@cute.jit
def dense_bsfp8_16x64_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor, D_u16: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((16, 128), stride=(128, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (16, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (64, 128))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_16x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS3, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_16x64_kernel(tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, M, N, K, sx_stride, sw_stride, swizzle_log2, pdl).launch(
            grid=[grid_x, 1, 1], block=[_THREADS_WS3, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=2, preferred_smem_carveout=100,
        )


# --- 6e. 256x128 (Persistent Hybrid Stream-K 3-stage 8-warp 2D TMA 256x128x64, 78.6 KiB) ---

@cute.jit
def _bsfp8_sk_store_partials_8w(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    gF_base: cutlass.Uint64,
    bidx: cutlass.Int32,
    tidx: cutlass.Int32,
):
    slot_bytes = cutlass.Int64(131072)
    base = gP_base + cutlass.Uint64(cutlass.Int64(bidx) * slot_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
    for mi in cutlass.range_constexpr(4):
        for ni in cutlass.range_constexpr(8):
            off = cutlass.Uint64((mi * 8 + ni) * 4096)
            _bsfp8_stg128_f32(base + off, acc[mi, ni, 0], acc[mi, ni, 1], acc[mi, ni, 2], acc[mi, ni, 3])
    named_barrier_sync(1, 256)
    if tidx == cutlass.Int32(0):
        _bsfp8_st_release_gpu_u32(gF_base + cutlass.Uint64(cutlass.Int64(bidx) << cutlass.Int64(2)), cutlass.Uint32(1))


@cute.jit
def _bsfp8_sk_reduce_peers_8w(
    acc: cute.Tensor,
    gP_base: cutlass.Uint64,
    gF_base: cutlass.Uint64,
    grid_x: cutlass.Int32,
    rank: cutlass.Int32,
    iter_end: cutlass.Int32,
    tile_iter_end: cutlass.Int32,
    base_iters: cutlass.Int32,
    extra: cutlass.Int32,
    tidx: cutlass.Int32,
):
    slot_bytes = cutlass.Int64(131072)
    mi_end = min_i32(cutlass.Int32(4), grid_x + cutlass.Int32(4))
    peer_iter = iter_end
    peer_rank = rank + cutlass.Int32(1)
    while peer_iter < tile_iter_end:
        peer_bidx = (grid_x - cutlass.Int32(1)) - peer_rank
        if tidx == cutlass.Int32(0):
            f_addr = gF_base + cutlass.Uint64(cutlass.Int64(peer_bidx) << cutlass.Int64(2))
            ready = cutlass.Uint32(0)
            while ready == cutlass.Uint32(0):
                ready = _bsfp8_ld_acquire_gpu_u32(f_addr)
        named_barrier_sync(1, 256)
        base = gP_base + cutlass.Uint64(cutlass.Int64(peer_bidx) * slot_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
        mi_r = cutlass.Int32(0)
        while mi_r < mi_end:
            if mi_r == cutlass.Int32(0):
                for ni in cutlass.range_constexpr(8):
                    p0, p1, p2, p3 = _bsfp8_ldg128_f32(base + cutlass.Uint64(ni * 4096))
                    acc[0, ni, 0], acc[0, ni, 1] = add_rn_f32x2(acc[0, ni, 0], acc[0, ni, 1], p0, p1)
                    acc[0, ni, 2], acc[0, ni, 3] = add_rn_f32x2(acc[0, ni, 2], acc[0, ni, 3], p2, p3)
            elif mi_r == cutlass.Int32(1):
                for ni in cutlass.range_constexpr(8):
                    p0, p1, p2, p3 = _bsfp8_ldg128_f32(base + cutlass.Uint64((8 + ni) * 4096))
                    acc[1, ni, 0], acc[1, ni, 1] = add_rn_f32x2(acc[1, ni, 0], acc[1, ni, 1], p0, p1)
                    acc[1, ni, 2], acc[1, ni, 3] = add_rn_f32x2(acc[1, ni, 2], acc[1, ni, 3], p2, p3)
            elif mi_r == cutlass.Int32(2):
                for ni in cutlass.range_constexpr(8):
                    p0, p1, p2, p3 = _bsfp8_ldg128_f32(base + cutlass.Uint64((16 + ni) * 4096))
                    acc[2, ni, 0], acc[2, ni, 1] = add_rn_f32x2(acc[2, ni, 0], acc[2, ni, 1], p0, p1)
                    acc[2, ni, 2], acc[2, ni, 3] = add_rn_f32x2(acc[2, ni, 2], acc[2, ni, 3], p2, p3)
            else:
                for ni in cutlass.range_constexpr(8):
                    p0, p1, p2, p3 = _bsfp8_ldg128_f32(base + cutlass.Uint64((24 + ni) * 4096))
                    acc[3, ni, 0], acc[3, ni, 1] = add_rn_f32x2(acc[3, ni, 0], acc[3, ni, 1], p0, p1)
                    acc[3, ni, 2], acc[3, ni, 3] = add_rn_f32x2(acc[3, ni, 2], acc[3, ni, 3], p2, p3)
            mi_r = mi_r + cutlass.Int32(1)
        named_barrier_sync(1, 256)
        if tidx == cutlass.Int32(0):
            _bsfp8_st_release_gpu_u32(gF_base + cutlass.Uint64(cutlass.Int64(peer_bidx) << cutlass.Int64(2)), cutlass.Uint32(0))
        peer_len = base_iters
        if peer_rank < extra:
            peer_len = base_iters + cutlass.Int32(1)
        peer_iter = peer_iter + peer_len
        peer_rank = peer_rank + cutlass.Int32(1)


@cute.jit
def _bsfp8_compute_stage_256x128_bk64(
    stage_base: cutlass.Uint32,
    ldAB_off0: cutlass.Uint32,
    sf_s: cutlass.Uint32,
    sf_ab_off: cutlass.Uint32,
    sh: cutlass.Uint32,
    mbar_empty: cutlass.Uint32,
    acc: cute.Tensor,
):
    ldA_off0 = ldAB_off0 & cutlass.Uint32(0xFFFF)
    ldB_off0 = ldAB_off0 >> cutlass.Uint32(16)
    sfa_p = sf_s + (sf_ab_off & cutlass.Uint32(0xFFFF))
    sfb_p = sf_s + (sf_ab_off >> cutlass.Uint32(16))
    sfa0 = lds32(sfa_p) >> sh
    sfa1 = lds32(sfa_p + cutlass.Uint32(64)) >> sh
    sfa2 = lds32(sfa_p + cutlass.Uint32(128)) >> sh
    sfa3 = lds32(sfa_p + cutlass.Uint32(192)) >> sh
    sfb0 = lds32(sfb_p) >> sh
    sfb1 = lds32(sfb_p + cutlass.Uint32(32)) >> sh
    sfb2 = lds32(sfb_p + cutlass.Uint32(64)) >> sh
    sfb3 = lds32(sfb_p + cutlass.Uint32(96)) >> sh

    ldA1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB1 = ldB_off0 ^ cutlass.Uint32(32)

    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(2048))
    a3_0, a3_1, a3_2, a3_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(3072))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(1024))

    _bsfp8_mma_row4_nbase(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa0, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_nbase(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa1, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_nbase(acc, 2, 0, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa2, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_nbase(acc, 3, 0, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa3, sfb0, sfb1, sfb2, sfb3)

    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(2048))
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(3072))
    sfb0 = lds32(sfb_p + cutlass.Uint32(128)) >> sh
    sfb1 = lds32(sfb_p + cutlass.Uint32(160)) >> sh
    sfb2 = lds32(sfb_p + cutlass.Uint32(192)) >> sh
    sfb3 = lds32(sfb_p + cutlass.Uint32(224)) >> sh

    _bsfp8_mma_row4_nbase(acc, 0, 4, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa0, sfb0, sfb1, sfb2, sfb3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA1)
    _bsfp8_mma_row4_nbase(acc, 1, 4, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa1, sfb0, sfb1, sfb2, sfb3)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(1024))
    _bsfp8_mma_row4_nbase(acc, 2, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa2, sfb0, sfb1, sfb2, sfb3)
    a2_0, a2_1, a2_2, a2_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(2048))
    _bsfp8_mma_row4_nbase(acc, 3, 4, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa3, sfb0, sfb1, sfb2, sfb3)
    a3_0, a3_1, a3_2, a3_3 = ldmatrix_x4(stage_base + ldA1 + cutlass.Uint32(3072))

    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB1)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB1 + cutlass.Uint32(1024))
    sfb0 = lds32(sfb_p) >> sh
    sfb1 = lds32(sfb_p + cutlass.Uint32(32)) >> sh
    sfb2 = lds32(sfb_p + cutlass.Uint32(64)) >> sh
    sfb3 = lds32(sfb_p + cutlass.Uint32(96)) >> sh

    _bsfp8_mma_row4_nbase(acc, 0, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa0, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_nbase(acc, 1, 0, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa1, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_nbase(acc, 2, 0, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa2, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_nbase(acc, 3, 0, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa3, sfb0, sfb1, sfb2, sfb3)

    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB1 + cutlass.Uint32(2048))
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB1 + cutlass.Uint32(3072))
    sfb0 = lds32(sfb_p + cutlass.Uint32(128)) >> sh
    sfb1 = lds32(sfb_p + cutlass.Uint32(160)) >> sh
    sfb2 = lds32(sfb_p + cutlass.Uint32(192)) >> sh
    sfb3 = lds32(sfb_p + cutlass.Uint32(224)) >> sh

    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty)

    _bsfp8_mma_row4_nbase(acc, 0, 4, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa0, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_nbase(acc, 1, 4, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa1, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_nbase(acc, 2, 4, a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa2, sfb0, sfb1, sfb2, sfb3)
    _bsfp8_mma_row4_nbase(acc, 3, 4, a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1, sfa3, sfb0, sfb1, sfb2, sfb3)


@cute.jit
def _bsfp8_256x128_prod_step(
    tma_a, mA_tma, tma_b, mB_tma,
    sA0, sB0, sA1, sB1, sA2, sB2,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr,
    smem_base: cutlass.Uint32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    tiles_m: cutlass.Int32, tiles_n: cutlass.Int32,
    total_kb: cutlass.Int32, swizzle_log2: cutlass.Int32,
    dp_tiles: cutlass.Int32, gdim: cutlass.Int32,
    stage: cutlass.Int32, empty_par: cutlass.Int32, need_wait: cutlass.Int32,
    lane: cutlass.Int32,
):
    sf_base = smem_base + cutlass.Uint32(73728)
    mbar_f0 = smem_base + cutlass.Uint32(78336)
    mbar_e0 = smem_base + cutlass.Uint32(78360)
    pstate_base = smem_base + cutlass.Uint32(78464)
    p_done = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(32)))
    if p_done == cutlass.Int32(0):
        p_tile_id = cutlass.Int32(lds32(pstate_base))
        p_sk_idx = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(4)))
        p_kb = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(8)))
        p_kb_hi = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(12)))
        p_sub = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(16)))
        p_tm = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(20)))
        p_tn = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(24)))
        p_sf = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(28)))
        p_sk_kb = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(48)))
        p_sk_rem = cutlass.Int32(lds32(pstate_base + cutlass.Uint32(52)))

        if p_kb >= p_kb_hi:
            p_work = p_tile_id
            if p_tile_id < dp_tiles:
                p_kb = cutlass.Int32(0)
                p_kb_hi = total_kb
                p_tile_id = p_tile_id + gdim
            elif p_sk_rem > cutlass.Int32(0):
                p_kb = p_sk_kb
                p_kb_hi = p_kb + p_sk_rem
                if p_kb_hi > total_kb:
                    p_kb_hi = total_kb
                p_work = dp_tiles + p_sk_idx
                p_sk_rem = p_sk_rem - (p_kb_hi - p_kb)
                p_sk_idx = p_sk_idx + cutlass.Int32(1)
                p_sk_kb = cutlass.Int32(0)
            else:
                p_done = cutlass.Int32(1)
            if p_done == cutlass.Int32(0):
                p_tm, p_tn = swizzle_tile_mn(p_work, tiles_m, tiles_n, swizzle_log2)
                p_sub = cutlass.Int32(0)

        if p_done == cutlass.Int32(0):
            mf = mbar_f0 + cutlass.Uint32(stage << cutlass.Int32(3))
            if need_wait != cutlass.Int32(0):
                me = mbar_e0 + cutlass.Uint32(stage << cutlass.Int32(3))
                mbarrier_wait_u32(me, empty_par)
            k_blk = (p_kb << cutlass.Int32(1)) + p_sub
            gA_tile = cute.local_tile(mA_tma, (256, 64), (p_tm, None))
            gB_tile = cute.local_tile(mB_tma, (128, 64), (p_tn, None))

            tx_bytes = cutlass.Uint32(24576)
            sa_bytes = cutlass.Uint32(0)
            p_m0 = p_tm << cutlass.Int32(8)
            p_n0 = p_tn << cutlass.Int32(7)
            if p_sub == cutlass.Int32(0):
                sa_rows = min_i32(cutlass.Int32(256), sx_stride - p_m0)
                sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
                tx_bytes = cutlass.Uint32(24576 + 512) + sa_bytes
            if lane == cutlass.Int32(0):
                mbarrier_arrive_expect_tx_u32(mf, tx_bytes)
            cute.arch.sync_warp()
            if stage == cutlass.Int32(0):
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA0, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB0, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f0_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f0_ptr)
            elif stage == cutlass.Int32(1):
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA1, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB1, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f1_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f1_ptr)
            else:
                tAsA, tAgA = cpasync.tma_partition(tma_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA2, 0, 2), cute.group_modes(gA_tile, 0, 2))
                tBsB, tBgB = cpasync.tma_partition(tma_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB2, 0, 2), cute.group_modes(gB_tile, 0, 2))
                cute.copy(tma_a, tAgA[(None, k_blk)], tAsA, tma_bar_ptr=mbar_f2_ptr)
                cute.copy(tma_b, tBgB[(None, k_blk)], tBsB, tma_bar_ptr=mbar_f2_ptr)
            if p_sub == cutlass.Int32(0):
                if lane == cutlass.Int32(0):
                    sf_s = sf_base + cutlass.Uint32(p_sf * cutlass.Int32(1536))
                    kp_sc = cutlass.Int64(p_kb >> cutlass.Int32(2))
                    gSA_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64((kp_sc * cutlass.Int64(sx_stride) + cutlass.Int64(p_m0)) << cutlass.Int64(2))
                    gSB_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64((kp_sc * cutlass.Int64(sw_stride) + cutlass.Int64(p_n0)) << cutlass.Int64(2))
                    cp_async_bulk_1d(sf_s, gSA_p, sa_bytes, mf)
                    cp_async_bulk_1d(sf_s + cutlass.Uint32(1024), gSB_p, cutlass.Uint32(512), mf)
                p_sub = cutlass.Int32(1)
            else:
                p_sub = cutlass.Int32(0)
                p_kb = p_kb + cutlass.Int32(1)
                p_sf = p_sf + cutlass.Int32(1)
                if p_sf == cutlass.Int32(3):
                    p_sf = cutlass.Int32(0)

        cute.arch.sync_warp()
        if lane == cutlass.Int32(0):
            sts32(pstate_base, cutlass.Uint32(p_tile_id))
            sts32(pstate_base + cutlass.Uint32(4), cutlass.Uint32(p_sk_idx))
            sts32(pstate_base + cutlass.Uint32(8), cutlass.Uint32(p_kb))
            sts32(pstate_base + cutlass.Uint32(12), cutlass.Uint32(p_kb_hi))
            sts32(pstate_base + cutlass.Uint32(16), cutlass.Uint32(p_sub))
            sts32(pstate_base + cutlass.Uint32(20), cutlass.Uint32(p_tm))
            sts32(pstate_base + cutlass.Uint32(24), cutlass.Uint32(p_tn))
            sts32(pstate_base + cutlass.Uint32(28), cutlass.Uint32(p_sf))
            sts32(pstate_base + cutlass.Uint32(32), cutlass.Uint32(p_done))
            sts32(pstate_base + cutlass.Uint32(48), cutlass.Uint32(p_sk_kb))
            sts32(pstate_base + cutlass.Uint32(52), cutlass.Uint32(p_sk_rem))
        cute.arch.sync_warp()


@cute.kernel
def _dense_bsfp8_256x128_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    D_u16: cute.Tensor, partials_f32: cute.Tensor, flags_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, dp_tiles: cutlass.Int32, sk_tiles: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((256, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    smem = cutlass.utils.SmemAllocator()
    sA0 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB0 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA1 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB1 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    sA2 = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB2 = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_sf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((4608,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((6,)), byte_alignment=128)
    s_pstate = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((32,)), byte_alignment=128)

    smem_base = cutlass.Uint32(s_sf.iterator.toint()) - cutlass.Uint32(73728)
    mbar_f0_ptr = s_mbar.iterator
    mbar_f1_ptr = s_mbar.iterator + 1
    mbar_f2_ptr = s_mbar.iterator + 2

    tiles_m = (M + cutlass.Int32(255)) >> cutlass.Int32(8)
    tiles_n = N >> cutlass.Int32(7)
    total_kb = K >> cutlass.Int32(7)

    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbar_f0_i = smem_base + cutlass.Uint32(78336)
        mbar_e0_i = smem_base + cutlass.Uint32(78360)
        pstate_i = smem_base + cutlass.Uint32(78464)
        for i in cutlass.range_constexpr(3):
            mbarrier_init_u32(mbar_f0_i + cutlass.Uint32(i * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_e0_i + cutlass.Uint32(i * 8), cutlass.Int32(256))
        fence_mbarrier_init_release()
        rank = (gdim - cutlass.Int32(1)) - bidx
        sk_iters = sk_tiles * total_kb
        base_iters = sk_iters // gdim
        extra = sk_iters - base_iters * gdim
        iter_start = cutlass.Int32(0)
        iter_end = cutlass.Int32(0)
        if sk_tiles > cutlass.Int32(0):
            if rank < extra:
                iter_start = rank * (base_iters + cutlass.Int32(1))
                iter_end = iter_start + base_iters + cutlass.Int32(1)
            else:
                iter_start = extra * (base_iters + cutlass.Int32(1)) + (rank - extra) * base_iters
                iter_end = iter_start + base_iters
        sk_idx0 = iter_start // total_kb
        sk_kb0 = iter_start - sk_idx0 * total_kb
        sk_rem0 = iter_end - iter_start
        sts32(pstate_i, cutlass.Uint32(bidx))
        sts32(pstate_i + cutlass.Uint32(4), cutlass.Uint32(sk_idx0))
        sts32(pstate_i + cutlass.Uint32(8), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(12), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(16), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(20), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(24), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(28), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(32), cutlass.Uint32(0))
        sts32(pstate_i + cutlass.Uint32(48), cutlass.Uint32(sk_kb0))
        sts32(pstate_i + cutlass.Uint32(52), cutlass.Uint32(sk_rem0))
        sts32(pstate_i + cutlass.Uint32(64), cutlass.Uint32(bidx))
        sts32(pstate_i + cutlass.Uint32(68), cutlass.Uint32(sk_idx0))
        sts32(pstate_i + cutlass.Uint32(72), cutlass.Uint32(sk_kb0))
        sts32(pstate_i + cutlass.Uint32(76), cutlass.Uint32(sk_rem0))
        sts32(pstate_i + cutlass.Uint32(96), cutlass.Uint32(rank))
        sts32(pstate_i + cutlass.Uint32(100), cutlass.Uint32(base_iters))
        sts32(pstate_i + cutlass.Uint32(104), cutlass.Uint32(extra))
        sts32(pstate_i + cutlass.Uint32(108), cutlass.Uint32(iter_end))
    cute.arch.barrier()
    pdl_prologue_gated(pdl, tidx, cutlass.Int32(0))

    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    if warp_id == cutlass.Int32(0):
        s_init = cutlass.Int32(0)
        while s_init < cutlass.Int32(3):
            _bsfp8_256x128_prod_step(
                tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                SA_i32, SB_i32, mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                sx_stride, sw_stride, tiles_m, tiles_n, total_kb, swizzle_log2, dp_tiles, gdim,
                s_init, cutlass.Int32(0), cutlass.Int32(0), lane,
            )
            s_init = s_init + cutlass.Int32(1)

    m_w_0 = (warp_id >> cutlass.Int32(1)) << cutlass.Int32(6)
    n_w_0 = (warp_id & cutlass.Int32(1)) << cutlass.Int32(6)
    grp_0 = lane >> cutlass.Int32(2)

    la_row = m_w_0 + grp_0 + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = n_w_0 + grp_0
    sf_ab_off = cutlass.Uint32((la_row << cutlass.Int32(2)) | ((1024 + (lb_row << cutlass.Int32(2))) << cutlass.Int32(16)))

    a_row0 = m_w_0 + (lane & cutlass.Int32(15))
    a_c0 = (lane >> cutlass.Int32(4)) ^ ((a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldA_0 = (a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4))

    b_row0 = n_w_0 + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3))
    ldB_0 = 16384 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4))
    ldAB_off0 = cutlass.Uint32(ldA_0 | (ldB_0 << cutlass.Int32(16)))

    acc = cute.make_rmem_tensor(cute.make_layout((4, 8, 4), stride=(32, 4, 1)), cutlass.Float32)

    c_state = cutlass.Int32(0)
    keep_going = cutlass.Int32(1)

    while keep_going != cutlass.Int32(0):
        cstate_p = smem_base + cutlass.Uint32(78464 + 64)
        if tidx == cutlass.Int32(0):
            tid_c = cutlass.Int32(lds32(cstate_p))
            sk_i_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(4)))
            sk_k_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(8)))
            sk_r_c = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(12)))
            w_tile = tid_c
            w_mode = cutlass.Int32(0)
            k_rem = cutlass.Int32(0)
            k_end_c = total_kb
            if tid_c < dp_tiles:
                k_rem = total_kb
                tid_c = tid_c + gdim
            elif sk_r_c > cutlass.Int32(0):
                k_lo = sk_k_c
                k_hi = k_lo + sk_r_c
                if k_hi > total_kb:
                    k_hi = total_kb
                k_end_c = k_hi
                k_rem = k_hi - k_lo
                w_tile = dp_tiles + sk_i_c
                sk_r_c = sk_r_c - k_rem
                sk_i_c = sk_i_c + cutlass.Int32(1)
                sk_k_c = cutlass.Int32(0)
                if k_lo > cutlass.Int32(0):
                    w_mode = cutlass.Int32(1)
                elif k_hi < total_kb:
                    w_mode = cutlass.Int32(2)
            sts32(cstate_p, cutlass.Uint32(tid_c))
            sts32(cstate_p + cutlass.Uint32(4), cutlass.Uint32(sk_i_c))
            sts32(cstate_p + cutlass.Uint32(8), cutlass.Uint32(sk_k_c))
            sts32(cstate_p + cutlass.Uint32(12), cutlass.Uint32(sk_r_c))
            sts32(cstate_p + cutlass.Uint32(16), cutlass.Uint32(w_tile))
            sts32(cstate_p + cutlass.Uint32(20), cutlass.Uint32(w_mode))
            sts32(cstate_p + cutlass.Uint32(24), cutlass.Uint32(k_rem))
            sts32(cstate_p + cutlass.Uint32(28), cutlass.Uint32(k_end_c))
        cute.arch.barrier()
        kb_rem = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(24)))
        if kb_rem == cutlass.Int32(0):
            keep_going = cutlass.Int32(0)
        else:
            acc.fill(0.0)
            while kb_rem > cutlass.Int32(0):
                c_kb = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(28))) - kb_rem
                sh = cutlass.Uint32((c_kb & cutlass.Int32(3)) << cutlass.Int32(3))
                c_stage = c_state & cutlass.Int32(3)
                c_sf = (c_state >> cutlass.Int32(2)) & cutlass.Int32(3)
                c_par = c_state >> cutlass.Int32(4)
                sf_s = smem_base + cutlass.Uint32(73728) + cutlass.Uint32(c_sf * cutlass.Int32(1536))

                st_b = smem_base + cutlass.Uint32(c_stage * cutlass.Int32(24576))
                mf = smem_base + cutlass.Uint32(78336) + cutlass.Uint32(c_stage << cutlass.Int32(3))
                me = mf + cutlass.Uint32(24)
                mbarrier_wait_u32(mf, c_par)
                _bsfp8_compute_stage_256x128_bk64(st_b, ldAB_off0, sf_s, sf_ab_off, sh, me, acc)
                if warp_id == cutlass.Int32(0):
                    _bsfp8_256x128_prod_step(
                        tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                        SA_i32, SB_i32, mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                        sx_stride, sw_stride, tiles_m, tiles_n, total_kb, swizzle_log2, dp_tiles, gdim,
                        c_stage, c_par, cutlass.Int32(1), lane,
                    )
                c_stage = c_stage + cutlass.Int32(1)
                if c_stage == cutlass.Int32(3):
                    c_stage = cutlass.Int32(0)
                    c_par = c_par ^ cutlass.Int32(1)

                st_b = smem_base + cutlass.Uint32(c_stage * cutlass.Int32(24576))
                mf = smem_base + cutlass.Uint32(78336) + cutlass.Uint32(c_stage << cutlass.Int32(3))
                me = mf + cutlass.Uint32(24)
                mbarrier_wait_u32(mf, c_par)
                _bsfp8_compute_stage_256x128_bk64(st_b, ldAB_off0, sf_s, sf_ab_off, sh, me, acc)
                if warp_id == cutlass.Int32(0):
                    _bsfp8_256x128_prod_step(
                        tma_a, mA_tma, tma_b, mB_tma, sA0, sB0, sA1, sB1, sA2, sB2,
                        SA_i32, SB_i32, mbar_f0_ptr, mbar_f1_ptr, mbar_f2_ptr, smem_base,
                        sx_stride, sw_stride, tiles_m, tiles_n, total_kb, swizzle_log2, dp_tiles, gdim,
                        c_stage, c_par, cutlass.Int32(1), lane,
                    )
                c_stage = c_stage + cutlass.Int32(1)
                if c_stage == cutlass.Int32(3):
                    c_stage = cutlass.Int32(0)
                    c_par = c_par ^ cutlass.Int32(1)
                c_sf = c_sf + cutlass.Int32(1)
                if c_sf == cutlass.Int32(3):
                    c_sf = cutlass.Int32(0)
                c_state = (c_par << cutlass.Int32(4)) | (c_sf << cutlass.Int32(2)) | c_stage
                kb_rem = kb_rem - cutlass.Int32(1)

            work_tile = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(16)))
            work_mode = cutlass.Int32(lds32(cstate_p + cutlass.Uint32(20)))
            if work_mode == cutlass.Int32(1):
                _bsfp8_sk_store_partials_8w(acc, cutlass.Uint64(partials_f32.iterator.toint()), cutlass.Uint64(flags_i32.iterator.toint()), bidx, tidx)
            else:
                if work_mode == cutlass.Int32(2):
                    sk_ro = smem_base + cutlass.Uint32(78464 + 96)
                    _bsfp8_sk_reduce_peers_8w(
                        acc, cutlass.Uint64(partials_f32.iterator.toint()), cutlass.Uint64(flags_i32.iterator.toint()), gdim,
                        cutlass.Int32(lds32(sk_ro)),
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(12))),
                        (work_tile - dp_tiles + cutlass.Int32(1)) * total_kb,
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(4))),
                        cutlass.Int32(lds32(sk_ro + cutlass.Uint32(8))),
                        tidx,
                    )
                tm, tn = swizzle_tile_mn(work_tile, tiles_m, tiles_n, swizzle_log2)
                m0 = (tm << cutlass.Int32(8)) + ((tidx >> cutlass.Int32(6)) << cutlass.Int32(6))
                n0 = (tn << cutlass.Int32(7)) + (((tidx >> cutlass.Int32(5)) & cutlass.Int32(1)) << cutlass.Int32(6))
                gD_base = cutlass.Uint64(D_u16.iterator.toint())
                grp_e = (tidx & cutlass.Int32(31)) >> cutlass.Int32(2)
                tid_e = tidx & cutlass.Int32(3)
                _bsfp8_epilogue_reg_bf16_mi(acc, 4, 0, gD_base, m0, n0, M, N, grp_e, tid_e)
                _bsfp8_epilogue_reg_bf16_mi(acc, 4, 4, gD_base, m0, n0 + cutlass.Int32(32), M, N, grp_e, tid_e)
            cute.arch.barrier()


@cute.jit
def dense_bsfp8_256x128_sm120(
    A_u8: cute.Tensor, B_u8: cute.Tensor,
    SA_i32: cute.Tensor, SB_i32: cute.Tensor,
    D_u16: cute.Tensor, partials_f32: cute.Tensor, flags_i32: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    sx_stride: cutlass.Int32, sw_stride: cutlass.Int32,
    swizzle_log2: cutlass.Int32, dp_tiles: cutlass.Int32, sk_tiles: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    sA_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((256, 64), stride=(64, 1)))
    sB_layout = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_layout, (256, 64))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), B_u8, sB_layout, (128, 64))
    if pdl != cutlass.Int32(0):
        _dense_bsfp8_256x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, partials_f32, flags_i32,
            M, N, K, sx_stride, sw_stride, swizzle_log2, dp_tiles, sk_tiles, pdl,
        ).launch(
            grid=[grid_x, 1, 1], block=[256, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
    else:
        _dense_bsfp8_256x128_kernel(
            tma_a, mA_tma, tma_b, mB_tma, SA_i32, SB_i32, D_u16, partials_f32, flags_i32,
            M, N, K, sx_stride, sw_stride, swizzle_log2, dp_tiles, sk_tiles, pdl,
        ).launch(
            grid=[grid_x, 1, 1], block=[256, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100,
        )
