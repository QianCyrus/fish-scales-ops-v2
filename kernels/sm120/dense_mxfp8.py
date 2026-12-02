"""SM120 (RTX 5090 / sm_120a) MXFP8 block-scaled dense GEMM kernels (Phase 3).

Provides:
- dense_mxfp8_bf16_sm120: single-launch MXFP8 GEMM -> BF16 [M, N] with optional epilogue
  (bias with +0.0 -> -0.0 rule, erf-GELU, residual)
- dense_mxfp8_quant_sm120: single-launch MXFP8 GEMM -> quantized Activation Contract v1
  (xq [M, N] fp8_e4m3fn, sq [N/128, align(M,4)] int32 M-fastest, padded rows zeroed),
  bit-identical to quantize_1x32_packed(dense_mxfp8_bf16_sm120)
- dense_mxfp8_splitk_sm120: multi-slice K-split MXFP8 GEMM -> FP32 partials [split_k, M, N]
- dense_splitk_reduce_bf16_sm120: deterministic FP32 partial reducer (0..split_k-1) -> epilogue -> BF16
- dense_splitk_reduce_quant_sm120: deterministic FP32 partial reducer (0..split_k-1) -> epilogue ->
  RN_bf16 -> 1x32 packed quantization, bit-identical to quantize_1x32_packed(reduce_bf16)

Architecture:
- CTA tile BM=64, BN=128, BK=64 with 2-stage cp.async.cg pipeline + coalesced SMEM scale staging
- 256 threads (8 warps arranged 2x4 -> 32x32 per warp -> 32 fp32 accumulators/thread)
- 2 CTAs/SM occupancy (min_blocks_per_mp=2 -> 16 warps/SM, <=128 regs/thread, STACK=0, LOCAL=0)
- Single-pass 64x128 FP32 epilogue staging in aliased 32 KiB SMEM (1 copy of erf-GELU)
- Native SM120 mma_m16n8k32_mxf8_f32 with compile-time byte_a/byte_b selectors (0..3)

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from kernels.common.epilogue import (
    add_rn_f32,
    apply_dense_epilogue,
    bf16_round_to_f32,
    bf16_u16_to_f32,
    cp_async16,
    gather_scale_word_16lanes,
    ldg32_nc,
    ldmatrix_x4,
    lds128,
    lds32,
    lds_f32,
    min_i32,
    quantize_8f32_to_fp8x8,
    stg128_u32,
    stg64_f32,
    stg64_u32,
    sts32,
    sts_f32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import (
    f32_to_bf16_u16,
    f32x2_to_bf16x2,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import u32_as_float
from kernels.common.sync import pdl_prologue

_THREADS = 256
# 2 stages * (64*64 A + 128*64 B = 12288 B) = 24576 B + 1024 B scales (sSA at 24576, sSB at 25088) = 25600 B
# Epilogue aliases [0..32767] for single-pass 64x128 FP32 staging -> 32 KiB total (2 CTAs/SM = 64 KiB <= 100 KiB)
_SMEM_BYTES_EPI = 32768
_SMEM_BYTES_SPLITK = 25600


@cute.jit
def _mxfp8_compute_stage(
    stage_base: cutlass.Uint32,
    smem_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sSA_off: cutlass.Uint32,
    sSB_off: cutlass.Uint32,
    acc: cute.Tensor,
    b_lo: int,
    b_hi: int,
):
    sfa0 = lds32(smem_base + sSA_off)
    sfa1 = lds32(smem_base + sSA_off + cutlass.Uint32(64))

    # First k32 half (bytes 0..31 of BK=64)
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
            a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, b_lo, b_lo,
        )
        acc[0, ni0, 0] = r0
        acc[0, ni0, 1] = r1
        acc[0, ni0, 2] = r2
        acc[0, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[0, ni1, 0], acc[0, ni1, 1], acc[0, ni1, 2], acc[0, ni1, 3],
            a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, b_lo, b_lo,
        )
        acc[0, ni1, 0] = r0
        acc[0, ni1, 1] = r1
        acc[0, ni1, 2] = r2
        acc[0, ni1, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, ni0, 0], acc[1, ni0, 1], acc[1, ni0, 2], acc[1, ni0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, b_lo, b_lo,
        )
        acc[1, ni0, 0] = r0
        acc[1, ni0, 1] = r1
        acc[1, ni0, 2] = r2
        acc[1, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, ni1, 0], acc[1, ni1, 1], acc[1, ni1, 2], acc[1, ni1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, b_lo, b_lo,
        )
        acc[1, ni1, 0] = r0
        acc[1, ni1, 1] = r1
        acc[1, ni1, 2] = r2
        acc[1, ni1, 3] = r3

    # Second k32 half (bytes 32..63 of BK=64)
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
            a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, b_hi, b_hi,
        )
        acc[0, ni0, 0] = r0
        acc[0, ni0, 1] = r1
        acc[0, ni0, 2] = r2
        acc[0, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[0, ni1, 0], acc[0, ni1, 1], acc[0, ni1, 2], acc[0, ni1, 3],
            a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, b_hi, b_hi,
        )
        acc[0, ni1, 0] = r0
        acc[0, ni1, 1] = r1
        acc[0, ni1, 2] = r2
        acc[0, ni1, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, ni0, 0], acc[1, ni0, 1], acc[1, ni0, 2], acc[1, ni0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb0, b_hi, b_hi,
        )
        acc[1, ni0, 0] = r0
        acc[1, ni0, 1] = r1
        acc[1, ni0, 2] = r2
        acc[1, ni0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[1, ni1, 0], acc[1, ni1, 1], acc[1, ni1, 2], acc[1, ni1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb1, b_hi, b_hi,
        )
        acc[1, ni1, 0] = r0
        acc[1, ni1, 1] = r1
        acc[1, ni1, 2] = r2
        acc[1, ni1, 3] = r3


@cute.jit
def _mxfp8_mma_mainloop(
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
    m_pad: cutlass.Int32,
    kp_start: cutlass.Int32,
    kp_end: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)   # 0..1 (2 warps along M=64 -> 32 rows/warp)
    warp_n = warp_id & cutlass.Int32(3)    # 0..3 (4 warps along N=128 -> 32 cols/warp)

    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sSA_off = cutlass.Uint32(24576 + (la_row << cutlass.Int32(2)))
    sSB_off = cutlass.Uint32(25088 + (lb_row << cutlass.Int32(2)))

    # Warp-uniform 1-thread-per-scale SMEM staging:
    # warps 0..1 (tidx 0..63) -> sSA[0..63] at 24576..24831
    # warps 2..3 (tidx 64..127) -> idle
    # warps 4..7 (tidx 128..255) -> sSB[0..127] at 25088..25599
    sS_addr = smem_base + cutlass.Uint32(24576) + cutlass.Uint32(tidx << cutlass.Int32(2))
    has_scale = (tidx >> cutlass.Int32(6)) != cutlass.Int32(1)
    gS_p = cutlass.Uint64(0)
    gS_step = cutlass.Uint64(0)
    if tidx < cutlass.Int32(64):
        r_sc = min_i32(m0 + tidx, M - cutlass.Int32(1))
        gS_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp_start) * cutlass.Int64(m_pad) + cutlass.Int64(r_sc)) << cutlass.Int64(2)
        )
        gS_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
    elif tidx >= cutlass.Int32(128):
        r_sc = min_i32(n0 + (tidx - cutlass.Int32(128)), N - cutlass.Int32(1))
        gS_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(r_sc)) << cutlass.Int64(2)
        )
        gS_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

    # A tile: 64x64 = 4096 B (1 cp_async16/thread); B tile: 128x64 = 8192 B (2 cp_async16/thread)
    t_row = tidx >> cutlass.Int32(2)
    t_chunk = tidx & cutlass.Int32(3)
    sw_c = t_chunk ^ ((t_row >> cutlass.Int32(1)) & cutlass.Int32(3))
    sA_off = cutlass.Uint32((t_row << cutlass.Int32(6)) + (sw_c << cutlass.Int32(4)))

    ga_r = m0 + t_row
    ga_valid = cutlass.Int32(0)
    if ga_r < M:
        ga_valid = cutlass.Int32(16)
    ga_c = min_i32(ga_r, M - cutlass.Int32(1))

    gb_r0 = n0 + t_row
    gb_r1 = gb_r0 + cutlass.Int32(64)
    gA_base = cutlass.Uint64(A_u8.iterator.toint())
    gB_base = cutlass.Uint64(B_u8.iterator.toint())
    k0_bytes = cutlass.Int64(kp_start) * cutlass.Int64(128) + cutlass.Int64(t_chunk << cutlass.Int32(4))
    gA_p = gA_base + cutlass.Uint64(cutlass.Int64(ga_c) * cutlass.Int64(K) + k0_bytes)
    gB_p0 = gB_base + cutlass.Uint64(cutlass.Int64(gb_r0) * cutlass.Int64(K) + k0_bytes)
    gB_p1 = gB_base + cutlass.Uint64(cutlass.Int64(gb_r1) * cutlass.Int64(K) + k0_bytes)

    a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
    a_sw = (a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    a_c0 = (lane >> cutlass.Int32(4)) ^ a_sw
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_sw = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ b_sw
    ldB_off0 = cutlass.Uint32(4096 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    step64 = cutlass.Uint64(64)

    if kp_start < kp_end:
        cp_async16(smem_base + sA_off, gA_p, ga_valid)
        cp_async16(smem_base + sA_off + cutlass.Uint32(4096), gB_p0, cutlass.Int32(16))
        cp_async16(smem_base + sA_off + cutlass.Uint32(8192), gB_p1, cutlass.Int32(16))
        cute.arch.cp_async_commit_group()
        gA_p = gA_p + step64
        gB_p0 = gB_p0 + step64
        gB_p1 = gB_p1 + step64
        if has_scale:
            sts32(sS_addr, ldg32_nc(gS_p))
            gS_p = gS_p + gS_step

    kp = kp_start
    while kp < kp_end:
        st1 = smem_base + cutlass.Uint32(12288)
        cp_async16(st1 + sA_off, gA_p, ga_valid)
        cp_async16(st1 + sA_off + cutlass.Uint32(4096), gB_p0, cutlass.Int32(16))
        cp_async16(st1 + sA_off + cutlass.Uint32(8192), gB_p1, cutlass.Int32(16))
        cute.arch.cp_async_commit_group()
        gA_p = gA_p + step64
        gB_p0 = gB_p0 + step64
        gB_p1 = gB_p1 + step64

        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()
        _mxfp8_compute_stage(smem_base, smem_base, ldA_off0, ldB_off0, sSA_off, sSB_off, acc, 0, 1)
        cute.arch.barrier()

        kp_next = kp + cutlass.Int32(1)
        if kp_next < kp_end:
            cp_async16(smem_base + sA_off, gA_p, ga_valid)
            cp_async16(smem_base + sA_off + cutlass.Uint32(4096), gB_p0, cutlass.Int32(16))
            cp_async16(smem_base + sA_off + cutlass.Uint32(8192), gB_p1, cutlass.Int32(16))
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)

        cute.arch.barrier()
        _mxfp8_compute_stage(st1, smem_base, ldA_off0, ldB_off0, sSA_off, sSB_off, acc, 2, 3)

        if kp_next < kp_end:
            cute.arch.barrier()
            if has_scale:
                sts32(sS_addr, ldg32_nc(gS_p))
                gS_p = gS_p + gS_step
        kp = kp_next

    return acc


@cute.jit
def _stage_acc_f32_to_smem(
    acc: cute.Tensor,
    smem_base: cutlass.Uint32,
):
    """Stage full 64x128 FP32 tile into aliased 32 KiB SMEM with 16B XOR swizzle."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)
    group = lane >> cutlass.Int32(2)
    tid = lane & cutlass.Int32(3)
    in_c4_0 = (tid & cutlass.Int32(1)) << cutlass.Int32(1)
    in_c4_1 = in_c4_0 + cutlass.Int32(1)
    c4_tid = tid >> cutlass.Int32(1)

    cute.arch.barrier()
    for mi in cutlass.range_constexpr(2):
        rA = (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
        rB = rA + cutlass.Int32(8)
        for ni in cutlass.range_constexpr(4):
            c4 = (warp_n << cutlass.Int32(3)) + cutlass.Int32(ni * 2) + c4_tid
            c4_sw = c4 ^ group
            baseA = (rA << cutlass.Int32(9)) + (c4_sw << cutlass.Int32(4))
            baseB = (rB << cutlass.Int32(9)) + (c4_sw << cutlass.Int32(4))
            sts_f32(smem_base + cutlass.Uint32(baseA + (in_c4_0 << cutlass.Int32(2))), acc[mi, ni, 0])
            sts_f32(smem_base + cutlass.Uint32(baseA + (in_c4_1 << cutlass.Int32(2))), acc[mi, ni, 1])
            sts_f32(smem_base + cutlass.Uint32(baseB + (in_c4_0 << cutlass.Int32(2))), acc[mi, ni, 2])
            sts_f32(smem_base + cutlass.Uint32(baseB + (in_c4_1 << cutlass.Int32(2))), acc[mi, ni, 3])
    cute.arch.barrier()


@cute.jit
def _drain_bf16(
    smem_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
):
    """Apply epilogue once (1 erf copy, zero dynamic rmem indexing) and store 64x128 BF16."""
    tidx, _, _ = cute.arch.thread_idx()
    gD_base = cutlass.Uint64(D_u16.iterator.toint())
    r_base = tidx >> cutlass.Int32(4)
    q = tidx & cutlass.Int32(15)
    c4_lo = (q << cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
    c4_hi = ((q << cutlass.Int32(1)) + cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
    col0 = n0 + (q << cutlass.Int32(3))

    p = cutlass.Int32(0)
    while p < cutlass.Int32(4):
        r_tile = r_base + (p << cutlass.Int32(4))
        m = m0 + r_tile
        if m < M:
            addr_lo = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(9)) + (c4_lo << cutlass.Int32(4)))
            addr_hi = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(9)) + (c4_hi << cutlass.Int32(4)))
            row_off = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(col0)
            if (has_bias | has_res | act_code) != cutlass.Int32(0):
                i = cutlass.Int32(0)
                while i < cutlass.Int32(8):
                    base_a = addr_lo
                    in_c = i
                    if i >= cutlass.Int32(4):
                        base_a = addr_hi
                        in_c = i - cutlass.Int32(4)
                    elem_addr = base_a + cutlass.Uint32(in_c << cutlass.Int32(2))
                    v = lds_f32(elem_addr)
                    b_val = cutlass.Float32(0.0)
                    if has_bias != cutlass.Int32(0):
                        b_val = bf16_u16_to_f32(bias_u16[col0 + i])
                    r_val = cutlass.Float32(0.0)
                    if has_res != cutlass.Int32(0):
                        r_val = bf16_u16_to_f32(res_u16[row_off + cutlass.Int64(i)])
                    v = apply_dense_epilogue(v, has_bias, b_val, has_res, r_val, act_code)
                    sts_f32(elem_addr, v)
                    i = i + cutlass.Int32(1)
            u0, u1, u2, u3 = lds128(addr_lo)
            u4, u5, u6, u7 = lds128(addr_hi)
            p0 = f32x2_to_bf16x2(u32_as_float(u0), u32_as_float(u1))
            p1 = f32x2_to_bf16x2(u32_as_float(u2), u32_as_float(u3))
            p2 = f32x2_to_bf16x2(u32_as_float(u4), u32_as_float(u5))
            p3 = f32x2_to_bf16x2(u32_as_float(u6), u32_as_float(u7))
            stg128_u32(gD_base + cutlass.Uint64(row_off << cutlass.Int64(1)), p0, p1, p2, p3)
        p = p + cutlass.Int32(1)


@cute.jit
def _drain_quant(
    smem_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
):
    """Apply epilogue + RN_bf16 + Activation Contract v1 1x32 quantization on 64x128 tile."""
    tidx, _, _ = cute.arch.thread_idx()
    gQ_base = cutlass.Uint64(out_q_u8.iterator.toint())
    lane = tidx & cutlass.Int32(31)
    r_base = tidx >> cutlass.Int32(4)
    q = tidx & cutlass.Int32(15)
    c4_lo = (q << cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
    c4_hi = ((q << cutlass.Int32(1)) + cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
    col0 = n0 + (q << cutlass.Int32(3))
    kp_out_base = cutlass.Int64(n0 >> cutlass.Int32(7)) * cutlass.Int64(m_pad)

    p = cutlass.Int32(0)
    while p < cutlass.Int32(4):
        r_tile = r_base + (p << cutlass.Int32(4))
        m = m0 + r_tile
        f0 = cutlass.Float32(0.0)
        f1 = cutlass.Float32(0.0)
        f2 = cutlass.Float32(0.0)
        f3 = cutlass.Float32(0.0)
        f4 = cutlass.Float32(0.0)
        f5 = cutlass.Float32(0.0)
        f6 = cutlass.Float32(0.0)
        f7 = cutlass.Float32(0.0)
        if m < M:
            addr_lo = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(9)) + (c4_lo << cutlass.Int32(4)))
            addr_hi = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(9)) + (c4_hi << cutlass.Int32(4)))
            i = cutlass.Int32(0)
            while i < cutlass.Int32(8):
                base_a = addr_lo
                in_c = i
                if i >= cutlass.Int32(4):
                    base_a = addr_hi
                    in_c = i - cutlass.Int32(4)
                elem_addr = base_a + cutlass.Uint32(in_c << cutlass.Int32(2))
                v = lds_f32(elem_addr)
                b_val = cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    b_val = bf16_u16_to_f32(bias_u16[col0 + i])
                v = apply_dense_epilogue(v, has_bias, b_val, cutlass.Int32(0), cutlass.Float32(0.0), act_code)
                sts_f32(elem_addr, bf16_round_to_f32(v))
                i = i + cutlass.Int32(1)
            u0, u1, u2, u3 = lds128(addr_lo)
            u4, u5, u6, u7 = lds128(addr_hi)
            f0 = u32_as_float(u0)
            f1 = u32_as_float(u1)
            f2 = u32_as_float(u2)
            f3 = u32_as_float(u3)
            f4 = u32_as_float(u4)
            f5 = u32_as_float(u5)
            f6 = u32_as_float(u6)
            f7 = u32_as_float(u7)
        c0, c1, byte_v = quantize_8f32_to_fp8x8(f0, f1, f2, f3, f4, f5, f6, f7)
        if m < M:
            dst_q = gQ_base + cutlass.Uint64(cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(col0))
            stg64_u32(dst_q, c0, c1)
        word = gather_scale_word_16lanes(byte_v)
        if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
            if m < m_pad:
                sf_val = cutlass.Int32(0)
                if m < M:
                    sf_val = cutlass.Int32(word)
                out_sf_i32[kp_out_base + cutlass.Int64(m)] = sf_val
        p = p + cutlass.Int32(1)


# =============================================================================
# 1. dense_mxfp8_bf16_sm120 (single-launch MXFP8 GEMM -> BF16 with epilogue)
# =============================================================================

@cute.kernel
def _dense_mxfp8_bf16_kernel(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_SMEM_BYTES_EPI,)), byte_alignment=16)
    smem_base = cutlass.Uint32(s_buf.iterator.toint())

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    acc = _mxfp8_mma_mainloop(
        A_u8, B_u8, SA_i32, SB_i32, smem_base,
        m0, n0, M, N, K, m_pad,
        cutlass.Int32(0), total_kp,
    )

    _stage_acc_f32_to_smem(acc, smem_base)
    _drain_bf16(smem_base, bias_u16, res_u16, D_u16, m0, n0, M, N, has_bias, has_res, act_code)


@cute.jit
def dense_mxfp8_bf16_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _dense_mxfp8_bf16_kernel(
        A_u8, B_u8, SA_i32, SB_i32, bias_u16, res_u16, D_u16,
        M, N, K, m_pad, has_bias, has_res, act_code, swizzle_log2, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 2. dense_mxfp8_quant_sm120 (single-launch fused quantized Activation Contract v1)
# =============================================================================

@cute.kernel
def _dense_mxfp8_quant_kernel(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_SMEM_BYTES_EPI,)), byte_alignment=16)
    smem_base = cutlass.Uint32(s_buf.iterator.toint())

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    acc = _mxfp8_mma_mainloop(
        A_u8, B_u8, SA_i32, SB_i32, smem_base,
        m0, n0, M, N, K, m_pad,
        cutlass.Int32(0), total_kp,
    )

    _stage_acc_f32_to_smem(acc, smem_base)
    _drain_quant(
        smem_base, bias_u16, out_q_u8, out_sf_i32, m0, n0, M, N, m_pad, has_bias, act_code,
    )


@cute.jit
def dense_mxfp8_quant_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _dense_mxfp8_quant_kernel(
        A_u8, B_u8, SA_i32, SB_i32, bias_u16, out_q_u8, out_sf_i32,
        M, N, K, m_pad, has_bias, act_code, swizzle_log2, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 3. dense_mxfp8_splitk_sm120 (K-split FP32 partials [split_k, M, N])
# =============================================================================

@cute.kernel
def _dense_mxfp8_splitk_kernel(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_f32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_SMEM_BYTES_SPLITK,)), byte_alignment=16)
    smem_base = cutlass.Uint32(s_buf.iterator.toint())

    tiles_m = (M + cutlass.Int32(63)) >> cutlass.Int32(6)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(6)
    n0 = tn << cutlass.Int32(7)

    total_kp = K >> cutlass.Int32(7)
    kp_start = (bidy * total_kp) // split_k
    kp_end = ((bidy + cutlass.Int32(1)) * total_kp) // split_k

    acc = _mxfp8_mma_mainloop(
        A_u8, B_u8, SA_i32, SB_i32, smem_base,
        m0, n0, M, N, K, m_pad,
        kp_start, kp_end,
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
    for mi in cutlass.range_constexpr(2):
        rA = m0 + (warp_m << cutlass.Int32(5)) + cutlass.Int32(mi * 16) + group
        rB = rA + cutlass.Int32(8)
        for ni in cutlass.range_constexpr(4):
            c0 = n0 + (warp_n << cutlass.Int32(5)) + cutlass.Int32(ni * 8) + (tid << cutlass.Int32(1))
            if rA < M:
                idxA = slice_base + cutlass.Int64(rA) * cutlass.Int64(N) + cutlass.Int64(c0)
                stg64_f32(gP_base + cutlass.Uint64(idxA << cutlass.Int64(2)), acc[mi, ni, 0], acc[mi, ni, 1])
            if rB < M:
                idxB = slice_base + cutlass.Int64(rB) * cutlass.Int64(N) + cutlass.Int64(c0)
                stg64_f32(gP_base + cutlass.Uint64(idxB << cutlass.Int64(2)), acc[mi, ni, 2], acc[mi, ni, 3])


@cute.jit
def dense_mxfp8_splitk_sm120(
    A_u8: cute.Tensor,
    B_u8: cute.Tensor,
    SA_i32: cute.Tensor,
    SB_i32: cute.Tensor,
    partials_f32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    swizzle_log2: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _dense_mxfp8_splitk_kernel(
        A_u8, B_u8, SA_i32, SB_i32, partials_f32,
        M, N, K, m_pad, split_k, swizzle_log2, pdl,
    ).launch(
        grid=[grid_x, split_k, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 4. dense_splitk_reduce_bf16_sm120 (deterministic FP32 sum -> epilogue -> BF16)
# =============================================================================

@cute.kernel
def _dense_splitk_reduce_bf16_kernel(
    partials_f32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    mn = cutlass.Int64(M) * cutlass.Int64(N)
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    idx = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    while idx < mn:
        acc = cutlass.Float32(0.0)
        s = cutlass.Int32(0)
        while s < split_k:
            acc = add_rn_f32(acc, partials_f32[cutlass.Int64(s) * mn + idx])
            s = s + cutlass.Int32(1)

        b_val = cutlass.Float32(0.0)
        if has_bias != cutlass.Int32(0):
            col = cutlass.Int32(idx % cutlass.Int64(N))
            b_val = bf16_u16_to_f32(bias_u16[col])

        r_val = cutlass.Float32(0.0)
        if has_res != cutlass.Int32(0):
            r_val = bf16_u16_to_f32(res_u16[idx])

        v = apply_dense_epilogue(acc, has_bias, b_val, has_res, r_val, act_code)
        D_u16[idx] = f32_to_bf16_u16(v)
        idx = idx + stride


@cute.jit
def dense_splitk_reduce_bf16_sm120(
    partials_f32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _dense_splitk_reduce_bf16_kernel(
        partials_f32, bias_u16, res_u16, D_u16,
        M, N, split_k, has_bias, has_res, act_code, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )


# =============================================================================
# 5. dense_splitk_reduce_quant_sm120 (deterministic sum -> epilogue -> RN_bf16 -> 1x32 quant)
# =============================================================================

@cute.kernel
def _dense_splitk_reduce_quant_kernel(
    partials_f32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    lane = tidx & cutlass.Int32(31)
    mn = cutlass.Int64(M) * cutlass.Int64(N)
    total_chunks = cutlass.Int64(m_pad) * cutlass.Int64(N >> cutlass.Int32(3))
    stride = cutlass.Int64(gdim) * cutlass.Int64(_THREADS)
    gQ_base = cutlass.Uint64(out_q_u8.iterator.toint())
    t = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    while t < total_chunks:
        e = t << cutlass.Int64(3)
        m = cutlass.Int32(e // cutlass.Int64(N))
        n = cutlass.Int32(e - cutlass.Int64(m) * cutlass.Int64(N))

        f = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        f.fill(0.0)

        if m < M:
            s = cutlass.Int32(0)
            while s < split_k:
                base = cutlass.Int64(s) * mn + e
                for i in cutlass.range_constexpr(8):
                    f[i] = add_rn_f32(f[i], partials_f32[base + cutlass.Int64(i)])
                s = s + cutlass.Int32(1)
            for i in cutlass.range_constexpr(8):
                b_val = cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    b_val = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(i)])
                v = apply_dense_epilogue(f[i], has_bias, b_val, cutlass.Int32(0), cutlass.Float32(0.0), act_code)
                f[i] = bf16_round_to_f32(v)

        c0, c1, byte_v = quantize_8f32_to_fp8x8(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7])
        if m < M:
            stg64_u32(gQ_base + cutlass.Uint64(e), c0, c1)
        word = gather_scale_word_16lanes(byte_v)
        if (lane & cutlass.Int32(15)) == cutlass.Int32(0):
            kp = cutlass.Int64(n >> cutlass.Int32(7))
            sf_val = cutlass.Int32(0)
            if m < M:
                sf_val = cutlass.Int32(word)
            out_sf_i32[kp * cutlass.Int64(m_pad) + cutlass.Int64(m)] = sf_val
        t = t + stride


@cute.jit
def dense_splitk_reduce_quant_sm120(
    partials_f32: cute.Tensor,
    bias_u16: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_sf_i32: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    m_pad: cutlass.Int32,
    split_k: cutlass.Int32,
    has_bias: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _dense_splitk_reduce_quant_kernel(
        partials_f32, bias_u16, out_q_u8, out_sf_i32,
        M, N, m_pad, split_k, has_bias, act_code, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
    )
