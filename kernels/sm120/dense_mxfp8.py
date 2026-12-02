"""SM120 (RTX 5090 / sm_120a) MXFP8 block-scaled dense GEMM kernels (Phase 3, optimized).

Provides:
- dense_mxfp8_bf16_sm120: single-launch BM=128, BN=128, BK=64 4-stage cp.async MXFP8 GEMM -> BF16 [M, N]
  with optional epilogue (bias with +0.0 -> -0.0 rule, erf-GELU via Blackwell 2-wide f32x2, residual)
- dense_mxfp8_quant_sm120: single-launch BM=128, BN=128, BK=64 4-stage cp.async MXFP8 GEMM -> quantized
  Activation Contract v1 (xq [M, N] fp8_e4m3fn, sq [N/128, align(M,4)] int32 M-fastest, padded rows zeroed),
  bit-identical to quantize_1x32_packed(dense_mxfp8_bf16_sm120)
- dense_mxfp8_splitk_sm120: multi-slice K-split BM=64, BN=128, BK=64 3-stage cp.async MXFP8 GEMM ->
  FP32 partials [split_k, M, N] (2 CTAs/SM occupancy)
- dense_splitk_reduce_bf16_sm120: deterministic FP32 partial reducer (0..split_k-1) -> 2-wide epilogue -> BF16
- dense_splitk_reduce_quant_sm120: deterministic FP32 partial reducer (0..split_k-1) -> 2-wide epilogue ->
  RN_bf16 -> 1x32 packed quantization, bit-identical to quantize_1x32_packed(reduce_bf16)

Architecture:
- Single-launch prefill: BM=128, BN=128, BK=64, 4-stage cp.async.cg ring buffer (64 KiB) + 2 async scale
  slots via cp.async.ca (2 KiB) = 66 KiB total SMEM (1 CTA/SM, preferred_smem_carveout=100)
- 256 threads (8 warps arranged 2x4 -> 64x32 per warp -> 64 fp32 accumulators/thread, 2.67 MMAs/ldmatrix.x4)
- Single cute.arch.barrier() per BK=64 stage, register-cached scales (loaded once per 128-K group),
  and software-overlapped ldmatrix.x4 / MMA scheduling
- Single-pass 128x128 FP32 epilogue aliasing [0..65535] (0 extra SMEM), 128-bit coalesced stores,
  and Blackwell packed f32x2 erf-GELU (0-ULP exact with 0.3.0)
- Split-K: BM=64, BN=128, BK=64, 3-stage cp.async.cg + 2 async scale slots (38 KiB -> 2 CTAs/SM)

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    add_rn_f32,
    apply_dense_epilogue_pair,
    bf16_u16_to_f32,
    cp_async4_ca,
    cp_async16,
    gather_scale_word_16lanes,
    ldmatrix_x4,
    lds64,
    lds128,
    lds32,
    min_i32,
    quantize_8f32_to_fp8x8,
    stg128_u32,
    stg64_f32,
    stg64_u32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import (
    f32_to_bf16_u16,
    f32x2_to_bf16x2,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import u32_as_float, unpack_bf16x2_to_f32_pair
from kernels.common.sync import pdl_prologue

_THREADS = 256

# BM=128, BN=128, BK=64, 4 stages:
# 4 * (128*64 A + 128*64 B = 16384 B) = 65536 B + 2 scale slots * (128 SA + 128 SB) * 4 B = 2048 B -> 67584 B
# Single-pass 128x128 FP32 epilogue aliases [0..65535] (64 KiB) -> 0 extra SMEM (66 KiB <= 99 KiB on sm_120)
_SMEM_BYTES_128 = 67584
_SF_BASE_128 = 65536

# BM=64, BN=128, BK=64, 3 stages (split-K, 2 CTAs/SM):
# 3 * (64*64 A + 128*64 B = 12288 B) = 36864 B + 2 scale slots * 1024 B = 2048 B -> 38912 B (2 CTAs/SM = 76 KiB <= 99 KiB)
_SMEM_BYTES_SPLITK = 38912
_SF_BASE_SPLITK = 36864


@dsl_user_op
def _sts64_f32(smem_addr: cutlass.Uint32, v0: cutlass.Float32, v1: cutlass.Float32, *, loc=None, ip=None):
    """Store 2 float32 (v2.f32) to 8-byte aligned 32-bit shared memory address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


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
# BM=128, BN=128, BK=64 4-Stage Compute & Mainloop (Single-Launch Prefill)
# =============================================================================

@cute.jit
def _mma_row4_128(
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
    byte_sel: int,
):
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 0, 0], acc[mi, 0, 1], acc[mi, 0, 2], acc[mi, 0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, byte_sel, byte_sel,
    )
    acc[mi, 0, 0] = r0
    acc[mi, 0, 1] = r1
    acc[mi, 0, 2] = r2
    acc[mi, 0, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 1, 0], acc[mi, 1, 1], acc[mi, 1, 2], acc[mi, 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, byte_sel, byte_sel,
    )
    acc[mi, 1, 0] = r0
    acc[mi, 1, 1] = r1
    acc[mi, 1, 2] = r2
    acc[mi, 1, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 2, 0], acc[mi, 2, 1], acc[mi, 2, 2], acc[mi, 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, byte_sel, byte_sel,
    )
    acc[mi, 2, 0] = r0
    acc[mi, 2, 1] = r1
    acc[mi, 2, 2] = r2
    acc[mi, 2, 3] = r3

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[mi, 3, 0], acc[mi, 3, 1], acc[mi, 3, 2], acc[mi, 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, byte_sel, byte_sel,
    )
    acc[mi, 3, 0] = r0
    acc[mi, 3, 1] = r1
    acc[mi, 3, 2] = r2
    acc[mi, 3, 3] = r3


@cute.jit
def _mxfp8_compute_stage_128x128(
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
    acc: cute.Tensor,
    b_lo: int,
    b_hi: int,
):
    """Compute one BK=64 stage (32 MMAs/warp) with overlapped ldmatrix.x4 double-buffering."""
    ldA_off1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB_off1 = ldB_off0 ^ cutlass.Uint32(32)

    # k32 = 0 (bytes 0..31): preload a0, a1 and all 4 B tiles (8 B regs -> 4x reuse across mi=0..3)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(1024))

    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_lo)
    # Reuse a0 registers for mi=2 while mi=1 MMAs execute
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(4096))

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_lo)
    # Reuse a1 registers for mi=3 while mi=2 MMAs execute
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(5120))

    _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_lo)
    # Prefetch next k32's mi=0 A fragment into dead a0 registers while mi=3 MMAs execute
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off1)

    # Split mi=3 so dead B[0..1] reloads next k32's B[0..1] in parallel with mi=3, ni=2..3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[3, 0, 0], acc[3, 0, 1], acc[3, 0, 2], acc[3, 0, 3],
        a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa3, sfb0, b_lo, b_lo,
    )
    acc[3, 0, 0] = r0
    acc[3, 0, 1] = r1
    acc[3, 0, 2] = r2
    acc[3, 0, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[3, 1, 0], acc[3, 1, 1], acc[3, 1, 2], acc[3, 1, 3],
        a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa3, sfb1, b_lo, b_lo,
    )
    acc[3, 1, 0] = r0
    acc[3, 1, 1] = r1
    acc[3, 1, 2] = r2
    acc[3, 1, 3] = r3
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off1)

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[3, 2, 0], acc[3, 2, 1], acc[3, 2, 2], acc[3, 2, 3],
        a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa3, sfb2, b_lo, b_lo,
    )
    acc[3, 2, 0] = r0
    acc[3, 2, 1] = r1
    acc[3, 2, 2] = r2
    acc[3, 2, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[3, 3, 0], acc[3, 3, 1], acc[3, 3, 2], acc[3, 3, 3],
        a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa3, sfb3, b_lo, b_lo,
    )
    acc[3, 3, 0] = r0
    acc[3, 3, 1] = r1
    acc[3, 3, 2] = r2
    acc[3, 3, 3] = r3

    # k32 = 1 (bytes 32..63): a0 and b0..b1 are already in flight!
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off1 + cutlass.Uint32(1024))
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off1 + cutlass.Uint32(1024))

    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_hi)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off1 + cutlass.Uint32(4096))

    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_hi)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off1 + cutlass.Uint32(5120))

    _mma_row4_128(acc, 2, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa2, sfb0, sfb1, sfb2, sfb3, b_hi)

    _mma_row4_128(acc, 3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa3, sfb0, sfb1, sfb2, sfb3, b_hi)


@cute.jit
def _mxfp8_mma_mainloop_128x128(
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
    total_kp: cutlass.Int32,
):
    """BM=128, BN=128, BK=64 4-stage cp.async.cg + async cp.async.ca scale pipeline (1 barrier/stage)."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)   # 0..1 (2 warps along M=128 -> 4 m16 tiles = 64 rows/warp)
    warp_n = warp_id & cutlass.Int32(3)    # 0..3 (4 warps along N=128 -> 4 n8 tiles = 32 cols/warp)

    acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    # Interleaved half-tile row mapping so all 8 warps own both [0..63] (mi=0,1) and [64..127] (mi=2,3)
    la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sSA_rel = cutlass.Uint32(_SF_BASE_128 + (la_row << cutlass.Int32(2)))
    sSB_rel = cutlass.Uint32(_SF_BASE_128 + 512 + (lb_row << cutlass.Int32(2)))

    # 100% warp-uniform async scale staging:
    # warps 0..3 (tidx 0..127) -> sSA[0..127] at _SF_BASE_128 + slot + 0..508
    # warps 4..7 (tidx 128..255) -> sSB[0..127] at _SF_BASE_128 + slot + 512..1020
    sS_rel = cutlass.Uint32(_SF_BASE_128 + (tidx << cutlass.Int32(2)))
    gS_p = cutlass.Uint64(0)
    gS_step = cutlass.Uint64(0)
    if tidx < cutlass.Int32(128):
        r_sc = min_i32(m0 + tidx, M - cutlass.Int32(1))
        gS_p = cutlass.Uint64(SA_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(r_sc) << cutlass.Int64(2))
        gS_step = cutlass.Uint64(cutlass.Int64(m_pad) << cutlass.Int64(2))
    else:
        r_sc = min_i32(n0 + (tidx - cutlass.Int32(128)), N - cutlass.Int32(1))
        gS_p = cutlass.Uint64(SB_i32.iterator.toint()) + cutlass.Uint64(cutlass.Int64(r_sc) << cutlass.Int64(2))
        gS_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

    # A tile: 128x64 = 8192 B (2 cp_async16/thread); B tile: 128x64 = 8192 B (2 cp_async16/thread)
    t_row = tidx >> cutlass.Int32(2)
    t_chunk = tidx & cutlass.Int32(3)
    sw_c = t_chunk ^ ((t_row >> cutlass.Int32(1)) & cutlass.Int32(3))
    sA_off = cutlass.Uint32((t_row << cutlass.Int32(6)) + (sw_c << cutlass.Int32(4)))

    ga_r0 = m0 + t_row
    ga_r1 = ga_r0 + cutlass.Int32(64)
    ga_valid0 = cutlass.Int32(0)
    if ga_r0 < M:
        ga_valid0 = cutlass.Int32(16)
    ga_valid1 = cutlass.Int32(0)
    if ga_r1 < M:
        ga_valid1 = cutlass.Int32(16)
    ga_c0 = min_i32(ga_r0, M - cutlass.Int32(1))
    ga_c1 = min_i32(ga_r1, M - cutlass.Int32(1))

    gb_r0 = n0 + t_row
    gb_r1 = gb_r0 + cutlass.Int32(64)
    gA_base = cutlass.Uint64(A_u8.iterator.toint())
    gB_base = cutlass.Uint64(B_u8.iterator.toint())
    c_bytes = cutlass.Int64(t_chunk << cutlass.Int32(4))
    gA_p0 = gA_base + cutlass.Uint64(cutlass.Int64(ga_c0) * cutlass.Int64(K) + c_bytes)
    gA_p1 = gA_base + cutlass.Uint64(cutlass.Int64(ga_c1) * cutlass.Int64(K) + c_bytes)
    gB_p0 = gB_base + cutlass.Uint64(cutlass.Int64(gb_r0) * cutlass.Int64(K) + c_bytes)
    gB_p1 = gB_base + cutlass.Uint64(cutlass.Int64(gb_r1) * cutlass.Int64(K) + c_bytes)

    a_row0 = (warp_m << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
    a_sw = (a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    a_c0 = (lane >> cutlass.Int32(4)) ^ a_sw
    ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

    b_row0 = (warp_n << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_sw = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
    b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ b_sw
    ldB_off0 = cutlass.Uint32(8192 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

    step64 = cutlass.Uint64(64)
    src16 = cutlass.Int32(16)
    src4 = cutlass.Int32(4)

    # Prologue: preload up to 3 stages into ring slots 0, 1, 2 (and scales for kp=0 -> slot 0, kp=1 -> slot 1)
    if total_kp >= cutlass.Int32(1):
        # Stage 0 (ab[0] + sf[0])
        cp_async16(smem_base + sA_off, gA_p0, ga_valid0)
        cp_async16(smem_base + sA_off + cutlass.Uint32(4096), gA_p1, ga_valid1)
        cp_async16(smem_base + sA_off + cutlass.Uint32(8192), gB_p0, src16)
        cp_async16(smem_base + sA_off + cutlass.Uint32(12288), gB_p1, src16)
        cp_async4_ca(smem_base + sS_rel, gS_p, src4)
        cute.arch.cp_async_commit_group()
        gA_p0 = gA_p0 + step64
        gA_p1 = gA_p1 + step64
        gB_p0 = gB_p0 + step64
        gB_p1 = gB_p1 + step64
        gS_p = gS_p + gS_step

        # Stage 1 (ab[1])
        st1 = smem_base + cutlass.Uint32(16384)
        cp_async16(st1 + sA_off, gA_p0, ga_valid0)
        cp_async16(st1 + sA_off + cutlass.Uint32(4096), gA_p1, ga_valid1)
        cp_async16(st1 + sA_off + cutlass.Uint32(8192), gB_p0, src16)
        cp_async16(st1 + sA_off + cutlass.Uint32(12288), gB_p1, src16)
        cute.arch.cp_async_commit_group()
        gA_p0 = gA_p0 + step64
        gA_p1 = gA_p1 + step64
        gB_p0 = gB_p0 + step64
        gB_p1 = gB_p1 + step64

    if total_kp >= cutlass.Int32(2):
        # Stage 2 (ab[2] + sf[1])
        st2 = smem_base + cutlass.Uint32(32768)
        cp_async16(st2 + sA_off, gA_p0, ga_valid0)
        cp_async16(st2 + sA_off + cutlass.Uint32(4096), gA_p1, ga_valid1)
        cp_async16(st2 + sA_off + cutlass.Uint32(8192), gB_p0, src16)
        cp_async16(st2 + sA_off + cutlass.Uint32(12288), gB_p1, src16)
        cp_async4_ca(smem_base + sS_rel + cutlass.Uint32(1024), gS_p, src4)
        cute.arch.cp_async_commit_group()
        gA_p0 = gA_p0 + step64
        gA_p1 = gA_p1 + step64
        gB_p0 = gB_p0 + step64
        gB_p1 = gB_p1 + step64
        gS_p = gS_p + gS_step

    pair_ab_off = cutlass.Uint32(0)   # toggles 0 <-> 32768
    pair_sf_off = cutlass.Uint32(0)   # toggles 0 <-> 1024

    kp = cutlass.Int32(0)
    while kp < total_kp:
        rem_kp = total_kp - kp
        ab_even = smem_base + pair_ab_off
        ab_odd = ab_even + cutlass.Uint32(16384)
        ab_pf_odd = smem_base + (pair_ab_off ^ cutlass.Uint32(32768)) + cutlass.Uint32(16384)

        # --- Even BK=64 half (k_stage = 2*kp): wait, load scales into regs, prefetch k_stage+3, compute ---
        if rem_kp >= cutlass.Int32(2):
            cute.arch.cp_async_wait_group(2)
        else:
            cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()

        sf_a_base = smem_base + sSA_rel + pair_sf_off
        sf_b_base = smem_base + sSB_rel + pair_sf_off
        sfa0 = lds32(sf_a_base)
        sfa1 = lds32(sf_a_base + cutlass.Uint32(64))
        sfa2 = lds32(sf_a_base + cutlass.Uint32(256))
        sfa3 = lds32(sf_a_base + cutlass.Uint32(320))
        sfb0 = lds32(sf_b_base)
        sfb1 = lds32(sf_b_base + cutlass.Uint32(32))
        sfb2 = lds32(sf_b_base + cutlass.Uint32(64))
        sfb3 = lds32(sf_b_base + cutlass.Uint32(96))

        if rem_kp >= cutlass.Int32(2):
            cp_async16(ab_pf_odd + sA_off, gA_p0, ga_valid0)
            cp_async16(ab_pf_odd + sA_off + cutlass.Uint32(4096), gA_p1, ga_valid1)
            cp_async16(ab_pf_odd + sA_off + cutlass.Uint32(8192), gB_p0, src16)
            cp_async16(ab_pf_odd + sA_off + cutlass.Uint32(12288), gB_p1, src16)
            cute.arch.cp_async_commit_group()
            gA_p0 = gA_p0 + step64
            gA_p1 = gA_p1 + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

        _mxfp8_compute_stage_128x128(
            ab_even, ldA_off0, ldB_off0,
            sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
            acc, 0, 1,
        )

        # --- Odd BK=64 half (k_stage = 2*kp+1): wait, prefetch k_stage+3 (ab_even + sf_cur), compute ---
        if rem_kp >= cutlass.Int32(2):
            cute.arch.cp_async_wait_group(2)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        if rem_kp >= cutlass.Int32(3):
            cp_async16(ab_even + sA_off, gA_p0, ga_valid0)
            cp_async16(ab_even + sA_off + cutlass.Uint32(4096), gA_p1, ga_valid1)
            cp_async16(ab_even + sA_off + cutlass.Uint32(8192), gB_p0, src16)
            cp_async16(ab_even + sA_off + cutlass.Uint32(12288), gB_p1, src16)
            cp_async4_ca(smem_base + sS_rel + pair_sf_off, gS_p, src4)
            cute.arch.cp_async_commit_group()
            gA_p0 = gA_p0 + step64
            gA_p1 = gA_p1 + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64
            gS_p = gS_p + gS_step

        _mxfp8_compute_stage_128x128(
            ab_odd, ldA_off0, ldB_off0,
            sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
            acc, 2, 3,
        )

        pair_ab_off = pair_ab_off ^ cutlass.Uint32(32768)
        pair_sf_off = pair_sf_off ^ cutlass.Uint32(1024)
        kp = kp + cutlass.Int32(1)

    return acc


# =============================================================================
# Single-Pass 128x128 Epilogue (Aliased 64 KiB SMEM, 0 Extra SMEM, 0-ULP Exact)
# =============================================================================

@cute.jit
def _stage_acc_f32_to_smem_128x128(
    acc: cute.Tensor,
    smem_base: cutlass.Uint32,
):
    """Stage full 128x128 FP32 tile into aliased 64 KiB SMEM with 16B XOR swizzle."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)
    warp_n = warp_id & cutlass.Int32(3)
    group = lane >> cutlass.Int32(2)
    tid = lane & cutlass.Int32(3)
    in_c4_0 = (tid & cutlass.Int32(1)) << cutlass.Int32(1)
    c4_tid = tid >> cutlass.Int32(1)

    cute.arch.barrier()
    for mi in cutlass.range_constexpr(4):
        m_off = (mi // 2) * 64 + (mi % 2) * 16
        rA = (warp_m << cutlass.Int32(5)) + cutlass.Int32(m_off) + group
        rB = rA + cutlass.Int32(8)
        for ni in cutlass.range_constexpr(4):
            c4 = (warp_n << cutlass.Int32(3)) + cutlass.Int32(ni * 2) + c4_tid
            c4_sw = c4 ^ group
            baseA = (rA << cutlass.Int32(9)) + (c4_sw << cutlass.Int32(4)) + (in_c4_0 << cutlass.Int32(2))
            baseB = (rB << cutlass.Int32(9)) + (c4_sw << cutlass.Int32(4)) + (in_c4_0 << cutlass.Int32(2))
            _sts64_f32(smem_base + cutlass.Uint32(baseA), acc[mi, ni, 0], acc[mi, ni, 1])
            _sts64_f32(smem_base + cutlass.Uint32(baseB), acc[mi, ni, 2], acc[mi, ni, 3])
    cute.arch.barrier()


@cute.jit
def _drain_bf16_128x128(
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
    """Apply 2-wide Blackwell epilogue (1 erf_f32x2 copy, zero local spills) and store 128x128 BF16."""
    tidx, _, _ = cute.arch.thread_idx()
    gD_base = cutlass.Uint64(D_u16.iterator.toint())
    r_base = tidx >> cutlass.Int32(4)
    q = tidx & cutlass.Int32(15)
    c4_lo = (q << cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
    c4_hi = ((q << cutlass.Int32(1)) + cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
    col0 = n0 + (q << cutlass.Int32(3))
    has_epi = has_bias | has_res | act_code

    p_end = cutlass.Int32(8)
    rem_rows = M - m0
    if rem_rows < cutlass.Int32(128):
        p_end = (rem_rows + cutlass.Int32(15)) >> cutlass.Int32(4)

    p = cutlass.Int32(0)
    while p < p_end:
        r_tile = r_base + (p << cutlass.Int32(4))
        m = m0 + r_tile
        if m < M:
            addr_lo = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(9)) + (c4_lo << cutlass.Int32(4)))
            addr_hi = smem_base + cutlass.Uint32((r_tile << cutlass.Int32(9)) + (c4_hi << cutlass.Int32(4)))
            row_off = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(col0)
            if has_epi != cutlass.Int32(0):
                j = cutlass.Int32(0)
                while j < cutlass.Int32(4):
                    pair_addr = addr_lo + cutlass.Uint32(j << cutlass.Int32(3))
                    if j >= cutlass.Int32(2):
                        pair_addr = addr_hi + cutlass.Uint32((j - cutlass.Int32(2)) << cutlass.Int32(3))
                    u_a, u_b = lds64(pair_addr)
                    b0 = cutlass.Float32(0.0)
                    b1 = cutlass.Float32(0.0)
                    if has_bias != cutlass.Int32(0):
                        c_off = col0 + (j << cutlass.Int32(1))
                        b0 = bf16_u16_to_f32(bias_u16[c_off])
                        b1 = bf16_u16_to_f32(bias_u16[c_off + cutlass.Int32(1)])
                    r0 = cutlass.Float32(0.0)
                    r1 = cutlass.Float32(0.0)
                    if has_res != cutlass.Int32(0):
                        r_idx = row_off + cutlass.Int64(j << cutlass.Int32(1))
                        r0 = bf16_u16_to_f32(res_u16[r_idx])
                        r1 = bf16_u16_to_f32(res_u16[r_idx + cutlass.Int64(1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        u32_as_float(u_a), u32_as_float(u_b),
                        has_bias, b0, b1,
                        has_res, r0, r1,
                        act_code,
                    )
                    _sts64_f32(pair_addr, v0, v1)
                    j = j + cutlass.Int32(1)
            u0, u1, u2, u3 = lds128(addr_lo)
            u4, u5, u6, u7 = lds128(addr_hi)
            p0 = f32x2_to_bf16x2(u32_as_float(u0), u32_as_float(u1))
            p1 = f32x2_to_bf16x2(u32_as_float(u2), u32_as_float(u3))
            p2 = f32x2_to_bf16x2(u32_as_float(u4), u32_as_float(u5))
            p3 = f32x2_to_bf16x2(u32_as_float(u6), u32_as_float(u7))
            stg128_u32(gD_base + cutlass.Uint64(row_off << cutlass.Int64(1)), p0, p1, p2, p3)
        p = p + cutlass.Int32(1)


@cute.jit
def _drain_quant_128x128(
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
    """Apply epilogue + RN_bf16 + Activation Contract v1 1x32 quantization on 128x128 tile."""
    tidx, _, _ = cute.arch.thread_idx()
    gQ_base = cutlass.Uint64(out_q_u8.iterator.toint())
    lane = tidx & cutlass.Int32(31)
    r_base = tidx >> cutlass.Int32(4)
    q = tidx & cutlass.Int32(15)
    c4_lo = (q << cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
    c4_hi = ((q << cutlass.Int32(1)) + cutlass.Int32(1)) ^ (r_base & cutlass.Int32(7))
    col0 = n0 + (q << cutlass.Int32(3))
    kp_out_base = cutlass.Int64(n0 >> cutlass.Int32(7)) * cutlass.Int64(m_pad)
    has_epi = has_bias | act_code

    p_end = cutlass.Int32(8)
    rem_pad = m_pad - m0
    if rem_pad < cutlass.Int32(128):
        p_end = (rem_pad + cutlass.Int32(15)) >> cutlass.Int32(4)

    p = cutlass.Int32(0)
    while p < p_end:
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
            if has_epi != cutlass.Int32(0):
                j = cutlass.Int32(0)
                while j < cutlass.Int32(4):
                    pair_addr = addr_lo + cutlass.Uint32(j << cutlass.Int32(3))
                    if j >= cutlass.Int32(2):
                        pair_addr = addr_hi + cutlass.Uint32((j - cutlass.Int32(2)) << cutlass.Int32(3))
                    u_a, u_b = lds64(pair_addr)
                    b0 = cutlass.Float32(0.0)
                    b1 = cutlass.Float32(0.0)
                    if has_bias != cutlass.Int32(0):
                        c_off = col0 + (j << cutlass.Int32(1))
                        b0 = bf16_u16_to_f32(bias_u16[c_off])
                        b1 = bf16_u16_to_f32(bias_u16[c_off + cutlass.Int32(1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        u32_as_float(u_a), u32_as_float(u_b),
                        has_bias, b0, b1,
                        cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                        act_code,
                    )
                    r0, r1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(v0, v1))
                    _sts64_f32(pair_addr, r0, r1)
                    j = j + cutlass.Int32(1)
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
            else:
                # Zero SMEM round-trip fast path: direct lds128 -> packed RN_bf16 -> quantize
                u0, u1, u2, u3 = lds128(addr_lo)
                u4, u5, u6, u7 = lds128(addr_hi)
                f0, f1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(u32_as_float(u0), u32_as_float(u1)))
                f2, f3 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(u32_as_float(u2), u32_as_float(u3)))
                f4, f5 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(u32_as_float(u4), u32_as_float(u5)))
                f6, f7 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(u32_as_float(u6), u32_as_float(u7)))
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
# BM=64, BN=128, BK=64 3-Stage Compute & Mainloop (Split-K, 2 CTAs/SM)
# =============================================================================

@cute.jit
def _mxfp8_compute_stage_64x128(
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
    b_lo: int,
    b_hi: int,
):
    ldA_off1 = ldA_off0 ^ cutlass.Uint32(32)
    ldB_off1 = ldB_off0 ^ cutlass.Uint32(32)

    # First k32 half (bytes 0..31)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(1024))

    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_lo)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off1)
    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_lo)

    # Second k32 half (bytes 32..63)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off1 + cutlass.Uint32(1024))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off1)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(stage_base + ldB_off1 + cutlass.Uint32(1024))

    _mma_row4_128(acc, 0, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa0, sfb0, sfb1, sfb2, sfb3, b_hi)
    _mma_row4_128(acc, 1, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                  sfa1, sfb0, sfb1, sfb2, sfb3, b_hi)


@cute.jit
def _mxfp8_mma_mainloop_64x128_3stage(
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
    """BM=64, BN=128, BK=64 3-stage cp.async.cg + async cp.async.ca scales (1 barrier/stage, 2 CTAs/SM)."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_id = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    warp_m = warp_id >> cutlass.Int32(2)   # 0..1 (32 rows/warp)
    warp_n = warp_id & cutlass.Int32(3)    # 0..3 (32 cols/warp)

    acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4)), cutlass.Float32)
    acc.fill(0.0)

    group = lane >> cutlass.Int32(2)
    la_row = (warp_m << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    lb_row = (warp_n << cutlass.Int32(5)) + group
    sSA_rel = cutlass.Uint32(_SF_BASE_SPLITK + (la_row << cutlass.Int32(2)))
    sSB_rel = cutlass.Uint32(_SF_BASE_SPLITK + 512 + (lb_row << cutlass.Int32(2)))

    # Warp-uniform async scale staging:
    # warps 0..1 (tidx 0..63) -> sSA[0..63]; warps 2..3 idle; warps 4..7 (tidx 128..255) -> sSB[0..127]
    sS_rel = cutlass.Uint32(_SF_BASE_SPLITK + (tidx << cutlass.Int32(2)))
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

    # A tile: 64x64 = 4096 B; B tile: 128x64 = 8192 B -> 12288 B/stage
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
    src16 = cutlass.Int32(16)
    src4 = cutlass.Int32(4)

    # Prologue: issue stage 0 (ab[0] + sf[0]) and stage 1 (ab[1])
    if kp_start < kp_end:
        cp_async16(smem_base + sA_off, gA_p, ga_valid)
        cp_async16(smem_base + sA_off + cutlass.Uint32(4096), gB_p0, src16)
        cp_async16(smem_base + sA_off + cutlass.Uint32(8192), gB_p1, src16)
        if has_scale:
            cp_async4_ca(smem_base + sS_rel, gS_p, src4)
            gS_p = gS_p + gS_step
        cute.arch.cp_async_commit_group()
        gA_p = gA_p + step64
        gB_p0 = gB_p0 + step64
        gB_p1 = gB_p1 + step64

        st1 = smem_base + cutlass.Uint32(12288)
        cp_async16(st1 + sA_off, gA_p, ga_valid)
        cp_async16(st1 + sA_off + cutlass.Uint32(4096), gB_p0, src16)
        cp_async16(st1 + sA_off + cutlass.Uint32(8192), gB_p1, src16)
        cute.arch.cp_async_commit_group()
        gA_p = gA_p + step64
        gB_p0 = gB_p0 + step64
        gB_p1 = gB_p1 + step64

    # 3-stage ring pointer rotation (zero modulo/compare!)
    ab_e = smem_base
    ab_o = smem_base + cutlass.Uint32(12288)
    ab_f = smem_base + cutlass.Uint32(24576)
    sf_cur = cutlass.Uint32(0)

    kp = kp_start
    while kp < kp_end:
        rem_kp = kp_end - kp
        sf_nxt = sf_cur ^ cutlass.Uint32(1024)

        # Even half: wait_group(1) (odd half is always in flight), barrier, load scales, prefetch next kp even + sf_nxt
        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()

        sf_a_base = smem_base + sSA_rel + sf_cur
        sf_b_base = smem_base + sSB_rel + sf_cur
        sfa0 = lds32(sf_a_base)
        sfa1 = lds32(sf_a_base + cutlass.Uint32(64))
        sfb0 = lds32(sf_b_base)
        sfb1 = lds32(sf_b_base + cutlass.Uint32(32))
        sfb2 = lds32(sf_b_base + cutlass.Uint32(64))
        sfb3 = lds32(sf_b_base + cutlass.Uint32(96))

        if rem_kp >= cutlass.Int32(2):
            cp_async16(ab_f + sA_off, gA_p, ga_valid)
            cp_async16(ab_f + sA_off + cutlass.Uint32(4096), gB_p0, src16)
            cp_async16(ab_f + sA_off + cutlass.Uint32(8192), gB_p1, src16)
            if has_scale:
                cp_async4_ca(smem_base + sS_rel + sf_nxt, gS_p, src4)
                gS_p = gS_p + gS_step
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

        _mxfp8_compute_stage_64x128(
            ab_e, ldA_off0, ldB_off0,
            sfa0, sfa1, sfb0, sfb1, sfb2, sfb3,
            acc, 0, 1,
        )

        # Odd half: wait, barrier (ab_e is now completely free), prefetch next kp odd into ab_e, compute ab_o
        if rem_kp >= cutlass.Int32(2):
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        if rem_kp >= cutlass.Int32(2):
            cp_async16(ab_e + sA_off, gA_p, ga_valid)
            cp_async16(ab_e + sA_off + cutlass.Uint32(4096), gB_p0, src16)
            cp_async16(ab_e + sA_off + cutlass.Uint32(8192), gB_p1, src16)
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

        _mxfp8_compute_stage_64x128(
            ab_o, ldA_off0, ldB_off0,
            sfa0, sfa1, sfb0, sfb1, sfb2, sfb3,
            acc, 2, 3,
        )

        # Rotate 3-stage ring by +2 mod 3: (ab_e, ab_o, ab_f) <- (ab_f, ab_e, ab_o)
        tmp_ab = ab_e
        ab_e = ab_f
        ab_f = ab_o
        ab_o = tmp_ab
        sf_cur = sf_nxt
        kp = kp + cutlass.Int32(1)

    return acc


# =============================================================================
# 1. dense_mxfp8_bf16_sm120 (single-launch BM=128, BN=128 MXFP8 GEMM -> BF16)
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
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_SMEM_BYTES_128,)), byte_alignment=16)
    smem_base = cutlass.Uint32(s_buf.iterator.toint())

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    acc = _mxfp8_mma_mainloop_128x128(
        A_u8, B_u8, SA_i32, SB_i32, smem_base,
        m0, n0, M, N, K, m_pad, total_kp,
    )

    _stage_acc_f32_to_smem_128x128(acc, smem_base)
    _drain_bf16_128x128(smem_base, bias_u16, res_u16, D_u16, m0, n0, M, N, has_bias, has_res, act_code)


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
        min_blocks_per_mp=1,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 2. dense_mxfp8_quant_sm120 (single-launch BM=128, BN=128 fused quantized v1)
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
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_SMEM_BYTES_128,)), byte_alignment=16)
    smem_base = cutlass.Uint32(s_buf.iterator.toint())

    tiles_m = (M + cutlass.Int32(127)) >> cutlass.Int32(7)
    tiles_n = N >> cutlass.Int32(7)
    tm, tn = swizzle_tile_mn(bidx, tiles_m, tiles_n, swizzle_log2)
    m0 = tm << cutlass.Int32(7)
    n0 = tn << cutlass.Int32(7)
    total_kp = K >> cutlass.Int32(7)

    acc = _mxfp8_mma_mainloop_128x128(
        A_u8, B_u8, SA_i32, SB_i32, smem_base,
        m0, n0, M, N, K, m_pad, total_kp,
    )

    _stage_acc_f32_to_smem_128x128(acc, smem_base)
    _drain_quant_128x128(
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
        min_blocks_per_mp=1,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 3. dense_mxfp8_splitk_sm120 (BM=64, BN=128 3-stage K-split FP32 partials)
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

    acc = _mxfp8_mma_mainloop_64x128_3stage(
        A_u8, B_u8, SA_i32, SB_i32, smem_base,
        m0, n0, M, N, K, m_pad,
        kp_start, kp_end,
    )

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
# 4. dense_splitk_reduce_bf16_sm120 (deterministic FP32 sum -> 2-wide epi -> BF16)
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
    gD_base = cutlass.Uint64(D_u16.iterator.toint())
    has_epi = has_bias | has_res | act_code
    t = cutlass.Int64(bidx) * cutlass.Int64(_THREADS) + cutlass.Int64(tidx)

    if (N & cutlass.Int32(1)) == cutlass.Int32(0):
        mn_pairs = mn >> cutlass.Int64(1)
        while t < mn_pairs:
            idx = t << cutlass.Int64(1)
            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            s = cutlass.Int32(0)
            while s < split_k:
                p_off = cutlass.Int64(s) * mn + idx
                acc0 = add_rn_f32(acc0, partials_f32[p_off])
                acc1 = add_rn_f32(acc1, partials_f32[p_off + cutlass.Int64(1)])
                s = s + cutlass.Int32(1)

            if has_epi != cutlass.Int32(0):
                b0 = cutlass.Float32(0.0)
                b1 = cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    col = cutlass.Int32(idx % cutlass.Int64(N))
                    b0 = bf16_u16_to_f32(bias_u16[col])
                    b1 = bf16_u16_to_f32(bias_u16[col + cutlass.Int32(1)])
                r0 = cutlass.Float32(0.0)
                r1 = cutlass.Float32(0.0)
                if has_res != cutlass.Int32(0):
                    r0 = bf16_u16_to_f32(res_u16[idx])
                    r1 = bf16_u16_to_f32(res_u16[idx + cutlass.Int64(1)])
                acc0, acc1 = apply_dense_epilogue_pair(acc0, acc1, has_bias, b0, b1, has_res, r0, r1, act_code)

            _stg32_u32(gD_base + cutlass.Uint64(idx << cutlass.Int64(1)), f32x2_to_bf16x2(acc0, acc1))
            t = t + stride
    else:
        while t < mn:
            acc0 = cutlass.Float32(0.0)
            s = cutlass.Int32(0)
            while s < split_k:
                acc0 = add_rn_f32(acc0, partials_f32[cutlass.Int64(s) * mn + t])
                s = s + cutlass.Int32(1)
            if has_epi != cutlass.Int32(0):
                b0 = cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    col = cutlass.Int32(t % cutlass.Int64(N))
                    b0 = bf16_u16_to_f32(bias_u16[col])
                r0 = cutlass.Float32(0.0)
                if has_res != cutlass.Int32(0):
                    r0 = bf16_u16_to_f32(res_u16[t])
                acc0, _ = apply_dense_epilogue_pair(
                    acc0, cutlass.Float32(0.0),
                    has_bias, b0, cutlass.Float32(0.0),
                    has_res, r0, cutlass.Float32(0.0),
                    act_code,
                )
            D_u16[t] = f32_to_bf16_u16(acc0)
            t = t + stride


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
# 5. dense_splitk_reduce_quant_sm120 (deterministic sum -> 2-wide epi -> RN_bf16 -> quant)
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
    has_epi = has_bias | act_code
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
            for j in cutlass.range_constexpr(4):
                v0 = f[2 * j]
                v1 = f[2 * j + 1]
                if has_epi != cutlass.Int32(0):
                    b0 = cutlass.Float32(0.0)
                    b1 = cutlass.Float32(0.0)
                    if has_bias != cutlass.Int32(0):
                        b0 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(2 * j)])
                        b1 = bf16_u16_to_f32(bias_u16[n + cutlass.Int32(2 * j + 1)])
                    v0, v1 = apply_dense_epilogue_pair(
                        v0, v1, has_bias, b0, b1,
                        cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Float32(0.0),
                        act_code,
                    )
                r0, r1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(v0, v1))
                f[2 * j] = r0
                f[2 * j + 1] = r1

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
