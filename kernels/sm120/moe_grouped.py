"""SM120 (RTX 5090 / sm_120a) CuTe-DSL native grouped MXFP8 GEMM kernels (Phase 4, Round-2).

Uses verified warp-level `mma_m16n8k32_mxf8_f32` from `kernels/common/mma_sm120.py`,
bit-exact Activation Contract v1 math from `kernels/common/quant_math.py`,
hardware 2D/3D TMA + `cp_async_bulk_1d` + `mbarrier` + `ldmatrix_x4` + `cp.async` +
Blackwell dual-FP32 SIMD primitives from `kernels/common/epilogue.py`, and PDL helpers
from `kernels/common/sync.py`.

All kernels are AOT-compiled to .o/.cubin with --enable-tvm-ffi and
use_tvm_ffi_env_stream=True (zero runtime compilation, first-call CUDA-Graph safe).

Three tile architectures:
  - Prefill (m_cap > decode_gate): Warp-Specialized 2D/3D TMA BM=128, BN=128, BK=128
      2-stage Swizzle<3,4,3> TMA ring + 1D TMA bulk scales + mbarrier,
      288 threads (8 math warps 2x4 = 64x32/warp, 1 TMA producer warp), cluster=[1,1,1],
      64 consecutive QMMA.SF.16832 per mbarrier_wait, ZERO BAR.SYNC in K-loop,
      non-aliasing s_amax for 100% epilogue/TMA overlap (~72-74 KiB SMEM, 1 CTA/SM)
  - Decode (4 < m_cap <= decode_gate or high active experts): BM=16, BN=64, BK=64
      3-stage register-rotated cp.async + register-cached scales (1 load/kp=128) +
      overlapped ldmatrix_x4, 128 threads = 1x4 warps, 4 CTAs/SM (~20 KiB SMEM)
  - Small-M Decode (m_cap <= 4, max_active_groups <= 24): Swap-AB KW=8 K-split
      256 threads = 8 K-split warps (identical deterministic wk=0..7 order across all 3
      epilogues for 0-ULP SwiGLU parity), MTILE=4, CB=128 (K<=4096 resident),
      8-step register weight prefetch ring + deferred scale shifts, contiguous CTA tile
      partitioning for same-expert activation reuse, SMEM-cached active expert metadata:
        * Plain / Combine: BN=16 (RT=1, 8-jj ring, ~25.7 KiB SMEM, 2 CTAs/SM)
        * Fused SwiGLU:    BN=64 (RT=4, 2-jj x 4-tile = 8-tile ring, ~33.4 KiB SMEM, 2 CTAs/SM)

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    cp_async16,
    cp_async4_ca,
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    ldg32_nc,
    ldg64_nc_noalloc,
    ldmatrix_x4,
    lds8,
    lds32,
    lds64,
    lds_f32,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_arrive_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    named_barrier_sync,
    shfl_down_u32,
    sts_f32,
)
from kernels.common.mma_sm120 import f32x2_to_bf16x2, mma_m16n8k32_mxf8_f32
from kernels.common.quant_math import (
    add_rn_f32x2,
    e8m0_from_amax_ue8m0,
    fabs_f32,
    fmax_f32,
    fp8_from_float,
    fp8x4_from_scaled_f32,
    mul_rn_f32,
    mul_rn_f32x2,
    reduce_max_32lanes,
    shfl_bfly_f32,
    shfl_idx_u32,
    silu2_mul_bf16x2,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue

_MAX_GROUPS = 1024

# Decode SMEM layout (BM=16, BN=64, BK=64, 3-stage cp.async, 2 scale slots)
_DEC_STAGE_BYTES = 5120        # 16*64 A (1024) + 64*64 B (4096)
_DEC_SC_BASE = 15360           # 2 scale slots * (16 + 64) * 4 = 640 B
_DEC_SC_STRIDE = 320
_DEC_AMAX_BASE = 16000         # 4 warps_n * 16 rows * 4 B = 256 B (EPI == 1 only)
_DEC_SMEM_BYTES = 16000
_DEC_SMEM_BYTES_SWIGLU = 16256

# Small-M (m_cap <= 4) Swap-AB K-split layout (KW=8, MTILE=4, CB=128 -> K<=4096 resident)
_M8_THREADS = 256
_M8_MTILE = 4
_M8_KW = 8
_M8_CB = 128                   # 128 * 32 = 4096 B K per resident chunk
_M8_RS = _M8_CB * 32 + 32      # 4128 B (% 128 == 32 -> bank-conflict-free lds64)
_M8_RED_STRIDE = 20            # 20 floats = 80 B (% 128 != 0 -> bank-conflict-free)
_M8_XQ_BYTES = _M8_MTILE * _M8_RS              # 16512 B
_M8_XB_BYTES = _M8_MTILE * _M8_CB              # 512 B
_M8_RED_BYTES_RT1 = _M8_KW * 1 * _M8_MTILE * _M8_RED_STRIDE * 4  # 2560 B
_M8_RED_BYTES_RT4 = _M8_KW * 4 * _M8_MTILE * _M8_RED_STRIDE * 4  # 10240 B
_M8_SMEM_BYTES_RT1 = _M8_XQ_BYTES + _M8_XB_BYTES + _M8_RED_BYTES_RT1  # 19584 B (+6160 meta = 25744 B)
_M8_SMEM_BYTES_RT4 = _M8_XQ_BYTES + _M8_XB_BYTES + _M8_RED_BYTES_RT4  # 27264 B (+6160 meta = 33424 B)


# =============================================================================
# Local PTX primitives (red.v2.bf16x2, warp shuffles, ballot/popc compaction)
# =============================================================================

@dsl_user_op
def _red_v2_bf16x2(gmem_ptr, lo: cutlass.Uint32, hi: cutlass.Uint32, *, loc=None, ip=None):
    """8-byte atomic bf16x2 vector reduction (4 bf16 columns in one L2 request on sm_120)."""
    gp = llvm.ptrtoint(T.i64(), gmem_ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [
            gp,
            cutlass.Uint32(lo).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(hi).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.noftz.v2.bf16x2 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _shfl_bfly_u32(val: cutlass.Uint32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _shfl_up_i32_g(val: cutlass.Int32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _shfl_idx_i32_g(val: cutlass.Int32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _ballot_sync(pred: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Full-warp ballot returning bitmask of lanes with pred != 0."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(pred).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, $1, 0;\n"
        "  vote.sync.ballot.b32 $0, p, 0xffffffff;\n"
        "}",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _popc_u32(val: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
        "popc.b32 $0, $1;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _lanemask_lt(*, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [],
        "mov.u32 $0, %lanemask_lt;",
        "=r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


# =============================================================================
# Persistent Grouped Tile Prefix-Scan Scheduler (Prefill & Decode)
# =============================================================================

@cute.jit
def _build_tile_prefix(
    s_tile_off: cute.Tensor,
    masked_m: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    perm_stride: cutlass.Int32,
    tidx: cutlass.Int32,
    bdim: cutlass.Constexpr[int],
    bm_shift: cutlass.Constexpr[int],
    bm_mask: cutlass.Constexpr[int],
):
    """Build exclusive prefix of ceil(masked_m[g_of_slot] / BM) in s_tile_off[0..G]."""
    s = tidx
    while s < num_groups:
        g = s
        if perm_stride != cutlass.Int32(1):
            g = (s * perm_stride) % num_groups
        c = masked_m[g]
        if c < cutlass.Int32(0):
            c = cutlass.Int32(0)
        if c > m_cap:
            c = m_cap
        mt = (c + cutlass.Int32(bm_mask)) >> cutlass.Int32(bm_shift)
        s_tile_off[s] = mt
        s = s + cutlass.Int32(bdim)
    cute.arch.barrier()

    if tidx < cutlass.Int32(32):
        lane = tidx
        base = cutlass.Int32(0)
        chunk = cutlass.Int32(0)
        while chunk < num_groups:
            idx = chunk + lane
            v = cutlass.Int32(0)
            if idx < num_groups:
                v = s_tile_off[idx]
            incl = v
            for sh in cutlass.range_constexpr(5):
                d = 1 << sh
                u = _shfl_up_i32_g(incl, cutlass.Int32(d))
                if lane >= cutlass.Int32(d):
                    incl = incl + u
            if idx < num_groups:
                s_tile_off[idx] = base + incl - v
            base = base + _shfl_idx_i32_g(incl, cutlass.Int32(31))
            chunk = chunk + cutlass.Int32(32)
        if lane == cutlass.Int32(0):
            s_tile_off[num_groups] = base
    cute.arch.barrier()


@cute.jit
def _decode_tile_id(
    tile_id: cutlass.Int32,
    num_n_tiles: cutlass.Int32,
    total_m_tiles: cutlass.Int32,
    group_block: cutlass.Int32,
):
    """Map linear tile_id -> (m_tile_global, n_tile) with optional 2D N-group blocking."""
    gb = group_block
    if gb < cutlass.Int32(1):
        gb = cutlass.Int32(1)
    m_glob = cutlass.Int32(0)
    n_tile = cutlass.Int32(0)
    if gb == cutlass.Int32(1):
        m_glob = tile_id // num_n_tiles
        n_tile = tile_id - m_glob * num_n_tiles
    else:
        tiles_per_n_band = total_m_tiles * gb
        n_band = tile_id // tiles_per_n_band
        rem = tile_id - n_band * tiles_per_n_band
        n_start = n_band * gb
        n_width = num_n_tiles - n_start
        if n_width > gb:
            n_width = gb
        m_glob = rem // n_width
        n_tile = n_start + (rem - m_glob * n_width)
    return m_glob, n_tile


@cute.jit
def _lookup_group_from_m_tile(
    s_tile_off: cute.Tensor,
    m_glob: cutlass.Int32,
    num_groups: cutlass.Int32,
    perm_stride: cutlass.Int32,
):
    """Binary search s_tile_off[0..G] -> (expert g, m_tile_in_g)."""
    lo = cutlass.Int32(0)
    hi = num_groups - cutlass.Int32(1)
    while lo < hi:
        mid = (lo + hi + cutlass.Int32(1)) >> cutlass.Int32(1)
        if s_tile_off[mid] <= m_glob:
            lo = mid
        else:
            hi = mid - cutlass.Int32(1)
    m_tile_in_g = m_glob - s_tile_off[lo]
    g = lo
    if perm_stride != cutlass.Int32(1):
        g = (lo * perm_stride) % num_groups
    return g, m_tile_in_g


# =============================================================================
# Prefill Grouped MXFP8 Kernel: Warp-Specialized 2D/3D TMA BM=128 BN=128 BK=128
# 2-stage Swizzle<3,4,3> TMA ring + 1D TMA scales + mbarrier, cluster=[1,1,1]
# 288 threads: warps 0..7 = 8 math warps (2x4 = 64x32/warp), warp 8 = TMA producer
# EPI: 0 = plain bf16, 1 = fused SwiGLU+MXFP8, 2 = fused weighted atomic combine
# COMPACT: 0 = masked 3D TMA A[G,m_cap,K], 1 = compact 2D TMA A[R,K]
# =============================================================================

@cute.jit
def _prefill_mma_row4(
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
def _prefill_compute_bk128(
    sA_stage: cutlass.Uint32,
    sB_stage: cutlass.Uint32,
    sSF_stage: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sSA_rel: cutlass.Uint32,
    sSB_rel: cutlass.Uint32,
    acc: cute.Tensor,
    mbar_empty_u32: cutlass.Uint32,
):
    """Execute 64 consecutive QMMA.SF.16832 (4 k32 x 4 mi x 4 ni) with overlapped ldmatrix_x4.

    Scales (sfa0..3, sfb0..3) are loaded ONCE per BK=128 stage; ab_empty is signaled right
    after the final ldmatrix_x4 so TMA overlaps with the trailing 8 QMMAs!
    """
    sf_a = sSF_stage + sSA_rel
    sf_b = sSF_stage + sSB_rel
    sfa0 = lds32(sf_a)
    sfa1 = lds32(sf_a + cutlass.Uint32(64))
    sfa2 = lds32(sf_a + cutlass.Uint32(128))
    sfa3 = lds32(sf_a + cutlass.Uint32(192))
    sfb0 = lds32(sf_b)
    sfb1 = lds32(sf_b + cutlass.Uint32(32))
    sfb2 = lds32(sf_b + cutlass.Uint32(64))
    sfb3 = lds32(sf_b + cutlass.Uint32(96))

    # Preload k32 = 0 (bytes 0..31)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_off0)
    b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_off0 + cutlass.Uint32(2048))

    # k32 = 0, 1, 2 (each overlaps next k32's a0, b0..1, b2..3, a1 loads with mi=2..3 MMAs)
    for k32 in cutlass.range_constexpr(3):
        xor_cur = k32 * 32
        xor_nxt = (k32 + 1) * 32
        ldA_cur = ldA_off0 ^ cutlass.Uint32(xor_cur)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32(xor_nxt)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32(xor_nxt)

        _prefill_mma_row4(
            acc, 0, a0_0, a0_1, a0_2, a0_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa0, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_cur + cutlass.Uint32(4096))

        _prefill_mma_row4(
            acc, 1, a1_0, a1_1, a1_2, a1_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa1, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_cur + cutlass.Uint32(6144))

        _prefill_mma_row4(
            acc, 2, a0_0, a0_1, a0_2, a0_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa2, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 0, 0], acc[3, 0, 1], acc[3, 0, 2], acc[3, 0, 3],
            a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa3, sfb0, k32, k32,
        )
        acc[3, 0, 0] = r0
        acc[3, 0, 1] = r1
        acc[3, 0, 2] = r2
        acc[3, 0, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 1, 0], acc[3, 1, 1], acc[3, 1, 2], acc[3, 1, 3],
            a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa3, sfb1, k32, k32,
        )
        acc[3, 1, 0] = r0
        acc[3, 1, 1] = r1
        acc[3, 1, 2] = r2
        acc[3, 1, 3] = r3
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(sB_stage + ldB_nxt)

        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 2, 0], acc[3, 2, 1], acc[3, 2, 2], acc[3, 2, 3],
            a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa3, sfb2, k32, k32,
        )
        acc[3, 2, 0] = r0
        acc[3, 2, 1] = r1
        acc[3, 2, 2] = r2
        acc[3, 2, 3] = r3
        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
            acc[3, 3, 0], acc[3, 3, 1], acc[3, 3, 2], acc[3, 3, 3],
            a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa3, sfb3, k32, k32,
        )
        acc[3, 3, 0] = r0
        acc[3, 3, 1] = r1
        acc[3, 3, 2] = r2
        acc[3, 3, 3] = r3
        b2_0, b2_1, b3_0, b3_1 = ldmatrix_x4(sB_stage + ldB_nxt + cutlass.Uint32(2048))
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_nxt + cutlass.Uint32(2048))

    # k32 = 3 (bytes 96..127): release ab_empty immediately after final ldmatrix_x4!
    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _prefill_mma_row4(
        acc, 0, a0_0, a0_1, a0_2, a0_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa0, sfb0, sfb1, sfb2, sfb3, 3,
    )
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_3 + cutlass.Uint32(4096))

    _prefill_mma_row4(
        acc, 1, a1_0, a1_1, a1_2, a1_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa1, sfb0, sfb1, sfb2, sfb3, 3,
    )
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_3 + cutlass.Uint32(6144))

    # All SMEM generic reads (sA, sB, sSF) for this stage are complete; fence generic->async proxy
    # and arrive from all 256 math threads so TMA refill overlaps with the trailing 8 QMMAs!
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty_u32)

    _prefill_mma_row4(
        acc, 2, a0_0, a0_1, a0_2, a0_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa2, sfb0, sfb1, sfb2, sfb3, 3,
    )
    _prefill_mma_row4(
        acc, 3, a1_0, a1_1, a1_2, a1_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa3, sfb0, sfb1, sfb2, sfb3, 3,
    )


@cute.jit
def _swiglu_prefill_quant_store_row(
    h0: cutlass.Float32,
    h1: cutlass.Float32,
    h2: cutlass.Float32,
    h3: cutlass.Float32,
    ax_self: cutlass.Float32,
    partner_ax: cutlass.Float32,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_base: cutlass.Int64,
    sd_base: cutlass.Int64,
    sd_stride: cutlass.Int64,
    r_in: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile_base: cutlass.Int32,
    wn: cutlass.Int32,
    inter: cutlass.Int32,
    lane: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Bit-exact quantize & coalesced store of 16 INTER cols (half of 32-col MXFP8 block)."""
    amax = fmax_f32(fmax_f32(ax_self, partner_ax), cutlass.Float32(1e-10))
    qs, byte_v, _ = e8m0_from_amax_ue8m0(amax)
    q_pack = fp8x4_from_scaled_f32(h0, h1, h2, h3, qs)

    base_lane = lane & cutlass.Int32(~3)
    sh = cutlass.Uint32(tid << cutlass.Int32(3))
    x0 = shfl_idx_u32(q_pack, base_lane)
    x1 = shfl_idx_u32(q_pack, base_lane + cutlass.Int32(1))
    x2 = shfl_idx_u32(q_pack, base_lane + cutlass.Int32(2))
    x3 = shfl_idx_u32(q_pack, base_lane + cutlass.Int32(3))
    out_w = (
        ((x0 >> sh) & cutlass.Uint32(0xFF))
        | (((x1 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
        | (((x2 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
        | (((x3 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
    )

    if r_in < rows_valid:
        j_base_u32 = (n_tile_base >> cutlass.Int32(3)) + (wn << cutlass.Int32(2))
        dq_off = (row_base + cutlass.Int64(r_in)) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64(j_base_u32 + tid)
        DQ_u32[dq_off] = out_w
        if (wn & cutlass.Int32(1)) == cutlass.Int32(0):
            if tid == cutlass.Int32(0):
                blk_idx = (n_tile_base >> cutlass.Int32(6)) + (wn >> cutlass.Int32(1))
                kp_out = blk_idx >> cutlass.Int32(2)
                byte_in_w = blk_idx & cutlass.Int32(3)
                word_idx = sd_base + cutlass.Int64(kp_out) * sd_stride + cutlass.Int64(r_in)
                SD_u8[(word_idx << cutlass.Int64(2)) + cutlass.Int64(byte_in_w)] = cutlass.Uint8(byte_v)


@cute.jit
def _swiglu_prefill_half_epilogue(
    acc: cute.Tensor,
    mi_base: int,
    s_amax_base: cutlass.Uint32,
    D_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_base: cutlass.Int64,
    sd_base: cutlass.Int64,
    sd_stride: cutlass.Int64,
    m_tile_base: cutlass.Int32,
    m_w_base: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile_base: cutlass.Int32,
    wn: cutlass.Int32,
    inter: cutlass.Int32,
    lane: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
    sync_after_reads: int,
):
    """Run SwiGLU + 32-col amax exchange + quantize + store for 2 mi tiles (32 rows/warp)."""
    h_buf = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    ax_buf = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)

    for mi_loc in cutlass.range_constexpr(2):
        mi = mi_base + mi_loc
        r_loc0 = m_w_base + cutlass.Int32(mi * 16) + group
        r_loc1 = r_loc0 + cutlass.Int32(8)

        # Row A (slots 0=gate, 1=up)
        g01 = f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 1, 0])
        u01 = f32x2_to_bf16x2(acc[mi, 0, 1], acc[mi, 1, 1])
        ha0, ha1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g01, u01))
        g23 = f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 3, 0])
        u23 = f32x2_to_bf16x2(acc[mi, 2, 1], acc[mi, 3, 1])
        ha2, ha3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g23, u23))
        h_buf[2 * mi_loc, 0] = ha0
        h_buf[2 * mi_loc, 1] = ha1
        h_buf[2 * mi_loc, 2] = ha2
        h_buf[2 * mi_loc, 3] = ha3
        ax_a = fmax_f32(
            fmax_f32(fabs_f32(ha0), fabs_f32(ha1)),
            fmax_f32(fabs_f32(ha2), fabs_f32(ha3)),
        )
        ax_a = fmax_f32(ax_a, shfl_bfly_f32(ax_a, cutlass.Int32(2)))
        ax_a = fmax_f32(ax_a, shfl_bfly_f32(ax_a, cutlass.Int32(1)))
        ax_buf[2 * mi_loc] = ax_a

        # Row B (slots 2=gate, 3=up)
        g01_b = f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 1, 2])
        u01_b = f32x2_to_bf16x2(acc[mi, 0, 3], acc[mi, 1, 3])
        hb0, hb1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g01_b, u01_b))
        g23_b = f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 3, 2])
        u23_b = f32x2_to_bf16x2(acc[mi, 2, 3], acc[mi, 3, 3])
        hb2, hb3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g23_b, u23_b))
        h_buf[2 * mi_loc + 1, 0] = hb0
        h_buf[2 * mi_loc + 1, 1] = hb1
        h_buf[2 * mi_loc + 1, 2] = hb2
        h_buf[2 * mi_loc + 1, 3] = hb3
        ax_b = fmax_f32(
            fmax_f32(fabs_f32(hb0), fabs_f32(hb1)),
            fmax_f32(fabs_f32(hb2), fabs_f32(hb3)),
        )
        ax_b = fmax_f32(ax_b, shfl_bfly_f32(ax_b, cutlass.Int32(2)))
        ax_b = fmax_f32(ax_b, shfl_bfly_f32(ax_b, cutlass.Int32(1)))
        ax_buf[2 * mi_loc + 1] = ax_b

        if tid == cutlass.Int32(0):
            sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(7)) + r_loc0) << cutlass.Int32(2)), ax_a)
            sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(7)) + r_loc1) << cutlass.Int32(2)), ax_b)

    # Sync only the 8 math warps (256 threads); producer warp 8 is never blocked!
    named_barrier_sync(1, 256)
    partner_wn = wn ^ cutlass.Int32(1)
    r_loc_a0 = m_w_base + cutlass.Int32(mi_base * 16) + group
    r_loc_a1 = r_loc_a0 + cutlass.Int32(8)
    r_loc_b0 = r_loc_a0 + cutlass.Int32(16)
    r_loc_b1 = r_loc_b0 + cutlass.Int32(8)
    pax_a0 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(7)) + r_loc_a0) << cutlass.Int32(2)))
    pax_a1 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(7)) + r_loc_a1) << cutlass.Int32(2)))
    pax_b0 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(7)) + r_loc_b0) << cutlass.Int32(2)))
    pax_b1 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(7)) + r_loc_b1) << cutlass.Int32(2)))
    if cutlass.const_expr(sync_after_reads != 0):
        # Ensure all 8 math warps finish reading s_amax before next persistent tile overwrites it
        named_barrier_sync(1, 256)

    _swiglu_prefill_quant_store_row(
        h_buf[0, 0], h_buf[0, 1], h_buf[0, 2], h_buf[0, 3],
        ax_buf[0], pax_a0, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_a0, rows_valid, n_tile_base, wn, inter, lane, tid,
    )
    _swiglu_prefill_quant_store_row(
        h_buf[1, 0], h_buf[1, 1], h_buf[1, 2], h_buf[1, 3],
        ax_buf[1], pax_a1, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_a1, rows_valid, n_tile_base, wn, inter, lane, tid,
    )
    _swiglu_prefill_quant_store_row(
        h_buf[2, 0], h_buf[2, 1], h_buf[2, 2], h_buf[2, 3],
        ax_buf[2], pax_b0, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_b0, rows_valid, n_tile_base, wn, inter, lane, tid,
    )
    _swiglu_prefill_quant_store_row(
        h_buf[3, 0], h_buf[3, 1], h_buf[3, 2], h_buf[3, 3],
        ax_buf[3], pax_b1, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_b1, rows_valid, n_tile_base, wn, inter, lane, tid,
    )


@cute.jit
def _moe_grouped_prefill_body(
    tma_a: cute.CopyAtom,
    mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    pdl: cutlass.Int32,
    EPI: cutlass.Constexpr[int],
    COMPACT: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_tile_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    sSF = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=8)
    s_amax_base = cutlass.Uint32(0)
    if cutlass.const_expr(EPI == 1):
        s_amax = smem.allocate_tensor(cutlass.Float32, cute.make_layout((512,)), byte_alignment=16)
        s_amax_base = cutlass.Uint32(s_amax.iterator.toint())

    sA_base = cutlass.Uint32(sA.iterator.toint())
    sB_base = cutlass.Uint32(sB.iterator.toint())
    sSF_base = cutlass.Uint32(sSF.iterator.toint())
    mbar_full0_u32 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_full1_u32 = mbar_full0_u32 + cutlass.Uint32(8)
    mbar_empty0_u32 = mbar_full0_u32 + cutlass.Uint32(16)
    mbar_empty1_u32 = mbar_full0_u32 + cutlass.Uint32(24)

    max_rows = m_cap
    if cutlass.const_expr(COMPACT == 1):
        max_rows = act_rows

    # Prefetch TMA descriptors & init mbarriers before _build_tile_prefix's barrier (saves CTA sync)
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        mbarrier_init_u32(mbar_full0_u32, cutlass.Int32(1))
        mbarrier_init_u32(mbar_full1_u32, cutlass.Int32(1))
        mbarrier_init_u32(mbar_empty0_u32, cutlass.Int32(256))
        mbarrier_init_u32(mbar_empty1_u32, cutlass.Int32(256))
        fence_mbarrier_init_release()

    _build_tile_prefix(s_tile_off, masked_m, num_groups, max_rows, perm_stride, tidx, 288, 7, 127)

    total_m_tiles = s_tile_off[num_groups]
    num_n_tiles = N >> cutlass.Int32(7)
    total_tiles = total_m_tiles * num_n_tiles
    if total_tiles > cutlass.Int32(0):
        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        num_kp = K >> cutlass.Int32(7)

        if warp_id == cutlass.Int32(8):
            # --- Producer Warp (Warp 8): 2D/3D TMA A/B + 1D TMA bulk SA/SB ---
            sA_0 = cute.group_modes(cute.slice_(sA, (None, None, 0)), 0, 2)
            sA_1 = cute.group_modes(cute.slice_(sA, (None, None, 1)), 0, 2)
            sB_0 = cute.group_modes(cute.slice_(sB, (None, None, 0)), 0, 2)
            sB_1 = cute.group_modes(cute.slice_(sB, (None, None, 1)), 0, 2)

            gSA_base = cutlass.Uint64(SA_u32.iterator.toint())
            gSW_base = cutlass.Uint64(SW_u32.iterator.toint())
            gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

            stage = cutlass.Int32(0)
            empty_parity = cutlass.Int32(1)
            tile_id = bidx
            while tile_id < total_tiles:
                m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block)
                g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                m_tile_base = m_tile_in_g << cutlass.Int32(7)
                n_tile_base = n_tile << cutlass.Int32(7)

                m_tma_tile = m_tile_in_g
                sa_rows = cutlass.Int32(128)
                gSA_p = cutlass.Uint64(0)
                gSA_step = cutlass.Uint64(0)
                if cutlass.const_expr(COMPACT == 1):
                    b0 = blk0[g]
                    m_tma_tile = b0 + m_tile_in_g
                    row_base_i32 = b0 << cutlass.Int32(7)
                    sa_rows = min_i32(cutlass.Int32(128), act_rows - (row_base_i32 + m_tile_base))
                    gSA_p = gSA_base + cutlass.Uint64((cutlass.Int64(row_base_i32) + cutlass.Int64(m_tile_base)) << cutlass.Int64(2))
                    gSA_step = cutlass.Uint64(cutlass.Int64(act_rows) << cutlass.Int64(2))
                else:
                    sa_rows = min_i32(cutlass.Int32(128), m_cap - m_tile_base)
                    sa_g_off = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap) + cutlass.Int64(m_tile_base)
                    gSA_p = gSA_base + cutlass.Uint64(sa_g_off << cutlass.Int64(2))
                    gSA_step = cutlass.Uint64(cutlass.Int64(m_cap) << cutlass.Int64(2))

                sa_bytes = cutlass.Uint32(sa_rows << cutlass.Int32(2))
                tx_bytes = cutlass.Uint32(33280) + sa_bytes
                sw_g_off = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
                gSB_p = gSW_base + cutlass.Uint64(sw_g_off << cutlass.Int64(2))

                kp = cutlass.Int32(0)
                while kp < num_kp:
                    if cutlass.const_expr(COMPACT == 1):
                        gA_tile = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile, kp)), 0, 2)
                    else:
                        gA_tile = cute.group_modes(
                            cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile, kp, g)), (None, None, 0)),
                            0, 2,
                        )
                    gB_tile = cute.group_modes(
                        cute.slice_(cute.local_tile(mB_tma, (128, 128, 1), (n_tile, kp, g)), (None, None, 0)),
                        0, 2,
                    )

                    if stage == cutlass.Int32(0):
                        mbarrier_wait_u32(mbar_empty0_u32, empty_parity)
                        tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA_0, gA_tile)
                        tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB_0, gB_tile)
                        if lane == cutlass.Int32(0):
                            mbarrier_arrive_expect_tx_u32(mbar_full0_u32, tx_bytes)
                            cp_async_bulk_1d(sSF_base, gSA_p, sa_bytes, mbar_full0_u32)
                            cp_async_bulk_1d(sSF_base + cutlass.Uint32(512), gSB_p, cutlass.Uint32(512), mbar_full0_u32)
                        cute.arch.sync_warp()
                        cute.copy(tma_a, tAgA, tAsA, tma_bar_ptr=s_mbar.iterator)
                        cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=s_mbar.iterator)
                    else:
                        mbarrier_wait_u32(mbar_empty1_u32, empty_parity)
                        tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA_1, gA_tile)
                        tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB_1, gB_tile)
                        if lane == cutlass.Int32(0):
                            mbarrier_arrive_expect_tx_u32(mbar_full1_u32, tx_bytes)
                            cp_async_bulk_1d(sSF_base + cutlass.Uint32(1024), gSA_p, sa_bytes, mbar_full1_u32)
                            cp_async_bulk_1d(sSF_base + cutlass.Uint32(1536), gSB_p, cutlass.Uint32(512), mbar_full1_u32)
                        cute.arch.sync_warp()
                        cute.copy(tma_a, tAgA, tAsA, tma_bar_ptr=s_mbar.iterator + 1)
                        cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=s_mbar.iterator + 1)

                    gSA_p = gSA_p + gSA_step
                    gSB_p = gSB_p + gSB_step
                    stage = stage ^ cutlass.Int32(1)
                    if stage == cutlass.Int32(0):
                        empty_parity = empty_parity ^ cutlass.Int32(1)
                    kp = kp + cutlass.Int32(1)
                tile_id = tile_id + gdim
        else:
            # --- Math Warps (Warps 0..7): 2x4 = 64x32/warp, 64 QMMAs/stage ---
            wm = warp_id >> cutlass.Int32(2)    # 0..1 (64 M-rows/warp)
            wn = warp_id & cutlass.Int32(3)     # 0..3 (32 N-cols/warp)
            group = lane >> cutlass.Int32(2)    # 0..7
            tid = lane & cutlass.Int32(3)       # 0..3
            m_w_base = wm << cutlass.Int32(6)
            n_w_base = wn << cutlass.Int32(5)

            # Swizzle<3,4,3> bank-conflict-free ldmatrix_x4 offsets for BK=128
            a_row0 = m_w_base + (lane & cutlass.Int32(15))
            a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
            ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

            b_row0 = n_w_base + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
            b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_row0 & cutlass.Int32(7))
            ldB_off0 = cutlass.Uint32((b_row0 << cutlass.Int32(7)) + (b_c0 << cutlass.Int32(4)))

            la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
            lb_row = n_w_base + group
            sSA_rel = cutlass.Uint32(la_row << cutlass.Int32(2))
            sSB_rel = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

            inter = N >> cutlass.Int32(1)
            num_kp_out = inter >> cutlass.Int32(7)

            acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)

            stage = cutlass.Int32(0)
            full_parity = cutlass.Int32(0)
            tile_id = bidx
            while tile_id < total_tiles:
                m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block)
                g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)

                rows_valid = masked_m[g]
                if rows_valid > max_rows:
                    rows_valid = max_rows
                m_tile_base = m_tile_in_g << cutlass.Int32(7)
                n_tile_base = n_tile << cutlass.Int32(7)
                if cutlass.const_expr(COMPACT == 1):
                    row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
                else:
                    row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)

                acc.fill(0.0)

                kp = cutlass.Int32(0)
                while kp < num_kp:
                    mbar_f = mbar_full0_u32
                    mbar_e = mbar_empty0_u32
                    st_a = sA_base
                    st_b = sB_base
                    st_sf = sSF_base
                    if stage != cutlass.Int32(0):
                        mbar_f = mbar_full1_u32
                        mbar_e = mbar_empty1_u32
                        st_a = sA_base + cutlass.Uint32(16384)
                        st_b = sB_base + cutlass.Uint32(16384)
                        st_sf = sSF_base + cutlass.Uint32(1024)

                    mbarrier_wait_u32(mbar_f, full_parity)
                    _prefill_compute_bk128(
                        st_a, st_b, st_sf,
                        ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                        acc, mbar_e,
                    )

                    stage = stage ^ cutlass.Int32(1)
                    if stage == cutlass.Int32(0):
                        full_parity = full_parity ^ cutlass.Int32(1)
                    kp = kp + cutlass.Int32(1)

                # --- Epilogue (overlaps 100% with next tile's TMA loads in warp 8!) ---
                if cutlass.const_expr(EPI == 0):
                    n_u32 = N >> cutlass.Int32(1)
                    col_base_u32 = (n_tile_base + n_w_base) >> cutlass.Int32(1)
                    for mi in cutlass.range_constexpr(4):
                        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                        r_in1 = r_in0 + cutlass.Int32(8)
                        row0_off = (row_base + cutlass.Int64(r_in0)) * cutlass.Int64(n_u32)
                        row1_off = (row_base + cutlass.Int64(r_in1)) * cutlass.Int64(n_u32)
                        for ni in cutlass.range_constexpr(4):
                            c_u32 = col_base_u32 + cutlass.Int32(ni * 4) + tid
                            if r_in0 < rows_valid:
                                D_u32[row0_off + cutlass.Int64(c_u32)] = f32x2_to_bf16x2(acc[mi, ni, 0], acc[mi, ni, 1])
                            if r_in1 < rows_valid:
                                D_u32[row1_off + cutlass.Int64(c_u32)] = f32x2_to_bf16x2(acc[mi, ni, 2], acc[mi, ni, 3])

                if cutlass.const_expr(EPI == 1):
                    if cutlass.const_expr(COMPACT == 1):
                        sd_base = row_base
                        sd_stride = cutlass.Int64(act_rows)
                    else:
                        sd_base = cutlass.Int64(g) * cutlass.Int64(num_kp_out) * cutlass.Int64(m_cap)
                        sd_stride = cutlass.Int64(m_cap)
                    _swiglu_prefill_half_epilogue(
                        acc, 0, s_amax_base, D_u32, SD_u8, row_base, sd_base, sd_stride,
                        m_tile_base, m_w_base, rows_valid, n_tile_base, wn, inter, lane, group, tid, 0,
                    )
                    _swiglu_prefill_half_epilogue(
                        acc, 2, s_amax_base, D_u32, SD_u8, row_base, sd_base, sd_stride,
                        m_tile_base, m_w_base, rows_valid, n_tile_base, wn, inter, lane, group, tid, 1,
                    )

                if cutlass.const_expr(EPI == 2):
                    c_base = n_tile_base + n_w_base + (tid << cutlass.Int32(1))
                    is_even_tid = (tid & cutlass.Int32(1)) == cutlass.Int32(0)
                    for mi in cutlass.range_constexpr(4):
                        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                        r_in1 = r_in0 + cutlass.Int32(8)
                        tok0 = cutlass.Int32(-1)
                        w0 = cutlass.Float32(0.0)
                        if r_in0 < rows_valid:
                            slot0 = row_base + cutlass.Int64(r_in0)
                            tok0 = row_map[slot0]
                            w0 = weight_of_slot[slot0]
                        tok1 = cutlass.Int32(-1)
                        w1 = cutlass.Float32(0.0)
                        if r_in1 < rows_valid:
                            slot1 = row_base + cutlass.Int64(r_in1)
                            tok1 = row_map[slot1]
                            w1 = weight_of_slot[slot1]

                        out_row0 = cutlass.Int64(tok0) * cutlass.Int64(N)
                        out_row1 = cutlass.Int64(tok1) * cutlass.Int64(N)
                        for ni in cutlass.range_constexpr(4):
                            c0 = c_base + cutlass.Int32(ni * 8)
                            v0, v1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(acc[mi, ni, 0], acc[mi, ni, 1]))
                            p0, p1 = mul_rn_f32x2(w0, w0, v0, v1)
                            lo0 = f32x2_to_bf16x2(p0, p1)
                            hi0 = _shfl_bfly_u32(lo0, cutlass.Int32(1))
                            if is_even_tid:
                                if r_in0 < rows_valid:
                                    if tok0 >= cutlass.Int32(0):
                                        _red_v2_bf16x2(out_u16.iterator + out_row0 + cutlass.Int64(c0), lo0, hi0)

                            v2, v3 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(acc[mi, ni, 2], acc[mi, ni, 3]))
                            p2, p3 = mul_rn_f32x2(w1, w1, v2, v3)
                            lo1 = f32x2_to_bf16x2(p2, p3)
                            hi1 = _shfl_bfly_u32(lo1, cutlass.Int32(1))
                            if is_even_tid:
                                if r_in1 < rows_valid:
                                    if tok1 >= cutlass.Int32(0):
                                        _red_v2_bf16x2(out_u16.iterator + out_row1 + cutlass.Int64(c0), lo1, hi1)

                tile_id = tile_id + gdim


# =============================================================================
# Decode Grouped MXFP8 Kernel (BM=16, BN=64, BK=64, 128 threads = 1x4 warps)
# 3-stage register-rotated cp.async + register-cached scales (1 load/kp=128) +
# overlapped ldmatrix_x4 + 1 barrier/stage; masked+compact, 4 CTAs/SM (~20 KB)
# =============================================================================

@cute.jit
def _decode_compute_stage(
    stage_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb0: cutlass.Uint32,
    sfb1: cutlass.Uint32,
    acc: cute.Tensor,
    b_lo: int,
    b_hi: int,
):
    """Compute one BK=64 stage (1x4 warps = 16x16/warp = 4 MMAs) with overlapped ldmatrix_x4."""
    a0, a1, a2, a3 = ldmatrix_x4(stage_base + ldA_off0)
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    # Overlap second k32 A load with first k32 MMAs
    na0, na1, na2, na3 = ldmatrix_x4(stage_base + (ldA_off0 ^ cutlass.Uint32(32)))

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, b_lo, b_lo,
    )
    acc[0, 0] = r0
    acc[0, 1] = r1
    acc[0, 2] = r2
    acc[0, 3] = r3

    # Overlap second k32 B load with first k32 second MMA
    nb0_0, nb0_1, nb1_0, nb1_1 = ldmatrix_x4(stage_base + (ldB_off0 ^ cutlass.Uint32(32)))

    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, b_lo, b_lo,
    )
    acc[1, 0] = r0
    acc[1, 1] = r1
    acc[1, 2] = r2
    acc[1, 3] = r3

    # Back-to-back second k32 MMAs
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
        na0, na1, na2, na3, nb0_0, nb0_1, sfa, sfb0, b_hi, b_hi,
    )
    acc[0, 0] = r0
    acc[0, 1] = r1
    acc[0, 2] = r2
    acc[0, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
        na0, na1, na2, na3, nb1_0, nb1_1, sfa, sfb1, b_hi, b_hi,
    )
    acc[1, 0] = r0
    acc[1, 1] = r1
    acc[1, 2] = r2
    acc[1, 3] = r3


@cute.jit
def _moe_grouped_decode_body(
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    pdl: cutlass.Int32,
    EPI: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_tile_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    if cutlass.const_expr(EPI == 1):
        s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_DEC_SMEM_BYTES_SWIGLU,)), byte_alignment=16)
    else:
        s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_DEC_SMEM_BYTES,)), byte_alignment=16)
    smem_base = cutlass.Uint32(s_buf.iterator.toint())

    max_rows = m_cap
    if is_compact != cutlass.Int32(0):
        max_rows = act_rows
    _build_tile_prefix(s_tile_off, masked_m, num_groups, max_rows, perm_stride, tidx, 128, 4, 15)

    total_m_tiles = s_tile_off[num_groups]
    num_n_tiles = N >> cutlass.Int32(6)
    total_tiles = total_m_tiles * num_n_tiles
    if total_tiles > cutlass.Int32(0):
        wn = tidx >> cutlass.Int32(5)      # 0..3
        lane = tidx & cutlass.Int32(31)
        group = lane >> cutlass.Int32(2)   # 0..7
        tid = lane & cutlass.Int32(3)      # 0..3

        # Tile-invariant SMEM offsets for cp.async and ldmatrix_x4
        t_row = tidx >> cutlass.Int32(2)   # 0..31
        t_chunk = tidx & cutlass.Int32(3)  # 0..3
        sw_c = t_chunk ^ ((t_row >> cutlass.Int32(1)) & cutlass.Int32(3))
        s_row_off = cutlass.Uint32((t_row << cutlass.Int32(6)) + (sw_c << cutlass.Int32(4)))

        a_row0 = lane & cutlass.Int32(15)
        a_sw = (a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
        a_c0 = (lane >> cutlass.Int32(4)) ^ a_sw
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = (wn << cutlass.Int32(4)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_sw = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ b_sw
        ldB_off0 = cutlass.Uint32(1024 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

        r_sa = group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        sSA_rel = cutlass.Uint32(r_sa << cutlass.Int32(2))
        sSB_rel = cutlass.Uint32(64 + (((wn << cutlass.Int32(4)) + group) << cutlass.Int32(2)))

        # Scale staging: tidx 0..15 -> sSA (0..60), tidx 64..127 -> sSB (64..316)
        has_a_load = tidx < cutlass.Int32(64)
        has_scale = (tidx < cutlass.Int32(16)) | (tidx >= cutlass.Int32(64))
        sS_rel = cutlass.Uint32(tidx << cutlass.Int32(2))
        if tidx >= cutlass.Int32(64):
            sS_rel = cutlass.Uint32((tidx - cutlass.Int32(48)) << cutlass.Int32(2))

        gA_base = cutlass.Uint64(A_u32.iterator.toint())
        gW_base = cutlass.Uint64(W_u32.iterator.toint())
        gSA_base = cutlass.Uint64(SA_u32.iterator.toint())
        gSW_base = cutlass.Uint64(SW_u32.iterator.toint())
        step64 = cutlass.Uint64(64)

        m_r0 = group
        m_r1 = group + cutlass.Int32(8)
        n_w_base = wn << cutlass.Int32(4)

        num_kp = K >> cutlass.Int32(7)
        inter = N >> cutlass.Int32(1)
        num_kp_out = inter >> cutlass.Int32(7)
        k_chunk_bytes = cutlass.Int64(t_chunk << cutlass.Int32(4))

        acc = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)

        tile_id = bidx
        while tile_id < total_tiles:
            m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block)
            g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)

            rows_valid = masked_m[g]
            if rows_valid > max_rows:
                rows_valid = max_rows
            m_tile_base = m_tile_in_g << cutlass.Int32(4)
            n_tile_base = n_tile << cutlass.Int32(6)

            row_base = cutlass.Int64(0)
            if is_compact != cutlass.Int32(0):
                row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
            else:
                row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)

            acc.fill(0.0)

            ga_r = m_tile_base + t_row
            ga_valid = cutlass.Int32(0)
            if ga_r < rows_valid:
                ga_valid = cutlass.Int32(16)
            ga_c = min_i32(ga_r, rows_valid - cutlass.Int32(1))

            w_tile_row_base = cutlass.Int64(g) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
            gA_p = gA_base + cutlass.Uint64((row_base + cutlass.Int64(ga_c)) * cutlass.Int64(K) + k_chunk_bytes)
            gB_p0 = gW_base + cutlass.Uint64((w_tile_row_base + cutlass.Int64(t_row)) * cutlass.Int64(K) + k_chunk_bytes)
            gB_p1 = gW_base + cutlass.Uint64((w_tile_row_base + cutlass.Int64(t_row + cutlass.Int32(32))) * cutlass.Int64(K) + k_chunk_bytes)

            gS_p = cutlass.Uint64(0)
            gS_step = cutlass.Uint64(0)
            sc_valid = cutlass.Int32(0)
            if tidx < cutlass.Int32(16):
                ms = m_tile_base + tidx
                if ms < rows_valid:
                    sc_valid = cutlass.Int32(4)
                ms_c = min_i32(ms, rows_valid - cutlass.Int32(1))
                sa_base = cutlass.Int64(0)
                sa_stride = cutlass.Int64(0)
                if is_compact != cutlass.Int32(0):
                    sa_base = row_base
                    sa_stride = cutlass.Int64(act_rows)
                else:
                    sa_base = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap)
                    sa_stride = cutlass.Int64(m_cap)
                gS_p = gSA_base + cutlass.Uint64((sa_base + cutlass.Int64(ms_c)) << cutlass.Int64(2))
                gS_step = cutlass.Uint64(sa_stride << cutlass.Int64(2))
            elif tidx >= cutlass.Int32(64):
                ns = n_tile_base + (tidx - cutlass.Int32(64))
                sc_valid = cutlass.Int32(4)
                sw_base = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(N)
                gS_p = gSW_base + cutlass.Uint64((sw_base + cutlass.Int64(ns)) << cutlass.Int64(2))
                gS_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

            # 3-stage register-rotated cp.async prologue (zero wrap compares!)
            ab_e = smem_base
            ab_o = smem_base + cutlass.Uint32(_DEC_STAGE_BYTES)
            ab_f = smem_base + cutlass.Uint32(_DEC_STAGE_BYTES * 2)
            sc_rd_addr = smem_base + cutlass.Uint32(_DEC_SC_BASE)
            sc_wr_addr = sc_rd_addr + cutlass.Uint32(_DEC_SC_STRIDE)

            if has_a_load:
                cp_async16(ab_e + s_row_off, gA_p, ga_valid)
            cp_async16(ab_e + cutlass.Uint32(1024) + s_row_off, gB_p0, cutlass.Int32(16))
            cp_async16(ab_e + cutlass.Uint32(3072) + s_row_off, gB_p1, cutlass.Int32(16))
            if has_scale:
                cp_async4_ca(sc_rd_addr + sS_rel, gS_p, sc_valid)
                gS_p = gS_p + gS_step
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

            if has_a_load:
                cp_async16(ab_o + s_row_off, gA_p, ga_valid)
            cp_async16(ab_o + cutlass.Uint32(1024) + s_row_off, gB_p0, cutlass.Int32(16))
            cp_async16(ab_o + cutlass.Uint32(3072) + s_row_off, gB_p1, cutlass.Int32(16))
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()

            kp = cutlass.Int32(0)
            while kp < num_kp:
                kp_next = kp + cutlass.Int32(1)

                # Cache sfa, sfb0, sfb1 ONCE per kp=128 in registers (reused across both halves!)
                sfa = lds32(sc_rd_addr + sSA_rel)
                sfb0 = lds32(sc_rd_addr + sSB_rel)
                sfb1 = lds32(sc_rd_addr + sSB_rel + cutlass.Uint32(32))

                if kp_next < num_kp:
                    if has_a_load:
                        cp_async16(ab_f + s_row_off, gA_p, ga_valid)
                    cp_async16(ab_f + cutlass.Uint32(1024) + s_row_off, gB_p0, cutlass.Int32(16))
                    cp_async16(ab_f + cutlass.Uint32(3072) + s_row_off, gB_p1, cutlass.Int32(16))
                    if has_scale:
                        cp_async4_ca(sc_wr_addr + sS_rel, gS_p, sc_valid)
                        gS_p = gS_p + gS_step
                    cute.arch.cp_async_commit_group()
                    gA_p = gA_p + step64
                    gB_p0 = gB_p0 + step64
                    gB_p1 = gB_p1 + step64

                _decode_compute_stage(ab_e, ldA_off0, ldB_off0, sfa, sfb0, sfb1, acc, 0, 1)

                if kp_next < num_kp:
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()

                if kp_next < num_kp:
                    if has_a_load:
                        cp_async16(ab_e + s_row_off, gA_p, ga_valid)
                    cp_async16(ab_e + cutlass.Uint32(1024) + s_row_off, gB_p0, cutlass.Int32(16))
                    cp_async16(ab_e + cutlass.Uint32(3072) + s_row_off, gB_p1, cutlass.Int32(16))
                    cute.arch.cp_async_commit_group()
                    gA_p = gA_p + step64
                    gB_p0 = gB_p0 + step64
                    gB_p1 = gB_p1 + step64

                _decode_compute_stage(ab_o, ldA_off0, ldB_off0, sfa, sfb0, sfb1, acc, 2, 3)

                # Rotate 3 stage pointers (ab_f -> ab_e, ab_e -> ab_o, ab_o -> ab_f) and swap scale slots
                tmp_ab = ab_e
                ab_e = ab_f
                ab_f = ab_o
                ab_o = tmp_ab
                tmp_sc = sc_rd_addr
                sc_rd_addr = sc_wr_addr
                sc_wr_addr = tmp_sc

                if kp_next < num_kp:
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.barrier()
                kp = kp_next

            # --- Epilogue ---
            r_in0 = m_tile_base + m_r0
            r_in1 = m_tile_base + m_r1

            if cutlass.const_expr(EPI == 0):
                n_u32 = N >> cutlass.Int32(1)
                row0_off = (row_base + cutlass.Int64(r_in0)) * cutlass.Int64(n_u32)
                row1_off = (row_base + cutlass.Int64(r_in1)) * cutlass.Int64(n_u32)
                col_base_u32 = (n_tile_base + n_w_base) >> cutlass.Int32(1)
                for ni in cutlass.range_constexpr(2):
                    c_u32 = col_base_u32 + cutlass.Int32(ni * 4) + tid
                    if r_in0 < rows_valid:
                        D_u32[row0_off + cutlass.Int64(c_u32)] = f32x2_to_bf16x2(acc[ni, 0], acc[ni, 1])
                    if r_in1 < rows_valid:
                        D_u32[row1_off + cutlass.Int64(c_u32)] = f32x2_to_bf16x2(acc[ni, 2], acc[ni, 3])

            if cutlass.const_expr(EPI == 1):
                sd_base = cutlass.Int64(0)
                sd_stride = cutlass.Int64(0)
                if is_compact != cutlass.Int32(0):
                    sd_base = row_base
                    sd_stride = cutlass.Int64(act_rows)
                else:
                    sd_base = cutlass.Int64(g) * cutlass.Int64(num_kp_out) * cutlass.Int64(m_cap)
                    sd_stride = cutlass.Int64(m_cap)
                s_amax_base = smem_base + cutlass.Uint32(_DEC_AMAX_BASE)
                g0_2 = f32x2_to_bf16x2(acc[0, 0], acc[1, 0])
                u0_2 = f32x2_to_bf16x2(acc[0, 1], acc[1, 1])
                h0_a, h0_b = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g0_2, u0_2))
                ax0 = fmax_f32(fabs_f32(h0_a), fabs_f32(h0_b))
                ax0 = fmax_f32(ax0, shfl_bfly_f32(ax0, cutlass.Int32(2)))
                ax0 = fmax_f32(ax0, shfl_bfly_f32(ax0, cutlass.Int32(1)))

                g1_2 = f32x2_to_bf16x2(acc[0, 2], acc[1, 2])
                u1_2 = f32x2_to_bf16x2(acc[0, 3], acc[1, 3])
                h1_a, h1_b = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g1_2, u1_2))
                ax1 = fmax_f32(fabs_f32(h1_a), fabs_f32(h1_b))
                ax1 = fmax_f32(ax1, shfl_bfly_f32(ax1, cutlass.Int32(2)))
                ax1 = fmax_f32(ax1, shfl_bfly_f32(ax1, cutlass.Int32(1)))

                if tid == cutlass.Int32(0):
                    sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(4)) + group) << cutlass.Int32(2)), ax0)
                    sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(4)) + group + cutlass.Int32(8)) << cutlass.Int32(2)), ax1)
                cute.arch.barrier()

                g_b = cutlass.Uint32(group << cutlass.Int32(2))
                amax0 = fmax_f32(
                    fmax_f32(lds_f32(s_amax_base + g_b), lds_f32(s_amax_base + cutlass.Uint32(64) + g_b)),
                    fmax_f32(lds_f32(s_amax_base + cutlass.Uint32(128) + g_b), lds_f32(s_amax_base + cutlass.Uint32(192) + g_b)),
                )
                amax0 = fmax_f32(amax0, cutlass.Float32(1e-10))
                qs0, byte0, _ = e8m0_from_amax_ue8m0(amax0)

                g_b1 = cutlass.Uint32((group + cutlass.Int32(8)) << cutlass.Int32(2))
                amax1 = fmax_f32(
                    fmax_f32(lds_f32(s_amax_base + g_b1), lds_f32(s_amax_base + cutlass.Uint32(64) + g_b1)),
                    fmax_f32(lds_f32(s_amax_base + cutlass.Uint32(128) + g_b1), lds_f32(s_amax_base + cutlass.Uint32(192) + g_b1)),
                )
                amax1 = fmax_f32(amax1, cutlass.Float32(1e-10))
                qs1, byte1, _ = e8m0_from_amax_ue8m0(amax1)

                base_lane = lane & cutlass.Int32(~3)
                j_blk = n_tile_base >> cutlass.Int32(1)
                j_blk_u32 = (j_blk >> cutlass.Int32(2)) + (wn << cutlass.Int32(1))
                blk_idx = j_blk >> cutlass.Int32(5)
                kp_out = blk_idx >> cutlass.Int32(2)
                byte_in_w = blk_idx & cutlass.Int32(3)

                q0_pack = fp8x4_from_scaled_f32(h0_a, h0_b, cutlass.Float32(0.0), cutlass.Float32(0.0), qs0)
                x0 = shfl_idx_u32(q0_pack, base_lane)
                x1 = shfl_idx_u32(q0_pack, base_lane + cutlass.Int32(1))
                x2 = shfl_idx_u32(q0_pack, base_lane + cutlass.Int32(2))
                x3 = shfl_idx_u32(q0_pack, base_lane + cutlass.Int32(3))
                if r_in0 < rows_valid:
                    dq_off0 = (row_base + cutlass.Int64(r_in0)) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64(j_blk_u32)
                    if tid == cutlass.Int32(0):
                        w_lo0 = (
                            (x0 & cutlass.Uint32(0xFF))
                            | ((x1 & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
                            | ((x2 & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
                            | ((x3 & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
                        )
                        D_u32[dq_off0] = w_lo0
                        if wn == cutlass.Int32(0):
                            word0 = sd_base + cutlass.Int64(kp_out) * sd_stride + cutlass.Int64(r_in0)
                            SD_u8[(word0 << cutlass.Int64(2)) + cutlass.Int64(byte_in_w)] = cutlass.Uint8(byte0)
                    if tid == cutlass.Int32(1):
                        w_hi0 = (
                            ((x0 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF))
                            | (((x1 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
                            | (((x2 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
                            | (((x3 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
                        )
                        D_u32[dq_off0 + cutlass.Int64(1)] = w_hi0

                q1_pack = fp8x4_from_scaled_f32(h1_a, h1_b, cutlass.Float32(0.0), cutlass.Float32(0.0), qs1)
                y0 = shfl_idx_u32(q1_pack, base_lane)
                y1 = shfl_idx_u32(q1_pack, base_lane + cutlass.Int32(1))
                y2 = shfl_idx_u32(q1_pack, base_lane + cutlass.Int32(2))
                y3 = shfl_idx_u32(q1_pack, base_lane + cutlass.Int32(3))
                if r_in1 < rows_valid:
                    dq_off1 = (row_base + cutlass.Int64(r_in1)) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64(j_blk_u32)
                    if tid == cutlass.Int32(0):
                        w_lo1 = (
                            (y0 & cutlass.Uint32(0xFF))
                            | ((y1 & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
                            | ((y2 & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
                            | ((y3 & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
                        )
                        D_u32[dq_off1] = w_lo1
                        if wn == cutlass.Int32(0):
                            word1 = sd_base + cutlass.Int64(kp_out) * sd_stride + cutlass.Int64(r_in1)
                            SD_u8[(word1 << cutlass.Int64(2)) + cutlass.Int64(byte_in_w)] = cutlass.Uint8(byte1)
                    if tid == cutlass.Int32(1):
                        w_hi1 = (
                            ((y0 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF))
                            | (((y1 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
                            | (((y2 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
                            | (((y3 >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
                        )
                        D_u32[dq_off1 + cutlass.Int64(1)] = w_hi1

            if cutlass.const_expr(EPI == 2):
                tok0 = cutlass.Int32(-1)
                w0 = cutlass.Float32(0.0)
                if r_in0 < rows_valid:
                    slot0 = row_base + cutlass.Int64(r_in0)
                    tok0 = row_map[slot0]
                    w0 = weight_of_slot[slot0]
                tok1 = cutlass.Int32(-1)
                w1 = cutlass.Float32(0.0)
                if r_in1 < rows_valid:
                    slot1 = row_base + cutlass.Int64(r_in1)
                    tok1 = row_map[slot1]
                    w1 = weight_of_slot[slot1]

                out_row0 = cutlass.Int64(tok0) * cutlass.Int64(N)
                out_row1 = cutlass.Int64(tok1) * cutlass.Int64(N)
                c_base = n_tile_base + n_w_base + (tid << cutlass.Int32(1))
                is_even_tid = (tid & cutlass.Int32(1)) == cutlass.Int32(0)

                for ni in cutlass.range_constexpr(2):
                    c0 = c_base + cutlass.Int32(ni * 8)
                    v0, v1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(acc[ni, 0], acc[ni, 1]))
                    p0, p1 = mul_rn_f32x2(w0, w0, v0, v1)
                    lo0 = f32x2_to_bf16x2(p0, p1)
                    hi0 = _shfl_bfly_u32(lo0, cutlass.Int32(1))
                    if is_even_tid:
                        if r_in0 < rows_valid:
                            if tok0 >= cutlass.Int32(0):
                                _red_v2_bf16x2(out_u16.iterator + out_row0 + cutlass.Int64(c0), lo0, hi0)

                    v2, v3 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(acc[ni, 2], acc[ni, 3]))
                    p2, p3 = mul_rn_f32x2(w1, w1, v2, v3)
                    lo1 = f32x2_to_bf16x2(p2, p3)
                    hi1 = _shfl_bfly_u32(lo1, cutlass.Int32(1))
                    if is_even_tid:
                        if r_in1 < rows_valid:
                            if tok1 >= cutlass.Int32(0):
                                _red_v2_bf16x2(out_u16.iterator + out_row1 + cutlass.Int64(c0), lo1, hi1)

            cute.arch.barrier()
            tile_id = tile_id + gdim


# =============================================================================
# Ultra-Fast Small-M (m_cap <= 4) Swap-AB K-Split Decode Kernel (KW=8, 256 thr)
# 8-step register weight prefetch ring + deferred scale shifts, MTILE=4, CB=128
# (K<=4096 resident), SMEM-cached active expert metadata (blk0 + rows_valid),
# contiguous per-CTA tile partitioning for same-expert activation reuse.
# Identical deterministic wk=0..7 order across all 3 epilogues (0-ULP SwiGLU)!
# =============================================================================

@cute.jit
def _compact_active_groups_m8(
    s_active_g: cute.Tensor,
    s_active_meta: cute.Tensor,
    s_n_active: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    max_rows: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    tidx: cutlass.Int32,
):
    """Warp-ballot compact active experts and cache (row_base_packed << 4) | rows_valid in SMEM."""
    if tidx < cutlass.Int32(32):
        lane = tidx
        lt_mask = _lanemask_lt()
        n_active = cutlass.Int32(0)
        chunk = cutlass.Int32(0)
        while chunk < num_groups:
            s = chunk + lane
            active = cutlass.Int32(0)
            g = cutlass.Int32(0)
            c = cutlass.Int32(0)
            if s < num_groups:
                g = s
                if perm_stride != cutlass.Int32(1):
                    g = (s * perm_stride) % num_groups
                c = masked_m[g]
                if c > max_rows:
                    c = max_rows
                if c > cutlass.Int32(0):
                    active = cutlass.Int32(1)
            mask = _ballot_sync(active)
            if active != cutlass.Int32(0):
                rank = _popc_u32(mask & lt_mask)
                slot = n_active + rank
                s_active_g[slot] = cutlass.Uint16(g)
                rb_hi = g * m_cap
                if is_compact != cutlass.Int32(0):
                    rb_hi = blk0[g]
                s_active_meta[slot] = (rb_hi << cutlass.Int32(4)) | c
            n_active = n_active + _popc_u32(mask)
            chunk = chunk + cutlass.Int32(32)
        if lane == cutlass.Int32(0):
            s_n_active[0] = n_active
    cute.arch.barrier()


@cute.jit
def _stage_x_m8(
    A_u32: cute.Tensor,
    SA_u32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    g_expert: cutlass.Int32,
    row_base: cutlass.Int64,
    num_kp: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    is_compact: cutlass.Int32,
    rows_valid: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    tidx: cutlass.Int32,
):
    """Stage live activation rows (1..4) + UE8M0 scales via division-free async cp.async."""
    gA_base = cutlass.Uint64(A_u32.iterator.toint())
    gSA_base = cutlass.Uint64(SA_u32.iterator.toint())
    sa_base = cutlass.Int64(0)
    sa_stride = cutlass.Int64(0)
    if is_compact != cutlass.Int32(0):
        sa_base = row_base
        sa_stride = cutlass.Int64(act_rows)
    else:
        sa_base = cutlass.Int64(g_expert) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap)
        sa_stride = cutlass.Int64(m_cap)

    units_per_row = nbc << cutlass.Int32(1)   # <= 256 (for CB=128)
    wpr = nbc >> cutlass.Int32(2)             # <= 32
    kp0 = chunk_b0 >> cutlass.Int32(2)
    k_b0_bytes = cutlass.Int64(chunk_b0 << cutlass.Int32(5))

    if rows_valid == cutlass.Int32(1):
        # Fast M=1 path: all 256 threads cooperate in 1 shot, zero loop, zero div/mod!
        if tidx < units_per_row:
            g_a = gA_base + cutlass.Uint64(row_base * cutlass.Int64(K) + k_b0_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
            cp_async16(xs_q_base + cutlass.Uint32(tidx << cutlass.Int32(4)), g_a, cutlass.Int32(16))
        if tidx < wpr:
            g_sa = gSA_base + cutlass.Uint64((sa_base + cutlass.Int64(kp0 + tidx) * sa_stride) << cutlass.Int64(2))
            cp_async4_ca(xs_b_base + cutlass.Uint32(tidx << cutlass.Int32(2)), g_sa, cutlass.Int32(4))
    else:
        # Rows 1..4: 64 threads (2 warps) per row -> zero div/mod, 100% warp-uniform!
        mr = tidx >> cutlass.Int32(6)         # 0..3
        t_in_r = tidx & cutlass.Int32(63)     # 0..63
        if mr < rows_valid:
            row_g_base = (row_base + cutlass.Int64(mr)) * cutlass.Int64(K) + k_b0_bytes
            row_s_base = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(_M8_RS))
            u = t_in_r
            while u < units_per_row:
                cp_async16(row_s_base + cutlass.Uint32(u << cutlass.Int32(4)), gA_base + cutlass.Uint64(row_g_base + cutlass.Int64(u << cutlass.Int32(4))), cutlass.Int32(16))
                u = u + cutlass.Int32(64)
            if t_in_r < wpr:
                g_sa = gSA_base + cutlass.Uint64((sa_base + cutlass.Int64(kp0 + t_in_r) * sa_stride + cutlass.Int64(mr)) << cutlass.Int64(2))
                s_sa = xs_b_base + cutlass.Uint32(mr * cutlass.Int32(_M8_CB) + (t_in_r << cutlass.Int32(2)))
                cp_async4_ca(s_sa, g_sa, cutlass.Int32(4))

    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()


@cute.jit
def _m8_rt1_chunk_mma(
    W_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    g_expert: cutlass.Int32,
    n_tile_base: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    num_kp: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    """KW=8 RT=1 (BN=16) Swap-AB MMA with 8-step register weight prefetch ring + deferred scale shifts."""
    lg = lane >> cutlass.Int32(2)
    lg_x = lg & cutlass.Int32(3)
    tig = lane & cutlass.Int32(3)
    srow = lg + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))

    b_rem = nbc - wk
    j_valid = cutlass.Int32(0)
    if b_rem > cutlass.Int32(0):
        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

    if j_valid > cutlass.Int32(0):
        gW_base = cutlass.Uint64(W_u32.iterator.toint())
        gSW_base = cutlass.Uint64(SW_u32.iterator.toint())
        w_row_base = cutlass.Int64(g_expert) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
        w_ptr = gW_base + cutlass.Uint64(
            (w_row_base + cutlass.Int64(lg)) * cutlass.Int64(K)
            + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
            + cutlass.Int64(tig << cutlass.Int32(3))
        )
        sw_group_base = cutlass.Int64(g_expert) * cutlass.Int64(num_kp) * cutlass.Int64(N)
        kp_start = (chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))
        sw_ptr = gSW_base + cutlass.Uint64(
            (sw_group_base + cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n_tile_base + srow)) << cutlass.Int64(2)
        )
        w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(K))
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))  # 2 * N * 4 bytes

        xq_ptr = xs_q_base + cutlass.Uint32(lg_x * cutlass.Int32(_M8_RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(lg_x * cutlass.Int32(_M8_CB) + wk)

        ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
        ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
        ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
        ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
        rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
        ra0.fill(0)
        ra1.fill(0)
        ra2.fill(0)
        ra3.fill(0)
        rws.fill(0)

        # Prologue: issue up to 8 weight steps back-to-back (sequential sw_ptr avoids 8 live 64-bit ptrs!)
        for u in cutlass.range_constexpr(8):
            if cutlass.Int32(u) < j_valid:
                wp = w_ptr + cutlass.Uint64(u * 256)
                v0, v2 = ldg64_nc_noalloc(wp)
                v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                ra0[u] = v0
                ra1[u] = v1
                ra2[u] = v2
                ra3[u] = v3
                rws[u] = ldg32_nc(sw_ptr)
            sw_ptr = sw_ptr + sw_step_j

        w_ptr = w_ptr + cutlass.Uint64(2048)

        # Steady-state branchless 8-step ring
        jj = cutlass.Int32(0)
        while jj + cutlass.Int32(16) <= j_valid:
            for u in cutlass.range_constexpr(8):
                a0 = ra0[u]
                a1 = ra1[u]
                a2 = ra2[u]
                a3 = ra3[u]
                s_raw = rws[u]

                wp = w_ptr + cutlass.Uint64(u * 256)
                v0, v2 = ldg64_nc_noalloc(wp)
                v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                ra0[u] = v0
                ra1[u] = v1
                ra2[u] = v2
                ra3[u] = v3
                rws[u] = ldg32_nc(sw_ptr)
                sw_ptr = sw_ptr + sw_step_j

                b0, b1 = lds64(xq_ptr + cutlass.Uint32(u * 256))
                bs = lds8(xb_ptr + cutlass.Uint32(u * 8))

                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[0], acc[1], acc[2], acc[3],
                    a0, a1, a2, a3, b0, b1, s_raw >> shift, bs, 0, 0,
                )
                acc[0] = r0
                acc[1] = r1
                acc[2] = r2
                acc[3] = r3

            w_ptr = w_ptr + cutlass.Uint64(2048)
            xq_ptr = xq_ptr + cutlass.Uint32(2048)
            xb_ptr = xb_ptr + cutlass.Uint32(64)
            jj = jj + cutlass.Int32(8)

        # Tail loop (consumes remaining 1..15 steps)
        while jj < j_valid:
            for u in cutlass.range_constexpr(8):
                if jj + cutlass.Int32(u) < j_valid:
                    a0 = ra0[u]
                    a1 = ra1[u]
                    a2 = ra2[u]
                    a3 = ra3[u]
                    s_raw = rws[u]

                    if jj + cutlass.Int32(8 + u) < j_valid:
                        wp = w_ptr + cutlass.Uint64(u * 256)
                        v0, v2 = ldg64_nc_noalloc(wp)
                        v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                        ra0[u] = v0
                        ra1[u] = v1
                        ra2[u] = v2
                        ra3[u] = v3
                        rws[u] = ldg32_nc(sw_ptr)

                    b0, b1 = lds64(xq_ptr + cutlass.Uint32(u * 256))
                    bs = lds8(xb_ptr + cutlass.Uint32(u * 8))

                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                        acc[0], acc[1], acc[2], acc[3],
                        a0, a1, a2, a3, b0, b1, s_raw >> shift, bs, 0, 0,
                    )
                    acc[0] = r0
                    acc[1] = r1
                    acc[2] = r2
                    acc[3] = r3
                sw_ptr = sw_ptr + sw_step_j

            w_ptr = w_ptr + cutlass.Uint64(2048)
            xq_ptr = xq_ptr + cutlass.Uint32(2048)
            xb_ptr = xb_ptr + cutlass.Uint32(64)
            jj = jj + cutlass.Int32(8)


@cute.jit
def _m8_rt4_chunk_mma(
    W_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    g_expert: cutlass.Int32,
    n_tile_base: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    num_kp: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    """KW=8 RT=4 (BN=64 = 32 INTER cols) Swap-AB MMA with 4-tile (12-load) prefetch ring."""
    lg = lane >> cutlass.Int32(2)
    lg_x = lg & cutlass.Int32(3)
    tig = lane & cutlass.Int32(3)
    srow = lg + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))

    b_rem = nbc - wk
    j_valid = cutlass.Int32(0)
    if b_rem > cutlass.Int32(0):
        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

    if j_valid > cutlass.Int32(0):
        gW_base = cutlass.Uint64(W_u32.iterator.toint())
        gSW_base = cutlass.Uint64(SW_u32.iterator.toint())
        w_row_base = cutlass.Int64(g_expert) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
        w_ptr = gW_base + cutlass.Uint64(
            (w_row_base + cutlass.Int64(lg)) * cutlass.Int64(K)
            + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
            + cutlass.Int64(tig << cutlass.Int32(3))
        )
        sw_group_base = cutlass.Int64(g_expert) * cutlass.Int64(num_kp) * cutlass.Int64(N)
        kp_start = (chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))
        sw_ptr = gSW_base + cutlass.Uint64(
            (sw_group_base + cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n_tile_base + srow)) << cutlass.Int64(2)
        )
        w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(K))
        w_tile16 = w_row8 << cutlass.Uint64(1)
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))

        xq_ptr = xs_q_base + cutlass.Uint32(lg_x * cutlass.Int32(_M8_RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(lg_x * cutlass.Int32(_M8_CB) + wk)

        ra0 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
        ra1 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
        ra2 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
        ra3 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
        rws = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)

        # Prologue: issue all 4 weight tiles of jj=0 back-to-back (8 LDG64 + 4 LDG32 in flight!)
        wp_t = w_ptr
        for t in cutlass.range_constexpr(4):
            v0, v2 = ldg64_nc_noalloc(wp_t)
            v1, v3 = ldg64_nc_noalloc(wp_t + w_row8)
            ra0[t] = v0
            ra1[t] = v1
            ra2[t] = v2
            ra3[t] = v3
            rws[t] = ldg32_nc(sw_ptr + cutlass.Uint64(t * 64))
            wp_t = wp_t + w_tile16

        w_ptr = w_ptr + cutlass.Uint64(256)
        sw_ptr = sw_ptr + sw_step_j

        # Steady-state branchless 4-tile prefetch ring (12 loads in flight/warp, unroll=1 prevents live-range blowup!)
        j_last = j_valid - cutlass.Int32(1)
        for _ in cutlass.range(j_last, unroll=1):
            b0, b1 = lds64(xq_ptr)
            bs = lds8(xb_ptr)

            wp_t = w_ptr
            for t in cutlass.range_constexpr(4):
                a0 = ra0[t]
                a1 = ra1[t]
                a2 = ra2[t]
                a3 = ra3[t]
                s_raw = rws[t]

                v0, v2 = ldg64_nc_noalloc(wp_t)
                v1, v3 = ldg64_nc_noalloc(wp_t + w_row8)
                ra0[t] = v0
                ra1[t] = v1
                ra2[t] = v2
                ra3[t] = v3
                rws[t] = ldg32_nc(sw_ptr + cutlass.Uint64(t * 64))
                wp_t = wp_t + w_tile16

                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[t, 0], acc[t, 1], acc[t, 2], acc[t, 3],
                    a0, a1, a2, a3, b0, b1, s_raw >> shift, bs, 0, 0,
                )
                acc[t, 0] = r0
                acc[t, 1] = r1
                acc[t, 2] = r2
                acc[t, 3] = r3

            w_ptr = w_ptr + cutlass.Uint64(256)
            sw_ptr = sw_ptr + sw_step_j
            xq_ptr = xq_ptr + cutlass.Uint32(256)
            xb_ptr = xb_ptr + cutlass.Uint32(8)

        # Final jj step (consumes last 4 prefetched tiles)
        b0, b1 = lds64(xq_ptr)
        bs = lds8(xb_ptr)
        for t in cutlass.range_constexpr(4):
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[t, 0], acc[t, 1], acc[t, 2], acc[t, 3],
                ra0[t], ra1[t], ra2[t], ra3[t], b0, b1, rws[t] >> shift, bs, 0, 0,
            )
            acc[t, 0] = r0
            acc[t, 1] = r1
            acc[t, 2] = r2
            acc[t, 3] = r3


@cute.jit
def _moe_grouped_m8_body(
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    pdl: cutlass.Int32,
    EPI: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_active_g = smem.allocate_tensor(cutlass.Uint16, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_active_meta = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS,)), byte_alignment=16)
    s_n_active = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
    if cutlass.const_expr(EPI == 1):
        s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES_RT4,)), byte_alignment=16)
    else:
        s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES_RT1,)), byte_alignment=16)

    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())

    max_rows = m_cap
    if max_rows > cutlass.Int32(_M8_MTILE):
        max_rows = cutlass.Int32(_M8_MTILE)
    _compact_active_groups_m8(
        s_active_g, s_active_meta, s_n_active, masked_m, blk0,
        num_groups, m_cap, max_rows, is_compact, perm_stride, tidx,
    )

    n_active = s_n_active[0]
    if cutlass.const_expr(EPI == 1):
        num_n_tiles = N >> cutlass.Int32(6)   # BN=64 (RT=4 -> 32 INTER cols)
    else:
        num_n_tiles = N >> cutlass.Int32(4)   # BN=16 (RT=1)

    total_tiles = n_active * num_n_tiles
    if total_tiles > cutlass.Int32(0):
        # Contiguous per-CTA tile partitioning: maximizes same-expert g == last_g cache hits!
        q_tiles = total_tiles // gdim
        rem_tiles = total_tiles - q_tiles * gdim
        tile_id = cutlass.Int32(0)
        tile_end = cutlass.Int32(0)
        if bidx < rem_tiles:
            tile_id = bidx * (q_tiles + cutlass.Int32(1))
            tile_end = tile_id + q_tiles + cutlass.Int32(1)
        else:
            tile_id = bidx * q_tiles + rem_tiles
            tile_end = tile_id + q_tiles

        if tile_id < tile_end:
            wk = tidx >> cutlass.Int32(5)      # 0..7 (8 K-split warps)
            lane = tidx & cutlass.Int32(31)
            nb = K >> cutlass.Int32(5)
            num_kp = K >> cutlass.Int32(7)

            if cutlass.const_expr(EPI == 1):
                acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
            else:
                acc = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            last_g = cutlass.Int32(-1)

            while tile_id < tile_end:
                e_idx = tile_id // num_n_tiles
                n_tile = tile_id - e_idx * num_n_tiles
                g = cutlass.Int32(s_active_g[e_idx])

                if cutlass.const_expr(EPI == 1):
                    n_tile_base = n_tile << cutlass.Int32(6)
                else:
                    n_tile_base = n_tile << cutlass.Int32(4)

                acc.fill(0.0)

                # Unified K-chunk loop: 1 iteration for K <= 4096 (with same-expert activation cache!)
                chunk_b0 = cutlass.Int32(0)
                while chunk_b0 < nb:
                    rem = nb - chunk_b0
                    nbc = cutlass.Int32(_M8_CB)
                    if rem < nbc:
                        nbc = rem
                    need_stage = cutlass.Int32(1)
                    if nb <= cutlass.Int32(_M8_CB):
                        if g == last_g:
                            need_stage = cutlass.Int32(0)
                    if need_stage != cutlass.Int32(0):
                        meta_s = s_active_meta[e_idx]
                        rv_stage = meta_s & cutlass.Int32(15)
                        rb_stage = cutlass.Int64(meta_s >> cutlass.Int32(4))
                        if is_compact != cutlass.Int32(0):
                            rb_stage = rb_stage << cutlass.Int64(7)
                        _stage_x_m8(
                            A_u32, SA_u32, xs_q_base, xs_q_base + cutlass.Uint32(_M8_XQ_BYTES),
                            g, rb_stage, num_kp, m_cap, act_rows, is_compact, rv_stage, K,
                            chunk_b0, nbc, tidx,
                        )
                    if cutlass.const_expr(EPI == 1):
                        _m8_rt4_chunk_mma(
                            W_u32, SW_u32, xs_q_base, xs_q_base + cutlass.Uint32(_M8_XQ_BYTES), acc,
                            g, n_tile_base, N, K, num_kp, chunk_b0, nbc, wk, lane,
                        )
                    else:
                        _m8_rt1_chunk_mma(
                            W_u32, SW_u32, xs_q_base, xs_q_base + cutlass.Uint32(_M8_XQ_BYTES), acc,
                            g, n_tile_base, N, K, num_kp, chunk_b0, nbc, wk, lane,
                        )
                    next_b0 = chunk_b0 + cutlass.Int32(_M8_CB)
                    if next_b0 < nb:
                        cute.arch.barrier()
                    chunk_b0 = next_b0
                if nb <= cutlass.Int32(_M8_CB):
                    last_g = g

                # Unpack epilogue coordinates & metadata AFTER K-loop (minimizes live regs across MMA!)
                red_base = xs_q_base + cutlass.Uint32(_M8_XQ_BYTES + _M8_XB_BYTES)
                meta = s_active_meta[e_idx]
                rows_valid = meta & cutlass.Int32(15)
                row_base = cutlass.Int64(meta >> cutlass.Int32(4))
                if is_compact != cutlass.Int32(0):
                    row_base = row_base << cutlass.Int64(7)
                lg = lane >> cutlass.Int32(2)
                tig = lane & cutlass.Int32(3)
                col0 = tig << cutlass.Int32(1)
                col1 = col0 + cutlass.Int32(1)

                # Store live-row deterministic K-split partials into s_red (guarded by rows_valid <= 4!)
                if cutlass.const_expr(EPI == 1):
                    for t in cutlass.range_constexpr(4):
                        wt = (wk << cutlass.Int32(2)) + cutlass.Int32(t)
                        if col0 < rows_valid:
                            base_c0 = (wt * cutlass.Int32(_M8_MTILE) + col0) * cutlass.Int32(_M8_RED_STRIDE)
                            sts_f32(red_base + cutlass.Uint32((base_c0 + lg) << cutlass.Int32(2)), acc[t, 0])
                            sts_f32(red_base + cutlass.Uint32((base_c0 + lg + cutlass.Int32(8)) << cutlass.Int32(2)), acc[t, 2])
                        if col1 < rows_valid:
                            base_c1 = (wt * cutlass.Int32(_M8_MTILE) + col1) * cutlass.Int32(_M8_RED_STRIDE)
                            sts_f32(red_base + cutlass.Uint32((base_c1 + lg) << cutlass.Int32(2)), acc[t, 1])
                            sts_f32(red_base + cutlass.Uint32((base_c1 + lg + cutlass.Int32(8)) << cutlass.Int32(2)), acc[t, 3])
                else:
                    if col0 < rows_valid:
                        base_c0 = (wk * cutlass.Int32(_M8_MTILE) + col0) * cutlass.Int32(_M8_RED_STRIDE)
                        sts_f32(red_base + cutlass.Uint32((base_c0 + lg) << cutlass.Int32(2)), acc[0])
                        sts_f32(red_base + cutlass.Uint32((base_c0 + lg + cutlass.Int32(8)) << cutlass.Int32(2)), acc[2])
                    if col1 < rows_valid:
                        base_c1 = (wk * cutlass.Int32(_M8_MTILE) + col1) * cutlass.Int32(_M8_RED_STRIDE)
                        sts_f32(red_base + cutlass.Uint32((base_c1 + lg) << cutlass.Int32(2)), acc[1])
                        sts_f32(red_base + cutlass.Uint32((base_c1 + lg + cutlass.Int32(8)) << cutlass.Int32(2)), acc[3])
                cute.arch.barrier()

                # --- Deterministic wk=0..7 Reduction & Epilogue Store (0-ULP bit-exact!) ---
                if cutlass.const_expr(EPI == 0):
                    total_pairs = rows_valid << cutlass.Int32(3)   # 8 bf16x2 words per row (BN=16)
                    if tidx < total_pairs:
                        m = tidx >> cutlass.Int32(3)
                        c_pair = tidx & cutlass.Int32(7)
                        r16_even = c_pair << cutlass.Int32(1)
                        idx0 = m * cutlass.Int32(_M8_RED_STRIDE) + r16_even
                        u0, u1 = lds64(red_base + cutlass.Uint32(idx0 << cutlass.Int32(2)))
                        v0 = u32_as_float(u0)
                        v1 = u32_as_float(u1)
                        for wk2 in cutlass.range_constexpr(1, _M8_KW):
                            idx_w = (cutlass.Int32(wk2 * _M8_MTILE) + m) * cutlass.Int32(_M8_RED_STRIDE) + r16_even
                            uw0, uw1 = lds64(red_base + cutlass.Uint32(idx_w << cutlass.Int32(2)))
                            v0, v1 = add_rn_f32x2(v0, v1, u32_as_float(uw0), u32_as_float(uw1))
                        n_u32 = N >> cutlass.Int32(1)
                        out_idx = (row_base + cutlass.Int64(m)) * cutlass.Int64(n_u32) + cutlass.Int64((n_tile_base >> cutlass.Int32(1)) + c_pair)
                        D_u32[out_idx] = f32x2_to_bf16x2(v0, v1)

                if cutlass.const_expr(EPI == 1):
                    # Warps 0..3 = rows 0..3, 32 lanes = 32 INTER cols = 1 exact MXFP8 scale block!
                    r = wk
                    j = lane
                    if r < rows_valid:
                        inter = N >> cutlass.Int32(1)
                        num_kp_out = inter >> cutlass.Int32(7)
                        sd_base = cutlass.Int64(0)
                        sd_stride = cutlass.Int64(0)
                        if is_compact != cutlass.Int32(0):
                            sd_base = row_base
                            sd_stride = cutlass.Int64(act_rows)
                        else:
                            sd_base = cutlass.Int64(g) * cutlass.Int64(num_kp_out) * cutlass.Int64(m_cap)
                            sd_stride = cutlass.Int64(m_cap)

                        t = j >> cutlass.Int32(3)
                        r16_even = (j & cutlass.Int32(7)) << cutlass.Int32(1)
                        idx0 = (t * cutlass.Int32(_M8_MTILE) + r) * cutlass.Int32(_M8_RED_STRIDE) + r16_even
                        ug0, uu0 = lds64(red_base + cutlass.Uint32(idx0 << cutlass.Int32(2)))
                        vg = u32_as_float(ug0)
                        vu = u32_as_float(uu0)
                        for wk2 in cutlass.range_constexpr(1, _M8_KW):
                            idx_w = ((cutlass.Int32(wk2 * 4) + t) * cutlass.Int32(_M8_MTILE) + r) * cutlass.Int32(_M8_RED_STRIDE) + r16_even
                            ug_w, uu_w = lds64(red_base + cutlass.Uint32(idx_w << cutlass.Int32(2)))
                            vg, vu = add_rn_f32x2(vg, vu, u32_as_float(ug_w), u32_as_float(uu_w))

                        g_bf2 = f32x2_to_bf16x2(vg, vg)
                        u_bf2 = f32x2_to_bf16x2(vu, vu)
                        h, _ = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g_bf2, u_bf2))

                        amax = fmax_f32(reduce_max_32lanes(fabs_f32(h)), cutlass.Float32(1e-10))
                        qs, byte_v, _ = e8m0_from_amax_ue8m0(amax)
                        qb = cutlass.Uint32(fp8_from_float(mul_rn_f32(h, qs)))

                        b1 = shfl_down_u32(qb, cutlass.Int32(1))
                        b2 = shfl_down_u32(qb, cutlass.Int32(2))
                        b3 = shfl_down_u32(qb, cutlass.Int32(3))
                        if (j & cutlass.Int32(3)) == cutlass.Int32(0):
                            out_w = (
                                qb
                                | (b1 << cutlass.Uint32(8))
                                | (b2 << cutlass.Uint32(16))
                                | (b3 << cutlass.Uint32(24))
                            )
                            dq_off = (
                                (row_base + cutlass.Int64(r)) * cutlass.Int64(inter >> cutlass.Int32(2))
                                + cutlass.Int64((n_tile_base >> cutlass.Int32(3)) + (j >> cutlass.Int32(2)))
                            )
                            D_u32[dq_off] = out_w
                        if j == cutlass.Int32(0):
                            blk_idx = n_tile_base >> cutlass.Int32(6)
                            kp_out = blk_idx >> cutlass.Int32(2)
                            byte_in_w = blk_idx & cutlass.Int32(3)
                            word_idx = sd_base + cutlass.Int64(kp_out) * sd_stride + cutlass.Int64(r)
                            SD_u8[(word_idx << cutlass.Int64(2)) + cutlass.Int64(byte_in_w)] = cutlass.Uint8(byte_v)

                if cutlass.const_expr(EPI == 2):
                    total_quads = rows_valid << cutlass.Int32(2)   # 4 quads (16 bf16 cols) per row
                    if tidx < total_quads:
                        m = tidx >> cutlass.Int32(2)
                        q = tidx & cutlass.Int32(3)
                        slot = row_base + cutlass.Int64(m)
                        tok = row_map[slot]
                        if tok >= cutlass.Int32(0):
                            w = weight_of_slot[slot]
                            r16_0 = q << cutlass.Int32(2)
                            idx0 = m * cutlass.Int32(_M8_RED_STRIDE) + r16_0
                            u0, u1 = lds64(red_base + cutlass.Uint32(idx0 << cutlass.Int32(2)))
                            u2, u3 = lds64(red_base + cutlass.Uint32((idx0 + cutlass.Int32(2)) << cutlass.Int32(2)))
                            v0 = u32_as_float(u0)
                            v1 = u32_as_float(u1)
                            v2 = u32_as_float(u2)
                            v3 = u32_as_float(u3)
                            for wk2 in cutlass.range_constexpr(1, _M8_KW):
                                idx_w = (cutlass.Int32(wk2 * _M8_MTILE) + m) * cutlass.Int32(_M8_RED_STRIDE) + r16_0
                                uw0, uw1 = lds64(red_base + cutlass.Uint32(idx_w << cutlass.Int32(2)))
                                uw2, uw3 = lds64(red_base + cutlass.Uint32((idx_w + cutlass.Int32(2)) << cutlass.Int32(2)))
                                v0, v1 = add_rn_f32x2(v0, v1, u32_as_float(uw0), u32_as_float(uw1))
                                v2, v3 = add_rn_f32x2(v2, v3, u32_as_float(uw2), u32_as_float(uw3))
                            f0, f1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(v0, v1))
                            f2, f3 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(v2, v3))
                            p0, p1 = mul_rn_f32x2(w, w, f0, f1)
                            p2, p3 = mul_rn_f32x2(w, w, f2, f3)
                            lo = f32x2_to_bf16x2(p0, p1)
                            hi = f32x2_to_bf16x2(p2, p3)
                            c0 = n_tile_base + (q << cutlass.Int32(2))
                            _red_v2_bf16x2(out_u16.iterator + cutlass.Int64(tok) * cutlass.Int64(N) + cutlass.Int64(c0), lo, hi)

                tile_id = tile_id + cutlass.Int32(1)
                if tile_id < tile_end:
                    cute.arch.barrier()


# =============================================================================
# Helper to construct 2D/3D TMA descriptors for Prefill Entrypoints
# =============================================================================

@cute.jit
def _make_prefill_tma_layouts():
    sw = cute.make_swizzle(3, 4, 3)
    s_atom = cute.make_composed_layout(sw, 0, cute.make_layout((128, 128), stride=(128, 1)))
    s_staged = cute.make_composed_layout(sw, 0, cute.make_layout((128, 128, 2), stride=(128, 1, 16384)))
    return s_atom, s_staged


# =============================================================================
# Distinct @cute.kernel definitions & AOT Exported @cute.jit Entrypoints
# =============================================================================

@cute.kernel
def moe_grouped_masked_bf16_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, masked_m, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        0, 0,
    )


@cute.jit
def moe_grouped_masked_bf16_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_prefill_tma_layouts()
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    moe_grouped_masked_bf16_kernel(
        tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
        SA_u32, SW_u32, masked_m, D_u32,
        num_groups, m_cap, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[288, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=1,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_masked_swiglu_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, masked_m, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        1, 0,
    )


@cute.jit
def moe_grouped_masked_swiglu_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_prefill_tma_layouts()
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    moe_grouped_masked_swiglu_kernel(
        tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
        SA_u32, SW_u32, masked_m, DQ_u32, SD_u8,
        num_groups, m_cap, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[288, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=1,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_masked_combine_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor, out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, masked_m, SA_u32,
        SA_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        2, 0,
    )


@cute.jit
def moe_grouped_masked_combine_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_prefill_tma_layouts()
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    moe_grouped_masked_combine_kernel(
        tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
        SA_u32, SW_u32, masked_m, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[288, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=1,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_compact_bf16_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        0, 1,
    )


@cute.jit
def moe_grouped_compact_bf16_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_prefill_tma_layouts()
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    moe_grouped_compact_bf16_kernel(
        tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[288, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=1,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_compact_swiglu_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, SA_u32, SA_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        1, 1,
    )


@cute.jit
def moe_grouped_compact_swiglu_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_prefill_tma_layouts()
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    moe_grouped_compact_swiglu_kernel(
        tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[288, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=1,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_compact_combine_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, SA_u32,
        SA_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        2, 1,
    )


@cute.jit
def moe_grouped_compact_combine_sm120(
    A_u8: cute.Tensor,
    W_u8: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    s_atom, s_staged = _make_prefill_tma_layouts()
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, s_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, s_atom, (128, 128))
    moe_grouped_compact_combine_kernel(
        tma_a, mA_tma, tma_b, mB_tma, s_staged, s_staged,
        SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[288, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=1,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_bf16_decode_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_decode_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, D_u32,
        A_u32, masked_m, A_u32, A_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0,
    )


@cute.jit
def moe_grouped_bf16_decode_sm120(
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    moe_grouped_bf16_decode_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[128, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=4,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_swiglu_decode_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_decode_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, A_u32, A_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        1,
    )


@cute.jit
def moe_grouped_swiglu_decode_sm120(
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    moe_grouped_swiglu_decode_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[128, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=4,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_combine_decode_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_decode_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, A_u32,
        A_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        2,
    )


@cute.jit
def moe_grouped_combine_decode_sm120(
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    moe_grouped_combine_decode_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[128, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=4,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_bf16_m8_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_m8_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, D_u32,
        A_u32, masked_m, A_u32, A_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0,
    )


@cute.jit
def moe_grouped_bf16_m8_sm120(
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    D_u32: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    moe_grouped_bf16_m8_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_M8_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_swiglu_m8_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_m8_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, A_u32, A_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        1,
    )


@cute.jit
def moe_grouped_swiglu_m8_sm120(
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    moe_grouped_swiglu_m8_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_M8_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_combine_m8_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_m8_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, A_u32,
        A_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        2,
    )


@cute.jit
def moe_grouped_combine_m8_sm120(
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    masked_m: cute.Tensor,
    blk0: cute.Tensor,
    row_map: cute.Tensor,
    weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32,
    m_cap: cutlass.Int32,
    act_rows: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    moe_grouped_combine_m8_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_M8_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )
