"""SM120 (RTX 5090 / sm_120a) CuTe-DSL native grouped MXFP8 GEMM kernels (Phase 4).

Uses verified warp-level `mma_m16n8k32_mxf8_f32` from `kernels/common/mma_sm120.py`,
bit-exact Activation Contract v1 math from `kernels/common/quant_math.py`,
hardware `ldmatrix_x4` / `cp.async` / Blackwell dual-FP32 SIMD primitives from
`kernels/common/epilogue.py`, and PDL helpers from `kernels/common/sync.py`.

All kernels are AOT-compiled to .o/.cubin with --enable-tvm-ffi and
use_tvm_ffi_env_stream=True (zero runtime compilation, first-call CUDA-Graph safe).

Three tile architectures:
  - Prefill (m_cap > decode_gate): BM=64, BN=128, BK=64
      3-stage cp.async + async cp.async.ca scales + ldmatrix_x4,
      256 threads = 2x4 warps (32x32/warp), 1 barrier/stage, 2 CTAs/SM (~43 KB SMEM)
  - Decode (8 < m_cap <= decode_gate or low expected_m): BM=16, BN=64, BK=64
      3-stage cp.async + async cp.async.ca scales + ldmatrix_x4,
      128 threads = 1x4 warps (16x16/warp), 1 barrier/stage, 4 CTAs/SM (~20 KB SMEM)
  - Small-M Decode (m_cap <= 8): Swap-AB K-split (KW=4, deterministic wk=0..3 order)
      Zero weight SMEM, zero K-loop barriers, direct streaming ldg64_nc_noalloc weights,
      warp-ballot O(1) active-expert compaction, 1-shot activation staging in SMEM:
        * Plain / Combine: BN=32 (RT=2, 128 threads = 4 K-warps, ~24 KB SMEM, 4 CTAs/SM)
        * Fused SwiGLU:    BN=64 (2 N-halves x 4 K-warps x RT=2, 256 threads, ~29 KB SMEM, 3 CTAs/SM)
      All 3 m8 epilogues share the exact same KW=4 K-split order for 0-ULP bit-exact parity.

All three support:
  - Masked layout ([G, m_cap, K], SA [G, K/128, m_cap]) and Compact layout ([R, K], SA [1, K/128, R], blk0 [G+1])
  - Three epilogues: Plain BF16, Fused SwiGLU+MXFP8 quant (bit-exact with plain + silu_grouped pairwise),
    and Fused Weighted Combine (8-byte `red.global.add.noftz.v2.bf16x2` atomic scatter-add).
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    cp_async16,
    cp_async4_ca,
    ldg32_nc,
    ldg64_nc_noalloc,
    ldmatrix_x4,
    lds8,
    lds32,
    lds64,
    lds_f32,
    min_i32,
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
from kernels.common.sync import pdl_prologue

_MAX_GROUPS = 1024

# Prefill SMEM layout (BM=64, BN=128, BK=64, 3-stage cp.async, 2 scale slots)
_PRE_STAGE_BYTES = 12288       # 64*64 A (4096) + 128*64 B (8192)
_PRE_STAGE3_BYTES = 36864      # 3 * 12288
_PRE_SC_BASE = 36864           # 2 scale slots * (64 + 128) * 4 = 1536 B
_PRE_SC_STRIDE = 768
_PRE_AMAX_BASE = 38400         # 4 warps_n * 64 rows * 4 B = 1024 B (EPI == 1 only)
_PRE_SMEM_BYTES = 38400
_PRE_SMEM_BYTES_SWIGLU = 39424

# Decode SMEM layout (BM=16, BN=64, BK=64, 3-stage cp.async, 2 scale slots)
_DEC_STAGE_BYTES = 5120        # 16*64 A (1024) + 64*64 B (4096)
_DEC_STAGE3_BYTES = 15360      # 3 * 5120
_DEC_SC_BASE = 15360           # 2 scale slots * (16 + 64) * 4 = 640 B
_DEC_SC_STRIDE = 320
_DEC_AMAX_BASE = 16000         # 4 warps_n * 16 rows * 4 B = 256 B (EPI == 1 only)
_DEC_SMEM_BYTES = 16000
_DEC_SMEM_BYTES_SWIGLU = 16256

# Small-M (m_cap <= 8) Swap-AB K-split layout (KW=4, RT=2, CB=64 -> K<=2048 resident)
_M8_MTILE = 8
_M8_KW = 4
_M8_RT = 2
_M8_CB = 64                    # 64 * 32 = 2048 B K per resident chunk
_M8_RS = _M8_CB * 32 + 32      # 2080 B (% 128 == 32 -> bank-conflict-free lds64)
_M8_RED_STRIDE = 20            # 20 floats = 80 B (% 128 != 0 -> bank-conflict-free)
_M8_XQ_BYTES = _M8_MTILE * _M8_RS              # 16640 B
_M8_XB_BYTES = _M8_MTILE * _M8_CB              # 512 B
_M8_RED_BYTES_NH1 = _M8_KW * _M8_RT * _M8_MTILE * _M8_RED_STRIDE * 4      # 5120 B
_M8_RED_BYTES_NH2 = 2 * _M8_KW * _M8_RT * _M8_MTILE * _M8_RED_STRIDE * 4  # 10240 B
_M8_SMEM_BYTES_NH1 = _M8_XQ_BYTES + _M8_XB_BYTES + _M8_RED_BYTES_NH1      # 22272 B
_M8_SMEM_BYTES_NH2 = _M8_XQ_BYTES + _M8_XB_BYTES + _M8_RED_BYTES_NH2      # 27392 B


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
# Prefill Grouped MXFP8 Kernel (BM=64, BN=128, BK=64, 256 threads = 2x4 warps)
# 3-stage cp.async + async cp.async.ca scales + ldmatrix_x4 + 1 barrier/stage
# EPI: 0 = plain bf16, 1 = fused SwiGLU+MXFP8, 2 = fused weighted atomic combine
# COMPACT: 0 = masked layout, 1 = compact layout
# =============================================================================

@cute.jit
def _prefill_compute_stage(
    stage_base: cutlass.Uint32,
    sc_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sSA_rel: cutlass.Uint32,
    sSB_rel: cutlass.Uint32,
    acc: cute.Tensor,
    b_lo: int,
    b_hi: int,
):
    """Compute one BK=64 stage (2x4 warps = 32x32/warp = 16 mma_m16n8k32 via 8 ldmatrix_x4)."""
    sfa0 = lds32(sc_base + sSA_rel)
    sfa1 = lds32(sc_base + sSA_rel + cutlass.Uint32(64))

    # First k32 half (bytes 0..31 of BK=64)
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(stage_base + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(stage_base + ldA_off0 + cutlass.Uint32(1024))
    for np in cutlass.range_constexpr(2):
        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0 + cutlass.Uint32(np * 1024))
        sfb0 = lds32(sc_base + sSB_rel + cutlass.Uint32(np * 64))
        sfb1 = lds32(sc_base + sSB_rel + cutlass.Uint32(np * 64 + 32))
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
        sfb0 = lds32(sc_base + sSB_rel + cutlass.Uint32(np * 64))
        sfb1 = lds32(sc_base + sSB_rel + cutlass.Uint32(np * 64 + 32))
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
def _moe_grouped_prefill_body(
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
    s_tile_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    if cutlass.const_expr(EPI == 1):
        s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_PRE_SMEM_BYTES_SWIGLU,)), byte_alignment=16)
    else:
        s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_PRE_SMEM_BYTES,)), byte_alignment=16)
    smem_base = cutlass.Uint32(s_buf.iterator.toint())

    max_rows = m_cap
    if cutlass.const_expr(COMPACT == 1):
        max_rows = act_rows
    _build_tile_prefix(s_tile_off, masked_m, num_groups, max_rows, perm_stride, tidx, 256, 6, 63)

    total_m_tiles = s_tile_off[num_groups]
    num_n_tiles = N >> cutlass.Int32(7)
    total_tiles = total_m_tiles * num_n_tiles
    if total_tiles > cutlass.Int32(0):
        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        wm = warp_id >> cutlass.Int32(2)    # 0..1 (32 M-rows/warp)
        wn = warp_id & cutlass.Int32(3)     # 0..3 (32 N-cols/warp)
        group = lane >> cutlass.Int32(2)    # 0..7
        tid = lane & cutlass.Int32(3)       # 0..3

        # Tile-invariant SMEM offsets for cp.async and ldmatrix_x4
        t_row = tidx >> cutlass.Int32(2)
        t_chunk = tidx & cutlass.Int32(3)
        sw_c = t_chunk ^ ((t_row >> cutlass.Int32(1)) & cutlass.Int32(3))
        sA_off = cutlass.Uint32((t_row << cutlass.Int32(6)) + (sw_c << cutlass.Int32(4)))

        a_row0 = (wm << cutlass.Int32(5)) + (lane & cutlass.Int32(15))
        a_sw = (a_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
        a_c0 = (lane >> cutlass.Int32(4)) ^ a_sw
        ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(6)) + (a_c0 << cutlass.Int32(4)))

        b_row0 = (wn << cutlass.Int32(5)) + (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_sw = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
        b_c0 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ b_sw
        ldB_off0 = cutlass.Uint32(4096 + (b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))

        la_row = (wm << cutlass.Int32(5)) + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        lb_row = (wn << cutlass.Int32(5)) + group
        sSA_rel = cutlass.Uint32(la_row << cutlass.Int32(2))
        sSB_rel = cutlass.Uint32(256 + (lb_row << cutlass.Int32(2)))

        # Warp-uniform scale staging: warps 0..1 -> sSA (0..63), warps 2..5 -> sSB (64..191), warps 6..7 idle
        has_scale = tidx < cutlass.Int32(192)
        sS_rel = cutlass.Uint32(tidx << cutlass.Int32(2))

        gA_base = cutlass.Uint64(A_u32.iterator.toint())
        gW_base = cutlass.Uint64(W_u32.iterator.toint())
        gSA_base = cutlass.Uint64(SA_u32.iterator.toint())
        gSW_base = cutlass.Uint64(SW_u32.iterator.toint())
        step64 = cutlass.Uint64(64)

        num_kp = K >> cutlass.Int32(7)
        inter = N >> cutlass.Int32(1)
        num_kp_out = inter >> cutlass.Int32(7)
        k_chunk_bytes = cutlass.Int64(t_chunk << cutlass.Int32(4))

        acc = cute.make_rmem_tensor(cute.make_layout((2, 4, 4)), cutlass.Float32)

        tile_id = bidx
        while tile_id < total_tiles:
            m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block)
            g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)

            rows_valid = masked_m[g]
            if rows_valid > max_rows:
                rows_valid = max_rows
            m_tile_base = m_tile_in_g << cutlass.Int32(6)
            n_tile_base = n_tile << cutlass.Int32(7)
            if cutlass.const_expr(COMPACT == 1):
                row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
            else:
                row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)

            acc.fill(0.0)

            # Per-tile global pointers (zero multiplies in K-loop)
            ga_r = m_tile_base + t_row
            ga_valid = cutlass.Int32(0)
            if ga_r < rows_valid:
                ga_valid = cutlass.Int32(16)
            ga_c = min_i32(ga_r, rows_valid - cutlass.Int32(1))

            w_tile_row_base = cutlass.Int64(g) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
            gA_p = gA_base + cutlass.Uint64((row_base + cutlass.Int64(ga_c)) * cutlass.Int64(K) + k_chunk_bytes)
            gB_p0 = gW_base + cutlass.Uint64((w_tile_row_base + cutlass.Int64(t_row)) * cutlass.Int64(K) + k_chunk_bytes)
            gB_p1 = gW_base + cutlass.Uint64((w_tile_row_base + cutlass.Int64(t_row + cutlass.Int32(64))) * cutlass.Int64(K) + k_chunk_bytes)

            gS_p = cutlass.Uint64(0)
            gS_step = cutlass.Uint64(0)
            sc_valid = cutlass.Int32(0)
            if tidx < cutlass.Int32(64):
                ms = m_tile_base + tidx
                if ms < rows_valid:
                    sc_valid = cutlass.Int32(4)
                ms_c = min_i32(ms, rows_valid - cutlass.Int32(1))
                if cutlass.const_expr(COMPACT == 1):
                    sa_base = row_base
                    sa_stride = cutlass.Int64(act_rows)
                else:
                    sa_base = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap)
                    sa_stride = cutlass.Int64(m_cap)
                gS_p = gSA_base + cutlass.Uint64((sa_base + cutlass.Int64(ms_c)) << cutlass.Int64(2))
                gS_step = cutlass.Uint64(sa_stride << cutlass.Int64(2))
            elif tidx < cutlass.Int32(192):
                ns = n_tile_base + (tidx - cutlass.Int32(64))
                sc_valid = cutlass.Int32(4)
                sw_base = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(N)
                gS_p = gSW_base + cutlass.Uint64((sw_base + cutlass.Int64(ns)) << cutlass.Int64(2))
                gS_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

            # 3-stage cp.async prologue: stage 0 (kp=0, h=0 + scales) and stage 1 (kp=0, h=1)
            cp_async16(smem_base + sA_off, gA_p, ga_valid)
            cp_async16(smem_base + sA_off + cutlass.Uint32(4096), gB_p0, cutlass.Int32(16))
            cp_async16(smem_base + sA_off + cutlass.Uint32(8192), gB_p1, cutlass.Int32(16))
            if has_scale:
                cp_async4_ca(smem_base + cutlass.Uint32(_PRE_SC_BASE) + sS_rel, gS_p, sc_valid)
                gS_p = gS_p + gS_step
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

            st1_addr = smem_base + cutlass.Uint32(_PRE_STAGE_BYTES)
            cp_async16(st1_addr + sA_off, gA_p, ga_valid)
            cp_async16(st1_addr + sA_off + cutlass.Uint32(4096), gB_p0, cutlass.Int32(16))
            cp_async16(st1_addr + sA_off + cutlass.Uint32(8192), gB_p1, cutlass.Int32(16))
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

            rd_off = cutlass.Uint32(0)
            wr_off = cutlass.Uint32(_PRE_STAGE_BYTES * 2)
            sc_rd = cutlass.Uint32(0)
            sc_wr = cutlass.Uint32(_PRE_SC_STRIDE)

            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()

            kp = cutlass.Int32(0)
            while kp < num_kp:
                kp_next = kp + cutlass.Int32(1)

                # --- Half 0: prefetch (kp_next, h=0 + scales) into wr_off while computing (kp, h=0) ---
                if kp_next < num_kp:
                    wr_base = smem_base + wr_off
                    cp_async16(wr_base + sA_off, gA_p, ga_valid)
                    cp_async16(wr_base + sA_off + cutlass.Uint32(4096), gB_p0, cutlass.Int32(16))
                    cp_async16(wr_base + sA_off + cutlass.Uint32(8192), gB_p1, cutlass.Int32(16))
                    if has_scale:
                        cp_async4_ca(smem_base + cutlass.Uint32(_PRE_SC_BASE) + sc_wr + sS_rel, gS_p, sc_valid)
                        gS_p = gS_p + gS_step
                    cute.arch.cp_async_commit_group()
                    gA_p = gA_p + step64
                    gB_p0 = gB_p0 + step64
                    gB_p1 = gB_p1 + step64
                    wr_off = wr_off + cutlass.Uint32(_PRE_STAGE_BYTES)
                    if wr_off >= cutlass.Uint32(_PRE_STAGE3_BYTES):
                        wr_off = cutlass.Uint32(0)

                _prefill_compute_stage(
                    smem_base + rd_off,
                    smem_base + cutlass.Uint32(_PRE_SC_BASE) + sc_rd,
                    ldA_off0, ldB_off0, sSA_rel, sSB_rel, acc, 0, 1,
                )
                rd_off = rd_off + cutlass.Uint32(_PRE_STAGE_BYTES)
                if rd_off >= cutlass.Uint32(_PRE_STAGE3_BYTES):
                    rd_off = cutlass.Uint32(0)

                if kp_next < num_kp:
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()

                # --- Half 1: prefetch (kp_next, h=1) into wr_off while computing (kp, h=1) ---
                if kp_next < num_kp:
                    wr_base = smem_base + wr_off
                    cp_async16(wr_base + sA_off, gA_p, ga_valid)
                    cp_async16(wr_base + sA_off + cutlass.Uint32(4096), gB_p0, cutlass.Int32(16))
                    cp_async16(wr_base + sA_off + cutlass.Uint32(8192), gB_p1, cutlass.Int32(16))
                    cute.arch.cp_async_commit_group()
                    gA_p = gA_p + step64
                    gB_p0 = gB_p0 + step64
                    gB_p1 = gB_p1 + step64
                    wr_off = wr_off + cutlass.Uint32(_PRE_STAGE_BYTES)
                    if wr_off >= cutlass.Uint32(_PRE_STAGE3_BYTES):
                        wr_off = cutlass.Uint32(0)

                _prefill_compute_stage(
                    smem_base + rd_off,
                    smem_base + cutlass.Uint32(_PRE_SC_BASE) + sc_rd,
                    ldA_off0, ldB_off0, sSA_rel, sSB_rel, acc, 2, 3,
                )
                rd_off = rd_off + cutlass.Uint32(_PRE_STAGE_BYTES)
                if rd_off >= cutlass.Uint32(_PRE_STAGE3_BYTES):
                    rd_off = cutlass.Uint32(0)
                sc_rd = sc_rd ^ cutlass.Uint32(_PRE_SC_STRIDE)
                sc_wr = sc_wr ^ cutlass.Uint32(_PRE_SC_STRIDE)

                if kp_next < num_kp:
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.barrier()
                kp = kp_next

            # --- Epilogue (2x4 warps: mi in 0..1, ni in 0..3) ---
            m_w_base = wm << cutlass.Int32(5)
            n_w_base = wn << cutlass.Int32(5)

            if cutlass.const_expr(EPI == 0):
                n_u32 = N >> cutlass.Int32(1)
                col_base_u32 = (n_tile_base + n_w_base) >> cutlass.Int32(1)
                for mi in cutlass.range_constexpr(2):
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
                # 2 adjacent wn warps (0&1, 2&3) cover 32 INTER cols = 1 MXFP8 scale block
                if cutlass.const_expr(COMPACT == 1):
                    sd_base = row_base
                    sd_stride = cutlass.Int64(act_rows)
                else:
                    sd_base = cutlass.Int64(g) * cutlass.Int64(num_kp_out) * cutlass.Int64(m_cap)
                    sd_stride = cutlass.Int64(m_cap)
                s_amax_base = smem_base + cutlass.Uint32(_PRE_AMAX_BASE)
                h_buf = cute.make_rmem_tensor(cute.make_layout((4, 4)), cutlass.Float32)
                ax_buf = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)

                for mi in cutlass.range_constexpr(2):
                    r_loc0 = m_w_base + cutlass.Int32(mi * 16) + group
                    r_loc1 = r_loc0 + cutlass.Int32(8)

                    # Row A (slots 0=gate, 1=up)
                    g01 = f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 1, 0])
                    u01 = f32x2_to_bf16x2(acc[mi, 0, 1], acc[mi, 1, 1])
                    ha0, ha1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g01, u01))
                    g23 = f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 3, 0])
                    u23 = f32x2_to_bf16x2(acc[mi, 2, 1], acc[mi, 3, 1])
                    ha2, ha3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g23, u23))
                    h_buf[2 * mi, 0] = ha0
                    h_buf[2 * mi, 1] = ha1
                    h_buf[2 * mi, 2] = ha2
                    h_buf[2 * mi, 3] = ha3
                    ax_a = fmax_f32(
                        fmax_f32(fabs_f32(ha0), fabs_f32(ha1)),
                        fmax_f32(fabs_f32(ha2), fabs_f32(ha3)),
                    )
                    ax_a = fmax_f32(ax_a, shfl_bfly_f32(ax_a, cutlass.Int32(2)))
                    ax_a = fmax_f32(ax_a, shfl_bfly_f32(ax_a, cutlass.Int32(1)))
                    ax_buf[2 * mi] = ax_a

                    # Row B (slots 2=gate, 3=up)
                    g01_b = f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 1, 2])
                    u01_b = f32x2_to_bf16x2(acc[mi, 0, 3], acc[mi, 1, 3])
                    hb0, hb1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g01_b, u01_b))
                    g23_b = f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 3, 2])
                    u23_b = f32x2_to_bf16x2(acc[mi, 2, 3], acc[mi, 3, 3])
                    hb2, hb3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g23_b, u23_b))
                    h_buf[2 * mi + 1, 0] = hb0
                    h_buf[2 * mi + 1, 1] = hb1
                    h_buf[2 * mi + 1, 2] = hb2
                    h_buf[2 * mi + 1, 3] = hb3
                    ax_b = fmax_f32(
                        fmax_f32(fabs_f32(hb0), fabs_f32(hb1)),
                        fmax_f32(fabs_f32(hb2), fabs_f32(hb3)),
                    )
                    ax_b = fmax_f32(ax_b, shfl_bfly_f32(ax_b, cutlass.Int32(2)))
                    ax_b = fmax_f32(ax_b, shfl_bfly_f32(ax_b, cutlass.Int32(1)))
                    ax_buf[2 * mi + 1] = ax_b

                    if tid == cutlass.Int32(0):
                        sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(6)) + r_loc0) << cutlass.Int32(2)), ax_a)
                        sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(6)) + r_loc1) << cutlass.Int32(2)), ax_b)

                cute.arch.barrier()
                partner_wn = wn ^ cutlass.Int32(1)
                for mi in cutlass.range_constexpr(2):
                    r_loc0 = m_w_base + cutlass.Int32(mi * 16) + group
                    r_loc1 = r_loc0 + cutlass.Int32(8)
                    pax0 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(6)) + r_loc0) << cutlass.Int32(2)))
                    pax1 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(6)) + r_loc1) << cutlass.Int32(2)))
                    _swiglu_prefill_quant_store_row(
                        h_buf[2 * mi, 0], h_buf[2 * mi, 1], h_buf[2 * mi, 2], h_buf[2 * mi, 3],
                        ax_buf[2 * mi], pax0, D_u32, SD_u8, row_base, sd_base, sd_stride,
                        m_tile_base + r_loc0, rows_valid, n_tile_base, wn, inter, lane, tid,
                    )
                    _swiglu_prefill_quant_store_row(
                        h_buf[2 * mi + 1, 0], h_buf[2 * mi + 1, 1], h_buf[2 * mi + 1, 2], h_buf[2 * mi + 1, 3],
                        ax_buf[2 * mi + 1], pax1, D_u32, SD_u8, row_base, sd_base, sd_stride,
                        m_tile_base + r_loc1, rows_valid, n_tile_base, wn, inter, lane, tid,
                    )

            if cutlass.const_expr(EPI == 2):
                c_base = n_tile_base + n_w_base + (tid << cutlass.Int32(1))
                is_even_tid = (tid & cutlass.Int32(1)) == cutlass.Int32(0)
                for mi in cutlass.range_constexpr(2):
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

            cute.arch.barrier()
            tile_id = tile_id + gdim


# =============================================================================
# Decode Grouped MXFP8 Kernel (BM=16, BN=64, BK=64, 128 threads = 1x4 warps)
# 3-stage cp.async + async cp.async.ca scales + ldmatrix_x4 + 1 barrier/stage
# Supports runtime is_compact (0=masked, 1=compact), 4 CTAs/SM (~20 KB SMEM)
# =============================================================================

@cute.jit
def _decode_compute_stage(
    stage_base: cutlass.Uint32,
    sc_base: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sSA_rel: cutlass.Uint32,
    sSB_rel: cutlass.Uint32,
    acc: cute.Tensor,
    b_lo: int,
    b_hi: int,
):
    """Compute one BK=64 stage (1x4 warps = 16x16/warp = 4 mma_m16n8k32 via 4 ldmatrix_x4)."""
    sfa = lds32(sc_base + sSA_rel)
    sfb0 = lds32(sc_base + sSB_rel)
    sfb1 = lds32(sc_base + sSB_rel + cutlass.Uint32(32))

    # First k32 half
    a0, a1, a2, a3 = ldmatrix_x4(stage_base + ldA_off0)
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + ldB_off0)
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, b_lo, b_lo,
    )
    acc[0, 0] = r0
    acc[0, 1] = r1
    acc[0, 2] = r2
    acc[0, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, b_lo, b_lo,
    )
    acc[1, 0] = r0
    acc[1, 1] = r1
    acc[1, 2] = r2
    acc[1, 3] = r3

    # Second k32 half
    a0, a1, a2, a3 = ldmatrix_x4(stage_base + (ldA_off0 ^ cutlass.Uint32(32)))
    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(stage_base + (ldB_off0 ^ cutlass.Uint32(32)))
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, b_hi, b_hi,
    )
    acc[0, 0] = r0
    acc[0, 1] = r1
    acc[0, 2] = r2
    acc[0, 3] = r3
    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, b_hi, b_hi,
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

        acc = cute.make_rmem_tensor(cute.make_layout((2, 4)), cutlass.Float32)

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

            # 3-stage cp.async prologue
            if has_a_load:
                cp_async16(smem_base + s_row_off, gA_p, ga_valid)
            cp_async16(smem_base + cutlass.Uint32(1024) + s_row_off, gB_p0, cutlass.Int32(16))
            cp_async16(smem_base + cutlass.Uint32(3072) + s_row_off, gB_p1, cutlass.Int32(16))
            if has_scale:
                cp_async4_ca(smem_base + cutlass.Uint32(_DEC_SC_BASE) + sS_rel, gS_p, sc_valid)
                gS_p = gS_p + gS_step
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

            st1_addr = smem_base + cutlass.Uint32(_DEC_STAGE_BYTES)
            if has_a_load:
                cp_async16(st1_addr + s_row_off, gA_p, ga_valid)
            cp_async16(st1_addr + cutlass.Uint32(1024) + s_row_off, gB_p0, cutlass.Int32(16))
            cp_async16(st1_addr + cutlass.Uint32(3072) + s_row_off, gB_p1, cutlass.Int32(16))
            cute.arch.cp_async_commit_group()
            gA_p = gA_p + step64
            gB_p0 = gB_p0 + step64
            gB_p1 = gB_p1 + step64

            rd_off = cutlass.Uint32(0)
            wr_off = cutlass.Uint32(_DEC_STAGE_BYTES * 2)
            sc_rd = cutlass.Uint32(0)
            sc_wr = cutlass.Uint32(_DEC_SC_STRIDE)

            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()

            kp = cutlass.Int32(0)
            while kp < num_kp:
                kp_next = kp + cutlass.Int32(1)

                if kp_next < num_kp:
                    wr_base = smem_base + wr_off
                    if has_a_load:
                        cp_async16(wr_base + s_row_off, gA_p, ga_valid)
                    cp_async16(wr_base + cutlass.Uint32(1024) + s_row_off, gB_p0, cutlass.Int32(16))
                    cp_async16(wr_base + cutlass.Uint32(3072) + s_row_off, gB_p1, cutlass.Int32(16))
                    if has_scale:
                        cp_async4_ca(smem_base + cutlass.Uint32(_DEC_SC_BASE) + sc_wr + sS_rel, gS_p, sc_valid)
                        gS_p = gS_p + gS_step
                    cute.arch.cp_async_commit_group()
                    gA_p = gA_p + step64
                    gB_p0 = gB_p0 + step64
                    gB_p1 = gB_p1 + step64
                    wr_off = wr_off + cutlass.Uint32(_DEC_STAGE_BYTES)
                    if wr_off >= cutlass.Uint32(_DEC_STAGE3_BYTES):
                        wr_off = cutlass.Uint32(0)

                _decode_compute_stage(
                    smem_base + rd_off,
                    smem_base + cutlass.Uint32(_DEC_SC_BASE) + sc_rd,
                    ldA_off0, ldB_off0, sSA_rel, sSB_rel, acc, 0, 1,
                )
                rd_off = rd_off + cutlass.Uint32(_DEC_STAGE_BYTES)
                if rd_off >= cutlass.Uint32(_DEC_STAGE3_BYTES):
                    rd_off = cutlass.Uint32(0)

                if kp_next < num_kp:
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()

                if kp_next < num_kp:
                    wr_base = smem_base + wr_off
                    if has_a_load:
                        cp_async16(wr_base + s_row_off, gA_p, ga_valid)
                    cp_async16(wr_base + cutlass.Uint32(1024) + s_row_off, gB_p0, cutlass.Int32(16))
                    cp_async16(wr_base + cutlass.Uint32(3072) + s_row_off, gB_p1, cutlass.Int32(16))
                    cute.arch.cp_async_commit_group()
                    gA_p = gA_p + step64
                    gB_p0 = gB_p0 + step64
                    gB_p1 = gB_p1 + step64
                    wr_off = wr_off + cutlass.Uint32(_DEC_STAGE_BYTES)
                    if wr_off >= cutlass.Uint32(_DEC_STAGE3_BYTES):
                        wr_off = cutlass.Uint32(0)

                _decode_compute_stage(
                    smem_base + rd_off,
                    smem_base + cutlass.Uint32(_DEC_SC_BASE) + sc_rd,
                    ldA_off0, ldB_off0, sSA_rel, sSB_rel, acc, 2, 3,
                )
                rd_off = rd_off + cutlass.Uint32(_DEC_STAGE_BYTES)
                if rd_off >= cutlass.Uint32(_DEC_STAGE3_BYTES):
                    rd_off = cutlass.Uint32(0)
                sc_rd = sc_rd ^ cutlass.Uint32(_DEC_SC_STRIDE)
                sc_wr = sc_wr ^ cutlass.Uint32(_DEC_SC_STRIDE)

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
# Ultra-Fast Small-M (m_cap <= 8) Swap-AB K-Split Decode Kernel (KW=4, RT=2)
# Zero weight SMEM, zero K-loop barriers, direct streaming ldg64_nc_noalloc,
# O(1) ballot-compacted active experts, 1-shot activation staging in SMEM.
# NH=1 (BN=32, 128 thr) for Plain/Combine; NH=2 (BN=64, 256 thr) for SwiGLU.
# Identical KW=4 deterministic accumulation order across all 3 epilogues!
# =============================================================================

@cute.jit
def _compact_active_groups(
    s_active_g: cute.Tensor,
    s_n_active: cute.Tensor,
    masked_m: cute.Tensor,
    num_groups: cutlass.Int32,
    max_rows: cutlass.Int32,
    perm_stride: cutlass.Int32,
    tidx: cutlass.Int32,
):
    """Warp-ballot compact active expert IDs (masked_m[g] > 0) into s_active_g[0..n_active-1]."""
    if tidx < cutlass.Int32(32):
        lane = tidx
        lt_mask = _lanemask_lt()
        n_active = cutlass.Int32(0)
        chunk = cutlass.Int32(0)
        while chunk < num_groups:
            s = chunk + lane
            active = cutlass.Int32(0)
            g = cutlass.Int32(0)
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
                s_active_g[n_active + rank] = cutlass.Uint16(g)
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
    B_THREADS: cutlass.Constexpr[int],
):
    """Stage only live activation rows (1..8) + UE8M0 scales via async cp.async."""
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

    units_per_row = nbc << cutlass.Int32(1)   # <= 128
    wpr = nbc >> cutlass.Int32(2)             # <= 16
    kp0 = chunk_b0 >> cutlass.Int32(2)
    k_b0_bytes = cutlass.Int64(chunk_b0 << cutlass.Int32(5))

    if rows_valid == cutlass.Int32(1):
        # Fast M=1 path: zero integer div/mod, 1-shot async load of 1 row + scales!
        if tidx < units_per_row:
            g_a = gA_base + cutlass.Uint64(row_base * cutlass.Int64(K) + k_b0_bytes + cutlass.Int64(tidx << cutlass.Int32(4)))
            cp_async16(xs_q_base + cutlass.Uint32(tidx << cutlass.Int32(4)), g_a, cutlass.Int32(16))
        if tidx < wpr:
            g_sa = gSA_base + cutlass.Uint64((sa_base + cutlass.Int64(kp0 + tidx) * sa_stride) << cutlass.Int64(2))
            cp_async4_ca(xs_b_base + cutlass.Uint32(tidx << cutlass.Int32(2)), g_sa, cutlass.Int32(4))
    else:
        total_units = rows_valid * units_per_row
        it = tidx
        while it < total_units:
            mr = it // units_per_row
            u = it - mr * units_per_row
            g_a = gA_base + cutlass.Uint64((row_base + cutlass.Int64(mr)) * cutlass.Int64(K) + k_b0_bytes + cutlass.Int64(u << cutlass.Int32(4)))
            s_a = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(_M8_RS) + (u << cutlass.Int32(4)))
            cp_async16(s_a, g_a, cutlass.Int32(16))
            it = it + cutlass.Int32(B_THREADS)

        total_words = rows_valid * wpr
        it_w = tidx
        while it_w < total_words:
            mr = it_w // wpr
            q = it_w - mr * wpr
            g_sa = gSA_base + cutlass.Uint64((sa_base + cutlass.Int64(kp0 + q) * sa_stride + cutlass.Int64(mr)) << cutlass.Int64(2))
            s_sa = xs_b_base + cutlass.Uint32(mr * cutlass.Int32(_M8_CB) + (q << cutlass.Int32(2)))
            cp_async4_ca(s_sa, g_sa, cutlass.Int32(4))
            it_w = it_w + cutlass.Int32(B_THREADS)

    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()


@cute.jit
def _m8_chunk_mma(
    W_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    g_expert: cutlass.Int32,
    n_half_base: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    num_kp: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    rows_valid: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Streaming Swap-AB MMA: direct ldg64_nc_noalloc weights (ping-pong RT=2) x SMEM activations."""
    lg = lane >> cutlass.Int32(2)      # 0..7
    tig = lane & cutlass.Int32(3)      # 0..3
    srow = lg + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    shift = cutlass.Uint32(wk << cutlass.Int32(3))
    row_active = lg < rows_valid

    b_rem = nbc - wk
    j_valid = cutlass.Int32(0)
    if b_rem > cutlass.Int32(0):
        j_valid = (b_rem + cutlass.Int32(3)) >> cutlass.Int32(2)

    if j_valid > cutlass.Int32(0):
        gW_base = cutlass.Uint64(W_u32.iterator.toint())
        gSW_base = cutlass.Uint64(SW_u32.iterator.toint())
        w_row_base = cutlass.Int64(g_expert) * cutlass.Int64(N) + cutlass.Int64(n_half_base)
        w_ptr = gW_base + cutlass.Uint64(
            (w_row_base + cutlass.Int64(lg)) * cutlass.Int64(K)
            + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
            + cutlass.Int64(tig << cutlass.Int32(3))
        )
        sw_group_base = cutlass.Int64(g_expert) * cutlass.Int64(num_kp) * cutlass.Int64(N)
        kp_start = chunk_b0 >> cutlass.Int32(2)
        sw_ptr = gSW_base + cutlass.Uint64(
            (sw_group_base + cutlass.Int64(kp_start) * cutlass.Int64(N) + cutlass.Int64(n_half_base + srow)) << cutlass.Int64(2)
        )
        w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(K))
        w_tile16 = w_row8 << cutlass.Uint64(1)
        w_step_j = cutlass.Uint64(128)
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))

        xq_ptr = xs_q_base + cutlass.Uint32(lg * cutlass.Int32(_M8_RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(lg * cutlass.Int32(_M8_CB) + wk)

        # Ping-pong preload (jj=0, tile 0)
        w0_a0, w0_a2 = ldg64_nc_noalloc(w_ptr)
        w0_a1, w0_a3 = ldg64_nc_noalloc(w_ptr + w_row8)
        ws0 = ldg32_nc(sw_ptr) >> shift

        jj = cutlass.Int32(0)
        while jj < j_valid:
            # Prefetch (jj, tile 1)
            w1_a0, w1_a2 = ldg64_nc_noalloc(w_ptr + w_tile16)
            w1_a1, w1_a3 = ldg64_nc_noalloc(w_ptr + w_tile16 + w_row8)
            ws1 = ldg32_nc(sw_ptr + cutlass.Uint64(64)) >> shift

            b0 = cutlass.Uint32(0)
            b1 = cutlass.Uint32(0)
            bs = cutlass.Uint32(0x7F)
            if row_active:
                b0, b1 = lds64(xq_ptr)
                bs = lds8(xb_ptr)

            # MMA tile 0
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                w0_a0, w0_a1, w0_a2, w0_a3, b0, b1, ws0, bs, 0, 0,
            )
            acc[0, 0] = r0
            acc[0, 1] = r1
            acc[0, 2] = r2
            acc[0, 3] = r3

            w_ptr = w_ptr + w_step_j
            sw_ptr = sw_ptr + sw_step_j
            xq_ptr = xq_ptr + cutlass.Uint32(128)
            xb_ptr = xb_ptr + cutlass.Uint32(4)
            jj_next = jj + cutlass.Int32(1)
            if jj_next < j_valid:
                w0_a0, w0_a2 = ldg64_nc_noalloc(w_ptr)
                w0_a1, w0_a3 = ldg64_nc_noalloc(w_ptr + w_row8)
                ws0 = ldg32_nc(sw_ptr) >> shift

            # MMA tile 1
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                w1_a0, w1_a1, w1_a2, w1_a3, b0, b1, ws1, bs, 0, 0,
            )
            acc[1, 0] = r0
            acc[1, 1] = r1
            acc[1, 2] = r2
            acc[1, 3] = r3
            jj = jj_next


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
    s_n_active = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
    if cutlass.const_expr(EPI == 1):
        s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES_NH2,)), byte_alignment=16)
    else:
        s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES_NH1,)), byte_alignment=16)

    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_XB_BYTES)

    max_rows = m_cap
    if max_rows > cutlass.Int32(_M8_MTILE):
        max_rows = cutlass.Int32(_M8_MTILE)
    _compact_active_groups(s_active_g, s_n_active, masked_m, num_groups, max_rows, perm_stride, tidx)

    n_active = s_n_active[0]
    if cutlass.const_expr(EPI == 1):
        num_n_tiles = N >> cutlass.Int32(6)   # BN=64
    else:
        num_n_tiles = N >> cutlass.Int32(5)   # BN=32

    total_tiles = n_active * num_n_tiles
    if total_tiles > cutlass.Int32(0):
        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        if cutlass.const_expr(EPI == 1):
            nh = warp_id >> cutlass.Int32(2)    # 0..1 (2 N-halves of 32 cols each = 64 cols)
            wk = warp_id & cutlass.Int32(3)     # 0..3 (4 K-split warps)
        else:
            nh = cutlass.Int32(0)
            wk = warp_id                        # 0..3 (4 K-split warps)

        nb = K >> cutlass.Int32(5)
        num_kp = K >> cutlass.Int32(7)

        lg = lane >> cutlass.Int32(2)
        tig = lane & cutlass.Int32(3)
        col0 = tig << cutlass.Int32(1)
        col1 = col0 + cutlass.Int32(1)

        acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4)), cutlass.Float32)
        last_g = cutlass.Int32(-1)

        tile_id = bidx
        while tile_id < total_tiles:
            e_idx, n_tile = _decode_tile_id(tile_id, num_n_tiles, n_active, group_block)
            g = cutlass.Int32(s_active_g[e_idx])

            rows_valid = masked_m[g]
            if rows_valid > max_rows:
                rows_valid = max_rows

            if cutlass.const_expr(EPI == 1):
                n_tile_base = n_tile << cutlass.Int32(6)
            else:
                n_tile_base = n_tile << cutlass.Int32(5)
            n_half_base = n_tile_base + (nh << cutlass.Int32(5))

            row_base = cutlass.Int64(0)
            if is_compact != cutlass.Int32(0):
                row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
            else:
                row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)

            acc.fill(0.0)

            # Unified K-chunk loop: 1 iteration for K <= 2048 (with same-expert activation cache)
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
                    if cutlass.const_expr(EPI == 1):
                        _stage_x_m8(
                            A_u32, SA_u32, xs_q_base, xs_b_base,
                            g, row_base, num_kp, m_cap, act_rows, is_compact, rows_valid, K,
                            chunk_b0, nbc, tidx, 256,
                        )
                    else:
                        _stage_x_m8(
                            A_u32, SA_u32, xs_q_base, xs_b_base,
                            g, row_base, num_kp, m_cap, act_rows, is_compact, rows_valid, K,
                            chunk_b0, nbc, tidx, 128,
                        )
                _m8_chunk_mma(
                    W_u32, SW_u32, xs_q_base, xs_b_base, acc,
                    g, n_half_base, N, K, num_kp, chunk_b0, nbc, rows_valid, wk, lane,
                )
                next_b0 = chunk_b0 + cutlass.Int32(_M8_CB)
                if next_b0 < nb:
                    cute.arch.barrier()
                chunk_b0 = next_b0
            if nb <= cutlass.Int32(_M8_CB):
                last_g = g

            # Store deterministic K-split partials into s_red
            for t in cutlass.range_constexpr(_M8_RT):
                if cutlass.const_expr(EPI == 1):
                    wt = (wk << cutlass.Int32(2)) + (nh << cutlass.Int32(1)) + cutlass.Int32(t)
                else:
                    wt = (wk << cutlass.Int32(1)) + cutlass.Int32(t)
                base_c0 = (wt * cutlass.Int32(_M8_MTILE) + col0) * cutlass.Int32(_M8_RED_STRIDE)
                base_c1 = (wt * cutlass.Int32(_M8_MTILE) + col1) * cutlass.Int32(_M8_RED_STRIDE)
                sts_f32(red_base + cutlass.Uint32((base_c0 + lg) << cutlass.Int32(2)), acc[t, 0])
                sts_f32(red_base + cutlass.Uint32((base_c1 + lg) << cutlass.Int32(2)), acc[t, 1])
                sts_f32(red_base + cutlass.Uint32((base_c0 + lg + cutlass.Int32(8)) << cutlass.Int32(2)), acc[t, 2])
                sts_f32(red_base + cutlass.Uint32((base_c1 + lg + cutlass.Int32(8)) << cutlass.Int32(2)), acc[t, 3])
            cute.arch.barrier()

            # --- Deterministic wk=0..3 Reduction & Epilogue Store ---
            if cutlass.const_expr(EPI == 0):
                total_pairs = rows_valid << cutlass.Int32(4)   # 16 bf16x2 words per row (BN=32)
                if tidx < total_pairs:
                    m = tidx >> cutlass.Int32(4)
                    c_pair = tidx & cutlass.Int32(15)
                    t = c_pair >> cutlass.Int32(3)
                    r16_even = (c_pair & cutlass.Int32(7)) << cutlass.Int32(1)
                    idx0 = (t * cutlass.Int32(_M8_MTILE) + m) * cutlass.Int32(_M8_RED_STRIDE) + r16_even
                    u0, u1 = lds64(red_base + cutlass.Uint32(idx0 << cutlass.Int32(2)))
                    v0 = u32_as_float(u0)
                    v1 = u32_as_float(u1)
                    for wk2 in cutlass.range_constexpr(1, _M8_KW):
                        idx_w = ((cutlass.Int32(wk2 * 2) + t) * cutlass.Int32(_M8_MTILE) + m) * cutlass.Int32(_M8_RED_STRIDE) + r16_even
                        uw0, uw1 = lds64(red_base + cutlass.Uint32(idx_w << cutlass.Int32(2)))
                        v0, v1 = add_rn_f32x2(v0, v1, u32_as_float(uw0), u32_as_float(uw1))
                    n_u32 = N >> cutlass.Int32(1)
                    out_idx = (row_base + cutlass.Int64(m)) * cutlass.Int64(n_u32) + cutlass.Int64((n_tile_base >> cutlass.Int32(1)) + c_pair)
                    D_u32[out_idx] = f32x2_to_bf16x2(v0, v1)

            if cutlass.const_expr(EPI == 1):
                # 8 warps = 8 rows, 32 lanes = 32 INTER cols = 1 exact MXFP8 scale block!
                r = warp_id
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
                total_quads = rows_valid << cutlass.Int32(3)   # 8 quads (32 bf16 cols) per row
                if tidx < total_quads:
                    m = tidx >> cutlass.Int32(3)
                    q = tidx & cutlass.Int32(7)
                    slot = row_base + cutlass.Int64(m)
                    tok = row_map[slot]
                    if tok >= cutlass.Int32(0):
                        w = weight_of_slot[slot]
                        t = q >> cutlass.Int32(2)
                        r16_0 = (q & cutlass.Int32(3)) << cutlass.Int32(2)
                        idx0 = (t * cutlass.Int32(_M8_MTILE) + m) * cutlass.Int32(_M8_RED_STRIDE) + r16_0
                        u0, u1 = lds64(red_base + cutlass.Uint32(idx0 << cutlass.Int32(2)))
                        u2, u3 = lds64(red_base + cutlass.Uint32((idx0 + cutlass.Int32(2)) << cutlass.Int32(2)))
                        v0 = u32_as_float(u0)
                        v1 = u32_as_float(u1)
                        v2 = u32_as_float(u2)
                        v3 = u32_as_float(u3)
                        for wk2 in cutlass.range_constexpr(1, _M8_KW):
                            idx_w = ((cutlass.Int32(wk2 * 2) + t) * cutlass.Int32(_M8_MTILE) + m) * cutlass.Int32(_M8_RED_STRIDE) + r16_0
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

            cute.arch.barrier()
            tile_id = tile_id + gdim


# =============================================================================
# Distinct @cute.kernel definitions & AOT Exported @cute.jit Entrypoints
# =============================================================================

@cute.kernel
def moe_grouped_masked_bf16_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, masked_m, D_u32,
        A_u32, masked_m, A_u32, A_u32,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        0, 0,
    )


@cute.jit
def moe_grouped_masked_bf16_sm120(
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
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
    moe_grouped_masked_bf16_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, D_u32,
        num_groups, m_cap, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[256, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_masked_swiglu_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, masked_m, DQ_u32,
        SD_u8, masked_m, A_u32, A_u32,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        1, 0,
    )


@cute.jit
def moe_grouped_masked_swiglu_sm120(
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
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
    moe_grouped_masked_swiglu_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, DQ_u32, SD_u8,
        num_groups, m_cap, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[256, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_masked_combine_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor, out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, masked_m, A_u32,
        A_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl,
        2, 0,
    )


@cute.jit
def moe_grouped_masked_combine_sm120(
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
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
    moe_grouped_masked_combine_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[256, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_compact_bf16_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, D_u32,
        A_u32, masked_m, A_u32, A_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        0, 1,
    )


@cute.jit
def moe_grouped_compact_bf16_sm120(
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
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    moe_grouped_compact_bf16_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[256, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_compact_swiglu_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8, masked_m, A_u32, A_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        1, 1,
    )


@cute.jit
def moe_grouped_compact_swiglu_sm120(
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
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    moe_grouped_compact_swiglu_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[256, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


@cute.kernel
def moe_grouped_compact_combine_kernel(
    A_u32: cute.Tensor, W_u32: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, row_map: cute.Tensor, weight_of_slot: cute.Tensor,
    out_u16: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
):
    _moe_grouped_prefill_body(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, A_u32,
        A_u32, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        2, 1,
    )


@cute.jit
def moe_grouped_compact_combine_sm120(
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
    perm_stride: cutlass.Int32,
    group_block: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    moe_grouped_compact_combine_kernel(
        A_u32, W_u32, SA_u32, SW_u32, masked_m, blk0, row_map, weight_of_slot, out_u16,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[256, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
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
        block=[128, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=4,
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
        block=[256, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=3,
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
        block=[128, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=4,
        preferred_smem_carveout=100,
    )
