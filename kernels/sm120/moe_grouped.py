"""SM120 (RTX 5090 / sm_120a) CuTe-DSL native grouped MXFP8 GEMM kernels (Phase 4).

Uses verified warp-level `mma_m16n8k32_mxf8_f32` from `kernels/common/mma_sm120.py`,
bit-exact Activation Contract v1 math from `kernels/common/quant_math.py`, and
PDL helpers from `kernels/common/sync.py`.

All kernels are AOT-compiled to .o/.cubin with --enable-tvm-ffi and
use_tvm_ffi_env_stream=True (zero runtime compilation, first-call CUDA-Graph safe).

Two tile architectures (both executing the identical K-loop order for bit-exact parity):
  - Prefill: BM=64, BN=128, BK=64 (2-stage cp.async swizzled SMEM, 256 threads = 4x2 warps, ~29 KB SMEM)
  - Decode:  BM=16, BN=64,  BK=64 (2-stage cp.async swizzled SMEM, 128 threads = 1x4 warps, ~15 KB SMEM)

Both support:
  - Masked layout ([G, m_cap, K], SA [G, K/128, m_cap]) and Compact layout ([R, K], SA [1, K/128, R], blk0 [G+1])
  - Three epilogues: Plain BF16, Fused SwiGLU+MXFP8 quant (bit-exact with plain + silu_grouped pairwise),
    and Fused Weighted Combine (8-byte `red.global.add.noftz.v2.bf16x2` atomic scatter-add).
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.mma_sm120 import f32x2_to_bf16x2, mma_m16n8k32_mxf8_f32
from kernels.common.quant_math import (
    e8m0_from_amax,
    fabs_f32,
    fmax_f32,
    fp8_from_float,
    fp8x4_from_floats,
    mul_rn_f32,
    shfl_bfly_f32,
    shfl_idx_u32,
    silu2_mul_bf16x2,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import pdl_launch_dependents_fence, pdl_prologue

_MAX_GROUPS = 1024


# =============================================================================
# Local PTX primitives (cp.async 16B, red.v2.bf16x2, warp shuffles)
# =============================================================================

@dsl_user_op
def _cp_async_cg_16(smem_ptr, gmem_ptr, src_size: cutlass.Int32, *, loc=None, ip=None):
    """16-byte async global->shared copy bypassing L1; zero-fills SMEM when src_size == 0."""
    sp = llvm.ptrtoint(T.i32(), smem_ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    gp = llvm.ptrtoint(T.i64(), gmem_ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [sp, gp, cutlass.Int32(src_size).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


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


# =============================================================================
# Persistent Grouped Tile Prefix-Scan Scheduler (4 KB SMEM, zero empty work)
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
    g = (lo * perm_stride) % num_groups
    return g, m_tile_in_g


# =============================================================================
# Swizzled SMEM stage load helpers (BK = 64 bytes = 16 u32 = 4 chunks of 16B)
# =============================================================================

@cute.jit
def _load_stage_prefill(
    sA: cute.Tensor,
    sB: cute.Tensor,
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
    stage: cutlass.Constexpr[int],
    row_base: cutlass.Int64,
    m_tile_base: cutlass.Int32,
    rows_valid: cutlass.Int32,
    w_tile_row_base: cutlass.Int64,
    k_u32: cutlass.Int32,
    k16_base: cutlass.Int32,
    tidx: cutlass.Int32,
):
    """256 threads load 64x64B of A (1 cp.async/thr) and 128x64B of B (2 cp.async/thr)."""
    r = tidx >> cutlass.Int32(2)      # 0..63
    c16 = tidx & cutlass.Int32(3)     # 0..3
    swiz_c = (c16 ^ ((r >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)
    sa_off = cutlass.Int32(stage * 1024) + (r << cutlass.Int32(4)) + swiz_c
    m_in = m_tile_base + r
    k_col_u32 = cutlass.Int64(k16_base + (c16 << cutlass.Int32(2)))
    if m_in < rows_valid:
        g_a_off = (row_base + cutlass.Int64(m_in)) * cutlass.Int64(k_u32) + k_col_u32
        _cp_async_cg_16(sA.iterator + sa_off, A_u32.iterator + g_a_off, cutlass.Int32(16))
    else:
        _cp_async_cg_16(sA.iterator + sa_off, A_u32.iterator, cutlass.Int32(0))

    r1 = r + cutlass.Int32(64)
    sb_off0 = cutlass.Int32(stage * 2048) + (r << cutlass.Int32(4)) + swiz_c
    sb_off1 = cutlass.Int32(stage * 2048) + (r1 << cutlass.Int32(4)) + swiz_c
    g_b0 = (w_tile_row_base + cutlass.Int64(r)) * cutlass.Int64(k_u32) + k_col_u32
    g_b1 = (w_tile_row_base + cutlass.Int64(r1)) * cutlass.Int64(k_u32) + k_col_u32
    _cp_async_cg_16(sB.iterator + sb_off0, W_u32.iterator + g_b0, cutlass.Int32(16))
    _cp_async_cg_16(sB.iterator + sb_off1, W_u32.iterator + g_b1, cutlass.Int32(16))
    cute.arch.cp_async_commit_group()


@cute.jit
def _load_scales_prefill(
    sSA: cute.Tensor,
    sSB: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    s_slot: cutlass.Int32,
    sa_base: cutlass.Int64,
    sa_stride: cutlass.Int64,
    sw_base: cutlass.Int64,
    m_tile_base: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile_base: cutlass.Int32,
    N: cutlass.Int32,
    kp: cutlass.Int32,
    tidx: cutlass.Int32,
):
    if tidx < cutlass.Int32(64):
        m_in = m_tile_base + tidx
        sv = cutlass.Uint32(0)
        if m_in < rows_valid:
            sv = SA_u32[sa_base + cutlass.Int64(kp) * sa_stride + cutlass.Int64(m_in)]
        sSA[(s_slot << cutlass.Int32(6)) + tidx] = sv
    if tidx < cutlass.Int32(128):
        sSB[(s_slot << cutlass.Int32(7)) + tidx] = SW_u32[
            sw_base + cutlass.Int64(kp) * cutlass.Int64(N) + cutlass.Int64(n_tile_base + tidx)
        ]


@cute.jit
def _load_stage_decode(
    sA: cute.Tensor,
    sB: cute.Tensor,
    A_u32: cute.Tensor,
    W_u32: cute.Tensor,
    stage: cutlass.Constexpr[int],
    row_base: cutlass.Int64,
    m_tile_base: cutlass.Int32,
    rows_valid: cutlass.Int32,
    w_tile_row_base: cutlass.Int64,
    k_u32: cutlass.Int32,
    k16_base: cutlass.Int32,
    tidx: cutlass.Int32,
):
    """128 threads load 16x64B of A (first 64 thr) and 64x64B of B (2 cp.async/thr)."""
    r = tidx >> cutlass.Int32(2)      # 0..31
    c16 = tidx & cutlass.Int32(3)     # 0..3
    swiz_c = (c16 ^ ((r >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)
    k_col_u32 = cutlass.Int64(k16_base + (c16 << cutlass.Int32(2)))

    if tidx < cutlass.Int32(64):
        sa_off = cutlass.Int32(stage * 256) + (r << cutlass.Int32(4)) + swiz_c
        m_in = m_tile_base + r
        if m_in < rows_valid:
            g_a_off = (row_base + cutlass.Int64(m_in)) * cutlass.Int64(k_u32) + k_col_u32
            _cp_async_cg_16(sA.iterator + sa_off, A_u32.iterator + g_a_off, cutlass.Int32(16))
        else:
            _cp_async_cg_16(sA.iterator + sa_off, A_u32.iterator, cutlass.Int32(0))

    r1 = r + cutlass.Int32(32)
    sb_off0 = cutlass.Int32(stage * 1024) + (r << cutlass.Int32(4)) + swiz_c
    sb_off1 = cutlass.Int32(stage * 1024) + (r1 << cutlass.Int32(4)) + swiz_c
    g_b0 = (w_tile_row_base + cutlass.Int64(r)) * cutlass.Int64(k_u32) + k_col_u32
    g_b1 = (w_tile_row_base + cutlass.Int64(r1)) * cutlass.Int64(k_u32) + k_col_u32
    _cp_async_cg_16(sB.iterator + sb_off0, W_u32.iterator + g_b0, cutlass.Int32(16))
    _cp_async_cg_16(sB.iterator + sb_off1, W_u32.iterator + g_b1, cutlass.Int32(16))
    cute.arch.cp_async_commit_group()


@cute.jit
def _load_scales_decode(
    sSA: cute.Tensor,
    sSB: cute.Tensor,
    SA_u32: cute.Tensor,
    SW_u32: cute.Tensor,
    s_slot: cutlass.Int32,
    sa_base: cutlass.Int64,
    sa_stride: cutlass.Int64,
    sw_base: cutlass.Int64,
    m_tile_base: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile_base: cutlass.Int32,
    N: cutlass.Int32,
    kp: cutlass.Int32,
    tidx: cutlass.Int32,
):
    if tidx < cutlass.Int32(16):
        m_in = m_tile_base + tidx
        sv = cutlass.Uint32(0)
        if m_in < rows_valid:
            sv = SA_u32[sa_base + cutlass.Int64(kp) * sa_stride + cutlass.Int64(m_in)]
        sSA[(s_slot << cutlass.Int32(4)) + tidx] = sv
    if tidx < cutlass.Int32(64):
        sSB[(s_slot << cutlass.Int32(6)) + tidx] = SW_u32[
            sw_base + cutlass.Int64(kp) * cutlass.Int64(N) + cutlass.Int64(n_tile_base + tidx)
        ]


# =============================================================================
# Prefill Grouped MXFP8 Kernel (BM=64, BN=128, BK=64, 256 threads = 4x2 warps)
# EPI: 0 = plain bf16, 1 = fused SwiGLU+MXFP8, 2 = fused weighted atomic combine
# COMPACT: 0 = masked layout, 1 = compact layout
# =============================================================================

@cute.jit
def _swiglu_store_row_prefill(
    acc: cute.Tensor,
    row_slot_0: cutlass.Constexpr[int],
    row_slot_1: cutlass.Constexpr[int],
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_base: cutlass.Int64,
    sd_base: cutlass.Int64,
    sd_stride: cutlass.Int64,
    r_in: cutlass.Int32,
    rows_valid: cutlass.Int32,
    j_base: cutlass.Int32,
    inter: cutlass.Int32,
    lane: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Bit-exact register SwiGLU + 1x32 MXFP8 quantize for 1 row x 32 INTER cols (4 lanes)."""
    g01 = f32x2_to_bf16x2(acc[0, row_slot_0], acc[1, row_slot_0])
    u01 = f32x2_to_bf16x2(acc[0, row_slot_1], acc[1, row_slot_1])
    h0, h1 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g01, u01))

    g23 = f32x2_to_bf16x2(acc[2, row_slot_0], acc[3, row_slot_0])
    u23 = f32x2_to_bf16x2(acc[2, row_slot_1], acc[3, row_slot_1])
    h2, h3 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g23, u23))

    g45 = f32x2_to_bf16x2(acc[4, row_slot_0], acc[5, row_slot_0])
    u45 = f32x2_to_bf16x2(acc[4, row_slot_1], acc[5, row_slot_1])
    h4, h5 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g45, u45))

    g67 = f32x2_to_bf16x2(acc[6, row_slot_0], acc[7, row_slot_0])
    u67 = f32x2_to_bf16x2(acc[6, row_slot_1], acc[7, row_slot_1])
    h6, h7 = unpack_bf16x2_to_f32_pair(silu2_mul_bf16x2(g67, u67))

    ax01 = fmax_f32(fabs_f32(h0), fabs_f32(h1))
    ax23 = fmax_f32(fabs_f32(h2), fabs_f32(h3))
    ax45 = fmax_f32(fabs_f32(h4), fabs_f32(h5))
    ax67 = fmax_f32(fabs_f32(h6), fabs_f32(h7))
    my_ax = fmax_f32(fmax_f32(ax01, ax23), fmax_f32(ax45, ax67))

    amax = fmax_f32(my_ax, shfl_bfly_f32(my_ax, cutlass.Int32(2)))
    amax = fmax_f32(amax, shfl_bfly_f32(amax, cutlass.Int32(1)))
    amax = fmax_f32(amax, cutlass.Float32(1e-10))
    qs, byte_v, _ = e8m0_from_amax(amax, cutlass.Int32(1))

    q_lo = fp8x4_from_floats(
        mul_rn_f32(h0, qs),
        mul_rn_f32(h1, qs),
        mul_rn_f32(h2, qs),
        mul_rn_f32(h3, qs),
    )
    q_hi = fp8x4_from_floats(
        mul_rn_f32(h4, qs),
        mul_rn_f32(h5, qs),
        mul_rn_f32(h6, qs),
        mul_rn_f32(h7, qs),
    )

    base_lane = lane & cutlass.Int32(~3)
    sh = cutlass.Uint32(tid << cutlass.Int32(3))
    x0 = shfl_idx_u32(q_lo, base_lane)
    x1 = shfl_idx_u32(q_lo, base_lane + cutlass.Int32(1))
    x2 = shfl_idx_u32(q_lo, base_lane + cutlass.Int32(2))
    x3 = shfl_idx_u32(q_lo, base_lane + cutlass.Int32(3))
    out_lo = (
        ((x0 >> sh) & cutlass.Uint32(0xFF))
        | (((x1 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
        | (((x2 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
        | (((x3 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
    )

    y0 = shfl_idx_u32(q_hi, base_lane)
    y1 = shfl_idx_u32(q_hi, base_lane + cutlass.Int32(1))
    y2 = shfl_idx_u32(q_hi, base_lane + cutlass.Int32(2))
    y3 = shfl_idx_u32(q_hi, base_lane + cutlass.Int32(3))
    out_hi = (
        ((y0 >> sh) & cutlass.Uint32(0xFF))
        | (((y1 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
        | (((y2 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
        | (((y3 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
    )

    if r_in < rows_valid:
        dq_off = (row_base + cutlass.Int64(r_in)) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64(j_base >> cutlass.Int32(2))
        DQ_u32[dq_off + cutlass.Int64(tid)] = out_lo
        DQ_u32[dq_off + cutlass.Int64(4 + tid)] = out_hi
        if tid == cutlass.Int32(0):
            blk_idx = j_base >> cutlass.Int32(5)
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
    pdl_prologue(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_tile_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    sA = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((2 * 64 * 16,)), byte_alignment=16)
    sB = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((2 * 128 * 16,)), byte_alignment=16)
    sSA = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((2 * 64,)), byte_alignment=16)
    sSB = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((2 * 128,)), byte_alignment=16)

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
        wm = warp_id >> cutlass.Int32(1)
        wn = warp_id & cutlass.Int32(1)
        group = lane >> cutlass.Int32(2)
        tid = lane & cutlass.Int32(3)

        m_r0 = (wm << cutlass.Int32(4)) + group
        m_r1 = m_r0 + cutlass.Int32(8)
        r_sa = m_r0 + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        n_w_base = wn << cutlass.Int32(6)

        k_u32 = K >> cutlass.Int32(2)
        num_kp = K >> cutlass.Int32(7)
        inter = N >> cutlass.Int32(1)
        num_kp_out = inter >> cutlass.Int32(7)

        acc = cute.make_rmem_tensor((8, 4), cutlass.Float32)

        tile_id = bidx
        while tile_id < total_tiles:
            m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block)
            g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)

            rows_valid = masked_m[g]
            if rows_valid > max_rows:
                rows_valid = max_rows
            m_tile_base = m_tile_in_g << cutlass.Int32(6)
            n_tile_base = n_tile << cutlass.Int32(7)
            w_tile_row_base = cutlass.Int64(g) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
            sw_base = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(N)

            if cutlass.const_expr(COMPACT == 1):
                row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
                sa_base = row_base
                sa_stride = cutlass.Int64(act_rows)
                sd_base = row_base
                sd_stride = cutlass.Int64(act_rows)
            else:
                row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)
                sa_base = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap)
                sa_stride = cutlass.Int64(m_cap)
                sd_base = cutlass.Int64(g) * cutlass.Int64(num_kp_out) * cutlass.Int64(m_cap)
                sd_stride = cutlass.Int64(m_cap)

            for ni in cutlass.range_constexpr(8):
                acc[ni, 0] = cutlass.Float32(0.0)
                acc[ni, 1] = cutlass.Float32(0.0)
                acc[ni, 2] = cutlass.Float32(0.0)
                acc[ni, 3] = cutlass.Float32(0.0)

            # Prologue: load kp=0 half=0 into stage 0 and scales into s_slot 0
            _load_stage_prefill(
                sA, sB, A_u32, W_u32, 0,
                row_base, m_tile_base, rows_valid, w_tile_row_base, k_u32, cutlass.Int32(0), tidx,
            )
            _load_scales_prefill(
                sSA, sSB, SA_u32, SW_u32, cutlass.Int32(0),
                sa_base, sa_stride, sw_base, m_tile_base, rows_valid, n_tile_base, N, cutlass.Int32(0), tidx,
            )
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()

            kp = cutlass.Int32(0)
            while kp < num_kp:
                s_idx = kp & cutlass.Int32(1)
                s_nxt = s_idx ^ cutlass.Int32(1)
                k16_h1 = (kp << cutlass.Int32(5)) + cutlass.Int32(16)

                # Prefetch half 1 of current kp into stage 1 while computing half 0 from stage 0
                _load_stage_prefill(
                    sA, sB, A_u32, W_u32, 1,
                    row_base, m_tile_base, rows_valid, w_tile_row_base, k_u32, k16_h1, tidx,
                )

                sfa = sSA[(s_idx << cutlass.Int32(6)) + r_sa]
                sb_slot_off = s_idx << cutlass.Int32(7)

                for sub_k in cutlass.range_constexpr(2):
                    c16_lo = sub_k * 2
                    c16_hi = c16_lo + 1
                    a0 = sA[(m_r0 << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((m_r0 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a1 = sA[(m_r1 << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((m_r1 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a2 = sA[(m_r0 << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((m_r0 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a3 = sA[(m_r1 << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((m_r1 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    for ni in cutlass.range_constexpr(8):
                        n_r = n_w_base + cutlass.Int32(ni * 8) + group
                        b0 = sB[(n_r << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((n_r >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                        b1 = sB[(n_r << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((n_r >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                        sfb = sSB[sb_slot_off + n_r]
                        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                            acc[ni, 0], acc[ni, 1], acc[ni, 2], acc[ni, 3],
                            a0, a1, a2, a3, b0, b1, sfa, sfb, sub_k, sub_k,
                        )
                        acc[ni, 0] = r0
                        acc[ni, 1] = r1
                        acc[ni, 2] = r2
                        acc[ni, 3] = r3

                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()

                # Prefetch half 0 of kp+1 into stage 0 and scales into s_nxt while computing half 1 from stage 1
                kp_next = kp + cutlass.Int32(1)
                if kp_next < num_kp:
                    _load_stage_prefill(
                        sA, sB, A_u32, W_u32, 0,
                        row_base, m_tile_base, rows_valid, w_tile_row_base, k_u32, kp_next << cutlass.Int32(5), tidx,
                    )
                    _load_scales_prefill(
                        sSA, sSB, SA_u32, SW_u32, s_nxt,
                        sa_base, sa_stride, sw_base, m_tile_base, rows_valid, n_tile_base, N, kp_next, tidx,
                    )

                for sub_k in cutlass.range_constexpr(2):
                    c16_lo = sub_k * 2
                    c16_hi = c16_lo + 1
                    b_id = 2 + sub_k
                    a0 = sA[cutlass.Int32(1024) + (m_r0 << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((m_r0 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a1 = sA[cutlass.Int32(1024) + (m_r1 << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((m_r1 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a2 = sA[cutlass.Int32(1024) + (m_r0 << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((m_r0 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a3 = sA[cutlass.Int32(1024) + (m_r1 << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((m_r1 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    for ni in cutlass.range_constexpr(8):
                        n_r = n_w_base + cutlass.Int32(ni * 8) + group
                        b0 = sB[cutlass.Int32(2048) + (n_r << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((n_r >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                        b1 = sB[cutlass.Int32(2048) + (n_r << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((n_r >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                        sfb = sSB[sb_slot_off + n_r]
                        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                            acc[ni, 0], acc[ni, 1], acc[ni, 2], acc[ni, 3],
                            a0, a1, a2, a3, b0, b1, sfa, sfb, b_id, b_id,
                        )
                        acc[ni, 0] = r0
                        acc[ni, 1] = r1
                        acc[ni, 2] = r2
                        acc[ni, 3] = r3

                if kp_next < num_kp:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                kp = kp_next

            # Epilogue
            r_in0 = m_tile_base + m_r0
            r_in1 = m_tile_base + m_r1

            if cutlass.const_expr(EPI == 0):
                n_u32 = N >> cutlass.Int32(1)
                row0_off = (row_base + cutlass.Int64(r_in0)) * cutlass.Int64(n_u32)
                row1_off = (row_base + cutlass.Int64(r_in1)) * cutlass.Int64(n_u32)
                col_base_u32 = (n_tile_base + n_w_base) >> cutlass.Int32(1)
                for ni in cutlass.range_constexpr(8):
                    c_u32 = col_base_u32 + cutlass.Int32(ni * 4) + tid
                    if r_in0 < rows_valid:
                        D_u32[row0_off + cutlass.Int64(c_u32)] = f32x2_to_bf16x2(acc[ni, 0], acc[ni, 1])
                    if r_in1 < rows_valid:
                        D_u32[row1_off + cutlass.Int64(c_u32)] = f32x2_to_bf16x2(acc[ni, 2], acc[ni, 3])

            if cutlass.const_expr(EPI == 1):
                j_base = (n_tile_base >> cutlass.Int32(1)) + (wn << cutlass.Int32(5))
                _swiglu_store_row_prefill(
                    acc, 0, 1, D_u32, SD_u8, row_base, sd_base, sd_stride,
                    r_in0, rows_valid, j_base, inter, lane, tid,
                )
                _swiglu_store_row_prefill(
                    acc, 2, 3, D_u32, SD_u8, row_base, sd_base, sd_stride,
                    r_in1, rows_valid, j_base, inter, lane, tid,
                )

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

                for ni in cutlass.range_constexpr(8):
                    c0 = c_base + cutlass.Int32(ni * 8)
                    v0, v1 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(acc[ni, 0], acc[ni, 1]))
                    lo0 = f32x2_to_bf16x2(mul_rn_f32(w0, v0), mul_rn_f32(w0, v1))
                    hi0 = _shfl_bfly_u32(lo0, cutlass.Int32(1))
                    if is_even_tid:
                        if r_in0 < rows_valid:
                            if tok0 >= cutlass.Int32(0):
                                _red_v2_bf16x2(out_u16.iterator + out_row0 + cutlass.Int64(c0), lo0, hi0)

                    v2, v3 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(acc[ni, 2], acc[ni, 3]))
                    lo1 = f32x2_to_bf16x2(mul_rn_f32(w1, v2), mul_rn_f32(w1, v3))
                    hi1 = _shfl_bfly_u32(lo1, cutlass.Int32(1))
                    if is_even_tid:
                        if r_in1 < rows_valid:
                            if tok1 >= cutlass.Int32(0):
                                _red_v2_bf16x2(out_u16.iterator + out_row1 + cutlass.Int64(c0), lo1, hi1)

            cute.arch.barrier()
            tile_id = tile_id + gdim

    if pdl != cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


# =============================================================================
# Decode Grouped MXFP8 Kernel (BM=16, BN=64, BK=64, 128 threads = 1x4 warps)
# Supports runtime is_compact (0=masked, 1=compact), 6 CTAs/SM (~15 KB SMEM)
# =============================================================================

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
    pdl_prologue(pdl, tidx, cutlass.Int32(0))

    smem = cutlass.utils.SmemAllocator()
    s_tile_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    sA = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((2 * 16 * 16,)), byte_alignment=16)
    sB = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((2 * 64 * 16,)), byte_alignment=16)
    sSA = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((2 * 16,)), byte_alignment=16)
    sSB = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((2 * 64,)), byte_alignment=16)
    s_amax = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4 * 16,)), byte_alignment=16)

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

        m_r0 = group
        m_r1 = group + cutlass.Int32(8)
        r_sa = group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        n_w_base = wn << cutlass.Int32(4)  # 16 N-cols per warp

        k_u32 = K >> cutlass.Int32(2)
        num_kp = K >> cutlass.Int32(7)
        inter = N >> cutlass.Int32(1)
        num_kp_out = inter >> cutlass.Int32(7)

        acc = cute.make_rmem_tensor((2, 4), cutlass.Float32)

        tile_id = bidx
        while tile_id < total_tiles:
            m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block)
            g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)

            rows_valid = masked_m[g]
            if rows_valid > max_rows:
                rows_valid = max_rows
            m_tile_base = m_tile_in_g << cutlass.Int32(4)
            n_tile_base = n_tile << cutlass.Int32(6)
            w_tile_row_base = cutlass.Int64(g) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
            sw_base = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(N)

            row_base = cutlass.Int64(0)
            sa_base = cutlass.Int64(0)
            sa_stride = cutlass.Int64(0)
            sd_base = cutlass.Int64(0)
            sd_stride = cutlass.Int64(0)
            if is_compact != cutlass.Int32(0):
                row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
                sa_base = row_base
                sa_stride = cutlass.Int64(act_rows)
                sd_base = row_base
                sd_stride = cutlass.Int64(act_rows)
            else:
                row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)
                sa_base = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap)
                sa_stride = cutlass.Int64(m_cap)
                sd_base = cutlass.Int64(g) * cutlass.Int64(num_kp_out) * cutlass.Int64(m_cap)
                sd_stride = cutlass.Int64(m_cap)

            for ni in cutlass.range_constexpr(2):
                acc[ni, 0] = cutlass.Float32(0.0)
                acc[ni, 1] = cutlass.Float32(0.0)
                acc[ni, 2] = cutlass.Float32(0.0)
                acc[ni, 3] = cutlass.Float32(0.0)

            _load_stage_decode(
                sA, sB, A_u32, W_u32, 0,
                row_base, m_tile_base, rows_valid, w_tile_row_base, k_u32, cutlass.Int32(0), tidx,
            )
            _load_scales_decode(
                sSA, sSB, SA_u32, SW_u32, cutlass.Int32(0),
                sa_base, sa_stride, sw_base, m_tile_base, rows_valid, n_tile_base, N, cutlass.Int32(0), tidx,
            )
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()

            kp = cutlass.Int32(0)
            while kp < num_kp:
                s_idx = kp & cutlass.Int32(1)
                s_nxt = s_idx ^ cutlass.Int32(1)
                k16_h1 = (kp << cutlass.Int32(5)) + cutlass.Int32(16)

                _load_stage_decode(
                    sA, sB, A_u32, W_u32, 1,
                    row_base, m_tile_base, rows_valid, w_tile_row_base, k_u32, k16_h1, tidx,
                )

                sfa = sSA[(s_idx << cutlass.Int32(4)) + r_sa]
                sb_slot_off = s_idx << cutlass.Int32(6)

                for sub_k in cutlass.range_constexpr(2):
                    c16_lo = sub_k * 2
                    c16_hi = c16_lo + 1
                    a0 = sA[(m_r0 << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((m_r0 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a1 = sA[(m_r1 << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((m_r1 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a2 = sA[(m_r0 << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((m_r0 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a3 = sA[(m_r1 << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((m_r1 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    for ni in cutlass.range_constexpr(2):
                        n_r = n_w_base + cutlass.Int32(ni * 8) + group
                        b0 = sB[(n_r << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((n_r >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                        b1 = sB[(n_r << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((n_r >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                        sfb = sSB[sb_slot_off + n_r]
                        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                            acc[ni, 0], acc[ni, 1], acc[ni, 2], acc[ni, 3],
                            a0, a1, a2, a3, b0, b1, sfa, sfb, sub_k, sub_k,
                        )
                        acc[ni, 0] = r0
                        acc[ni, 1] = r1
                        acc[ni, 2] = r2
                        acc[ni, 3] = r3

                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()

                kp_next = kp + cutlass.Int32(1)
                if kp_next < num_kp:
                    _load_stage_decode(
                        sA, sB, A_u32, W_u32, 0,
                        row_base, m_tile_base, rows_valid, w_tile_row_base, k_u32, kp_next << cutlass.Int32(5), tidx,
                    )
                    _load_scales_decode(
                        sSA, sSB, SA_u32, SW_u32, s_nxt,
                        sa_base, sa_stride, sw_base, m_tile_base, rows_valid, n_tile_base, N, kp_next, tidx,
                    )

                for sub_k in cutlass.range_constexpr(2):
                    c16_lo = sub_k * 2
                    c16_hi = c16_lo + 1
                    b_id = 2 + sub_k
                    a0 = sA[cutlass.Int32(256) + (m_r0 << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((m_r0 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a1 = sA[cutlass.Int32(256) + (m_r1 << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((m_r1 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a2 = sA[cutlass.Int32(256) + (m_r0 << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((m_r0 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    a3 = sA[cutlass.Int32(256) + (m_r1 << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((m_r1 >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                    for ni in cutlass.range_constexpr(2):
                        n_r = n_w_base + cutlass.Int32(ni * 8) + group
                        b0 = sB[cutlass.Int32(1024) + (n_r << cutlass.Int32(4)) + ((cutlass.Int32(c16_lo) ^ ((n_r >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                        b1 = sB[cutlass.Int32(1024) + (n_r << cutlass.Int32(4)) + ((cutlass.Int32(c16_hi) ^ ((n_r >> cutlass.Int32(1)) & cutlass.Int32(3))) << cutlass.Int32(2)) + tid]
                        sfb = sSB[sb_slot_off + n_r]
                        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                            acc[ni, 0], acc[ni, 1], acc[ni, 2], acc[ni, 3],
                            a0, a1, a2, a3, b0, b1, sfa, sfb, b_id, b_id,
                        )
                        acc[ni, 0] = r0
                        acc[ni, 1] = r1
                        acc[ni, 2] = r2
                        acc[ni, 3] = r3

                if kp_next < num_kp:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                kp = kp_next

            # Epilogue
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
                # 4 warps cover 32 INTER cols (8 INTER cols / warp) -> 1 scale block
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
                    s_amax[(wn << cutlass.Int32(4)) + group] = ax0
                    s_amax[(wn << cutlass.Int32(4)) + group + cutlass.Int32(8)] = ax1
                cute.arch.barrier()

                amax0 = fmax_f32(
                    fmax_f32(s_amax[group], s_amax[cutlass.Int32(16) + group]),
                    fmax_f32(s_amax[cutlass.Int32(32) + group], s_amax[cutlass.Int32(48) + group]),
                )
                amax0 = fmax_f32(amax0, cutlass.Float32(1e-10))
                qs0, byte0, _ = e8m0_from_amax(amax0, cutlass.Int32(1))

                amax1 = fmax_f32(
                    fmax_f32(s_amax[group + cutlass.Int32(8)], s_amax[cutlass.Int32(24) + group]),
                    fmax_f32(s_amax[cutlass.Int32(40) + group], s_amax[cutlass.Int32(56) + group]),
                )
                amax1 = fmax_f32(amax1, cutlass.Float32(1e-10))
                qs1, byte1, _ = e8m0_from_amax(amax1, cutlass.Int32(1))

                base_lane = lane & cutlass.Int32(~3)
                j_blk = n_tile_base >> cutlass.Int32(1)
                j_blk_u32 = (j_blk >> cutlass.Int32(2)) + (wn << cutlass.Int32(1))
                blk_idx = j_blk >> cutlass.Int32(5)
                kp_out = blk_idx >> cutlass.Int32(2)
                byte_in_w = blk_idx & cutlass.Int32(3)

                q0a = cutlass.Uint32(fp8_from_float(mul_rn_f32(h0_a, qs0)))
                q0b = cutlass.Uint32(fp8_from_float(mul_rn_f32(h0_b, qs0)))
                q0_pack = q0a | (q0b << cutlass.Uint32(8))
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

                q1a = cutlass.Uint32(fp8_from_float(mul_rn_f32(h1_a, qs1)))
                q1b = cutlass.Uint32(fp8_from_float(mul_rn_f32(h1_b, qs1)))
                q1_pack = q1a | (q1b << cutlass.Uint32(8))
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
                    lo0 = f32x2_to_bf16x2(mul_rn_f32(w0, v0), mul_rn_f32(w0, v1))
                    hi0 = _shfl_bfly_u32(lo0, cutlass.Int32(1))
                    if is_even_tid:
                        if r_in0 < rows_valid:
                            if tok0 >= cutlass.Int32(0):
                                _red_v2_bf16x2(out_u16.iterator + out_row0 + cutlass.Int64(c0), lo0, hi0)

                    v2, v3 = unpack_bf16x2_to_f32_pair(f32x2_to_bf16x2(acc[ni, 2], acc[ni, 3]))
                    lo1 = f32x2_to_bf16x2(mul_rn_f32(w1, v2), mul_rn_f32(w1, v3))
                    hi1 = _shfl_bfly_u32(lo1, cutlass.Int32(1))
                    if is_even_tid:
                        if r_in1 < rows_valid:
                            if tok1 >= cutlass.Int32(0):
                                _red_v2_bf16x2(out_u16.iterator + out_row1 + cutlass.Int64(c0), lo1, hi1)

            cute.arch.barrier()
            tile_id = tile_id + gdim

    if pdl != cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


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
    ).launch(grid=[grid_x, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)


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
    ).launch(grid=[grid_x, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)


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
    ).launch(grid=[grid_x, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)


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
    ).launch(grid=[grid_x, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)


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
    ).launch(grid=[grid_x, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)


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
    ).launch(grid=[grid_x, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)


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
    ).launch(grid=[grid_x, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=True)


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
    ).launch(grid=[grid_x, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=True)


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
    ).launch(grid=[grid_x, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=True)
