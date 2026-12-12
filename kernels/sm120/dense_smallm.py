"""SM120 (RTX 5090 / sm_120a) decode-band small-M (M <= 64) MXFP8 dense GEMM kernels (Round 3).

Hardware-limit Swap-AB tensor-core GEMV / small-M kernels:
- Pre-PDL 8-step weight prefetch ring issued BEFORE griddepcontrol.wait and BEFORE X staging,
  completely hiding X quantization / cp.async staging behind cold GDDR7 DRAM weight fetch
  (only W / SW -- weights are immutable for the lifetime of a forward pass, never written by the
  preceding kernel; x, its scale, bias and residual are read and D is written only after the wait --
  the same contract as 0.3.0 smallm_tc.cuh), then griddepcontrol.launch_dependents right after the
  wait. Both are gated on pdl != 0 (pdl == 0: launched without the PDL attribute, no wait / trigger).
  This relies on two invariants: no kernel that can write weights (quantize_1x32_packed, quantize_1x32_fp32,
  quantize_1x128_*, quantize_128x128, repack_ue8m0_*) ever triggers early, and the host launches with pdl = 0
  whenever the op itself had to copy W or SW for the call (python/fish_scales_ops/_ops/dense/sm120.py). The
  weights must also be in place before the call (prepared / quantized at load time), see the raw entries.
- Cross-tile-group ring prefetch overlapping next tile group's DRAM weights with reduction/store
- Pipelined, 100% division-free, valid-row-only activation staging:
  - G2 bf16x: 4-lanes/block 128-bit coalesced ldg128_nc, 1-pass-ahead pipelined (4 rows/pass at
    K=512, 2 rows/pass at K=1024, 1 full row/pass at K=2048), zero div.s32, zero gather shuffles,
    bit-identical to quantize_1x32_packed_sm120
  - G1 prequant: division-free single-commit cp.async.cg (16B) + cp.async.ca (4B scales)
- GPC-spread launch (cluster=[1,1,1]):
  - RT=1 M<=8 (52 KiB -> 1 CTA/SM, 64..128 CTAs spread across all 12 GPCs, K<=5120 resident)
  - RT=2 M<=8 (44.3 KiB -> 2 CTAs/SM, 144..192 CTAs in 1 wave for wqkv/gdn_in/shared_down, K<=4096)
  - RT=1 M<=64 m16_rt1 via grid.y=1..4 (44.5 KiB -> 2 CTAs/SM, 144..340 CTAs in 1 wave, K<=2048 resident)
  - RT=1 M<=64 (87 KiB -> 1 CTA/SM, M<=16 K<=4096 resident & M<=32 K<=2048 resident, zero chunking!)
- Full interface v1 epilogue (bias +0.0 -> -0.0 rule, erf-GELU, residual) with 0-ULP parity

Exports:
- dense_smallm_bf16x_m8_rt1_sm120
- dense_smallm_prequant_m8_rt1_sm120
- dense_smallm_bf16x_m8_sm120
- dense_smallm_prequant_m8_sm120
- dense_smallm_bf16x_m16_rt1_sm120
- dense_smallm_prequant_m16_rt1_sm120
- dense_smallm_bf16x_m16_rt2_sm120
- dense_smallm_prequant_m16_rt2_sm120
- dense_smallm_bf16x_sm120
- dense_smallm_prequant_sm120

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.sm120.dense_views import smallm_prequant_views
from kernels.common.epilogue import (
    add_rn_f32,
    apply_dense_epilogue,
    bf16_u16_to_f32,
    cp_async4_ca,
    cp_async16,
    ldg128_nc,
    ldg32_nc,
    ldg64_nc_noalloc,
    lds8,
    lds64,
    lds_f32,
    sts8,
    sts_f32,
)
from kernels.common.mma_sm120 import f32_to_bf16_u16, mma_m16n8k32_mxf8_f32
from kernels.common.quant_math import (
    abs_max_bf16x4_f32,
    e8m0_from_amax_ue8m0,
    fmax_f32,
    fp8x4_from_scaled_f32,
    shfl_bfly_f32,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import pdl_prologue_gated, sync_warp

_THREADS = 256
_KW = 8
_RED_STRIDE = 20

# 1) m8 RT=1 layout (NC=1, M_TILE=8, RT=1, K_ROWS=16, CB=160 -> K<=5120 resident;
#    padded to 52224 B = 51 KiB > 99/2 KiB so hardware strictly places 1 CTA/SM across all GPCs!)
_M8_RT1_MTILE = 8
_M8_RT1_RT = 1
_M8_RT1_KROWS = 16
_M8_RT1_CB = 160
_M8_RT1_RS = _M8_RT1_CB * 32 + 32               # 5152 B (% 128 == 32 -> bank-conflict-free)
_M8_RT1_XQ_BYTES = _M8_RT1_MTILE * _M8_RT1_RS   # 41216 B
_M8_RT1_XB_BYTES = _M8_RT1_MTILE * _M8_RT1_CB   # 1280 B
_M8_RT1_RED_BYTES = _KW * _M8_RT1_RT * _M8_RT1_MTILE * _RED_STRIDE * 4  # 5120 B
_M8_RT1_SMEM_BYTES = 52224                      # >= 47616 B, > 50 KiB -> guaranteed 1 CTA/SM

# 2) m8 RT=2 layout (NC=1, M_TILE=8, RT=2, K_ROWS=32, CB=128 -> K<=4096 resident;
#    padded to 52224 B = 51 KiB > 99/2 KiB -> strictly 1 CTA/SM across all 12 GPCs, zero PDL co-packing!)
_M8_MTILE = 8
_M8_RT = 2
_M8_KROWS = 32
_M8_CB = 128
_M8_RS = _M8_CB * 32 + 32                       # 4128 B
_M8_XQ_BYTES = _M8_MTILE * _M8_RS               # 33024 B
_M8_XB_BYTES = _M8_MTILE * _M8_CB               # 1024 B
_M8_RED_BYTES = _KW * _M8_RT * _M8_MTILE * _RED_STRIDE * 4  # 10240 B
_M8_SMEM_BYTES = 52224                          # >= 44288 B, > 50 KiB -> guaranteed 1 CTA/SM

# 3) m16 RT=1 layout (NC=2, M_TILE=16, RT=1, K_ROWS=16, CB=64 -> K<=2048 resident;
#    44544 B <= 49 KiB -> 2 CTAs/SM = 340 slots; grid.y = ceil(M/16) serves M=9..64 in 1 wave!)
_M16_RT1_MTILE = 16
_M16_RT1_RT = 1
_M16_RT1_KROWS = 16
_M16_RT1_CB = 64
_M16_RT1_RS = _M16_RT1_CB * 32 + 32             # 2080 B
_M16_RT1_XQ_BYTES = _M16_RT1_MTILE * _M16_RT1_RS  # 33280 B
_M16_RT1_XB_BYTES = _M16_RT1_MTILE * _M16_RT1_CB  # 1024 B
_M16_RT1_RED_BYTES = _KW * 1 * _M16_RT1_MTILE * _RED_STRIDE * 4  # 10240 B
_M16_RT1_SMEM_BYTES = _M16_RT1_XQ_BYTES + _M16_RT1_XB_BYTES + _M16_RT1_RED_BYTES  # 44544 B

# 3b) m16 RT=2 layout (NC=2, M_TILE=16, RT=2, K_ROWS=32, CB=32 -> K<=1024 resident;
#     XQ(16896) + XB(512) + RED(20480) = 37888 B, padded to 52224 B > 50 KiB -> strictly 1 CTA/SM across all GPCs!)
_M16_RT2_MTILE = 16
_M16_RT2_RT = 2
_M16_RT2_KROWS = 32
_M16_RT2_CB = 32
_M16_RT2_RS = _M16_RT2_CB * 32 + 32               # 1056 B (% 128 == 32 -> bank-conflict-free)
_M16_RT2_XQ_BYTES = _M16_RT2_MTILE * _M16_RT2_RS  # 16896 B
_M16_RT2_XB_BYTES = _M16_RT2_MTILE * _M16_RT2_CB  # 512 B
_M16_RT2_RED_BYTES = _KW * _M16_RT2_RT * _M16_RT2_MTILE * _RED_STRIDE * 4  # 20480 B
_M16_RT2_SMEM_BYTES = 52224                       # >= 37888 B, > 50 KiB -> guaranteed 1 CTA/SM

# 4) m64 RT=1 layout (89088 B = 87 KiB <= 99 KiB -> 1 CTA/SM, ZERO chunking for M<=32 K<=2048 & M<=16 K<=4096!):
# - m_cur <= 16: NC=2, M_TILE=16, RT=1, CB=128 -> XQ(66048) + XB(2048) + RED(10240) = 78336 B (separate red!)
# - m_cur > 16:  NC=4, M_TILE=32, RT=1, CB=64  -> XQ(66560) + XB(2048) + RED(20480) = 89088 B (separate red!)
_M64_M16_MTILE = 16
_M64_M16_CB = 128
_M64_M16_RS = _M64_M16_CB * 32 + 32               # 4128 B
_M64_M16_XQ_BYTES = _M64_M16_MTILE * _M64_M16_RS  # 66048 B
_M64_M16_XB_BYTES = _M64_M16_MTILE * _M64_M16_CB  # 2048 B
_M64_M16_RED_BYTES = _KW * 1 * _M64_M16_MTILE * _RED_STRIDE * 4  # 10240 B

_M64_MTILE = 32
_M64_RT = 1
_M64_KROWS = 16
_M64_CB = 64
_M64_RS = _M64_CB * 32 + 32                       # 2080 B
_M64_XQ_BYTES = _M64_MTILE * _M64_RS              # 66560 B
_M64_XB_BYTES = _M64_MTILE * _M64_CB              # 2048 B
_M64_RED_BYTES = _KW * 1 * _M64_MTILE * _RED_STRIDE * 4  # 20480 B
_M64_SMEM_BYTES = _M64_XQ_BYTES + _M64_XB_BYTES + _M64_RED_BYTES  # 89088 B <= 101376 B


@dsl_user_op
def _sts64_u32(smem_addr: cutlass.Uint32, v0: cutlass.Uint32, v1: cutlass.Uint32, *, loc=None, ip=None):
    """Store 64 bits (v2.u32) to 8-byte aligned 32-bit shared memory address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.u32 [$0], {$1, $2};",
        "r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts128_u32(
    smem_addr: cutlass.Uint32,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    v2: cutlass.Uint32,
    v3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Store 128 bits (v4.u32) to 16-byte aligned 32-bit shared memory address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# =============================================================================
# Pipelined, Division-Free Activation Staging Helpers (Valid-Rows-Only)
# =============================================================================

@cute.jit
def _quantize_1thread_store(
    g_addr: cutlass.Uint64,
    q_addr: cutlass.Uint32,
    b_addr: cutlass.Uint32,
):
    """1-thread-per-block (32 bf16 = 64B) MXFP8 quantization (0 shfl, 1x E8M0, 2x sts128).

    Bit-identical to quantize_1x32_packed_sm120 (exact IEEE fmax + e8m0_from_amax_ue8m0).
    """
    a0, a1, a2, a3 = ldg128_nc(g_addr)
    b0, b1, b2, b3 = ldg128_nc(g_addr + cutlass.Uint64(16))
    c0, c1, c2, c3 = ldg128_nc(g_addr + cutlass.Uint64(32))
    d0, d1, d2, d3 = ldg128_nc(g_addr + cutlass.Uint64(48))

    ax0 = fmax_f32(abs_max_bf16x4_f32(a0, a1), abs_max_bf16x4_f32(a2, a3))
    ax1 = fmax_f32(abs_max_bf16x4_f32(b0, b1), abs_max_bf16x4_f32(b2, b3))
    ax2 = fmax_f32(abs_max_bf16x4_f32(c0, c1), abs_max_bf16x4_f32(c2, c3))
    ax3 = fmax_f32(abs_max_bf16x4_f32(d0, d1), abs_max_bf16x4_f32(d2, d3))
    ax = fmax_f32(fmax_f32(ax0, ax1), fmax_f32(ax2, ax3))
    amax = fmax_f32(ax, cutlass.Float32(1e-10))
    qs, byte_v, _ = e8m0_from_amax_ue8m0(amax)

    x0, x1 = unpack_bf16x2_to_f32_pair(a0)
    x2, x3 = unpack_bf16x2_to_f32_pair(a1)
    fp0 = fp8x4_from_scaled_f32(x0, x1, x2, x3, qs)
    x0, x1 = unpack_bf16x2_to_f32_pair(a2)
    x2, x3 = unpack_bf16x2_to_f32_pair(a3)
    fp1 = fp8x4_from_scaled_f32(x0, x1, x2, x3, qs)
    x0, x1 = unpack_bf16x2_to_f32_pair(b0)
    x2, x3 = unpack_bf16x2_to_f32_pair(b1)
    fp2 = fp8x4_from_scaled_f32(x0, x1, x2, x3, qs)
    x0, x1 = unpack_bf16x2_to_f32_pair(b2)
    x2, x3 = unpack_bf16x2_to_f32_pair(b3)
    fp3 = fp8x4_from_scaled_f32(x0, x1, x2, x3, qs)
    _sts128_u32(q_addr, fp0, fp1, fp2, fp3)

    x0, x1 = unpack_bf16x2_to_f32_pair(c0)
    x2, x3 = unpack_bf16x2_to_f32_pair(c1)
    fp0 = fp8x4_from_scaled_f32(x0, x1, x2, x3, qs)
    x0, x1 = unpack_bf16x2_to_f32_pair(c2)
    x2, x3 = unpack_bf16x2_to_f32_pair(c3)
    fp1 = fp8x4_from_scaled_f32(x0, x1, x2, x3, qs)
    x0, x1 = unpack_bf16x2_to_f32_pair(d0)
    x2, x3 = unpack_bf16x2_to_f32_pair(d1)
    fp2 = fp8x4_from_scaled_f32(x0, x1, x2, x3, qs)
    x0, x1 = unpack_bf16x2_to_f32_pair(d2)
    x2, x3 = unpack_bf16x2_to_f32_pair(d3)
    fp3 = fp8x4_from_scaled_f32(x0, x1, x2, x3, qs)
    _sts128_u32(q_addr + cutlass.Uint32(16), fp0, fp1, fp2, fp3)
    sts8(b_addr, byte_v)


@cute.jit
def _quantize_4lane_store(
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    valid: cutlass.Int32,
    sub: cutlass.Int32,
    q_addr: cutlass.Uint32,
    b_addr: cutlass.Uint32,
):
    """4-lane-per-block MXFP8 quantization (bit-identical to quantize_1x32_packed_sm120).

    All 32 lanes of every warp execute shfl_bfly_f32 uniformly; only valid lanes write SMEM.
    Invalid lanes pass w0=w1=w2=w3=0 so abs_max evaluates to 0.0 without divergence before shfl.
    """
    # Force full 32-lane warp reconvergence after caller's `if bl < nbc:` load guard;
    # prevents ptxas WARPSYNC.COLLECTIVE deadlock when K % 256 != 0 splits a warp.
    sync_warp()
    my_ax = fmax_f32(abs_max_bf16x4_f32(w0, w1), abs_max_bf16x4_f32(w2, w3))
    ax = fmax_f32(my_ax, shfl_bfly_f32(my_ax, cutlass.Int32(1)))
    ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(2)))
    amax = fmax_f32(ax, cutlass.Float32(1e-10))
    qs, byte_v, _ = e8m0_from_amax_ue8m0(amax)
    if valid != cutlass.Int32(0):
        x0, x1 = unpack_bf16x2_to_f32_pair(w0)
        x2, x3 = unpack_bf16x2_to_f32_pair(w1)
        x4, x5 = unpack_bf16x2_to_f32_pair(w2)
        x6, x7 = unpack_bf16x2_to_f32_pair(w3)
        fp0 = fp8x4_from_scaled_f32(x0, x1, x2, x3, qs)
        fp1 = fp8x4_from_scaled_f32(x4, x5, x6, x7, qs)
        _sts64_u32(q_addr, fp0, fp1)
        if sub == cutlass.Int32(0):
            sts8(b_addr, byte_v)


@cute.jit
def _stage_x_bf16(
    X_i64: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    K: cutlass.Int32,
    m_base: cutlass.Int32,
    m_valid: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    tidx: cutlass.Int32,
    RS: int,
    CB: int,
):
    """Adaptive, 100% division-free bf16 -> MXFP8 activation staging into SMEM.

    - m_valid * nbc >= 256 with nbc in {8,16,32,64,128}: 1-thread-per-block (0 shfl, 1x E8M0, 2x sts128, 4x fewer passes)
    - smaller m_valid with nbc in {4,8,16,32,64}:       4-lanes-per-block pipelined (all 256 threads active even at M=1!)
    - general nbc:                                      division-free nested (mr, bl0 step 64) loop
    """
    sub = tidx & cutlass.Int32(3)
    gX_base = cutlass.Uint64(X_i64.iterator.toint())
    row_bytes = cutlass.Int64(K) << cutlass.Int64(1)
    b0_bytes = cutlass.Int64(chunk_b0) << cutlass.Int64(6)  # chunk_b0 * 32 * 2
    total_blks = m_valid * nbc

    if m_valid <= cutlass.Int32(4) and nbc <= cutlass.Int32(64):
        # Single-pass straight-line 1-thread-per-block fast path for M <= 4, K <= 2048:
        # 0 loops, 0 divisions, 0 shfl.bfly, 0 sync_warp, 1x E8M0/block, 2x sts128_u32!
        mr = tidx >> cutlass.Int32(6)
        bl = tidx & cutlass.Int32(63)
        if mr < m_valid and bl < nbc:
            g_addr = gX_base + cutlass.Uint64(
                cutlass.Int64(m_base + mr) * row_bytes + b0_bytes + cutlass.Int64(bl << cutlass.Int32(6))
            )
            q_addr = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(RS) + (bl << cutlass.Int32(5)))
            b_addr = xs_b_base + cutlass.Uint32(mr * cutlass.Int32(CB) + bl)
            _quantize_1thread_store(g_addr, q_addr, b_addr)
    elif (
        total_blks >= cutlass.Int32(256)
        and (
            nbc == cutlass.Int32(64)
            or nbc == cutlass.Int32(16)
            or nbc == cutlass.Int32(32)
            or nbc == cutlass.Int32(128)
            or nbc == cutlass.Int32(8)
        )
    ):
        # 1-thread-per-block fast path: 0 shfl.bfly, 1x E8M0/block, 2x sts128_u32
        rows_per_pass = cutlass.Int32(4)
        mr = tidx >> cutlass.Int32(6)
        bl = tidx & cutlass.Int32(63)
        if nbc == cutlass.Int32(8):
            rows_per_pass = cutlass.Int32(32)
            mr = tidx >> cutlass.Int32(3)
            bl = tidx & cutlass.Int32(7)
        elif nbc == cutlass.Int32(16):
            rows_per_pass = cutlass.Int32(16)
            mr = tidx >> cutlass.Int32(4)
            bl = tidx & cutlass.Int32(15)
        elif nbc == cutlass.Int32(32):
            rows_per_pass = cutlass.Int32(8)
            mr = tidx >> cutlass.Int32(5)
            bl = tidx & cutlass.Int32(31)
        elif nbc == cutlass.Int32(128):
            rows_per_pass = cutlass.Int32(2)
            mr = tidx >> cutlass.Int32(7)
            bl = tidx & cutlass.Int32(127)

        g_addr = gX_base + cutlass.Uint64(
            cutlass.Int64(m_base + mr) * row_bytes + b0_bytes + cutlass.Int64(bl << cutlass.Int32(6))
        )
        q_addr = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(RS) + (bl << cutlass.Int32(5)))
        b_addr = xs_b_base + cutlass.Uint32(mr * cutlass.Int32(CB) + bl)
        g_step = cutlass.Uint64(row_bytes * cutlass.Int64(rows_per_pass))
        q_step = cutlass.Uint32(rows_per_pass * cutlass.Int32(RS))
        b_step = cutlass.Uint32(rows_per_pass * cutlass.Int32(CB))

        while mr < m_valid:
            _quantize_1thread_store(g_addr, q_addr, b_addr)
            g_addr = g_addr + g_step
            q_addr = q_addr + q_step
            b_addr = b_addr + b_step
            mr = mr + rows_per_pass
    elif (
        nbc == cutlass.Int32(64)
        or nbc == cutlass.Int32(32)
        or nbc == cutlass.Int32(16)
        or nbc == cutlass.Int32(8)
        or nbc == cutlass.Int32(4)
    ):
        # 4-lanes-per-block pipelined fast path (all 256 threads active even at M=1, 2!)
        rows_per_pass = cutlass.Int32(1)
        mr_off = cutlass.Int32(0)
        in_row = tidx
        if nbc == cutlass.Int32(4):
            rows_per_pass = cutlass.Int32(16)
            mr_off = tidx >> cutlass.Int32(4)
            in_row = tidx & cutlass.Int32(15)
        elif nbc == cutlass.Int32(8):
            rows_per_pass = cutlass.Int32(8)
            mr_off = tidx >> cutlass.Int32(5)
            in_row = tidx & cutlass.Int32(31)
        elif nbc == cutlass.Int32(16):
            rows_per_pass = cutlass.Int32(4)
            mr_off = tidx >> cutlass.Int32(6)
            in_row = tidx & cutlass.Int32(63)
        elif nbc == cutlass.Int32(32):
            rows_per_pass = cutlass.Int32(2)
            mr_off = tidx >> cutlass.Int32(7)
            in_row = tidx & cutlass.Int32(127)
        bl = in_row >> cutlass.Int32(2)
        g_addr = gX_base + cutlass.Uint64(
            cutlass.Int64(m_base + mr_off) * row_bytes + b0_bytes + cutlass.Int64(in_row << cutlass.Int32(4))
        )
        q_addr = xs_q_base + cutlass.Uint32(mr_off * cutlass.Int32(RS) + (in_row << cutlass.Int32(3)))
        b_addr = xs_b_base + cutlass.Uint32(mr_off * cutlass.Int32(CB) + bl)
        g_step = cutlass.Uint64(row_bytes * cutlass.Int64(rows_per_pass))
        q_step = cutlass.Uint32(rows_per_pass * cutlass.Int32(RS))
        b_step = cutlass.Uint32(rows_per_pass * cutlass.Int32(CB))

        w0 = cutlass.Uint32(0)
        w1 = cutlass.Uint32(0)
        w2 = cutlass.Uint32(0)
        w3 = cutlass.Uint32(0)
        if mr_off < m_valid:
            w0, w1, w2, w3 = ldg128_nc(g_addr)
        mr_pass = cutlass.Int32(0)
        while mr_pass < m_valid:
            mr_cur = mr_pass + mr_off
            mr_nxt = mr_cur + rows_per_pass
            n0 = cutlass.Uint32(0)
            n1 = cutlass.Uint32(0)
            n2 = cutlass.Uint32(0)
            n3 = cutlass.Uint32(0)
            if mr_nxt < m_valid:
                n0, n1, n2, n3 = ldg128_nc(g_addr + g_step)
            valid = cutlass.Int32(0)
            if mr_cur < m_valid:
                valid = cutlass.Int32(1)
            _quantize_4lane_store(w0, w1, w2, w3, valid, sub, q_addr, b_addr)
            w0 = n0
            w1 = n1
            w2 = n2
            w3 = n3
            g_addr = g_addr + g_step
            q_addr = q_addr + q_step
            b_addr = b_addr + b_step
            mr_pass = mr_pass + rows_per_pass
    else:
        # General nbc (K=1280, 4096, 5120, etc.): zero-division nested (mr, bl0 step 64)
        bl_lane = tidx >> cutlass.Int32(2)         # 0..63
        g_row = gX_base + cutlass.Uint64(
            cutlass.Int64(m_base) * row_bytes + b0_bytes + cutlass.Int64(tidx << cutlass.Int32(4))
        )
        q_row = xs_q_base + cutlass.Uint32(tidx << cutlass.Int32(3))
        b_row = xs_b_base + cutlass.Uint32(bl_lane)
        g_step = cutlass.Uint64(row_bytes)
        q_step = cutlass.Uint32(RS)
        b_step = cutlass.Uint32(CB)

        mr = cutlass.Int32(0)
        while mr < m_valid:
            bl0 = cutlass.Int32(0)
            while bl0 < nbc:
                bl = bl0 + bl_lane
                valid = cutlass.Int32(0)
                w0 = cutlass.Uint32(0)
                w1 = cutlass.Uint32(0)
                w2 = cutlass.Uint32(0)
                w3 = cutlass.Uint32(0)
                if bl < nbc:
                    valid = cutlass.Int32(1)
                    w0, w1, w2, w3 = ldg128_nc(g_row + cutlass.Uint64(cutlass.Int64(bl0) << cutlass.Int64(6)))
                q_addr = q_row + cutlass.Uint32(bl0 << cutlass.Int32(5))
                b_addr = b_row + cutlass.Uint32(bl0)
                _quantize_4lane_store(w0, w1, w2, w3, valid, sub, q_addr, b_addr)
                bl0 = bl0 + cutlass.Int32(64)
            g_row = g_row + g_step
            q_row = q_row + q_step
            b_row = b_row + b_step
            mr = mr + cutlass.Int32(1)
    cute.arch.barrier()


@cute.jit
def _stage_x_prequant(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    K: cutlass.Int32,
    m_pad: cutlass.Int32,
    m_base: cutlass.Int32,
    m_valid: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    tidx: cutlass.Int32,
    RS: int,
    CB: int,
):
    """Division-free single-commit cp.async16 + cp.async4_ca activation staging (valid rows only)."""
    gX_base = cutlass.Uint64(X_u8.iterator.toint())
    gSX_base = cutlass.Uint64(SX_i32.iterator.toint())
    k_b0_bytes = cutlass.Int64(chunk_b0 << cutlass.Int32(5))
    kp0 = chunk_b0 >> cutlass.Int32(2)
    src16 = cutlass.Int32(16)
    src4 = cutlass.Int32(4)

    if (
        nbc == cutlass.Int32(64)
        or nbc == cutlass.Int32(32)
        or nbc == cutlass.Int32(16)
        or nbc == cutlass.Int32(128)
        or nbc == cutlass.Int32(8)
        or nbc == cutlass.Int32(4)
    ):
        # Unified division-free fast path for K in {128, 256, 512, 1024, 2048, 4096}
        u = tidx
        mr = cutlass.Int32(0)
        mr_step = cutlass.Int32(1)
        q = tidx & cutlass.Int32(31)
        mr_s = tidx >> cutlass.Int32(5)
        mrs_step = cutlass.Int32(8)
        if nbc == cutlass.Int32(64):
            u = tidx & cutlass.Int32(127)
            mr = tidx >> cutlass.Int32(7)
            mr_step = cutlass.Int32(2)
            q = tidx & cutlass.Int32(15)
            mr_s = tidx >> cutlass.Int32(4)
            mrs_step = cutlass.Int32(16)
        elif nbc == cutlass.Int32(32):
            u = tidx & cutlass.Int32(63)
            mr = tidx >> cutlass.Int32(6)
            mr_step = cutlass.Int32(4)
            q = tidx & cutlass.Int32(7)
            mr_s = tidx >> cutlass.Int32(3)
            mrs_step = cutlass.Int32(32)
        elif nbc == cutlass.Int32(16):
            u = tidx & cutlass.Int32(31)
            mr = tidx >> cutlass.Int32(5)
            mr_step = cutlass.Int32(8)
            q = tidx & cutlass.Int32(3)
            mr_s = tidx >> cutlass.Int32(2)
            mrs_step = cutlass.Int32(64)
        elif nbc == cutlass.Int32(8):
            u = tidx & cutlass.Int32(15)
            mr = tidx >> cutlass.Int32(4)
            mr_step = cutlass.Int32(16)
            q = tidx & cutlass.Int32(1)
            mr_s = tidx >> cutlass.Int32(1)
            mrs_step = cutlass.Int32(128)
        elif nbc == cutlass.Int32(4):
            u = tidx & cutlass.Int32(7)
            mr = tidx >> cutlass.Int32(3)
            mr_step = cutlass.Int32(32)
            q = cutlass.Int32(0)
            mr_s = tidx
            mrs_step = cutlass.Int32(256)

        g_addr = gX_base + cutlass.Uint64(
            cutlass.Int64(m_base + mr) * cutlass.Int64(K) + k_b0_bytes + cutlass.Int64(u << cutlass.Int32(4))
        )
        s_addr = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(RS) + (u << cutlass.Int32(4)))
        g_step = cutlass.Uint64(cutlass.Int64(K) * cutlass.Int64(mr_step))
        s_step = cutlass.Uint32(mr_step * cutlass.Int32(RS))
        while mr < m_valid:
            cp_async16(s_addr, g_addr, src16)
            g_addr = g_addr + g_step
            s_addr = s_addr + s_step
            mr = mr + mr_step

        g_sf_addr = gSX_base + cutlass.Uint64(
            (cutlass.Int64(kp0 + q) * cutlass.Int64(m_pad) + cutlass.Int64(m_base + mr_s)) << cutlass.Int64(2)
        )
        s_sf_addr = xs_b_base + cutlass.Uint32(mr_s * cutlass.Int32(CB) + (q << cutlass.Int32(2)))
        g_sf_step = cutlass.Uint64(cutlass.Int64(mrs_step) << cutlass.Int64(2))
        s_sf_step = cutlass.Uint32(mrs_step * cutlass.Int32(CB))
        while mr_s < m_valid:
            cp_async4_ca(s_sf_addr, g_sf_addr, src4)
            g_sf_addr = g_sf_addr + g_sf_step
            s_sf_addr = s_sf_addr + s_sf_step
            mr_s = mr_s + mrs_step
    else:
        # General division-free nested loop
        units_per_row = nbc << cutlass.Int32(1)
        wpr = nbc >> cutlass.Int32(2)
        mr = cutlass.Int32(0)
        while mr < m_valid:
            m = m_base + mr
            g_row = gX_base + cutlass.Uint64(cutlass.Int64(m) * cutlass.Int64(K) + k_b0_bytes)
            s_row = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(RS))
            u = tidx
            while u < units_per_row:
                cp_async16(s_row + cutlass.Uint32(u << cutlass.Int32(4)), g_row + cutlass.Uint64(u << cutlass.Int32(4)), src16)
                u = u + cutlass.Int32(_THREADS)
            q = tidx
            s_sf_row = xs_b_base + cutlass.Uint32(mr * cutlass.Int32(CB))
            while q < wpr:
                g_sf_addr = gSX_base + cutlass.Uint64(
                    (cutlass.Int64(kp0 + q) * cutlass.Int64(m_pad) + cutlass.Int64(m)) << cutlass.Int64(2)
                )
                cp_async4_ca(s_sf_row + cutlass.Uint32(q << cutlass.Int32(2)), g_sf_addr, src4)
                q = q + cutlass.Int32(_THREADS)
            mr = mr + cutlass.Int32(1)

    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()


# =============================================================================
# Unified RT=1 (8-Step Ring) & RT=2 (4x2=8-Step Ring) Pre-PDL + Cross-TG MMA
# =============================================================================

@cute.jit
def _rt1_preload8(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    ra0: cute.Tensor,
    ra1: cute.Tensor,
    ra2: cute.Tensor,
    ra3: cute.Tensor,
    rws: cute.Tensor,
    tg: cutlass.Int32,
    ntg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    j_valid: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Preload up to 8 weight steps of tile group tg (RT=1) into ring registers."""
    if tg < ntg:
        if j_valid > cutlass.Int32(0):
            g = lane >> cutlass.Int32(2)
            tig = lane & cutlass.Int32(3)
            srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
            gW_base = cutlass.Uint64(W_u8.iterator.toint())
            gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
            n0 = tg << cutlass.Int32(4)
            w_ptr = gW_base + cutlass.Uint64(
                cutlass.Int64(n0 + g) * cutlass.Int64(K)
                + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                + cutlass.Int64(tig << cutlass.Int32(3))
            )
            sw_ptr = gSW_base + cutlass.Uint64(
                (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                 + cutlass.Int64(n0 + srow)) << cutlass.Int64(2)
            )
            w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(K))
            sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))

            if j_valid >= cutlass.Int32(8):
                for u in cutlass.range_constexpr(8):
                    wp = w_ptr + cutlass.Uint64(u * 256)
                    v0, v2 = ldg64_nc_noalloc(wp)
                    v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                    ra0[u] = v0
                    ra1[u] = v1
                    ra2[u] = v2
                    ra3[u] = v3
                    rws[u] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)
            else:
                for u in cutlass.range_constexpr(8):
                    if cutlass.Int32(u) < j_valid:
                        wp = w_ptr + cutlass.Uint64(u * 256)
                        v0, v2 = ldg64_nc_noalloc(wp)
                        v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                        ra0[u] = v0
                        ra1[u] = v1
                        ra2[u] = v2
                        ra3[u] = v3
                        rws[u] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)


@cute.jit
def _rt1_consume_ring(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    ra0: cute.Tensor,
    ra1: cute.Tensor,
    ra2: cute.Tensor,
    ra3: cute.Tensor,
    rws: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    tg: cutlass.Int32,
    tg_next: cutlass.Int32,
    ntg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    j_valid: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
    NC: int,
    RS: int,
    CB: int,
    allow_next: bool,
):
    """Consume preloaded 8-step ring for RT=1 (NC=1, 2, or 4) with optional cross-tg prefetch."""
    if j_valid > cutlass.Int32(0):
        g = lane >> cutlass.Int32(2)
        tig = lane & cutlass.Int32(3)
        srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))

        gW_base = cutlass.Uint64(W_u8.iterator.toint())
        gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
        w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(K))
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))

        xq_ptr = xs_q_base + cutlass.Uint32(g * cutlass.Int32(RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(g * cutlass.Int32(CB) + wk)

        if j_valid == cutlass.Int32(8):
            # Zero-branch K=2048 fast path: all 8 steps already in ring registers!
            has_next = cutlass.Int32(0)
            w_nxt = cutlass.Uint64(0)
            sw_nxt = cutlass.Uint64(0)
            if cutlass.const_expr(allow_next):
                if tg_next < ntg:
                    has_next = cutlass.Int32(1)
                    n_nxt = tg_next << cutlass.Int32(4)
                    w_nxt = gW_base + cutlass.Uint64(
                        cutlass.Int64(n_nxt + g) * cutlass.Int64(K)
                        + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                        + cutlass.Int64(tig << cutlass.Int32(3))
                    )
                    sw_nxt = gSW_base + cutlass.Uint64(
                        (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                         + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                    )
            for u in cutlass.range_constexpr(8):
                if cutlass.const_expr(NC == 1):
                    a0 = ra0[u]
                    a1 = ra1[u]
                    a2 = ra2[u]
                    a3 = ra3[u]
                    ws = rws[u] >> shift
                    if cutlass.const_expr(allow_next):
                        if has_next != cutlass.Int32(0):
                            wp = w_nxt + cutlass.Uint64(u * 256)
                            v0, v2 = ldg64_nc_noalloc(wp)
                            v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                            ra0[u] = v0
                            ra1[u] = v1
                            ra2[u] = v2
                            ra3[u] = v3
                            rws[u] = ldg32_nc(sw_nxt + cutlass.Uint64(u) * sw_step_j)
                    b0, b1 = lds64(xq_ptr + cutlass.Uint32(u * 256))
                    bs = lds8(xb_ptr + cutlass.Uint32(u * 8))
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                        acc[0], acc[1], acc[2], acc[3],
                        a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
                    )
                    acc[0] = r0
                    acc[1] = r1
                    acc[2] = r2
                    acc[3] = r3
                else:
                    ws = rws[u] >> shift
                    for jc in cutlass.range_constexpr(NC):
                        b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * RS + u * 256))
                        bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * CB + u * 8))
                        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                            acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                            ra0[u], ra1[u], ra2[u], ra3[u], b0, b1, ws, bs, 0, 0,
                        )
                        acc[jc, 0] = r0
                        acc[jc, 1] = r1
                        acc[jc, 2] = r2
                        acc[jc, 3] = r3
                    if cutlass.const_expr(allow_next):
                        if has_next != cutlass.Int32(0):
                            wp = w_nxt + cutlass.Uint64(u * 256)
                            v0, v2 = ldg64_nc_noalloc(wp)
                            v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                            ra0[u] = v0
                            ra1[u] = v1
                            ra2[u] = v2
                            ra3[u] = v3
                            rws[u] = ldg32_nc(sw_nxt + cutlass.Uint64(u) * sw_step_j)
        else:
            n0 = tg << cutlass.Int32(4)
            w_ptr = gW_base + cutlass.Uint64(
                cutlass.Int64(n0 + g) * cutlass.Int64(K)
                + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                + cutlass.Int64(tig << cutlass.Int32(3))
                + cutlass.Int64(2048)
            )
            sw_ptr = gSW_base + cutlass.Uint64(
                (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                 + cutlass.Int64(n0 + srow)) << cutlass.Int64(2)
            ) + (sw_step_j << cutlass.Uint64(3))

            jj = cutlass.Int32(0)
            while jj + cutlass.Int32(16) <= j_valid:
                for u in cutlass.range_constexpr(8):
                    if cutlass.const_expr(NC == 1):
                        a0 = ra0[u]
                        a1 = ra1[u]
                        a2 = ra2[u]
                        a3 = ra3[u]
                        ws = rws[u] >> shift

                        wp = w_ptr + cutlass.Uint64(u * 256)
                        v0, v2 = ldg64_nc_noalloc(wp)
                        v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                        ra0[u] = v0
                        ra1[u] = v1
                        ra2[u] = v2
                        ra3[u] = v3
                        rws[u] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)

                        b0, b1 = lds64(xq_ptr + cutlass.Uint32(u * 256))
                        bs = lds8(xb_ptr + cutlass.Uint32(u * 8))
                        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                            acc[0], acc[1], acc[2], acc[3],
                            a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
                        )
                        acc[0] = r0
                        acc[1] = r1
                        acc[2] = r2
                        acc[3] = r3
                    else:
                        ws = rws[u] >> shift
                        for jc in cutlass.range_constexpr(NC):
                            b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * RS + u * 256))
                            bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * CB + u * 8))
                            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                                acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                                ra0[u], ra1[u], ra2[u], ra3[u], b0, b1, ws, bs, 0, 0,
                            )
                            acc[jc, 0] = r0
                            acc[jc, 1] = r1
                            acc[jc, 2] = r2
                            acc[jc, 3] = r3

                        wp = w_ptr + cutlass.Uint64(u * 256)
                        v0, v2 = ldg64_nc_noalloc(wp)
                        v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                        ra0[u] = v0
                        ra1[u] = v1
                        ra2[u] = v2
                        ra3[u] = v3
                        rws[u] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)

                w_ptr = w_ptr + cutlass.Uint64(2048)
                sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(3))
                xq_ptr = xq_ptr + cutlass.Uint32(2048)
                xb_ptr = xb_ptr + cutlass.Uint32(64)
                jj = jj + cutlass.Int32(8)

            has_next = cutlass.Int32(0)
            w_nxt = cutlass.Uint64(0)
            sw_nxt = cutlass.Uint64(0)
            if cutlass.const_expr(allow_next):
                if tg_next < ntg:
                    has_next = cutlass.Int32(1)
                    n_nxt = tg_next << cutlass.Int32(4)
                    w_nxt = gW_base + cutlass.Uint64(
                        cutlass.Int64(n_nxt + g) * cutlass.Int64(K)
                        + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                        + cutlass.Int64(tig << cutlass.Int32(3))
                    )
                    sw_nxt = gSW_base + cutlass.Uint64(
                        (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                         + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                    )

            while jj < j_valid:
                for u in cutlass.range_constexpr(8):
                    step = jj + cutlass.Int32(u)
                    if step < j_valid:
                        if cutlass.const_expr(NC == 1):
                            a0 = ra0[u]
                            a1 = ra1[u]
                            a2 = ra2[u]
                            a3 = ra3[u]
                            ws = rws[u] >> shift

                            if step + cutlass.Int32(8) < j_valid:
                                wp = w_ptr + cutlass.Uint64(u * 256)
                                v0, v2 = ldg64_nc_noalloc(wp)
                                v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                                ra0[u] = v0
                                ra1[u] = v1
                                ra2[u] = v2
                                ra3[u] = v3
                                rws[u] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)
                            else:
                                if cutlass.const_expr(allow_next):
                                    if has_next != cutlass.Int32(0):
                                        wp = w_nxt + cutlass.Uint64(u * 256)
                                        v0, v2 = ldg64_nc_noalloc(wp)
                                        v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                                        ra0[u] = v0
                                        ra1[u] = v1
                                        ra2[u] = v2
                                        ra3[u] = v3
                                        rws[u] = ldg32_nc(sw_nxt + cutlass.Uint64(u) * sw_step_j)

                            b0, b1 = lds64(xq_ptr + cutlass.Uint32(u * 256))
                            bs = lds8(xb_ptr + cutlass.Uint32(u * 8))
                            r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                                acc[0], acc[1], acc[2], acc[3],
                                a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
                            )
                            acc[0] = r0
                            acc[1] = r1
                            acc[2] = r2
                            acc[3] = r3
                        else:
                            ws = rws[u] >> shift
                            for jc in cutlass.range_constexpr(NC):
                                b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * RS + u * 256))
                                bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * CB + u * 8))
                                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                                    acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                                    ra0[u], ra1[u], ra2[u], ra3[u], b0, b1, ws, bs, 0, 0,
                                )
                                acc[jc, 0] = r0
                                acc[jc, 1] = r1
                                acc[jc, 2] = r2
                                acc[jc, 3] = r3

                            if step + cutlass.Int32(8) < j_valid:
                                wp = w_ptr + cutlass.Uint64(u * 256)
                                v0, v2 = ldg64_nc_noalloc(wp)
                                v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                                ra0[u] = v0
                                ra1[u] = v1
                                ra2[u] = v2
                                ra3[u] = v3
                                rws[u] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)
                            else:
                                if cutlass.const_expr(allow_next):
                                    if has_next != cutlass.Int32(0):
                                        wp = w_nxt + cutlass.Uint64(u * 256)
                                        v0, v2 = ldg64_nc_noalloc(wp)
                                        v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                                        ra0[u] = v0
                                        ra1[u] = v1
                                        ra2[u] = v2
                                        ra3[u] = v3
                                        rws[u] = ldg32_nc(sw_nxt + cutlass.Uint64(u) * sw_step_j)

                w_ptr = w_ptr + cutlass.Uint64(2048)
                sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(3))
                xq_ptr = xq_ptr + cutlass.Uint32(2048)
                xb_ptr = xb_ptr + cutlass.Uint32(64)
                jj = jj + cutlass.Int32(8)


@cute.jit
def _rt2_preload8(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    ra0: cute.Tensor,
    ra1: cute.Tensor,
    ra2: cute.Tensor,
    ra3: cute.Tensor,
    rws: cute.Tensor,
    tg: cutlass.Int32,
    ntg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    j_valid: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Preload up to 4 jj x 2 tiles = 8 weight tiles of tile group tg (RT=2) into ring registers."""
    if tg < ntg:
        if j_valid > cutlass.Int32(0):
            g = lane >> cutlass.Int32(2)
            tig = lane & cutlass.Int32(3)
            srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
            gW_base = cutlass.Uint64(W_u8.iterator.toint())
            gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
            n0 = tg << cutlass.Int32(5)
            w_ptr = gW_base + cutlass.Uint64(
                cutlass.Int64(n0 + g) * cutlass.Int64(K)
                + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                + cutlass.Int64(tig << cutlass.Int32(3))
            )
            sw_ptr = gSW_base + cutlass.Uint64(
                (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                 + cutlass.Int64(n0 + srow)) << cutlass.Int64(2)
            )
            w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(K))
            w_tile16 = cutlass.Uint64(cutlass.Int64(16) * cutlass.Int64(K))
            sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))

            if j_valid >= cutlass.Int32(4):
                for u in cutlass.range_constexpr(4):
                    wp0 = w_ptr + cutlass.Uint64(u * 256)
                    sp0 = sw_ptr + cutlass.Uint64(u) * sw_step_j
                    v0, v2 = ldg64_nc_noalloc(wp0)
                    v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                    ra0[u, 0] = v0
                    ra1[u, 0] = v1
                    ra2[u, 0] = v2
                    ra3[u, 0] = v3
                    rws[u, 0] = ldg32_nc(sp0)

                    wp1 = wp0 + w_tile16
                    v0, v2 = ldg64_nc_noalloc(wp1)
                    v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                    ra0[u, 1] = v0
                    ra1[u, 1] = v1
                    ra2[u, 1] = v2
                    ra3[u, 1] = v3
                    rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))
            elif j_valid == cutlass.Int32(2):
                for u in cutlass.range_constexpr(2):
                    wp0 = w_ptr + cutlass.Uint64(u * 256)
                    sp0 = sw_ptr + cutlass.Uint64(u) * sw_step_j
                    v0, v2 = ldg64_nc_noalloc(wp0)
                    v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                    ra0[u, 0] = v0
                    ra1[u, 0] = v1
                    ra2[u, 0] = v2
                    ra3[u, 0] = v3
                    rws[u, 0] = ldg32_nc(sp0)

                    wp1 = wp0 + w_tile16
                    v0, v2 = ldg64_nc_noalloc(wp1)
                    v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                    ra0[u, 1] = v0
                    ra1[u, 1] = v1
                    ra2[u, 1] = v2
                    ra3[u, 1] = v3
                    rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))
            else:
                for u in cutlass.range_constexpr(4):
                    if cutlass.Int32(u) < j_valid:
                        wp0 = w_ptr + cutlass.Uint64(u * 256)
                        sp0 = sw_ptr + cutlass.Uint64(u) * sw_step_j
                        v0, v2 = ldg64_nc_noalloc(wp0)
                        v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                        ra0[u, 0] = v0
                        ra1[u, 0] = v1
                        ra2[u, 0] = v2
                        ra3[u, 0] = v3
                        rws[u, 0] = ldg32_nc(sp0)

                        wp1 = wp0 + w_tile16
                        v0, v2 = ldg64_nc_noalloc(wp1)
                        v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                        ra0[u, 1] = v0
                        ra1[u, 1] = v1
                        ra2[u, 1] = v2
                        ra3[u, 1] = v3
                        rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))


@cute.jit
def _rt2_consume_ring(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    ra0: cute.Tensor,
    ra1: cute.Tensor,
    ra2: cute.Tensor,
    ra3: cute.Tensor,
    rws: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    tg: cutlass.Int32,
    tg_next: cutlass.Int32,
    ntg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    j_valid: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
    RS: int,
    CB: int,
    allow_next: bool,
):
    """Consume preloaded 4x2=8-step ring for RT=2 (NC=1, M<=8) with zero-branch K=512/K=1024 fast paths."""
    if j_valid > cutlass.Int32(0):
        g = lane >> cutlass.Int32(2)
        tig = lane & cutlass.Int32(3)
        srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))

        gW_base = cutlass.Uint64(W_u8.iterator.toint())
        gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
        w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(K))
        w_tile16 = w_row8 << cutlass.Uint64(1)
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))

        xq_base0 = xs_q_base + cutlass.Uint32(g * cutlass.Int32(RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xb_base0 = xs_b_base + cutlass.Uint32(g * cutlass.Int32(CB) + wk)

        if j_valid == cutlass.Int32(2):
            has_next = cutlass.Int32(0)
            w_nxt = cutlass.Uint64(0)
            sw_nxt = cutlass.Uint64(0)
            if cutlass.const_expr(allow_next):
                if tg_next < ntg:
                    has_next = cutlass.Int32(1)
                    n_nxt = tg_next << cutlass.Int32(5)
                    w_nxt = gW_base + cutlass.Uint64(
                        cutlass.Int64(n_nxt + g) * cutlass.Int64(K)
                        + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                        + cutlass.Int64(tig << cutlass.Int32(3))
                    )
                    sw_nxt = gSW_base + cutlass.Uint64(
                        (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                         + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                    )
            for u in cutlass.range_constexpr(2):
                b0, b1 = lds64(xq_base0 + cutlass.Uint32(u * 256))
                bs = lds8(xb_base0 + cutlass.Uint32(u * 8))

                a0 = ra0[u, 0]
                a1 = ra1[u, 0]
                a2 = ra2[u, 0]
                a3 = ra3[u, 0]
                ws0 = rws[u, 0] >> shift
                c0 = ra0[u, 1]
                c1 = ra1[u, 1]
                c2 = ra2[u, 1]
                c3 = ra3[u, 1]
                ws1 = rws[u, 1] >> shift
                if cutlass.const_expr(allow_next):
                    if has_next != cutlass.Int32(0):
                        wp0 = w_nxt + cutlass.Uint64(u * 256)
                        sp0 = sw_nxt + cutlass.Uint64(u) * sw_step_j
                        v0, v2 = ldg64_nc_noalloc(wp0)
                        v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                        ra0[u, 0] = v0
                        ra1[u, 0] = v1
                        ra2[u, 0] = v2
                        ra3[u, 0] = v3
                        rws[u, 0] = ldg32_nc(sp0)
                        wp1 = wp0 + w_tile16
                        v0, v2 = ldg64_nc_noalloc(wp1)
                        v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                        ra0[u, 1] = v0
                        ra1[u, 1] = v1
                        ra2[u, 1] = v2
                        ra3[u, 1] = v3
                        rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                    a0, a1, a2, a3, b0, b1, ws0, bs, 0, 0,
                )
                acc[0, 0] = r0
                acc[0, 1] = r1
                acc[0, 2] = r2
                acc[0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                    c0, c1, c2, c3, b0, b1, ws1, bs, 0, 0,
                )
                acc[1, 0] = r0
                acc[1, 1] = r1
                acc[1, 2] = r2
                acc[1, 3] = r3
        elif j_valid == cutlass.Int32(4):
            has_next = cutlass.Int32(0)
            w_nxt = cutlass.Uint64(0)
            sw_nxt = cutlass.Uint64(0)
            if cutlass.const_expr(allow_next):
                if tg_next < ntg:
                    has_next = cutlass.Int32(1)
                    n_nxt = tg_next << cutlass.Int32(5)
                    w_nxt = gW_base + cutlass.Uint64(
                        cutlass.Int64(n_nxt + g) * cutlass.Int64(K)
                        + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                        + cutlass.Int64(tig << cutlass.Int32(3))
                    )
                    sw_nxt = gSW_base + cutlass.Uint64(
                        (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                         + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                    )
            for u in cutlass.range_constexpr(4):
                b0, b1 = lds64(xq_base0 + cutlass.Uint32(u * 256))
                bs = lds8(xb_base0 + cutlass.Uint32(u * 8))

                a0 = ra0[u, 0]
                a1 = ra1[u, 0]
                a2 = ra2[u, 0]
                a3 = ra3[u, 0]
                ws0 = rws[u, 0] >> shift
                c0 = ra0[u, 1]
                c1 = ra1[u, 1]
                c2 = ra2[u, 1]
                c3 = ra3[u, 1]
                ws1 = rws[u, 1] >> shift
                if cutlass.const_expr(allow_next):
                    if has_next != cutlass.Int32(0):
                        wp0 = w_nxt + cutlass.Uint64(u * 256)
                        sp0 = sw_nxt + cutlass.Uint64(u) * sw_step_j
                        v0, v2 = ldg64_nc_noalloc(wp0)
                        v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                        ra0[u, 0] = v0
                        ra1[u, 0] = v1
                        ra2[u, 0] = v2
                        ra3[u, 0] = v3
                        rws[u, 0] = ldg32_nc(sp0)
                        wp1 = wp0 + w_tile16
                        v0, v2 = ldg64_nc_noalloc(wp1)
                        v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                        ra0[u, 1] = v0
                        ra1[u, 1] = v1
                        ra2[u, 1] = v2
                        ra3[u, 1] = v3
                        rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                    a0, a1, a2, a3, b0, b1, ws0, bs, 0, 0,
                )
                acc[0, 0] = r0
                acc[0, 1] = r1
                acc[0, 2] = r2
                acc[0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                    c0, c1, c2, c3, b0, b1, ws1, bs, 0, 0,
                )
                acc[1, 0] = r0
                acc[1, 1] = r1
                acc[1, 2] = r2
                acc[1, 3] = r3
        else:
            n0 = tg << cutlass.Int32(5)
            w_ptr = gW_base + cutlass.Uint64(
                cutlass.Int64(n0 + g) * cutlass.Int64(K)
                + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                + cutlass.Int64(tig << cutlass.Int32(3))
                + cutlass.Int64(1024)
            )
            sw_ptr = gSW_base + cutlass.Uint64(
                (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                 + cutlass.Int64(n0 + srow)) << cutlass.Int64(2)
            ) + (sw_step_j << cutlass.Uint64(2))

            jj = cutlass.Int32(0)
            while jj + cutlass.Int32(8) <= j_valid:
                xq_ptr = xq_base0 + cutlass.Uint32(jj << cutlass.Int32(8))
                xb_ptr = xb_base0 + cutlass.Uint32(jj << cutlass.Int32(3))
                for u in cutlass.range_constexpr(4):
                    wp0 = w_ptr + cutlass.Uint64(u * 256)
                    sp0 = sw_ptr + cutlass.Uint64(u) * sw_step_j
                    b0, b1 = lds64(xq_ptr + cutlass.Uint32(u * 256))
                    bs = lds8(xb_ptr + cutlass.Uint32(u * 8))

                    a0 = ra0[u, 0]
                    a1 = ra1[u, 0]
                    a2 = ra2[u, 0]
                    a3 = ra3[u, 0]
                    ws = rws[u, 0] >> shift
                    v0, v2 = ldg64_nc_noalloc(wp0)
                    v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                    ra0[u, 0] = v0
                    ra1[u, 0] = v1
                    ra2[u, 0] = v2
                    ra3[u, 0] = v3
                    rws[u, 0] = ldg32_nc(sp0)
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                        a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
                    )
                    acc[0, 0] = r0
                    acc[0, 1] = r1
                    acc[0, 2] = r2
                    acc[0, 3] = r3

                    a0 = ra0[u, 1]
                    a1 = ra1[u, 1]
                    a2 = ra2[u, 1]
                    a3 = ra3[u, 1]
                    ws = rws[u, 1] >> shift
                    wp1 = wp0 + w_tile16
                    v0, v2 = ldg64_nc_noalloc(wp1)
                    v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                    ra0[u, 1] = v0
                    ra1[u, 1] = v1
                    ra2[u, 1] = v2
                    ra3[u, 1] = v3
                    rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                        a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
                    )
                    acc[1, 0] = r0
                    acc[1, 1] = r1
                    acc[1, 2] = r2
                    acc[1, 3] = r3

                w_ptr = w_ptr + cutlass.Uint64(1024)
                sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(2))
                jj = jj + cutlass.Int32(4)

            while jj < j_valid:
                xq_ptr = xq_base0 + cutlass.Uint32(jj << cutlass.Int32(8))
                xb_ptr = xb_base0 + cutlass.Uint32(jj << cutlass.Int32(3))
                for u in cutlass.range_constexpr(4):
                    step = jj + cutlass.Int32(u)
                    if step < j_valid:
                        b0, b1 = lds64(xq_ptr + cutlass.Uint32(u * 256))
                        bs = lds8(xb_ptr + cutlass.Uint32(u * 8))

                        a0 = ra0[u, 0]
                        a1 = ra1[u, 0]
                        a2 = ra2[u, 0]
                        a3 = ra3[u, 0]
                        ws = rws[u, 0] >> shift
                        if step + cutlass.Int32(4) < j_valid:
                            wp0 = w_ptr + cutlass.Uint64(u * 256)
                            v0, v2 = ldg64_nc_noalloc(wp0)
                            v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                            ra0[u, 0] = v0
                            ra1[u, 0] = v1
                            ra2[u, 0] = v2
                            ra3[u, 0] = v3
                            rws[u, 0] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)
                        elif cutlass.const_expr(allow_next):
                            if tg_next < ntg:
                                n_nxt = tg_next << cutlass.Int32(5)
                                wp0_n = gW_base + cutlass.Uint64(
                                    cutlass.Int64(n_nxt + g) * cutlass.Int64(K)
                                    + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                                    + cutlass.Int64(tig << cutlass.Int32(3))
                                    + cutlass.Int64(u * 256)
                                )
                                sp0_n = gSW_base + cutlass.Uint64(
                                    (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                                     + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                                ) + cutlass.Uint64(u) * sw_step_j
                                v0, v2 = ldg64_nc_noalloc(wp0_n)
                                v1, v3 = ldg64_nc_noalloc(wp0_n + w_row8)
                                ra0[u, 0] = v0
                                ra1[u, 0] = v1
                                ra2[u, 0] = v2
                                ra3[u, 0] = v3
                                rws[u, 0] = ldg32_nc(sp0_n)
                        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                            a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
                        )
                        acc[0, 0] = r0
                        acc[0, 1] = r1
                        acc[0, 2] = r2
                        acc[0, 3] = r3

                        a0 = ra0[u, 1]
                        a1 = ra1[u, 1]
                        a2 = ra2[u, 1]
                        a3 = ra3[u, 1]
                        ws = rws[u, 1] >> shift
                        if step + cutlass.Int32(4) < j_valid:
                            wp1 = w_ptr + cutlass.Uint64(u * 256) + w_tile16
                            v0, v2 = ldg64_nc_noalloc(wp1)
                            v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                            ra0[u, 1] = v0
                            ra1[u, 1] = v1
                            ra2[u, 1] = v2
                            ra3[u, 1] = v3
                            rws[u, 1] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j + cutlass.Uint64(64))
                        elif cutlass.const_expr(allow_next):
                            if tg_next < ntg:
                                n_nxt = tg_next << cutlass.Int32(5)
                                wp1_n = gW_base + cutlass.Uint64(
                                    cutlass.Int64(n_nxt + g) * cutlass.Int64(K)
                                    + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                                    + cutlass.Int64(tig << cutlass.Int32(3))
                                    + cutlass.Int64(u * 256)
                                ) + w_tile16
                                sp1_n = gSW_base + cutlass.Uint64(
                                    (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                                     + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                                ) + cutlass.Uint64(u) * sw_step_j + cutlass.Uint64(64)
                                v0, v2 = ldg64_nc_noalloc(wp1_n)
                                v1, v3 = ldg64_nc_noalloc(wp1_n + w_row8)
                                ra0[u, 1] = v0
                                ra1[u, 1] = v1
                                ra2[u, 1] = v2
                                ra3[u, 1] = v3
                                rws[u, 1] = ldg32_nc(sp1_n)
                        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                            acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                            a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
                        )
                        acc[1, 0] = r0
                        acc[1, 1] = r1
                        acc[1, 2] = r2
                        acc[1, 3] = r3

                w_ptr = w_ptr + cutlass.Uint64(1024)
                sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(2))
                jj = jj + cutlass.Int32(4)


# =============================================================================
# Deterministic Cross-Warp SMEM Reduction & Epilogue Helpers
# =============================================================================

@cute.jit
def _smallm_m8_rt1_reduce_store(
    acc: cute.Tensor,
    red_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    tg: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    tidx: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
    need_tail_barrier: cutlass.Int32,
):
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    col0 = tig << cutlass.Int32(1)
    col1 = col0 + cutlass.Int32(1)

    base_c0 = (wk * cutlass.Int32(_M8_RT1_MTILE) + col0) * cutlass.Int32(_RED_STRIDE)
    base_c1 = (wk * cutlass.Int32(_M8_RT1_MTILE) + col1) * cutlass.Int32(_RED_STRIDE)
    sts_f32(red_base + cutlass.Uint32((base_c0 + g) << cutlass.Int32(2)), acc[0])
    sts_f32(red_base + cutlass.Uint32((base_c1 + g) << cutlass.Int32(2)), acc[1])
    sts_f32(red_base + cutlass.Uint32((base_c0 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[2])
    sts_f32(red_base + cutlass.Uint32((base_c1 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[3])
    cute.arch.barrier()

    total_out = M << cutlass.Int32(4)
    if tidx < total_out:
        m = tidx >> cutlass.Int32(4)
        r16 = tidx & cutlass.Int32(15)
        v = lds_f32(red_base + cutlass.Uint32((m * cutlass.Int32(_RED_STRIDE) + r16) << cutlass.Int32(2)))
        for wk2 in cutlass.range_constexpr(1, _KW):
            idx_r = (cutlass.Int32(wk2 * _M8_RT1_MTILE) + m) * cutlass.Int32(_RED_STRIDE) + r16
            v = add_rn_f32(v, lds_f32(red_base + cutlass.Uint32(idx_r << cutlass.Int32(2))))
        n = (tg << cutlass.Int32(4)) + r16
        out_idx = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(n)
        if (has_bias | has_res | act_code) != cutlass.Int32(0):
            b_val = cutlass.Float32(0.0)
            if has_bias != cutlass.Int32(0):
                b_val = bf16_u16_to_f32(bias_u16[n])
            r_val = cutlass.Float32(0.0)
            if has_res != cutlass.Int32(0):
                r_val = bf16_u16_to_f32(res_u16[out_idx])
            v = apply_dense_epilogue(v, has_bias, b_val, has_res, r_val, act_code)
        D_u16[out_idx] = f32_to_bf16_u16(v)
    if need_tail_barrier != cutlass.Int32(0):
        cute.arch.barrier()


@cute.jit
def _smallm_m8_reduce_store(
    acc: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    tg: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    need_tail_barrier: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    red_base = xs_q_base + cutlass.Uint32(_M8_XQ_BYTES + _M8_XB_BYTES)
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    col0 = tig << cutlass.Int32(1)
    col1 = col0 + cutlass.Int32(1)

    for t in cutlass.range_constexpr(_M8_RT):
        wt = wk * cutlass.Int32(_M8_RT) + cutlass.Int32(t)
        base_c0 = (wt * cutlass.Int32(_M8_MTILE) + col0) * cutlass.Int32(_RED_STRIDE)
        base_c1 = (wt * cutlass.Int32(_M8_MTILE) + col1) * cutlass.Int32(_RED_STRIDE)
        sts_f32(red_base + cutlass.Uint32((base_c0 + g) << cutlass.Int32(2)), acc[t, 0])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g) << cutlass.Int32(2)), acc[t, 1])
        sts_f32(red_base + cutlass.Uint32((base_c0 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[t, 2])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[t, 3])
    cute.arch.barrier()

    total_out = M << cutlass.Int32(5)
    if tidx < total_out:
        m = tidx >> cutlass.Int32(5)
        r = tidx & cutlass.Int32(31)
        t = r >> cutlass.Int32(4)
        r16 = r & cutlass.Int32(15)
        v = lds_f32(red_base + cutlass.Uint32(((t * cutlass.Int32(_M8_MTILE) + m) * cutlass.Int32(_RED_STRIDE) + r16) << cutlass.Int32(2)))
        for wk2 in cutlass.range_constexpr(1, _KW):
            idx_r = ((cutlass.Int32(wk2 * _M8_RT) + t) * cutlass.Int32(_M8_MTILE) + m) * cutlass.Int32(_RED_STRIDE) + r16
            v = add_rn_f32(v, lds_f32(red_base + cutlass.Uint32(idx_r << cutlass.Int32(2))))
        n = (tg << cutlass.Int32(5)) + r
        out_idx = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(n)
        if (has_bias | has_res | act_code) != cutlass.Int32(0):
            b_val = cutlass.Float32(0.0)
            if has_bias != cutlass.Int32(0):
                b_val = bf16_u16_to_f32(bias_u16[n])
            r_val = cutlass.Float32(0.0)
            if has_res != cutlass.Int32(0):
                r_val = bf16_u16_to_f32(res_u16[out_idx])
            v = apply_dense_epilogue(v, has_bias, b_val, has_res, r_val, act_code)
        D_u16[out_idx] = f32_to_bf16_u16(v)
    if need_tail_barrier != cutlass.Int32(0):
        cute.arch.barrier()


@cute.jit
def _smallm_m16_reduce_store(
    acc: cute.Tensor,
    red_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    tg: cutlass.Int32,
    m_base: cutlass.Int32,
    m_cur: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    tidx: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
    need_tail_barrier: cutlass.Int32,
):
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    for jc in cutlass.range_constexpr(2):
        col0 = cutlass.Int32(jc * 8) + (tig << cutlass.Int32(1))
        col1 = col0 + cutlass.Int32(1)
        base_c0 = (wk * cutlass.Int32(_M64_M16_MTILE) + col0) * cutlass.Int32(_RED_STRIDE)
        base_c1 = (wk * cutlass.Int32(_M64_M16_MTILE) + col1) * cutlass.Int32(_RED_STRIDE)
        sts_f32(red_base + cutlass.Uint32((base_c0 + g) << cutlass.Int32(2)), acc[jc, 0])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g) << cutlass.Int32(2)), acc[jc, 1])
        sts_f32(red_base + cutlass.Uint32((base_c0 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[jc, 2])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[jc, 3])
    cute.arch.barrier()

    total_out = m_cur << cutlass.Int32(4)
    if tidx < total_out:
        mr = tidx >> cutlass.Int32(4)
        r16 = tidx & cutlass.Int32(15)
        v = lds_f32(red_base + cutlass.Uint32((mr * cutlass.Int32(_RED_STRIDE) + r16) << cutlass.Int32(2)))
        for wk2 in cutlass.range_constexpr(1, _KW):
            idx_r = (cutlass.Int32(wk2 * _M64_M16_MTILE) + mr) * cutlass.Int32(_RED_STRIDE) + r16
            v = add_rn_f32(v, lds_f32(red_base + cutlass.Uint32(idx_r << cutlass.Int32(2))))
        m = m_base + mr
        n = (tg << cutlass.Int32(4)) + r16
        out_idx = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(n)
        if (has_bias | has_res | act_code) != cutlass.Int32(0):
            b_val = cutlass.Float32(0.0)
            if has_bias != cutlass.Int32(0):
                b_val = bf16_u16_to_f32(bias_u16[n])
            r_val = cutlass.Float32(0.0)
            if has_res != cutlass.Int32(0):
                r_val = bf16_u16_to_f32(res_u16[out_idx])
            v = apply_dense_epilogue(v, has_bias, b_val, has_res, r_val, act_code)
        D_u16[out_idx] = f32_to_bf16_u16(v)
    if need_tail_barrier != cutlass.Int32(0):
        cute.arch.barrier()


@cute.jit
def _smallm_m32_reduce_store(
    acc: cute.Tensor,
    red_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    tg: cutlass.Int32,
    m_base: cutlass.Int32,
    m_cur: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    tidx: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
    need_tail_barrier: cutlass.Int32,
):
    """Deterministic cross-warp reduction for M_TILE=32 (separate 20480 B red buffer, no alias barrier!)."""
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    for jc in cutlass.range_constexpr(4):
        col0 = cutlass.Int32(jc * 8) + (tig << cutlass.Int32(1))
        col1 = col0 + cutlass.Int32(1)
        base_c0 = (wk * cutlass.Int32(_M64_MTILE) + col0) * cutlass.Int32(_RED_STRIDE)
        base_c1 = (wk * cutlass.Int32(_M64_MTILE) + col1) * cutlass.Int32(_RED_STRIDE)
        sts_f32(red_base + cutlass.Uint32((base_c0 + g) << cutlass.Int32(2)), acc[jc, 0])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g) << cutlass.Int32(2)), acc[jc, 1])
        sts_f32(red_base + cutlass.Uint32((base_c0 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[jc, 2])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[jc, 3])
    cute.arch.barrier()

    total_out = m_cur << cutlass.Int32(4)
    n_base = tg << cutlass.Int32(4)
    has_epi = has_bias | has_res | act_code
    o = tidx
    while o < total_out:
        mr = o >> cutlass.Int32(4)
        r16 = o & cutlass.Int32(15)
        v = lds_f32(red_base + cutlass.Uint32((mr * cutlass.Int32(_RED_STRIDE) + r16) << cutlass.Int32(2)))
        for wk2 in cutlass.range_constexpr(1, _KW):
            idx_r = (cutlass.Int32(wk2 * _M64_MTILE) + mr) * cutlass.Int32(_RED_STRIDE) + r16
            v = add_rn_f32(v, lds_f32(red_base + cutlass.Uint32(idx_r << cutlass.Int32(2))))
        m = m_base + mr
        n = n_base + r16
        out_idx = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(n)
        if has_epi != cutlass.Int32(0):
            b_val = cutlass.Float32(0.0)
            if has_bias != cutlass.Int32(0):
                b_val = bf16_u16_to_f32(bias_u16[n])
            r_val = cutlass.Float32(0.0)
            if has_res != cutlass.Int32(0):
                r_val = bf16_u16_to_f32(res_u16[out_idx])
            v = apply_dense_epilogue(v, has_bias, b_val, has_res, r_val, act_code)
        D_u16[out_idx] = f32_to_bf16_u16(v)
        o = o + cutlass.Int32(_THREADS)
    if need_tail_barrier != cutlass.Int32(0):
        cute.arch.barrier()


# =============================================================================
# 1. dense_smallm_bf16x_m8_rt1_sm120 (G2 fused, M in 1..8, RT=1, 1 CTA/SM GPC-spread)
# =============================================================================

@cute.kernel
def _dense_smallm_bf16x_m8_rt1_kernel(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_RT1_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_RT1_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_RT1_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if nb <= cutlass.Int32(_M8_RT1_CB):
        b_rem = nb - wk
        j_valid = cutlass.Int32(0)
        if b_rem > cutlass.Int32(0):
            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

        # Pre-PDL: issue all 8 weight steps of first tile group BEFORE waiting & BEFORE X staging!
        _rt1_preload8(
            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
            bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
        )
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

        _stage_x_bf16(
            X_i64, xs_q_base, xs_b_base, K,
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RT1_RS, _M8_RT1_CB,
        )

        tg = bidx
        while tg < ntg:
            tg_next = tg + gdim
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            acc.fill(0.0)
            _rt1_consume_ring(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                xs_q_base, xs_b_base, acc,
                tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                1, _M8_RT1_RS, _M8_RT1_CB, True,
            )
            need_bar = cutlass.Int32(0)
            if tg_next < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_rt1_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg_next
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M8_RT1_CB)
                if rem < nbc:
                    nbc = rem
                b_rem = nbc - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                )
                _stage_x_bf16(
                    X_i64, xs_q_base, xs_b_base, K,
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RT1_RS, _M8_RT1_CB,
                )
                _rt1_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    1, _M8_RT1_RS, _M8_RT1_CB, False,
                )
                if chunk_b0 + cutlass.Int32(_M8_RT1_CB) < nb:
                    cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_RT1_CB)
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_rt1_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg + gdim


@cute.jit
def dense_smallm_bf16x_m8_rt1_sm120(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_smallm_bf16x_m8_rt1_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_bf16x_m8_rt1_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 2. dense_smallm_prequant_m8_rt1_sm120 (G1 prequant, M in 1..8, RT=1, 1 CTA/SM)
# =============================================================================

@cute.kernel
def _dense_smallm_prequant_m8_rt1_kernel(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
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
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_RT1_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_RT1_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_RT1_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if nb <= cutlass.Int32(_M8_RT1_CB):
        b_rem = nb - wk
        j_valid = cutlass.Int32(0)
        if b_rem > cutlass.Int32(0):
            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

        _rt1_preload8(
            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
            bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
        )
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

        _stage_x_prequant(
            X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RT1_RS, _M8_RT1_CB,
        )

        tg = bidx
        while tg < ntg:
            tg_next = tg + gdim
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            acc.fill(0.0)
            _rt1_consume_ring(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                xs_q_base, xs_b_base, acc,
                tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                1, _M8_RT1_RS, _M8_RT1_CB, True,
            )
            need_bar = cutlass.Int32(0)
            if tg_next < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_rt1_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg_next
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M8_RT1_CB)
                if rem < nbc:
                    nbc = rem
                b_rem = nbc - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                )
                _stage_x_prequant(
                    X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RT1_RS, _M8_RT1_CB,
                )
                _rt1_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    1, _M8_RT1_RS, _M8_RT1_CB, False,
                )
                if chunk_b0 + cutlass.Int32(_M8_RT1_CB) < nb:
                    cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_RT1_CB)
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_rt1_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg + gdim


@cute.jit
def dense_smallm_prequant_m8_rt1_sm120(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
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
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    X_u8, W_u8, SX_i32, SW_i32, D_u16 = smallm_prequant_views(X_u8, W_u8, SX_i32, SW_i32, D_u16)
    if pdl != cutlass.Int32(0):
        _dense_smallm_prequant_m8_rt1_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_prequant_m8_rt1_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 3. dense_smallm_bf16x_m8_sm120 (G2 fused, M in 1..8, RT=2 -> 32 N-rows/CTA)
# =============================================================================

@cute.kernel
def _dense_smallm_bf16x_m8_kernel(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(5)

    ra0 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)

    if nb <= cutlass.Int32(_M8_CB):
        b_rem = nb - wk
        j_valid = cutlass.Int32(0)
        if b_rem > cutlass.Int32(0):
            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

        _rt2_preload8(
            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
            bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
        )
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

        _stage_x_bf16(
            X_i64, xs_q_base, xs_b_base, K,
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RS, _M8_CB,
        )

        tg = bidx
        while tg < ntg:
            tg_next = tg + gdim
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4), stride=(4, 1)), cutlass.Float32)
            acc.fill(0.0)
            _rt2_consume_ring(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                xs_q_base, xs_b_base, acc,
                tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                _M8_RS, _M8_CB, True,
            )
            need_bar = cutlass.Int32(0)
            if tg_next < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, xs_q_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, need_bar,
            )
            tg = tg_next
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4), stride=(4, 1)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M8_CB)
                if rem < nbc:
                    nbc = rem
                b_rem = nbc - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                _rt2_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                )
                _stage_x_bf16(
                    X_i64, xs_q_base, xs_b_base, K,
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RS, _M8_CB,
                )
                _rt2_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    _M8_RS, _M8_CB, False,
                )
                if chunk_b0 + cutlass.Int32(_M8_CB) < nb:
                    cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_CB)
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, xs_q_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, need_bar,
            )
            tg = tg + gdim


@cute.jit
def dense_smallm_bf16x_m8_sm120(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_smallm_bf16x_m8_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_bf16x_m8_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 4. dense_smallm_prequant_m8_sm120 (G1 prequant, M in 1..8, RT=2 -> 32 N-rows/CTA)
# =============================================================================

@cute.kernel
def _dense_smallm_prequant_m8_kernel(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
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
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(5)

    ra0 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)

    if nb <= cutlass.Int32(_M8_CB):
        b_rem = nb - wk
        j_valid = cutlass.Int32(0)
        if b_rem > cutlass.Int32(0):
            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

        _rt2_preload8(
            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
            bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
        )
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

        _stage_x_prequant(
            X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RS, _M8_CB,
        )

        tg = bidx
        while tg < ntg:
            tg_next = tg + gdim
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4), stride=(4, 1)), cutlass.Float32)
            acc.fill(0.0)
            _rt2_consume_ring(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                xs_q_base, xs_b_base, acc,
                tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                _M8_RS, _M8_CB, True,
            )
            need_bar = cutlass.Int32(0)
            if tg_next < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, xs_q_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, need_bar,
            )
            tg = tg_next
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4), stride=(4, 1)), cutlass.Float32)
            acc.fill(0.0)
            chunk_b0 = cutlass.Int32(0)
            while chunk_b0 < nb:
                rem = nb - chunk_b0
                nbc = cutlass.Int32(_M8_CB)
                if rem < nbc:
                    nbc = rem
                b_rem = nbc - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                _rt2_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                )
                _stage_x_prequant(
                    X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RS, _M8_CB,
                )
                _rt2_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    _M8_RS, _M8_CB, False,
                )
                if chunk_b0 + cutlass.Int32(_M8_CB) < nb:
                    cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_CB)
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, xs_q_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, need_bar,
            )
            tg = tg + gdim


@cute.jit
def dense_smallm_prequant_m8_sm120(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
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
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    X_u8, W_u8, SX_i32, SW_i32, D_u16 = smallm_prequant_views(X_u8, W_u8, SX_i32, SW_i32, D_u16)
    if pdl != cutlass.Int32(0):
        _dense_smallm_prequant_m8_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_prequant_m8_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 5. dense_smallm_bf16x_m16_rt1_sm120 (G2 fused, M in 9..64 via grid.y=1..4, RT=1, 2 CTAs/SM)
# =============================================================================

@cute.kernel
def _dense_smallm_bf16x_m16_rt1_kernel(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M16_RT1_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M16_RT1_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M16_RT1_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)
    m_base = bidy << cutlass.Int32(4)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M16_RT1_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if nb <= cutlass.Int32(_M16_RT1_CB):
            b_rem = nb - wk
            j_valid = cutlass.Int32(0)
            if b_rem > cutlass.Int32(0):
                j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

            _rt1_preload8(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
            )
            # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
            # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
            # reads W / SW before its wait (REVERT_NOTES.md section 3).
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

            _stage_x_bf16(
                X_i64, xs_q_base, xs_b_base, K,
                m_base, m_cur, cutlass.Int32(0), nb, tidx,
                _M16_RT1_RS, _M16_RT1_CB,
            )

            tg = bidx
            while tg < ntg:
                tg_next = tg + gdim
                acc = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                acc.fill(0.0)
                _rt1_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                    2, _M16_RT1_RS, _M16_RT1_CB, True,
                )
                need_bar = cutlass.Int32(0)
                if tg_next < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg_next
        else:
            # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
            # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
            # reads W / SW before its wait (REVERT_NOTES.md section 3).
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
            tg = bidx
            while tg < ntg:
                acc = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                acc.fill(0.0)
                chunk_b0 = cutlass.Int32(0)
                while chunk_b0 < nb:
                    rem = nb - chunk_b0
                    nbc = cutlass.Int32(_M16_RT1_CB)
                    if rem < nbc:
                        nbc = rem
                    b_rem = nbc - wk
                    j_valid = cutlass.Int32(0)
                    if b_rem > cutlass.Int32(0):
                        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                    _rt1_preload8(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    )
                    _stage_x_bf16(
                        X_i64, xs_q_base, xs_b_base, K,
                        m_base, m_cur, chunk_b0, nbc, tidx,
                        _M16_RT1_RS, _M16_RT1_CB,
                    )
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        2, _M16_RT1_RS, _M16_RT1_CB, False,
                    )
                    if chunk_b0 + cutlass.Int32(_M16_RT1_CB) < nb:
                        cute.arch.barrier()
                    chunk_b0 = chunk_b0 + cutlass.Int32(_M16_RT1_CB)
                need_bar = cutlass.Int32(0)
                if tg + gdim < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg + gdim
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_bf16x_m16_rt1_sm120(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    grid_y: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_smallm_bf16x_m16_rt1_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_bf16x_m16_rt1_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 6. dense_smallm_prequant_m16_rt1_sm120 (G1 prequant, M in 9..64 via grid.y=1..4, RT=1, 2 CTAs/SM)
# =============================================================================

@cute.kernel
def _dense_smallm_prequant_m16_rt1_kernel(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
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
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M16_RT1_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M16_RT1_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M16_RT1_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)
    m_base = bidy << cutlass.Int32(4)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M16_RT1_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if nb <= cutlass.Int32(_M16_RT1_CB):
            b_rem = nb - wk
            j_valid = cutlass.Int32(0)
            if b_rem > cutlass.Int32(0):
                j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

            _rt1_preload8(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
            )
            # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
            # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
            # reads W / SW before its wait (REVERT_NOTES.md section 3).
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

            _stage_x_prequant(
                X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                m_base, m_cur, cutlass.Int32(0), nb, tidx,
                _M16_RT1_RS, _M16_RT1_CB,
            )

            tg = bidx
            while tg < ntg:
                tg_next = tg + gdim
                acc = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                acc.fill(0.0)
                _rt1_consume_ring(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                    2, _M16_RT1_RS, _M16_RT1_CB, True,
                )
                need_bar = cutlass.Int32(0)
                if tg_next < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg_next
        else:
            # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
            # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
            # reads W / SW before its wait (REVERT_NOTES.md section 3).
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
            tg = bidx
            while tg < ntg:
                acc = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                acc.fill(0.0)
                chunk_b0 = cutlass.Int32(0)
                while chunk_b0 < nb:
                    rem = nb - chunk_b0
                    nbc = cutlass.Int32(_M16_RT1_CB)
                    if rem < nbc:
                        nbc = rem
                    b_rem = nbc - wk
                    j_valid = cutlass.Int32(0)
                    if b_rem > cutlass.Int32(0):
                        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                    _rt1_preload8(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    )
                    _stage_x_prequant(
                        X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                        m_base, m_cur, chunk_b0, nbc, tidx,
                        _M16_RT1_RS, _M16_RT1_CB,
                    )
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        2, _M16_RT1_RS, _M16_RT1_CB, False,
                    )
                    if chunk_b0 + cutlass.Int32(_M16_RT1_CB) < nb:
                        cute.arch.barrier()
                    chunk_b0 = chunk_b0 + cutlass.Int32(_M16_RT1_CB)
                need_bar = cutlass.Int32(0)
                if tg + gdim < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg + gdim
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_prequant_m16_rt1_sm120(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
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
    grid_x: cutlass.Int32,
    grid_y: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    X_u8, W_u8, SX_i32, SW_i32, D_u16 = smallm_prequant_views(X_u8, W_u8, SX_i32, SW_i32, D_u16)
    if pdl != cutlass.Int32(0):
        _dense_smallm_prequant_m16_rt1_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_prequant_m16_rt1_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 7. dense_smallm_bf16x_sm120 (G2 fused, M in 9..64 via grid.y=1..2, RT=1, 87 KiB)
# =============================================================================

@cute.kernel
def _dense_smallm_bf16x_kernel(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M64_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)
    m_base = bidy << cutlass.Int32(5)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M64_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if m_cur <= cutlass.Int32(_M64_M16_MTILE):
            xs_b_m16 = xs_q_base + cutlass.Uint32(_M64_M16_XQ_BYTES)
            red_m16 = xs_b_m16 + cutlass.Uint32(_M64_M16_XB_BYTES)
            if nb <= cutlass.Int32(_M64_M16_CB):
                b_rem = nb - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

                _stage_x_bf16(
                    X_i64, xs_q_base, xs_b_m16, K,
                    m_base, m_cur, cutlass.Int32(0), nb, tidx,
                    _M64_M16_RS, _M64_M16_CB,
                )
                tg = bidx
                while tg < ntg:
                    tg_next = tg + gdim
                    acc16 = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                    acc16.fill(0.0)
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_m16, acc16,
                        tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                        2, _M64_M16_RS, _M64_M16_CB, True,
                    )
                    need_bar = cutlass.Int32(0)
                    if tg_next < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m16_reduce_store(
                        acc16, red_m16, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg_next
            else:
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
                tg = bidx
                while tg < ntg:
                    acc16 = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                    acc16.fill(0.0)
                    chunk_b0 = cutlass.Int32(0)
                    while chunk_b0 < nb:
                        rem = nb - chunk_b0
                        nbc = cutlass.Int32(_M64_M16_CB)
                        if rem < nbc:
                            nbc = rem
                        b_rem = nbc - wk
                        j_valid = cutlass.Int32(0)
                        if b_rem > cutlass.Int32(0):
                            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                        _rt1_preload8(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        )
                        _stage_x_bf16(
                            X_i64, xs_q_base, xs_b_m16, K,
                            m_base, m_cur, chunk_b0, nbc, tidx,
                            _M64_M16_RS, _M64_M16_CB,
                        )
                        _rt1_consume_ring(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            xs_q_base, xs_b_m16, acc16,
                            tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                            2, _M64_M16_RS, _M64_M16_CB, False,
                        )
                        if chunk_b0 + cutlass.Int32(_M64_M16_CB) < nb:
                            cute.arch.barrier()
                        chunk_b0 = chunk_b0 + cutlass.Int32(_M64_M16_CB)
                    need_bar = cutlass.Int32(0)
                    if tg + gdim < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m16_reduce_store(
                        acc16, red_m16, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg + gdim
        else:
            xs_b_base = xs_q_base + cutlass.Uint32(_M64_XQ_BYTES)
            red_base = xs_b_base + cutlass.Uint32(_M64_XB_BYTES)
            if nb <= cutlass.Int32(_M64_CB):
                b_rem = nb - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

                _stage_x_bf16(
                    X_i64, xs_q_base, xs_b_base, K,
                    m_base, m_cur, cutlass.Int32(0), nb, tidx,
                    _M64_RS, _M64_CB,
                )
                tg = bidx
                while tg < ntg:
                    tg_next = tg + gdim
                    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
                    acc.fill(0.0)
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                        4, _M64_RS, _M64_CB, True,
                    )
                    need_bar = cutlass.Int32(0)
                    if tg_next < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m32_reduce_store(
                        acc, red_base, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg_next
            else:
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
                tg = bidx
                while tg < ntg:
                    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
                    acc.fill(0.0)
                    chunk_b0 = cutlass.Int32(0)
                    while chunk_b0 < nb:
                        rem = nb - chunk_b0
                        nbc = cutlass.Int32(_M64_CB)
                        if rem < nbc:
                            nbc = rem
                        b_rem = nbc - wk
                        j_valid = cutlass.Int32(0)
                        if b_rem > cutlass.Int32(0):
                            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                        _rt1_preload8(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        )
                        _stage_x_bf16(
                            X_i64, xs_q_base, xs_b_base, K,
                            m_base, m_cur, chunk_b0, nbc, tidx,
                            _M64_RS, _M64_CB,
                        )
                        _rt1_consume_ring(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            xs_q_base, xs_b_base, acc,
                            tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                            4, _M64_RS, _M64_CB, False,
                        )
                        if chunk_b0 + cutlass.Int32(_M64_CB) < nb:
                            cute.arch.barrier()
                        chunk_b0 = chunk_b0 + cutlass.Int32(_M64_CB)
                    need_bar = cutlass.Int32(0)
                    if tg + gdim < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m32_reduce_store(
                        acc, red_base, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg + gdim
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_bf16x_sm120(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    grid_y: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_smallm_bf16x_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_bf16x_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


# =============================================================================
# 8. dense_smallm_prequant_sm120 (G1 prequant, M in 9..64 via grid.y=1..2, RT=1)
# =============================================================================

@cute.kernel
def _dense_smallm_prequant_kernel(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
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
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M64_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)
    m_base = bidy << cutlass.Int32(5)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M64_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if m_cur <= cutlass.Int32(_M64_M16_MTILE):
            xs_b_m16 = xs_q_base + cutlass.Uint32(_M64_M16_XQ_BYTES)
            red_m16 = xs_b_m16 + cutlass.Uint32(_M64_M16_XB_BYTES)
            if nb <= cutlass.Int32(_M64_M16_CB):
                b_rem = nb - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

                _stage_x_prequant(
                    X_u8, SX_i32, xs_q_base, xs_b_m16, K, m_pad,
                    m_base, m_cur, cutlass.Int32(0), nb, tidx,
                    _M64_M16_RS, _M64_M16_CB,
                )
                tg = bidx
                while tg < ntg:
                    tg_next = tg + gdim
                    acc16 = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                    acc16.fill(0.0)
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_m16, acc16,
                        tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                        2, _M64_M16_RS, _M64_M16_CB, True,
                    )
                    need_bar = cutlass.Int32(0)
                    if tg_next < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m16_reduce_store(
                        acc16, red_m16, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg_next
            else:
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
                tg = bidx
                while tg < ntg:
                    acc16 = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                    acc16.fill(0.0)
                    chunk_b0 = cutlass.Int32(0)
                    while chunk_b0 < nb:
                        rem = nb - chunk_b0
                        nbc = cutlass.Int32(_M64_M16_CB)
                        if rem < nbc:
                            nbc = rem
                        b_rem = nbc - wk
                        j_valid = cutlass.Int32(0)
                        if b_rem > cutlass.Int32(0):
                            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                        _rt1_preload8(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        )
                        _stage_x_prequant(
                            X_u8, SX_i32, xs_q_base, xs_b_m16, K, m_pad,
                            m_base, m_cur, chunk_b0, nbc, tidx,
                            _M64_M16_RS, _M64_M16_CB,
                        )
                        _rt1_consume_ring(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            xs_q_base, xs_b_m16, acc16,
                            tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                            2, _M64_M16_RS, _M64_M16_CB, False,
                        )
                        if chunk_b0 + cutlass.Int32(_M64_M16_CB) < nb:
                            cute.arch.barrier()
                        chunk_b0 = chunk_b0 + cutlass.Int32(_M64_M16_CB)
                    need_bar = cutlass.Int32(0)
                    if tg + gdim < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m16_reduce_store(
                        acc16, red_m16, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg + gdim
        else:
            xs_b_base = xs_q_base + cutlass.Uint32(_M64_XQ_BYTES)
            red_base = xs_b_base + cutlass.Uint32(_M64_XB_BYTES)
            if nb <= cutlass.Int32(_M64_CB):
                b_rem = nb - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

                _stage_x_prequant(
                    X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                    m_base, m_cur, cutlass.Int32(0), nb, tidx,
                    _M64_RS, _M64_CB,
                )
                tg = bidx
                while tg < ntg:
                    tg_next = tg + gdim
                    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
                    acc.fill(0.0)
                    _rt1_consume_ring(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                        4, _M64_RS, _M64_CB, True,
                    )
                    need_bar = cutlass.Int32(0)
                    if tg_next < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m32_reduce_store(
                        acc, red_base, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg_next
            else:
                # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
                # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
                # reads W / SW before its wait (REVERT_NOTES.md section 3).
                pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
                tg = bidx
                while tg < ntg:
                    acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
                    acc.fill(0.0)
                    chunk_b0 = cutlass.Int32(0)
                    while chunk_b0 < nb:
                        rem = nb - chunk_b0
                        nbc = cutlass.Int32(_M64_CB)
                        if rem < nbc:
                            nbc = rem
                        b_rem = nbc - wk
                        j_valid = cutlass.Int32(0)
                        if b_rem > cutlass.Int32(0):
                            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                        _rt1_preload8(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        )
                        _stage_x_prequant(
                            X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                            m_base, m_cur, chunk_b0, nbc, tidx,
                            _M64_RS, _M64_CB,
                        )
                        _rt1_consume_ring(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            xs_q_base, xs_b_base, acc,
                            tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                            4, _M64_RS, _M64_CB, False,
                        )
                        if chunk_b0 + cutlass.Int32(_M64_CB) < nb:
                            cute.arch.barrier()
                        chunk_b0 = chunk_b0 + cutlass.Int32(_M64_CB)
                    need_bar = cutlass.Int32(0)
                    if tg + gdim < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m32_reduce_store(
                        acc, red_base, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg + gdim
    else:
        # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
        # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
        # reads W / SW before its wait (REVERT_NOTES.md section 3).
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_prequant_sm120(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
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
    grid_x: cutlass.Int32,
    grid_y: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    X_u8, W_u8, SX_i32, SW_i32, D_u16 = smallm_prequant_views(X_u8, W_u8, SX_i32, SW_i32, D_u16)
    if pdl != cutlass.Int32(0):
        _dense_smallm_prequant_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_prequant_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.jit
def _rt2_consume_ring_m16(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    ra0: cute.Tensor,
    ra1: cute.Tensor,
    ra2: cute.Tensor,
    ra3: cute.Tensor,
    rws: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    tg: cutlass.Int32,
    tg_next: cutlass.Int32,
    ntg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    j_valid: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
    RS: int,
    CB: int,
    allow_next: bool,
):
    """Consume preloaded 4x2=8-step ring for RT=2, NC=2 (M<=16/CTA, K<=1024 resident, j_valid <= 4)."""
    if j_valid > cutlass.Int32(0):
        g = lane >> cutlass.Int32(2)
        tig = lane & cutlass.Int32(3)
        srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))

        gW_base = cutlass.Uint64(W_u8.iterator.toint())
        gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
        w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(K))
        w_tile16 = w_row8 << cutlass.Uint64(1)
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))

        xq_base0 = xs_q_base + cutlass.Uint32(g * cutlass.Int32(RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xq_base1 = xq_base0 + cutlass.Uint32(8 * RS)
        xb_base0 = xs_b_base + cutlass.Uint32(g * cutlass.Int32(CB) + wk)
        xb_base1 = xb_base0 + cutlass.Uint32(8 * CB)

        has_next = cutlass.Int32(0)
        w_nxt = cutlass.Uint64(0)
        sw_nxt = cutlass.Uint64(0)
        if cutlass.const_expr(allow_next):
            if tg_next < ntg:
                has_next = cutlass.Int32(1)
                n_nxt = tg_next << cutlass.Int32(5)
                w_nxt = gW_base + cutlass.Uint64(
                    cutlass.Int64(n_nxt + g) * cutlass.Int64(K)
                    + cutlass.Int64((chunk_b0 + wk) << cutlass.Int32(5))
                    + cutlass.Int64(tig << cutlass.Int32(3))
                )
                sw_nxt = gSW_base + cutlass.Uint64(
                    (cutlass.Int64((chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(2))) * cutlass.Int64(N)
                     + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                )

        if j_valid == cutlass.Int32(2):
            for u in cutlass.range_constexpr(2):
                b0_0, b1_0 = lds64(xq_base0 + cutlass.Uint32(u * 256))
                bs_0 = lds8(xb_base0 + cutlass.Uint32(u * 8))
                b0_1, b1_1 = lds64(xq_base1 + cutlass.Uint32(u * 256))
                bs_1 = lds8(xb_base1 + cutlass.Uint32(u * 8))

                a0 = ra0[u, 0]; a1 = ra1[u, 0]; a2 = ra2[u, 0]; a3 = ra3[u, 0]
                ws0 = rws[u, 0] >> shift
                c0 = ra0[u, 1]; c1 = ra1[u, 1]; c2 = ra2[u, 1]; c3 = ra3[u, 1]
                ws1 = rws[u, 1] >> shift
                if cutlass.const_expr(allow_next):
                    if has_next != cutlass.Int32(0):
                        wp0 = w_nxt + cutlass.Uint64(u * 256)
                        sp0 = sw_nxt + cutlass.Uint64(u) * sw_step_j
                        v0, v2 = ldg64_nc_noalloc(wp0)
                        v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                        ra0[u, 0] = v0; ra1[u, 0] = v1; ra2[u, 0] = v2; ra3[u, 0] = v3
                        rws[u, 0] = ldg32_nc(sp0)
                        wp1 = wp0 + w_tile16
                        v0, v2 = ldg64_nc_noalloc(wp1)
                        v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                        ra0[u, 1] = v0; ra1[u, 1] = v1; ra2[u, 1] = v2; ra3[u, 1] = v3
                        rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))

                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3], a0, a1, a2, a3, b0_0, b1_0, ws0, bs_0, 0, 0)
                acc[0, 0, 0] = r0; acc[0, 0, 1] = r1; acc[0, 0, 2] = r2; acc[0, 0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3], a0, a1, a2, a3, b0_1, b1_1, ws0, bs_1, 0, 0)
                acc[0, 1, 0] = r0; acc[0, 1, 1] = r1; acc[0, 1, 2] = r2; acc[0, 1, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3], c0, c1, c2, c3, b0_0, b1_0, ws1, bs_0, 0, 0)
                acc[1, 0, 0] = r0; acc[1, 0, 1] = r1; acc[1, 0, 2] = r2; acc[1, 0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3], c0, c1, c2, c3, b0_1, b1_1, ws1, bs_1, 0, 0)
                acc[1, 1, 0] = r0; acc[1, 1, 1] = r1; acc[1, 1, 2] = r2; acc[1, 1, 3] = r3
        elif j_valid == cutlass.Int32(4):
            for u in cutlass.range_constexpr(4):
                b0_0, b1_0 = lds64(xq_base0 + cutlass.Uint32(u * 256))
                bs_0 = lds8(xb_base0 + cutlass.Uint32(u * 8))
                b0_1, b1_1 = lds64(xq_base1 + cutlass.Uint32(u * 256))
                bs_1 = lds8(xb_base1 + cutlass.Uint32(u * 8))

                a0 = ra0[u, 0]; a1 = ra1[u, 0]; a2 = ra2[u, 0]; a3 = ra3[u, 0]
                ws0 = rws[u, 0] >> shift
                c0 = ra0[u, 1]; c1 = ra1[u, 1]; c2 = ra2[u, 1]; c3 = ra3[u, 1]
                ws1 = rws[u, 1] >> shift
                if cutlass.const_expr(allow_next):
                    if has_next != cutlass.Int32(0):
                        wp0 = w_nxt + cutlass.Uint64(u * 256)
                        sp0 = sw_nxt + cutlass.Uint64(u) * sw_step_j
                        v0, v2 = ldg64_nc_noalloc(wp0)
                        v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                        ra0[u, 0] = v0; ra1[u, 0] = v1; ra2[u, 0] = v2; ra3[u, 0] = v3
                        rws[u, 0] = ldg32_nc(sp0)
                        wp1 = wp0 + w_tile16
                        v0, v2 = ldg64_nc_noalloc(wp1)
                        v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                        ra0[u, 1] = v0; ra1[u, 1] = v1; ra2[u, 1] = v2; ra3[u, 1] = v3
                        rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))

                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3], a0, a1, a2, a3, b0_0, b1_0, ws0, bs_0, 0, 0)
                acc[0, 0, 0] = r0; acc[0, 0, 1] = r1; acc[0, 0, 2] = r2; acc[0, 0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3], a0, a1, a2, a3, b0_1, b1_1, ws0, bs_1, 0, 0)
                acc[0, 1, 0] = r0; acc[0, 1, 1] = r1; acc[0, 1, 2] = r2; acc[0, 1, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3], c0, c1, c2, c3, b0_0, b1_0, ws1, bs_0, 0, 0)
                acc[1, 0, 0] = r0; acc[1, 0, 1] = r1; acc[1, 0, 2] = r2; acc[1, 0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3], c0, c1, c2, c3, b0_1, b1_1, ws1, bs_1, 0, 0)
                acc[1, 1, 0] = r0; acc[1, 1, 1] = r1; acc[1, 1, 2] = r2; acc[1, 1, 3] = r3
        else:
            for u in cutlass.range_constexpr(4):
                if cutlass.Int32(u) < j_valid:
                    b0_0, b1_0 = lds64(xq_base0 + cutlass.Uint32(u * 256))
                    bs_0 = lds8(xb_base0 + cutlass.Uint32(u * 8))
                    b0_1, b1_1 = lds64(xq_base1 + cutlass.Uint32(u * 256))
                    bs_1 = lds8(xb_base1 + cutlass.Uint32(u * 8))

                    a0 = ra0[u, 0]; a1 = ra1[u, 0]; a2 = ra2[u, 0]; a3 = ra3[u, 0]
                    ws0 = rws[u, 0] >> shift
                    c0 = ra0[u, 1]; c1 = ra1[u, 1]; c2 = ra2[u, 1]; c3 = ra3[u, 1]
                    ws1 = rws[u, 1] >> shift
                    if cutlass.const_expr(allow_next):
                        if has_next != cutlass.Int32(0):
                            wp0 = w_nxt + cutlass.Uint64(u * 256)
                            sp0 = sw_nxt + cutlass.Uint64(u) * sw_step_j
                            v0, v2 = ldg64_nc_noalloc(wp0)
                            v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                            ra0[u, 0] = v0; ra1[u, 0] = v1; ra2[u, 0] = v2; ra3[u, 0] = v3
                            rws[u, 0] = ldg32_nc(sp0)
                            wp1 = wp0 + w_tile16
                            v0, v2 = ldg64_nc_noalloc(wp1)
                            v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                            ra0[u, 1] = v0; ra1[u, 1] = v1; ra2[u, 1] = v2; ra3[u, 1] = v3
                            rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))

                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3], a0, a1, a2, a3, b0_0, b1_0, ws0, bs_0, 0, 0)
                    acc[0, 0, 0] = r0; acc[0, 0, 1] = r1; acc[0, 0, 2] = r2; acc[0, 0, 3] = r3
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3], a0, a1, a2, a3, b0_1, b1_1, ws0, bs_1, 0, 0)
                    acc[0, 1, 0] = r0; acc[0, 1, 1] = r1; acc[0, 1, 2] = r2; acc[0, 1, 3] = r3
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3], c0, c1, c2, c3, b0_0, b1_0, ws1, bs_0, 0, 0)
                    acc[1, 0, 0] = r0; acc[1, 0, 1] = r1; acc[1, 0, 2] = r2; acc[1, 0, 3] = r3
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3], c0, c1, c2, c3, b0_1, b1_1, ws1, bs_1, 0, 0)
                    acc[1, 1, 0] = r0; acc[1, 1, 1] = r1; acc[1, 1, 2] = r2; acc[1, 1, 3] = r3


@cute.jit
def _smallm_m16_rt2_reduce_store(
    acc: cute.Tensor,
    red_base: cutlass.Uint32,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    tg: cutlass.Int32,
    m_base: cutlass.Int32,
    m_cur: cutlass.Int32,
    N: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    tidx: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
    need_tail_barrier: cutlass.Int32,
):
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    for r in cutlass.range_constexpr(2):
        base_r = (wk * cutlass.Int32(2) + cutlass.Int32(r)) * cutlass.Int32(16)
        for jc in cutlass.range_constexpr(2):
            col0 = cutlass.Int32(jc * 8) + (tig << cutlass.Int32(1))
            col1 = col0 + cutlass.Int32(1)
            base_c0 = (base_r + col0) * cutlass.Int32(_RED_STRIDE)
            base_c1 = (base_r + col1) * cutlass.Int32(_RED_STRIDE)
            sts_f32(red_base + cutlass.Uint32((base_c0 + g) << cutlass.Int32(2)), acc[r, jc, 0])
            sts_f32(red_base + cutlass.Uint32((base_c1 + g) << cutlass.Int32(2)), acc[r, jc, 1])
            sts_f32(red_base + cutlass.Uint32((base_c0 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[r, jc, 2])
            sts_f32(red_base + cutlass.Uint32((base_c1 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[r, jc, 3])
    cute.arch.barrier()

    total_per_r = m_cur << cutlass.Int32(4)
    if tidx < total_per_r:
        mr = tidx >> cutlass.Int32(4)
        r16 = tidx & cutlass.Int32(15)
        m = m_base + mr
        for r in cutlass.range_constexpr(2):
            base0 = (cutlass.Int32(r * 16) + mr) * cutlass.Int32(_RED_STRIDE) + r16
            v = lds_f32(red_base + cutlass.Uint32(base0 << cutlass.Int32(2)))
            for wk2 in cutlass.range_constexpr(1, _KW):
                idx_r = (cutlass.Int32((wk2 * 2 + r) * 16) + mr) * cutlass.Int32(_RED_STRIDE) + r16
                v = add_rn_f32(v, lds_f32(red_base + cutlass.Uint32(idx_r << cutlass.Int32(2))))
            n = (tg << cutlass.Int32(5)) + cutlass.Int32(r * 16) + r16
            out_idx = cutlass.Int64(m) * cutlass.Int64(N) + cutlass.Int64(n)
            if (has_bias | has_res | act_code) != cutlass.Int32(0):
                b_val = cutlass.Float32(0.0)
                if has_bias != cutlass.Int32(0):
                    b_val = bf16_u16_to_f32(bias_u16[n])
                r_val = cutlass.Float32(0.0)
                if has_res != cutlass.Int32(0):
                    r_val = bf16_u16_to_f32(res_u16[out_idx])
                v = apply_dense_epilogue(v, has_bias, b_val, has_res, r_val, act_code)
            D_u16[out_idx] = f32_to_bf16_u16(v)
    if need_tail_barrier != cutlass.Int32(0):
        cute.arch.barrier()


@cute.kernel
def _dense_smallm_bf16x_m16_rt2_kernel(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M16_RT2_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M16_RT2_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M16_RT2_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(5)
    m_base = bidy << cutlass.Int32(4)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M16_RT2_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if nb <= cutlass.Int32(_M16_RT2_CB):
            b_rem = nb - wk
            j_valid = cutlass.Int32(0)
            if b_rem > cutlass.Int32(0):
                j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

            _rt2_preload8(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
            )
            # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
            # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
            # reads W / SW before its wait (REVERT_NOTES.md section 3).
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

            _stage_x_bf16(
                X_i64, xs_q_base, xs_b_base, K,
                m_base, m_cur, cutlass.Int32(0), nb, tidx,
                _M16_RT2_RS, _M16_RT2_CB,
            )

            tg = bidx
            while tg < ntg:
                tg_next = tg + gdim
                acc = cute.make_rmem_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)), cutlass.Float32)
                acc.fill(0.0)
                _rt2_consume_ring_m16(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                    _M16_RT2_RS, _M16_RT2_CB, True,
                )
                need_bar = cutlass.Int32(0)
                if tg_next < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_rt2_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg_next
        else:
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
            tg = bidx
            while tg < ntg:
                acc = cute.make_rmem_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)), cutlass.Float32)
                acc.fill(0.0)
                chunk_b0 = cutlass.Int32(0)
                while chunk_b0 < nb:
                    rem = nb - chunk_b0
                    nbc = cutlass.Int32(_M16_RT2_CB)
                    if rem < nbc:
                        nbc = rem
                    b_rem = nbc - wk
                    j_valid = cutlass.Int32(0)
                    if b_rem > cutlass.Int32(0):
                        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                    _rt2_preload8(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    )
                    _stage_x_bf16(
                        X_i64, xs_q_base, xs_b_base, K,
                        m_base, m_cur, chunk_b0, nbc, tidx,
                        _M16_RT2_RS, _M16_RT2_CB,
                    )
                    _rt2_consume_ring_m16(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        _M16_RT2_RS, _M16_RT2_CB, False,
                    )
                    if chunk_b0 + cutlass.Int32(_M16_RT2_CB) < nb:
                        cute.arch.barrier()
                    chunk_b0 = chunk_b0 + cutlass.Int32(_M16_RT2_CB)
                need_bar = cutlass.Int32(0)
                if tg + gdim < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_rt2_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg + gdim
    else:
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_bf16x_m16_rt2_sm120(
    X_i64: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    bias_u16: cute.Tensor,
    res_u16: cute.Tensor,
    D_u16: cute.Tensor,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_res: cutlass.Int32,
    act_code: cutlass.Int32,
    grid_x: cutlass.Int32,
    grid_y: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _dense_smallm_bf16x_m16_rt2_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_bf16x_m16_rt2_kernel(
            X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )


@cute.kernel
def _dense_smallm_prequant_m16_rt2_kernel(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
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
    pdl: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M16_RT2_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M16_RT2_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M16_RT2_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(5)
    m_base = bidy << cutlass.Int32(4)
    m_rem = M - m_base
    m_cur = cutlass.Int32(_M16_RT2_MTILE)
    if m_rem < m_cur:
        m_cur = m_rem

    ra0 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)

    if m_cur > cutlass.Int32(0):
        if nb <= cutlass.Int32(_M16_RT2_CB):
            b_rem = nb - wk
            j_valid = cutlass.Int32(0)
            if b_rem > cutlass.Int32(0):
                j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

            _rt2_preload8(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
            )
            # Early trigger (T5): this kernel writes activations only. Kernels that can write weights (quantize_1x32_packed,
            # quantize_1x32_fp32, quantize_1x128_*, quantize_128x128, repack_ue8m0_*) must never trigger early: dense_smallm
            # reads W / SW before its wait (REVERT_NOTES.md section 3).
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

            _stage_x_prequant(
                X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                m_base, m_cur, cutlass.Int32(0), nb, tidx,
                _M16_RT2_RS, _M16_RT2_CB,
            )

            tg = bidx
            while tg < ntg:
                tg_next = tg + gdim
                acc = cute.make_rmem_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)), cutlass.Float32)
                acc.fill(0.0)
                _rt2_consume_ring_m16(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    xs_q_base, xs_b_base, acc,
                    tg, tg_next, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                    _M16_RT2_RS, _M16_RT2_CB, True,
                )
                need_bar = cutlass.Int32(0)
                if tg_next < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_rt2_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg_next
        else:
            pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))
            tg = bidx
            while tg < ntg:
                acc = cute.make_rmem_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)), cutlass.Float32)
                acc.fill(0.0)
                chunk_b0 = cutlass.Int32(0)
                while chunk_b0 < nb:
                    rem = nb - chunk_b0
                    nbc = cutlass.Int32(_M16_RT2_CB)
                    if rem < nbc:
                        nbc = rem
                    b_rem = nbc - wk
                    j_valid = cutlass.Int32(0)
                    if b_rem > cutlass.Int32(0):
                        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                    _rt2_preload8(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        tg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                    )
                    _stage_x_prequant(
                        X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                        m_base, m_cur, chunk_b0, nbc, tidx,
                        _M16_RT2_RS, _M16_RT2_CB,
                    )
                    _rt2_consume_ring_m16(
                        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                        xs_q_base, xs_b_base, acc,
                        tg, ntg, ntg, N, K, chunk_b0, j_valid, wk, lane,
                        _M16_RT2_RS, _M16_RT2_CB, False,
                    )
                    if chunk_b0 + cutlass.Int32(_M16_RT2_CB) < nb:
                        cute.arch.barrier()
                    chunk_b0 = chunk_b0 + cutlass.Int32(_M16_RT2_CB)
                need_bar = cutlass.Int32(0)
                if tg + gdim < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m16_rt2_reduce_store(
                    acc, red_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg + gdim
    else:
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_prequant_m16_rt2_sm120(
    X_u8: cute.Tensor,
    SX_i32: cute.Tensor,
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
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
    grid_x: cutlass.Int32,
    grid_y: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    X_u8, W_u8, SX_i32, SW_i32, D_u16 = smallm_prequant_views(X_u8, W_u8, SX_i32, SW_i32, D_u16)
    if pdl != cutlass.Int32(0):
        _dense_smallm_prequant_m16_rt2_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
    else:
        _dense_smallm_prequant_m16_rt2_kernel(
            X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
            M, N, K, m_pad, has_bias, has_res, act_code, pdl,
        ).launch(
            grid=[grid_x, grid_y, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
